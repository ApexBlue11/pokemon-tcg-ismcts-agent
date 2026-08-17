"""Mass replay harvester with extract-then-delete and hard storage guards.

Usage:
    python tools/harvest_replays.py --ranks 1-40 --eps-per-sub 3
        [--out data/harvest] [--max-gb 40] [--min-free-gb 10]

For each leaderboard rank in the range: best submission -> N most recent
completed episodes -> download replay -> extract decision rows -> gzip jsonl
-> DELETE the raw 5MB JSON. Only the acting agent's rows are kept, and the
bulky `search_begin_input` blob is dropped; everything else (board, select,
logs, action, outcome) survives for later feature engineering.

Guards (checked before every download):
  * stop if free disk < --min-free-gb
  * stop if the output dir exceeds --max-gb
Resume: episodes already listed in manifest.csv are skipped, so re-running
with the same args continues where it stopped.
"""

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = "pokemon-tcg-ai-battle"
SCOUT_CACHE = ROOT / "scout_cache"

KAGGLE_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def kaggle_cmd(*args, cwd=None) -> str:
    cmd = [sys.executable, "-m", "kaggle", *args]
    last = None
    for attempt in range(4):
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300,
                           env=KAGGLE_ENV, cwd=cwd)
        if r.returncode == 0:
            return r.stdout
        last = r.stderr[:300]
        time.sleep(2 ** attempt)
    raise RuntimeError(f"kaggle {' '.join(args)} failed: {last}")


def csv_rows(text: str) -> list[dict]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    start = next((i for i, ln in enumerate(lines)
                  if "," in ln and " = " not in ln), 0)
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def leaderboard(start: int, end: int) -> list[dict]:
    zpath = SCOUT_CACHE / f"{COMP}.zip"
    SCOUT_CACHE.mkdir(exist_ok=True)
    if not zpath.exists():
        kaggle_cmd("competitions", "leaderboard", "-c", COMP, "--download",
                   "-p", str(SCOUT_CACHE))
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(".csv"))
        text = z.read(member).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    rows.sort(key=lambda r: -float(r["Score"]))
    all_rows = [{"rank": i + 1, "teamId": r["TeamId"],
                 "teamName": r["TeamName"]} for i, r in enumerate(rows)]
    return all_rows[start - 1:end], {r["teamName"]: r["rank"] for r in all_rows}


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


def guards_ok(out: Path, max_gb: float, min_free_gb: float) -> bool:
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < min_free_gb:
        print(f"STOP: free disk {free_gb:.1f}GB < {min_free_gb}GB guard")
        return False
    used = dir_size_gb(out)
    if used > max_gb:
        print(f"STOP: harvest dir {used:.1f}GB > {max_gb}GB cap")
        return False
    return True


def extract(replay: dict, ranks_by_name: dict) -> list[dict]:
    steps = replay.get("steps") or []
    names = replay.get("info", {}).get("TeamNames") or ["?", "?"]
    rewards = replay.get("rewards") or [None, None]
    rows = []
    decks = [None, None]
    for ai in (0, 1):
        if len(steps) > 1:
            act = steps[1][ai].get("action")
            if isinstance(act, list) and len(act) == 60:
                decks[ai] = act
    rows.append({"kind": "meta", "teams": names, "rewards": rewards,
                 "ranks": [ranks_by_name.get(n) for n in names],
                 "decks": decks, "steps": len(steps)})
    for k in range(2, len(steps)):
        prev = steps[k - 1]
        for ai in (0, 1):
            if prev[ai].get("status") != "ACTIVE":
                continue
            obs = dict(prev[ai].get("observation") or {})
            obs.pop("search_begin_input", None)
            action = steps[k][ai].get("action")
            if obs.get("select") is None or not isinstance(action, list):
                continue
            rows.append({"kind": "decision", "ai": ai, "k": k,
                         "obs": obs, "act": action})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default="1-40")
    ap.add_argument("--eps-per-sub", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "harvest")
    ap.add_argument("--max-gb", type=float, default=40.0)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.ranks.split("-"))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.csv"
    done = set()
    if manifest_path.exists():
        done = {r["episode"] for r in
                csv.DictReader(manifest_path.open(encoding="utf-8"))}
    # Episodes extracted on a previous run whose manifest row failed to write
    # are still done — never re-download work we already hold.
    done |= {p.name[len("episode-"):-len(".jsonl.gz")]
             for p in args.out.glob("episode-*.jsonl.gz")}
    manifest = manifest_path.open("a", newline="", encoding="utf-8")
    mwriter = csv.writer(manifest)
    if not done:
        mwriter.writerow(["episode", "teams", "ranks", "rewards",
                          "decisions", "bytes"])

    teams, ranks_by_name = leaderboard(lo, hi)
    print(f"harvesting ranks {lo}-{hi}: {len(teams)} teams, "
          f"{args.eps_per_sub} eps each, cap {args.max_gb}GB")

    n_new = 0
    for t in teams:
        if not guards_ok(args.out, args.max_gb, args.min_free_gb):
            break
        try:
            subs = csv_rows(kaggle_cmd("competitions", "team-submissions",
                                       t["teamId"], "--format", "csv"))
            if not subs:
                continue
            sub = max(subs, key=lambda r: float(r.get("publicScore") or 0))["id"]
            eps = csv_rows(kaggle_cmd("competitions", "episodes", sub,
                                      "--format", "csv"))
            eps = [e["id"] for e in eps if "COMPLETED" in (e.get("state") or "")]
            got = 0
            for ep in eps:
                if got >= args.eps_per_sub:
                    break
                if ep in done:
                    got += 1
                    continue
                if not guards_ok(args.out, args.max_gb, args.min_free_gb):
                    manifest.close()
                    return 1
                kaggle_cmd("competitions", "replay", ep, "-q",
                           cwd=str(args.out))
                raw = args.out / f"episode-{ep}-replay.json"
                if not raw.exists():
                    continue
                try:
                    replay = json.loads(raw.read_text(encoding="utf-8"))
                    rows = extract(replay, ranks_by_name)
                finally:
                    raw.unlink(missing_ok=True)  # raw JSON never lingers
                out = args.out / f"episode-{ep}.jsonl.gz"
                with gzip.open(out, "wt", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                meta = rows[0]
                mwriter.writerow([ep, "|".join(meta["teams"]),
                                  "|".join(str(x) for x in meta["ranks"]),
                                  "|".join(str(x) for x in meta["rewards"]),
                                  len(rows) - 1, out.stat().st_size])
                manifest.flush()
                done.add(ep)
                got += 1
                n_new += 1
                time.sleep(0.4)
            print(f"rank {t['rank']:>4} {t['teamName'][:24]:<24} sub {sub}: "
                  f"{got} episodes")
        except Exception as e:
            print(f"rank {t['rank']} {t['teamName'][:24]}: "
                  f"FAILED {type(e).__name__}: {e}")
        time.sleep(0.4)

    manifest.close()
    print(f"\nnew episodes: {n_new}; total in manifest: {len(done)}; "
          f"dir size {dir_size_gb(args.out):.2f}GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
