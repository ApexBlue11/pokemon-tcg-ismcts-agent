"""Fast replay harvester: in-process kagglesdk client + worker threads.

Usage:
    python tools/harvest_fast.py --ranks 1-100 --eps-per-sub 60
        [--workers 4] [--out data/harvest] [--max-gb 40] [--min-free-gb 10]

Same output format, manifest, guards, and resume behavior as
harvest_replays.py (they share one manifest, so either can continue the
other's work) — but ~5-10x faster: no per-call CLI subprocess, and replays
download in parallel. Any HTTP 429/5xx triggers exponential backoff plus a
temporary global slowdown so we stay polite.
"""

import argparse
import csv
import gzip
import io
import json
import shutil
import socket
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# The SDK issues requests without explicit timeouts; a half-dead connection
# can hang a worker forever (observed: 70 min stall). Make hangs raise instead.
socket.setdefaulttimeout(90)

from kagglesdk import KaggleClient
import kagglesdk.competitions.types.competition_api_service as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harvest_replays import extract  # noqa: E402  (shared row schema)

ROOT = Path(__file__).resolve().parent.parent
COMP = "pokemon-tcg-ai-battle"
SCOUT_CACHE = ROOT / "scout_cache"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_slow_until = 0.0
_slow_lock = threading.Lock()
_local = threading.local()

# Global token bucket: Kaggle enforces (undocumented) rate limits — ~2,500
# episodes/hr earned a 429 block within ~2h on 2026-07-16, while ~270/hr ran
# indefinitely. Stay well under the observed ceiling.
_rate_lock = threading.Lock()
_next_slot = [0.0]
_min_interval = [7.2]  # seconds between replay downloads (=500/hr)


def _rate_gate():
    with _rate_lock:
        now = time.time()
        slot = max(now, _next_slot[0])
        _next_slot[0] = slot + _min_interval[0]
    wait = slot - time.time()
    if wait > 0:
        time.sleep(wait)


def _client() -> KaggleClient:
    if getattr(_local, "client", None) is None:
        _local.client = KaggleClient()
        _local.client.__enter__()
    return _local.client


def _polite():
    with _slow_lock:
        wait = _slow_until - time.time()
    if wait > 0:
        time.sleep(min(wait, 5))


def _report_throttle():
    global _slow_until
    with _slow_lock:
        _slow_until = time.time() + 30


def _reset_client():
    try:
        if getattr(_local, "client", None) is not None:
            _local.client.__exit__(None, None, None)
    except Exception:
        pass
    _local.client = None


def _call(fn_name: str, req):
    delay = 2.0
    backoff_429 = 120.0
    attempts = 0
    while attempts < 10:
        attempts += 1
        _polite()
        try:
            api = _client().competitions.competition_api_client
            return getattr(api, fn_name)(req)
        except Exception as e:
            msg = str(e)
            if "429" in msg:
                # Blocked: honor Retry-After when given, else long escalating
                # waits. These attempts are cheap patience, not hammering.
                wait = backoff_429
                resp = getattr(e, "response", None)
                if resp is not None:
                    ra = (resp.headers or {}).get("Retry-After")
                    if ra and str(ra).isdigit():
                        wait = max(wait, float(ra) + 5)
                print(f"  429 on {fn_name}; sleeping {wait:.0f}s", flush=True)
                _reset_client()
                time.sleep(wait)
                backoff_429 = min(backoff_429 * 2, 1800)
                continue
            transient = any(code in msg.lower() for code in
                            ("500", "502", "503", "504", "timed out",
                             "timeout", "connection", "reset", "aborted"))
            if not transient:
                raise
            _report_throttle()
            _reset_client()  # a stuck/poisoned session never gets reused
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"gave up after retries: {fn_name}")


def leaderboard(start: int, end: int):
    zpath = SCOUT_CACHE / f"{COMP}.zip"
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(".csv"))
        text = z.read(member).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    rows.sort(key=lambda r: -float(r["Score"]))
    all_rows = [{"rank": i + 1, "teamId": int(r["TeamId"]),
                 "teamName": r["TeamName"]} for i, r in enumerate(rows)]
    return all_rows[start - 1:end], {r["teamName"]: r["rank"] for r in all_rows}


def episode_ids_for_team(team_id: int, k: int) -> list[int]:
    req = T.ApiListTeamPublicSubmissionsRequest()
    req.team_id = team_id
    subs = _call("list_team_public_submissions", req).submissions
    if not subs:
        return []
    best = max(subs, key=lambda s: float(s.public_score or 0))
    ereq = T.ApiListSubmissionEpisodesRequest()
    ereq.submission_id = best.id
    eps = _call("list_submission_episodes", ereq).episodes
    done_states = [e for e in eps if "COMPLETE" in str(e.state).upper()]
    return [e.id for e in done_states[:k]]


def fetch_and_extract(ep_id: int, out: Path, ranks_by_name: dict):
    _rate_gate()
    req = T.ApiGetEpisodeReplayRequest()
    req.episode_id = ep_id
    resp = _call("get_episode_replay", req)
    replay = json.loads(resp.content.decode("utf-8"))
    rows = extract(replay, ranks_by_name)
    path = out / f"episode-{ep_id}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    meta = rows[0]
    return [str(ep_id), "|".join(meta["teams"]),
            "|".join(str(x) for x in meta["ranks"]),
            "|".join(str(x) for x in meta["rewards"]),
            len(rows) - 1, path.stat().st_size]


def guards_ok(out: Path, max_gb: float, min_free_gb: float) -> bool:
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < min_free_gb:
        print(f"STOP: free disk {free_gb:.1f}GB < {min_free_gb}GB guard")
        return False
    used = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    if used > max_gb:
        print(f"STOP: harvest dir {used:.1f}GB > {max_gb}GB cap")
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", default="1-100")
    ap.add_argument("--eps-per-sub", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate-per-hour", type=float, default=500.0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "harvest")
    ap.add_argument("--max-gb", type=float, default=40.0)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    args = ap.parse_args()
    _min_interval[0] = 3600.0 / max(1.0, args.rate_per_hour)

    lo, hi = (int(x) for x in args.ranks.split("-"))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.csv"
    done = set()
    if manifest_path.exists():
        done = {r["episode"] for r in
                csv.DictReader(manifest_path.open(encoding="utf-8"))}
    done |= {p.name[len("episode-"):-len(".jsonl.gz")]
             for p in args.out.glob("episode-*.jsonl.gz")}
    manifest = manifest_path.open("a", newline="", encoding="utf-8")
    mwriter = csv.writer(manifest)
    if manifest_path.stat().st_size == 0:
        mwriter.writerow(["episode", "teams", "ranks", "rewards",
                          "decisions", "bytes"])

    teams, ranks_by_name = leaderboard(lo, hi)
    print(f"fast-harvest ranks {lo}-{hi}: {len(teams)} teams, "
          f"{args.eps_per_sub} eps each, {args.workers} workers")

    t_start = time.time()
    n_new = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for t in teams:
            if not guards_ok(args.out, args.max_gb, args.min_free_gb):
                break
            try:
                eps = episode_ids_for_team(t["teamId"], args.eps_per_sub)
            except Exception as e:
                print(f"rank {t['rank']} {t['teamName'][:24]}: "
                      f"FAILED {type(e).__name__}: {e}")
                continue
            todo = [e for e in eps if str(e) not in done]
            futures = {pool.submit(fetch_and_extract, e, args.out,
                                   ranks_by_name): e for e in todo}
            got = len(eps) - len(todo)
            for fut in as_completed(futures):
                ep = futures[fut]
                try:
                    row = fut.result()
                    mwriter.writerow(row)
                    manifest.flush()
                    done.add(str(ep))
                    got += 1
                    n_new += 1
                except Exception as e:
                    print(f"  episode {ep}: FAILED {type(e).__name__}: {e}")
            rate = n_new / max(1e-9, time.time() - t_start) * 3600
            print(f"rank {t['rank']:>4} {t['teamName'][:24]:<24} "
                  f"{got}/{len(eps)} eps | total new {n_new} "
                  f"| {rate:.0f}/hr")
    manifest.close()
    print(f"\nnew episodes: {n_new}; manifest total: {len(done)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
