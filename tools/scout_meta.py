"""Scout the competition meta: pull top teams' replays, extract deck lists.

Usage: python tools/scout_meta.py [n_teams] [episodes_per_team]

For each of the top N leaderboard teams: latest submission -> recent episodes
-> download replays (cached by episode id) -> read both players' 60-card deck
actions. Aggregates an archetype census (keyed by the deck's Pokémon lines)
and saves every unique deck list to decks/meta/.

Read-only against the Kaggle API (leaderboard/team-submissions/episodes/replay).
"""

import csv
import io
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# The CLI prints team names; force UTF-8 so CJK names don't kill it on cp1252.
KAGGLE_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
COMP = "pokemon-tcg-ai-battle"
CACHE = ROOT / "scout_cache"
DECKS_OUT = ROOT / "decks" / "meta"

sys.path.insert(0, str(ENGINE))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from cg import api  # noqa: E402

CARDS = {c.cardId: c for c in api.all_card_data()}


def kaggle_cmd(*args) -> str:
    """Run a kaggle CLI command, return stdout text."""
    cmd = [sys.executable, "-m", "kaggle", *args]
    for attempt in range(3):
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=180,
                           env=KAGGLE_ENV)
        if r.returncode == 0:
            return r.stdout
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"kaggle {' '.join(args)} failed: {r.stderr[:300]}")


def csv_rows(text: str) -> list[dict]:
    # The CLI sometimes prefixes non-CSV lines ("Next Page Token = ...");
    # the real CSV starts at the first line that has commas and no " = ".
    lines = [ln for ln in text.splitlines() if ln.strip()]
    start = next((i for i, ln in enumerate(lines)
                  if "," in ln and " = " not in ln), 0)
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def get_leaderboard(n: int, start_rank: int = 1) -> list[dict]:
    """Full leaderboard via --download (the --show variant only pages 20)."""
    import glob
    import zipfile
    CACHE.mkdir(exist_ok=True)
    zpath = CACHE / f"{COMP}.zip"
    if not zpath.exists():
        kaggle_cmd("competitions", "leaderboard", "-c", COMP, "--download",
                   "-p", str(CACHE))
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(".csv"))
        text = z.read(member).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    rows.sort(key=lambda r: -float(r["Score"]))
    out = []
    for i, r in enumerate(rows[start_rank - 1 : start_rank - 1 + n],
                          start=start_rank):
        out.append({"rank": i, "teamId": r["TeamId"], "teamName": r["TeamName"],
                    "score": r["Score"]})
    return out


def latest_submission_id(team_id: str) -> str | None:
    rows = csv_rows(kaggle_cmd("competitions", "team-submissions", team_id,
                               "--format", "csv"))
    if not rows:
        return None
    # Highest public score among active submissions (the one driving rank).
    best = max(rows, key=lambda r: float(r.get("publicScore") or 0))
    return best["id"]


def recent_episodes(submission_id: str, k: int) -> list[str]:
    rows = csv_rows(kaggle_cmd("competitions", "episodes", submission_id,
                               "--format", "csv"))
    done = [r for r in rows if "COMPLETED" in (r.get("state") or "")]
    return [r["id"] for r in done[:k]]


def fetch_replay(episode_id: str) -> dict | None:
    CACHE.mkdir(exist_ok=True)
    target = CACHE / f"episode-{episode_id}-replay.json"
    if not target.exists():
        kaggle_cmd("competitions", "replay", episode_id, "-q")
        # CLI writes to cwd; move it (script should be run from repo root).
        src = Path.cwd() / target.name
        if src.exists() and src != target:
            src.replace(target)
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def extract_decks(replay: dict):
    """-> list of (team_name, deck60, reward). Index-aligned agents."""
    names = replay.get("info", {}).get("TeamNames") or ["?0", "?1"]
    rewards = replay.get("rewards") or [None, None]
    decks = [None, None]
    for step in replay.get("steps", [])[:4]:
        for ai, ag in enumerate(step):
            act = ag.get("action")
            if isinstance(act, list) and len(act) == 60 and decks[ai] is None:
                decks[ai] = act
    return [(names[i], decks[i], rewards[i]) for i in range(2) if decks[i]]


def archetype_of(deck: list[int]) -> str:
    """Signature: evolution-line Pokémon names, most-copied first."""
    pk = Counter()
    for cid in deck:
        c = CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    main = [f"{n}x{cnt}" for n, cnt in pk.most_common() if cnt >= 2]
    return " / ".join(main[:4]) if main else "???"


def deck_key(deck: list[int]) -> tuple:
    return tuple(sorted(deck))


def main():
    n_teams = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    k_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    start_rank = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    lb = get_leaderboard(n_teams, start_rank)
    print(f"leaderboard: {len(lb)} teams from rank {start_rank}")
    team_decks: dict[str, dict] = {}          # deckkey -> info
    matchups = []                              # (arch_w, arch_l)

    for row in lb:
        rank = row["rank"]
        team_id, team_name = row["teamId"], row["teamName"]
        score = row.get("score")
        try:
            sub = latest_submission_id(team_id)
            if not sub:
                print(f"#{rank:>2} {team_name}: no submissions visible")
                continue
            eps = recent_episodes(sub, k_eps)
            for ep in eps:
                rep = fetch_replay(ep)
                if not rep:
                    continue
                entries = extract_decks(rep)
                for tname, deck, reward in entries:
                    key = deck_key(deck)
                    d = team_decks.setdefault(key, {
                        "teams": set(), "deck": deck,
                        "arch": archetype_of(deck), "games": 0, "wins": 0,
                    })
                    d["teams"].add(tname)
                    d["games"] += 1
                    d["wins"] += 1 if reward == 1 else 0
                if len(entries) == 2:
                    (n0, d0, r0), (n1, d1, r1) = entries
                    if r0 is not None and r1 is not None and r0 != r1:
                        w, l = (d0, d1) if r0 > r1 else (d1, d0)
                        matchups.append((archetype_of(w), archetype_of(l)))
                time.sleep(0.5)
            print(f"#{rank:>2} {team_name} (score {score}): sub {sub}, "
                  f"{len(eps)} episodes pulled")
        except Exception as e:
            print(f"#{rank:>2} {team_name}: FAILED {type(e).__name__}: {e}")
        time.sleep(0.5)

    print("\n=== ARCHETYPE CENSUS (unique deck lists seen) ===")
    DECKS_OUT.mkdir(parents=True, exist_ok=True)
    arch_teams = defaultdict(set)
    for i, (key, d) in enumerate(
        sorted(team_decks.items(), key=lambda kv: -len(kv[1]["teams"]))
    ):
        teams = ", ".join(sorted(d["teams"]))
        arch_teams[d["arch"]].update(d["teams"])
        # Stable, content-derived filename: archetype slug + deck hash, so
        # repeated scout runs never renumber existing files.
        import hashlib
        slug = "".join(ch if ch.isalnum() else "-" for ch in d["arch"])[:40].strip("-")
        h = hashlib.sha1(",".join(map(str, sorted(d["deck"]))).encode()).hexdigest()[:8]
        out = DECKS_OUT / f"{slug}_{h}.csv"
        print(f"[{out.name}] {d['arch']}")
        print(f"         seen {d['games']}x, won {d['wins']}, teams: {teams}")
        out.write_text("\n".join(str(c) for c in d["deck"]) + "\n")

    print("\n=== ARCHETYPES BY DISTINCT TEAMS ===")
    for arch, teams in sorted(arch_teams.items(), key=lambda kv: -len(kv[1])):
        print(f"{len(teams):>2} team(s): {arch}   [{', '.join(sorted(teams))}]")

    if matchups:
        print("\n=== OBSERVED RESULTS (winner_archetype <- beat -- loser) ===")
        for (w, l), cnt in Counter(matchups).most_common():
            print(f"{cnt}x  {w}   beat   {l}")

    print(f"\ndeck lists saved to {DECKS_OUT}")


if __name__ == "__main__":
    main()
