"""Generate self-play games with search targets (the AlphaZero data loop).

Usage:
    python tools/selfplay_generate.py --agent agents/ismcts_net_alakazam
        --games 500 [--workers 6] [--out data/selfplay] [--seed 0]

Each worker process plays mirror games with the given search agent and, for
every searched decision, records (observation minus the search blob, root
visit counts, chosen action); at game end both sides' rows get the outcome.
Rows train the value head on search-quality outcomes and the policy head on
visit distributions — the targets one-shot imitation can't provide.
"""

import argparse
import gzip
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def worker_main(agent_dir: Path, games: int, seed: int, out: Path, wid: int):
    sys.path.insert(0, str(agent_dir))
    sys.path.append(str(ROOT / "pokemon-tcg-ai-battle" / "sample_submission"
                        / "sample_submission"))
    from cg import game  # noqa: E402

    random.seed(seed)
    spec = importlib.util.spec_from_file_location("sp_agent",
                                                  agent_dir / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    deck = [int(x) for x in (agent_dir / "deck.csv").read_text().split()]
    out.mkdir(parents=True, exist_ok=True)
    shard = gzip.open(out / f"sp_{seed}_{wid}.jsonl.gz", "at",
                      encoding="utf-8")
    t0 = time.time()
    for g in range(games):
        # Kaggle = fresh process per episode; locally one process plays the
        # whole batch AND this one module searches for BOTH seats, so the 420s
        # think-clock collapses after ~12-17 mirror games without this reset —
        # every row after that came from 0.05s-budget play (the data poisoning
        # found 2026-07-18; pre-fix data/selfplay* tranches are tainted).
        if hasattr(mod, "_think_total"):
            mod._think_total = 0.0
        obs, sd = game.battle_start(deck, deck)
        if obs is None:
            break
        rows = []
        steps = 0
        while obs["current"]["result"] == -1 and steps < 20000:
            mod.LAST_SEARCH = None
            sel = mod.agent(obs)
            ls = getattr(mod, "LAST_SEARCH", None)
            if ls and ls.get("votes"):
                slim = dict(obs)
                slim.pop("search_begin_input", None)
                rows.append({"ai": obs["current"]["yourIndex"], "obs": slim,
                             "votes": ls["votes"], "act": sel})
            obs = game.battle_select(sel)
            steps += 1
        winner = obs["current"]["result"]
        game.battle_finish()
        if winner not in (0, 1):  # draw / step-cap: no outcome label exists
            continue
        for r in rows:
            r["reward"] = 1 if r["ai"] == winner else -1
            shard.write(json.dumps(r, separators=(",", ":")) + "\n")
        shard.flush()
        if (g + 1) % 10 == 0:
            rate = (g + 1) / (time.time() - t0) * 3600
            print(f"w{wid}: {g + 1}/{games} games, {rate:.0f}/hr", flush=True)
    shard.close()
    print(f"w{wid}: done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, default=ROOT / "agents" / "ismcts_net_alakazam")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "selfplay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=-1)  # internal
    args = ap.parse_args()

    if args.worker_id >= 0:  # child mode
        worker_main(args.agent.resolve(), args.games, args.seed,
                    args.out.resolve(), args.worker_id)
        return

    per = max(1, args.games // args.workers)
    procs = []
    for i in range(args.workers):
        procs.append(subprocess.Popen(
            [sys.executable, "-u", __file__, "--agent", str(args.agent),
             "--games", str(per), "--seed", str(args.seed + 7919 * i),
             "--out", str(args.out), "--worker-id", str(i)],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}))
    fails = sum(p.wait() != 0 for p in procs)
    print(f"selfplay complete: {args.workers} workers x {per} games, "
          f"{fails} failures")


if __name__ == "__main__":
    main()
