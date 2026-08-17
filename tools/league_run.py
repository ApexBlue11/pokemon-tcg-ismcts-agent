"""League generation: the trainee plays a diverse opponent pool with PFSP
sampling, producing search-target training rows from the trainee's side.

Usage:
    python tools/league_run.py --trainee agents/ismcts_v2_alakazam
        --games 600 [--workers 6] [--out data/league] [--seed 0]

Pool: every agent dir listed in league_pool.txt (one per line, optionally
"dir_path * weight_scale"). Opponent sampling is PFSP: weight ∝ p·(1−p)+0.1
from the trainee's tracked win rate against each opponent (league_state.json,
persists across runs) — near-peers get most games, stomped and hopeless
opponents keep a floor so nothing is forgotten.

Rows go to <out>/lg_<seed>_<wid>.jsonl.gz in the exact selfplay schema, so
train_selfplay.py consumes them directly (mix with mirror data via --data).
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
STATE = ROOT / "data" / "league_state.json"


def load_pool(pool_file: Path):
    pool = []
    for line in pool_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "*" in line:
            p, w = line.split("*")
            pool.append((ROOT / p.strip(), float(w)))
        else:
            pool.append((ROOT / line, 1.0))
    return pool


def pfsp_weights(pool, state):
    ws = []
    for path, scale in pool:
        rec = state.get(path.name, {"w": 0, "n": 0})
        p = (rec["w"] + 1) / (rec["n"] + 2)  # Laplace-smoothed win rate
        ws.append(scale * (p * (1 - p) + 0.10))
    return ws


# Agent-private modules: evicted from sys.modules around each load so every
# agent's main.py binds to its OWN policy/features/net files instead of
# whichever agent imported them first (the cache collision that made pool
# opponents borrow the trainee's policy module). cg stays shared by design.
AGENT_PRIVATE_MODULES = ("policy", "ptcg_features", "net_infer")


def load_agent(sub_dir: Path, name: str):
    saved_path = list(sys.path)
    for m in AGENT_PRIVATE_MODULES:
        sys.modules.pop(m, None)
    sys.path.insert(0, str(sub_dir))
    try:
        spec = importlib.util.spec_from_file_location(name, sub_dir / "main.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
        for m in AGENT_PRIVATE_MODULES:
            sys.modules.pop(m, None)
    return mod


def reset_game_state(mods):
    """Kaggle gives every episode a fresh process; locally one process plays
    many games. Without this reset the trainee — which plays EVERY league game
    while each pool opponent plays only its sampled share — burns through the
    420s think-clock first and silently degrades to a budget-starved rule
    pilot for the rest of the batch (the 27%-vs-frozen anomaly)."""
    for mod in mods:
        if hasattr(mod, "_think_total"):
            mod._think_total = 0.0


def worker_main(args):
    trainee_dir = args.trainee.resolve()
    sys.path.insert(0, str(trainee_dir))
    sys.path.append(str(ROOT / "pokemon-tcg-ai-battle" / "sample_submission"
                        / "sample_submission"))
    from cg import game  # noqa: E402

    random.seed(args.seed)
    trainee = load_agent(trainee_dir, "lg_trainee")
    t_deck = [int(x) for x in (trainee_dir / "deck.csv").read_text().split()]

    pool = load_pool(args.pool)
    opps = {}
    results = {}
    args.out.mkdir(parents=True, exist_ok=True)
    shard = gzip.open(args.out / f"lg_{args.seed}_{args.worker_id}.jsonl.gz",
                      "at", encoding="utf-8")
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    t0 = time.time()
    for g in range(args.games):
        ws = pfsp_weights(pool, state)
        opp_dir, _ = random.choices(pool, weights=ws, k=1)[0]
        if opp_dir.name not in opps:
            opps[opp_dir.name] = load_agent(opp_dir, f"lg_opp_{opp_dir.name}")
        opp = opps[opp_dir.name]
        o_deck = [int(x) for x in (opp_dir / "deck.csv").read_text().split()]

        reset_game_state((trainee, opp))
        t_seat = g % 2
        decks = (t_deck, o_deck) if t_seat == 0 else (o_deck, t_deck)
        obs, sd = game.battle_start(*decks)
        if obs is None:
            continue
        rows = []
        steps = 0
        while obs["current"]["result"] == -1 and steps < 20000:
            seat = obs["current"]["yourIndex"]
            mod = trainee if seat == t_seat else opp
            if mod is trainee:
                trainee.LAST_SEARCH = None
            sel = mod.agent(obs)
            if mod is trainee:
                ls = getattr(trainee, "LAST_SEARCH", None)
                if ls and ls.get("votes"):
                    slim = dict(obs)
                    slim.pop("search_begin_input", None)
                    # snapshot NOW: rows are serialized after the game, and a
                    # shallow dict would alias whatever the engine mutates
                    slim = json.loads(json.dumps(slim))
                    rows.append({"ai": seat, "obs": slim,
                                 "votes": ls["votes"], "act": sel})
            obs = game.battle_select(sel)
            steps += 1
        winner = obs["current"]["result"]
        game.battle_finish()
        if winner not in (0, 1):  # draw / step-cap abort: no signal, no rows
            print(f"w{args.worker_id}: g{g} non-decisive result={winner} "
                  f"steps={steps} vs {opp_dir.name} — skipped", flush=True)
            continue
        won = 1 if winner == t_seat else 0
        rec = state.setdefault(opp_dir.name, {"w": 0, "n": 0})
        rec["w"] += won
        rec["n"] += 1
        for r in rows:
            r["reward"] = 1 if won else -1
            r["opp"] = opp_dir.name
            shard.write(json.dumps(r, separators=(",", ":")) + "\n")
        shard.flush()
        if (g + 1) % 10 == 0:
            rate = (g + 1) / (time.time() - t0) * 3600
            print(f"w{args.worker_id}: {g + 1}/{args.games} "
                  f"({rate:.0f}/hr) last-opp {opp_dir.name} won={won}",
                  flush=True)
    shard.close()
    # Write this worker's DELTA; the parent sums all deltas into the shared
    # state (the old last-writer-wins merge silently dropped 7/8 of games).
    base = json.loads(STATE.read_text()) if STATE.exists() else {}
    delta = {}
    for k, v in state.items():
        b = base.get(k, {"w": 0, "n": 0})
        delta[k] = {"w": v["w"] - b["w"], "n": v["n"] - b["n"]}
    (args.out / f"state_delta_{args.worker_id}.json").write_text(
        json.dumps(delta))
    print(f"w{args.worker_id}: done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainee", type=Path,
                    default=ROOT / "agents" / "ismcts_v2_alakazam")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "league")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--pool", type=Path, default=ROOT / "league_pool.txt")
    args = ap.parse_args()

    if args.worker_id >= 0:
        worker_main(args)
        return

    per = max(1, args.games // args.workers)
    per += per % 2
    procs = []
    for i in range(args.workers):
        procs.append(subprocess.Popen(
            [sys.executable, "-u", __file__, "--trainee", str(args.trainee),
             "--games", str(per), "--seed", str(args.seed + 104729 * i),
             "--out", str(args.out), "--worker-id", str(i),
             "--pool", str(args.pool)],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}))
    fails = sum(p.wait() != 0 for p in procs)
    merged = json.loads(STATE.read_text()) if STATE.exists() else {}
    for f in args.out.glob("state_delta_*.json"):
        for k, v in json.loads(f.read_text()).items():
            m = merged.setdefault(k, {"w": 0, "n": 0})
            m["w"] += max(0, v["w"])
            m["n"] += max(0, v["n"])
        f.unlink()
    STATE.write_text(json.dumps(merged))
    print(f"league run complete: {args.workers}x{per} games, {fails} failures")
    for k, v in sorted(merged.items(),
                       key=lambda kv: kv[1]["w"] / max(1, kv[1]["n"])):
        print(f"  {k:<24} {v['w']:>4}/{v['n']:<4} "
              f"= {v['w'] / max(1, v['n']):.0%}")


if __name__ == "__main__":
    main()
