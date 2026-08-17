"""Shard an A-vs-B match batch across worker processes and merge results.

Usage:
    python tools/run_parallel_matches.py DIR_A --opponent DIR_B --games 300
        [--workers 6] [--seed 1000]

Each worker is an independent run_local_match.py process (own engine DLL, own
battle state) playing games/workers games with a distinct seed; seats
alternate inside every worker so first-player advantage stays cancelled.
Merged output: pooled win rates with CI, result reasons, and decision-time
stats. Worker logs land in the scratchpad for postmortems.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "tools" / "run_local_match.py"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_worker_log(text: str):
    out = {"wins": {}, "reasons": Counter(), "mean_us": None, "max_ms": 0.0,
           "games": 0}
    for m in re.finditer(r"wins ([AB]:\S+): (\d+)/(\d+)", text):
        label, w, n = m.group(1), int(m.group(2)), int(m.group(3))
        out["wins"][label] = w
        out["games"] = n
    m = re.search(r"result reasons[^:]*: (\{[^}]*\})", text)
    if m:
        out["reasons"].update(ast.literal_eval(m.group(1)))
    m = re.search(r"decision time: mean=(\d+)us max=([\d.]+)ms", text)
    if m:
        out["mean_us"] = int(m.group(1))
        out["max_ms"] = float(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a", type=Path)
    ap.add_argument("--opponent", type=Path, required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    per = args.games // args.workers
    per += per % 2  # even per-worker count keeps seat alternation balanced
    log_dir = Path(tempfile.mkdtemp(prefix="pmatch_"))
    procs = []
    t0 = time.time()
    for i in range(args.workers):
        log = (log_dir / f"worker_{i}.log").open("w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, str(RUNNER), str(args.dir_a),
             "--opponent", str(args.opponent),
             "--games", str(per), "--seed", str(args.seed + 1000 * i)],
            stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        procs.append((p, log))
    fails = 0
    for p, log in procs:
        fails += p.wait() != 0
        log.close()

    wins = Counter()
    reasons = Counter()
    total = 0
    means, maxes = [], []
    for i in range(args.workers):
        text = (log_dir / f"worker_{i}.log").read_text(encoding="utf-8",
                                                       errors="replace")
        w = parse_worker_log(text)
        for label, n in w["wins"].items():
            wins[label] += n
        reasons.update(w["reasons"])
        total += w["games"]
        if w["mean_us"] is not None:
            means.append(w["mean_us"])
            maxes.append(w["max_ms"])

    dt = time.time() - t0
    print(f"=== MERGED ({args.workers} workers, {total} games, "
          f"{dt / 60:.1f} min, {dt / max(1, total):.1f}s/game) ===")
    for label, w in sorted(wins.items()):
        p_hat = w / total
        ci = 1.96 * (p_hat * (1 - p_hat) / total) ** 0.5
        print(f"wins {label}: {w}/{total} = {p_hat:.1%} ± {ci:.1%} (95% CI)")
    print(f"result reasons (1=prizes 2=deck-out 3=no-active 4=effect): "
          f"{dict(reasons)}")
    if means:
        print(f"decision time: mean~{sum(means) / len(means) / 1000:.0f}ms "
              f"max={max(maxes):.0f}ms")
    print(f"worker logs: {log_dir}")
    if fails:
        print(f"WARNING: {fails} worker(s) exited nonzero")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
