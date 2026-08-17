"""Deck-choice gauntlet: every contender deck against the whole field.

A deck that beats one opponent but folds to the field is a trap — this runs
the full matrix and reports per-matchup and field-average win rates, so the
submission deck is chosen on breadth, not a single lucky pairing.

Usage:
    python tools/deck_gauntlet.py --contenders agents/a agents/b
        --field agents/sbc_x agents/sbc_y ... [--games 102] [--workers 6]

Prints a matchup matrix; writes the raw table to data/deck_gauntlet.json.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "tools" / "run_parallel_matches.py"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_cell(contender: Path, opponent: Path, games: int, workers: int,
             seed: int):
    out = subprocess.run(
        [sys.executable, str(RUNNER), str(contender), "--opponent",
         str(opponent), "--games", str(games), "--workers", str(workers),
         "--seed", str(seed)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = out.stdout or ""
    m = re.search(rf"wins A:{re.escape(contender.name)}: (\d+)/(\d+)", text)
    if not m:
        return None
    wins, total = int(m.group(1)), int(m.group(2))
    reasons = {}
    r = re.search(r"result reasons[^:]*: (\{[^}]*\})", text)
    if r:
        try:
            reasons = json.loads(r.group(1).replace("'", '"'))
        except Exception:
            pass
    return {"wins": wins, "games": total, "rate": wins / max(1, total),
            "reasons": reasons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contenders", type=Path, nargs="+", required=True)
    ap.add_argument("--field", type=Path, nargs="+", required=True)
    ap.add_argument("--games", type=int, default=102)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "deck_gauntlet.json")
    ap.add_argument("--resume", action="store_true",
                    help="reload --out and skip cells already measured")
    args = ap.parse_args()

    # A cell costs 10-80 minutes, so finished work must survive a crash or a
    # machine shutdown: the table is flushed after EVERY cell, and --resume
    # reloads it and skips cells already measured. Writing only at the end
    # cost two hours of completed cells on 2026-07-26.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = {}
    if args.resume and args.out.exists():
        try:
            table = json.loads(args.out.read_text(encoding="utf-8"))
            n_done = sum(1 for r in table.values() for v in r.values() if v)
            print(f"resume: {args.out} has {n_done} finished cells", flush=True)
        except Exception:
            table = {}

    def flush():
        args.out.write_text(json.dumps(table, indent=1), encoding="utf-8")

    t0 = time.time()
    for ci, c in enumerate(args.contenders):
        table.setdefault(c.name, {})
        for fi, f in enumerate(args.field):
            if c.resolve() == f.resolve():
                continue
            if args.resume and table[c.name].get(f.name):
                print(f"[ cached] {c.name} vs {f.name}: "
                      f"{table[c.name][f.name]['rate']:.1%}", flush=True)
                continue
            # same seed per field slot across contenders = paired comparison
            res = run_cell(c, f, args.games, args.workers,
                           args.seed + 1000 * fi)
            table[c.name][f.name] = res
            flush()
            rate = f"{res['rate']:.1%}" if res else "FAILED"
            print(f"[{time.time() - t0:6.0f}s] {c.name} vs {f.name}: {rate}",
                  flush=True)
    flush()

    names = [f.name for f in args.field]
    print(f"\n{'contender':<24}" + "".join(f"{n[:11]:>13}" for n in names)
          + f"{'FIELD AVG':>12}{'WORST':>10}")
    for c in args.contenders:
        row = table.get(c.name, {})
        cells = []
        rates = []
        for n in names:
            r = row.get(n)
            cells.append(f"{r['rate']:>12.1%}" if r else f"{'—':>12}")
            if r:
                rates.append(r["rate"])
        avg = sum(rates) / max(1, len(rates))
        print(f"{c.name:<24}" + "".join(cells)
              + f"{avg:>12.1%}{min(rates) if rates else 0:>10.1%}")
    print("\nField average = mean win rate across matchups (breadth). "
          "Worst = the matchup that would sink a ladder run.")


if __name__ == "__main__":
    main()
