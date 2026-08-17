"""Progress report for the replay harvest. Safe to run anytime.

Usage: python tools/harvest_status.py [--target 30000]

Reads data/harvest/manifest.csv + file mtimes: totals, harvest rate over the
last hour, and ETA to the target episode count at that rate.
"""

import argparse
import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "harvest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=30000)
    args = ap.parse_args()

    mpath = OUT / "manifest.csv"
    if not mpath.exists():
        print("no harvest yet")
        return
    rows = list(csv.DictReader(mpath.open(encoding="utf-8")))
    total_dec = sum(int(r["decisions"]) for r in rows)
    total_mb = sum(int(r["bytes"]) for r in rows) / 1e6

    now = time.time()
    mtimes = [p.stat().st_mtime for p in OUT.glob("episode-*.jsonl.gz")]
    last_hr = sum(1 for m in mtimes if now - m < 3600)
    last_10m = sum(1 for m in mtimes if now - m < 600)
    newest = max(mtimes) if mtimes else 0

    print(f"episodes:  {len(rows):>7,} / {args.target:,} "
          f"({100 * len(rows) / args.target:.1f}%)")
    print(f"decisions: {total_dec:>7,}  (~{total_dec / max(1, len(rows)):.0f}/episode)")
    print(f"size:      {total_mb:>7.1f} MB")
    print(f"rate:      {last_hr}/hour  ({last_10m} in last 10 min)")
    if newest:
        idle = now - newest
        state = "RUNNING" if idle < 300 else f"IDLE {idle / 60:.0f} min"
        print(f"state:     {state}")
    if last_hr > 0 and len(rows) < args.target:
        eta_h = (args.target - len(rows)) / last_hr
        print(f"ETA:       ~{eta_h:.1f} h at current rate")


if __name__ == "__main__":
    main()
