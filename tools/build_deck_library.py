"""Build a deck library from every deck seen in harvested replays.

Usage: python tools/build_deck_library.py [--out decks/library.json]

Output: {"decks": [{"ids": [...60...], "count": n_sightings,
                    "best_rank": r_or_null}]}, sorted by count desc.
Consumed by the ISMCTS determinizer (sampling prior over opponent decks).
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", type=Path, default=ROOT / "data" / "harvest")
    ap.add_argument("--out", type=Path, default=ROOT / "decks" / "library.json")
    args = ap.parse_args()

    seen = defaultdict(lambda: {"count": 0, "best_rank": None})
    n_eps = 0
    for path in sorted(args.harvest.glob("episode-*.jsonl.gz")):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                meta = json.loads(f.readline())
        except Exception:
            continue
        if meta.get("kind") != "meta":
            continue
        n_eps += 1
        ranks = meta.get("ranks") or [None, None]
        for ai, deck in enumerate(meta.get("decks") or []):
            if not deck or len(deck) != 60:
                continue
            key = tuple(sorted(deck))
            e = seen[key]
            e["count"] += 1
            r = ranks[ai] if ai < len(ranks) else None
            if r is not None and (e["best_rank"] is None or r < e["best_rank"]):
                e["best_rank"] = r

    decks = [{"ids": list(k), "count": v["count"], "best_rank": v["best_rank"]}
             for k, v in seen.items()]
    decks.sort(key=lambda d: -d["count"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"decks": decks}))
    total = sum(d["count"] for d in decks)
    print(f"{n_eps} episodes -> {len(decks)} unique decks "
          f"({total} sightings); top deck seen {decks[0]['count']}x; "
          f"{args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
