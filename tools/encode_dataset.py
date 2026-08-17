"""Encode harvested decisions into npz training shards.

Usage: python tools/encode_dataset.py [--max-rank 100] [--out data/encoded]
       [--limit-episodes N]

Keeps decisions where: the acting side's team rank <= --max-rank, the select
is single-pick (minCount == maxCount == 1), and 2..32 options. Both winners
and losers are kept (`won` flag stored) — the trainer weights policy loss by
winner, while the value head needs both outcomes. Split is by episode
(hash % 20 == 0 -> val) so no game leaks across train/val.
"""

import argparse
import gzip
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "lib"))

from cg import api  # noqa: E402
import ptcg_features as F  # noqa: E402

F.init({c.cardId: c for c in api.all_card_data()},
       {a.attackId: a for a in api.all_attack()})

_CARDS = {c.cardId: c for c in api.all_card_data()}


def archetype_of(deck):
    """Top-3 Pokémon (>=3 copies) signature, same convention as the ladder
    diagnosis — substring-matching this gives archetype-FAMILY filtering."""
    from collections import Counter
    pk = Counter()
    for cid in deck or []:
        c = _CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    return "/".join(n for n, cnt in pk.most_common(3) if cnt >= 3) or "?"


class ShardWriter:
    def __init__(self, out_dir: Path, name: str, cap: int = 8192,
                 bag_names=F.BAG_NAMES):
        self.dir = out_dir
        self.name = name
        self.cap = cap
        self.bag_names = tuple(bag_names)
        self.n_shard = 0
        self.reset()

    def reset(self):
        self.dense, self.active = [], []
        self.bag_ids = [[] for _ in self.bag_names]
        self.bag_off = [[] for _ in self.bag_names]
        self.bag_pos = [0] * len(self.bag_names)
        self.od, self.oi, self.oo = [], [], [0]
        self.target, self.won, self.value = [], [], []

    def add(self, enc, target, won, value):
        self.dense.append(enc["dense"])
        self.active.append(enc["active_ids"])
        for b, ids in enumerate(enc["bags"]):
            self.bag_off[b].append(self.bag_pos[b])
            self.bag_ids[b].append(ids)
            self.bag_pos[b] += len(ids)
        self.od.append(enc["opt_dense"])
        self.oi.append(enc["opt_ids"])
        self.oo.append(self.oo[-1] + len(enc["opt_ids"]))
        self.target.append(target)
        self.won.append(won)
        self.value.append(value)
        if len(self.target) >= self.cap:
            self.flush()

    def flush(self):
        if not self.target:
            return
        out = {"dense": np.stack(self.dense),
               "active_ids": np.stack(self.active),
               "opt_dense": np.concatenate(self.od),
               "opt_ids": np.concatenate(self.oi),
               "opt_off": np.array(self.oo, dtype=np.int64),
               "target": np.array(self.target, dtype=np.int64),
               "won": np.array(self.won, dtype=np.int8),
               "value": np.array(self.value, dtype=np.float32)}
        for b, nm in enumerate(self.bag_names):
            out[f"bag_{nm}"] = (np.concatenate(self.bag_ids[b])
                                if self.bag_pos[b] else np.zeros(0, np.int64))
            out[f"bagoff_{nm}"] = np.array(self.bag_off[b] + [self.bag_pos[b]],
                                           dtype=np.int64)
        path = self.dir / f"{self.name}_{self.n_shard:04d}.npz"
        np.savez_compressed(path, **out)
        self.n_shard += 1
        self.reset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", type=Path, default=ROOT / "data" / "harvest")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "encoded")
    ap.add_argument("--max-rank", type=int, default=100)
    ap.add_argument("--min-rank", type=int, default=1)
    ap.add_argument("--limit-episodes", type=int, default=0)
    ap.add_argument("--oracle", action="store_true",
                    help="attach the opponent's true hand (reconstructed from "
                         "their most recent observation) as a 6th bag")
    ap.add_argument("--archetype", type=str, default=None,
                    help="keep only decisions where the ACTING side's deck "
                         "archetype contains this substring (case-insensitive)"
                         " — cuts per-archetype behavior-clone datasets")
    args = ap.parse_args()

    bag_names = list(F.BAG_NAMES) + ([F.ORACLE_BAG] if args.oracle else [])
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {"train": ShardWriter(args.out, "train", bag_names=bag_names),
               "val": ShardWriter(args.out, "val", bag_names=bag_names)}
    stats = {"episodes": 0, "rows": 0, "skipped_multi": 0, "skipped_rank": 0}
    t0 = time.time()

    files = sorted(args.harvest.glob("episode-*.jsonl.gz"))
    if args.limit_episodes:
        files = files[:args.limit_episodes]
    for path in files:
        try:
            rows = [json.loads(l) for l in
                    gzip.open(path, "rt", encoding="utf-8")]
        except Exception:
            continue
        if not rows or rows[0].get("kind") != "meta":
            continue
        meta = rows[0]
        ranks = meta.get("ranks") or [None, None]
        rewards = meta.get("rewards") or [None, None]
        side_arch = None
        if args.archetype:
            decks = meta.get("decks") or [None, None]
            side_arch = [archetype_of(decks[0]).lower(),
                         archetype_of(decks[1]).lower()]
            if args.archetype.lower() not in side_arch[0] \
                    and args.archetype.lower() not in side_arch[1]:
                continue  # neither side pilots the family: skip the file fast
        ep_id = path.stem
        # crc32, not hash(): python str hashing is salted per process, which
        # would re-split (and leak) on any future incremental encode run.
        split = "val" if zlib.crc32(ep_id.encode()) % 20 == 0 else "train"
        stats["episodes"] += 1
        # Rows are in step order: each side's hand, as of its latest decision,
        # is the oracle's "hidden info" for the other side's decisions.
        latest_hand = {0: [], 1: []}
        for row in rows[1:]:
            if row.get("kind") != "decision":
                continue
            ai = row["ai"]
            obs = row["obs"]
            me_ps = (obs.get("current") or {}).get("players", [{}, {}])[
                (obs.get("current") or {}).get("yourIndex") or 0]
            if me_ps.get("hand") is not None:
                latest_hand[ai] = [c.get("id") or 0
                                   for c in me_ps["hand"] if c]
            rank = ranks[ai]
            if rank is None or rank > args.max_rank or rank < args.min_rank:
                stats["skipped_rank"] += 1
                continue
            if side_arch is not None \
                    and args.archetype.lower() not in side_arch[ai]:
                continue  # the OTHER side pilots the family, not this one
            sel = obs.get("select") or {}
            if not (sel.get("minCount") == 1 and sel.get("maxCount") == 1):
                stats["skipped_multi"] += 1
                continue
            opts = sel.get("option") or []
            act = row.get("act") or []
            if not (2 <= len(opts) <= 32) or len(act) != 1:
                continue
            if not (0 <= act[0] < len(opts)):
                continue
            try:
                enc = F.encode_decision(
                    obs, oracle_hand=latest_hand[1 - ai] if args.oracle
                    else None)
            except Exception:
                continue
            won = 1 if rewards[ai] == 1 else 0
            value = 1.0 if won else -1.0
            writers[split].add(enc, act[0], won, value)
            stats["rows"] += 1
        if stats["episodes"] % 500 == 0:
            print(f"  {stats['episodes']} episodes, {stats['rows']} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)
    for w in writers.values():
        w.flush()
    print(f"done: {stats} in {time.time() - t0:.0f}s")
    print(f"shards: train={writers['train'].n_shard} "
          f"val={writers['val'].n_shard} -> {args.out}")


if __name__ == "__main__":
    main()
