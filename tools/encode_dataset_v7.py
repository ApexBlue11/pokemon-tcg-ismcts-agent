"""Encode harvested decisions into v7 npz shards WITH history tokens, exact
draw features, and the Bayesian family-belief vector.

Same filtering as encode_dataset (single-pick, rank window, 2..32 options),
plus per-episode accumulation of the log stream (history) and per-decision
draw odds (from the acting side's known deck in meta.decks) and belief
(family posterior from the opponent's revealed cards vs the deck library).

Usage: python tools/encode_dataset_v7.py [--max-rank 100] [--out data/enc_v7]
       [--limit-episodes N] [--opponent] [--oracle]
`--opponent` keeps the OPPONENT side's rows (population model training).
"""

import argparse
import gzip
import json
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "lib"))

from cg import api  # noqa: E402
import ptcg_features as F  # noqa: E402
import ptcg_features_v7 as V7  # noqa: E402

F.init({c.cardId: c for c in api.all_card_data()},
       {a.attackId: a for a in api.all_attack()})

# --- belief: family posterior from the deck library ------------------------
_FAMILY_KEYS = (("archaludon", "Archaludon"), ("crustle", "Crustle"),
                ("lucario", "Lucario"), ("rocket", "Team Rocket"),
                ("grimmsnarl", "Grimmsnarl"), ("dragapult", "Dragapult"),
                ("alakazam", "Alakazam"), ("bellibolt", "Bellibolt"))
_FAMS = [k for k, _ in _FAMILY_KEYS] + ["other"]   # 9 families
_CARDS = {c.cardId: c for c in api.all_card_data()}


def _family_of(ids):
    pk = Counter()
    for cid in ids:
        c = _CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    sig = "/".join(n for n, cnt in pk.most_common(3) if cnt >= 3)
    for slug, key in _FAMILY_KEYS:
        if key in sig:
            return slug
    return "other"


_LIBRARY = []
try:
    lib = json.loads((ROOT / "decks" / "library.json").read_text(encoding="utf-8"))
    for d in lib["decks"]:
        _LIBRARY.append({"counter": Counter(d["ids"]),
                         "count": max(1, d.get("count") or 1),
                         "fam": _family_of(d["ids"])})
except Exception:
    _LIBRARY = []


def _visible_opp(opp):
    out = []
    for pk in (opp.get("active") or []) + (opp.get("bench") or []):
        if pk:
            out.append(pk["id"])
            for k in ("energyCards", "tools", "preEvolution"):
                out += [c["id"] for c in (pk.get(k) or []) if c]
    out += [c["id"] for c in (opp.get("discard") or []) if c]
    return out


def belief_vector(opp):
    """10-dim: 9 family masses (Bayesian, hypergeometric likelihood) + top
    confidence. Zeros if the library is missing or nothing revealed."""
    v = np.zeros(V7._BELIEF_DIM, dtype=np.float32)
    if not _LIBRARY:
        return v
    rev = Counter(_visible_opp(opp))
    import math
    logws, fams = [], []
    for d in _LIBRARY:
        dc = d["counter"]
        if not all(dc.get(c, 0) >= n for c, n in rev.items()):
            continue
        lw = math.log(d["count"])
        for c, k in rev.items():
            lw += math.log(math.comb(dc[c], k))
        logws.append(lw)
        fams.append(d["fam"])
    if not logws:
        return v
    mx = max(logws)
    mass = Counter()
    tot = 0.0
    for lw, fam in zip(logws, fams):
        w = math.exp(lw - mx)
        mass[fam] += w
        tot += w
    if tot <= 0:
        return v
    for i, fam in enumerate(_FAMS):
        v[i] = mass.get(fam, 0.0) / tot
    v[9] = max(v[:9])                     # top-family confidence
    return v


class V7Writer:
    KEYS_1D = ("target", "won", "value")

    def __init__(self, out_dir, name, cap=8192):
        self.dir, self.name, self.cap = out_dir, name, cap
        self.n = 0
        self.reset()

    def reset(self):
        self.dense, self.active = [], []
        self.bag_ids = [[] for _ in F.BAG_NAMES]
        self.bag_off = [[0] for _ in F.BAG_NAMES]
        self.od, self.oi, self.oo = [], [], [0]
        self.hist_ids, self.hist_dense, self.hist_mask = [], [], []
        self.draw, self.belief = [], []
        self.target, self.won, self.value = [], [], []

    def add(self, enc, target, won, value):
        self.dense.append(enc["dense"])
        self.active.append(enc["active_ids"])
        for b, ids in enumerate(enc["bags"][:len(F.BAG_NAMES)]):
            self.bag_ids[b].append(ids)
            self.bag_off[b].append(self.bag_off[b][-1] + len(ids))
        self.od.append(enc["opt_dense"])
        self.oi.append(enc["opt_ids"])
        self.oo.append(self.oo[-1] + len(enc["opt_ids"]))
        self.hist_ids.append(enc["hist_ids"])
        self.hist_dense.append(enc["hist_dense"])
        self.hist_mask.append(enc["hist_mask"])
        self.draw.append(enc["draw_feats"])
        self.belief.append(enc["belief"])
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
               "hist_ids": np.stack(self.hist_ids),
               "hist_dense": np.stack(self.hist_dense),
               "hist_mask": np.stack(self.hist_mask),
               "draw_feats": np.stack(self.draw),
               "belief": np.stack(self.belief),
               "target": np.array(self.target, dtype=np.int64),
               "won": np.array(self.won, dtype=np.int8),
               "value": np.array(self.value, dtype=np.float32)}
        for b, nm in enumerate(F.BAG_NAMES):
            out[f"bag_{nm}"] = (np.concatenate(self.bag_ids[b])
                                if self.bag_off[b][-1] else np.zeros(0, np.int64))
            out[f"bagoff_{nm}"] = np.array(self.bag_off[b], dtype=np.int64)
        np.savez_compressed(self.dir / f"{self.name}_{self.n:04d}.npz", **out)
        self.n += 1
        self.reset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", type=Path, default=ROOT / "data" / "harvest")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "enc_v7")
    ap.add_argument("--max-rank", type=int, default=100)
    ap.add_argument("--min-rank", type=int, default=1)
    ap.add_argument("--limit-episodes", type=int, default=0)
    ap.add_argument("--opponent", action="store_true",
                    help="keep the non-winner-weighted OPPONENT-side rows")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    W = {"train": V7Writer(args.out, "train"), "val": V7Writer(args.out, "val")}
    stats = Counter()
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
        decks = meta.get("decks") or [None, None]
        ranks = meta.get("ranks") or [None, None]
        rewards = meta.get("rewards") or [None, None]
        split = "val" if zlib.crc32(path.stem.encode()) % 20 == 0 else "train"
        stats["episodes"] += 1
        # PER-SIDE log streams. Each side's own observations already carry BOTH
        # players' actions (verified: ai=0 sees ~151 own + ~127 opponent
        # events), so one stream is a complete history. Merging both sides into
        # a single list — as this did before 2026-07-26 — roughly doubled the
        # event count with reordered near-duplicates from the other
        # perspective, which NO agent can reproduce at runtime from its own
        # observations. That train/serve skew matters: history is the net's
        # largest input (-2.87pp top-1 when ablated), and the 16-token window
        # spanned ~8 real actions in training vs 16 at runtime.
        events = {}
        for row in rows[1:]:
            if row.get("kind") != "decision":
                continue
            ai = row["ai"]
            obs = row["obs"]
            ev = events.setdefault(ai, [])
            ev += (obs.get("logs") or [])       # grow history in step order
            rank = ranks[ai]
            if rank is None or rank > args.max_rank or rank < args.min_rank:
                continue
            sel = obs.get("select") or {}
            if not (sel.get("minCount") == 1 and sel.get("maxCount") == 1):
                continue
            opts = sel.get("option") or []
            act = row.get("act") or []
            if not (2 <= len(opts) <= 32) or len(act) != 1:
                continue
            if not (0 <= act[0] < len(opts)):
                continue
            cur = obs.get("current") or {}
            me_i = cur.get("yourIndex") or 0
            opp = (cur.get("players") or [{}, {}])[1 - me_i]
            try:
                enc = V7.encode_decision_v7(
                    obs, my_deck=decks[ai], history_events=ev,
                    opp_belief=belief_vector(opp))
            except Exception:
                stats["enc_err"] += 1
                continue
            won = 1 if rewards[ai] == 1 else 0
            W[split].add(enc, act[0], won, 1.0 if won else -1.0)
            stats["rows"] += 1
        if stats["episodes"] % 500 == 0:
            print(f"  {stats['episodes']} eps, {stats['rows']} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)
    for w in W.values():
        w.flush()
    print(f"done: {dict(stats)} in {time.time() - t0:.0f}s -> {args.out}")
    print(f"shards train={W['train'].n} val={W['val'].n}")


if __name__ == "__main__":
    main()
