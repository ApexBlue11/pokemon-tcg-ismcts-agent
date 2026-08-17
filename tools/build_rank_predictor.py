"""Rank-band predictor: guess an opponent's strength from PUBLIC behavior.

Usage: python tools/build_rank_predictor.py

For every side in every harvested episode, compute a fingerprint from things
an opponent could observe in-game (executed actions, hand counts, tempo — no
hidden info), then train a small classifier: rank band 0 (<=100),
1 (101-600), 2 (>600). Built for later integration into the opponent model
(condition the behavior net on inferred strength); not wired into any agent
yet — kept for testing, per plan.
"""

import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF

ROOT = Path(__file__).resolve().parent.parent
OT_NAMES = {7: "play", 8: "attach", 9: "evolve", 10: "ability", 12: "retreat",
            13: "attack", 14: "end"}


def fingerprint(rows, ai):
    """Public behavioral features for side `ai` from its decision rows."""
    counts = {k: 0 for k in OT_NAMES.values()}
    n_dec = 0
    first_attack = 0
    turns = 0
    hand_sum = hand_n = 0
    for r in rows:
        if r.get("kind") != "decision" or r["ai"] != ai:
            continue
        obs = r["obs"]
        cur = obs.get("current") or {}
        turns = max(turns, cur.get("turn") or 0)
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        act = r.get("act") or []
        me = (cur.get("players") or [{}, {}])[cur.get("yourIndex") or 0]
        if me.get("handCount") is not None:
            hand_sum += me["handCount"]
            hand_n += 1
        n_dec += 1
        if len(act) == 1 and act[0] < len(opts):
            t = opts[act[0]].get("type")
            nm = OT_NAMES.get(t)
            if nm:
                counts[nm] += 1
                if nm == "attack" and not first_attack:
                    first_attack = cur.get("turn") or 0
    if n_dec < 10:
        return None
    tt = max(1, turns)
    return [counts[k] / tt for k in sorted(counts)] + [
        first_attack / 30.0, turns / 50.0, n_dec / 150.0,
        (hand_sum / max(1, hand_n)) / 12.0]


def band(rank):
    if rank is None:
        return 2
    return 0 if rank <= 100 else (1 if rank <= 600 else 2)


def main():
    X, y, splits = [], [], []
    for p in sorted((ROOT / "data" / "harvest").glob("episode-*.jsonl.gz")):
        try:
            rows = [json.loads(l) for l in gzip.open(p, "rt", encoding="utf-8")]
        except Exception:
            continue
        if not rows or rows[0].get("kind") != "meta":
            continue
        ranks = rows[0].get("ranks") or [None, None]
        split = zlib.crc32(p.stem.encode()) % 20 == 0
        for ai in (0, 1):
            f = fingerprint(rows, ai)
            if f is None:
                continue
            X.append(f)
            y.append(band(ranks[ai]))
            splits.append(split)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    val = np.array(splits)
    print(f"sides: {len(y):,} | band counts: {np.bincount(y)} | "
          f"features: {X.shape[1]}")

    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(X[~val]), torch.from_numpy(y[~val])
    Xv, yv = torch.from_numpy(X[val]), torch.from_numpy(y[val])
    # Heavy class imbalance (harvest is top-heavy): weight inversely.
    freq = np.bincount(y[~val], minlength=3).astype(np.float32)
    w = torch.from_numpy(freq.sum() / (3 * np.maximum(freq, 1)))
    for ep in range(300):
        idx = torch.randperm(len(yt))
        for i in range(0, len(idx), 512):
            b = idx[i:i + 512]
            loss = TF.cross_entropy(net(Xt[b]), yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xv).argmax(1)
        acc = (pred == yv).float().mean().item()
        maj = np.bincount(y[val]).max() / max(1, val.sum())
        print(f"val accuracy: {acc:.3f} (majority baseline {maj:.3f})")
        for b in range(3):
            m = yv == b
            if m.sum():
                rec = (pred[m] == b).float().mean().item()
                print(f"  band {b}: n={m.sum().item():>5} recall {rec:.3f}")
    out = ROOT / "models" / "rank_predictor"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / "model.pt")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
