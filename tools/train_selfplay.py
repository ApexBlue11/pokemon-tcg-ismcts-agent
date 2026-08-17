"""Fine-tune the net on self-play search targets (first AlphaZero iteration).

Usage: python tools/train_selfplay.py [--init models/imitation_v2]
       [--data data/selfplay] [--out models/selfplay_v1] [--epochs 3]

Rows come from tools/selfplay_generate.py: policy target = the root visit
distribution (search-improved, soft), value target = the game's outcome under
strong self-play — the labels that fix what outcome-imitation couldn't.
Split is by shard file (games never span shards, so no same-game leakage).
EOF-truncated shard tails (from abruptly stopped runs) are tolerated.
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "tools"))

from cg import api  # noqa: E402
import ptcg_features as F  # noqa: E402
from train_imitation import Net, evaluate, Shards  # noqa: E402

F.init({c.cardId: c for c in api.all_card_data()},
       {a.attackId: a for a in api.all_attack()})


def load_rows(paths):
    rows = []
    for p in paths:
        try:
            for line in gzip.open(p, "rt", encoding="utf-8"):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        except EOFError:
            pass
    return rows


def encode_rows(rows):
    out = []
    for r in rows:
        obs = r["obs"]
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        if not (2 <= len(opts) <= 32):
            continue
        votes = {int(k): v for k, v in r["votes"].items()}
        tot = sum(votes.values())
        if tot < 8:
            continue
        try:
            enc = F.encode_decision(obs)
        except Exception:
            continue
        pi = np.zeros(len(opts), dtype=np.float32)
        for a, n in votes.items():
            if 0 <= a < len(opts):
                pi[a] = n
        pi /= max(1e-9, pi.sum())
        out.append((enc, pi, float(r["reward"])))
    return out


def batches(data, batch_size, rng):
    order = rng.permutation(len(data))
    for i in range(0, len(order), batch_size):
        chunk = [data[j] for j in order[i:i + batch_size]]
        n_max = max(len(c[1]) for c in chunk)
        B = len(chunk)
        dense = torch.from_numpy(np.stack([c[0]["dense"] for c in chunk]))
        active = torch.from_numpy(np.stack([c[0]["active_ids"] for c in chunk]))
        bag_ids, bag_off = [], []
        for b in range(len(F.BAG_NAMES)):
            ids_cat, offs, pos = [], [], 0
            for c in chunk:
                seg = c[0]["bags"][b]
                offs.append(pos)
                ids_cat.append(seg)
                pos += len(seg)
            bag_ids.append(torch.from_numpy(
                np.concatenate(ids_cat) if pos else np.zeros(0, np.int64)))
            bag_off.append(torch.tensor(offs, dtype=torch.long))
        od = np.zeros((B, n_max, F.OPT_DIM), dtype=np.float32)
        oi = np.zeros((B, n_max), dtype=np.int64)
        mask = np.zeros((B, n_max), dtype=bool)
        pi = np.zeros((B, n_max), dtype=np.float32)
        for bi, (enc, p, _) in enumerate(chunk):
            k = len(p)
            od[bi, :k] = enc["opt_dense"]
            oi[bi, :k] = enc["opt_ids"]
            mask[bi, :k] = True
            pi[bi, :k] = p
        value = torch.tensor([c[2] for c in chunk])
        yield (dense, active, bag_ids, bag_off, torch.from_numpy(od),
               torch.from_numpy(oi), torch.from_numpy(mask),
               torch.from_numpy(pi), value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=str(ROOT / "data" / "selfplay"),
                    help="shard dir, or comma-separated dirs to combine")
    ap.add_argument("--init", type=Path, default=ROOT / "models" / "imitation_v2")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "selfplay_v1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    args = ap.parse_args()

    paths = []
    for d in args.data.split(","):
        paths += sorted(Path(d).glob("*.jsonl.gz"))
    val_paths, train_paths = paths[:1], paths[1:]
    print(f"loading {len(train_paths)} train / {len(val_paths)} val shards")
    train = encode_rows(load_rows(train_paths))
    val = encode_rows(load_rows(val_paths))
    print(f"train rows: {len(train):,}, val rows: {len(val):,}")

    net = Net()
    net.load_state_dict(torch.load(args.init / "model.pt", map_location="cpu"))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)

    def val_metrics():
        net.eval()
        v_sq = v_sign = pol_agree = n = 0
        with torch.no_grad():
            for b in batches(val, 512, np.random.default_rng(1)):
                logits, vp = net(*b[:7])
                pi, value = b[7], b[8]
                v_sq += TF.mse_loss(vp, value, reduction="sum").item()
                v_sign += ((vp > 0) == (value > 0)).sum().item()
                pol_agree += (logits.argmax(1) == pi.argmax(1)).sum().item()
                n += len(value)
        net.train()
        return v_sq / n, v_sign / n, pol_agree / n

    mse, sign, agree = val_metrics()
    print(f"before: value MSE {mse:.3f} sign {sign:.3f} | policy-agree {agree:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    best_mse = float("inf")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        for b in batches(train, args.batch, rng):
            logits, vp = net(*b[:7])
            pi, value = b[7], b[8]
            logp = TF.log_softmax(logits.masked_fill(~b[6], -1e9), dim=1)
            pol_loss = -(pi * logp).sum(1).mean()
            val_loss = TF.mse_loss(vp, value)
            loss = pol_loss + args.value_weight * val_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        mse, sign, agree = val_metrics()
        star = ""
        if mse < best_mse:  # keep only the best-value checkpoint
            best_mse = mse
            torch.save(net.state_dict(), args.out / "model.pt")
            star = " *saved"
        print(f"epoch {ep}: value MSE {mse:.3f} sign {sign:.3f} | "
              f"policy-agree {agree:.3f} | {time.time() - t0:.0f}s{star}")
    print(f"best value MSE {best_mse:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
