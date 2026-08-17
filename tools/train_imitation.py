"""Train the imitation policy/value net on encoded shards.

Usage: python tools/train_imitation.py [--epochs 3] [--batch 256] [--lr 1e-3]
       [--data data/encoded] [--out models/imitation_v1] [--frac 1.0]

Model: one shared card embedding feeds bag-sums (hand/discards/boards),
active-Pokémon ids, and per-option resolved cards. The policy head scores
(state, option) pairs — softmax over however many options a decision has;
the value head predicts the game outcome from the state vector alone.
Policy loss counts winners' moves only (losers still train the value head).

Reports held-out top-1 accuracy (all rows / MAIN-context rows), value sign
accuracy, and baselines (uniform, majority-option-type).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF

ROOT = Path(__file__).resolve().parent.parent
DENSE_DIM, OPT_DIM, EMB = 98, 31, 32
BAGS = ("my_hand", "my_discard", "opp_discard", "my_board", "opp_board")


class Shards:
    """All shards resident as numpy; batches materialize as torch tensors."""

    def __init__(self, paths, frac=1.0, seed=0):
        self.rows = []  # (shard_idx, row_idx)
        self.data = []
        rng = np.random.default_rng(seed)
        for si, p in enumerate(paths):
            d = dict(np.load(p))
            self.data.append(d)
            n = len(d["target"])
            keep = rng.random(n) < frac
            self.rows += [(si, ri) for ri in range(n) if keep[ri]]
        # Oracle datasets carry a 6th bag (opponent's true hand).
        self.bag_names = list(BAGS)
        if self.data and "bagoff_opp_hand_true" in self.data[0]:
            self.bag_names.append("opp_hand_true")

    def __len__(self):
        return len(self.rows)

    def batch(self, idxs):
        ds = [self.data[self.rows[i][0]] for i in idxs]
        rs = [self.rows[i][1] for i in idxs]
        dense = torch.from_numpy(np.stack(
            [d["dense"][r] for d, r in zip(ds, rs)]))
        active = torch.from_numpy(np.stack(
            [d["active_ids"][r] for d, r in zip(ds, rs)]))
        bag_ids, bag_off = [], []
        for nm in self.bag_names:
            ids_cat, offs, pos = [], [], 0
            for d, r in zip(ds, rs):
                o = d[f"bagoff_{nm}"]
                seg = d[f"bag_{nm}"][o[r]:o[r + 1]]
                offs.append(pos)
                ids_cat.append(seg)
                pos += len(seg)
            bag_ids.append(torch.from_numpy(
                np.concatenate(ids_cat) if pos else np.zeros(0, np.int64)))
            bag_off.append(torch.tensor(offs, dtype=torch.long))
        opt_slices = []
        for d, r in zip(ds, rs):
            oo = d["opt_off"]
            opt_slices.append((d["opt_dense"][oo[r]:oo[r + 1]],
                               d["opt_ids"][oo[r]:oo[r + 1]]))
        n_max = max(len(s[1]) for s in opt_slices)
        B = len(idxs)
        od = np.zeros((B, n_max, OPT_DIM), dtype=np.float32)
        oi = np.zeros((B, n_max), dtype=np.int64)
        mask = np.zeros((B, n_max), dtype=bool)
        for b, (dvec, ivec) in enumerate(opt_slices):
            k = len(ivec)
            od[b, :k] = dvec
            oi[b, :k] = ivec
            mask[b, :k] = True
        target = torch.tensor([d["target"][r] for d, r in zip(ds, rs)],
                              dtype=torch.long)
        won = torch.tensor([float(d["won"][r]) for d, r in zip(ds, rs)])
        value = torch.tensor([d["value"][r] for d, r in zip(ds, rs)])
        return (dense, active, bag_ids, bag_off, torch.from_numpy(od),
                torch.from_numpy(oi), torch.from_numpy(mask), target, won,
                value)


class Net(nn.Module):
    def __init__(self, n_bags=len(BAGS), hidden=256, emb=EMB):
        super().__init__()
        self.n_bags = n_bags
        self.emb = nn.Embedding(1300, emb, padding_idx=0)
        state_in = DENSE_DIM + 2 * emb + n_bags * emb
        self.state = nn.Sequential(
            nn.Linear(state_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.opt = nn.Sequential(nn.Linear(OPT_DIM + emb, 64), nn.ReLU())
        self.scorer = nn.Sequential(
            nn.Linear(hidden + 64, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1))
        self.value = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def state_vec(self, dense, active, bag_ids, bag_off):
        parts = [dense, self.emb(active).flatten(1)]
        for ids, off in zip(bag_ids, bag_off):
            parts.append(TF.embedding_bag(ids, self.emb.weight, off,
                                          mode="sum", padding_idx=0))
        return self.state(torch.cat(parts, dim=1))

    def forward(self, dense, active, bag_ids, bag_off, od, oi, mask):
        # Nets consume exactly their configured bag count, so a 5-bag student
        # trains/evaluates directly on 6-bag oracle shards.
        bag_ids, bag_off = bag_ids[:self.n_bags], bag_off[:self.n_bags]
        s = self.state_vec(dense, active, bag_ids, bag_off)   # [B,256]
        o = self.opt(torch.cat([od, self.emb(oi)], dim=2))    # [B,N,64]
        s_exp = s.unsqueeze(1).expand(-1, o.shape[1], -1)
        logits = self.scorer(torch.cat([s_exp, o], dim=2)).squeeze(2)
        logits = logits.masked_fill(~mask, -1e9)
        return logits, self.value(s).squeeze(1)


def evaluate(net, shards, batch_size=512):
    net.eval()
    correct = tot = 0
    main_correct = main_tot = 0
    v_correct = v_tot = 0
    uni = 0.0
    with torch.no_grad():
        order = np.arange(len(shards))
        for i in range(0, len(order), batch_size):
            b = shards.batch(order[i:i + batch_size])
            logits, val = net(*b[:7])
            target, won, value = b[7], b[8], b[9]
            pred = logits.argmax(1)
            correct += (pred == target).sum().item()
            tot += len(target)
            # MAIN context = dense one-hot index 36 (14+10+5+5+2 = 36 -> ctx 0)
            is_main = b[0][:, 36] > 0.5
            main_correct += (pred[is_main] == target[is_main]).sum().item()
            main_tot += is_main.sum().item()
            v_correct += ((val > 0) == (value > 0)).sum().item()
            v_tot += len(value)
            uni += (1.0 / b[6].sum(1).float()).sum().item()
    return (correct / max(1, tot), main_correct / max(1, main_tot),
            v_correct / max(1, v_tot), uni / max(1, tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "encoded")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "imitation_v1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loser-weight", type=float, default=0.0,
                    help="policy-loss weight for losing sides (1.0 = behavior "
                         "model: imitate everyone; 0.0 = winners only)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--init", type=Path, default=None,
                    help="model.pt to warm-start from (fine-tuning)")
    ap.add_argument("--oracle", action="store_true",
                    help="use all bags in the shards (incl. opponent true "
                         "hand) — trains the full-information teacher")
    ap.add_argument("--teacher", type=Path, default=None,
                    help="distill from this oracle checkpoint (soft targets)")
    ap.add_argument("--alpha", type=float, default=0.7,
                    help="distillation: weight of KL-to-teacher vs hard CE")
    ap.add_argument("--tau", type=float, default=2.0,
                    help="distillation temperature")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train = Shards(sorted(args.data.glob("train_*.npz")), args.frac, args.seed)
    val = Shards(sorted(args.data.glob("val_*.npz")))
    print(f"train rows: {len(train):,} (frac={args.frac}), val: {len(val):,}")

    n_bags = len(train.bag_names) if args.oracle else len(BAGS)
    net = Net(n_bags, hidden=args.hidden, emb=args.emb)
    if args.init is not None:
        # Warm-start (e.g. family clones fine-tuned from the full-population
        # opponent net: from-scratch family training measurably loses the
        # base corpus's knowledge). Dims must match the checkpoint.
        net.load_state_dict(torch.load(args.init, map_location="cpu"))
        print(f"initialized from {args.init}")
    teacher = None
    if args.teacher is not None:
        teacher = Net(len(train.bag_names))  # oracle sees every bag
        teacher.load_state_dict(torch.load(args.teacher / "model.pt",
                                           map_location="cpu"))
        teacher.eval()
        print(f"distilling from {args.teacher} "
              f"(alpha={args.alpha}, tau={args.tau})")
    n_params = sum(p.numel() for p in net.parameters())
    print(f"params: {n_params:,} (bags={n_bags})")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    acc, main_acc, vacc, uni = evaluate(net, val)
    print(f"epoch 0 (untrained): val acc {acc:.3f} | MAIN {main_acc:.3f} | "
          f"value {vacc:.3f} | uniform baseline {uni:.3f}")

    best = 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        net.train()
        order = np.random.default_rng(args.seed + ep).permutation(len(train))
        t0 = time.time()
        run_loss = 0.0
        for i in range(0, len(order), args.batch):
            b = train.batch(order[i:i + args.batch])
            logits, val_pred = net(*b[:7])
            target, won, value = b[7], b[8], b[9]
            ce = TF.cross_entropy(logits, target, reduction="none")
            w = won + args.loser_weight * (1.0 - won)
            pol_loss = (ce * w).sum() / w.sum().clamp(min=1)
            if teacher is not None:
                with torch.no_grad():
                    t_logits, _ = teacher(*b[:7])
                kl = TF.kl_div(
                    TF.log_softmax(logits / args.tau, dim=1),
                    TF.softmax(t_logits / args.tau, dim=1),
                    reduction="batchmean") * (args.tau ** 2)
                pol_loss = args.alpha * kl + (1 - args.alpha) * pol_loss
            val_loss = TF.mse_loss(val_pred, value)
            loss = pol_loss + 0.5 * val_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item()
            if (i // args.batch) % 200 == 199:
                print(f"  ep{ep} step {i // args.batch + 1}: "
                      f"loss {run_loss / 200:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                run_loss = 0.0
        acc, main_acc, vacc, uni = evaluate(net, val)
        print(f"epoch {ep}: val acc {acc:.3f} | MAIN {main_acc:.3f} | "
              f"value {vacc:.3f} | {time.time() - t0:.0f}s")
        if acc > best:
            best = acc
            torch.save(net.state_dict(), args.out / "model.pt")
            (args.out / "meta.json").write_text(json.dumps(
                {"val_acc": acc, "main_acc": main_acc, "value_acc": vacc,
                 "epoch": ep, "train_rows": len(train), "frac": args.frac,
                 "params": n_params}))
    print(f"best val acc {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
