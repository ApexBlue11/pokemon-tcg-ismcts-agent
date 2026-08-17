"""Attention policy/value net — architecture A/B against the bag-MLP.

Usage: python tools/train_attention.py [--data data/encoded3] [--epochs 4]
       [--d 96] [--layers 3] [--heads 4] [--out models/attn_v1]

Deliberately reads the EXISTING encoded shards so the comparison against the
55.4% bag-MLP baseline holds data constant: this measures the inductive bias
(cards as attending tokens vs order-free bag sums), not extra features.
History/belief/trait tokens are the next step (needs a token-emitting
encoder) and only earn their cost if attention itself wins here.

Tokens per decision:
    [CLS] + [dense-proj] + my/opp active + every card in the 5 bags
    (zone-tagged, capped) + one token per legal option.
Policy head scores option tokens; value head reads CLS.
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
DENSE_DIM, OPT_DIM = 98, 31
BAGS = ("my_hand", "my_discard", "opp_discard", "my_board", "opp_board")
BAG_CAP = {"my_hand": 12, "my_discard": 14, "opp_discard": 14,
           "my_board": 8, "opp_board": 8}
# zone ids: 0 pad, 1 CLS, 2 dense, 3 my-active, 4 opp-active, 5.. bags, 10 option
ZONE_CLS, ZONE_DENSE, ZONE_MYACT, ZONE_OPPACT, ZONE_OPT = 1, 2, 3, 4, 10
ZONE_BAG = {b: 5 + i for i, b in enumerate(BAGS)}
N_CARDS = 1300


class Shards:
    def __init__(self, paths):
        self.data, self.rows = [], []
        for si, p in enumerate(paths):
            d = dict(np.load(p))
            self.data.append(d)
            self.rows += [(si, ri) for ri in range(len(d["target"]))]

    def __len__(self):
        return len(self.rows)

    def batch(self, idxs, device):
        B = len(idxs)
        ctx_ids, ctx_zone = [], []
        opt_ids_l, opt_dense_l = [], []
        dense_l, target, won, value = [], [], [], []
        for si, ri in idxs:
            d = self.data[si]
            ids = [0, 0]                       # CLS, dense placeholders
            zones = [ZONE_CLS, ZONE_DENSE]
            act = d["active_ids"][ri]
            ids += [int(act[0]), int(act[1])]
            zones += [ZONE_MYACT, ZONE_OPPACT]
            for b in BAGS:
                off = d[f"bagoff_{b}"]
                seg = d[f"bag_{b}"][off[ri]:off[ri + 1]][:BAG_CAP[b]]
                ids += [int(x) for x in seg]
                zones += [ZONE_BAG[b]] * len(seg)
            ctx_ids.append(ids)
            ctx_zone.append(zones)
            lo, hi = d["opt_off"][ri], d["opt_off"][ri + 1]
            opt_ids_l.append(d["opt_ids"][lo:hi])
            opt_dense_l.append(d["opt_dense"][lo:hi])
            dense_l.append(d["dense"][ri])
            target.append(d["target"][ri])
            won.append(float(d["won"][ri]))
            value.append(d["value"][ri])

        C = max(len(x) for x in ctx_ids)
        O = max(len(x) for x in opt_ids_l)
        ci = np.zeros((B, C), np.int64)
        cz = np.zeros((B, C), np.int64)
        cm = np.zeros((B, C), bool)
        oi = np.zeros((B, O), np.int64)
        od = np.zeros((B, O, OPT_DIM), np.float32)
        om = np.zeros((B, O), bool)
        for b in range(B):
            n = len(ctx_ids[b])
            ci[b, :n] = ctx_ids[b]
            cz[b, :n] = ctx_zone[b]
            cm[b, :n] = True
            k = len(opt_ids_l[b])
            oi[b, :k] = opt_ids_l[b]
            od[b, :k] = opt_dense_l[b]
            om[b, :k] = True
        t = lambda x, dt=None: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
        return {"ctx_ids": t(ci), "ctx_zone": t(cz), "ctx_mask": t(cm),
                "opt_ids": t(oi), "opt_dense": t(od), "opt_mask": t(om),
                "dense": t(np.stack(dense_l), torch.float32),
                "target": t(np.array(target), torch.long),
                "won": t(np.array(won, np.float32)),
                "value": t(np.array(value, np.float32))}


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                nn.Linear(2 * d, d))

    def forward(self, x, pad_mask):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=~pad_mask,
                         need_weights=False)
        x = x + a
        return x + self.ff(self.n2(x))


class AttnNet(nn.Module):
    """Cards are tokens; options attend over the whole board state."""

    def __init__(self, d=96, layers=3, heads=4):
        super().__init__()
        self.d = d
        self.card = nn.Embedding(N_CARDS, d, padding_idx=0)
        self.zone = nn.Embedding(16, d)
        self.dense_proj = nn.Linear(DENSE_DIM, d)
        self.opt_proj = nn.Linear(OPT_DIM, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.policy = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                    nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                   nn.Linear(d // 2, 1), nn.Tanh())

    def forward(self, b):
        ctx = self.card(b["ctx_ids"]) + self.zone(b["ctx_zone"])
        # slot 1 carries the projected dense state vector
        ctx = ctx.clone()
        ctx[:, 1] = ctx[:, 1] + self.dense_proj(b["dense"])
        opt = (self.card(b["opt_ids"]) + self.opt_proj(b["opt_dense"])
               + self.zone.weight[ZONE_OPT])
        x = torch.cat([ctx, opt], dim=1)
        mask = torch.cat([b["ctx_mask"], b["opt_mask"]], dim=1)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x)
        n_ctx = ctx.shape[1]
        logits = self.policy(x[:, n_ctx:]).squeeze(-1)
        logits = logits.masked_fill(~b["opt_mask"], -1e9)
        return logits, self.value(x[:, 0]).squeeze(-1)


def evaluate(net, shards, device, batch=256):
    net.eval()
    hit = tot = vhit = 0
    with torch.no_grad():
        for k in range(0, len(shards), batch):
            b = shards.batch(shards.rows[k:k + batch], device)
            logits, val = net(b)
            hit += int((logits.argmax(1) == b["target"]).sum())
            vhit += int(((val > 0) == (b["value"] > 0)).sum())
            tot += len(b["target"])
    net.train()
    return hit / max(1, tot), vhit / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "encoded3")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "attn_v1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--loser-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, default=None,
                    help="model.pt to warm-start from (archetype specialist "
                         "fine-tuning: the small top-rank family cuts cannot "
                         "train an attention net from scratch)")
    ap.add_argument("--device", type=str, default="auto",
                    help="cuda | cuda:N | cpu. Default 'auto' REQUIRES a GPU "
                         "and fails fast otherwise — no silent CPU fallback "
                         "(a CPU run just burns Kaggle quota at ~15x slower).")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "cpu":
        dev = "cpu"
    elif args.device == "auto":
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device — refusing to run on CPU "
                             "(pass --device cpu to override)")
        dev = "cuda"
    else:
        dev = args.device
    if dev.startswith("cuda"):  # fail on the arch mismatch NOW, not mid-run
        _i = int(dev.split(":")[1]) if ":" in dev else 0
        _ = (torch.zeros(4, device=dev) @ torch.zeros(4, 4, device=dev)).sum().item()
        print(f"device {dev}: {torch.cuda.get_device_name(_i)}", flush=True)
    train = Shards(sorted(args.data.glob("train_*.npz")))
    # name it val_set, never `val`: the training loop binds `val` to the
    # value-head tensor, and shadowing the dataset here silently passes a
    # Tensor into evaluate().
    val_set = Shards(sorted(args.data.glob("val_*.npz")))
    net = AttnNet(args.d, args.layers, args.heads).to(dev)
    if args.init is not None:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        print(f"initialized from {args.init}")
    n_par = sum(p.numel() for p in net.parameters())
    print(f"device {dev} | train {len(train):,} val {len(val_set):,} | "
          f"params {n_par:,}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    best, hist = 0.0, []
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        order = rng.permutation(len(train))
        t0 = time.time()
        for k in range(0, len(order), args.batch):
            idxs = [train.rows[j] for j in order[k:k + args.batch]]
            b = train.batch(idxs, dev)
            logits, v_pred = net(b)
            w = b["won"] + args.loser_weight * (1 - b["won"])
            ce = TF.cross_entropy(logits, b["target"], reduction="none")
            loss = (ce * w).sum() / w.sum().clamp(min=1) \
                + 0.5 * TF.mse_loss(v_pred, b["value"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        acc, vacc = evaluate(net, val_set, dev)
        hist.append({"epoch": ep, "val_top1": round(acc, 4),
                     "val_sign": round(vacc, 4),
                     "secs": round(time.time() - t0, 1)})
        print(f"epoch {ep}: val top-1 {acc:.1%} | value-sign {vacc:.1%} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if acc > best:
            best = acc
            torch.save(net.state_dict(), args.out / "model.pt")
            sd = {k: v.detach().cpu().numpy().astype(np.float32)
                  for k, v in net.state_dict().items()}
            np.savez_compressed(args.out / "weights.npz", **sd)
    (args.out / "metrics.json").write_text(json.dumps(
        {"params": n_par, "best_val_top1": best, "history": hist,
         "arch": {"d": args.d, "layers": args.layers, "heads": args.heads},
         "data": str(args.data)}, indent=1))
    print(f"best {best:.1%} -> {args.out}")


if __name__ == "__main__":
    main()
