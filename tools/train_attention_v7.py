"""v7 unified attention net — trunk over the FULL input set.

Tokens: CLS + state(dense|draw|belief) + 2 actives + bag cards + HISTORY
(last 16 actions) + options. Heads: policy (scores option tokens), value
(reads CLS). Train on our rows for the policy/value net, or with --opponent
shards for the population/shadow net (same architecture).

The history tokens are the whole point vs the v6 attention net: the trunk can
attend over the opponent's recent action sequence (hoarding vs just-drew),
and the state token carries exact draw odds + the family belief.

Usage: python tools/train_attention_v7.py --data data/enc_v7 [--epochs 6]
       [--d 96] [--layers 3] [--device auto] [--init base.pt] [--value-only]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as TF

DENSE_DIM, OPT_DIM = 98, 31
DRAW_DIM, BELIEF_DIM = 20, 10
HIST_DIM = 28            # ptcg_features_v7.HIST_TOKEN_DIM
BAGS = ("my_hand", "my_discard", "opp_discard", "my_board", "opp_board")
BAG_CAP = {"my_hand": 12, "my_discard": 14, "opp_discard": 14,
           "my_board": 8, "opp_board": 8}
Z_CLS, Z_STATE, Z_MYACT, Z_OPPACT, Z_OPT, Z_HIST = 1, 2, 3, 4, 10, 11
Z_BAG = {b: 5 + i for i, b in enumerate(BAGS)}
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

    def batch(self, idxs, dev):
        B = len(idxs)
        ctx_ids, ctx_zone, ctx_extra = [], [], []   # extra = per-token dense
        opt_ids_l, opt_dense_l = [], []
        state_l, target, won, value = [], [], [], []
        for si, ri in idxs:
            d = self.data[si]
            ids = [0, 0, int(d["active_ids"][ri][0]), int(d["active_ids"][ri][1])]
            zones = [Z_CLS, Z_STATE, Z_MYACT, Z_OPPACT]
            extra = [np.zeros(HIST_DIM, np.float32) for _ in range(4)]
            for b in BAGS:
                off = d[f"bagoff_{b}"]
                seg = d[f"bag_{b}"][off[ri]:off[ri + 1]][:BAG_CAP[b]]
                for x in seg:
                    ids.append(int(x)); zones.append(Z_BAG[b])
                    extra.append(np.zeros(HIST_DIM, np.float32))
            # history tokens (only the real ones)
            hm = d["hist_mask"][ri]
            hi = d["hist_ids"][ri]
            hd = d["hist_dense"][ri]
            for j in range(len(hm)):
                if hm[j]:
                    ids.append(int(hi[j])); zones.append(Z_HIST)
                    extra.append(hd[j].astype(np.float32))
            ctx_ids.append(ids); ctx_zone.append(zones); ctx_extra.append(extra)
            lo, hi2 = d["opt_off"][ri], d["opt_off"][ri + 1]
            opt_ids_l.append(d["opt_ids"][lo:hi2])
            opt_dense_l.append(d["opt_dense"][lo:hi2])
            state_l.append(np.concatenate([d["dense"][ri], d["draw_feats"][ri],
                                           d["belief"][ri]]).astype(np.float32))
            target.append(d["target"][ri]); won.append(float(d["won"][ri]))
            value.append(d["value"][ri])
        C = max(len(x) for x in ctx_ids)
        O = max(len(x) for x in opt_ids_l)
        ci = np.zeros((B, C), np.int64); cz = np.zeros((B, C), np.int64)
        cx = np.zeros((B, C, HIST_DIM), np.float32); cm = np.zeros((B, C), bool)
        oi = np.zeros((B, O), np.int64); od = np.zeros((B, O, OPT_DIM), np.float32)
        om = np.zeros((B, O), bool)
        for b in range(B):
            n = len(ctx_ids[b]); ci[b, :n] = ctx_ids[b]; cz[b, :n] = ctx_zone[b]
            cx[b, :n] = np.stack(ctx_extra[b]); cm[b, :n] = True
            k = len(opt_ids_l[b]); oi[b, :k] = opt_ids_l[b]
            od[b, :k] = opt_dense_l[b]; om[b, :k] = True
        t = lambda x, dt=None: torch.as_tensor(x, dtype=dt, device=dev)  # noqa
        return {"ctx_ids": t(ci), "ctx_zone": t(cz), "ctx_extra": t(cx),
                "ctx_mask": t(cm), "opt_ids": t(oi), "opt_dense": t(od),
                "opt_mask": t(om), "state": t(np.stack(state_l)),
                "target": t(np.array(target), torch.long),
                "won": t(np.array(won, np.float32)),
                "value": t(np.array(value, np.float32))}


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, pad):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=~pad, need_weights=False)
        x = x + a
        return x + self.ff(self.n2(x))


class AttnNetV7(nn.Module):
    def __init__(self, d=96, layers=3, heads=4):
        super().__init__()
        self.d = d
        self.card = nn.Embedding(N_CARDS, d, padding_idx=0)
        self.zone = nn.Embedding(16, d)
        self.state_proj = nn.Linear(DENSE_DIM + DRAW_DIM + BELIEF_DIM, d)
        self.hist_proj = nn.Linear(HIST_DIM, d)
        self.opt_proj = nn.Linear(OPT_DIM, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.policy = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                   nn.Linear(d // 2, 1), nn.Tanh())

    def forward(self, b):
        ctx = self.card(b["ctx_ids"]) + self.zone(b["ctx_zone"]) \
            + self.hist_proj(b["ctx_extra"])          # extra=0 for non-hist
        ctx = ctx.clone()
        ctx[:, 1] = ctx[:, 1] + self.state_proj(b["state"])   # state token
        opt = self.card(b["opt_ids"]) + self.opt_proj(b["opt_dense"]) \
            + self.zone.weight[Z_OPT]
        x = torch.cat([ctx, opt], dim=1)
        mask = torch.cat([b["ctx_mask"], b["opt_mask"]], dim=1)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x)
        n_ctx = ctx.shape[1]
        logits = self.policy(x[:, n_ctx:]).squeeze(-1)
        logits = logits.masked_fill(~b["opt_mask"], -1e9)
        return logits, self.value(x[:, 0]).squeeze(-1)


def evaluate(net, sh, dev, bs=256):
    net.eval(); hit = tot = vhit = 0
    with torch.no_grad():
        for k in range(0, len(sh), bs):
            b = sh.batch(sh.rows[k:k + bs], dev)
            lg, v = net(b)
            hit += int((lg.argmax(1) == b["target"]).sum())
            vhit += int(((v > 0) == (b["value"] > 0)).sum())
            tot += len(b["target"])
    net.train()
    return hit / max(1, tot), vhit / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/enc_v7"))
    ap.add_argument("--out", type=Path, default=Path("models/attn_v7"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--loser-weight", type=float, default=0.0)
    ap.add_argument("--value-only", action="store_true",
                    help="train the VALUE head only (policy frozen-ish) — for "
                         "the evaluator, which degrades under joint over-train")
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "cpu":
        dev = "cpu"
    elif args.device == "auto":
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA (pass --device cpu to force)")
        dev = "cuda"
    else:
        dev = args.device
    if dev.startswith("cuda"):
        _ = (torch.zeros(4, device=dev) @ torch.zeros(4, 4, device=dev)).sum().item()
        print(f"device {dev}: {torch.cuda.get_device_name(0)}", flush=True)

    tr = Shards(sorted(args.data.glob("train_*.npz")))
    va = Shards(sorted(args.data.glob("val_*.npz")))
    net = AttnNetV7(args.d, args.layers, args.heads).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        print(f"init from {args.init}")
    n_par = sum(p.numel() for p in net.parameters())
    print(f"train {len(tr):,} val {len(va):,} | params {n_par:,}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    best, hist = 0.0, []
    args.out.mkdir(parents=True, exist_ok=True)
    metric_key = "val_sign" if args.value_only else "val_top1"
    for ep in range(args.epochs):
        order = rng.permutation(len(tr))
        t0 = time.time()
        for k in range(0, len(order), args.batch):
            b = tr.batch([tr.rows[j] for j in order[k:k + args.batch]], dev)
            lg, v = net(b)
            w = b["won"] + args.loser_weight * (1 - b["won"])
            vloss = TF.mse_loss(v, b["value"])
            if args.value_only:
                loss = vloss
            else:
                ce = TF.cross_entropy(lg, b["target"], reduction="none")
                loss = (ce * w).sum() / w.sum().clamp(min=1) \
                    + args.value_weight * vloss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        acc, vacc = evaluate(net, va, dev)
        rec = {"epoch": ep, "val_top1": round(acc, 4),
               "val_sign": round(vacc, 4), "secs": round(time.time() - t0, 1)}
        hist.append(rec)
        print(f"epoch {ep}: top-1 {acc:.1%} | value-sign {vacc:.1%} "
              f"| {time.time() - t0:.0f}s", flush=True)
        cur = vacc if args.value_only else acc
        if cur > best:
            best = cur
            torch.save(net.state_dict(), args.out / "model.pt")
            np.savez_compressed(args.out / "weights.npz",
                                **{k: v.detach().cpu().numpy().astype(np.float32)
                                   for k, v in net.state_dict().items()})
    (args.out / "metrics.json").write_text(json.dumps(
        {"params": n_par, f"best_{metric_key}": best, "history": hist,
         "arch": {"d": args.d, "layers": args.layers}}, indent=1))
    print(f"best {best:.1%} -> {args.out}")


if __name__ == "__main__":
    main()
