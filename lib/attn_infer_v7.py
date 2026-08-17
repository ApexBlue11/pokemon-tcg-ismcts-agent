"""Numpy-only forward pass for the v7 unified attention net.

Mirrors tools/train_attention_v7.py::AttnNetV7 exactly. Differences from the
v6 runtime (lib/attn_infer.py) — all of them load-bearing for parity:

  * state token = state_proj(concat(dense[98] | draw[20] | belief[10])), i.e.
    a 128-dim input, not the v6 98-dim dense_proj.
  * HISTORY tokens (zone Z_HIST) carrying per-token action features through
    hist_proj.
  * hist_proj is applied to EVERY context token in the trainer (`extra`=0 for
    non-history ones) — so its BIAS lands on all of them. Dropping that bias
    for non-history tokens would be a silent, plausible-looking parity bug.
  * option tokens do NOT get hist_proj.

Torch-free so it can ship inside an agent, like net_infer.py / attn_infer.py.
Single-decision inference only (batch of one), which is all the agent needs —
so every token is real and no attention mask is required.
"""

import numpy as np

DENSE_DIM, OPT_DIM = 98, 31
DRAW_DIM, BELIEF_DIM = 20, 10
HIST_DIM = 28                       # ptcg_features_v7.HIST_TOKEN_DIM
STATE_DIM = DENSE_DIM + DRAW_DIM + BELIEF_DIM

BAGS = ("my_hand", "my_discard", "opp_discard", "my_board", "opp_board")
BAG_CAP = {"my_hand": 12, "my_discard": 14, "opp_discard": 14,
           "my_board": 8, "opp_board": 8}
Z_CLS, Z_STATE, Z_MYACT, Z_OPPACT, Z_OPT, Z_HIST = 1, 2, 3, 4, 10, 11
Z_BAG = {b: 5 + i for i, b in enumerate(BAGS)}


def _erf(x):
    """Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), vectorized."""
    s = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return s * y


def _gelu(x):
    # torch.nn.GELU defaults to approximate='none' — the EXACT erf form.
    # The tanh approximation looks equivalent but shifted argmax on 6.7% of
    # decisions once errors compounded through 3 blocks and the policy head.
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _layernorm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class AttnInferV7:
    def __init__(self, weights_path, heads=4):
        w = np.load(weights_path)
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.d = self.w["card.weight"].shape[1]
        self.heads = heads
        self.hd = self.d // heads
        self.n_blocks = len({k.split(".")[1] for k in self.w
                             if k.startswith("blocks.")})
        sd = self.w["state_proj.weight"].shape[1]
        if sd != STATE_DIM:
            raise ValueError(f"state_proj expects {sd} dims, this runtime "
                             f"builds {STATE_DIM} (dense|draw|belief)")

    def _block(self, x, i):
        p = f"blocks.{i}."
        h = _layernorm(x, self.w[p + "n1.weight"], self.w[p + "n1.bias"])
        qkv = h @ self.w[p + "attn.in_proj_weight"].T \
            + self.w[p + "attn.in_proj_bias"]
        n = h.shape[0]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(n, self.heads, self.hd).transpose(1, 0, 2)
        k = k.reshape(n, self.heads, self.hd).transpose(1, 0, 2)
        v = v.reshape(n, self.heads, self.hd).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.hd)
        scores -= scores.max(axis=-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(axis=-1, keepdims=True)
        out = (att @ v).transpose(1, 0, 2).reshape(n, self.d)
        x = x + out @ self.w[p + "attn.out_proj.weight"].T \
            + self.w[p + "attn.out_proj.bias"]
        h = _layernorm(x, self.w[p + "n2.weight"], self.w[p + "n2.bias"])
        h = _gelu(h @ self.w[p + "ff.0.weight"].T + self.w[p + "ff.0.bias"])
        return x + h @ self.w[p + "ff.2.weight"].T + self.w[p + "ff.2.bias"]

    def forward(self, enc):
        """enc from ptcg_features_v7.encode_decision_v7 -> (probs[n], value).

        Missing v7 keys degrade to zeros, matching encode_decision_v7's own
        backward-compatible behaviour (a v6 encoding scores as if it had no
        history, no draw odds and a flat belief)."""
        card, zone = self.w["card.weight"], self.w["zone.weight"]

        ids = [0, 0, int(enc["active_ids"][0]), int(enc["active_ids"][1])]
        zones = [Z_CLS, Z_STATE, Z_MYACT, Z_OPPACT]
        extra = [np.zeros(HIST_DIM, np.float32) for _ in range(4)]
        for bi, name in enumerate(BAGS):
            seg = list(enc["bags"][bi])[:BAG_CAP[name]]
            ids += [int(x) for x in seg]
            zones += [Z_BAG[name]] * len(seg)
            extra += [np.zeros(HIST_DIM, np.float32)] * len(seg)

        h_mask = enc.get("hist_mask")
        if h_mask is not None:
            h_ids, h_dense = enc["hist_ids"], enc["hist_dense"]
            for j in range(len(h_mask)):
                if h_mask[j]:
                    ids.append(int(h_ids[j]))
                    zones.append(Z_HIST)
                    extra.append(np.asarray(h_dense[j], dtype=np.float32))

        ctx = card[np.asarray(ids, dtype=np.int64)] \
            + zone[np.asarray(zones, dtype=np.int64)]
        # hist_proj hits every context token in the trainer (extra=0 for the
        # non-history ones), so its bias is part of all of them.
        ctx = ctx + (np.stack(extra) @ self.w["hist_proj.weight"].T
                     + self.w["hist_proj.bias"])

        draw = enc.get("draw_feats")
        belief = enc.get("belief")
        state = np.concatenate([
            np.asarray(enc["dense"], dtype=np.float32),
            np.zeros(DRAW_DIM, np.float32) if draw is None
            else np.asarray(draw, dtype=np.float32),
            np.zeros(BELIEF_DIM, np.float32) if belief is None
            else np.asarray(belief, dtype=np.float32)])
        ctx[1] = ctx[1] + (state @ self.w["state_proj.weight"].T
                           + self.w["state_proj.bias"])

        od = np.asarray(enc["opt_dense"], dtype=np.float32)
        oi = np.asarray(enc["opt_ids"], dtype=np.int64)
        opt = card[oi] + (od @ self.w["opt_proj.weight"].T
                          + self.w["opt_proj.bias"]) + zone[Z_OPT]

        x = np.concatenate([ctx, opt], axis=0)
        for i in range(self.n_blocks):
            x = self._block(x, i)
        x = _layernorm(x, self.w["norm.weight"], self.w["norm.bias"])

        n_ctx = ctx.shape[0]
        o = x[n_ctx:]
        h = _gelu(o @ self.w["policy.0.weight"].T + self.w["policy.0.bias"])
        logits = (h @ self.w["policy.2.weight"].T
                  + self.w["policy.2.bias"]).ravel()
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        c = x[0]
        hv = _gelu(c @ self.w["value.0.weight"].T + self.w["value.0.bias"])
        value = float(np.tanh(hv @ self.w["value.2.weight"].T
                              + self.w["value.2.bias"]).item())
        return probs, value
