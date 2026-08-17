"""Numpy-only forward pass for the imitation policy/value net.

Mirrors tools/train_imitation.py::Net exactly; verified for parity against
the torch model. Copy this file (with ptcg_features.py and weights.npz) into
any agent directory — no torch dependency, ~0.5ms per decision on CPU.
"""

import numpy as np


class NetInfer:
    def __init__(self, weights_path):
        w = np.load(weights_path)
        self.emb = w["emb.weight"]
        self.s0w, self.s0b = w["state.0.weight"].T, w["state.0.bias"]
        self.s2w, self.s2b = w["state.2.weight"].T, w["state.2.bias"]
        self.o0w, self.o0b = w["opt.0.weight"].T, w["opt.0.bias"]
        self.c0w, self.c0b = w["scorer.0.weight"].T, w["scorer.0.bias"]
        self.c2w, self.c2b = w["scorer.2.weight"].T, w["scorer.2.bias"]
        self.v0w, self.v0b = w["value.0.weight"].T, w["value.0.bias"]
        self.v2w, self.v2b = w["value.2.weight"].T, w["value.2.bias"]

    @staticmethod
    def _relu(x):
        return np.maximum(x, 0.0)

    def _bag_sum(self, ids):
        if len(ids) == 0:
            return np.zeros(self.emb.shape[1], dtype=np.float32)
        return self.emb[ids].sum(axis=0)

    def forward(self, enc):
        """enc from ptcg_features.encode_decision -> (probs[n], value)."""
        parts = [enc["dense"],
                 self.emb[enc["active_ids"][0]],
                 self.emb[enc["active_ids"][1]]]
        parts += [self._bag_sum(b) for b in enc["bags"]]
        x = np.concatenate(parts).astype(np.float32)
        s = self._relu(x @ self.s0w + self.s0b)
        s = self._relu(s @ self.s2w + self.s2b)                    # [256]

        od, oi = enc["opt_dense"], enc["opt_ids"]
        o_in = np.concatenate([od, self.emb[oi]], axis=1)          # [n, 63]
        o = self._relu(o_in @ self.o0w + self.o0b)                 # [n, 64]
        so = np.concatenate(
            [np.broadcast_to(s, (o.shape[0], s.shape[0])), o], axis=1)
        h = self._relu(so @ self.c0w + self.c0b)
        logits = (h @ self.c2w + self.c2b).ravel()                 # [n]
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        v = self._relu(s @ self.v0w + self.v0b)
        value = np.tanh(v @ self.v2w + self.v2b).item()
        return probs, value
