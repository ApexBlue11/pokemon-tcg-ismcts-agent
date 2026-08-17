"""Evaluate a trained checkpoint on an encoded val set (no training).

Usage: python tools/eval_model.py models/imitation_f100 data/encoded2
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from train_imitation import Net, Shards, evaluate  # noqa: E402


def main():
    mdir = Path(sys.argv[1])
    data = Path(sys.argv[2])
    val = Shards(sorted(data.glob("val_*.npz")))
    net = Net()
    net.load_state_dict(torch.load(mdir / "model.pt", map_location="cpu"))
    net.eval()
    res = evaluate(net, val)
    acc, main_acc, vacc = res[0], res[1], res[2]
    print(f"{mdir.name} on {data.name}: val acc {acc:.3f} | MAIN {main_acc:.3f} "
          f"| value {vacc:.3f} | rows {len(val):,}")


if __name__ == "__main__":
    main()
