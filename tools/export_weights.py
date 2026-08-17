"""Export a trained imitation checkpoint to a plain-numpy npz for
dependency-free inference inside agents (no torch at runtime).

Usage: python tools/export_weights.py [models/imitation_f100]
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def main():
    mdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "imitation_f100"
    sd = torch.load(mdir / "model.pt", map_location="cpu")
    out = {k: v.numpy().astype(np.float32) for k, v in sd.items()}
    np.savez_compressed(mdir / "weights.npz", **out)
    total = sum(v.size for v in out.values())
    print(f"exported {len(out)} tensors, {total:,} params, "
          f"{(mdir / 'weights.npz').stat().st_size / 1e6:.1f} MB -> "
          f"{mdir / 'weights.npz'}")
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape)}")


if __name__ == "__main__":
    main()
