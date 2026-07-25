#!/usr/bin/env python3
"""Plot training/validation curves from a checkpoint's embedded history.

    python scripts/plot_losses.py checkpoints/brant_latest.pth -o figures/loss.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("figures/loss.png"))
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    history = ckpt.get("history", {"train": [], "val": []})
    epochs = range(1, len(history["train"]) + 1)

    if len(history["train"]) < 2:
        print(f"Warning: only {len(history['train'])} epoch(s) recorded. "
              "A curve through one point is not informative.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, history["train"], "o-", label="train", linewidth=2)
    ax.plot(epochs, history["val"], "s-", label="validation", linewidth=2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked MAE")
    ax.set_title("BRaNT masked-reconstruction pretraining")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
