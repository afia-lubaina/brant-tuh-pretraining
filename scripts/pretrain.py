#!/usr/bin/env python3
"""Run BRaNT masked pretraining over one or more TUH corpora.

Example
-------
    python scripts/pretrain.py \
        --data-root /data/tuh/TUSL /data/tuh/TUEP \
        --epochs 20 --batch-size 16 --checkpoint-dir checkpoints
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brant.config import Config                                  # noqa: E402
from brant.data import (                                          # noqa: E402
    EEGPretrainDataset, collate_fn, discover_edf_files, train_val_split,
)
from brant.model import BRaNT                                     # noqa: E402
from brant.train import pretrain                                  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", nargs="+", required=True, type=Path,
                   help="One or more corpus roots; searched recursively for .edf files.")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--mask-ratio", type=float, default=None)
    p.add_argument("--max-files", type=int, default=None,
                   help="Cap the number of recordings, for smoke tests.")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--notch", type=float, default=None,
                   help="Mains notch in Hz. Default 60 (US). Use 50 for European recordings.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strict", action="store_true",
                   help="Abort on any unreadable EDF instead of logging and skipping.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    )
    args = parse_args()

    cfg = Config(seed=args.seed)
    for attr, val in [
        ("num_epochs", args.epochs), ("batch_size", args.batch_size),
        ("learning_rate", args.lr), ("mask_ratio", args.mask_ratio),
        ("num_workers", args.num_workers), ("notch_freq", args.notch),
    ]:
        if val is not None:
            setattr(cfg, attr, val)
    cfg.validate()

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = discover_edf_files(args.data_root)
    if args.max_files:
        files = files[: args.max_files]
    train_files, val_files = train_val_split(files, cfg.val_fraction, cfg.seed)
    logging.info("Split: %d train / %d val recordings", len(train_files), len(val_files))

    loaders = [
        DataLoader(
            EEGPretrainDataset(f, cfg, strict=args.strict),
            batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers,
            collate_fn=collate_fn, pin_memory=torch.cuda.is_available(),
        )
        for f, shuffle in [(train_files, True), (val_files, False)]
    ]

    model = BRaNT.from_config(cfg).to(device)
    pretrain(model, loaders[0], loaders[1], cfg, device, args.checkpoint_dir)


if __name__ == "__main__":
    main()
