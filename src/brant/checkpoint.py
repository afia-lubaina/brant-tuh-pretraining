"""Checkpoint loading, inspection, and resume.

Every checkpoint embeds the full ``Config`` used to produce it, so a model can
be rebuilt from the file alone without knowing which hyperparameters were in
scope when it was trained.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import torch

from .config import Config
from .model import BRaNT

logger = logging.getLogger(__name__)


def load_checkpoint(path: Path, device: str = "cpu") -> Tuple[BRaNT, Config, Dict]:
    """Rebuild the model from a checkpoint's embedded config and load its weights."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}")

    # weights_only=False is required because the payload contains a config dict
    # and loss history, not just tensors. Only load checkpoints you produced.
    ckpt = torch.load(path, map_location=device, weights_only=False)

    cfg = Config.from_dict(ckpt["config"])
    model = BRaNT.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    logger.info(
        "Loaded epoch %s from %s (train %.6f, val %.6f)",
        ckpt.get("epoch"), path.name, ckpt.get("train_loss", float("nan")),
        ckpt.get("val_loss", float("nan")),
    )
    return model, cfg, ckpt


def resume(path: Path, device: str = "cpu"):
    """Restore model, optimizer, scheduler and history to continue a run."""
    model, cfg, ckpt = load_checkpoint(path, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.num_epochs, 1)
    )
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    history = ckpt.get("history", {"train": [], "val": []})
    return model, cfg, optimizer, scheduler, ckpt["epoch"], history
