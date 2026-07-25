"""Training and validation loops for masked EEG pretraining."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import Config
from .masking import create_mask_indices, masked_mae_loss
from .model import BRaNT

logger = logging.getLogger(__name__)


def _step_masks(batch: Dict, cfg: Config) -> List[torch.Tensor]:
    b, c, t, _ = batch["data"].shape
    return create_mask_indices(b, c, t, cfg.mask_ratio, batch["seq_lengths"])


def train_epoch(model, loader, optimizer, device, cfg: Config) -> float:
    model.train()
    total, n_batches = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc="train", leave=False)
    for i, batch in enumerate(pbar):
        data = batch["data"].to(device, non_blocking=True)
        power = batch["power"].to(device, non_blocking=True)
        seq_lengths = batch["seq_lengths"]

        masks = _step_masks(batch, cfg)
        recon = model(data, power, masks)
        loss = masked_mae_loss(recon, data, masks, seq_lengths)

        (loss / cfg.grad_accum_steps).backward()

        if (i + 1) % cfg.grad_accum_steps == 0 or (i + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, device, cfg: Config) -> float:
    if len(loader) == 0:
        logger.warning("Validation loader is empty; returning inf.")
        return float("inf")

    model.eval()
    total, n_batches = 0.0, 0
    for batch in tqdm(loader, desc="val", leave=False):
        data = batch["data"].to(device, non_blocking=True)
        power = batch["power"].to(device, non_blocking=True)
        masks = _step_masks(batch, cfg)
        total += masked_mae_loss(model(data, power, masks), data, masks, batch["seq_lengths"]).item()
        n_batches += 1
    return total / max(n_batches, 1)


def pretrain(
    model: BRaNT,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    device: torch.device,
    checkpoint_dir: Path,
    start_epoch: int = 0,
    history: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, List[float]]:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.num_epochs, 1))

    history = history or {"train": [], "val": []}
    best_val = min(history["val"], default=float("inf"))

    logger.info("Pretraining for %d epoch(s) on %s", cfg.num_epochs, device)
    logger.info("Model parameters: %s", f"{model.num_parameters():,}")

    for epoch in range(start_epoch, cfg.num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, cfg)
        val_loss = validate(model, val_loader, device, cfg)
        scheduler.step()

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss

        logger.info(
            "epoch %d/%d  train %.6f  val %.6f  lr %.2e%s",
            epoch + 1, cfg.num_epochs, train_loss, val_loss,
            scheduler.get_last_lr()[0], "  (best)" if is_best else "",
        )

        # best_val is updated BEFORE serialising. The notebook wrote the
        # pre-update value, so every saved checkpoint recorded best_val_loss=inf.
        payload = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "history": history,
            "best_val_loss": best_val,
            "config": cfg.to_dict(),
        }
        torch.save(payload, checkpoint_dir / f"brant_epoch_{epoch + 1}.pth")
        torch.save(payload, checkpoint_dir / "brant_latest.pth")
        if is_best:
            torch.save(payload, checkpoint_dir / "brant_best_model.pth")

    logger.info("Done. Best validation loss: %.6f", best_val)
    return history
