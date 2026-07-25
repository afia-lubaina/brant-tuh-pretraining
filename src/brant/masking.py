"""Masking and the masked-reconstruction objective.

The pretraining task is masked signal modelling: a fraction of (channel, time)
patches are replaced with a mask token, and the model reconstructs the raw
samples of exactly those patches. Loss is mean absolute error, averaged first
within each patch and then over patches.
"""

from typing import List, Optional

import torch


def create_mask_indices(
    batch_size: int,
    n_channels: int,
    seq_len: int,
    mask_ratio: float,
    seq_lengths: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> List[torch.Tensor]:
    """Sample the (channel, time) coordinates to mask, one tensor per batch item.

    Each returned tensor has shape (n_masked, 2) with columns (channel, time).
    Sampling is restricted to each item's true sequence length so that padded
    timesteps are never selected.

    Note: masking is not restricted to each item's true *channel* count, so a
    zero-padded channel can be masked and then "reconstructed". See
    docs/KNOWN_ISSUES.md — this matches the original notebook and is left in
    place deliberately rather than silently changed.
    """
    masks = []
    for b in range(batch_size):
        actual_seq_len = int(seq_lengths[b]) if seq_lengths is not None else seq_len
        actual_seq_len = max(actual_seq_len, 1)

        num_patches = n_channels * actual_seq_len
        num_masked = max(1, int(num_patches * mask_ratio))

        idx = torch.randperm(num_patches, generator=generator)[:num_masked]
        masks.append(torch.stack([idx // actual_seq_len, idx % actual_seq_len], dim=1))
    return masks


def masked_mae_loss(
    pred: torch.Tensor,                  # (B, C, T, S)
    target: torch.Tensor,                # (B, C, T, S)
    mask_indices: List[torch.Tensor],
    seq_lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MAE over masked patches only.

    Mathematically identical to the notebook's implementation (mean over patches
    of the per-patch mean absolute error) but computed with a single gather
    instead of a Python loop over every masked patch. On the reference batch
    shape (16, 41, 256, 200) at mask_ratio=0.4 the loop version evaluates
    ~168k individual ``F.l1_loss`` calls per step; this version issues one.
    See tests/test_masking.py for the numerical equivalence check.
    """
    device = pred.device
    n_channels, max_t = pred.shape[1], pred.shape[2]

    b_all, c_all, t_all = [], [], []
    for b, m in enumerate(mask_indices):
        if m.numel() == 0:
            continue
        m = m.to(device)
        limit_t = int(seq_lengths[b]) if seq_lengths is not None else max_t
        keep = (m[:, 0] < n_channels) & (m[:, 1] < min(limit_t, max_t))
        if not keep.any():
            continue
        m = m[keep]
        b_all.append(torch.full((m.shape[0],), b, dtype=torch.long, device=device))
        c_all.append(m[:, 0])
        t_all.append(m[:, 1])

    if not b_all:
        # Keep the graph connected so .backward() does not fail on an empty batch.
        return pred.sum() * 0.0

    b_idx = torch.cat(b_all)
    c_idx = torch.cat(c_all)
    t_idx = torch.cat(t_all)

    sel_pred = pred[b_idx, c_idx, t_idx]      # (n_masked, S)
    sel_target = target[b_idx, c_idx, t_idx]  # (n_masked, S)
    return (sel_pred - sel_target).abs().mean(dim=1).mean()


def masked_mae_loss_reference(pred, target, mask_indices, seq_lengths=None):
    """The original loop implementation, kept only as a test oracle.

    Do not use in training: it is orders of magnitude slower.
    """
    import torch.nn.functional as F

    total, count = 0.0, 0
    for b, masks in enumerate(mask_indices):
        actual_seq_len = int(seq_lengths[b]) if seq_lengths is not None else pred.shape[2]
        for ch_idx, t_idx in masks:
            if ch_idx < pred.shape[1] and t_idx < actual_seq_len:
                total = total + F.l1_loss(pred[b, ch_idx, t_idx], target[b, ch_idx, t_idx])
                count += 1
    return total / max(count, 1)
