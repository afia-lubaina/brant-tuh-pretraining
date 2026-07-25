"""Shape and correctness tests that run on synthetic data — no EDF files needed.

    python -m pytest tests/ -v      (or just: python tests/test_pipeline.py)
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brant.config import Config                                          # noqa: E402
from brant.data import collate_fn, PAD_LOG_POWER                         # noqa: E402
from brant.masking import (                                              # noqa: E402
    create_mask_indices, masked_mae_loss, masked_mae_loss_reference,
)
from brant.model import BRaNT                                            # noqa: E402


def _tiny_cfg() -> Config:
    return Config(d_model=32, dim_feedforward=64, time_layer=1, ch_layer=1,
                  time_head=4, ch_head=4, max_patches=16, window_samples=20)


def _fake_item(n_channels: int, seq_len: int, cfg: Config) -> dict:
    return {
        "data": torch.randn(seq_len, n_channels, cfg.window_samples),
        "power": torch.randn(seq_len, n_channels, cfg.band_num),
        "n_channels": n_channels,
        "seq_len": seq_len,
        "padded_len": seq_len,
        "file_duration": float(seq_len),
        "path": "synthetic",
    }


def test_collate_pads_both_axes():
    cfg = _tiny_cfg()
    batch = collate_fn([_fake_item(4, 6, cfg), _fake_item(7, 10, cfg), _fake_item(5, 3, cfg)])

    assert batch["data"].shape == (3, 7, 10, cfg.window_samples)
    assert batch["power"].shape == (3, 7, 10, cfg.band_num)
    assert batch["seq_lengths"].tolist() == [6, 10, 3]
    assert batch["channel_counts"].tolist() == [4, 7, 5]
    # Padded channels of the first item must be zero in data, PAD_LOG_POWER in power.
    assert torch.equal(batch["data"][0, 4:], torch.zeros_like(batch["data"][0, 4:]))
    assert torch.allclose(batch["power"][0, 4:], torch.full_like(batch["power"][0, 4:], PAD_LOG_POWER))
    print("PASS  collate pads channels and timesteps, lengths preserved")


def test_masks_respect_sequence_length():
    seq_lengths = torch.tensor([3, 10, 6])
    masks = create_mask_indices(3, 7, 10, 0.4, seq_lengths)
    for b, m in enumerate(masks):
        assert m[:, 1].max() < seq_lengths[b], "mask landed on a padded timestep"
        assert m[:, 0].max() < 7
    print("PASS  masks never select padded timesteps")


def test_vectorised_loss_matches_reference():
    torch.manual_seed(0)
    pred = torch.randn(3, 7, 10, 20)
    target = torch.randn(3, 7, 10, 20)
    seq_lengths = torch.tensor([3, 10, 6])
    masks = create_mask_indices(3, 7, 10, 0.4, seq_lengths)

    fast = masked_mae_loss(pred, target, masks, seq_lengths)
    slow = masked_mae_loss_reference(pred, target, masks, seq_lengths)
    assert torch.allclose(fast, slow, atol=1e-5), f"{fast.item()} != {slow.item()}"
    print(f"PASS  vectorised loss == reference loop ({fast.item():.6f})")


def test_forward_shape_and_backward():
    cfg = _tiny_cfg()
    model = BRaNT.from_config(cfg)
    batch = collate_fn([_fake_item(4, 6, cfg), _fake_item(7, 10, cfg)])

    masks = create_mask_indices(2, 7, 10, cfg.mask_ratio, batch["seq_lengths"])
    recon = model(batch["data"], batch["power"], masks)

    assert recon.shape == batch["data"].shape, (recon.shape, batch["data"].shape)
    loss = masked_mae_loss(recon, batch["data"], masks, batch["seq_lengths"])
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    print(f"PASS  forward {tuple(recon.shape)} + backward, loss {loss.item():.6f}")


def test_variable_length_batches_share_one_model():
    """The bug that broke the original notebook: a second batch with a different
    sequence length must not require re-initialising the model."""
    cfg = _tiny_cfg()
    model = BRaNT.from_config(cfg)
    for lengths in [(3, 5), (10, 16), (16, 4)]:
        batch = collate_fn([_fake_item(6, lengths[0], cfg), _fake_item(6, lengths[1], cfg)])
        out = model(batch["data"], batch["power"], None)
        assert out.shape == batch["data"].shape
    print("PASS  one model handles sequence lengths 3-16 without reinit")


def test_config_rejects_bad_settings():
    for bad in [
        Config(filter_high=150, target_fs=200),   # above Nyquist
        Config(d_model=30, time_head=8),          # not divisible by heads
        Config(mask_ratio=1.5),                   # out of range
    ]:
        try:
            bad.validate()
        except ValueError:
            continue
        raise AssertionError("Config.validate did not reject an invalid setting")
    print("PASS  config validation catches Nyquist, head-divisibility, mask-ratio errors")


if __name__ == "__main__":
    test_collate_pads_both_axes()
    test_masks_respect_sequence_length()
    test_vectorised_loss_matches_reference()
    test_forward_shape_and_backward()
    test_variable_length_batches_share_one_model()
    test_config_rejects_bad_settings()
    print("\nAll tests passed.")
