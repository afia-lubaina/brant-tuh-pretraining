"""Configuration for BRaNT pretraining.

All hyperparameters live here as a single dataclass so that a run is fully
described by one object, which is what gets serialized into each checkpoint.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple


@dataclass
class Config:
    # ---------------- Signal preprocessing ----------------
    target_fs: int = 200
    """Resampling target in Hz. All recordings are resampled to this rate."""

    filter_low: float = 0.5
    filter_high: float = 70.0
    """Band-pass corners in Hz. Must satisfy filter_high < target_fs / 2."""

    notch_freq: float = 60.0
    """Mains-hum notch in Hz.

    NOTE: this differs from the original notebook, which used 50 Hz. TUH is
    recorded at Temple University Hospital in the United States, where mains
    frequency is 60 Hz. A 50 Hz notch removes a band that carries signal and
    leaves the actual line noise in place. Set to 50.0 only to reproduce the
    original notebook's behaviour exactly.
    """

    freq_bands: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (0.5, 4.0),    # delta
            (4.0, 8.0),    # theta
            (8.0, 13.0),   # alpha
            (13.0, 30.0),  # beta
            (30.0, 70.0),  # gamma, upper edge matched to filter_high
        ]
    )

    # ---------------- Patching ----------------
    window_samples: int = 200
    """Samples per patch. At target_fs=200 this is a 1-second window."""

    min_patches: int = 4
    max_patches: int = 256
    """Recordings shorter than min_patches are zero-padded; recordings longer
    than max_patches are randomly cropped to max_patches."""

    # ---------------- Model ----------------
    d_model: int = 128
    dim_feedforward: int = 512
    time_layer: int = 6
    time_head: int = 8
    ch_layer: int = 3
    ch_head: int = 8

    # ---------------- Training ----------------
    batch_size: int = 16
    num_epochs: int = 1
    learning_rate: float = 5e-4
    mask_ratio: float = 0.4
    grad_accum_steps: int = 2
    num_workers: int = 0
    seed: int = 42
    val_fraction: float = 0.2

    @property
    def seg_len(self) -> int:
        return self.window_samples

    @property
    def band_num(self) -> int:
        return len(self.freq_bands)

    def validate(self) -> None:
        """Fail loudly on configurations that are silently wrong."""
        nyquist = self.target_fs / 2
        if self.filter_high >= nyquist:
            raise ValueError(
                f"filter_high ({self.filter_high} Hz) must be below Nyquist "
                f"({nyquist} Hz) for target_fs={self.target_fs}."
            )
        if not (self.notch_freq < nyquist):
            raise ValueError(
                f"notch_freq ({self.notch_freq} Hz) must be below Nyquist ({nyquist} Hz)."
            )
        if self.freq_bands[-1][1] > self.filter_high:
            raise ValueError(
                "The top frequency band extends above filter_high; its power "
                "estimate would be dominated by filter roll-off."
            )
        if self.d_model % self.time_head or self.d_model % self.ch_head:
            raise ValueError("d_model must be divisible by both attention head counts.")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie in (0, 1).")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
