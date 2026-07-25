"""EDF loading, preprocessing, patching, and variable-length batching.

TUH recordings differ in both montage size (number of channels) and duration
(number of patches). Rather than forcing a fixed montage, each item keeps its
native shape and ``collate_fn`` pads to the batch maximum along both axes,
returning the true lengths alongside so that masking and loss can ignore padding.
"""

import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .config import Config

logger = logging.getLogger(__name__)

# Fill value for the log-power features of padded channels/timesteps.
# log(power) of a near-zero signal; chosen to be far below any real band power.
PAD_LOG_POWER = -10.0


def discover_edf_files(roots: Sequence[Path]) -> List[Path]:
    """Recursively collect .edf files from one or more corpus roots."""
    files: List[Path] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            logger.warning("Corpus root does not exist, skipping: %s", root)
            continue
        found = sorted(root.rglob("*.edf"))
        logger.info("%s -> %d EDF files", root, len(found))
        files.extend(found)
    return files


def train_val_split(
    files: Sequence[Path], val_fraction: float, seed: int
) -> Tuple[List[Path], List[Path]]:
    """Deterministic file-level split.

    The split is at the level of whole recordings, not patches, so no subject's
    signal appears in both halves via overlapping windows. It does NOT guarantee
    subject-level disjointness when one subject contributes several recordings —
    see docs/KNOWN_ISSUES.md.
    """
    files = list(files)
    if not files:
        raise ValueError("No EDF files found. Check the corpus paths in your config.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    shuffled = [files[i] for i in order]

    n_val = max(1, int(round(val_fraction * len(shuffled)))) if len(shuffled) > 1 else 0
    n_val = min(n_val, len(shuffled) - 1) if len(shuffled) > 1 else 0
    return shuffled[: len(shuffled) - n_val], shuffled[len(shuffled) - n_val :]


class EEGPretrainDataset(Dataset):
    """One item per EDF recording, patched into (T, C, S) plus band powers."""

    def __init__(self, edf_files: Sequence[Path], cfg: Config, strict: bool = False):
        self.edf_files = list(edf_files)
        self.cfg = cfg
        self.strict = strict
        logger.info("Dataset initialised with %d files", len(self.edf_files))

    def __len__(self) -> int:
        return len(self.edf_files)

    # ---------------- preprocessing ----------------

    def preprocess(self, raw):
        cfg = self.cfg
        if raw.info["sfreq"] != cfg.target_fs:
            raw.resample(cfg.target_fs, npad="auto", verbose=False)
        raw.filter(cfg.filter_low, cfg.filter_high, fir_design="firwin", verbose=False)
        raw.notch_filter(cfg.notch_freq, fir_design="firwin", verbose=False)
        raw.set_eeg_reference("average", verbose=False)

        data = raw.get_data()
        mu = data.mean(axis=1, keepdims=True)
        sd = data.std(axis=1, keepdims=True)
        raw._data = (data - mu) / (sd + 1e-8)
        return raw

    def compute_psd(self, data: np.ndarray) -> np.ndarray:
        """Log band power per channel, shape (n_channels, band_num)."""
        from scipy import signal as sps

        cfg = self.cfg
        n_channels = data.shape[0]
        powers = np.zeros((n_channels, cfg.band_num), dtype=np.float32)
        nperseg = min(256, data.shape[1])

        for ch in range(n_channels):
            freqs, psd = sps.welch(data[ch], fs=cfg.target_fs, nperseg=nperseg)
            for bi, (lo, hi) in enumerate(cfg.freq_bands):
                band = (freqs >= lo) & (freqs <= hi)
                powers[ch, bi] = np.log(psd[band].sum() + 1e-10)
        return powers

    # ---------------- item construction ----------------

    def __getitem__(self, idx: int) -> Dict:
        import mne

        cfg = self.cfg
        edf_path = self.edf_files[idx]

        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            raw = self.preprocess(raw)
        except Exception as exc:
            # The notebook swallowed every failure and returned a zero tensor,
            # which silently poisons the loss with fabricated data. Here it is at
            # least logged, and `strict=True` turns it into a hard failure.
            logger.error("Failed to load %s: %s", edf_path, exc)
            if self.strict:
                raise
            return self._null_item()

        seg_len = cfg.window_samples
        total_samples = raw.n_times
        available = total_samples // seg_len

        if available < cfg.min_patches:
            num_patches, start_patch, pad_to = available, 0, cfg.min_patches
        elif available > cfg.max_patches:
            num_patches = cfg.max_patches
            start_patch = int(np.random.randint(0, available - num_patches + 1))
            pad_to = None
        else:
            num_patches, start_patch, pad_to = available, 0, None

        patches, psds = [], []
        for i in range(num_patches):
            s = (start_patch + i) * seg_len
            chunk = raw.get_data(start=s, stop=min(s + seg_len, total_samples))
            if chunk.shape[1] < seg_len:
                chunk = np.pad(chunk, ((0, 0), (0, seg_len - chunk.shape[1])))
            patches.append(chunk)
            psds.append(self.compute_psd(chunk))

        n_channels = raw.info["nchan"]
        if pad_to is not None:
            for _ in range(pad_to - len(patches)):
                patches.append(np.zeros((n_channels, seg_len), dtype=np.float32))
                psds.append(np.full((n_channels, cfg.band_num), PAD_LOG_POWER, dtype=np.float32))
            # Only the real patches count as sequence length; the pad is masked out.
            effective_len = max(available, 1)
        else:
            effective_len = num_patches

        return {
            "data": torch.from_numpy(np.stack(patches).astype(np.float32)),
            "power": torch.from_numpy(np.stack(psds).astype(np.float32)),
            "n_channels": n_channels,
            "seq_len": effective_len,
            "padded_len": len(patches),
            "file_duration": total_samples / cfg.target_fs,
            "path": str(edf_path),
        }

    def _null_item(self) -> Dict:
        cfg = self.cfg
        return {
            "data": torch.zeros(cfg.min_patches, 1, cfg.window_samples),
            "power": torch.full((cfg.min_patches, 1, cfg.band_num), PAD_LOG_POWER),
            "n_channels": 1,
            "seq_len": cfg.min_patches,
            "padded_len": cfg.min_patches,
            "file_duration": 0.0,
            "path": "<load-failed>",
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Pad a batch to (B, C_max, T_max, S) and return the true lengths.

    Input items are (T, C, S); the output is permuted to (B, C, T, S), which is
    what the model expects.
    """
    max_channels = max(item["n_channels"] for item in batch)
    max_seq_len = max(item["padded_len"] for item in batch)

    data_out, power_out, seq_lengths, channel_counts = [], [], [], []
    for item in batch:
        data, power = item["data"], item["power"]
        pad_ch = max_channels - item["n_channels"]
        pad_seq = max_seq_len - item["padded_len"]

        if pad_ch:
            data = F.pad(data, (0, 0, 0, pad_ch, 0, 0), value=0.0)
            power = F.pad(power, (0, 0, 0, pad_ch, 0, 0), value=PAD_LOG_POWER)
        if pad_seq:
            data = F.pad(data, (0, 0, 0, 0, 0, pad_seq), value=0.0)
            power = F.pad(power, (0, 0, 0, 0, 0, pad_seq), value=PAD_LOG_POWER)

        data_out.append(data)
        power_out.append(power)
        seq_lengths.append(item["seq_len"])
        channel_counts.append(item["n_channels"])

    return {
        "data": torch.stack(data_out).permute(0, 2, 1, 3).contiguous(),
        "power": torch.stack(power_out).permute(0, 2, 1, 3).contiguous(),
        "seq_lengths": torch.tensor(seq_lengths, dtype=torch.long),
        "channel_counts": torch.tensor(channel_counts, dtype=torch.long),
    }
