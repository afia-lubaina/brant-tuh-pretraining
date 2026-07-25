# BRaNT Pretraining on TUH EEG

Self-supervised masked pretraining of a **BRaNT**-style two-stage transformer on
clinical EEG from the **Temple University Hospital (TUH)** corpora, with a data
pipeline that handles the two things that make TUH awkward to train on: every
recording has a different montage size, and every recording has a different
duration.

The pretraining objective is masked signal modelling — a fraction of
(channel, timestep) patches are replaced with a mask token and the model
reconstructs their raw samples, scored by mean absolute error over the masked
patches only.

---

## Status

**This is a working, tested pipeline. It is not a trained model.**

The reference run in `notebooks/01_original_exploration.ipynb` used 25
recordings for a single epoch (2 training batches, 1 validation batch) and
reached a validation MAE of 1.034 — which is approximately what an untrained
network scores on z-normalised input. That run demonstrates that the pipeline
executes end to end on real EDF data at realistic batch shapes
`(16, 41, 256, 200)`; it does not demonstrate that anything was learned.

Meaningful pretraining needs on the order of 10³–10⁴ recordings and tens of
epochs. See [Known issues](docs/KNOWN_ISSUES.md) for what should be fixed before
committing that compute.

---

## What is implemented

| Component | Location |
|---|---|
| EDF loading, resampling, band-pass + notch, average reference, z-scoring | `src/brant/data.py` |
| Welch band-power features over 5 frequency bands | `src/brant/data.py` |
| Patching with short-file padding and long-file random cropping | `src/brant/data.py` |
| Variable-length, variable-montage collation | `src/brant/data.py` |
| Length-aware random masking | `src/brant/masking.py` |
| Vectorised masked MAE objective | `src/brant/masking.py` |
| Two-stage transformer (time encoder → channel encoder) | `src/brant/model.py` |
| Training loop, grad accumulation, cosine schedule, checkpointing | `src/brant/train.py` |
| Checkpoint loading, inspection, resume | `src/brant/checkpoint.py` |
| Synthetic-data test suite (no EDF files required) | `tests/test_pipeline.py` |

---

## Architecture

```
  EDF recording
        │  resample 200 Hz → band-pass 0.5–70 Hz → notch → average ref → z-score
        ▼
  patches  (T, C, 200)          band powers  (T, C, 5)
        │                              │
        └──────────────┬───────────────┘
                       ▼
              InputEmbedding
              linear proj + band-power encoding + learned positional encoding
                       │
                       ▼
              TimeEncoder      6 layers, 8 heads
              attends across TIME, within each channel independently
                       │
                       ▼
              ChannelEncoder   3 layers, 8 heads
              attends across CHANNELS, at each timestep
                       │
                       ▼
              reconstruction  (B, C, T, 200)
              MAE computed on masked patches only
```

At the default configuration the model has **1,869,384 parameters**.

Two design points carry the variable-length handling:

- **Positional encoding is allocated once at `max_patches` and sliced per batch.**
  The original notebook allocated it at a fixed length and raised
  `RuntimeError: tensor size mismatch` the moment a longer batch arrived,
  which forced a model reinitialisation mid-notebook.
- **Sequence lengths travel with the batch.** `collate_fn` returns
  `seq_lengths` and `channel_counts` alongside the padded tensors, and masking
  never selects a padded timestep.

---

## Installation

```bash
git clone https://github.com/<your-username>/brant-tuh-pretraining.git
cd brant-tuh-pretraining
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+. A CUDA GPU is strongly recommended — see the runtime note below.

Verify the install without any data:

```bash
python tests/test_pipeline.py
```

---

## Data

This project uses the **TUH EEG Corpus** (TUEP, TUSL, and TUSZ subsets).

**The data is not included and cannot be redistributed.** TUH requires a signed
data use agreement; request access from the
[Temple University Neural Engineering Data Consortium](https://isip.piconepress.com/projects/nedc/).

The loader searches recursively for `*.edf`, so any directory layout works:

```
/data/tuh/
├── TUEP/...
├── TUSL/...
└── TUSZ/...
```

---

## Usage

```bash
python scripts/pretrain.py \
    --data-root /data/tuh/TUSL /data/tuh/TUEP \
    --epochs 20 \
    --batch-size 16 \
    --checkpoint-dir checkpoints
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--max-files N` | Cap the corpus size for a smoke test |
| `--notch 50` | European mains frequency (default is 60 Hz, correct for TUH) |
| `--strict` | Abort on an unreadable EDF instead of logging and continuing |
| `--mask-ratio` | Fraction of patches masked (default 0.4) |

Reproduce the notebook's smoke run:

```bash
python scripts/pretrain.py --data-root /data/tuh/TUSL /data/tuh/TUEP \
    --max-files 25 --epochs 1 --notch 50
```

Load a checkpoint:

```python
from brant.checkpoint import load_checkpoint

model, cfg, ckpt = load_checkpoint("checkpoints/brant_best_model.pth", device="cuda")
model.eval()
print(ckpt["epoch"], ckpt["val_loss"])
```

Each checkpoint embeds the full config used to produce it, so the model is
rebuilt from the file alone — no need to keep the training script's globals in
scope.

---

## Runtime note

The reference run took 65 s per training batch on a Kaggle T4. Nearly all of
that was the loss function: the original implementation looped in Python over
every masked patch and called `F.l1_loss` once per patch, which is roughly 67,000
autograd nodes per batch at the reference shape. The vectorised implementation in
`src/brant/masking.py` computes the identical quantity with a single gather.

Measured on CPU at `(4, 20, 64, 200)` with 2,048 masked patches:

| Implementation | Time |
|---|---|
| Loop (`masked_mae_loss_reference`) | 131 ms |
| Vectorised (`masked_mae_loss`) | 6.9 ms |

Both are checked for numerical equality in `tests/test_pipeline.py`. The
reference version is retained solely as a test oracle.

---

## Deviations from the original notebook

These are deliberate and worth knowing about if you compare outputs:

1. **Notch filter defaults to 60 Hz, not 50 Hz.** TUH is recorded in the United
   States. A 50 Hz notch removes a band that carries signal while leaving the
   actual line noise in place. Pass `--notch 50` to reproduce the old behaviour.
2. **Parameter count is 1,869,384 rather than 1,869,584.** The 200-element mask
   token was an `nn.Parameter(requires_grad=False)`; it is now a registered
   buffer, which is what a constant should be. The 200-parameter difference is
   exactly that tensor.
3. **`best_val_loss` is updated before the checkpoint is serialised.** In the
   notebook it was written before the update, so every saved checkpoint recorded
   `best_val_loss = inf`.
4. **Failed EDF loads are logged rather than silently replaced.** The notebook
   returned a zero-filled dummy sample on any exception, which quietly injects
   fabricated data into the loss.
5. **The train/validation split is seeded and deterministic.**

---

## Known issues

Several correctness issues remain, documented in
**[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)**. The most consequential is that
padded channels and timesteps are not excluded from transformer attention, so
zero-padding participates in the representation. Read that file before drawing
conclusions from any training run.

---

## Repository layout

```
.
├── src/brant/          config, data, model, masking, train, checkpoint
├── scripts/pretrain.py CLI entry point
├── tests/              synthetic-data tests, no EDF required
├── notebooks/          original exploratory notebook, unmodified
├── docs/               known issues
├── checkpoints/        written at run time (gitignored)
└── figures/            written at run time (gitignored)
```

---

## Acknowledgements

- **BRaNT** — Zhang et al., *Brant: Foundation Model for Intracranial Neural
  Signal*, NeurIPS 2023. This repository implements a BRaNT-style architecture
  adapted to scalp EEG; it is not the authors' official code.
- **TUH EEG Corpus** — Obeid & Picone, Temple University Neural Engineering Data
  Consortium.
- Built with PyTorch, MNE-Python, and SciPy.

---

## License

Code released under the MIT License (see `LICENSE`). The TUH EEG data is governed
separately by its own data use agreement and is not covered by this license.
