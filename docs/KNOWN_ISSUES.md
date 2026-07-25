# Known issues

Open problems in this pipeline, roughly in order of how much they affect
results. These are documented rather than silently patched, because several of
them change training semantics and the right fix depends on choices the author
should make explicitly.

---

## 1. Padding participates in attention (correctness)

`collate_fn` pads both the channel and time axes to the batch maximum, but
neither transformer receives a `src_key_padding_mask`.

Consequences:

- **TimeEncoder** attends over padded timesteps. A 112-second recording batched
  alongside a 1,508-second one has ~85% of its sequence made of zeros, and every
  real timestep attends to them.
- **ChannelEncoder** attends over padded channels. Montage sizes in the
  reference run ranged from 30 to 41, so a 30-channel recording contributes 11
  zero channels that the channel encoder treats as real electrodes.

Because batches are shuffled, the amount of padding a recording sees varies from
epoch to epoch, so this is a source of noise as well as bias.

**Fix:** build a boolean padding mask in `collate_fn` from `seq_lengths` and
`channel_counts` and thread it into both `nn.TransformerEncoder` calls. The
channel-axis mask must be expanded to `(B*T, C)` and the time-axis mask to
`(B*C, T)` to match the reshapes in `model.py`.

---

## 2. Masking can select padded channels

`create_mask_indices` restricts sampling to each item's true sequence length but
not to its true channel count, so a zero-padded channel can be masked and then
"reconstructed". The model is rewarded for predicting zeros.

**Fix:** pass `channel_counts` into `create_mask_indices` and sample over
`channel_counts[b] * seq_lengths[b]` instead of `n_channels * seq_lengths[b]`.
This is a small change, but it alters the loss, so it is left out pending a
decision about comparability with the existing run.

---

## 3. Short recordings are padded, then counted as real

For recordings shorter than `min_patches`, the dataset pads up to `min_patches`
and (in this refactor) reports `seq_len` as the true patch count so masking
skips the pad. The padded patches still enter the encoder, however — see issue 1.
Dropping recordings below a minimum duration is probably cleaner than padding
them.

---

## 4. Train/validation split is not subject-disjoint

`train_val_split` splits at the level of whole recordings. TUH subjects often
contribute multiple sessions, so the same subject can appear on both sides of
the split. For a reconstruction pretraining objective this is a mild concern;
for any downstream classification evaluation it is a serious leak.

**Fix:** parse the subject identifier from the TUH path convention and split on
subjects, not files.

---

## 5. Band-power features are computed per patch with a short window

`compute_psd` runs Welch with `nperseg = min(256, patch_length)`. At the default
200-sample (1-second) patch, `nperseg = 200`, giving a frequency resolution of
about 1 Hz with a single segment and no averaging. The delta band (0.5–4 Hz)
therefore rests on roughly three or four FFT bins, and the estimate is noisy.

**Options:** compute band powers over a longer context window around each patch,
or accept the noise and treat the band encoding as a coarse prior.

---

## 6. Preprocessing is repeated on every epoch

`__getitem__` loads, resamples, filters, re-references and computes Welch PSDs
for a full recording on every access. With `num_workers=0` this is the
throughput bottleneck once the loss is vectorised.

**Fix:** precompute patches and band powers once to `.npy` or a memory-mapped
store, and have the dataset read from that. This is the highest-value
engineering change remaining.

---

## 7. Long recordings are randomly cropped, discarding most of the signal

Recordings longer than `max_patches` (256 patches = 256 s) contribute one random
256-second window per epoch. A 1,508-second recording therefore exposes about
17% of its content per epoch. With enough epochs the crops cover the recording,
but sampling multiple windows per recording per epoch would use the corpus far
more efficiently.

---

## 8. Mixed precision is not used

The training loop runs in fp32. The reference notebook's header advertised mixed
precision, but no `autocast` or `GradScaler` appears in it. Adding
`torch.autocast` would roughly halve memory at these batch shapes and allow
larger batches.

---

## 9. `num_workers=0` by default

Given issue 6, data loading is CPU-bound and single-threaded. Raising
`--num-workers` should be one of the first things tried on real hardware, after
confirming that MNE's readers behave under fork.
