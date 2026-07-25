"""BRaNT model: a two-stage transformer over (channel, time) EEG patches.

Stage 1 (TimeEncoder)    attends across time within each channel independently.
Stage 2 (ChannelEncoder) attends across channels at each timestep, and projects
                         back to raw signal space for reconstruction.

Input is a batch of patched recordings shaped (B, C, T, S):
    B = batch, C = channels, T = patches (time), S = samples per patch.
"""

from typing import List, Optional

import torch
import torch.nn as nn


def _weights_init(m: nn.Module) -> None:
    if isinstance(m, (nn.Linear, nn.Conv1d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class InputEmbedding(nn.Module):
    """Projects raw patches to d_model and adds band-power and positional encodings.

    The positional encoding table is allocated at ``max_seq_len`` and sliced to
    the actual sequence length of the batch. This is what allows variable-length
    recordings to share one model; the original notebook allocated it at a fixed
    length and crashed on any batch longer than that.
    """

    def __init__(self, in_dim: int, d_model: int, max_seq_len: int, band_num: int):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.band_encoding = nn.Parameter(torch.randn(band_num, d_model))
        self.positional_encoding = nn.Parameter(torch.randn(max_seq_len, d_model))
        # Buffer, not a parameter: the mask token is a constant zero vector and
        # must not receive gradient or be saved as a learnable weight.
        self.register_buffer("mask_encoding", torch.zeros(in_dim))
        self.proj = nn.Linear(in_dim, d_model)
        self.softmax = nn.Softmax(dim=-1)
        self.apply(_weights_init)

    def forward(
        self,
        data: torch.Tensor,           # (B, C, T, S)
        power: torch.Tensor,          # (B, C, T, band_num)
        mask_indices: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:                # (B*C, T, d_model)
        batch_size, n_channels, seq_len, seg_len = data.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Batch sequence length {seq_len} exceeds the positional encoding "
                f"table ({self.max_seq_len}). Raise Config.max_patches."
            )

        masked = data.clone()
        if mask_indices is not None:
            # Vectorised scatter of the mask token. The notebook did this with a
            # Python double loop over every masked patch, which dominated step time.
            for b, m in enumerate(mask_indices):
                if m.numel() == 0:
                    continue
                m = m.to(masked.device)
                ch, t = m[:, 0], m[:, 1]
                valid = (ch < n_channels) & (t < seq_len)
                masked[b, ch[valid], t[valid], :] = self.mask_encoding

        flat = masked.reshape(batch_size * n_channels, seq_len, seg_len)
        input_emb = self.proj(flat)

        power = power.reshape(batch_size * n_channels, seq_len, -1)
        freq_emb = torch.einsum("bti,id->btd", self.softmax(power), self.band_encoding)

        return input_emb + freq_emb + self.positional_encoding[:seq_len]


class TimeEncoder(nn.Module):
    def __init__(self, in_dim, d_model, dim_feedforward, max_seq_len, n_layer, nhead, band_num):
        super().__init__()
        self.input_embedding = InputEmbedding(in_dim, d_model, max_seq_len, band_num)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, dropout=0.1,
        )
        self.trans_enc = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.apply(_weights_init)

    def forward(self, data, power, mask_indices=None):
        return self.trans_enc(self.input_embedding(data, power, mask_indices))


class ChannelEncoder(nn.Module):
    def __init__(self, out_dim, d_model, dim_feedforward, n_layer, nhead):
        super().__init__()
        self.proj_out = nn.Linear(d_model, out_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, dropout=0.1,
        )
        self.trans_enc = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.apply(_weights_init)

    def forward(self, time_z, batch_size, n_channels, seq_len):
        time_z = time_z.view(batch_size, n_channels, seq_len, -1)
        time_z = time_z.permute(0, 2, 1, 3).reshape(batch_size * seq_len, n_channels, -1)
        ch_z = self.trans_enc(time_z)
        return ch_z, self.proj_out(ch_z)


class BRaNT(nn.Module):
    def __init__(self, seg_len, d_model, dim_feedforward, max_seq_len,
                 time_layer, time_head, ch_layer, ch_head, band_num):
        super().__init__()
        self.time_encoder = TimeEncoder(
            seg_len, d_model, dim_feedforward, max_seq_len, time_layer, time_head, band_num
        )
        self.channel_encoder = ChannelEncoder(
            seg_len, d_model, dim_feedforward, ch_layer, ch_head
        )

    def forward(self, data, power, mask_indices=None):
        batch_size, n_channels, seq_len, _ = data.shape
        time_z = self.time_encoder(data, power, mask_indices)
        _, rec = self.channel_encoder(time_z, batch_size, n_channels, seq_len)
        return rec.view(batch_size, seq_len, n_channels, -1).permute(0, 2, 1, 3)

    @classmethod
    def from_config(cls, cfg) -> "BRaNT":
        return cls(
            seg_len=cfg.seg_len,
            d_model=cfg.d_model,
            dim_feedforward=cfg.dim_feedforward,
            max_seq_len=cfg.max_patches,
            time_layer=cfg.time_layer,
            time_head=cfg.time_head,
            ch_layer=cfg.ch_layer,
            ch_head=cfg.ch_head,
            band_num=cfg.band_num,
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
