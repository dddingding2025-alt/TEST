from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RawEpochEncoder(nn.Module):
    def __init__(self, base_channels: int = 64, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=25, stride=5, padding=12),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=15, stride=3, padding=7),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(base_channels * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_channels * 2, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectralEpochEncoder(nn.Module):
    def __init__(self, spectral_bins: int = 32, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.spectral_bins = spectral_bins
        self.proj = nn.Sequential(
            nn.LayerNorm(spectral_bins),
            nn.Linear(spectral_bins, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.rfft(x.squeeze(1), dim=-1).abs().clamp_min(1e-6).log()
        spectrum = F.adaptive_avg_pool1d(spectrum.unsqueeze(1), self.spectral_bins).squeeze(1)
        return self.proj(spectrum)


class N1SpectralTemporalNet(nn.Module):
    def __init__(
        self,
        raw_channels: int = 1,
        base_channels: int = 64,
        spectral_bins: int = 32,
        hidden_dim: int = 128,
        context_layers: int = 2,
        dropout: float = 0.1,
        use_spectral: bool = True,
        use_transition_head: bool = True,
        n_classes: int = 5,
    ):
        super().__init__()
        if raw_channels != 1:
            raise ValueError("Only single-channel EEG is supported for this Sleep-EDF protocol")
        self.use_spectral = use_spectral
        self.use_transition_head = use_transition_head
        self.raw = RawEpochEncoder(base_channels=base_channels, out_dim=hidden_dim, dropout=dropout)
        if use_spectral:
            self.spectral = SpectralEpochEncoder(spectral_bins=spectral_bins, out_dim=hidden_dim, dropout=dropout)
            fusion_dim = hidden_dim * 2
        else:
            fusion_dim = hidden_dim
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.context = nn.TransformerEncoder(encoder_layer, num_layers=context_layers)
        self.stage_head = nn.Linear(hidden_dim, n_classes)
        self.transition_head = nn.Linear(hidden_dim, 2) if use_transition_head else None

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, context, channels, samples = x.shape
        flat = x.reshape(batch * context, channels, samples)
        features = [self.raw(flat)]
        if self.use_spectral:
            features.append(self.spectral(flat))
        epoch_features = self.fusion(torch.cat(features, dim=-1)).reshape(batch, context, -1)
        contextual = self.context(epoch_features)
        center = contextual[:, context // 2]
        out = {"stage_logits": self.stage_head(center)}
        if self.transition_head is not None:
            out["transition_logits"] = self.transition_head(center)
        return out
