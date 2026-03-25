"""
models/hgcp.py
Histogram-Guided Contrast Prior (HGCP) Module  [NOVEL]

Computes per-channel CDF of the input image and uses a 1-D CNN
to produce a spatial contrast-severity gate applied to skip features.

v2: fully vectorised GPU histogram (no Python loops over batch/channel).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HGCP(nn.Module):
    """
    Histogram-Guided Contrast Prior module.

    Args:
        n_bins   : number of histogram bins (default 64 — fast, accurate enough)
        feat_dim : channel dimension of the skip feature to be gated
    """

    def __init__(self, n_bins: int = 64, feat_dim: int = 64):
        super().__init__()
        self.n_bins   = n_bins
        self.feat_dim = feat_dim

        # 1-D CNN: maps CDF vector → severity vector
        self.cdf_encoder = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, feat_dim, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1),          # (B, feat_dim, 1)
        )

        # Projection: severity vector → per-channel gate weights
        self.gate_fc = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.Sigmoid()
        )

    def _compute_cdf_fast(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fully vectorised CDF — no Python loops, runs entirely on GPU.

        x       : (B, 3, H, W) in [0, 1]
        returns : (B, 3, n_bins)
        """
        B, C, H, W = x.shape
        N = H * W

        # Quantise pixel values to bin indices: shape (B, C, H*W)
        pix = x.reshape(B, C, N)
        idx = (pix * (self.n_bins - 1)).long().clamp(0, self.n_bins - 1)

        # Scatter-add to build histogram: (B, C, n_bins)
        hist = torch.zeros(B, C, self.n_bins,
                           device=x.device, dtype=x.dtype)
        hist.scatter_add_(2, idx, torch.ones_like(pix))

        # Normalise and cumsum → CDF
        hist = hist / N
        cdf  = torch.cumsum(hist, dim=2)            # (B, C, n_bins)
        return cdf

    def forward(self,
                x: torch.Tensor,
                skip_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x         : input image  (B, 3, H, W)  in [0, 1]
            skip_feat : skip feature (B, feat_dim, Hs, Ws)
        Returns:
            gated skip feature (B, feat_dim, Hs, Ws)
        """
        cdf  = self._compute_cdf_fast(x)            # (B, 3, n_bins)
        sv   = self.cdf_encoder(cdf).squeeze(-1)    # (B, feat_dim)
        gate = self.gate_fc(sv)                     # (B, feat_dim)
        gate = gate.view(gate.size(0), gate.size(1), 1, 1)
        return skip_feat * gate