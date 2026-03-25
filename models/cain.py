"""
models/cain.py
Contrast-Adaptive Instance Normalisation (CA-IN)  [NOVEL]

Replaces standard BN/IN in decoder blocks.
Conditions the affine parameters gamma and beta on the
HGCP contrast-severity vector, so normalisation is
guided by histogram-derived contrast information.

This is the first normalisation layer conditioned on a
histogram-CDF-derived contrast prior -- not in any prior paper.
"""

import torch
import torch.nn as nn


class ContrastAdaptiveIN(nn.Module):
    """
    Instance Normalisation whose gamma/beta are predicted from
    the HGCP severity vector s.

    Args:
        num_features  : channel count C of the feature map
        severity_dim  : dimension of the HGCP severity vector
                        (= feat_dim of the HGCP module, default 64)
    """

    def __init__(self, num_features: int, severity_dim: int = 64):
        super().__init__()
        self.IN        = nn.InstanceNorm2d(num_features, affine=False)
        self.gamma_fc  = nn.Linear(severity_dim, num_features)
        self.beta_fc   = nn.Linear(severity_dim, num_features)

        # Initialise as identity: gamma=1, beta=0
        nn.init.zeros_(self.gamma_fc.weight)
        nn.init.zeros_(self.gamma_fc.bias)
        nn.init.zeros_(self.beta_fc.weight)
        nn.init.zeros_(self.beta_fc.bias)

    def forward(self,
                x: torch.Tensor,
                s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, C, H, W)  feature map
            s : (B, severity_dim)  HGCP severity vector
        Returns:
            (B, C, H, W) normalised and contrast-adapted feature
        """
        normed = self.IN(x)                                    # (B, C, H, W)
        gamma  = self.gamma_fc(s).view(-1, x.size(1), 1, 1)   # (B, C, 1, 1)
        beta   = self.beta_fc(s).view(-1,  x.size(1), 1, 1)   # (B, C, 1, 1)
        # +1 on gamma: identity init so training starts stable
        return normed * (gamma + 1.0) + beta