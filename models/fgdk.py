"""
models/fgdk.py
Frequency-Guided Dynamic Kernel (FGDK) Block  [NOVEL]

Conditions deformable convolution offsets on the FFT magnitude map
so kernels adaptively focus on frequency-attenuated spatial regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

try:
    from torchvision.ops import deform_conv2d
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class DeformConv2d(nn.Module):
    """Lightweight wrapper around torchvision deform_conv2d."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding

        self.weight = nn.Parameter(
            torch.empty(out_ch, in_ch, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # Offset + mask prediction conv
        self.offset_conv = nn.Conv2d(
            in_ch,
            3 * kernel_size * kernel_size,   # 2*k*k offsets + k*k masks
            kernel_size=kernel_size,
            padding=padding
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def forward(self, x: torch.Tensor,
                offset_input: torch.Tensor) -> torch.Tensor:
        out = self.offset_conv(offset_input)
        k2  = self.kernel_size ** 2
        offset = out[:, :2 * k2]
        mask   = torch.sigmoid(out[:, 2 * k2:])
        if TORCHVISION_AVAILABLE:
            return deform_conv2d(x, offset, self.weight, self.bias,
                                 padding=self.padding, mask=mask)
        else:
            # Fallback: plain convolution (no deformation)
            return F.conv2d(x, self.weight, self.bias,
                            padding=self.padding)


class FGDKBlock(nn.Module):
    """
    Frequency-Guided Dynamic Kernel block.

    The offset prediction network receives the sum of the spatial
    feature map and the FFT-magnitude-projected map, making kernel
    deformations explicitly frequency-aware.

    Args:
        in_ch   : input channel count
        out_ch  : output channel count
        fft_ch  : channel count of the FFT magnitude map (default 3)
    """

    def __init__(self, in_ch: int, out_ch: int, fft_ch: int = 3):
        super().__init__()

        # Project FFT magnitude map to in_ch channels
        self.fft_proj = nn.Sequential(
            nn.Conv2d(fft_ch, in_ch, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True)
        )

        # Frequency-conditioned deformable conv (the novel part)
        self.dcn = DeformConv2d(in_ch, out_ch, kernel_size=3, padding=1)

        # BatchNorm + activation after DCN
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # Residual projection if channel counts differ
        self.residual = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self,
                feat: torch.Tensor,
                fft_mag: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat    : spatial feature  (B, in_ch,  H, W)
            fft_mag : FFT magnitude    (B, fft_ch, H, W)  — log-normalised
        Returns:
            output  : (B, out_ch, H, W)
        """
        # Project FFT map to feature space and add
        fft_feat = self.fft_proj(fft_mag)               # (B, in_ch, H, W)

        # Resize fft_feat if spatial dims differ (e.g. after downsampling)
        if fft_feat.shape[2:] != feat.shape[2:]:
            fft_feat = F.interpolate(fft_feat, size=feat.shape[2:],
                                     mode='bilinear', align_corners=False)

        offset_input = feat + fft_feat                  # frequency-conditioned

        out = self.dcn(feat, offset_input)              # (B, out_ch, H, W)
        out = self.relu(self.bn(out))

        # Residual connection
        out = out + self.residual(feat)
        return out
