"""
models/wcce_net.py
WCCE-Net: Weak Contrast CNN Enhancement Network

Full architecture integrating:
  - Dual preprocessing : FFT map + HGCP prior extraction
  - U-Net encoder      : 3 × FGDK blocks + deformable conv
  - Restormer bottleneck
  - U-Net decoder      : RCAB/CBAM + HGCP-gated skip connections
  - PixelShuffle upsampling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hgcp             import HGCP
from .fgdk             import FGDKBlock
from .restormer_block  import RestormerBottleneck
from .attention_blocks import RCAB, CBAM
from .cain             import ContrastAdaptiveIN


# ------------------------------------------------------------------ #
#  Utility blocks
# ------------------------------------------------------------------ #
class ConvBnRelu(nn.Module):
    def __init__(self, in_ch: int, out_ch: int,
                 kernel: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownsampleBlock(nn.Module):
    """2× spatial downsampling using strided conv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 2, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class PixelShuffleUp(nn.Module):
    """2× upsampling using sub-pixel convolution (PixelShuffle)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1, bias=False)
        self.ps   = nn.PixelShuffle(2)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.ps(self.conv(x))))


# ------------------------------------------------------------------ #
#  FFT Preprocessing
# ------------------------------------------------------------------ #
def compute_fft_magnitude(x: torch.Tensor) -> torch.Tensor:
    """
    Compute log-normalised 2-D FFT magnitude spectrum.

    Args:
        x : (B, 3, H, W) normalised input image [0, 1]
    Returns:
        fft_mag : (B, 3, H, W) magnitude spectrum in [0, 1]
    """
    # FFT over spatial dims
    f  = torch.fft.fft2(x, norm='ortho')
    f  = torch.fft.fftshift(f, dim=(-2, -1))   # centre DC component
    mag = torch.abs(f)                           # (B, 3, H, W)
    mag = torch.log1p(mag)                       # log-compress

    # Normalise to [0, 1] per sample
    B = mag.size(0)
    mn = mag.view(B, -1).min(dim=1)[0].view(B, 1, 1, 1)
    mx = mag.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1)
    mag = (mag - mn) / (mx - mn + 1e-8)
    return mag


# ------------------------------------------------------------------ #
#  Decoder stage (RCAB or CBAM + HGCP-gated skip + PixelShuffle up)
# ------------------------------------------------------------------ #
class DecoderStage(nn.Module):
    """
    One decoder stage:
      1. Receive upsampled feature + HGCP-gated skip feature
      2. Concatenate and fuse
      3. Apply CA-IN (contrast-adaptive normalisation)
      4. Apply RCAB or CBAM attention
      5. PixelShuffle upsample to next resolution

    Args:
        in_ch        : channels coming in from previous decoder stage
        skip_ch      : channels of the skip connection
        out_ch       : channels after fusion (and going to next stage)
        attn_type    : 'rcab' or 'cbam'
        upsample     : whether to apply PixelShuffle 2x at the end
        severity_dim : dim of HGCP severity vector for CA-IN
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 attn_type: str = 'rcab', upsample: bool = True,
                 severity_dim: int = 64):
        super().__init__()

        fused_ch = in_ch + skip_ch

        self.fuse = nn.Conv2d(fused_ch, out_ch, 3, padding=1, bias=False)
        self.cain = ContrastAdaptiveIN(out_ch, severity_dim=severity_dim)
        self.relu = nn.ReLU(inplace=True)

        if attn_type == 'rcab':
            self.attn = RCAB(out_ch)
        else:
            self.attn = CBAM(out_ch)

        self.up = PixelShuffleUp(out_ch, out_ch // 2) if upsample else None

    def forward(self,
                x: torch.Tensor,
                skip: torch.Tensor,
                s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x    : decoder feature (B, in_ch, H, W)
            skip : HGCP-gated skip feature (B, skip_ch, H, W)
            s    : HGCP severity vector (B, severity_dim)
        """
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode='bilinear', align_corners=False)

        x = self.fuse(torch.cat([x, skip], dim=1))
        x = self.relu(self.cain(x, s))         # CA-IN replaces BN here
        x = self.attn(x)
        if self.up is not None:
            x = self.up(x)
        return x


# ------------------------------------------------------------------ #
#  WCCE-Net  (full model)
# ------------------------------------------------------------------ #
class WCCENet(nn.Module):
    """
    Weak Contrast CNN Enhancement Network.

    Args:
        base_ch         : base channel count (default 64)
        bottleneck_depth: number of Restormer blocks (default 4)
        n_bins          : histogram bins for HGCP (default 256)
        num_heads       : attention heads in bottleneck (default 8)
    """

    def __init__(self,
                 base_ch: int = 64,
                 bottleneck_depth: int = 4,
                 n_bins: int = 256,
                 num_heads: int = 8):
        super().__init__()

        c1 = base_ch          #  64
        c2 = base_ch * 2      # 128
        c3 = base_ch * 4      # 256

        # --------------------------------------------------------
        #  Input stem: 3-channel image → c1 features
        # --------------------------------------------------------
        self.input_stem = ConvBnRelu(3, c1)

        # --------------------------------------------------------
        #  Encoder: 3 FGDK stages with 2× downsampling between
        # --------------------------------------------------------
        self.enc1 = FGDKBlock(c1, c1, fft_ch=3)   # S   (H, W)
        self.down1 = DownsampleBlock(c1, c2)

        self.enc2 = FGDKBlock(c2, c2, fft_ch=3)   # S/2 (H/2, W/2)
        self.down2 = DownsampleBlock(c2, c3)

        self.enc3 = FGDKBlock(c3, c3, fft_ch=3)   # S/4 (H/4, W/4)
        self.down3 = DownsampleBlock(c3, c3)

        # Deformable conv at deepest encoder level
        self.dcn_final = ConvBnRelu(c3, c3)

        # --------------------------------------------------------
        #  Restormer bottleneck
        # --------------------------------------------------------
        self.bottleneck = RestormerBottleneck(
            dim=c3, depth=bottleneck_depth, num_heads=num_heads)

        # --------------------------------------------------------
        #  HGCP modules (one per skip connection level)
        # --------------------------------------------------------
        self.hgcp1 = HGCP(n_bins=n_bins, feat_dim=c1)
        self.hgcp2 = HGCP(n_bins=n_bins, feat_dim=c2)
        self.hgcp3 = HGCP(n_bins=n_bins, feat_dim=c3)

        # --------------------------------------------------------
        #  Decoder: 3 stages, upsample back to full resolution
        # --------------------------------------------------------
        # Stage 3: (c3 from bottleneck) + (c3 skip) → c3 → up → c2
        self.dec3 = DecoderStage(c3, c3, c3, attn_type='rcab',
                                 upsample=True, severity_dim=c1)

        # Stage 2: (c2 from dec3 PixelShuffle) + (c2 skip) → c2 → up → c1
        self.dec2 = DecoderStage(c2, c2, c2, attn_type='cbam',
                                 upsample=True, severity_dim=c1)

        # Stage 1: (c1 from dec2 PixelShuffle) + (c1 skip) → c1 → no up
        self.dec1 = DecoderStage(c1, c1, c1, attn_type='rcab',
                                 upsample=False, severity_dim=c1)

        # --------------------------------------------------------
        #  Intermediate supervision head (dec2 output → 3 channels)
        #  Only used during training; discarded at inference.
        # --------------------------------------------------------
        self.aux_head = nn.Sequential(
            nn.Conv2d(c1, 3, 3, padding=1),
            nn.Tanh(),
        )

        # --------------------------------------------------------
        #  Output head: c1 → 3 (RGB), residual learning
        # --------------------------------------------------------
        self.output_head = nn.Sequential(
            ConvBnRelu(c1, c1),
            nn.Conv2d(c1, 3, 3, padding=1),
            nn.Tanh(),           # output in [-1, 1]; shift to [0,1] outside
        )

    def forward(self,
                x: torch.Tensor,
                return_aux: bool = False):
        """
        Args:
            x          : (B, 3, H, W) low-contrast input [0, 1]
            return_aux : if True, also return intermediate supervision
                         output from dec2 (used during training only)
        Returns:
            out        : (B, 3, H, W) enhanced image in [0, 1]
            aux_out    : (B, 3, H, W) aux output [0,1] — only if return_aux=True
        """

        # ---- FFT magnitude map (shared across all FGDK blocks) ----
        fft_mag = compute_fft_magnitude(x)              # (B, 3, H, W)

        # ---- Input stem ----
        feat = self.input_stem(x)                       # (B, c1, H, W)

        # ---- Encoder ----
        s1  = self.enc1(feat, fft_mag)                  # (B, c1, H,   W)
        s1d = self.down1(s1)                            # (B, c2, H/2, W/2)

        fft2 = F.interpolate(fft_mag, size=s1d.shape[2:],
                             mode='bilinear', align_corners=False)
        s2  = self.enc2(s1d, fft2)                      # (B, c2, H/2, W/2)
        s2d = self.down2(s2)                            # (B, c3, H/4, W/4)

        fft3 = F.interpolate(fft_mag, size=s2d.shape[2:],
                             mode='bilinear', align_corners=False)
        s3  = self.enc3(s2d, fft3)                      # (B, c3, H/4, W/4)
        s3d = self.down3(s3)                            # (B, c3, H/8, W/8)
        s3d = self.dcn_final(s3d)

        # ---- Bottleneck ----
        bot = self.bottleneck(s3d)                      # (B, c3, H/8, W/8)

        # ---- HGCP-gated skip connections ----
        # hgcp1 also exposes the severity vector (squeezed inside HGCP.forward)
        # We extract it here by calling the cdf_encoder + gate_fc manually.
        # For simplicity we call hgcp1 and reuse its gate as the severity s_vec.
        sk3 = self.hgcp3(x, s3)                         # (B, c3, H/4, W/4)
        sk2 = self.hgcp2(x, s2)                         # (B, c2, H/2, W/2)
        sk1 = self.hgcp1(x, s1)                         # (B, c1, H,   W)

        # Extract severity vector (s_vec) from HGCP1 for CA-IN
        # shape: (B, c1) — recompute cheaply using HGCP's encoder
        cdf       = self.hgcp1._compute_cdf_fast(x)     # (B, 3, n_bins)
        s_vec     = self.hgcp1.cdf_encoder(cdf).squeeze(-1)   # (B, c1)

        # ---- Decoder ----
        bot_up = F.interpolate(bot, size=sk3.shape[2:],
                               mode='bilinear', align_corners=False)

        d3 = self.dec3(bot_up, sk3, s_vec)              # (B, c2, H/2, W/2)
        d2 = self.dec2(d3,     sk2, s_vec)              # (B, c1, H,   W)

        # ---- Intermediate supervision output (only for training) ----
        if return_aux:
            aux_raw = self.aux_head(d2)                 # (B, 3, H, W) in [-1,1]
            aux_out = torch.clamp((aux_raw + 1.0) / 2.0 + x * 0.1, 0.0, 1.0)

        d1 = self.dec1(d2, sk1, s_vec)                  # (B, c1, H,   W)

        # ---- Output (residual learning) ----
        out = self.output_head(d1)                      # (B, 3, H, W) in [-1,1]
        out = (out + 1.0) / 2.0                         # shift to [0, 1]
        out = torch.clamp(out + x * 0.1, 0.0, 1.0)

        if return_aux:
            return out, aux_out
        return out