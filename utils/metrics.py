"""
utils/metrics.py
Evaluation metrics for image enhancement.

Includes: PSNR, SSIM, LPIPS (via lpips package), NIQE, BRISQUE.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


# ------------------------------------------------------------------ #
#  PSNR
# ------------------------------------------------------------------ #
def psnr(pred: torch.Tensor,
         target: torch.Tensor,
         max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio.
    Args:
        pred, target : (B, C, H, W) tensors in [0, max_val]
    Returns:
        average PSNR across the batch (dB)
    """
    mse = F.mse_loss(pred, target, reduction='none')
    mse = mse.view(pred.size(0), -1).mean(dim=1)
    psnr_vals = 10.0 * torch.log10(max_val ** 2 / (mse + 1e-10))
    return psnr_vals.mean().item()


# ------------------------------------------------------------------ #
#  SSIM
# ------------------------------------------------------------------ #
def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)


def ssim(pred: torch.Tensor,
         target: torch.Tensor,
         window_size: int = 11,
         val_range: float = 1.0) -> float:
    """Structural Similarity Index."""
    C1 = (0.01 * val_range) ** 2
    C2 = (0.03 * val_range) ** 2
    pad = window_size // 2

    win = _gaussian_window(window_size).to(pred.device)
    win = win.expand(pred.size(1), 1, window_size, window_size)
    groups = pred.size(1)

    mu1 = F.conv2d(pred,   win, padding=pad, groups=groups)
    mu2 = F.conv2d(target, win, padding=pad, groups=groups)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12   = mu1 * mu2

    sg1  = F.conv2d(pred ** 2,    win, padding=pad, groups=groups) - mu1_sq
    sg2  = F.conv2d(target ** 2,  win, padding=pad, groups=groups) - mu2_sq
    sg12 = F.conv2d(pred * target, win, padding=pad, groups=groups) - mu12

    num = (2 * mu12 + C1) * (2 * sg12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sg1 + sg2 + C2)
    return (num / (den + 1e-8)).mean().item()


# ------------------------------------------------------------------ #
#  LPIPS  (requires: pip install lpips)
# ------------------------------------------------------------------ #
_lpips_fn = None

def lpips(pred: torch.Tensor,
          target: torch.Tensor,
          net: str = 'alex') -> float:
    """
    Learned Perceptual Image Patch Similarity.
    Inputs should be in [0, 1]; internally scaled to [-1, 1].
    """
    global _lpips_fn
    try:
        import lpips as lpips_lib
        if _lpips_fn is None:
            _lpips_fn = lpips_lib.LPIPS(net=net).to(pred.device)
        p = pred   * 2.0 - 1.0
        t = target * 2.0 - 1.0
        with torch.no_grad():
            val = _lpips_fn(p, t)
        return val.mean().item()
    except ImportError:
        return float('nan')


# ------------------------------------------------------------------ #
#  NIQE  (no-reference; requires: pip install piq)
# ------------------------------------------------------------------ #
def niqe(pred: torch.Tensor) -> float:
    """Naturalness Image Quality Evaluator (no-reference)."""
    try:
        from piq import niqe as piq_niqe
        with torch.no_grad():
            return piq_niqe(pred * 255.0, data_range=255.0).item()
    except ImportError:
        return float('nan')


# ------------------------------------------------------------------ #
#  BRISQUE  (no-reference; requires: pip install piq)
# ------------------------------------------------------------------ #
def brisque(pred: torch.Tensor) -> float:
    """Blind/Referenceless Image Spatial Quality Evaluator."""
    try:
        from piq import brisque as piq_brisque
        with torch.no_grad():
            return piq_brisque(pred * 255.0, data_range=255.0).item()
    except ImportError:
        return float('nan')


# ------------------------------------------------------------------ #
#  Composite metric dict (for eval loop)
# ------------------------------------------------------------------ #
def compute_all_metrics(pred: torch.Tensor,
                        target: torch.Tensor) -> dict:
    """
    Compute all reference and no-reference metrics.
    Returns a dict: {psnr, ssim, lpips, niqe, brisque}
    """
    return {
        'psnr':    psnr(pred, target),
        'ssim':    ssim(pred, target),
        'lpips':   lpips(pred, target),
        'niqe':    niqe(pred),
        'brisque': brisque(pred),
    }
