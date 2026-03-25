"""
losses/ddpr_loss.py
Dual-Domain Progressive Reconstruction (DDPR) Loss  [NOVEL]

Progressively shifts training emphasis from pixel-domain (L1)
to frequency-domain (FFT) supervision using sigmoid schedules.

L_total(e) = L1  +  λ_S(e)·L_SSIM  +  λ_F(e)·L_FFT

λ_S(e) = λ_S_max · sigmoid((e - e1) / τ)
λ_F(e) = λ_F_max · sigmoid((e - e2) / τ)

Default: λ_S_max=0.15, λ_F_max=0.12, e1=20, e2=60, τ=10
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ------------------------------------------------------------------ #
#  SSIM helper
# ------------------------------------------------------------------ #
def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, sigma: float = 1.5,
                 val_range: float = 1.0):
        super().__init__()
        self.val_range = val_range
        k = _gaussian_kernel(window_size, sigma)
        self.register_buffer('kernel', k.repeat(3, 1, 1, 1))
        self.window_size = window_size
        self.pad = window_size // 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1 = (0.01 * self.val_range) ** 2
        C2 = (0.03 * self.val_range) ** 2
        pad = self.pad
        groups = pred.size(1)

        # Move kernel to the same device as the input tensors (fixes CPU/CUDA mismatch)
        kernel = self.kernel.to(pred.device)
        kernel = kernel.expand(groups, 1, kernel.size(2), kernel.size(3))

        mu1 = F.conv2d(pred,   kernel, padding=pad, groups=groups)
        mu2 = F.conv2d(target, kernel, padding=pad, groups=groups)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu12   = mu1 * mu2

        sg1  = F.conv2d(pred   ** 2, kernel, padding=pad, groups=groups) - mu1_sq
        sg2  = F.conv2d(target ** 2, kernel, padding=pad, groups=groups) - mu2_sq
        sg12 = F.conv2d(pred * target, kernel, padding=pad, groups=groups) - mu12

        num = (2 * mu12 + C1) * (2 * sg12 + C2)
        den = (mu1_sq + mu2_sq + C1) * (sg1 + sg2 + C2)
        ssim_map = num / (den + 1e-8)
        return 1.0 - ssim_map.mean()


# ------------------------------------------------------------------ #
#  FFT loss helper
# ------------------------------------------------------------------ #
def fft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 distance between magnitude spectra."""
    pred_f   = torch.fft.fft2(pred,   norm='ortho')
    target_f = torch.fft.fft2(target, norm='ortho')
    return F.l1_loss(torch.abs(pred_f), torch.abs(target_f))


# ------------------------------------------------------------------ #
#  DDPR Loss (progressive scheduler)
# ------------------------------------------------------------------ #
class DDPRLoss(nn.Module):
    """
    Dual-Domain Progressive Reconstruction Loss.

    Args:
        lam_s_max : maximum SSIM loss weight   (default 0.15)
        lam_f_max : maximum FFT  loss weight   (default 0.12)
        e1        : epoch at which SSIM weight reaches 50% of max
        e2        : epoch at which FFT  weight reaches 50% of max
        tau       : transition sharpness (sigmoid scale)
    """

    def __init__(self,
                 lam_s_max: float = 0.15,
                 lam_f_max: float = 0.05,
                 e1: int = 20,
                 e2: int = 100,
                 tau: float = 20.0):
        super().__init__()
        self.lam_s_max = lam_s_max
        self.lam_f_max = lam_f_max
        self.e1  = e1
        self.e2  = e2
        self.tau = tau
        self.ssim = SSIMLoss()

    def _sigmoid_schedule(self, epoch: int, centre: int) -> float:
        return 1.0 / (1.0 + math.exp(-(epoch - centre) / self.tau))

    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                epoch: int) -> dict:
        """
        Args:
            pred   : (B, 3, H, W) network output in [0, 1]
            target : (B, 3, H, W) ground truth in [0, 1]
            epoch  : current training epoch (0-indexed)
        Returns:
            dict with keys: 'total', 'l1', 'ssim', 'fft',
                            'lam_s', 'lam_f'
        """
        lam_s = self.lam_s_max * self._sigmoid_schedule(epoch, self.e1)
        lam_f = self.lam_f_max * self._sigmoid_schedule(epoch, self.e2)

        l1   = F.l1_loss(pred, target)
        lssim = self.ssim(pred, target)
        lfft  = fft_loss(pred, target)

        total = l1 + lam_s * lssim + lam_f * lfft

        return {
            'total': total,
            'l1':    l1.item(),
            'ssim':  lssim.item(),
            'fft':   lfft.item(),
            'lam_s': lam_s,
            'lam_f': lam_f,
        }