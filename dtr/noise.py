"""Resolution operators of DtR on unpacked latents of shape (B, C, H, W).

``coarse(x, h, w)`` is the map D of the paper: it takes a full-resolution latent to its coarse part at the low resolution,
normalised so that white noise stays white noise of unit variance. At half resolution it is 2 x (2 x 2 average pooling);
at other ratios it is a centred crop of the spectrum. ``coarse_adjoint`` is D^T and ``coarse_projector`` is P = D^T D, at
integer ratios, where the presets use them. All operators run in float32, on the device of their input.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fourier_down(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Low-pass and resample by cropping the centred spectrum; white noise keeps unit variance."""
    H, W = x.shape[-2:]
    X = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    cy, cx = H // 2, W // 2
    y0, x0 = cy - h // 2, cx - w // 2
    y = torch.fft.ifft2(torch.fft.ifftshift(X[..., y0:y0 + h, x0:x0 + w], dim=(-2, -1))).real
    return y * (h * w) / (H * W) * ((H * W) / (h * w)) ** 0.5


def coarse(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """D: the coarse part of a full-resolution latent at the low resolution (h, w), white noise kept at unit variance."""
    H, W = x.shape[-2:]
    if H % h == 0 and W % w == 0 and H // h == W // w:
        return float(H // h) * F.avg_pool2d(x.float(), H // h)
    return fourier_down(x, h, w)


def coarse_projector(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """P = D^T D: the part of a full-resolution latent that the low resolution represents."""
    r = x.shape[-2] // h
    return F.interpolate(F.avg_pool2d(x.float(), r), scale_factor=r, mode="nearest")


def coarse_adjoint(y: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """D^T: lift a low-resolution field (e.g. the stage's noise estimate) to the full-resolution grid."""
    r = H // y.shape[-2]
    return F.interpolate(y.float(), scale_factor=r, mode="nearest") / r


def upsample(x0: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Upsample a low-resolution clean estimate to the full-resolution latent grid (bicubic, as in the paper)."""
    return F.interpolate(x0.float(), size=(H, W), mode="bicubic", align_corners=False)
