"""The seed's noise as the paper's GPU draws it, on any device.

torch.randn on a CUDA generator draws Philox4x32-10 numbers (Salmon et al., SC 2011) thread by thread: thread t of a
launch of T threads takes subsequence t, and each of its calls gives four normal numbers by Box-Muller. T depends on
the GPU's number of SMs, so a GPU with fewer SMs than the paper's RTX PRO 6000 Blackwell gives a seed other noise.
paper_randn draws the numbers of the paper GPU's launch on any device. They differ from the GPU's by about 1e-6, as the
GPU's sine is a fast approximation, so about 0.03% of the bfloat16 values differ.
"""
from __future__ import annotations

import torch

M0, M1, W0, W1, MASK = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85, 0xFFFFFFFF
INV, INV_2PI = 2.0 ** -32, 6.2831854820251465 * 2.0 ** -32      # curand's float32 constants


def _blocks(n: int, sms: int = 188, threads_per_sm: int = 1536) -> int:
    """Blocks of 256 threads in PyTorch's launch for n numbers (default: the paper's GPU)."""
    return min(-(-n // 256), sms * (threads_per_sm // 256))


def same_launch_as_paper(n: int, device) -> bool:
    p = torch.cuda.get_device_properties(device)
    return _blocks(n, p.multi_processor_count, p.max_threads_per_multi_processor) == _blocks(n)


def paper_randn(n: int, seed: int, device) -> torch.Tensor:
    """The n float32 numbers that torch.randn draws on the paper's GPU from a CUDA generator seeded with ``seed``."""
    T = 256 * _blocks(n)
    i = torch.arange(n, device=device)
    k, j, t = i // (4 * T), i % (4 * T) // T, i % T              # number i is value j of call k of thread t
    c0, c1, c2, c3 = k, 0, t, 0
    k0, k1 = seed & MASK, seed >> 32 & MASK
    for _ in range(10):                                          # int64 products are taken modulo 2^64
        p0, p1 = c0 * M0, c2 * M1
        c0, c1, c2, c3 = (p1 >> 32 & MASK) ^ c1 ^ k0, p1 & MASK, (p0 >> 32 & MASK) ^ c3 ^ k1, p0 & MASK
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    x, y = torch.where(j < 2, c0, c2), torch.where(j < 2, c1, c3)
    u = (x.float().double() * INV + INV / 2).float()              # the fused multiply-adds of curand's Box-Muller
    v = (y.float().double() * INV_2PI + INV_2PI / 2).float().double()
    return torch.where(j % 2 == 0, v.sin(), v.cos()).float() * torch.sqrt(-2 * torch.log(u))
