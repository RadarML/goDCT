"""Decoding and fitting blocks with torch, on any device (needs `torch`).

Entropy decoding is serial and runs on the CPU ([Map.tile][godct.Map.tile]);
it yields each tile's block layer and quantized coefficients. This module
does the parallel parts: dequantization and the inverse DCT
(`spec.md`, Section 9), placing blocks in a dense grid, and the encoder's
coefficient fit (Annex A.2), as batched matrix products.

Values match the numpy functions of [godct.encode][godct.encode] to float32
rounding. Leave TF32 matrix products off (torch's default): their 10-bit
mantissa exceeds the decoding tolerance of `spec.md`, Section 9.3.
"""

import math

import torch
from jaxtyping import Float, Int8, Int16
from torch import Tensor

from . import dct
from .map import OCCUPIED


def basis(
    k: int, device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Float[Tensor, "k 512"]:
    """[dct.basis][godct.dct.basis] as a tensor."""
    return torch.tensor(dct.basis(k), device=device, dtype=dtype)


def decode_blocks(
    coefs: Int16[Tensor, "n k"], mu: float, step: float,
) -> Float[Tensor, "n 512"]:
    """Signed distances in metres of blocks, from quantized coefficients.

    Voxel i of a block is local voxel (x, y, z) with i = 64 x + 8 y + z.
    """
    x = coefs.to(torch.float32) * step
    return mu * (x @ basis(coefs.shape[1], coefs.device))


def dense_tile(
    layer: Int8[Tensor, "t t t"], coefs: Int16[Tensor, "n k"], mu: float,
    step: float,
) -> Float[Tensor, "x y z"]:
    """Decode one tile into a dense grid of signed distances in metres.

    The grid has 8 voxels per cell of `layer` on each axis; voxel (x, y, z)
    of the grid is voxel `8 T t + (x, y, z)` of the world grid, for tile
    index t and tile edge T blocks. Voxels of blocks that are not stored are
    NaN: `layer` tells whether they were seen empty or are unknown.

    Args:
        layer: the tile's block layer, as [Map.layer][godct.Map.layer] gives
            it.
        coefs: the tile's quantized coefficients, one row per OCCUPIED cell
            of `layer` in C order.
        mu: normalization of values, in metres (`MapParams.mu`).
        step: quantizer step (`MapParams.step`).
    """
    t = layer.shape[0]
    occupied = layer == OCCUPIED
    if int(occupied.sum()) != coefs.shape[0]:
        raise ValueError(
            f"{coefs.shape[0]} coefficient rows for "
            f"{int(occupied.sum())} OCCUPIED cells")
    out = torch.full((8 * t,) * 3, math.nan, device=coefs.device)
    # View the grid as [cell x, cell y, cell z, voxel x, voxel y, voxel z] to
    # write every stored block in place.
    blocks = out.view(t, 8, t, 8, t, 8).permute(0, 2, 4, 1, 3, 5)
    blocks[occupied.to(coefs.device)] = decode_blocks(
        coefs, mu, step).view(-1, 8, 8, 8)
    return out


def fit(
    r: Float[Tensor, "n 512"], k: int, iters: int = 40, ridge: float = 0.1,
    near_weight: float = 64.0, far_weight: float = 0.1, chunk: int = 65536,
) -> Float[Tensor, "n k"]:
    """Fit each block's first `k` coefficients by weighted least squares.

    The torch version of [godct.encode.fit][godct.encode.fit], with the same
    arguments; see there for the objective.
    """
    r = r.to(torch.float32)
    bk = basis(k, r.device)
    out = torch.empty(len(r), k, device=r.device)
    for a in range(0, len(r), chunk):
        ra = r[a:a + chunk]
        w = torch.where(
            ra.abs() <= 1,
            1 + near_weight * (1 - ra.abs()).clamp_min(0) ** 4,
            torch.full_like(ra, far_weight))
        x0 = ra @ bk.T
        b = (w * ra) @ bk.T + ridge * x0

        def apply(c: Tensor, w: Tensor = w) -> Tensor:
            return (w * (c @ bk)) @ bk.T + ridge * c

        x = x0.clone()
        res = b - apply(x)
        p = res.clone()
        rs = (res * res).sum(dim=1, keepdim=True)
        for _ in range(iters):
            ap = apply(p)
            alpha = rs / (p * ap).sum(dim=1, keepdim=True).clamp_min(1e-30)
            x += alpha * p
            res -= alpha * ap
            rn = (res * res).sum(dim=1, keepdim=True)
            p = res + rn / rs.clamp_min(1e-30) * p
            rs = rn
        out[a:a + chunk] = x
    return out


def quantize(coefs: Float[Tensor, "n k"], step: float) -> Int16[Tensor, "n k"]:
    """Round to multiples of `step`, half to even, clamped to +-32767."""
    return torch.round(coefs / step).clamp(-32767, 32767).to(torch.int16)


def encode_blocks(
    distances: Float[Tensor, "n 512"], mu: float, step: float, k: int,
) -> Int16[Tensor, "n k"]:
    """Quantized coefficients of blocks of signed distances in metres."""
    return quantize(fit(distances / mu, k), step)
