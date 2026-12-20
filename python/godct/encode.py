"""Fitting and quantizing block coefficients (`spec.md`, Annex A.2)."""

import numpy as np
from jaxtyping import Float, Int16

from . import dct


def fit(
    r: Float[np.ndarray, "n 512"], k: int, iters: int = 40,
    ridge: float = 0.1, near_weight: float = 64.0, far_weight: float = 0.1,
    chunk: int = 16384,
) -> Float[np.ndarray, "n k"]:
    """Fit each block's first `k` coefficients by weighted least squares.

    Minimizes `sum_i w_i (X B - r)_i^2 + ridge |X - X0|^2` per block, where
    `X0` is the block's plain DCT and `w_i = 1 + near_weight (1 - |r_i|)^4`
    for `|r_i| <= 1` and `far_weight` beyond, so the fit is tightest at the
    surface. Solved by batched conjugate gradients.

    Args:
        r: normalized values (distance / mu) of each block's voxels.
        k: coefficients to keep.
        iters: conjugate-gradient iterations.
        ridge: pull toward the plain DCT coefficients, which fixes the
            directions the weights leave unconstrained.
        near_weight: extra weight at the surface.
        far_weight: weight of voxels more than mu from the surface.
        chunk: blocks per batch, to bound memory.
    """
    r = np.asarray(r, dtype=np.float32)
    bk = dct.basis(k).astype(np.float32)
    out = np.empty((len(r), k), dtype=np.float32)
    for a in range(0, len(r), chunk):
        ra = r[a:a + chunk]
        w = np.where(
            np.abs(ra) <= 1,
            1 + near_weight * np.clip(1 - np.abs(ra), 0, None) ** 4,
            far_weight).astype(np.float32)
        x0 = ra @ bk.T
        b = (w * ra) @ bk.T + ridge * x0

        def apply(c: np.ndarray, w: np.ndarray = w) -> np.ndarray:
            return (w * (c @ bk)) @ bk.T + ridge * c

        x = x0.copy()
        res = b - apply(x)
        p = res.copy()
        rs = (res * res).sum(axis=1, keepdims=True)
        for _ in range(iters):
            ap = apply(p)
            alpha = rs / np.maximum((p * ap).sum(axis=1, keepdims=True),
                                    1e-30)
            x += alpha * p
            res -= alpha * ap
            rn = (res * res).sum(axis=1, keepdims=True)
            p = res + rn / np.maximum(rs, 1e-30) * p
            rs = rn
        out[a:a + chunk] = x
    return out


def quantize(
    coefs: Float[np.ndarray, "n k"], step: float,
) -> Int16[np.ndarray, "n k"]:
    """Round to multiples of `step`, half to even, clamped to +-32767."""
    return np.clip(np.rint(coefs / step), -32767, 32767).astype(np.int16)


def encode_blocks(
    distances: Float[np.ndarray, "n 512"], mu: float, step: float, k: int,
) -> Int16[np.ndarray, "n k"]:
    """Quantized coefficients of blocks of signed distances in metres."""
    return quantize(fit(np.asarray(distances) / mu, k), step)


def decode_blocks(
    coefs: Int16[np.ndarray, "n k"], mu: float, step: float,
) -> Float[np.ndarray, "n 512"]:
    """Signed distances in metres of blocks, from quantized coefficients."""
    x = coefs.astype(np.float32) * np.float32(step)
    return np.float32(mu) * dct.inverse(x)
