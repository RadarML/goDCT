"""The 3D DCT of a block and its zigzag order (`spec.md`, Sections 8-9).

A block's 512 voxels are indexed i = 64 x + 8 y + z (C order over
[x, y, z]), the same order as cells in a tile.
"""

from functools import cache

import numpy as np
from jaxtyping import Float, Int

BLOCK = 8


@cache
def zigzag(k: int) -> Int[np.ndarray, "k 3"]:
    """The first `k` triples (u, v, w), sorted by (u + v + w, u, v, w)."""
    tri = sorted(
        ((u, v, w) for u in range(8) for v in range(8) for w in range(8)),
        key=lambda t: (sum(t), *t))
    return np.array(tri[:k], dtype=np.int64)


def shells(k: int) -> Int[np.ndarray, "k"]:
    """Shell u + v + w of each of the first `k` zigzag coefficients."""
    return zigzag(k).sum(axis=1)


@cache
def basis(k: int) -> Float[np.ndarray, "k 512"]:
    """Orthonormal 3D DCT-II basis of the first `k` zigzag coefficients.

    Row j is coefficient j's basis function over the block's voxels, so
    values are `coefs @ basis(k)` and coefficients are `r @ basis(k).T`.
    """
    n = np.arange(BLOCK)
    d = np.cos(np.pi * (2 * n[None] + 1) * n[:, None] / (2 * BLOCK))
    d *= np.sqrt(2 / BLOCK)
    d[0] /= np.sqrt(2)
    tri = zigzag(k)
    b = np.einsum("ja,jb,jc->jabc", d[tri[:, 0]], d[tri[:, 1]], d[tri[:, 2]])
    out = b.reshape(k, BLOCK**3)
    out.flags.writeable = False
    return out


def inverse(
    coefs: Float[np.ndarray, "n k"],
) -> Float[np.ndarray, "n 512"]:
    """Values of blocks from their first K coefficients."""
    return coefs @ basis(coefs.shape[1]).astype(coefs.dtype)


def forward(
    values: Float[np.ndarray, "n 512"], k: int,
) -> Float[np.ndarray, "n k"]:
    """The first `k` zigzag coefficients of blocks."""
    return values @ basis(k).astype(values.dtype).T
