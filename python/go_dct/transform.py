"""Encoding and decoding of quantized DCT coefficients."""

import itertools
import math
from functools import cache

import torch
from jaxtyping import Float
from torch import Tensor

from .types import Blocks, Coefficients, State


def _stored(layer: Tensor) -> int:
    return int((layer == State.STORED).sum())


class Transform:
    """DCT transform and quantization for goDCT.

    An encoder and a decoder must use the same `k`, `mu` and `step`; the
    other arguments only affect encoding.

    - Values are coded as `r = d / mu`.
    - The quantizer step in distance units is `mu * step`, so a larger `mu`
      widens the band around the surface (`|d| <= mu`) that the fit weights
      most, and also coarsens the quantization.

    Args:
        k: DCT coefficients kept per block; 1 to 512.
        mu: distance scaling factor, in units of the SDF distance.
        step: quantizer step, in units of `r`.
        ridge: pull toward each block's unweighted DCT coefficients.
        near_weight: fit weight near the surface.
        far_weight: fit weight away from the surface.
        batch: blocks fitted at a time, to bound memory; a batch takes about
            `batch * k^2 * 8` bytes (0.2GB for 8192 at `k=56`).
    """

    def __init__(
        self, k: int = 56, mu: float = 0.08, step: float = 0.08, *,
        ridge: float = 0.1, near_weight: float = 64.0,
        far_weight: float = 0.1, batch: int = 8192,
    ) -> None:
        if not 1 <= k <= 512:
            raise ValueError(f"K = {k} is out of range")
        if not (mu > 0 and step > 0):
            raise ValueError("mu and step must be positive")
        if min(ridge, near_weight, far_weight) < 0 or ridge + far_weight <= 0:
            raise ValueError(
                "the weights and ridge must be non-negative, and far_weight "
                "and ridge must not both be zero")
        self.k, self.mu, self.step = k, mu, step
        self.ridge = ridge
        self.near_weight, self.far_weight = near_weight, far_weight
        self.batch = batch

    def __repr__(self) -> str:
        return f"Transform(k={self.k}, mu={self.mu}, step={self.step})"

    @classmethod
    @cache
    def _basis(
        cls, k: int, device: torch.device, dtype: torch.dtype = torch.float32,
    ) -> Float[Tensor, "k 512"]:
        """Orthonormal 3D DCT-II basis of the first `k` coefficients.

        Row `j` is coefficient `j`'s basis function over a block's voxels,
        with coefficients in zigzag order: the triples `(u, v, w)` sorted by
        `(u + v + w, u, v, w)`. Values are `coefs @ basis` and coefficients
        are `values @ basis.T`. Built in float64, then cast to `dtype` on
        `device`.
        """
        n = torch.arange(8, dtype=torch.float64)
        d = torch.cos(torch.pi * (2 * n[None] + 1) * n[:, None] / 16)
        d *= math.sqrt(2 / 8)
        d[0] /= math.sqrt(2)
        order = sorted(itertools.product(range(8), repeat=3),
                       key=lambda t: (sum(t), *t))
        u, v, w = torch.tensor(order[:k]).T
        b = torch.einsum("ja,jb,jc->jabc", d[u], d[v], d[w])
        return b.reshape(k, 512).to(device, dtype)

    @classmethod
    @cache
    def _products(
        cls, k: int, device: torch.device, dtype: torch.dtype = torch.float32,
    ) -> Float[Tensor, "kk 512"]:
        """Products of pairs of basis rows, row `j * k + l` for rows `j, l`.

        A block's weighted normal matrix `B W B^T`, flattened, is
        `w @ products.T`.
        """
        b = cls._basis(k, device, dtype)
        return (b[:, None] * b[None]).reshape(k * k, 512)

    def _fit(self, r: Float[Tensor, "n 512"]) -> Float[Tensor, "n k"]:
        """Fit each block's first `k` coefficients by weighted least squares.

        Minimizes `sum_i w_i (X B - r)_i^2 + ridge |X - X0|^2` per block,
        where `X0` is the block's unweighted DCT coefficients and
        `w_i = 1 + near_weight (1 - |r_i|)^4` for `|r_i| <= 1` and
        `far_weight` beyond, so the fit is tightest at the surface. Solved
        exactly from each block's normal equations,
        `(B W B^T + ridge I) X = B W r + ridge X0`, by a batched Cholesky
        factorization; the weights and the ridge keep the matrix positive
        definite.

        Args:
            r: normalized values `d / mu` of each block's voxels.
        """
        r = r.to(torch.float32)
        bk = self._basis(self.k, r.device)
        bb = self._products(self.k, r.device)
        out = torch.empty(len(r), self.k, device=r.device)
        for a in range(0, len(r), self.batch):
            ra = r[a:a + self.batch]
            w = torch.where(
                ra.abs() <= 1,
                1 + self.near_weight * (1 - ra.abs()).clamp_min(0) ** 4,
                torch.full_like(ra, self.far_weight))
            lhs = (w @ bb.T).view(-1, self.k, self.k)
            lhs.diagonal(dim1=1, dim2=2).add_(self.ridge)
            rhs = (w * ra) @ bk.T + self.ridge * (ra @ bk.T)
            chol, _ = torch.linalg.cholesky_ex(lhs)
            out[a:a + self.batch] = torch.cholesky_solve(
                rhs[..., None], chol)[..., 0]
        return out

    def encode(self, blocks: Blocks[Tensor]) -> Coefficients[Tensor]:
        """Fit and quantize the coefficients of a chunk's stored blocks.

        1. Normalize each block's values to `r = d / mu`.
        2. Fit the block's first `k` DCT coefficients, in zigzag order, to
           `r` by weighted least squares:
            - Voxels within `mu` of the surface get weight
              `1 + near_weight * (1 - |r|)^4`, and all others
              `far_weight`, so the fit is tightest at the surface.
            - An L2 regularization (ridge) term pulls the fit toward the
              block's unweighted DCT coefficients, which keeps it stable
              away from the surface.
        3. Round the coefficients to multiples of `step`, half to even, and
           clamp them to +-32767.

        Raises:
            ValueError: if `values` does not have one row of 512 per STORED
                cell.
        """
        n = _stored(blocks.layer)
        if tuple(blocks.values.shape) != (n, 512):
            raise ValueError(
                f"values of shape {tuple(blocks.values.shape)} for {n} "
                "stored blocks")
        x = self._fit(blocks.values / self.mu)
        coefs = torch.round(x / self.step).clamp(-32767, 32767)
        return Coefficients(layer=blocks.layer, coefs=coefs.to(torch.int16))

    def decode(self, coefs: Coefficients[Tensor]) -> Blocks[Tensor]:
        """Reconstruct the values of a chunk's stored blocks.

        1. Dequantize each coefficient to a multiple of `step`.
        2. Inverse transform the first `k` coefficients to `r`.
        3. Scale to distances, `d = mu * r`.

        Raises:
            ValueError: if `coefs` does not have one row of `k` per STORED
                cell.
        """
        n = _stored(coefs.layer)
        if tuple(coefs.coefs.shape) != (n, self.k):
            raise ValueError(
                f"coefficients of shape {tuple(coefs.coefs.shape)} for {n} "
                f"stored blocks of K = {self.k}")
        c = coefs.coefs
        x = c.to(torch.float32) * self.step
        values = self.mu * (x @ self._basis(self.k, c.device))
        return Blocks(layer=coefs.layer, values=values)
