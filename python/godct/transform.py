"""Values to quantized DCT coefficients and back, in torch, on any device.

This is the parallel half of the codec (`spec.md`, Section 8 and Annex
A.1): a block's values are fitted by its first `k` DCT coefficients and
quantized, and dequantized and inverse transformed back, as batched matrix
products. Leave TF32 matrix products off (torch's default): their 10-bit
mantissa exceeds the decoding tolerance of `spec.md`, Section 8.3.
"""

from jaxtyping import Float
from torch import Tensor

from .types import Blocks, Coefficients


class Transform:
    """The DCT of a codec: its parameters, and the encoder's fit options.

    Args:
        k: DCT coefficients kept per block, 1 to 512.
        mu: normalization of values, in the units of the distances; the
            fit is tightest where `|d| <= mu`.
        step: quantizer step, in units of `d / mu`.
        iters: conjugate-gradient iterations of the fit.
        ridge: pull toward a block's plain DCT coefficients, which fixes
            the directions that the weights leave unconstrained.
        near_weight: extra weight of voxels within `mu` of the surface.
        far_weight: weight of voxels farther than `mu` from the surface.
        batch: blocks fitted at a time, to bound memory.
    """

    def __init__(
        self, k: int = 56, mu: float = 0.08, step: float = 0.08, *,
        iters: int = 40, ridge: float = 0.1, near_weight: float = 64.0,
        far_weight: float = 0.1, batch: int = 65536,
    ) -> None:
        raise NotImplementedError

    def encode(self, blocks: Blocks[Tensor]) -> Coefficients[Tensor]:
        """Fit and quantize the coefficients of a chunk's stored blocks.

        Each block's first `k` coefficients minimize a weighted squared
        error that is largest at the surface (`spec.md`, Annex A.1), and
        are rounded to multiples of `step`, half to even, clamped to
        +-32767.
        """
        raise NotImplementedError

    def decode(self, coefs: Coefficients[Tensor]) -> Blocks[Tensor]:
        """Reconstruct the values of a chunk's stored blocks.

        Dequantizes and inverse transforms each block (`spec.md`, Section 8).
        """
        raise NotImplementedError


def dense(blocks: Blocks[Tensor]) -> Float[Tensor, "x8 y8 z8"]:
    """The values of a chunk as a dense grid, NaN where not stored.

    Voxel `8 m + l` of the grid is local voxel `l` of cell `m`. The
    chunk's `layer` tells whether an unstored voxel is EMPTY or UNKNOWN.
    """
    raise NotImplementedError
