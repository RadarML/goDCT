"""Encoding and decoding of quantized DCT coefficients."""

from torch import Tensor

from .types import Blocks, Coefficients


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
        iters: conjugate-gradient iterations of the fit.
        ridge: pull toward each block's unweighted DCT coefficients.
        near_weight: fit weight near the surface.
        far_weight: fit weight away from the surface.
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
        """
        raise NotImplementedError

    def decode(self, coefs: Coefficients[Tensor]) -> Blocks[Tensor]:
        """Reconstruct the values of a chunk's stored blocks.

        1. Dequantize each coefficient to a multiple of `step`.
        2. Inverse transform the first `k` coefficients to `r`.
        3. Scale to distances, `d = mu * r`.
        """
        raise NotImplementedError
