"""Random chunks for the tests."""

import numpy as np

from go_dct.types import Coefficients, State

K = 56


def random_layer(
    rng: np.random.Generator, shape: tuple[int, int, int],
) -> np.ndarray:
    """States with spatial structure: unknown below a wavy surface."""
    x, y, z = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    height = (shape[2] / 2 + 2 * np.sin(x / 3)
              + rng.integers(-1, 2, size=(shape[0], shape[1], 1)))
    layer = np.where(z < height - 1, State.UNKNOWN, State.EMPTY)
    layer[np.abs(z - height) < 1] = State.STORED
    noise = rng.random(layer.shape) < 0.05
    layer[noise] = rng.integers(-1, 2, size=noise.sum())
    return layer.astype(np.int8)


def random_coefs(rng: np.random.Generator, n: int, k: int = K) -> np.ndarray:
    """Laplacian coefficients that shrink with index, plus extremes."""
    scale = 200 / (1 + np.arange(k) / 8)
    c = np.rint(rng.laplace(size=(n, k)) * scale).astype(np.int64)
    c = np.clip(c, -32767, 32767).astype(np.int16)
    if n:
        c[0, 0], c[-1, -1] = 32767, -32767
    return c


def random_chunk(
    rng: np.random.Generator, shape: tuple[int, int, int], k: int = K,
) -> Coefficients[np.ndarray]:
    layer = random_layer(rng, shape)
    n = int((layer == State.STORED).sum())
    return Coefficients(layer=layer, coefs=random_coefs(rng, n, k))
