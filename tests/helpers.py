"""Random block layers and coefficients for the tests."""

import numpy as np

from godct import Tables

K = 56
UNOCCUPIED, UNKNOWN, OCCUPIED = -1, 0, 1


def random_layer(rng: np.random.Generator, t: int) -> np.ndarray:
    """States with spatial structure: unknown below a wavy surface."""
    x, y, z = np.meshgrid(*[np.arange(t)] * 3, indexing="ij")
    height = t / 2 + 2 * np.sin(x / 3) + rng.integers(-1, 2, size=(t, t, 1))
    layer = np.where(z < height - 1, UNKNOWN, UNOCCUPIED)
    layer[np.abs(z - height) < 1] = OCCUPIED
    noise = rng.random(layer.shape) < 0.05
    layer[noise] = rng.integers(-1, 2, size=noise.sum())
    return layer.astype(np.int8)


def random_coefs(rng: np.random.Generator, n: int) -> np.ndarray:
    """Laplacian coefficients that shrink with index, plus extremes."""
    scale = 200 / (1 + np.arange(K) / 8)
    c = np.rint(rng.laplace(size=(n, K)) * scale).astype(np.int64)
    c = np.clip(c, -32767, 32767).astype(np.int16)
    if n:
        c[0, 0], c[-1, 1] = 32767, -32767
    return c


def build(layers: list[np.ndarray], coefs: list[np.ndarray]) -> Tables:
    t = layers[0].shape[0]
    return Tables.build(
        b"".join(x.tobytes() for x in layers), t,
        b"".join(c.astype("<i2").tobytes() for c in coefs), K)
