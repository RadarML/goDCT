import numpy as np
import pytest
import torch

from go_dct.transform import Transform
from go_dct.types import Blocks, Coefficients, State

K = 56
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def planes(n: int, device: str, seed: int = 0) -> torch.Tensor:
    """Distances to a random plane through each block, in metres."""
    rng = np.random.default_rng(seed)
    loc = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    loc = loc.reshape(512, 3) * 0.02
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offset = rng.uniform(0.0, 0.16, size=(n, 1))
    d = (loc @ normal.T).T - offset
    return torch.tensor(d, dtype=torch.float32, device=device)


def chunk(n_side: int, values: torch.Tensor) -> Blocks[torch.Tensor]:
    """A chunk whose first `len(values)` cells are stored, the rest empty."""
    layer = torch.full((n_side,) * 3, State.EMPTY, dtype=torch.int8,
                       device=values.device)
    layer.view(-1)[:len(values)] = State.STORED
    return Blocks(layer=layer, values=values)


def test_basis_and_zigzag() -> None:
    b = Transform._basis(512, torch.device("cpu"), torch.float64)
    assert torch.allclose(b @ b.T, torch.eye(512, dtype=torch.float64),
                          atol=1e-12)
    # Zigzag order starts (0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0). With
    # voxel index 64 x + 8 y + z, row 0 is constant, and rows 1, 2 and 3
    # each vary along z, y and x alone.
    v = b[:4].reshape(4, 8, 8, 8)
    assert torch.allclose(v[0], v[0, 0, 0, 0].expand(8, 8, 8))
    for row, axis in [(1, 2), (2, 1), (3, 0)]:
        along = v[row].movedim(axis, 0)
        assert torch.allclose(along, along[:, :1, :1].expand(8, 8, 8))
        assert not torch.allclose(along[0], along[7])
    assert torch.equal(Transform._basis(K, torch.device("cpu")),
                       b[:K].to(torch.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_round_trip_near_the_surface(device: str) -> None:
    t = Transform(k=K, mu=0.08, step=0.08)
    blocks = chunk(4, planes(50, device))
    coefs = t.encode(blocks)
    assert coefs.coefs.dtype == torch.int16 and coefs.coefs.shape == (50, K)
    assert coefs.layer is blocks.layer
    back = t.decode(coefs)
    err = (back.values - blocks.values).abs()
    near = blocks.values.abs() <= t.mu
    # A plane is smooth: quantization dominates the error near it.
    assert float(err[near].max()) < 0.5 * t.step * t.mu


@pytest.mark.parametrize("device", DEVICES)
def test_fit_is_tighter_near_the_surface(device: str) -> None:
    # Values that a few coefficients cannot hold: a sharp crease. The
    # weighted fit gives up accuracy far from the surface to gain it near.
    loc = torch.stack(torch.meshgrid(
        *[torch.arange(8.0)] * 3, indexing="ij"), -1).reshape(512, 3)
    r = ((loc[:, 0] - 3.5).abs() + 0.3 * loc[:, 2] - 2.0)[None]
    r = r.to(device) / 4
    t = Transform(k=20)
    bk = t._basis(20, r.device)
    fitted = t._fit(r) @ bk
    unweighted = (r @ bk.T) @ bk
    near = r.abs() <= 0.25
    assert float((fitted - r)[near].abs().mean()) < float(
        (unweighted - r)[near].abs().mean())
    w = torch.where(r.abs() <= 1, 1 + 64 * (1 - r.abs()) ** 4, 0.1)
    assert float((w * (fitted - r) ** 2).sum()) < float(
        (w * (unweighted - r) ** 2).sum())


@pytest.mark.parametrize("device", DEVICES)
def test_quantization_clamps(device: str) -> None:
    t = Transform(k=1, mu=1.0, step=1e-4, ridge=0.0)
    values = torch.full((1, 512), 10.0, device=device)
    coefs = t.encode(chunk(1, values)).coefs
    assert int(coefs[0, 0]) == 32767


def test_checks() -> None:
    with pytest.raises(ValueError):
        Transform(k=0)
    with pytest.raises(ValueError):
        Transform(mu=0.0)
    with pytest.raises(ValueError):
        Transform(ridge=0.0, far_weight=0.0)
    with pytest.raises(ValueError):
        Transform(near_weight=-1.0)
    t = Transform(k=K)
    blocks = chunk(2, planes(3, "cpu"))
    with pytest.raises(ValueError):
        t.encode(Blocks(blocks.layer, blocks.values[:2]))
    with pytest.raises(ValueError):
        t.decode(Coefficients(blocks.layer, torch.zeros(3, K - 1,
                                                        dtype=torch.int16)))
