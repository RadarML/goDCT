import numpy as np
import pytest

import godct
from godct import OCCUPIED, UNKNOWN, UNOCCUPIED

torch = pytest.importorskip("torch")
gpu = pytest.importorskip("godct.gpu")

K = 56
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def smooth_distances(rng: np.random.Generator, n: int) -> np.ndarray:
    """Distances to a random plane through each block, in metres."""
    loc = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    loc = loc.reshape(512, 3) * 0.02
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    offset = rng.uniform(0.0, 0.16, size=(n, 1))
    return (loc @ normal.T).T - offset


@pytest.mark.parametrize("device", DEVICES)
def test_dense_tile(device: str) -> None:
    rng = np.random.default_rng(0)
    t = 4
    layer = rng.choice(
        np.array([UNOCCUPIED, UNKNOWN, OCCUPIED], np.int8), size=(t, t, t))
    n = int((layer == OCCUPIED).sum())
    coefs = rng.integers(-300, 300, size=(n, K)).astype(np.int16)
    grid = gpu.dense_tile(
        torch.from_numpy(layer).to(device),
        torch.from_numpy(coefs).to(device), 0.08, 0.08).cpu().numpy()
    want = godct.decode_blocks(coefs, 0.08, 0.08)
    assert grid.shape == (8 * t,) * 3
    for row, (x, y, z) in enumerate(np.argwhere(layer == OCCUPIED)):
        block = grid[8 * x:8 * x + 8, 8 * y:8 * y + 8, 8 * z:8 * z + 8]
        np.testing.assert_allclose(
            block.reshape(512), want[row], rtol=0, atol=1e-5)
    stored = np.kron(layer == OCCUPIED, np.ones((8, 8, 8))) > 0
    assert np.isnan(grid[np.logical_not(stored)]).all()
    assert not np.isnan(grid[stored]).any()


def test_dense_tile_checks_rows() -> None:
    layer = torch.zeros(2, 2, 2, dtype=torch.int8)
    layer[0, 0, 0] = OCCUPIED
    with pytest.raises(ValueError):
        gpu.dense_tile(layer, torch.zeros(2, K, dtype=torch.int16), 0.08, 0.08)


@pytest.mark.parametrize("device", DEVICES)
def test_fit_matches_numpy(device: str) -> None:
    rng = np.random.default_rng(1)
    d = smooth_distances(rng, 200).astype(np.float32)
    want = godct.fit(d / 0.08, K)
    got = gpu.fit(torch.from_numpy(d / 0.08).to(device), K, chunk=64)
    np.testing.assert_allclose(got.cpu().numpy(), want, rtol=0, atol=2e-3)
    q = gpu.encode_blocks(torch.from_numpy(d).to(device), 0.08, 0.08, K)
    q_want = godct.encode_blocks(d, 0.08, 0.08, K)
    # Rounding can go either way where a coefficient lies near a half step.
    assert np.abs(q.cpu().numpy().astype(int) - q_want).max() <= 1
    assert np.mean(q.cpu().numpy() != q_want) < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_labels(device: str) -> None:
    # Two blocks along z hold a plane between voxels 11 and 12, positive
    # above; a stored block, an unstored empty one and an unknown one along
    # x.
    voxel = 0.02
    z = torch.arange(16, device=device)
    values = torch.full((24, 8, 16), torch.nan, device=device)
    values[:8] = ((z - 11.5) * voxel).expand(8, 8, 16)
    layer = torch.tensor(
        [[[OCCUPIED, OCCUPIED]], [[UNOCCUPIED, UNOCCUPIED]],
         [[UNKNOWN, UNKNOWN]]], dtype=torch.int8)
    got = gpu.labels(values, layer).cpu()
    assert got.dtype == torch.int8
    assert (got[:8, :, 12:] == gpu.Label.EMPTY).all()
    assert (got[:8, :, 11] == gpu.Label.SURFACE).all()
    assert (got[:8, :, :11] == gpu.Label.UNKNOWN).all()
    assert (got[8:16] == gpu.Label.EMPTY).all()
    assert (got[16:] == gpu.Label.UNKNOWN).all()
    with pytest.raises(ValueError):
        gpu.labels(values[:, :, :8], layer)
