import numpy as np
import pytest
import torch
from skimage import measure

from go_dct import mesh

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def field(n: int = 16) -> np.ndarray:
    """Distance to a sphere, plus noise so that no value is zero."""
    rng = np.random.default_rng(0)
    ijk = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
    d = np.linalg.norm(ijk - np.array([7.3, 6.8, 7.9]), axis=-1) - 5.0
    return d + rng.uniform(-0.3, 0.3, d.shape)


def triangles(v: np.ndarray, f: np.ndarray, ref: np.ndarray) -> set:
    """Faces as indices of the matching vertices of `ref`, each rotated to
    start at its smallest index, which keeps the winding.

    Every vertex must lie within 1e-4 of a vertex of `ref`; skimage's
    vertices are float32.
    """
    d = np.linalg.norm(v[:, None] - ref[None], axis=2)
    match = d.argmin(1)
    assert d[np.arange(len(v)), match].max() < 1e-4
    out = set()
    for tri in match[f].tolist():
        i = tri.index(min(tri))
        out.add(tuple(tri[i:] + tri[:i]))
    return out


def ours(values: np.ndarray, observed: np.ndarray, device: str, **kw):
    ijk = torch.from_numpy(np.argwhere(observed)).to(device)
    vals = torch.from_numpy(values[observed]).to(device)
    v, f = mesh.marching_cubes(ijk, vals, 1.0, **kw)
    # Back to skimage's coordinates, in which voxel p is at p.
    return v.cpu().numpy() - 0.5, f.cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_matches_skimage(device: str) -> None:
    values = field()
    v, f = ours(values, np.ones(values.shape, bool), device)
    sv, sf, _, _ = measure.marching_cubes(values, 0.0)
    assert len(f) == len(sf) > 100
    assert triangles(v, f, sv) == triangles(sv, sf, sv)
    # Neighbouring cells share their vertices.
    d = np.linalg.norm(v[:, None] - v[None], axis=2)
    assert (d + np.eye(len(v)) > 1e-6).all()


@pytest.mark.parametrize("device", DEVICES)
def test_unobserved_voxels(device: str) -> None:
    values = field()
    observed = np.ones(values.shape, bool)
    observed[:6] = False
    v, f = ours(values, observed, device)
    sv, sf, _, _ = measure.marching_cubes(values, 0.0)
    got = triangles(v, f, sv)
    assert got and got < triangles(sv, sf, sv)
    assert v[np.unique(f)][:, 0].min() >= 6


@pytest.mark.parametrize("device", DEVICES)
def test_max_jump(device: str) -> None:
    # A sign change from -1 to +1 between neighbours is a jump of 2 voxels.
    values = np.where(np.arange(8)[None, None] < 4, -1.0, 1.0)
    values = np.broadcast_to(values, (8, 8, 8)).copy()
    observed = np.ones(values.shape, bool)
    _, f = ours(values, observed, device)
    assert len(f) > 0
    _, f = ours(values, observed, device, max_jump=1.5)
    assert len(f) == 0
    _, f = ours(values * 0.5, observed, device, max_jump=1.5)
    assert len(f) > 0


@pytest.mark.parametrize("device", DEVICES)
def test_batches(device: str) -> None:
    values = field()
    observed = np.ones(values.shape, bool)
    v, f = ours(values, observed, device)
    bv, bf = ours(values, observed, device, batch=50)
    assert len(bv) == len(v)
    assert triangles(bv, bf, v) == triangles(v, f, v)


@pytest.mark.parametrize("device", DEVICES)
def test_no_surface(device: str) -> None:
    values = np.ones((4, 4, 4))
    v, f = ours(values, np.ones(values.shape, bool), device)
    assert v.shape == (0, 3) and f.shape == (0, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_center_vertex_needs_every_corner(device: str) -> None:
    # One cell whose tiling has a vertex at its center.
    values = np.array([0.1, -0.4, 0.2, -0.3, -0.2, 0.8, -0.5, 0.2])
    values = values.reshape(2, 2, 2)
    observed = np.ones(values.shape, bool)

    def centers(v: np.ndarray, f: np.ndarray) -> int:
        """Vertices of faces that are off the cell's edges."""
        used = v[np.unique(f)]
        return int(((np.abs(used - np.round(used)) > 1e-7).sum(1) >= 2).sum())

    assert centers(*ours(values, observed, device)) > 0
    # Corner (1, 0, 1) is positive, so it keeps the cell's case when
    # unobserved (at +1), but its value still moves the center vertex.
    observed[1, 0, 1] = False
    assert centers(*ours(values, observed, device)) == 0
