import math

import pytest
import torch

from go_dct import mesh

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def sphere(n: int, radius: float, center: tuple, device: str) -> tuple:
    """A UV sphere with outward normals."""
    rows = []
    for i in range(1, n):
        th = math.pi * i / n
        for j in range(2 * n):
            ph = math.pi * j / n
            rows.append([math.sin(th) * math.cos(ph),
                         math.sin(th) * math.sin(ph), math.cos(th)])
    rows += [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    v = torch.tensor(rows, dtype=torch.float64) * radius + torch.tensor(
        center, dtype=torch.float64)
    top, bottom = len(rows) - 2, len(rows) - 1
    m = 2 * n
    faces = []
    for j in range(m):
        faces.append([top, j, (j + 1) % m])
        last = (n - 2) * m
        faces.append([bottom, last + (j + 1) % m, last + j])
    for i in range(n - 2):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            faces.append([a, a + m, b])
            faces.append([b, a + m, b + m])
    f = torch.tensor(faces)
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
    out = (fn * (v[f].mean(1) - v.new_tensor(center))).sum(1) > 0
    assert bool(out.all()), "sphere faces should point outwards"
    return v.to(device), f.to(device)


def brute_force(v, f, p):
    """Distance from each point to its nearest triangle, over all of them."""
    best = torch.full((len(p),), torch.inf, dtype=v.dtype, device=v.device)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    for s in range(0, len(p), 512):
        q = p[s:s + 512, None].expand(-1, len(f), 3).reshape(-1, 3)
        n = len(q) // len(f)
        cl = mesh.closest_on_triangles(
            q, a.repeat(n, 1), b.repeat(n, 1), c.repeat(n, 1))
        best[s:s + 512] = (cl - q).norm(dim=1).view(n, -1).min(1).values
    return best


@pytest.mark.parametrize("device", DEVICES)
def test_closest_on_triangles(device: str) -> None:
    a = torch.tensor([[0.0, 0.0, 0.0]] * 4, device=device)
    b = torch.tensor([[1.0, 0.0, 0.0]] * 4, device=device)
    c = torch.tensor([[0.0, 1.0, 0.0]] * 4, device=device)
    p = torch.tensor([[0.2, 0.2, 1.0], [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
                      [0.5, -2.0, 3.0]], device=device)
    got = mesh.closest_on_triangles(p, a, b, c).cpu().reshape(-1).tolist()
    assert got == pytest.approx(
        [0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.0, 0.0])


@pytest.mark.parametrize("device", DEVICES)
def test_distances_match_brute_force(device: str) -> None:
    voxel = 0.05
    v, f = sphere(24, 0.6, (0.13, -0.41, 0.27), device)
    # Blocks whose centre is near the sphere.
    grid = torch.stack(torch.meshgrid(
        *[torch.arange(-4, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centre = (grid + 0.5) * 8 * voxel
    r = (centre - centre.new_tensor([0.13, -0.41, 0.27])).norm(dim=1)
    blocks = grid[(r - 0.6).abs() < 0.15].to(device)
    # Some blocks far from the surface too, inside and outside.
    blocks = torch.unique(torch.cat([blocks, blocks.new_tensor(
        [[0, -1, 0], [-1, -2, 0], [5, 5, 5], [-6, 2, -4]])]), dim=0)
    dist, front = mesh.distances(v, f, blocks, voxel, k=16, batch=7)
    p = (mesh.block_voxels(blocks).double() + 0.5) * voxel
    want = brute_force(v, f, p)
    assert torch.allclose(dist.reshape(-1).double(), want, rtol=0, atol=1e-5)
    # Outside the sphere is in front of its faces. The facets lie up to
    # 5 mm inside the true sphere.
    r = (p - p.new_tensor([0.13, -0.41, 0.27])).norm(dim=1)
    clear = want > 0.01
    assert torch.equal(front.reshape(-1)[clear], (r > 0.6)[clear])
