import pytest
import torch

from go_dct import mesh

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def square(device: str) -> tuple:
    """Two triangles covering [0.1, 9.9]^2 at z = 0.5, facing +z."""
    v = torch.tensor([[0.1, 0.1, 0.5], [9.9, 0.1, 0.5], [9.9, 9.9, 0.5],
                      [0.1, 9.9, 0.5]], device=device, dtype=torch.float64)
    f = torch.tensor([[0, 1, 2], [0, 2, 3]], device=device)
    return v, f


@pytest.mark.parametrize("device", DEVICES)
def test_vertex_normals(device: str) -> None:
    v, f = square(device)
    n = mesh.vertex_normals(v, f)
    assert torch.allclose(n, n.new_tensor([0.0, 0.0, 1.0]).expand(4, 3))


@pytest.mark.parametrize("device", DEVICES)
def test_surface_voxels_and_blocks(device: str) -> None:
    v, f = square(device)
    got = mesh.unpack(mesh.surface_voxels(v, f, 1.0)).cpu().tolist()
    assert got == [[i, j, 0] for i in range(10) for j in range(10)]
    # Voxels -1..10 in x and y and -1..1 in z are within one voxel.
    blocks = mesh.surface_blocks(v, f, 1.0).cpu().tolist()
    assert blocks == [[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1)
                      for z in (-1, 0)]
