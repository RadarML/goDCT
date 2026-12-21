"""The voxels and blocks that a triangle mesh passes through."""

import torch
from jaxtyping import Float, Int64
from torch import Tensor

from .voxels import pack, unpack


def vertex_normals(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"],
) -> Float[Tensor, "v 3"]:
    """Area-weighted unit vertex normals, oriented by the faces' winding.

    - Face `(a, b, c)` has the normal `(b - a) x (c - a)`.
    - A vertex of no face, or whose faces' normals cancel, gets a zero
      normal.
    """
    a, b, c = (v[f[:, k]].double() for k in range(3))
    fn = torch.cross(b - a, c - a, dim=1)
    n = torch.zeros(len(v), 3, dtype=torch.float64, device=v.device)
    for k in range(3):
        n.index_add_(0, f[:, k], fn)
    return (n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(v.dtype)


def surface_voxels(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"], voxel: float,
    max_samples: int = 20_000_000,
) -> Int64[Tensor, "vox"]:
    """Sorted keys of the voxels that the triangles pass through.

    Each triangle is sampled on a barycentric grid, spaced at most
    `voxel / 2` along its longest edge.

    Args:
        v: vertices.
        f: vertex indices of each triangle.
        voxel: voxel edge, in the units of `v`.
        max_samples: samples per batch, to bound memory.
    """
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    longest = torch.stack([(b - a).norm(dim=1), (c - b).norm(dim=1),
                           (a - c).norm(dim=1)]).max(0).values
    n_tri = torch.ceil(longest / (voxel / 2)).clamp_min(1)
    # Powers of two, so that few groups of triangles share a grid.
    n_tri = (2 ** torch.ceil(torch.log2(n_tri))).long()
    keys = [torch.zeros(0, dtype=torch.long, device=v.device)]
    for n in torch.unique(n_tri).tolist():
        sel = torch.nonzero(n_tri == n).squeeze(1)
        ij = torch.tensor(
            [(i, j) for i in range(n + 1) for j in range(n + 1 - i)],
            device=v.device, dtype=v.dtype) / n
        step = max(1, max_samples // len(ij))
        for s in range(0, len(sel), step):
            t = sel[s:s + step]
            aa, bb, cc = a[t], b[t], c[t]
            p = (aa[:, None] + ij[None, :, :1] * (bb - aa)[:, None]
                 + ij[None, :, 1:] * (cc - aa)[:, None]).reshape(-1, 3)
            keys.append(torch.unique(pack(torch.floor(p / voxel).long())))
        keys = [torch.unique(torch.cat(keys))]
    return keys[0]


def surface_blocks(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"], voxel: float,
) -> Int64[Tensor, "block 3"]:
    """Indices of the surface blocks of a mesh, in C order.

    - A surface block holds a voxel within one voxel (in each axis) of a
      voxel that the mesh passes through.
    - Every marching-cubes cell (2 x 2 x 2 voxels) that the surface crosses
      then has all its corners in surface blocks.

    Args:
        v: vertices.
        f: vertex indices of each triangle.
        voxel: voxel edge, in the units of `v`; a block is 8 voxels wide.
    """
    sv = unpack(surface_voxels(v, f, voxel))
    keys = []
    for o in [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
              for z in (-1, 0, 1)]:
        keys.append(torch.unique(pack((sv + sv.new_tensor(o)) >> 3)))
    return unpack(torch.unique(torch.cat(keys)))
