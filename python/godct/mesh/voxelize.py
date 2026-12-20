"""The voxels and blocks that a triangle mesh passes through.

An encoder stores the blocks around a surface. The surface blocks of a mesh
are the blocks that hold a voxel within one voxel (in each axis) of a voxel
the mesh passes through, so that every marching-cubes cell (2 x 2 x 2
voxels) that the surface crosses has all its corners stored.
"""

from jaxtyping import Float, Int64
from torch import Tensor


def vertex_normals(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"],
) -> Float[Tensor, "v 3"]:
    """Area-weighted unit vertex normals, oriented by the faces' winding.

    A face `(a, b, c)` has the normal `(b - a) x (c - a)`. A vertex of no
    face, or whose faces' normals cancel, gets a zero normal.
    """
    raise NotImplementedError


def surface_voxels(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"], voxel: float,
    max_samples: int = 20_000_000,
) -> Int64[Tensor, "vox"]:
    """Sorted keys of the voxels that the triangles pass through.

    Samples each triangle on a barycentric grid spaced at most `voxel / 2`
    along its longest edge.

    Args:
        v: vertices.
        f: vertex indices of each triangle.
        voxel: voxel edge, in the units of `v`.
        max_samples: samples per batch, to bound memory.
    """
    raise NotImplementedError


def surface_blocks(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"], voxel: float,
) -> Int64[Tensor, "block 3"]:
    """Indices of the surface blocks of a mesh, sorted with z fastest.

    Args:
        v: vertices.
        f: vertex indices of each triangle.
        voxel: voxel edge, in the units of `v`; a block is 8 voxels wide.
    """
    raise NotImplementedError
