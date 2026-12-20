"""Exact distances from the voxels of blocks to a triangle mesh.

The distance of a voxel is the smallest point-to-triangle distance over the
`k` triangles with the nearest centroids. Centroids are binned into a grid
of cubic cells and searched exactly (within a bound from each cell's `k`-th
nearest centroid), for the voxels of a cell together, on any torch device.
The nearest triangle is among the `k` with the nearest centroids when
triangles are small next to the distances that matter, such as a mesh at
the voxel size.
"""

from jaxtyping import Bool, Float, Int64
from torch import Tensor


def closest_on_triangles(
    p: Float[Tensor, "n 3"], a: Float[Tensor, "n 3"], b: Float[Tensor, "n 3"],
    c: Float[Tensor, "n 3"],
) -> Float[Tensor, "n 3"]:
    """Closest point to `p` on each triangle `abc`.

    The region tests of Ericson, *Real-Time Collision Detection* (2005),
    Section 5.1.5.
    """
    raise NotImplementedError


def distances(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"],
    blocks: Int64[Tensor, "block 3"], voxel: float, k: int = 16,
    batch: int = 2048,
) -> tuple[Float[Tensor, "block 512"], Bool[Tensor, "block 512"]]:
    """Distance from each voxel centre of `blocks` to the mesh `v`, `f`.

    Args:
        v: vertices.
        f: vertex indices of each triangle; a face `(a, b, c)` has the
            normal `(b - a) x (c - a)`.
        blocks: block indices; voxel `p` has its centre at
            `(p + 0.5) * voxel`.
        voxel: voxel edge, in the units of `v`.
        k: candidate triangles per voxel, by centroid distance.
        batch: blocks per batch, to bound memory.

    Returns:
        The distance of each voxel of each block (local voxel `l` at
        `64 l_x + 8 l_y + l_z`), and whether the voxel is on the side of
        the closest triangle that its normal points to (where the closest
        point is shared by several triangles, the side of their summed
        normals).
    """
    raise NotImplementedError
