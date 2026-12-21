"""Exact distances from the voxels of blocks to a triangle mesh."""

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

    - A voxel's distance is the smallest point-to-triangle distance over
      the `k` triangles with the nearest centroids.
    - The nearest centroids are found exactly, from a grid of cubic cells
      that bins them, for all the voxels of a cell together.
    - The nearest triangle is among the `k` when triangles are small next
      to the distances that matter, such as a mesh at the voxel size.

    Args:
        v: vertices.
        f: vertex indices of each triangle; face `(a, b, c)` has the normal
            `(b - a) x (c - a)`.
        blocks: block indices.
        voxel: voxel edge, in the units of `v`.
        k: candidate triangles per voxel, by centroid distance.
        batch: blocks per batch, to bound memory.

    Returns:
        The distance of each voxel of each block, in C order within a
            block, and whether the voxel is on the side its closest
            triangle's normal points to. Where several triangles share the
            closest point, their summed normal decides.
    """
    raise NotImplementedError
