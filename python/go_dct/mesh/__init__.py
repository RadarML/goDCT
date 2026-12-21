"""Geometry on sparse voxel grids, in torch.

Voxel `p` is the cube `[p, p + 1) * voxel`, with its centre at
`(p + 0.5) * voxel`.
"""

from .distance import closest_on_triangles, distances
from .marching import marching_cubes
from .voxelize import surface_blocks, surface_voxels, vertex_normals
from .voxels import block_voxels, find, find_voxels, pack, unpack

__all__ = [
    "block_voxels", "closest_on_triangles", "distances", "find",
    "find_voxels", "marching_cubes", "pack", "surface_blocks",
    "surface_voxels", "unpack", "vertex_normals",
]
