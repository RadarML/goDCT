"""Geometry on sparse voxel grids, in torch, on any device.

Tools to make a field to encode from a triangle mesh, and to mesh a decoded
field. They work on voxel and block indices; a voxel `p` is the cube
`[p, p + 1) * voxel`.

- [voxels][godct.mesh.voxels]: voxel indices packed into sortable keys, and
  lookups among sorted keys.
- [voxelize][godct.mesh.voxelize]: the voxels and blocks that a mesh passes
  through, and its vertex normals.
- [distance][godct.mesh.distance]: exact distances from the voxels of
  blocks to a mesh.
- [marching][godct.mesh.marching]: the zero level set of a field over its
  observed voxels, by marching cubes.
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
