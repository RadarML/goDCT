"""Marching cubes over the observed voxels of a sparse grid."""

from jaxtyping import Float, Int64
from torch import Tensor


def marching_cubes(
    ijk: Int64[Tensor, "vox 3"], values: Float[Tensor, "vox"], voxel: float,
    max_jump: float | None = None, snap: float = 1e-6, batch: int = 1 << 21,
) -> tuple[Float[Tensor, "v 3"], Int64[Tensor, "f 3"]]:
    """Mesh the zero level set of a field over its observed voxels.

    1. Triangulate each cell (eight neighbouring voxel centres) as
       scikit-image's `marching_cubes(values, 0.0)` does, with unobserved
       corners at +1. Its lookup tables and ambiguity tests, from Lewiner
       et al. (2003), keep the mesh free of holes.
    2. Drop each vertex, with its faces, on an edge that:
        - touches an unobserved voxel, or
        - has ends that differ by more than `max_jump`, if given.
    3. Share the vertices on each edge between the cells around it, so the
       mesh has no duplicate vertices.

    A distance field changes by at most `voxel` between neighbouring voxels,
    so a sign change across a larger jump is not a surface; `1.5 * voxel`
    suits a decoded goDCT field.

    Args:
        ijk: indices of the observed voxels, each at most once.
        values: the field at each voxel, positive outside the surface.
        voxel: voxel edge, in the units of the output vertices.
        max_jump: largest difference across an edge that can hold a vertex.
        snap: distance, in voxels, within which a vertex counts as at a
            voxel centre.
        batch: cells per batch, to bound memory.

    Returns:
        Vertices and faces, wound as scikit-image's are.
    """
    raise NotImplementedError
