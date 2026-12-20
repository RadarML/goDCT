"""Marching cubes over the observed voxels of a sparse grid, in torch.

Triangulates each cell (eight neighbouring voxel centres) exactly as
scikit-image's `marching_cubes` does, with Lewiner et al.'s tables and its
tests for ambiguous cases, but for every cell at once, on any torch device,
and only where the field is observed. Cells share the vertices on their
common edges, so the mesh has no duplicate vertices.
"""

from jaxtyping import Float, Int64
from torch import Tensor


def marching_cubes(
    ijk: Int64[Tensor, "vox 3"], values: Float[Tensor, "vox"], voxel: float,
    max_jump: float | None = None, snap: float = 1e-6, batch: int = 1 << 21,
) -> tuple[Float[Tensor, "v 3"], Int64[Tensor, "f 3"]]:
    """Mesh the zero level set of a field over its observed voxels.

    Triangulates the cells as skimage's `marching_cubes(values, 0.0)` does,
    with unobserved corners at +1. Keeps a vertex only if the voxels at the
    floor and ceiling of its position are observed, which drops any vertex
    on an edge that touches an unobserved voxel, and keeps only the faces of
    kept vertices.

    Args:
        ijk: indices of the observed voxels, each at most once; voxel `p`
            has its centre at `(p + 0.5) * voxel`.
        values: the field at each of them, positive outside the surface.
        voxel: voxel edge, in the units of the output vertices.
        max_jump: if given, also drop vertices on edges whose ends differ by
            more than this. A sign change across such an edge is not a
            surface (for a decoded goDCT field, `1.5 * voxel`; `spec.md`,
            Section 8.4).
        snap: distance, in voxels, within which a vertex counts as at a
            voxel centre. Fields often hold exact zeros, and the vertices on
            their edges to unobserved voxels lie at them.
        batch: cells per batch, to bound memory.

    Returns:
        Vertices and faces, wound as skimage's are.
    """
    raise NotImplementedError
