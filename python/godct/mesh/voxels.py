"""Voxel indices packed into sortable int64 keys.

A key holds a voxel index `(i, j, k)` in 21 bits per axis, as
`(i + OFFSET) << 42 | (j + OFFSET) << 21 | (k + OFFSET)`, so indices from
`-2^20` to `2^20 - 1` fit. Keys sort as their indices do, x slowest and z
fastest, the order of blocks and voxels throughout `spec.md`. Sets of
voxels are kept as sorted keys and looked up by binary search, which is
fast on a GPU and needs no hash table.
"""

from jaxtyping import Bool, Int64
from torch import Tensor

#: Offset that makes indices non-negative before packing.
OFFSET = 1 << 20


def pack(ijk: Int64[Tensor, "*n 3"]) -> Int64[Tensor, "*n"]:
    """Pack voxel indices into keys."""
    raise NotImplementedError


def unpack(key: Int64[Tensor, "*n"]) -> Int64[Tensor, "*n 3"]:
    """Invert [pack][godct.mesh.voxels.pack]."""
    raise NotImplementedError


def find(
    keys: Int64[Tensor, "m"], query: Int64[Tensor, "*n"],
) -> tuple[Int64[Tensor, "*n"], Bool[Tensor, "*n"]]:
    """Look up keys among sorted keys.

    Args:
        keys: sorted, distinct keys.
        query: keys to look up.

    Returns:
        The position of each query in `keys`, and whether it is there. Where
        it is not, the position is a valid index but meaningless.
    """
    raise NotImplementedError


def block_voxels(blocks: Int64[Tensor, "block 3"]) -> Int64[Tensor, "n 3"]:
    """Indices of every voxel of `blocks`, block after block.

    Within a block, local voxel `l` comes at `64 l_x + 8 l_y + l_z`, as in a
    block's values (`spec.md`, Section 3.1).
    """
    raise NotImplementedError


def find_voxels(
    block_keys: Int64[Tensor, "block"], ijk: Int64[Tensor, "*n 3"],
) -> Int64[Tensor, "*n"]:
    """Position of voxels among the voxels of some blocks, or -1.

    Args:
        block_keys: [pack][godct.mesh.voxels.pack] of the blocks' indices,
            sorted.
        ijk: voxel indices.

    Returns:
        `512 b + 64 l_x + 8 l_y + l_z` for a voxel in block `b` (its
        position in `block_keys`) at local voxel `l`, the voxel's row in the
        `[block, 512]` values of the blocks flattened; -1 for a voxel in
        none of the blocks.
    """
    raise NotImplementedError
