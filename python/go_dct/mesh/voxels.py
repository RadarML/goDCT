"""Voxel indices packed into sortable int64 keys.

- A key holds a voxel index `(i, j, k)` in 21 bits per axis, as
  `(i + OFFSET) << 42 | (j + OFFSET) << 21 | (k + OFFSET)`.
- Indices from `-2^20` to `2^20 - 1` fit.
- Keys sort as their indices do, in C order.
- Sets of voxels are kept as sorted keys, and looked up by binary search.
"""

from jaxtyping import Bool, Int64
from torch import Tensor

#: Offset that makes indices non-negative before packing.
OFFSET = 1 << 20


def pack(ijk: Int64[Tensor, "*n 3"]) -> Int64[Tensor, "*n"]:
    """Pack voxel indices into keys."""
    raise NotImplementedError


def unpack(key: Int64[Tensor, "*n"]) -> Int64[Tensor, "*n 3"]:
    """Invert [pack][go_dct.mesh.pack]."""
    raise NotImplementedError


def find(
    keys: Int64[Tensor, "m"], query: Int64[Tensor, "*n"],
) -> tuple[Int64[Tensor, "*n"], Bool[Tensor, "*n"]]:
    """Look up keys among sorted keys.

    Args:
        keys: sorted, distinct keys.
        query: keys to look up.

    Returns:
        The position of each query in `keys`, and whether it is there. The
            position of a missing query is a valid index, but meaningless.
    """
    raise NotImplementedError


def block_voxels(blocks: Int64[Tensor, "block 3"]) -> Int64[Tensor, "n 3"]:
    """Indices of every voxel of `blocks`, block after block.

    The voxels of a block are in C order, as in a block's values.
    """
    raise NotImplementedError


def find_voxels(
    block_keys: Int64[Tensor, "block"], ijk: Int64[Tensor, "*n 3"],
) -> Int64[Tensor, "*n"]:
    """Position of voxels among the voxels of some blocks.

    Args:
        block_keys: sorted [pack][go_dct.mesh.pack] of the blocks' indices.
        ijk: voxel indices.

    Returns:
        Each voxel's index into the blocks' values, flattened:
            `512 b + 64 l_x + 8 l_y + l_z` for local voxel `l` of block `b`
            (its position in `block_keys`), or -1 for a voxel in none of the
            blocks.
    """
    raise NotImplementedError
