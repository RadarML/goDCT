"""Voxel indices packed into sortable int64 keys.

- A key holds a voxel index `(i, j, k)` in 21 bits per axis, as
  `(i + OFFSET) << 42 | (j + OFFSET) << 21 | (k + OFFSET)`.
- Indices from `-2^20` to `2^20 - 1` fit.
- Keys sort as their indices do, in C order.
- Sets of voxels are kept as sorted keys, and looked up by binary search.
"""

import torch
from jaxtyping import Bool, Int64
from torch import Tensor

# Bits per axis. 21 is the most that fits three axes in an int64 below its
# sign bit, so keys are non-negative and sort as their indices do.
_BITS = 21

#: Offset that makes indices non-negative before packing.
OFFSET = 1 << (_BITS - 1)

_MASK = (1 << _BITS) - 1


def pack(ijk: Int64[Tensor, "*n 3"]) -> Int64[Tensor, "*n"]:
    """Pack voxel indices into keys.

    !!! warning

        `pack` does not check its indices. Indices outside `(-2^20, 2^20 - 1)`
        will pack into the wrong key.
    """
    k = ijk + OFFSET
    return (k[..., 0] << 2 * _BITS) | (k[..., 1] << _BITS) | k[..., 2]


def unpack(key: Int64[Tensor, "*n"]) -> Int64[Tensor, "*n 3"]:
    """Invert [pack][go_dct.mesh.pack]."""
    return torch.stack(
        [
            (key >> 2 * _BITS) & _MASK,
            (key >> _BITS) & _MASK,
            key & _MASK,
        ],
        dim=-1,
    ) - OFFSET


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
    if len(keys) == 0:
        none = torch.zeros_like(query, dtype=torch.bool)
        return torch.zeros_like(query), none
    i = torch.searchsorted(keys, query).clamp_max(len(keys) - 1)
    return i, keys[i] == query


def block_voxels(blocks: Int64[Tensor, "block 3"]) -> Int64[Tensor, "n 3"]:
    """Indices of every voxel of `blocks`, block after block.

    The voxels of a block are in C order, as in a block's values.
    """
    li = torch.arange(512, device=blocks.device)
    local = torch.stack([li // 64, li // 8 % 8, li % 8], dim=1)
    return (blocks[:, None] * 8 + local[None]).reshape(-1, 3)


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
    b, found = find(block_keys, pack(ijk >> 3))
    loc = ijk & 7
    flat = b * 512 + loc[..., 0] * 64 + loc[..., 1] * 8 + loc[..., 2]
    return torch.where(found, flat, -1)
