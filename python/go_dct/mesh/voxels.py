"""Voxel indices packed into sortable int64 keys.

- A key holds a voxel index `(i, j, k)` in `b` bits per axis, as
  `(i + 2^(b-1)) << 2b | (j + 2^(b-1)) << b | (k + 2^(b-1))`.
- `b` is 21, which fits indices from `-2^20` to `2^20 - 1`, unless
  [pack][go_dct.mesh.pack] is given a `margin` of free high bits.
- Keys sort as their indices do, in C order.
- Sets of voxels are kept as sorted keys, and looked up by binary search.
"""

import torch
from jaxtyping import Bool, Int64
from torch import Tensor


def _bits(margin: int) -> int:
    """Bits per axis of keys with `margin` free high bits."""
    if not 0 <= margin <= 60:
        raise ValueError(f"margin must be from 0 to 60, not {margin}")
    # Keys use bits 0 to 62 of an int64, below its sign bit, so they are
    # non-negative and sort as their indices do.
    return (63 - margin) // 3


#: Offset that makes indices non-negative before packing, with no margin.
OFFSET = 1 << (_bits(0) - 1)


def pack(
    ijk: Int64[Tensor, "*n 3"], margin: int = 0,
) -> Int64[Tensor, "*n"]:
    """Pack voxel indices into keys.

    - Each axis gets `b = (63 - margin) // 3` bits, so keys are below
      `2^(63 - margin)`.
    - Indices from `-2^(b-1)` to `2^(b-1) - 1` fit, which is `[-2^20, 2^20)`
      with no margin.

    !!! warning

        `pack` does not check its indices. Indices outside
        `[-2^(b-1), 2^(b-1))` will pack into the wrong key.

    Args:
        ijk: voxel indices.
        margin: high bits of each key left free, such as 2 to make room for
            `4 * key + 3`.
    """
    b = _bits(margin)
    k = ijk + (1 << (b - 1))
    return (k[..., 0] << 2 * b) | (k[..., 1] << b) | k[..., 2]


def unpack(key: Int64[Tensor, "*n"], margin: int = 0) -> Int64[Tensor, "*n 3"]:
    """Invert [pack][go_dct.mesh.pack].

    Args:
        key: keys.
        margin: the margin the keys were packed with.
    """
    b = _bits(margin)
    mask = (1 << b) - 1
    return torch.stack(
        [(key >> 2 * b) & mask, (key >> b) & mask, key & mask], dim=-1,
    ) - (1 << (b - 1))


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
