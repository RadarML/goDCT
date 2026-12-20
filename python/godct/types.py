"""The data that goDCT takes and gives: one chunk, at each stage.

A chunk is a box of cells, one per block of 8 x 8 x 8 voxels (`spec.md`,
Section 3). The dataclasses are generic over the array type, so the same
chunk can be held as numpy arrays on the CPU or torch tensors on any
device. They describe a chunk only: where it lies in the world is the
caller's concern.
"""

from dataclasses import dataclass
from enum import IntEnum

from jaxtyping import Float, Int8, Int16


class State(IntEnum):
    """The state of a block (`spec.md`, Section 3.2)."""

    EMPTY = -1
    """Not stored; the field there is positive (outside every surface)."""
    UNKNOWN = 0
    """Not stored; nothing is known of the field there."""
    STORED = 1
    """Stored: the block has values (or coefficients)."""


@dataclass
class Blocks[TArray]:
    """A chunk's block states and the values of its stored blocks.

    Attributes:
        layer: the state of each cell, as [State][godct.State] values,
            indexed `[x, y, z]`.
        values: the 512 values of each stored block, one row per STORED
            cell of `layer` in C order; voxel `l` of a block is column
            `64 l_x + 8 l_y + l_z`. Values are signed distances, positive
            outside the surface.
    """

    layer: Int8[TArray, "x y z"]
    values: Float[TArray, "n 512"]


@dataclass
class Coefficients[TArray]:
    """A chunk's block states and its stored blocks' coefficients.

    Attributes:
        layer: the state of each cell, as in [Blocks][godct.Blocks].
        coefs: the first `k` quantized DCT coefficients of each stored
            block, in zigzag order (`spec.md`, Section 7.1), one row per
            STORED cell of `layer` in C order.
    """

    layer: Int8[TArray, "x y z"]
    coefs: Int16[TArray, "n k"]


@dataclass
class Stream:
    """One entropy-coded chunk (`spec.md`, Sections 6 and 7).

    The two streams are separate, so that a reader can decode the block
    layer without the coefficients.

    Attributes:
        shape: the chunk's cells along (x, y, z).
        n_blocks: the number of stored blocks.
        layer: the block-layer stream.
        coefs: the coefficient stream; empty when `n_blocks` is 0.
    """

    shape: tuple[int, int, int]
    n_blocks: int
    layer: bytes
    coefs: bytes
