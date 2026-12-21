"""Data types for goDCT."""

from dataclasses import dataclass
from enum import IntEnum

from jaxtyping import Float, Int8, Int16


class State(IntEnum):
    """The state of a block."""

    EMPTY = -1
    """Not stored; the SDF there is positive (outside every surface)."""
    UNKNOWN = 0
    """Not stored; the block is unknown (i.e., unobserved)."""
    STORED = 1
    """Stored: the block has values (or coefficients)."""


@dataclass
class Blocks[TArray]:
    """A chunk's block states and the values of its stored blocks.

    Attributes:
        layer: the state of each cell, as [State][go_dct.types.State] values,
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
        layer: the state of each cell, as in [Blocks][go_dct.types.Blocks].
        coefs: the first `k` quantized DCT coefficients of each stored
            block, in zigzag order, one row per STORED cell of `layer` in
            C order.
    """

    layer: Int8[TArray, "x y z"]
    coefs: Int16[TArray, "n k"]


@dataclass
class Stream:
    """One entropy-coded chunk.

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
