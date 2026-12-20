"""Type stubs for the native core of goDCT.

The serial parts of the codec, in Rust: rANS coding, entropy tables, and
the block-layer and coefficient bitstreams. Arrays cross the boundary as
raw bytes: int8 block states and little-endian int16 coefficients, both in
C order. Use [godct.Tables][godct.Tables] rather than this module.
"""

__version__: str
"""Version of the native module."""

class Counts:
    """Symbol counts over a set of chunks, from which tables are built.

    Args:
        k: coefficients per block.
    """

    def __init__(self, k: int) -> None: ...
    def add(
        self, states: bytes, shape: tuple[int, int, int], coefs: bytes
    ) -> None:
        """Counts the symbols of one chunk.

        A chunk's symbols are its states and the coefficients of its stored
        blocks.
        """

class Tables:
    """Entropy tables, which a set of chunks' streams are coded with.

    Args:
        data: table bytes, as [to_bytes][.] gives them.
        k: coefficients per block.
    """

    def __init__(self, data: bytes, k: int) -> None: ...
    @staticmethod
    def from_counts(counts: Counts) -> Tables:
        """Builds tables from symbol counts."""
    @property
    def k(self) -> int:
        """Coefficients per block."""
    def to_bytes(self) -> bytes:
        """The table bytes."""
    def encode_layer(
        self, states: bytes, shape: tuple[int, int, int]
    ) -> bytes:
        """Encodes one chunk's block layer."""
    def decode_layer(
        self, stream: bytes, shape: tuple[int, int, int]
    ) -> bytes:
        """Decodes one chunk's block layer to int8 states."""
    def encode_coefs(self, coefs: bytes) -> bytes:
        """Encodes one chunk's coefficients (int16, K per block)."""
    def decode_coefs(self, stream: bytes, n_blocks: int) -> bytes:
        """Decodes one chunk's coefficients for `n_blocks` blocks."""
