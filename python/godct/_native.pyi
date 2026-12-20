"""Type stubs for the native core of goDCT.

The serial parts of the codec, in Rust: rANS coding, a submap's entropy
tables, and the block-layer and coefficient bitstreams. Arrays cross the
boundary as raw bytes: int8 block-layer states and little-endian int16
coefficients, both in C order.
"""

__version__: str
"""Version of the native module."""

class Tables:
    """One submap's entropy tables.

    Parses a submap's table bytes, as stored in `meta.npz`, for `k`
    coefficients per block.

    Args:
        data: the table bytes.
        k: coefficients per block.
    """

    def __init__(self, data: bytes, k: int) -> None: ...
    @staticmethod
    def build(
        layers: bytes, tile_blocks: int, coefs: bytes, k: int
    ) -> Tables:
        """Builds tables from every tile of a submap.

        Args:
            layers: the tiles' block-layer states back to back, `T^3` each.
            tile_blocks: tile edge `T` in blocks.
            coefs: every block's `k` coefficients back to back.
            k: coefficients per block.
        """
    @property
    def k(self) -> int:
        """Coefficients per block."""
    def to_bytes(self) -> bytes:
        """The table bytes, as stored in `meta.npz`."""
    def encode_layer(self, states: bytes, tile_blocks: int) -> bytes:
        """Encodes one tile's block layer."""
    def decode_layer(self, stream: bytes, tile_blocks: int) -> bytes:
        """Decodes one tile's block layer to `T^3` int8 states."""
    def encode_coefs(self, coefs: bytes) -> bytes:
        """Encodes one tile's coefficients (int16, `k` per block)."""
    def decode_coefs(self, stream: bytes, n_blocks: int) -> bytes:
        """Decodes one tile's coefficients for `n_blocks` blocks."""
