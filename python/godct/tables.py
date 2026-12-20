"""Entropy coding of chunks, on the CPU (`spec.md`, Sections 5 to 7)."""

from collections.abc import Iterable
from typing import Self

import numpy as np

from .types import Coefficients, Stream


class Tables:
    """Entropy tables, which turn quantized coefficients into bytes and back.

    Tables are fitted to a set of chunks and code any chunk whose symbols
    they have seen; a chunk with a symbol they have not seen cannot be
    encoded. Build them with [fit][.] or [from_bytes][.].
    """

    @property
    def k(self) -> int:
        """Coefficients per block."""
        raise NotImplementedError

    @classmethod
    def fit(cls, chunks: Iterable[Coefficients[np.ndarray]]) -> Self:
        """Fit tables to the symbols of a set of chunks.

        Counts each model's symbols over every chunk and normalizes them
        (`spec.md`, Annex A.2).

        Args:
            chunks: the chunks, all with the same number of coefficients
                per block; read once.
        """
        raise NotImplementedError

    @classmethod
    def from_bytes(cls, data: bytes, k: int) -> Self:
        """Read tables from their bytes (`spec.md`, Section 5.2).

        Args:
            data: the table bytes, as [to_bytes][^.] gives them.
            k: coefficients per block.
        """
        raise NotImplementedError

    def to_bytes(self) -> bytes:
        """The table bytes (`spec.md`, Section 5.2)."""
        raise NotImplementedError

    def compress(self, chunk: Coefficients[np.ndarray]) -> Stream:
        """Entropy code one chunk.

        Raises:
            ValueError: if the chunk has a symbol that the tables give no
                probability.
        """
        raise NotImplementedError

    def decompress(self, stream: Stream) -> Coefficients[np.ndarray]:
        """Decode one chunk.

        Raises:
            ValueError: if the stream is malformed.
        """
        raise NotImplementedError
