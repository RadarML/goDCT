"""A codec: a transform and entropy tables, wired together."""

from typing import Self

import torch
from torch import Tensor

from .tables import Tables
from .transform import Transform
from .types import Blocks, Stream


class Codec:
    """A transform (any device) and entropy tables (CPU), wired together.

    Encoding a set of chunks takes three steps, since the tables are fitted
    to the chunks' coefficients:

    ```python
    transform = Transform(k=56, mu=0.08, step=0.08)
    coefs = [transform.encode(c) for c in chunks]   # any device
    cpu = [Coefficients(c.layer.cpu().numpy(), c.coefs.cpu().numpy())
           for c in coefs]
    codec = Codec(transform, Tables.fit(cpu))
    streams = [codec.tables.compress(c) for c in cpu]
    ```

    A data loader can split decoding in two stages: `codec.tables`
    decompresses in CPU workers and `codec.transform` decodes on the GPU.

    Args:
        transform: the transform.
        tables: entropy tables for the transform's `k`.
    """

    def __init__(self, transform: Transform, tables: Tables) -> None:
        raise NotImplementedError

    def encode(self, blocks: Blocks[Tensor]) -> Stream:
        """Transform a chunk on its device and entropy code it on the CPU."""
        raise NotImplementedError

    def decode(
        self, stream: Stream, device: torch.device | str = "cpu",
    ) -> Blocks[Tensor]:
        """Entropy decode a chunk on the CPU and transform it on `device`."""
        raise NotImplementedError

    def to_bytes(self) -> bytes:
        """The header (`spec.md`, Section 9).

        It holds `k`, `mu`, `step` and the tables; the transform's fit
        options are not stored.
        """
        raise NotImplementedError

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Read a codec from its header (`spec.md`, Section 9)."""
        raise NotImplementedError
