"""A codec: a transform and entropy tables, wired together."""

import numpy as np
import torch
from torch import Tensor

from .tables import Tables
from .transform import Transform
from .types import Blocks, Coefficients, Stream


class Codec:
    """A transform (any device) and entropy tables (CPU), wired together.

    Encoding a set of chunks takes three steps, since the tables are fitted
    to the chunks' coefficients:

    ```python
    from go_dct import Codec, Tables, Transform
    from go_dct.types import Coefficients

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

    Raises:
        ValueError: if the tables are for a different `k`.
    """

    def __init__(self, transform: Transform, tables: Tables) -> None:
        if tables.k != transform.k:
            raise ValueError(
                f"tables for K = {tables.k} and a transform of K = "
                f"{transform.k}")
        self.transform = transform
        self.tables = tables

    def encode(self, blocks: Blocks[Tensor]) -> Stream:
        """Transform a chunk on its device and entropy code it on the CPU."""
        coefs = self.transform.encode(blocks)
        return self.tables.compress(Coefficients(
            layer=coefs.layer.cpu().numpy(),
            coefs=coefs.coefs.cpu().numpy()))

    def decode(
        self, stream: Stream, device: torch.device | str = "cpu",
    ) -> Blocks[Tensor]:
        """Entropy decode a chunk on the CPU and transform it on `device`."""
        coefs = self.tables.decompress(stream)
        return self.transform.decode(Coefficients(
            layer=torch.from_numpy(np.array(coefs.layer)).to(device),
            coefs=torch.from_numpy(np.array(coefs.coefs)).to(device)))
