"""goDCT: a codec for sparse signed distance fields.

A field is coded in independent chunks, each a box of blocks of 8 x 8 x 8
voxels (`docs/spec.md`). The codec has two halves:

- [Transform][godct.transform.Transform] (`godct.transform`, torch, any
  device): a chunk's values to quantized DCT coefficients and back.
- [Tables][godct.Tables] (CPU): quantized coefficients to entropy-coded
  bytes and back.

[Codec][godct.codec.Codec] (`godct.codec`) holds one of each and wires them
together. `godct.mesh` holds geometry on sparse voxel grids for making
fields from meshes and meshing decoded fields.

This package holds the data types and the CPU half, and does not import
torch, so that processes which only entropy code (such as a data loader's
CPU workers) never load it.
"""

from ._native import __version__
from .tables import Tables
from .types import Blocks, Coefficients, State, Stream

__all__ = [
    "Blocks", "Coefficients", "State", "Stream", "Tables", "__version__",
]
