"""goDCT: a codec for sparse signed distance fields.

A field is coded in independent chunks, each a box of blocks of 8 x 8 x 8
voxels. The codec has two halves:

- [Transform][go_dct.Transform] (torch, any device): a chunk's values to
  quantized DCT coefficients and back.
- [Tables][go_dct.Tables] (CPU): quantized coefficients to entropy-coded
  bytes and back.

[Codec][go_dct.Codec] holds one of each and wires them together.
[types][go_dct.types] holds the data that they take and give, and
[mesh][go_dct.mesh] holds geometry on sparse voxel grids for making fields
from meshes and meshing decoded fields.
"""

from . import mesh, types
from ._native import __version__
from .codec import Codec
from .tables import Tables
from .transform import Transform

__all__ = [
    "Codec", "Tables", "Transform", "__version__", "mesh", "types",
]
