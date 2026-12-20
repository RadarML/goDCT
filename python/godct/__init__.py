"""goDCT: a sparse signed distance field codec.

The field is stored as DCT-coded blocks of 8 x 8 x 8 voxels along the
surface, plus a block layer that labels every block occupied, unoccupied or
unknown. `spec.md` specifies the format. The serial parts of the codec are
native (`godct._native`); the rest is Python.
"""

from ._native import Tables, __version__
from .encode import decode_blocks, encode_blocks, fit, quantize
from .map import (
    OCCUPIED,
    UNKNOWN,
    UNOCCUPIED,
    VERSION,
    Map,
    MapParams,
    MapWriter,
    Tile,
    cut_tiles,
)

__all__ = [
    "OCCUPIED", "UNKNOWN", "UNOCCUPIED", "VERSION", "Map", "MapParams",
    "MapWriter", "Tables", "Tile", "__version__", "decode_blocks",
    "cut_tiles", "encode_blocks", "fit", "quantize",
]
