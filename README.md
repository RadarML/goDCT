# goDCT

goDCT ("Good Old DCT") is a codec for sparse signed distance fields. It codes a field in independent chunks, each a box of blocks of 8 x 8 x 8 voxels: blocks along the surface are stored as a few quantized DCT coefficients, and every other block is marked empty or unknown. The format is specified in [`docs/spec.md`](docs/spec.md), and the [documentation](https://radarml.github.io/go-dct/) covers the format and the API.

## Install

```sh
pip install "godct @ git+https://github.com/RadarML/go-dct"
```

Installing from source builds the native module, which needs a Rust toolchain ([rustup](https://rustup.rs)).

## Use

```python
from godct import Tables
from godct.codec import Codec
from godct.transform import Transform

transform = Transform(k=56, mu=0.08, step=0.08)
codec = Codec(transform, tables)            # tables fitted to your chunks
stream = codec.encode(blocks)               # godct.Blocks -> godct.Stream
blocks = codec.decode(stream, device="cuda")
```

| Module | Contents |
|---|---|
| `godct` | The data types (`Blocks`, `Coefficients`, `Stream`, `State`) and `Tables`, the entropy coding on the CPU; does not import torch |
| `godct.transform` | `Transform`: values to quantized DCT coefficients and back, in torch |
| `godct.codec` | `Codec`: a transform and tables wired together, and its header |
| `godct.mesh` | Sparse voxel keys, the blocks around a mesh, exact distances to a mesh, and marching cubes, in torch |
