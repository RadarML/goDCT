# goDCT: Implicit surface compression with Good Old Discrete Cosine Transform

A minimal implementation of [Implicit Surface Compression with Good Old Discrete Cosine Transform and Motion Compensation](https://implicit-surface-codec.github.io/).

- Currently, only DCT coding is implemented, without any motion compensation or temporal coding.
- Extending the original paper, we also implement a "empty/unknown" layer to indicate unobserved regions.

## Install

```sh
pip install "go_dct @ git+https://github.com/RadarML/go-dct"
```

Installing from source builds the native module, which needs a Rust toolchain ([rustup](https://rustup.rs)).

## Use

```python
from go_dct import Codec, Tables, Transform

transform = Transform(k=56, mu=0.08, step=0.08)
codec = Codec(transform, tables)            # tables fitted to your chunks
stream = codec.encode(blocks)               # go_dct.types.Blocks -> Stream
blocks = codec.decode(stream, device="cuda")
```

| Module | Contents |
|---|---|
| `go_dct` | `Transform` (values to quantized DCT coefficients and back, in torch), `Tables` (entropy coding on the CPU) and `Codec` (the two wired together) |
| `go_dct.types` | The data types: `Blocks`, `Coefficients`, `Stream` and `State` |
