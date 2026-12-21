# goDCT: Implicit surface compression with Good Old Discrete Cosine Transform

A minimal implementation of [Implicit Surface Compression with Good Old Discrete Cosine Transform and Motion Compensation](https://implicit-surface-codec.github.io/).

- Currently, only DCT coding is implemented, without any motion compensation or temporal coding.
- Extending the original paper, we also implement a "empty/unknown" layer to indicate unobserved regions.

## Install

```sh
pip install "go_dct @ git+https://github.com/RadarML/go-dct"
```

Installing from source builds the native module, which needs a Rust toolchain ([rustup](https://rustup.rs)).
