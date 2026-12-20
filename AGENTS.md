# Agent Instructions for `godct`

goDCT is a sparse signed distance field codec. `docs/spec.md` specifies the format; the code implements it.

## Layout

- `src/`: the Rust crate (pyo3, built by maturin into the extension module `godct._native`). It holds the serial parts of the codec: rANS coding, entropy tables, and the block-layer and coefficient bitstreams.
- `python/godct/`: the Python package. It holds the rest of the codec: the block DCT (`dct.py`), fitting and quantizing coefficients (`encode.py`), and reading and writing map directories (`map.py`). `_native.pyi` types the extension module; keep it in step with `src/`.
- `python/godct/gpu.py`: the same fit and inverse DCT in torch, and decoding a tile into a dense grid. It needs the optional `torch` extra, so `godct/__init__.py` does not import it; the core package must not depend on torch.
- `tests/`: pytest tests.

## Commands

Run everything from the repository root, with `uv run`. `uv run` rebuilds the extension module when a Rust source changes. The `dev` extra includes torch (the CUDA 13 build); the tests run on the CPU, and also on the GPU when CUDA is available.

- Tests: `uv run --extra dev pytest`
- Lint: `uv run --extra dev ruff check .`
- Type check: `uv run --extra dev ty check python tests`
- Rust: `cargo fmt --check`, `cargo clippy`, `cargo test`

## Code style

- 80 columns soft limit; imports in isort order.
- Type-annotate everything; use `jaxtyping` for arrays.
- Google-style docstrings, with `__init__` parameters documented in the class docstring.
- Comments and docs must make sense to a reader who has only this repository. When the code and `docs/spec.md` disagree, fix one of them in the same change.
