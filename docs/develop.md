# Development

godct is a Rust extension module built by [maturin](https://www.maturin.rs) inside a Python package, and is developed with [uv](https://docs.astral.sh/uv/), which rebuilds the native module when a Rust source changes. Building it needs a Rust toolchain ([rustup](https://rustup.rs)).

## Tests and checks

```sh
uv run --extra dev pytest
uv run --extra dev ruff check .
uv run --extra dev ty check python tests
cargo fmt --check && cargo clippy -- -D warnings && cargo test
```

The environment uses torch's CUDA 13 build. The tests run on the CPU, and also on the GPU when CUDA is available. CI runs all of them on every pull request.

## Documentation

The documentation is built with [Zensical](https://zensical.org) from `docs/` and the docstrings in `python/godct/`:

```sh
uv run --extra docs zensical serve
uv run --extra docs zensical build
```

`docs/spec.md` is the format specification; when the code and the specification disagree, fix one of them in the same change. The site is deployed to GitHub Pages from `main`.
