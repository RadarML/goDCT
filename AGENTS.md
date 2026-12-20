# Agent Instructions for `godct`

goDCT is a codec for sparse signed distance fields. `docs/spec.md` specifies the format; the code implements it.

## Design

- goDCT codes chunks (boxes of blocks) and nothing else. Where chunks lie in the world, how they are indexed and how they are stored are the caller's concern: no file formats, positions or time in this package.
- Data is plain typed dataclasses (`godct.types`), generic over the array type; configuration is objects that hold it (`Transform`, `Tables`, `Codec`). Functions of data alone (`dense`, `godct.mesh`) stay functions.
- The codec has a CPU half (`Tables`, entropy coding, native) and a torch half (`Transform`, any device). `godct/__init__.py` and the modules it imports must not import torch, so that processes which only entropy code never load it; `tests/test_imports.py` checks this.

## Layout

- `src/`: the Rust crate (pyo3, built by maturin into the extension module `godct._native`): rANS coding, entropy tables, and the block-layer and coefficient bitstreams.
- `python/godct/`: the Python package. `types.py` holds the data types, `tables.py` the entropy coding on top of `_native`, `transform.py` the DCT in torch, `codec.py` the two wired together, and `mesh/` geometry on sparse voxel grids for making and meshing fields. `_native.pyi` types the extension module; keep it in step with `src/`.
- `tests/`: pytest tests.
- `docs/`: the Zensical documentation site (`zensical.toml`), with the format specification `docs/spec.md` and API pages built from the docstrings.

## Commands

Run everything from the repository root, with `uv run`. `uv run` rebuilds the extension module when a Rust source changes. The environment uses torch's CUDA 13 build; the tests run on the CPU, and also on the GPU when CUDA is available.

- Tests: `uv run --extra dev pytest`
- Lint: `uv run --extra dev ruff check .`
- Type check: `uv run --extra dev ty check python tests`
- Rust: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
- Docs: `uv run --extra docs zensical serve` to preview, `uv run --extra docs zensical build` to check that every cross-reference resolves.

## Code style

- 80 columns soft limit; imports in isort order.
- Type-annotate everything; use `jaxtyping` for arrays.
- Google-style docstrings, with `__init__` parameters documented in the class docstring. Cross-references use mkdocstrings-python-xref's relative syntax (`[name][.]` from a class or module docstring, `[name][^.]` from a method or function docstring) or a full path.
- Comments and docs must make sense to a reader who has only this repository. When the code and `docs/spec.md` disagree, fix one of them in the same change.
