//! Native core of goDCT: the serial parts of the codec (rANS coding,
//! entropy tables and the block-layer and coefficient bitstreams).
//!
//! Arrays cross the boundary as raw bytes: int8 block states and
//! little-endian int16 coefficients, both in C order. A chunk's shape is
//! its number of cells along (x, y, z).

use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Symbol counts over a set of chunks, from which tables are built.
#[pyclass(module = "go_dct._native")]
struct Counts {}

#[pymethods]
#[allow(unused_variables)]
impl Counts {
    /// Starts empty counts for `k` coefficients per block.
    #[new]
    fn new(k: usize) -> PyResult<Self> {
        todo!()
    }

    /// Counts the symbols of one chunk: its states and the coefficients
    /// of its stored blocks.
    fn add(
        &mut self,
        py: Python<'_>,
        states: &[u8],
        shape: (usize, usize, usize),
        coefs: &[u8],
    ) -> PyResult<()> {
        todo!()
    }
}

/// Entropy tables, which a set of chunks' streams are coded with.
#[pyclass(module = "go_dct._native", frozen)]
struct Tables {}

#[pymethods]
#[allow(unused_variables)]
impl Tables {
    /// Parses table bytes for `k` coefficients per block.
    #[new]
    fn new(data: &[u8], k: usize) -> PyResult<Self> {
        todo!()
    }

    /// Builds tables from symbol counts.
    #[staticmethod]
    fn from_counts(counts: &Counts) -> PyResult<Self> {
        todo!()
    }

    /// Coefficients per block.
    #[getter]
    fn k(&self) -> usize {
        todo!()
    }

    /// The table bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        todo!()
    }

    /// Encodes one chunk's block layer.
    fn encode_layer<'py>(
        &self,
        py: Python<'py>,
        states: &[u8],
        shape: (usize, usize, usize),
    ) -> PyResult<Bound<'py, PyBytes>> {
        todo!()
    }

    /// Decodes one chunk's block layer to int8 states.
    fn decode_layer<'py>(
        &self,
        py: Python<'py>,
        stream: &[u8],
        shape: (usize, usize, usize),
    ) -> PyResult<Bound<'py, PyBytes>> {
        todo!()
    }

    /// Encodes one chunk's coefficients (int16, K per block).
    fn encode_coefs<'py>(&self, py: Python<'py>, coefs: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        todo!()
    }

    /// Decodes one chunk's coefficients for `n_blocks` blocks.
    fn decode_coefs<'py>(
        &self,
        py: Python<'py>,
        stream: &[u8],
        n_blocks: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        todo!()
    }
}

/// Python module `go_dct._native`.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Counts>()?;
    m.add_class::<Tables>()?;
    Ok(())
}
