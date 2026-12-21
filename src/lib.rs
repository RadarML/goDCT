//! Native core of goDCT: the serial parts of the codec (rANS coding,
//! entropy tables and the block-layer and coefficient bitstreams).
//!
//! Arrays cross the boundary as raw bytes: int8 block states and
//! little-endian int16 coefficients, both in C order. A chunk's shape is
//! its number of cells along (x, y, z).

mod bitstream;
mod rans;

use bitstream::{Shape, TableSet};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn value_error(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn as_i8(data: &[u8]) -> Vec<i8> {
    data.iter().map(|&b| b as i8).collect()
}

fn as_i16(data: &[u8]) -> PyResult<Vec<i16>> {
    if !data.len().is_multiple_of(2) {
        return Err(value_error("int16 data of odd length".into()));
    }
    let (pairs, _) = data.as_chunks::<2>();
    Ok(pairs.iter().map(|&b| i16::from_le_bytes(b)).collect())
}

fn check_k(k: usize) -> PyResult<()> {
    if k == 0 || k > 512 {
        return Err(value_error(format!("K = {k} is out of range")));
    }
    Ok(())
}

/// Symbol counts over a set of chunks, from which tables are built.
#[pyclass(module = "go_dct._native")]
struct Counts {
    inner: bitstream::Counts,
}

#[pymethods]
impl Counts {
    /// Starts empty counts for `k` coefficients per block.
    #[new]
    fn new(k: usize) -> PyResult<Self> {
        check_k(k)?;
        Ok(Counts {
            inner: bitstream::Counts::new(k),
        })
    }

    /// Counts the symbols of one chunk: its states and the coefficients
    /// of its stored blocks.
    fn add(&mut self, py: Python<'_>, states: &[u8], shape: Shape, coefs: &[u8]) -> PyResult<()> {
        let states = as_i8(states);
        let coefs = as_i16(coefs)?;
        let stored = states.iter().filter(|&&s| s == 1).count();
        let k = self.inner.k();
        if coefs.len() != stored * k {
            return Err(value_error(format!(
                "{} coefficients for {stored} stored blocks of K = {k}",
                coefs.len()
            )));
        }
        let inner = &mut self.inner;
        py.detach(|| {
            inner.add_layer(&states, shape)?;
            inner.add_coefs(&coefs)
        })
        .map_err(value_error)
    }
}

/// Entropy tables, which a set of chunks' streams are coded with.
#[pyclass(module = "go_dct._native", frozen)]
struct Tables {
    inner: TableSet,
}

#[pymethods]
impl Tables {
    /// Parses table bytes for `k` coefficients per block.
    #[new]
    fn new(data: &[u8], k: usize) -> PyResult<Self> {
        check_k(k)?;
        let inner = TableSet::from_bytes(data, k).map_err(value_error)?;
        Ok(Tables { inner })
    }

    /// Builds tables from symbol counts.
    #[staticmethod]
    fn from_counts(counts: &Counts) -> Self {
        Tables {
            inner: TableSet::from_counts(&counts.inner),
        }
    }

    /// Coefficients per block.
    #[getter]
    fn k(&self) -> usize {
        self.inner.k
    }

    /// The table bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    /// Encodes one chunk's block layer.
    fn encode_layer<'py>(
        &self,
        py: Python<'py>,
        states: &[u8],
        shape: Shape,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let states = as_i8(states);
        let out = py
            .detach(|| self.inner.encode_layer(&states, shape))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Decodes one chunk's block layer to int8 states.
    fn decode_layer<'py>(
        &self,
        py: Python<'py>,
        stream: &[u8],
        shape: Shape,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let out = py
            .detach(|| self.inner.decode_layer(stream, shape))
            .map_err(value_error)?;
        let bytes: Vec<u8> = out.iter().map(|&s| s as u8).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Encodes one chunk's coefficients (int16, K per block).
    fn encode_coefs<'py>(&self, py: Python<'py>, coefs: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let coefs = as_i16(coefs)?;
        let out = py
            .detach(|| self.inner.encode_coefs(&coefs))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Decodes one chunk's coefficients for `n_blocks` blocks.
    fn decode_coefs<'py>(
        &self,
        py: Python<'py>,
        stream: &[u8],
        n_blocks: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let out = py
            .detach(|| self.inner.decode_coefs(stream, n_blocks))
            .map_err(value_error)?;
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(PyBytes::new(py, &bytes))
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
