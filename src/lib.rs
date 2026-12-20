//! Native core of goDCT: the serial parts of the codec (rANS coding,
//! entropy tables and the block-layer and coefficient bitstreams).
//!
//! Arrays cross the boundary as raw bytes: int8 block-layer states and
//! little-endian int16 coefficients, both in C order.

mod bitstream;
mod rans;

use bitstream::{Counts, TableSet};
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

/// One submap's entropy tables.
#[pyclass(module = "godct._native", frozen)]
struct Tables {
    inner: TableSet,
}

#[pymethods]
impl Tables {
    /// Parses a submap's table bytes for `k` coefficients per block.
    #[new]
    fn new(data: &[u8], k: usize) -> PyResult<Self> {
        let inner = TableSet::from_bytes(data, k).map_err(value_error)?;
        Ok(Tables { inner })
    }

    /// Builds tables from every tile of a submap.
    ///
    /// `layers` holds the tiles' states back to back, T^3 each; `coefs`
    /// holds every block's K coefficients back to back.
    #[staticmethod]
    fn build(
        py: Python<'_>,
        layers: &[u8],
        tile_blocks: usize,
        coefs: &[u8],
        k: usize,
    ) -> PyResult<Self> {
        let states = as_i8(layers);
        let coefs = as_i16(coefs)?;
        let t3 = tile_blocks.pow(3);
        if t3 == 0 || !states.len().is_multiple_of(t3) {
            return Err(value_error("layers are not whole tiles".into()));
        }
        if k == 0 || k > 512 {
            return Err(value_error(format!("K = {k} is out of range")));
        }
        py.detach(|| {
            let mut counts = Counts::new(k);
            for tile in states.chunks_exact(t3) {
                counts.add_layer(tile, tile_blocks)?;
            }
            counts.add_coefs(&coefs)?;
            Ok(Tables {
                inner: TableSet::from_counts(&counts),
            })
        })
        .map_err(value_error)
    }

    /// Coefficients per block.
    #[getter]
    fn k(&self) -> usize {
        self.inner.k
    }

    /// The table bytes, as stored in `meta.npz`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    /// Encodes one tile's block layer.
    fn encode_layer<'py>(
        &self,
        py: Python<'py>,
        states: &[u8],
        tile_blocks: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let states = as_i8(states);
        let out = py
            .detach(|| self.inner.encode_layer(&states, tile_blocks))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Decodes one tile's block layer to T^3 int8 states.
    fn decode_layer<'py>(
        &self,
        py: Python<'py>,
        stream: &[u8],
        tile_blocks: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let out = py
            .detach(|| self.inner.decode_layer(stream, tile_blocks))
            .map_err(value_error)?;
        let bytes: Vec<u8> = out.iter().map(|&s| s as u8).collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Encodes one tile's coefficients (int16, K per block).
    fn encode_coefs<'py>(&self, py: Python<'py>, coefs: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        let coefs = as_i16(coefs)?;
        let out = py
            .detach(|| self.inner.encode_coefs(&coefs))
            .map_err(value_error)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Decodes one tile's coefficients for `n_blocks` blocks.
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

/// Python module `godct._native`.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Tables>()?;
    Ok(())
}
