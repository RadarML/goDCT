//! The table set and the block-layer and coefficient bitstreams.

use crate::rans::{Decoder, Encoder, Model};

/// Number of block-layer contexts (3^6).
pub const LAYER_CONTEXTS: usize = 729;
/// Coefficient contexts per coefficient index.
pub const COEF_CONTEXTS: usize = 8;
/// Symbols of a coefficient class model.
pub const COEF_ALPHABET: usize = 16;

/// A chunk's cells along (x, y, z).
pub type Shape = (usize, usize, usize);

/// The models: `LAYER[c]` for c < 729, then `COEF[j, g]`.
pub struct TableSet {
    pub k: usize,
    models: Vec<Model>,
}

/// Symbol counts for building a `TableSet`.
pub struct Counts {
    k: usize,
    layer: Vec<u64>,
    coef: Vec<u64>,
}

impl Counts {
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn new(k: usize) -> Self {
        Counts {
            k,
            layer: vec![0; LAYER_CONTEXTS * 3],
            coef: vec![0; k * COEF_CONTEXTS * COEF_ALPHABET],
        }
    }

    pub fn add_layer(&mut self, states: &[i8], shape: Shape) -> Result<(), String> {
        let digits = layer_digits(states, shape)?;
        for_each_cell(shape, |n, mx, my, mz| {
            let c = layer_context(&digits, shape, mx, my, mz);
            self.layer[c * 3 + digits[n] as usize] += 1;
        });
        Ok(())
    }

    pub fn add_coefs(&mut self, coefs: &[i16]) -> Result<(), String> {
        let k = self.k;
        for_each_coef(coefs, k, |j, g, c, _| {
            self.coef[(j * COEF_CONTEXTS + g) * COEF_ALPHABET + c as usize] += 1;
        })
    }
}

impl TableSet {
    pub fn from_counts(counts: &Counts) -> Self {
        let mut models: Vec<Model> = counts
            .layer
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Model::from_counts(c))
            .collect();
        models.extend(
            counts
                .coef
                .as_chunks::<COEF_ALPHABET>()
                .0
                .iter()
                .map(|c| Model::from_counts(c)),
        );
        TableSet {
            k: counts.k,
            models,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for m in &self.models {
            m.write(&mut out);
        }
        out
    }

    pub fn from_bytes(data: &[u8], k: usize) -> Result<Self, String> {
        let mut pos = 0;
        let mut models = Vec::with_capacity(LAYER_CONTEXTS + COEF_CONTEXTS * k);
        for _ in 0..LAYER_CONTEXTS {
            models.push(Model::read(data, &mut pos, 3)?);
        }
        for _ in 0..COEF_CONTEXTS * k {
            models.push(Model::read(data, &mut pos, COEF_ALPHABET)?);
        }
        if pos != data.len() {
            return Err("trailing bytes after the tables".into());
        }
        Ok(TableSet { k, models })
    }

    fn layer(&self, c: usize) -> &Model {
        &self.models[c]
    }

    fn coef(&self, j: usize, g: usize) -> &Model {
        &self.models[LAYER_CONTEXTS + j * COEF_CONTEXTS + g]
    }

    /// Encodes a chunk's states (C order, [x, y, z]).
    pub fn encode_layer(&self, states: &[i8], shape: Shape) -> Result<Vec<u8>, String> {
        let digits = layer_digits(states, shape)?;
        let mut enc = Encoder::default();
        let mut err = Ok(());
        for_each_cell(shape, |n, mx, my, mz| {
            if err.is_ok() {
                let c = layer_context(&digits, shape, mx, my, mz);
                err = enc.symbol(self.layer(c), digits[n] as usize);
            }
        });
        err?;
        Ok(enc.finish())
    }

    /// Decodes a chunk's states (C order, [x, y, z]).
    pub fn decode_layer(&self, data: &[u8], shape: Shape) -> Result<Vec<i8>, String> {
        check_shape(shape)?;
        let mut dec = Decoder::new(data)?;
        let mut digits = vec![0u8; shape.0 * shape.1 * shape.2];
        let mut err = Ok(());
        for_each_cell(shape, |n, mx, my, mz| {
            if err.is_ok() {
                let c = layer_context(&digits, shape, mx, my, mz);
                match dec.symbol(self.layer(c)) {
                    Ok(s) => digits[n] = s as u8,
                    Err(e) => err = Err(e),
                }
            }
        });
        err?;
        dec.finish()?;
        Ok(digits.into_iter().map(|d| d as i8 - 1).collect())
    }

    /// Encodes blocks of K quantized coefficients, block by block.
    pub fn encode_coefs(&self, coefs: &[i16]) -> Result<Vec<u8>, String> {
        if coefs.is_empty() {
            return Ok(Vec::new());
        }
        let mut enc = Encoder::default();
        let mut err = Ok(());
        for_each_coef(coefs, self.k, |j, g, c, raw| {
            if err.is_ok() {
                err = enc.symbol(self.coef(j, g), c as usize);
                if c > 0 {
                    enc.bits(raw, c);
                }
            }
        })?;
        err?;
        Ok(enc.finish())
    }

    /// Decodes `n` blocks of K quantized coefficients.
    pub fn decode_coefs(&self, data: &[u8], n: usize) -> Result<Vec<i16>, String> {
        if n == 0 {
            return if data.is_empty() {
                Ok(Vec::new())
            } else {
                Err("coefficient stream of a chunk with no blocks".into())
            };
        }
        let k = self.k;
        let sig = shells(k);
        let mut dec = Decoder::new(data)?;
        let mut out = Vec::with_capacity(n * k);
        for _ in 0..n {
            let mut most = [0u32; 22];
            for (j, &s) in sig.iter().enumerate() {
                let g = coef_context(&most, s);
                let c = dec.symbol(self.coef(j, g))? as u32;
                let v = if c == 0 {
                    0
                } else {
                    let f = dec.bits(c)?;
                    let mag = (1i32 << (c - 1)) + (f >> 1) as i32;
                    if f & 1 == 1 { -mag } else { mag }
                };
                most[s] = most[s].max(c);
                out.push(v as i16);
            }
        }
        dec.finish()?;
        Ok(out)
    }
}

/// Checks that a chunk has at least one cell along each axis.
fn check_shape(shape: Shape) -> Result<(), String> {
    if shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
        return Err(format!("chunk of shape {shape:?}"));
    }
    Ok(())
}

/// States (-1, 0, 1) as coded symbols (0, 1, 2).
fn layer_digits(states: &[i8], shape: Shape) -> Result<Vec<u8>, String> {
    check_shape(shape)?;
    if states.len() != shape.0 * shape.1 * shape.2 {
        return Err(format!(
            "{} states for a chunk of shape {shape:?}",
            states.len()
        ));
    }
    states
        .iter()
        .map(|&s| match s {
            -1..=1 => Ok((s + 1) as u8),
            _ => Err(format!("invalid state {s}")),
        })
        .collect()
}

/// Calls `f(n, mx, my, mz)` for every cell, x slowest and z fastest.
fn for_each_cell(shape: Shape, mut f: impl FnMut(usize, usize, usize, usize)) {
    let mut n = 0;
    for mx in 0..shape.0 {
        for my in 0..shape.1 {
            for mz in 0..shape.2 {
                f(n, mx, my, mz);
                n += 1;
            }
        }
    }
}

/// Context of cell (mx, my, mz) from its six causal neighbours; a
/// neighbour outside the chunk counts as UNKNOWN (digit 1).
fn layer_context(d: &[u8], shape: Shape, mx: usize, my: usize, mz: usize) -> usize {
    let at = |dx: usize, dy: usize, dz: usize| -> usize {
        if mx < dx || my < dy || mz < dz {
            1
        } else {
            d[((mx - dx) * shape.1 + (my - dy)) * shape.2 + (mz - dz)] as usize
        }
    };
    let mut c = 0;
    for (dx, dy, dz) in [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
    ] {
        c = c * 3 + at(dx, dy, dz);
    }
    c
}

/// Shell u + v + w of each of the first `k` coefficients in zigzag order.
pub fn shells(k: usize) -> Vec<usize> {
    let mut tri: Vec<(usize, usize, usize)> =
        (0..512).map(|q| (q / 64, q / 8 % 8, q % 8)).collect();
    tri.sort_by_key(|&(u, v, w)| (u + v + w, u, v, w));
    tri.iter().take(k).map(|&(u, v, w)| u + v + w).collect()
}

fn coef_context(most: &[u32; 22], shell: usize) -> usize {
    if shell == 0 {
        0
    } else {
        most[shell - 1].min(7) as usize
    }
}

/// Calls `f(j, g, class, raw bits)` for every coefficient of every block.
fn for_each_coef(
    coefs: &[i16],
    k: usize,
    mut f: impl FnMut(usize, usize, u32, u32),
) -> Result<(), String> {
    if !coefs.len().is_multiple_of(k) {
        return Err(format!("{} coefficients for K = {k}", coefs.len()));
    }
    let sig = shells(k);
    for block in coefs.chunks_exact(k) {
        let mut most = [0u32; 22];
        for (j, (&a, &s)) in block.iter().zip(&sig).enumerate() {
            if a == i16::MIN {
                return Err("coefficient -32768 is out of range".into());
            }
            let m = a.unsigned_abs() as u32;
            let c = 32 - m.leading_zeros();
            let raw = if c == 0 {
                0
            } else {
                ((m - (1 << (c - 1))) << 1) | (a < 0) as u32
            };
            f(j, coef_context(&most, s), c, raw);
            most[s] = most[s].max(c);
        }
    }
    Ok(())
}
