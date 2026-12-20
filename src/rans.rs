//! Static-table rANS with a 32-bit state, 16-bit words and 12-bit
//! probabilities (`spec.md`, Section 6), and the table format.

/// Bits of probability precision.
pub const PROB_BITS: u32 = 12;
/// Sum of a used model's frequencies.
pub const PROB_SCALE: u32 = 1 << PROB_BITS;
/// Lower bound of the normalized state interval [L, 2^32).
pub const L: u32 = 1 << 16;

/// Frequencies of one model: all zero (unused) or summing to `PROB_SCALE`.
#[derive(Clone, Debug)]
pub struct Model {
    freq: Vec<u32>,
    cum: Vec<u32>,
}

impl Model {
    /// An unused model over `alphabet` symbols.
    pub fn unused(alphabet: usize) -> Self {
        Self::from_freq(vec![0; alphabet])
    }

    fn from_freq(freq: Vec<u32>) -> Self {
        let mut cum = Vec::with_capacity(freq.len() + 1);
        cum.push(0);
        for f in &freq {
            cum.push(cum.last().unwrap() + f);
        }
        Model { freq, cum }
    }

    /// Normalizes symbol counts to frequencies (`spec.md`, Annex A.3).
    ///
    /// Each counted symbol gets max(1, floor(count * 4096 / total)); any
    /// shortfall goes to the most frequent symbol, and any excess is taken
    /// one unit at a time from the symbol with the largest frequency. Ties
    /// go to the lowest symbol.
    pub fn from_counts(counts: &[u64]) -> Self {
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return Self::unused(counts.len());
        }
        let mut freq: Vec<u32> = counts
            .iter()
            .map(|&c| {
                if c == 0 {
                    0
                } else {
                    ((c * PROB_SCALE as u64 / total) as u32).max(1)
                }
            })
            .collect();
        let argmax = |v: &[u64]| (0..v.len()).fold(0, |b, s| if v[s] > v[b] { s } else { b });
        let mut sum: u32 = freq.iter().sum();
        if sum < PROB_SCALE {
            freq[argmax(counts)] += PROB_SCALE - sum;
        }
        while sum > PROB_SCALE {
            let f64s: Vec<u64> = freq.iter().map(|&f| f as u64).collect();
            freq[argmax(&f64s)] -= 1;
            sum -= 1;
        }
        Self::from_freq(freq)
    }

    /// Whether any symbol has a nonzero frequency.
    pub fn is_used(&self) -> bool {
        self.cum[self.freq.len()] != 0
    }

    fn symbol_at(&self, slot: u32) -> usize {
        // First symbol whose range ends past `slot`; zero-frequency
        // symbols have empty ranges and are skipped.
        self.cum[1..].partition_point(|&c| c <= slot)
    }

    /// Appends the model in the table format of `spec.md`, Section 6.2.
    pub fn write(&self, out: &mut Vec<u8>) {
        let used = self.freq.iter().filter(|&&f| f > 0).count() as u32;
        write_varint(out, used);
        let mut next = 0;
        for (s, &f) in self.freq.iter().enumerate() {
            if f > 0 {
                write_varint(out, (s - next) as u32);
                write_varint(out, f);
                next = s + 1;
            }
        }
    }

    /// Reads a model over `alphabet` symbols at `*pos`.
    pub fn read(data: &[u8], pos: &mut usize, alphabet: usize) -> Result<Self, String> {
        let used = read_varint(data, pos)?;
        let mut freq = vec![0; alphabet];
        let mut next = 0usize;
        for _ in 0..used {
            let s = next + read_varint(data, pos)? as usize;
            let f = read_varint(data, pos)?;
            if s >= alphabet || f == 0 || f > PROB_SCALE {
                return Err(format!("bad table entry: symbol {s}, freq {f}"));
            }
            freq[s] = f;
            next = s + 1;
        }
        let model = Self::from_freq(freq);
        if used > 0 && model.cum[alphabet] != PROB_SCALE {
            return Err("table frequencies do not sum to 4096".into());
        }
        Ok(model)
    }
}

fn write_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut v: u64 = 0;
    for shift in (0..35).step_by(7) {
        let b = *data.get(*pos).ok_or("tables end inside a varint")?;
        *pos += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return u32::try_from(v).map_err(|_| "varint over 32 bits".into());
        }
    }
    Err("varint over 32 bits".into())
}

/// Collects coding steps in decoding order, then encodes them in reverse.
#[derive(Default)]
pub struct Encoder {
    steps: Vec<(u32, u32)>,
}

impl Encoder {
    /// Codes symbol `s` with model `m`.
    pub fn symbol(&mut self, m: &Model, s: usize) -> Result<(), String> {
        let f = m.freq[s];
        if f == 0 {
            return Err(format!("symbol {s} has zero frequency"));
        }
        self.steps.push((m.cum[s], f));
        Ok(())
    }

    /// Codes the low `n` bits of `value` raw, in chunks of up to 12 bits,
    /// low chunk first.
    pub fn bits(&mut self, mut value: u32, mut n: u32) {
        while n > 0 {
            let m = n.min(PROB_BITS);
            let h = PROB_BITS - m;
            let chunk = value & ((1 << m) - 1);
            self.steps.push((chunk << h, 1 << h));
            value >>= m;
            n -= m;
        }
    }

    /// The stream: the final state as two words, then the emitted words in
    /// reverse, as 16-bit little-endian words.
    pub fn finish(self) -> Vec<u8> {
        let mut x: u32 = L;
        let mut words: Vec<u16> = Vec::new();
        for &(start, freq) in self.steps.iter().rev() {
            while (x as u64) >= (freq as u64) << 20 {
                words.push(x as u16);
                x >>= 16;
            }
            x = (x / freq) * PROB_SCALE + (x % freq) + start;
        }
        let mut out = Vec::with_capacity(4 + 2 * words.len());
        out.extend_from_slice(&((x >> 16) as u16).to_le_bytes());
        out.extend_from_slice(&(x as u16).to_le_bytes());
        for w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Decodes one stream (`spec.md`, Section 6.3).
pub struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    x: u32,
}

impl<'a> Decoder<'a> {
    /// Starts decoding `data`, which holds at least the initial state.
    pub fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 4 || !data.len().is_multiple_of(2) {
            return Err(format!("stream of {} bytes", data.len()));
        }
        let mut d = Decoder { data, pos: 0, x: 0 };
        d.x = (d.word(0) << 16) | d.word(1);
        d.pos = 2;
        Ok(d)
    }

    fn word(&self, i: usize) -> u32 {
        u16::from_le_bytes([self.data[2 * i], self.data[2 * i + 1]]) as u32
    }

    fn renormalize(&mut self) -> Result<(), String> {
        while self.x < L {
            if 2 * self.pos >= self.data.len() {
                return Err("stream ended early".into());
            }
            self.x = (self.x << 16) | self.word(self.pos);
            self.pos += 1;
        }
        Ok(())
    }

    /// Decodes one symbol with model `m`.
    pub fn symbol(&mut self, m: &Model) -> Result<usize, String> {
        if !m.is_used() {
            return Err("symbol coded with an unused model".into());
        }
        let slot = self.x & (PROB_SCALE - 1);
        let s = m.symbol_at(slot);
        self.x = m.freq[s] * (self.x >> PROB_BITS) + slot - m.cum[s];
        self.renormalize()?;
        Ok(s)
    }

    /// Decodes `n` raw bits, low chunk first.
    pub fn bits(&mut self, mut n: u32) -> Result<u32, String> {
        let (mut value, mut shift) = (0u32, 0u32);
        while n > 0 {
            let m = n.min(PROB_BITS);
            let h = PROB_BITS - m;
            let slot = self.x & (PROB_SCALE - 1);
            let chunk = slot >> h;
            self.x = (1 << h) * (self.x >> PROB_BITS) + slot - (chunk << h);
            self.renormalize()?;
            value |= chunk << shift;
            shift += m;
            n -= m;
        }
        Ok(value)
    }

    /// Checks that the stream ended cleanly: state L, every word read.
    pub fn finish(self) -> Result<(), String> {
        if self.x != L || 2 * self.pos != self.data.len() {
            return Err("stream did not end cleanly".into());
        }
        Ok(())
    }
}
