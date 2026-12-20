# goDCT format, version 1

## 1. Scope and notation

goDCT codes a sparse signed distance field (SDF) in independent chunks. A chunk is a box of blocks of 8 x 8 x 8 voxels; each block has a state, and only blocks that hold surface are stored, as a few quantized coefficients of their discrete cosine transform (DCT). This document specifies a chunk's two bitstreams, the entropy tables they are decoded against, the header that holds the codec's parameters and tables, and how values are reconstructed. Encoding is informative (Annex A).

Out of scope: how the field is produced, where chunks lie in the world and how they are indexed or stored, and what values mean beyond being signed distances.

Notation:

- "Shall" marks a requirement and "should" a recommendation. Annexes are informative.
- Triples are (x, y, z). Integer division `a div b` and `a mod b` are floor division and its non-negative remainder.
- Multi-byte fields are little-endian.
- Values written with real arithmetic (the inverse DCT, dequantization) are computed in floating point, within the tolerance of Section 8.3.

## 2. Terms

- **Voxel, block, cell:** a voxel is one sample of the field. A block is 8 x 8 x 8 voxels, the unit of the DCT. A cell is one block's place in a chunk, which holds the block's state.
- **Chunk:** a box of X x Y x Z cells, coded independently of every other chunk.
- **Streams:** a chunk is coded as a block-layer stream (its cells' states, Section 6) and a coefficient stream (its stored blocks' coefficients, Section 7).
- **Tables:** the entropy models that a set of chunks' streams are coded with (Section 5.2).
- **Header:** the codec's parameters and tables (Section 9).

## 3. Data model

### 3.1 Chunk

A chunk has X x Y x Z cells, each at least 1. Cell m = (m_x, m_y, m_z), with 0 <= m_x < X and so on, holds block m. Block m holds the voxels 8m + l with local offset l in {0, ..., 7}^3, whose local index is i = 64 l_x + 8 l_y + l_z: x slowest and z fastest, the same order as the cells of a chunk (Section 6.1).

### 3.2 Block states

Each cell holds one state:

| State | Value | Meaning |
|---|---|---|
| EMPTY | -1 | The block is not stored; the field there is positive (outside every surface). |
| UNKNOWN | 0 | The block is not stored; nothing is known of the field there. |
| STORED | 1 | The block is stored: its coefficients are in the chunk's coefficient stream. |

A zero-filled array of states reads as UNKNOWN. In memory, states are int8.

### 3.3 Values

A stored block gives each of its 512 voxels a value: a signed distance, positive outside the surface. The codec works on normalized values r = d / mu (Section 4), in the units of d; they are not clamped.

## 4. Parameters

The block size is fixed at 8. A codec has three parameters, which the header holds (Section 9):

| Symbol | Type | Constraint | Meaning |
|---|---|---|---|
| K | integer | 1 to 512 | DCT coefficients kept per block |
| mu | float | > 0 | Normalization of values, in the units of the distances |
| Delta | float | > 0 | Quantizer step, in units of r |

## 5. Entropy coding

Every stream is one rANS stream with a 32-bit state, 16-bit words and 12-bit probabilities, decoded against static tables.

### 5.1 Models

| Index | Model | Alphabet | Codes |
|---|---|---|---|
| c, for c < 729 | LAYER[c] | 3 | Cell state + 1 in layer context c (Section 6.2) |
| 729 + 8j + g, for j < K, g < 8 | COEF[j, g] | 16 | Class of coefficient j in coefficient context g (Section 7.2) |

A set of tables has 729 + 8K models.

### 5.2 Tables

Each model has a table of frequencies f[s], one per symbol of its alphabet. The frequencies are either all 0, for a model that is not used, or sum to exactly 4096. The cumulative frequency is c[s] = f[0] + ... + f[s - 1].

The tables are stored in model order. Each table is:

- varint u: the number of symbols with nonzero frequency (0 for an unused model);
- for each such symbol, in increasing order: varint gap, then varint frequency. The symbol is s = next + gap, where next starts at 0 and becomes s + 1 after each symbol.

varint is unsigned LEB128 of a value below 2^32. The table bytes shall be exactly 729 + 8K tables. A stream shall not decode a symbol with an unused model.

### 5.3 Stream decoding

A stream is a sequence of 16-bit words, so its byte length is even. A stream that codes at least one symbol is at least 4 bytes; one that codes none (the coefficient stream of a chunk with no stored blocks) is empty and is not decoded. L = 2^16, and all arithmetic fits in u32.

```text
init:            x = (w[0] << 16) | w[1];  pos = 2

renormalize():   while x < L:  x = (x << 16) | w[pos];  pos = pos + 1

decode_symbol(model with tables f, c):
                 slot = x mod 4096
                 s    = the symbol with c[s] <= slot < c[s] + f[s]
                 x    = f[s] * (x div 4096) + slot - c[s]
                 renormalize()
                 return s

decode_bits(n):  value = 0;  shift = 0                # n raw bits, low chunk first
                 while n > 0:
                     m     = min(n, 12);  h = 12 - m
                     slot  = x mod 4096
                     chunk = slot div 2^h
                     x     = 2^h * (x div 4096) + slot - chunk * 2^h
                     renormalize()
                     value = value | (chunk << shift)
                     shift = shift + m;  n = n - m
                 return value
```

After a stream's last symbol, a conforming stream has x = L and pos equal to its number of words.

### 5.4 Signed integers

A signed value with model m: read c = decode_symbol(m). If c = 0 the value is 0. Otherwise read F = decode_bits(c); the magnitude is 2^(c - 1) + (F div 2), and the value is negative when F is odd. c is at most 15.

## 6. Block-layer stream

### 6.1 Order

The X Y Z cells of a chunk are coded with x slowest and z fastest: cell m is the n-th symbol, n = Y Z m_x + Z m_y + m_z. A chunk's states are thus a C-order array indexed [x, y, z].

### 6.2 Context

The context of cell m is

```text
c = ((((s(m - (1,0,0)) * 3 + s(m - (0,1,0))) * 3 + s(m - (0,0,1))) * 3
       + s(m - (1,1,0))) * 3 + s(m - (1,0,1))) * 3 + s(m - (0,1,1))
```

where s(q) is the decoded state of cell q plus 1 (0 EMPTY, 1 UNKNOWN, 2 STORED), and 1 (UNKNOWN) when q lies outside the chunk. Each cell's state is decode_symbol(LAYER[c]) - 1.

### 6.3 Blocks

The STORED cells, in the order of Section 6.1, are the chunk's stored blocks k = 0, ..., N - 1, where N is the number of STORED cells. A decoder of the coefficient stream needs N, from the block layer or stored beside the streams.

## 7. Coefficient stream

### 7.1 Zigzag order and shells

Kept coefficient j is the j-th of the 512 triples (u, v, w) in {0, ..., 7}^3 sorted ascending by the key (u + v + w, u, v, w). Its shell is sigma(j) = u + v + w.

### 7.2 Syntax

The stream holds the stored blocks in order k = 0, ..., N - 1, and each block's K coefficients in zigzag order. For each block:

```text
M[sigma] = 0 for every shell sigma
for j = 0 .. K - 1:
    g     = 0 if sigma(j) = 0, else min(7, M[sigma(j) - 1])
    a[j]  = signed value with model COEF[j, g]         (Section 5.4)
    M[sigma(j)] = max(M[sigma(j)], class c read for a[j])
```

The context g is the largest class among the block's coefficients in the previous shell, capped at 7. It depends on no other block, so each block's coefficients decode without its position, and the whole stream decodes in parallel with the chunk's block layer once N is known.

## 8. Reconstruction

### 8.1 Dequantization

Coefficient j of a block is X_j = a_j Delta, for j < K. Coefficients beyond the first K in zigzag order are 0.

### 8.2 Inverse transform

The 1D basis is the orthonormal 8-point DCT-II:

```text
D[k][n] = alpha_k * cos(pi * (2n + 1) * k / 16),   alpha_0 = sqrt(1/8),  alpha_k = sqrt(2/8) for k > 0
```

The normalized value of local voxel l = (x, y, z) of a block is

```text
r(l) = sum over kept j with triple (u, v, w) of  X_j * D[u][x] * D[v][y] * D[w][z]
```

and its value is d = mu r(l). Values are not clamped.

### 8.3 Conformance

On the conformance streams, a conforming decoder shall produce the same block layer as the reference decoder, and values within epsilon = 2^-10 mu of the reference decoder's. The reference decoder implements this specification in float64. epsilon and the conformance streams are provisional.

### 8.4 The decoded field

The surface is the zero level set of the field. A sign change between neighbouring voxels whose values differ by more than 1.5 voxel spacings is not a surface: a true distance field never changes by more than the spacing between neighbours. Meshers should ignore such sign changes. A voxel of a block that is not stored has no value; its block's state says whether the field there is positive (EMPTY) or unknown (UNKNOWN).

## 9. Header

The header holds what a decoder needs besides the streams:

| Bytes | Field |
|---|---|
| 4 | The magic `GDCT` (ASCII) |
| 1 | Format version, 1 |
| 2 | K, unsigned |
| 8 | mu, float64 |
| 8 | Delta, float64 |
| rest | The tables (Section 5.2) |

## Annex A (informative): Encoding

### A.1 Coefficients

Normalize r = d / mu. For each stored block, fit its K coefficients by weighted least squares: weight 1 + 64 (1 - |r|)^4 for voxels with |r| <= 1 and 0.1 beyond, a ridge of 0.1 toward the block's plain DCT coefficients, 40 conjugate-gradient iterations. The weights keep the fit tightest at the surface, where the zero level set lies. Quantize a_j = round(X_j / Delta), half to even, clamped to +-32767. Values should not be clamped: clamping puts bends in the field that K coefficients cannot hold.

K = 56, mu = 4 voxels and Delta = 0.08 work well for fields of lidar scans at 2 cm voxels.

### A.2 Tables and rANS encoding

Count each model's symbols over every chunk that the tables will code. Normalize: give each counted symbol max(1, floor(count * 4096 / total)); add any shortfall to the most frequent symbol, and take any excess one unit at a time from the symbol with the largest frequency. Unused models get an empty table.

Encode each stream with the inverse of Section 5.3. A symbol is the step (c[s], f[s]), and an m-bit raw chunk k is (k 2^(12 - m), 2^(12 - m)), chunks low first:

```text
encode(steps):                      # steps in decoding order
    x = L;  words = []
    for (start, freq) in reversed(steps):
        while x >= freq << 20:
            words.append(x mod 2^16);  x = x div 2^16
        x = (x div freq) * 4096 + (x mod freq) + start
    return [x div 2^16, x mod 2^16] + reversed(words)
```

A chunk with no stored blocks has an empty coefficient stream.

## Annex B (informative): Coarser resolutions

A field at 2 or 4 times the voxel size is the average of 2^3 or 4^3 voxels. Both divide a block's 8 voxels, so averaging never crosses a block. A coarse voxel's centre is the centre of its children.

## Annex C (informative): Open items

- epsilon and the conformance streams.
- How further coefficient tiers (other K, Delta or fit) sharing one block layer are coded.
