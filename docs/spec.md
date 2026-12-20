# goDCT static SDF format, version 1

## 1. Scope and notation

This document specifies the on-disk format of the static signed distance field (SDF) of a trace, and how to decode it. The field is stored as DCT-coded blocks of 8 x 8 x 8 voxels along the static surfaces, plus a block layer that labels every block occupied, unoccupied or unknown. Encoding is informative (Annex A).

In scope: the files of one trace, the index, the entropy coder, the two bitstreams, reconstruction of SDF values, and what the decoded values and labels mean.

Out of scope: how the field is produced (lidar processing, surface reconstruction), poses and calibration, and how a dataloader chooses what to read.

Notation:

- "Shall" marks a requirement and "should" a recommendation. Annexes are informative.
- Triples are (x, y, z). Integer division `a div b` and `a mod b` are floor division and its non-negative remainder.
- Multi-byte fields in bitstreams are little-endian.
- Values written with real arithmetic (the inverse DCT, dequantization) are computed in floating point, within the tolerance of Section 9.

## 2. Terms

- **Map:** the static SDF of one trace. A map is many submaps.
- **Submap:** one reconstruction chunk: the field built from one interval of the trace's lidar scans (its *core*, plus margins on either side). A submap is many tiles.
- **Tile:** a cube of a submap's field on the trace's world grid, coded independently of every other tile.
- **Voxel, block, cell:** a voxel is one grid sample. A block is 8 x 8 x 8 voxels, the unit of the DCT. A cell of the block layer is the same cube as a block.

## 3. Data model

### 3.1 Grid

The world frame is the trace's SLAM frame. The grid's axes are that frame's axes and its origin is that frame's origin.

- Voxel p in Z^3 is the cube [p v, (p + 1) v) of edge v metres (Section 4), with centre (p + 1/2) v.
- Block b in Z^3 holds the voxels p = 8b + l with local offset l in {0, ..., 7}^3. Its local voxel index is i = 64 l_x + 8 l_y + l_z: x slowest and z fastest, the same order as cells in a tile and tiles in a submap.
- Tile t in Z^3 holds the blocks b = T t + m with local block offset m in {0, ..., T - 1}^3, where T is the tile edge in blocks (Section 4).

The tile edge E = 8 T v shall be a whole multiple of 0.32 m, so that every block, and every coarser voxel averaged from a block's voxels, lies in exactly one tile.

### 3.2 Block layer

Each cell of a tile holds one state:

| State | Value | Meaning |
|---|---|---|
| UNOCCUPIED | -1 | The block is not stored, and the lidar saw it empty. |
| UNKNOWN | 0 | The block is not stored, and the lidar did not see it empty. |
| OCCUPIED | 1 | The block holds static surface and is stored: its coefficients are in the tile's coefficient stream. Its voxels' own labels come from the sign of their values (Section 10). |

The values follow the occupancy-grid convention (-1 / 0 / 1 for free, unknown, occupied), and a zero-filled array reads as unknown. In memory, states are int8.

### 3.3 Values

A stored block's field gives each of its 512 voxels a value: the signed distance to the static surface in metres, divided by the normalization mu. The codec works on these normalized values r = d / mu; they are not clamped.

### 3.4 Missing data

A region that no tile of a map covers has no data. A tile whose cells are all UNOCCUPIED is still stored, so that its cells read as unoccupied rather than as missing.

## 4. Stream parameters: `meta.yaml`

These parameters are fixed for a map. The block size is fixed at 8.

| Key | Symbol | Type | Constraint | Meaning |
|---|---|---|---|---|
| `version` | | integer | 1 | Format version |
| `voxel` | v | float | > 0 | Voxel edge in metres |
| `tile_blocks` | T | integer | 1 to 4096; 8 T v a whole multiple of 0.32 | Tile edge in blocks |
| `mu` | mu | float | > 0 | Normalization of values, in metres |
| `step` | Delta | float | > 0 | Quantizer step, in units of r |
| `K` | K | integer | 1 to 512 | DCT coefficients kept per block |

`meta.yaml` may hold further keys that record how the map was made (Annex A); a decoder ignores keys it does not know.

## 5. Files and index

A map is one directory holding four files:

| File | Content |
|---|---|
| `meta.yaml` | Stream parameters (Section 4) |
| `meta.npz` | Index and entropy tables (Section 5.1) |
| `layer` | Each tile's block-layer stream, concatenated without padding (Section 7) |
| `coefficients` | Each tile's coefficient stream, concatenated without padding (Section 8) |

The coefficient stream of a tile cannot be decoded without its block layer, which gives the number and positions of its blocks. The block layer decodes on its own.

### 5.1 `meta.npz`

`meta.npz` is a NumPy archive, written compressed, with S submaps and N tiles:

| Array | Type and shape | Meaning |
|---|---|---|
| `t_start`, `t_stop` | float64 [S] | Each submap's core interval, Unix epoch seconds |
| `tile_offsets` | uint32 [S + 1] | Submap s holds tiles `tile_offsets[s]` to `tile_offsets[s + 1] - 1` |
| `tables`, `table_offsets` | uint8 [bytes], uint64 [S + 1] | Submap s's entropy tables are `tables[table_offsets[s]:table_offsets[s + 1]]` (Section 6.2) |
| `xyz` | int16 [N, 3] | Each tile's index t (Section 3.1) |
| `n_blocks` | uint32 [N] | Each tile's number of OCCUPIED cells |
| `layer_offsets` | uint64 [N + 1] | Tile n's block-layer stream is bytes `layer_offsets[n]` to `layer_offsets[n + 1] - 1` of `layer` |
| `coef_offsets` | uint64 [N + 1] | Tile n's coefficient stream is bytes `coef_offsets[n]` to `coef_offsets[n + 1] - 1` of `coefficients` |

Constraints:

- Submaps are in time order and their cores do not overlap: `t_start[s] < t_stop[s] <= t_start[s + 1]`.
- `tile_offsets[0] = 0` and `tile_offsets[S] = N`; it is non-decreasing. The same holds for `table_offsets` (ending at the length of `tables`), `layer_offsets` and `coef_offsets` (ending at the length of their files).
- Within a submap, tiles are sorted by index (x, y, z) ascending with z fastest, so each vertical stack of tiles is contiguous in both files, and a tile index appears at most once. Tiles of different submaps may share an index.
- `coef_offsets[n + 1] = coef_offsets[n]` exactly when `n_blocks[n] = 0`.

### 5.2 Finding the field for a time

The field at time tau comes from the submap s whose core contains it, `t_start[s] <= tau < t_stop[s]`, and from the submaps s - 1 and s + 1 next to it in time. Each tile is taken whole from one of these submaps; data of different submaps is never combined within a tile. A tile index that submap s holds comes from s. One that s does not hold comes from whichever of s - 1 and s + 1 holds it, and from the one whose core is nearer tau if both do: s - 1 when `tau - t_stop[s - 1] <= t_start[s + 1] - tau`, else s + 1. A region that none of the three submaps covers has no data (Section 3.4).

## 6. Entropy coding

Every stream is one rANS stream with a 32-bit state, 16-bit words and 12-bit probabilities, decoded against its submap's static tables.

### 6.1 Models

| Index | Model | Alphabet | Codes |
|---|---|---|---|
| c, for c < 729 | LAYER[c] | 3 | Cell state + 1 in layer context c (Section 7.2) |
| 729 + 8j + g, for j < K, g < 8 | COEF[j, g] | 16 | Class of coefficient j in coefficient context g (Section 8.2) |

A submap's table set has 729 + 8K models.

### 6.2 Tables

Each model has a table of frequencies f[s], one per symbol of its alphabet. The frequencies are either all 0, for a model the submap does not use, or sum to exactly 4096. The cumulative frequency is c[s] = f[0] + ... + f[s - 1].

A submap's tables are stored in model order. Each table is:

- varint u: the number of symbols with nonzero frequency (0 for an unused model);
- for each such symbol, in increasing order: varint gap, then varint frequency. The symbol is s = next + gap, where next starts at 0 and becomes s + 1 after each symbol.

varint is unsigned LEB128 of a value below 2^32. The table bytes of a submap shall be exactly its 729 + 8K tables. A stream shall not decode a symbol with an unused model.

### 6.3 Stream decoding

A stream is a sequence of 16-bit little-endian words, so its byte length is even. A stream that codes at least one symbol is at least 4 bytes; one that codes none (a coefficient stream with `n_blocks` = 0) is empty and is not decoded. L = 2^16, and all arithmetic fits in u32.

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

### 6.4 Signed integers

A signed value with model m: read c = decode_symbol(m). If c = 0 the value is 0. Otherwise read F = decode_bits(c); the magnitude is 2^(c - 1) + (F div 2), and the value is negative when F is odd. c is at most 15.

## 7. Block-layer stream

### 7.1 Order

The T^3 cells of a tile are coded with x slowest and z fastest, the same order as tiles within a submap: cell m = (m_x, m_y, m_z) is the n-th symbol, n = T^2 m_x + T m_y + m_z. A tile's states are thus a C-order array indexed [x, y, z].

### 7.2 Context

The context of cell m is

```text
c = ((((s(m - (1,0,0)) * 3 + s(m - (0,1,0))) * 3 + s(m - (0,0,1))) * 3
       + s(m - (1,1,0))) * 3 + s(m - (1,0,1))) * 3 + s(m - (0,1,1))
```

where s(q) is the decoded state of cell q plus 1 (0 UNOCCUPIED, 1 UNKNOWN, 2 OCCUPIED), and 1 (UNKNOWN) when q lies outside the tile. Each cell's state is decode_symbol(LAYER[c]) - 1.

### 7.3 Blocks

The OCCUPIED cells, in the order of Section 7.1, are the tile's stored blocks k = 0, ..., n_blocks - 1. Their count shall equal the tile's `n_blocks`.

## 8. Coefficient stream

### 8.1 Zigzag order and shells

Kept coefficient j is the j-th of the 512 triples (u, v, w) in {0, ..., 7}^3 sorted ascending by the key (u + v + w, u, v, w). Its shell is sigma(j) = u + v + w.

### 8.2 Syntax

The stream holds the stored blocks in order k = 0, ..., n_blocks - 1, and each block's K coefficients in zigzag order. For each block:

```text
M[sigma] = 0 for every shell sigma
for j = 0 .. K - 1:
    g     = 0 if sigma(j) = 0, else min(7, M[sigma(j) - 1])
    a[j]  = signed value with model COEF[j, g]         (Section 6.4)
    M[sigma(j)] = max(M[sigma(j)], class c read for a[j])
```

The context g is the largest class among the block's coefficients in the previous shell, capped at 7. It depends on no other block, so each block's coefficients decode without its position, and the whole stream decodes in parallel with the tile's block layer once `n_blocks` is known.

## 9. Reconstruction

### 9.1 Dequantization

Coefficient j of a block is X_j = a_j Delta, for j < K. Coefficients beyond the first K in zigzag order are 0.

### 9.2 Inverse transform

The 1D basis is the orthonormal 8-point DCT-II:

```text
D[k][n] = alpha_k * cos(pi * (2n + 1) * k / 16),   alpha_0 = sqrt(1/8),  alpha_k = sqrt(2/8) for k > 0
```

The normalized value of local voxel l = (x, y, z) of a block is

```text
r(l) = sum over kept j with triple (u, v, w) of  X_j * D[u][x] * D[v][y] * D[w][z]
```

and its signed distance is d = mu r(l) metres. Values are not clamped.

### 9.3 Conformance

On the conformance streams, a conforming decoder shall produce the same block layer as the reference decoder, and values within epsilon = 2^-10 mu of the reference decoder's. The reference decoder implements this specification on the CPU in float64. epsilon and the conformance streams are provisional.

## 10. Meaning of the decoded field

The sign of a stored voxel's value carries a label:

- **Positive:** empty.
- **Negative, sharing a marching-cubes cell (a 2 x 2 x 2 group of voxels) with a positive voxel:** the one-voxel layer behind the surface. It places the surface; it is not an occupancy label.
- **Any other negative voxel:** unknown. Its value keeps the field smooth for compression and carries no distance.

The surface is the zero level set of the field. A sign change between two neighbouring voxels whose values differ by more than 1.5 v is not a surface: a true distance field never changes by more than the voxel spacing between neighbours. Decoders and meshers shall ignore such sign changes.

A voxel of a block that is not stored takes its block's state: UNOCCUPIED (empty) or UNKNOWN. A voxel outside every tile has no data.

## Annex A (informative): Encoding

### A.1 Field

1. Fuse the submap's static lidar returns and reconstruct its static surface (in the pipeline, a TSDF followed by NKSR).
2. Store every block that holds a voxel within one voxel of a voxel the surface passes through.
3. Give each voxel of those blocks its exact distance to the surface. Give it a sign by the sign rule: within 12 cm of the surface, the sign of the reconstruction's own field; beyond, positive if at least 2 scans saw the voxel empty, or if the reconstruction puts it in front of the surface and at least 2 scans saw its block empty; otherwise negative.
4. Give each stored block the state OCCUPIED, and each block that is not stored the state UNOCCUPIED if at least 2 scans saw it empty, else UNKNOWN. A ray sees space empty from its origin to 4 cm before its return, sampled every 4 cm.
5. Store every tile that holds an OCCUPIED or UNOCCUPIED cell. A tile whose cells are all UNKNOWN carries nothing beyond missing data and is not stored.

### A.2 Coefficients

Normalize r = d / mu. For each stored block, fit its K coefficients by weighted least squares: weight 1 + 64 (1 - |r|)^4 for voxels with |r| <= 1 and 0.1 beyond, a ridge of 0.1 toward the block's plain DCT coefficients, 40 conjugate-gradient iterations. Quantize a_j = round(X_j / Delta), half to even, clamped to +-32767. Values are never clamped: clamping puts bends in the field that K coefficients cannot hold.

The test submap used mu = 0.08, Delta = 0.08 and K = 56 at v = 0.02.

### A.3 Tables and rANS encoding

Count each model's symbols over the whole submap. Normalize: give each counted symbol max(1, floor(count * 4096 / total)); add any shortfall to the most frequent symbol, and take any excess one unit at a time from the symbol with the largest frequency. Unused models get an empty table.

Encode each stream with the inverse of Section 6.3. A symbol is the step (c[s], f[s]), and an m-bit raw chunk k is (k 2^(12 - m), 2^(12 - m)), chunks low first:

```text
encode(steps):                      # steps in decoding order
    x = L;  words = []
    for (start, freq) in reversed(steps):
        while x >= freq << 20:
            words.append(x mod 2^16);  x = x div 2^16
        x = (x div freq) * 4096 + (x mod freq) + start
    return [x div 2^16, x mod 2^16] + reversed(words)
```

A tile with no stored blocks writes an empty coefficient stream.

### A.4 Measured sizes

On the test submap (a 47 m core of a walked downtown sidewalk, v = 0.02, K = 56), as ideal code lengths: coefficients 23.1 MB for 692 k blocks, block layer 371 KB, tables a few KB.

## Annex B (informative): Reading coarser resolutions

A 4 cm or 8 cm field is the average of 2^3 or 4^3 voxels of the 2 cm field, at load time. A coarse voxel's centre is the centre of its children.

## Annex C (informative): Open items

- The final tile edge, chosen after the export at T = 64 (10.24 m) by timing queries on a sample; maps are transcoded to it losslessly.
- How further coefficient tiers (other K, step or fit) sharing one `layer` file are named and indexed.
- epsilon and the conformance streams.
- The cell size of the sign rule's empty fallback (Annex A.1, step 3): the 8-voxel block or a 32 cm cell. It affects only the encoder.
