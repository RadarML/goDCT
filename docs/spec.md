# goDCT Format Specifications

goDCT codes a (sparse) signed distance function (SDF) in independent chunks.

- A chunk is a 3D array of blocks.
- Each block holds an $8 \times 8 \times 8$ voxel grid of signed distances, positive outside the surface.
- Only blocks that hold surfaces are stored.
- Non-surface blocks are also marked as either empty or unknown.

!!! info "Conventions"

    - Triples are $(x, y, z)$.
    - Arrays of cells and of voxels are in C order, with $x$ slowest and $z$ fastest.
    - `a div b` is floor division and `a mod b` its non-negative remainder.
    - Multi-byte fields are little-endian.

## 1. Data model {#data-model}

### 1.1 Chunk {#chunk}

- A chunk has $X \times Y \times Z$ cells, with each of $X$, $Y$ and $Z$ at least 1.
- Cell $m = (m_x, m_y, m_z)$ holds block $m$.
- Block $m$ covers the voxels $8m + l$ for $l \in \{0, \dots, 7\}^3$.

### 1.2 Block states {#block-states}

Each cell holds one state:

| State | Value | Meaning |
|---|---|---|
| `EMPTY` | -1 | Not stored. The field there is positive (outside every surface). |
| `UNKNOWN` | 0 | Not stored. Nothing is known of the field there. |
| `STORED` | 1 | Stored. Its coefficients are in the chunk's coefficient stream. |

### 1.3 Parameters {#parameters}

A stored block gives each of its 512 voxels a signed distance $d$, positive outside the surface.

The codec has three parameters. A decoder takes them from the caller, along with the [tables](#tables).


| Symbol | Type | Constraint | Meaning |
|---|---|---|---|
| $K$ | integer | 1 to 512 | DCT coefficients kept per block |
| $\mu$ | float | $> 0$ | Normalization scale. The codec works on $r = d / \mu$. |
| $\Delta$ | float | $> 0$ | Quantizer step, in units of $r$ |

## 2. Entropy coding {#entropy-coding}

Each stream is one rANS stream with a 32-bit state, 16-bit words and 12-bit probabilities.

### 2.1 Models {#models}

- A model has a frequency $f[s]$ for each symbol $s$ of its alphabet.
- The frequencies of a model either are all 0, for an unused model, or sum to exactly 4096.
- The cumulative frequency is $c[s] = f[0] + \dots + f[s - 1]$.
- A conforming stream never decodes a symbol with an unused model.

### 2.2 Stream decoding {#stream-decoding}

- A stream is a sequence of 16-bit words `w`.
- A stream that codes no symbols is empty and is not decoded.
- Any other stream has at least 2 words.
- All arithmetic fits in u32.

The decoder uses $L = 2^{16}$:


```python title="Decoder"
init:            x = (w[0] << 16) | w[1];  pos = 2

renormalize():   while x < L:  x = (x << 16) | w[pos];  pos = pos + 1

decode_symbol(model with tables f, c):
                 slot = x mod 4096
                 s    = the symbol with c[s] <= slot < c[s] + f[s]
                 x    = f[s] * (x div 4096) + slot - c[s]
                 renormalize()
                 return s

decode_bits(n):  value = 0;  shift = 0  # (1)!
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

1.  Reads $n$ raw bits in chunks of at most 12, low chunk first. Each $m$-bit chunk is a symbol of uniform probability $2^{-m}$.

A conforming stream ends its last symbol with `x = L` and `pos` equal to its number of words.

### 2.3 Signed integers {#signed-integers}

A signed value with model $m$ decodes in three steps:

1. Its class is $c$ = `decode_symbol(m)`, at most 15. A value of class 0 is 0, and has no further bits.
2. A value of class $c > 0$ continues with $F$ = `decode_bits(c)`.
3. Its magnitude is $2^{c - 1} + (F \operatorname{div} 2)$. It is negative when $F$ is odd.

## 3. Block-layer stream {#block-layer}

The block-layer stream codes the states of a chunk's $XYZ$ cells in C order, each with one of the 729 three-symbol models `LAYER[c]`. The context of cell $m$ is

$$
\begin{aligned}
c ={}& 243\, s(m - (1,0,0)) + 81\, s(m - (0,1,0)) + 27\, s(m - (0,0,1)) \\
     &+ 9\, s(m - (1,1,0)) + 3\, s(m - (1,0,1)) + s(m - (0,1,1)),
\end{aligned}
$$

where $s(q)$ is

- the decoded state of cell $q$ plus 1 (0 `EMPTY`, 1 `UNKNOWN`, 2 `STORED`) when $q$ lies in the chunk, and
- 1, as for `UNKNOWN`, when $q$ lies outside the chunk.

The six neighbours are the cells of the $2 \times 2 \times 2$ box that ends at $m$, other than $m$ and $m - (1, 1, 1)$:

<figure markdown="span">
  ![Cell m and its six context neighbours, with their weights](images/context.svg){ width="560" }
  <figcaption>Each neighbour's weight in the context <em>c</em> of cell <em>m</em>. The dashed cell, <em>m</em> − (1, 1, 1), is not part of the context.</figcaption>
</figure>

The state of cell $m$ is `decode_symbol(LAYER[c]) - 1`.

The `STORED` cells, in C order, are the chunk's stored blocks $k = 0, \dots, N - 1$.

The coefficient stream needs $N$. A decoder takes it from the block layer or from the caller.

## 4. Coefficient stream {#coefficient-stream}

### 4.1 Zigzag order and shells {#zigzag}

Kept coefficient $j$ is the $j$-th of the 512 triples $(u, v, w) \in \{0, \dots, 7\}^3$ sorted ascending by the key $(u + v + w, u, v, w)$. Its shell is $\sigma(j) = u + v + w$.

### 4.2 Syntax {#coefficient-syntax}

The coefficient stream holds the stored blocks in order $k = 0, \dots, N - 1$, and is empty when $N = 0$.

- Each block holds its $K$ coefficients in zigzag order.
- Each coefficient is a [signed value](#signed-integers) with one of the $8K$ sixteen-symbol models `COEF[j, g]`:

    ```python title="Coefficients of one block"
    M[sigma] = 0 for every shell sigma
    for j = 0 .. K - 1:
        g     = 0 if sigma(j) = 0, else min(7, M[sigma(j) - 1])
        a[j]  = signed value with model COEF[j, g]
        M[sigma(j)] = max(M[sigma(j)], class of a[j])
    ```

The context $g$ is the largest class in the block's previous shell, capped at 7. It depends only on the block's own coefficients.

## 5. Reconstruction {#reconstruction}

### 5.1 Dequantization {#dequantization}

Coefficient $j$ of a block is $X_j = a_j \Delta$ for $j < K$. Coefficients beyond the first $K$ in zigzag order are 0.

### 5.2 Inverse transform {#inverse-transform}

The 1D basis is the orthonormal 8-point DCT-II:

$$
D_k[n] = \alpha_k \cos\frac{\pi (2n + 1) k}{16},
\qquad \alpha_0 = \sqrt{1/8}, \quad \alpha_k = \sqrt{2/8} \text{ for } k > 0.
$$

The normalized value of voxel $l = (l_x, l_y, l_z)$ of a block is

$$
r(l) = \sum_{j < K} X_j \, D_u[l_x] \, D_v[l_y] \, D_w[l_z],
\qquad (u, v, w) \text{ the triple of } j,
$$

and its value is $d = \mu\, r(l)$.

- Decoders do not clamp $d$.
- Decoders may compute $r$ in floating point. The block layer and the coefficients are exact.
- A voxel of a block that is not stored has no value.

## 6. Tables {#tables}

The tables give the frequencies of exactly $729 + 8K$ models, in model order:

- `LAYER[c]` is model $c$.
- `COEF[j, g]` is model $729 + 8j + g$.

Each model's table is a sequence of varints:

- `u` is the number of symbols with nonzero frequency, 0 for an unused model.
- `u` pairs `gap`, `frequency` follow, one for each such symbol, in increasing order of symbol.
- The symbol of a pair is `s = next + gap`. `next` starts at 0 and becomes `s + 1` after each pair.

A varint is unsigned LEB128 of a value below $2^{32}$.

## A. Encoding {#encoding}

!!! note "Informative"

    This section describes the reference encoder. A decoder does not depend on it.

### A.1 Coefficients {#fitting}

The reference encoder fits each stored block's $K$ coefficients $X_j$ to $r = d / \mu$ by weighted least squares.

- Each voxel has weight $1 + 64 (1 - \lvert r \rvert)^4$ where $\lvert r \rvert \le 1$, and 0.1 elsewhere. The weights keep the fit tightest at the surface.
- A ridge of 0.1 pulls the coefficients toward the block's plain DCT coefficients.
- The fit runs 40 conjugate-gradient iterations.
- The values are not clamped before fitting. $K$ coefficients cannot hold the bends that clamping makes.

It then quantizes each coefficient to $a_j = \operatorname{round}(X_j / \Delta)$, rounding half to even and clamping to $\pm 32767$.

### A.2 Tables {#fitting-tables}

The reference encoder fits each model's frequencies in four steps:

1. Count the model's symbols over every chunk that the tables will code. A model with no symbols counted is unused, and gets an empty table.
2. Give each counted symbol the frequency $\max(1, \lfloor \text{count} \cdot 4096 / \text{total} \rfloor)$.
3. Add any shortfall below 4096 to the symbol with the largest count.
4. Take any excess over 4096 one unit at a time from the symbol with the largest frequency.

Ties go to the lowest symbol.

### A.3 rANS encoding {#rans-encoding}

Encoding inverts the [decoder](#stream-decoding). The encoder codes a sequence of steps $(\text{start}, \text{freq})$:

- Symbol $s$ is the step $(c[s], f[s])$.
- An $m$-bit raw chunk $k$ is the step $(k \cdot 2^{12 - m}, 2^{12 - m})$. Raw bits are split into chunks low first, as in `decode_bits`.


```python title="Encoder"
encode(steps):  # (1)!
    x = L;  words = []
    for (start, freq) in reversed(steps):
        while x >= freq << 20:  # (2)!
            words.append(x mod 2^16);  x = x div 2^16
        x = (x div freq) * 4096 + (x mod freq) + start
    return [x div 2^16, x mod 2^16] + reversed(words)  # (3)!
```

1.  `steps` are in decoding order. rANS is last in, first out, so the encoder takes them in reverse.
2.  The bound is $\text{freq} \cdot 2^{20} = \text{freq} \cdot 2^{32} / 4096$. Renormalizing below it keeps `x` under $2^{32}$ after the step.
3.  The final state becomes the first two words, which the decoder's `init` reads.
