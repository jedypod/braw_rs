# Blackmagic RAW bitstream description

This document describes the Blackmagic RAW format as implemented by
`braw_rs`: it covers the container, the coded picture (an intra-only
transform codec), the reconstruction of camera RGB from the coded planes
and the colour transforms used to display the result. Codebooks, scan
orders, scale factors and calibration constants are facts about the format
and are listed in `src/tables.rs`, `src/codebook_data.rs`,
`src/camera.rs` and `src/camera_color.rs`.

Conventions: integers in the container and in the coded-picture header are
big-endian. Floats are IEEE 754 binary32. Where a computation is specified
in binary32 the order of operations is normative: the decoder is bit-exact
and any reassociation changes the output. `>>` on a signed value is an
arithmetic shift.

## 1. Container

A `.braw` file is a QuickTime file: `wide`, `mdat`, `moov`. The video track
has sample description FourCC `brxq` (older firmware) or `brvn`; every
sample is one intra-coded frame. Other tracks carry PCM audio (`in24`), a
timecode track (`tmcd`) and per-frame metadata tracks (`mebx`); none of
them is needed to decode pictures. Sample positions come from the usual
`stsz`/`stsc`/`stco|co64` tables; the single `stts` entry gives the frame
duration against the `mdhd` timescale.

Clip metadata lives in `moov/meta` as a `keys` list (namespace `mdta`) and
an `ilst` of typed `data` atoms (type 1 UTF-8, 21/22 signed/unsigned
integers, 23 f32, 24 f64, 67 i32, 71 two f32, 76 u16, 77 u32). The keys a
decoder uses are `camera_type` (selects the sensor calibration),
`crop_origin` and `crop_size` (the picture inside the coded area),
`viewing_bmdgen` (colour science generation), `viewing_gamma`,
`viewing_gamut`, the `tone_curve_*` parameters, `analog_gain` and the
embedded post 3D LUT (`post_3dlut_*`; the data is `size^3 * 3` little-endian
f32 in `[r][g][b]` order, blue fastest).

## 2. Frame sample

```
sample
  atom 'bmdf'        per-frame metadata: child atoms (size:u32, tag, payload)
  coded picture      tag 'braw' at the start, section 3
```

The `bmdf` children seen: `srte`, `shtv` (shutter, text), `innd` (ND
filter, f32), `aptr` (aperture, text), `expo` (f32), `fcln` (focal length,
text), `dsnc` (focus distance, text), `wkel` (white balance kelvin, u32),
`wtin` (tint, i16), `isoe` (ISO, u16), `skip`. The atom is 256 bytes on
older cameras and longer on newer ones; the coded picture starts where it
ends.

## 3. Coded-picture header

The coded picture starts with a 0x1200-byte header. Offsets are relative
to the tag.

| offset | type | field |
|---:|---|---|
| 0x00 | 4 bytes | tag `braw` |
| 0x04 | u32 | byte length of the coded picture (header plus streams) |
| 0x08 | u8 | version, 1 to 5 |
| 0x09 | u8 | quantiser index `q` |
| 0x0a | u8 | tile columns |
| 0x0b | u8 | tile rows |
| 0x0c | u16 | width `W` (header units, §3.1) |
| 0x0e | u16 | height `H` |
| 0x10 | u16 | tile height `TH` (all tile rows but the last) |
| 0x12 | u16 | flags (§3.1) |
| 0x14 | 4 × (u8 w2, u8 w1) | deblocking weight pairs, `w1 + 2 w2 = 16` |
| 0x1c | u16 | luma noise level |
| 0x1e | u16 | chroma noise level |
| 0x20 | u16 | luma DC step limit, 0 = none |
| 0x22 | u16 | chroma DC step limit, 0 = none |
| 0x24 | u8 | quantisation matrix selectors: low nibble luma, high nibble chroma (§5) |
| 0x40 | u16 × columns | tile widths (header units) |
| 0x80 | u32 × tiles × slots | stream byte offsets relative to the tag (§4) |
| 0x1080 | i16 × 64 | luma quantisation matrix, row-major 8x8 (version 1-2) |
| 0x1100 | i16 × 32 | chroma quantisation matrix, 4 rows of 8 (version 1-2) |
| 0x11f0 | u64 | noise seed 0 |
| 0x11f8 | u64 | noise seed 1 |

Version 1 headers carry no DC step limits: a decoder treats them as luma
none, chroma 256. In later versions a zero limit means none.

### 3.1 Layouts

The flags word selects the stream layout and block geometry.

| version | layout | streams per tile | macroblock | blocks |
|---|---|---|---|---|
| 1, 2 (flags bits 3-4 and 8-9 zero) | *classic* (mode 0) | 1 | 16×8 | 2 luma 8×8, chroma 8×4 pair |
| 3-5, `(flags >> 3) & 3 == 0` | *banded* (mode 1) | `4 - (flags >> 8 & 3)` | 16×8 | 2 luma 8×8, 2 chroma 8×4 |
| 3-5, `(flags >> 3) & 3 == 1` | *large* (mode 2) | same | 24×12 | 2 luma 12×12, 2 chroma 12×6 |
| 3-5, `(flags >> 3) & 3 == 2` | *four-colour* (mode 3) | same, must be < 4 | 16×8 | as banded |

Flag bit 2 (0x0004) means every macroblock carries a deblocking side code;
it is always treated as set except in the large layout, where a clear bit
means no side codes and fixed deblocking weights (§9).

In the four-colour layout the header dimensions are in sensor units: the
coded luma plane is `W*2/3` × `H*4/3` samples, tile widths scale by 2/3
and the tile height by 4/3. All other layouts use the header values as
luma samples. The chroma planes are always half the luma plane in both
directions. The last tile row is `H - TH*(rows-1)` high.

The offset table has one slot per tile in the classic layout and four
slots per tile otherwise (even when only three streams are used).

## 4. Tiles and streams

Tiles are stored column-major: tile `(col, row)` has index
`col * rows + row`. Stream `s` of that tile is the byte range from offset
entry `col*rows*slots + s*rows + row` to the next entry (the entry after the
last one is the end of the coded picture). Streams are read MSB first.

Within a tile, macroblocks are coded in raster order. In the classic
layout every symbol comes from the single stream. In the other layouts the
coefficients of a block are spread over the streams by frequency band: the
DC code and the first AC code are read from stream 0; after an AC
coefficient lands at scan position `p` the next symbol is read from stream
`part[p]`; at the end of a block the current stream resets to 0. The
partition tables (`PART_*` in `tables.rs`) are: banded luma positions 0-2
→ 0, 3-14 → 1, 15-30 → 2, else 3; banded chroma 0 → 0, 1-6 → 1, 7-14 → 2,
else 3; four-colour luma 0-2, 3-14, 15-62, 63; four-colour chroma 0, 1-6,
7-30, 31; large luma 0-2, 3-14, 15-62, 63-143; large chroma 0, 1-6, 7-30,
31-71. When a tile has fewer than four streams the partition value is
still used as an index into the streams it has (known layouts use at
most as many partitions as streams).

The deblocking side code of a macroblock is read after its four blocks:
8 bits from the current stream (classic: the only stream) in the 16×8
layouts, 16 bits from stream 0 in the large layout (stored byte 0 = low
byte).

## 5. Quantisation

A coefficient level `v` with step `Q` (16.16 fixed point) becomes the
16-bit coefficient `((v * Q + 0x8000) >> 16) as i16` (32-bit wrapping
arithmetic).

Steps are built from the quantiser index `q` in binary32:

```
qs = (q + 4) * 0.03125                       luma scale
qc = max(4, floor((q + 4) * 0.5 + 0.5)) * 0.03125   chroma scale
```

and a quantisation matrix `T`:

* classic layout: the header matrices at 0x1080/0x1100; an all-zero matrix
  means a flat matrix of 33.
* banded and four-colour layouts: built-in matrix `sel` (`QUANT_*_M1`,
  `QUANT_*_M3` in `tables.rs`) where `sel` is the header nibble minus one,
  or 0 when the nibble is 0. Matrix 0 is flat 33 (banded) or 35
  (four-colour). The four-colour layout has four matrices, stored as
  rows of 12 entries of which the first 8 are used: 8 luma rows (the last
  two zero) and 6 chroma rows (the first 4 used). Constant-quality
  recordings select other matrices than 0 from frame to frame.
* large layout: built-in 12×12 and 6×12 matrices (`QUANT_*_M2`), flat 50
  for selector 0.

The step of coefficient `(a, b)` (horizontal frequency `a`, vertical `b`)
is `qs * T[b][a]` for luma and `qc * T[b][a]` for chroma (the header and
built-in matrices are stored row-major by vertical frequency, so the
step array of the transform's `coef[W*a + b]` layout is the transpose).
The DC step is then limited: `Q[0] = min(Q[0], limit * 0.03125)` with the
header's luma and chroma limits. Steps are converted to fixed point by
`(f * 65536) as i32` (truncation). In the four-colour layout luma steps
with vertical frequency 6 or 7 are zero.

## 6. Entropy coding

### 6.1 DC differences

The DC coefficient of a block is predicted from the DC of the previous
block of the same kind in the tile (luma blocks share one predictor, each
chroma plane has its own; all start at 0). The difference is coded as a
magnitude category followed by that many category bits:

| code | category |
|---|---|
| `00` | 0 |
| `010` | 1 |
| `011` | 2 |
| `100` | 3 |
| `101` | 4 |
| `110` | 5 |
| `11100` | 6 |
| `11101` | 7 |
| `111110` | 8 |
| `111111110100` | 9 |
| `111111110101` | 10 |
| `111111110111` | 11 |
| `111111101101` | 12 |
| `11110` | 13 |

Category `k` bits `v` (MSB first) give the value `v` when the top bit of
`v` is set and `v - (2^k - 1)` otherwise, so category `k` covers
`±[2^(k-1), 2^k - 1]`. The DC value is `pred + value`; the prediction for
the next block is this value even when it overflowed 16 bits.

### 6.2 AC coefficients

AC symbols are `(run, category)` pairs: `run` (0-15) zero coefficients
followed by a coefficient whose level is coded with `category` bits as
above. End of block is the code `1010`. The prefix codes are in
`AC_CODES` (`codebook_data.rs`), indexed `[run][category]`; category 0
exists only for run 15 (sixteen zeros, level 0, nothing stored). Every
level is ±1..4095.

### 6.3 Block syntax

A block starts with its DC symbol at scan position 0 and then reads AC
symbols. Each symbol advances the scan position by `run + 1`; the
coefficient index is `scan[position]` and the dequantised level is stored
there unless it is 0. The block ends at an end-of-block symbol, or:

* classic layout: never otherwise; the position wraps modulo 64 (the
  chroma block pair shares one 64-position scan: plane 0 starts at
  position 0 with its DC at index 0, plane 1 starts at position 32 with its
  DC at index 4);
* banded, four-colour and large layouts: when the position would pass the
  last position (63, 31, 143 or 71) the block ends without storing;
* four-colour layout only: a coefficient stored at the last position also
  ends the block.

Scan tables are `SCAN_*` in `tables.rs`: the classic luma scan is the
transposed zigzag `0, 8, 1, 2, 9, 16, …`; the others are listed in full.

### 6.4 Errors

A stream is in error when a symbol is not a valid code or when reading its
code (DC: the category prefix; AC: prefix and category bits) consumes bits
past the end of the stream. The block in error keeps whatever it has, its
transform still runs, and the DC prediction becomes the sentinel value
`0x7fffffff` (so later DC values wrap). Decoding of the tile stops after
the macroblock whose second chroma block (or, outside the classic layout,
first luma block) failed; its side code is not read, the remaining
macroblocks keep zero samples, and the tile is deblocked with the side
codes it has (unread side codes are 0xff, or 0 when the layout has none).

## 7. Coefficient noise

Before a block is decoded its low-frequency coefficients are filled with
pseudo-random values; coded coefficients overwrite them.

### 7.1 Generator

xoroshiro128+ with the shifts 55, 14, 36: output `s0 + s1`, then
`s1 ^= s0; s0 = rotl(s0, 55) ^ s1 ^ (s1 << 14); s1 = rotl(s1, 36)`. The
state for tile `(col, row)` is `s0 = seed0`,
`s1 = seed1 ^ ((col << 5 | row) * 0x0001000100010001)` and one output is
discarded at the start of the tile. Outputs are consumed per macroblock as
little-endian bytes: classic layout 10 outputs (bytes 0-31 first luma
block, 32-63 second, 64-79 the chroma pair); other layouts 20 outputs
(64 bytes per luma block, 32 for the two chroma blocks). The reduced
scales of section 8.4 consume fewer outputs in some cases.

### 7.2 Shaping and amplitude

Each byte `b` becomes a signed value: `v = b & 63`; if `v > 57`, `v -= 57`;
if `v > 45`, `v -= 45`; if `v > 26`, `v -= 27`; then `v` is negated when
`b` is negative as a signed byte and zero when `b` is zero.

Amplitudes from the header noise levels `nl`, `nc`, in binary32 with
truncation to integer:

```
a = trunc(((nl * 0.00390625) / 11.9) * 256 * 4)
c = 2 * a
d = trunc(((nc * 0.00390625) / 11.9) * 256 * 8)
```

A luma coefficient receives `mul_q15(v << 5, amp)` and a chroma coefficient
`mul_q15(v << 4, d)`, where `mul_q15(x, y) = ((x*y + 0x4000) >> 15) as i16`
and `amp` is `a` or `c` according to a 16-lane pattern per 16 random
bytes. Classic layout: bytes 0-15 use `c c c c a a a a c c c c a a a a`,
bytes 16-31 `c c c a a a a c a a a a a c a c`. Other layouts: bytes 0-15
`c c c c c c a a a c c c c c c c`, 16-31 `c c c c a a a a c c c c c c a a`,
32-47 `c c c c c c a a c c a a c c c c`, 48-63 all `a`.

### 7.3 Placement

Which byte lands on which coefficient is given by the `NOISE_*` tables in
`tables.rs` (coefficient index → byte index and amplitude lane; the DC
and the high frequencies receive no noise).

## 8. Inverse transforms

Coefficient blocks are stored with the vertical frequency varying
fastest: `coef[W*a + b]` with `a` the horizontal frequency (output
column) and `b` the vertical frequency (output row); `W` = 8 for 64-entry
blocks, 4 for the 32-entry chroma blocks, 12 for the 12×12 and 6 for the
12×6 blocks. All arithmetic is binary32 in the order written.

Luma outputs are `trunc(z + 2048.5)` clamped to 0..4095. Chroma outputs
are rounded half away from zero (`m = trunc(|w| + 0.5)`, negated when the
sign bit of `w` is set) and clamped to -2047..2047 in the classic layout,
-2048..2047 elsewhere.

### 8.1 Classic 8-point butterfly

Constants `R2 = 1.41421354`, `A = 1.84775901`, `B = 2.61312604`,
`C = 1.08239222`.

```
s35 = x3 + x5   d53 = x5 - x3   s17 = x1 + x7   d17 = x1 - x7
d26 = x2 - x6   s26 = x2 + x6   g = s17 - s35   h = s35 + s17
s04 = x0 + x4   d04 = x0 - x4   k = d53 + d17
e1 = R2*d26   k1 = A*k   b1 = B*d53   b2 = k1 - b1   g1 = R2*g
o1 = b2 - h   e2 = e1 - s26   d1 = C*d17   d2 = k1 - d1   o2 = g1 - o1
t0 = d04 + e2   t1 = d04 - e2   u0 = s04 + s26   u1 = s04 - s26   o3 = d2 - o2
y = [u0+h, t0+o1, t1+o2, u1+o3, u1-o3, t1-o2, t0-o1, u0-h]
```

Classic luma: `x[a] = coef[8a+b] * P[a][b]` with the 8×8 table
`PRESCALE_LUMA_V1`; pass 1 over `a` for each `b` gives `T[b][n]`; pass 2
over `b` for each column `n` gives the rows. Classic chroma pair:
`x[a] = coef[8a+b] * S[a]` (`PRESCALE_CHROMA_V1`) for all 8 values of `b`,
pass 1 as above, then for each plane `p` and column `n` with
`z_i = T[4p+i][n]`:

```
s02 = z0 + z2   d02 = z0 - z2
pp = z1*0.541196108 + z3*(-1.30656302)
qq = z1*1.30656302 + z3*0.541196108
w = [s02+qq, d02+pp, d02-pp, s02-qq]
```

### 8.2 Banded and four-colour 8-point butterfly

```
m8 = k5 - k3   p9 = k1 + k7   m2 = k1 - k7   p4 = k3 + k5
m7 = k2 - k6   p5 = k2 + k6   m6 = p9 - p4   p3 = p9 + p4   q4 = m8 + m2
r8 = q4*A + m8*(-B)    r9 = m2*C + q4*(-A)
p0 = k0 + k4   m10 = k0 - k4   e7 = R2*m7 - p5
f1 = m10 + e7   f7 = m10 - e7   f10 = p0 + p5   f0 = p0 - p5
g5 = R2*m6   g6 = r8 - p3   g5b = g5 - g6   h8 = (-r9) - g5b
i9 = h8 + f0   i0 = f0 - h8   j8 = f7 + g5b   j7 = f7 - g5b
l5 = f1 + g6   l1 = f1 - g6
o = [f10+p3, l5, j8, i9, i0, j7, l1, f10-p3]
```

Luma: `k[a] = coef[8a+b] * RS[a]` then the butterfly for each `b`,
`T[n][b] = o[n]`; then for each column `n`, `k[b] = T[n][b] * CS[b]` and
the butterfly gives the rows. Chroma (`coef[4a+b]`): `k[a] = coef * S8[a]`
and the butterfly for each `b` give `O[b][n]`; then per column:

```
a0 = T4[0]*O[0][n]  a2 = T4[2]*O[2][n]  a1 = T4[1]*O[1][n]  a3 = T4[3]*O[3][n]
s = a0 + a2   d = a0 - a2   t = a1 + a3   u = (a1 - a3) * 0.707106769   v5 = t + u
w = [s+v5, d+u, d-u, s-v5]
```

The scale vectors are the first entries of the scale records in
`tables.rs`: banded layout record 1, entries 0-7 (`RS = CS = S8`) and 0-3
(`T4`); four-colour layout record 3, entries 12-19 and 12-15.

### 8.3 Large layout: 12-point and 6-point kernels

Constants `K1 = 0.707106769`, `K2 = 0.866025388`, `K3 = 0.612372398`.

```
T12(p):
a17 = p1 + p7   b511 = p11 + p5   oa = a17 + p9   ob = b511 + p3
osum = oa + ob   odif = K1*(ob - oa)   o0s = osum + odif
e08 = p0 + p8   e08x2 = e08 + e08   e210 = p10 + p2   e26 = e210 + p6
ev0 = e08x2 + e26   s0 = o0s + ev0
d17 = p1 - p7   d511 = p5 - p11   q1 = (d17 + d511)*K3   q2 = K2*(p2 - p10)
q3 = q1 + q2   mb = b511*(-1.5)   ma = a17*(-1.5)   q4 = K1*(mb - ma)
m8 = (-1.5)*p8   m4 = (-1.5)*p4   q5 = m8 - m4   q6 = q4 + q5   q7 = q3 + q6
ev1 = e08x2 - e26   r1 = odif + ev1   m48 = m4 + m8   me = e210*(-1.5)
r2 = m48 - me   r3 = K2*(d511 - d17)   r4 = r2 - r3   r5 = ev1 - odif
r6 = ev0 - o0s   r7 = m48 + me   r8 = ma + mb   r9 = q5 - q4   r10 = q2 - q1
r11 = r9 - r10   r12 = q6 - q3   r13 = s0 + (r7 + r8)   r14 = r3 + r2   r15 = r10 + r9
o = [s0+q7, (q7+r1)+r4, r5+r4, r6+(r7-r8), (r6+(r7-r8))+r11, r5+r11,
     r1+r12, r13+r12, r13, r1+r14, (r14+r5)+r15, r15+r6]

T6(p):
e04 = p0 + p4   e04x2 = e04 + e04   o15 = p1 + p5   o135 = o15 + p3
s0 = e04x2 + o135   a = 1.5*(p4 - p2)   b = K2*(p1 - p5)
d0 = e04x2 - o135   d1 = d0 - a   f = o15*1.5   g = (p2 + p4)*1.5   c = f - g
o = [s0-(a-b), (b+d1)+c, d0+c, (s0-f)-g, ((s0-f)-g)-(b+a), d1-b]
```

12×12: for each `v`, `p[u] = coef[v+12u] * HS[u]`, `H[v] = T12(p)`; for each
column `x`, `q[v] = H[v][x] * VS[v]`, rows = `T12(q)`. 12×6: the same with
`coef[v+6u]`, `T6` and the 6-entry `VS`. The vectors are record 2 of the
scale tables: `HS` = entries 0-11 of record A (also C), `VS` = 0-11 of
record B for luma and 0-5 of record D for chroma.

### 8.4 Reduced scales

A picture can also be decoded at a half, quarter or eighth of its size
directly from the coefficients. Every block still has its DC and AC
symbols read, but only a low-frequency corner of the coefficients is kept
and a shorter transform turns it into a smaller block of samples. The
reduced scales are not deblocked, except the half scale of the large
layout. Output sizes per macroblock (luma; each chroma plane):

| layout | half | quarter | eighth |
|---|---|---|---|
| classic (16×8) | 8×4; 8×4 | 4×2; 4×2 | 2×1; 2×1 |
| banded, four-colour (16×8) | 8×4; 4×2 | 4×2; 2×1 | as quarter |
| large (24×12) | 16×8; 8×4 | 8×4; 4×2 | 4×2; 2×1 |

In the classic layout the chroma planes are therefore as large as the
luma plane at every reduced scale. The banded and four-colour layouts
have no eighth scale. A request for it decodes the quarter scale.

**Classic layout.** Luma blocks are decoded as at full scale.

- *Half.* With `D = coef[b] * 0.35355338` for `a = 0`, the 8×8 block
  becomes 4×4 by two passes of the folded 8-to-4 kernel

  ```
  e  = c2*0.32664075 + c6*(-0.13529903)
  o0 = c1*0.45306373 + c3*0.15909483 + c5*(-0.10630376) + c7*(-0.09011998)
  o1 = c1*0.18766513 + c3*(-0.38408887) + c5*0.25664 + c7*(-0.037328918)
  y  = [(c0+e)+o0, (c0-e)+o1, (c0-e)-o1, (c0+e)-o0]
  ```

  The first pass runs along `a` for each `b` with `c0 = D` and sums the
  odd terms as `((c1 + c3) + c5) + c7`. The second runs along `b` for
  each output column with `c0 = g0*0.35355338 + 2048.5` and sums them as
  `(c1 + c3) + (c5 + c7)`. The chroma pair is decoded and transformed
  exactly as at full scale.
- *Quarter.* With `K = 0.35355338` and odd constants
  `H1 = 0.32036445`, `H3 = 0.112497024`, `H5 = 0.07516811`,
  `H7 = 0.06372445`, pass 1 gives for each `b`
  `d = coef[b]*K`, `o = ((c1*H1 - c3*H3) + c5*H5) - c7*H7` and the two
  values `d + o`, `d - o`. Pass 2, per column with values `g`:
  `l0 = g0*K + g4*0`, `l1 = g1*H1 + g5*H5`, `l3 = g3*(-H3) + g7*(-H7)`.
  The top row is `((l0 + l1) + l3) + 2048.5`. The bottom row is the same
  with the signs of all four products in `l1` and `l3` flipped.
- *Half and quarter luma output.* The value is truncated, saturated to
  16 bits and limited to 4095. Negative values are kept.
- *Eighth.* One sample per luma block, `dc*0.125 + 2048.5` limited to
  0..4095 and truncated, where `dc` is the dequantised DC.
- *Chroma at quarter and eighth.* The two chroma blocks are decoded as
  separate 8×4 blocks (`SCAN_CHROMA_V1_SINGLE`, steps of section 5 in the
  order `4a+b`). At the eighth scale only the positions listed in
  `SCAN_CHROMA_V1_EIGHTH` are kept.
  - Quarter: pass 1 is the 8-to-4 kernel over `a` with `c0 = coef[b]*K`.
    Then per column `v0 = g0*0.5`, `v1 = g1*0.46193975`,
    `t = g3*0.19134171`, and the rows are `(v0 + v1) - t` and
    `t + (v0 - v1)`.
  - Eighth: `f = (c4*0.16018221 + c20*0.037584055) + (c12*(-0.16018222) - c28*0.031862225)`
    and `d = c0*0.17677669`. The two samples are `d + f` and `d - f`,
    rounded by adding `±0.49999997`, truncated and clamped to -2048..2047.
- *Noise.* Half and quarter consume 10 outputs per macroblock. The eighth
  scale consumes 6 and places no luma noise; its chroma noise comes from
  bytes 32-47. Chroma blocks of the quarter and eighth scales use
  `NOISE_CHROMA0_V1_REDUCED` and `NOISE_CHROMA1_V1_REDUCED`.

**Banded, four-colour and large layouts.** Each luma block keeps an
`n`×`n` corner and each chroma block an `na`×`nb` corner, stored compactly
as `coef[N*a + b]` with `N = n` or `nb`:

| | half | quarter | eighth |
|---|---|---|---|
| banded, four-colour | 4×4; 4×2 | 2×2; 2×1 | — |
| large | 8×8; 8×4 | 4×4; 4×2 | 2×2; 2×1 |

Symbols are read as in section 6.3 with the scans `SCAN_LUMA_V3` /
`SCAN_CHROMA_V3` (8×8, 8×4), `SCAN_LUMA_R4` / `SCAN_CHROMA_R4X2` (4×4,
4×2) or `SCAN_LUMA_R2` / `SCAN_CHROMA_R2X1` (2×2, 2×1). The stream
partitions are those of the layout. A block ends at end of block or when
a coefficient lands beyond the last kept position. In the four-colour and
large layouts a coefficient at the last kept position also ends it. Steps
are those of section 5 taken at the kept indices, `step[W*a + b]`.

The transform has two passes, along `a` with scale `SA` and along `b`
with `SB` applied to the first-pass results, like the full transform of
the banded layout. Each pass uses the kernel matching its length:

```
1: y0 = x0
2: y = [x0 + x1, x0 - x1]
4: s = x0 + x2   d = x0 - x2   t = (x1 - x3)*0.707106769   u = (x1 + x3) + t
   y = [s + u, d + t, d - t, s - u]
8: the butterfly of section 8.2
```

Luma uses records A and B and chroma records C and D, from record 1
(banded), 2 (large) or 3 (four-colour), starting at entry `12*k`. Here
`k` is 1, 2 or 3 for half, quarter and eighth, plus one for the
four-colour layout. Outputs are rounded and clamped as at full scale.

Noise per block size:

- *8×8 and 8×4 blocks* use the full-scale banded placement
  (`NOISE_LUMA_V3`, `NOISE_CHROMA*_V3`).
- *4×4 and 4×2 blocks* use `NOISE_LUMA_R4` and `NOISE_CHROMA*_R4`. Both
  sizes still consume 20 outputs per macroblock.
- *2×2 and 2×1 blocks* consume 12 outputs per macroblock. Both luma
  blocks take noise from bytes 0-31 (`NOISE_LUMA0_R2`, `NOISE_LUMA1_R2`)
  and the chroma blocks from bytes 64-79 (`NOISE_CHROMA*_R2`).

Side codes are read as at full scale. The half scale of the large layout
is deblocked as in section 9, treating its output as 16×8 macroblocks:
4-sample horizontal segments, vertical edges at `x = 8` and `x = 16`,
rows 0-3 and 4-7.

## 9. Deblocking

Only the luma plane is filtered. A horizontal edge between rows `p0`
(above) and `q0` (below), with `p1`/`q1` beyond, becomes (16-bit wrapping
arithmetic)

```
p0' = (p0*w1 + (q0 + p1)*w2) >> 4
q0' = (q0*w1 + (p0 + q1)*w2) >> 4
```

and a vertical edge between columns `x-1` and `x` the same with 32-bit
arithmetic, both using the old values. `(w1, w2)` is one of the four
header pairs selected by a 2-bit field of the macroblock's side code.

16×8 layouts, side byte `s` of the macroblock *below* / *right of* the
edge for horizontal edges and of the macroblock *containing* the edge for
vertical ones: horizontal edge on its top boundary, left 8 samples pair
`s >> 6`, right 8 samples `(s >> 2) & 3`; vertical edge at `x = 8` pair
`(s >> 4) & 3`, at `x = 16` (its right boundary) pair `s & 3`.

Large layout, two side bytes `s0, s1`: the top edge in four 6-sample
segments with pairs `s0 >> 6`, `(s0 >> 4) & 3`, `s1 >> 6`, `(s1 >> 4) & 3`;
vertical edges at `x = 12` with pair `(s0 >> 2) & 3` for rows 0-5 and
`s0 & 3` for rows 6-11, at `x = 24` likewise from `s1`. Without side codes
every pair is `(8, 4)`.

Order: after a tile is decoded, its interior horizontal edges (macroblock
rows 1..) are filtered for every macroblock, then the vertical edges of
macroblock rows 1..h-2 and columns 0..w-2 (skipped when the tile is two
macroblocks high or one wide). After all tiles: (1) horizontal edges on
tile-row boundaries across the picture; (2) vertical edges of the first
and last macroblock row of every tile row (the last only when the nominal
tile height exceeds one macroblock in the 16×8 layouts, or the tile row
has more than one macroblock row in the large layout), for all
macroblocks but the picture's last column; (3) for every tile column
boundary, the vertical edges of the last macroblock of the left column in
the interior macroblock rows of each tile row.

## 10. Reconstruction

### 10.1 Planes

The coded planes are a code plane `Y` (12 bits, full resolution) and two
half-resolution colour-difference planes. On a Bayer sensor
`Y = (R + 2G + B) / 4`, `C0 = (B - G) / 2` and `C1 = (R - G) / 2` in code
space, with `C0` and `C1` native at the blue and red sites. The `phase`
of a sensor gives those sites inside each 2×2 cell as `(row, col)`:

| phase | C0 site | C1 site | pattern |
|---|---|---|---|
| 0 | (1,0) | (0,1) | GRBG |
| 1 | (0,1) | (1,0) | GBRG |
| 2 | (1,1) | (0,0) | RGGB |
| 3 | (0,0) | (1,1) | four-colour sensors |

Four-colour sensors carry `Y = (R + G + B) / 3` and the differences are
reconstructed in linear light (§10.3).

### 10.2 Companding

Codes relate to 16-bit linear sensor values by a piecewise curve
(`CameraParams::decompand`): `k1*x + k0` below the threshold (96 on all
known sensors) and `q0 + (q2*x + q1)*x` from there; the curve passes
through the black level at the threshold. A colour difference `c` is
linearised as `sign(c) * 0.5 * (curve(threshold + 4|c|) - curve(threshold))`.

### 10.3 Chroma to full resolution

*Luma-guided* (classic layout, Bayer sensors; code domain). For a
difference plane with native site `(sr, sc)` the value at `(r, x)` is the
native sample when both parities match, otherwise a directional
interpolation between the two nearest native samples `cf`, `cs` along the
row (horizontal case), column (vertical case) or, at the fourth position,
the mean of the two diagonals. One step is, with `yf, y, ys` the luma at
the first sample, the target and the second sample:

```
med = max(min(yf, ys), min(max(yf, ys), y))
a = |med - yf|      b = |ys - yf|      n = 2a - b
t = round_half_even((2 (cs - cf) * n) as f32 * (1 / max(b, floor) as f32))
part = clamp(t + 2 (cf + cs), -32768, 32767)
```

(sums clamped to 16 bits before doubling) and the result is `(part + 2) >> 2`
for one direction or `(part_diag1 + part_diag2 + 4) >> 3`. `floor` is the
sensor's `chroma_floor`. Luma outside the picture is edge-replicated.

*Colour ratio* (banded layout; code domain). With the luma weight
`y' = max(Y - 96, floor)`, a missing value is
`y'(p) * Σ c_k / Σ y'_k` over the two nearest native sites along the row or
column, or the four diagonal sites; sites outside the plane count as zero.

*Colour ratio, linear* (large layout, four-colour sensors): the same rule
on `y' = max(curve(Y) - black, floor)` and linearised differences.

*Lattice* (four-colour layout). The difference sample `(i, j)` is centred
at `(2i + 1/2, 2j + 1/6)` of the luma grid. With `y'` as above, the luma
weight at a sample centre is the bilinear mix of its 2×2 cell with weights
`(1/2, 1/2)` vertically and `(5/6, 1/6)` horizontally; the full-resolution
difference at `(r, x)` is `y'(r, x) * bilinear(C) / bilinear(Y'site)`,
both interpolated at `((r - 1/2)/2, (x - 1/6)/2)` with clamped indices.

### 10.4 RGB

With `(a, b) = (1.5, -0.5)` for Bayer sensors and `(4/3, -2/3)` for
four-colour sensors:

```
R = Y + b C0 + a C1     G = Y + b C0 + b C1     B = Y + a C0 + b C1
```

clamped to `[0, 4095]` (codes) or `[0, 65535]` (linear). In the code
domain each channel is then passed through the companding curve and
clamped to `[0, clamp]`. Four-colour sensors, in the large and the
four-colour layouts alike, first apply a shadow stage to the linearised
differences: `d = Y - black`, `t = clamp(d*0.02, 0, 1)`,
`t = clamp(0.5 - 0.5*t, 0, 1)`, `C = C + t*(target*d - C)`, which fades
the colour of the darkest values towards the white the frame is developed
with. The targets are the colour differences per unit luma of the camera
RGB that the white-balance gains `(gR, gG, gB)` map to neutral, in single
precision: with `r = 1/gR`, `g = 1/gG`, `b = 1/gB` and
`s = (r + g) + b`, `target0 = 1.5*(b - g)/s` for `C0` and
`target1 = 1.5*(r - g)/s` for `C1`. Developing a frame with another white
balance therefore changes its reconstruction in the shadows.

The result is linear camera RGB on a 16-bit scale with black at the
sensor's black level; the picture is the `crop_size` rectangle at
`crop_origin` of the coded plane. Known sensors are tabulated in
`src/camera.rs`.

A sensor is identified by the 32-bit FNV-1a hash of the clip's
`camera_type` (offset basis `0x811c9dc5`, prime `0x01000193`, over the
bytes of the string), which may also match one of a sensor's aliases, and
by the clip's calibration variant: a big-endian `u32` in a `ctrn` atom
among the extensions of the video sample description (after the 78-byte
visual sample entry), 1 when absent. A sensor lists, for each analog gain
it records at, a companding curve `(k1, k0, q2, q1, q0, threshold, clamp)`
and a chroma floor; a frame uses the entry of its analog gain (the `agpf`
frame metadata, else the clip's `analog_gain`, else 1). The threshold is
96 for every sensor. The linear value of a zero colour difference is the
curve at its threshold, `q2*(t*t) + (q0 + q1*t)` in single precision, and
the black level is that value rounded to an integer. Four-colour sensors
are those of phase 3; their curves are used without the clamp.

### 10.5 Reduced scales

A frame decoded at a reduced scale (§8.4) is reconstructed from its
reduced planes; the crop rectangle scales with the luma plane (by 1/2,
1/4, 1/8, or 2/3, 1/3, 1/6 in the large layout).

- *Classic layout.* The colour differences have the luma size: every pixel
  converts `Y`, `C0`, `C1` of its own position (§10.4); nothing is
  interpolated.
- *Other layouts.* A reduced difference sample averages a block of native
  sites and no longer sits on one site of the cell, so the colour-ratio
  sensors use the lattice rule of §10.3 like the four-colour sensors, in
  the code domain for the colour-ratio method and in linear light for the
  linear colour-ratio and lattice methods.
- *Lattice centres.* A plane whose full-scale samples sit at offset `c`
  inside the 2×2 cell (the native site, 0 or 1 per axis, for two-colour
  sensors; `(1/2, 1/6)` for four-colour sensors) sits, at a scale that
  shrinks the luma plane by `f` (2, 4, 8; 3/2, 3, 6 in the large layout),
  at `c' = ((f - 1)/2 + c) / f` per axis. The bilinear weights of a pixel
  of parity `(pr, pc)` follow from `t = (pr - cy)/2`, `a1 = t - floor(t)`,
  `a0 = 1 - a1` (rows `i - 1 + pr` and `i + pr`) and the same for columns;
  the luma weight of a site is `(1-cy)(1-cx) y'(2i,2j) + (1-cy)cx
  y'(2i,2j+1) + cy(1-cx) y'(2i+1,2j) + cy cx y'(2i+1,2j+1)`.

### 10.6 Anamorphic desqueeze

Clips recorded with a 2× anamorphic lens (`anamorphic` metadata `2x`) are
squeezed vertically 2:1:

1. Full-resolution colour differences are computed as in §10.3 / §10.5 and
   rounded half to even to 16-bit integers; in linear light the luma is
   linearised and rounded to an unsigned 16-bit integer as well.
2. Each plane is filtered vertically: output row `r` of the crop takes
   source rows `y0 + 2r - 3 .. y0 + 2r + 4`, each clamped to the crop rows
   `[y0, y0 + height - 1]`, with the taps
   `-0.00886, -0.04194, 0.1165, 0.4343, 0.4343, 0.1165, -0.04194, -0.00886`,
   in single precision in exactly this order:
   `s = x0*-0.00886 - x1*0.04194; s += x2*0.1165; s += x3*0.4343;
   s += x4*0.4343; s += x5*0.1165; s -= x6*0.04194; s -= x7*0.00886`,
   then rounded half to even and clamped to the 16-bit range of the plane.
3. The filtered planes are converted per pixel (§10.4); the output has
   half the rows of the crop.

Because of the rounding in step 1 the interpolation must be computed in
single precision in the order below; any other order changes a few
samples by one code.

- *Colour ratio, full scale (code domain).* As in §10.3; the sums are
  exact in single precision.
- *Colour ratio, linear, full scale.* Luma `curve(Y)` with
  `k1*x + k0` / `q0 + (q2*x + q1)*x`. Differences linearised as
  `v = threshold + max(4c, 0 - 4c)`,
  `sign(c) * 0.5 * ((q2*(v*v) + (q0 + q1*v)) - zero)`. Two-site positions
  `(y'(p) * (c_a + c_b)) / (y'_a + y'_b)`; diagonal positions
  `(((c_TL + c_TR) + c_BL) + c_BR) * y'(p) / den` with
  `den = ((y'_TL + y'_BL) + y'_TR) + y'_BR` for `C0` and
  `((y'_TL + y'_TR) + y'_BL) + y'_BR` for `C1` (verified on phase-3
  sensors).
- *Lattice at a reduced scale.* Weights as in §10.5, computed in double
  precision and stored as single precision. Site luma
  `((y'(2i+1,2j)*s0 + s1*y'(2i+1,2j+1)) + y'(2i,2j+1)*s2) + y'(2i,2j)*s3`
  with `s = [cy(1-cx), cy cx, (1-cy)cx, (1-cy)(1-cx)]`. Per pixel
  `q = num / den`, value `y'(p) * q`, where `num` and `den` add the four
  weighted neighbours bottom-left (`a1 b0`), bottom-right (`a1 b1`),
  top-right (`a0 b1`), top-left (`a0 b0`). In linear light (differences
  linearised as above) the order is bottom-left, bottom-right, top-right,
  top-left for both sums. In the code domain the order depends on the
  plane and the pixel parity:

  | plane | parity (pr,pc) | den | num |
  |---|---|---|---|
  | C0 | (1,1) | BL BR TR TL | BL BR TR TL |
  | C0 | (1,0) | TL BL BR TR | BL BR TR TL |
  | C0 | (0,1) | TL BL BR TR | BR BL TR TL |
  | C0 | (0,0) | TR BL BR TL | BL BR TR TL |
  | C1 | (1,1) | BL BR TR TL | TL BL BR TR |
  | C1 | (1,0) | TL BL BR TR | TR BR BL TL |
  | C1 | (0,1) | TL TR BR BL | BR BL TR TL |
  | C1 | (0,0) | BR BL TR TL | BL BR TR TL |

  (each sum adds the terms left to right; neighbours outside the plane
  are clamped to its edge).

The luma-guided and four-colour lattice methods have not been seen on
anamorphic recordings and are not defined here.

## 11. Colour

White balance follows the two-illuminant camera model: the XYZ
chromaticity of the white point comes from the kelvin/tint pair through the
standard isotherm table (tint scaled by -1/3000 along the isotherm
normal), the camera's XYZ-to-camera matrix is the mired-weighted blend of
its two calibration matrices (kelvin clamped to the calibration range),
the camera neutral is `CM · XYZ(white)` and the gains are
`(nG/nR, 1, nG/nB) / min(...) * gain_floor`, applied about black:
`c' = (c - black) * g + black`.

The camera-to-output matrix is `whitefix(T · FM(K))` where `FM` is the
same blend of the two forward matrices, `T` maps XYZ to the output gamut
built from its xy primaries, and `whitefix` replaces the third column of
every row by `1 - (first + second)` so that a neutral maps to equal
values. Output values are `(c' - black) * linear_scale` with the sensor's
linear scale (`white` of 18% grey convention of the camera's log
encoding), i.e. `(c' - black) / 6305.6` for the URSA Mini Pro 4.6K.

The transfer functions are documented in `src/color.rs`.
