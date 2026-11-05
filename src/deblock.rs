//! Deblocking of the luma plane (`docs/format.md` section 9).
//!
//! Block edges are smoothed with a three-tap filter whose weights are chosen
//! per macroblock by side codes. Edges inside a tile are filtered after the
//! tile is decoded; edges on tile boundaries are filtered once the whole
//! picture is decoded.

use crate::header::{FrameHeader, Mode};

/// Weight pairs `(w1, w2)` indexed by a two-bit side-code field.
pub type Weights = [(u8, u8); 4];

/// Weights used when a picture carries no side codes.
pub const FIXED_WEIGHTS: Weights = [(8, 4); 4];

/// Filter the horizontal edge between rows `p0` (above) and `q0` (below) for
/// `n` samples, with `p1`/`q1` the rows beyond. 16-bit wrapping arithmetic.
#[inline]
fn hedge(p1: &[u16], p0: &mut [u16], q0: &mut [u16], q1: &[u16], w: (u8, u8), n: usize) {
    let (w1, w2) = (w.0 as u16, w.1 as u16);
    for i in 0..n {
        let a = p0[i];
        let b = q0[i];
        p0[i] = a
            .wrapping_mul(w1)
            .wrapping_add(b.wrapping_add(p1[i]).wrapping_mul(w2))
            >> 4;
        q0[i] = b
            .wrapping_mul(w1)
            .wrapping_add(a.wrapping_add(q1[i]).wrapping_mul(w2))
            >> 4;
    }
}

/// Filter the vertical edge between columns `x-1` and `x` of one row.
/// 32-bit arithmetic.
#[inline]
fn vedge(row: &mut [u16], x: usize, w: (u8, u8)) {
    let (w1, w2) = (w.0 as u32, w.1 as u32);
    let p0 = row[x - 1] as u32;
    let q0 = row[x] as u32;
    row[x - 1] = ((p0 * w1 + (row[x - 2] as u32 + q0) * w2) >> 4) as u16;
    row[x] = ((q0 * w1 + (row[x + 1] as u32 + p0) * w2) >> 4) as u16;
}

/// Horizontal-edge weights of one macroblock: left half, right half.
#[inline]
fn h_weights(side: u8, w: &Weights) -> ((u8, u8), (u8, u8)) {
    (w[(side >> 6) as usize], w[((side >> 2) & 3) as usize])
}

/// Vertical-edge weights of one macroblock: inner edge (x = 8), right edge (x = 16).
#[inline]
fn v_weights(side: u8, w: &Weights) -> ((u8, u8), (u8, u8)) {
    (w[((side >> 4) & 3) as usize], w[(side & 3) as usize])
}

/// The luma plane with its geometry, as needed by the filters.
pub struct Plane<'a> {
    /// Samples, row-major.
    pub y: &'a mut [u16],
    /// Row stride in samples.
    pub stride: usize,
}

impl Plane<'_> {
    fn rows_mut(&mut self, r0: usize, r1: usize) -> (&mut [u16], &mut [u16]) {
        let (a, b) = self.y.split_at_mut(r1 * self.stride);
        (
            &mut a[r0 * self.stride..(r0 + 1) * self.stride],
            &mut b[..self.stride],
        )
    }

    /// Horizontal edge above row `y` for `n` samples starting at column `x`.
    fn hedge_at(&mut self, y: usize, x: usize, n: usize, w: (u8, u8)) {
        let s = self.stride;
        let p1: Vec<u16> = self.y[(y - 2) * s + x..(y - 2) * s + x + n].to_vec();
        let q1: Vec<u16> = self.y[(y + 1) * s + x..(y + 1) * s + x + n].to_vec();
        let (p0, q0) = self.rows_mut(y - 1, y);
        hedge(&p1, &mut p0[x..x + n], &mut q0[x..x + n], &q1, w, n);
    }

    fn vedge_at(&mut self, y: usize, x: usize, w: (u8, u8)) {
        let s = self.stride;
        vedge(&mut self.y[y * s..(y + 1) * s], x, w);
    }
}

/// Side codes of the picture with their geometry.
pub struct SideCodes<'a> {
    /// Side bytes, `bytes_per_mb` per macroblock, row-major over macroblocks.
    pub data: &'a [u8],
    /// Macroblocks per row.
    pub mbs_x: usize,
    /// Bytes per macroblock (1 or 2).
    pub bytes_per_mb: usize,
}

impl SideCodes<'_> {
    #[inline]
    fn at(&self, mbx: usize, mby: usize) -> &[u8] {
        let i = (mby * self.mbs_x + mbx) * self.bytes_per_mb;
        &self.data[i..i + self.bytes_per_mb]
    }
}

/// Deblock the interior of one 16x8-macroblock tile whose top-left
/// macroblock is `(mbx0, mby0)` and which is `mbw` x `mbh` macroblocks.
pub fn tile_16x8(
    p: &mut Plane<'_>,
    side: &SideCodes<'_>,
    w: &Weights,
    mbx0: usize,
    mby0: usize,
    mbw: usize,
    mbh: usize,
) {
    if mbh < 2 || mbw == 0 {
        return;
    }
    for r in 1..mbh {
        let y = (mby0 + r) * 8;
        for m in 0..mbw {
            let (wl, wr) = h_weights(side.at(mbx0 + m, mby0 + r)[0], w);
            let x = (mbx0 + m) * 16;
            p.hedge_at(y, x, 8, wl);
            p.hedge_at(y, x + 8, 8, wr);
        }
    }
    if mbh == 2 || mbw == 1 {
        return;
    }
    for r in 1..mbh - 1 {
        for m in 0..mbw - 1 {
            let (wi, we) = v_weights(side.at(mbx0 + m, mby0 + r)[0], w);
            let x = (mbx0 + m) * 16;
            for yy in 0..8 {
                let y = (mby0 + r) * 8 + yy;
                p.vedge_at(y, x + 8, wi);
                p.vedge_at(y, x + 16, we);
            }
        }
    }
}

/// Deblock the tile boundaries of a 16x8-macroblock picture.
pub fn frame_16x8(p: &mut Plane<'_>, side: &SideCodes<'_>, w: &Weights, h: &FrameHeader) {
    let mbx = h.mbs_x() as usize;
    let trows = h.tile_rows as usize;
    let mbr: Vec<usize> = (0..trows)
        .map(|t| h.tile_row_height(t as u32) as usize / 8)
        .collect();
    let th_mbs = h.tile_height as usize / 8;
    // horizontal edges at tile-row boundaries
    for t in 1..trows {
        let y = t * h.tile_height as usize;
        for m in 0..mbx {
            let (wl, wr) = h_weights(side.at(m, y / 8)[0], w);
            p.hedge_at(y, m * 16, 8, wl);
            p.hedge_at(y, m * 16 + 8, 8, wr);
        }
    }
    // vertical edges in the first and last macroblock row of every tile row
    let mut r0 = 0;
    for &rows in &mbr {
        let reps = if th_mbs > 1 { 2 } else { 1 };
        for k in 0..reps {
            let r = r0 + if k == 1 { rows - 1 } else { 0 };
            for m in 0..mbx.saturating_sub(1) {
                let (wi, we) = v_weights(side.at(m, r)[0], w);
                for yy in 0..8 {
                    p.vedge_at(r * 8 + yy, m * 16 + 8, wi);
                    p.vedge_at(r * 8 + yy, m * 16 + 16, we);
                }
            }
        }
        r0 += rows;
    }
    // the last macroblock of every tile column but the last, interior rows
    let mut cmb = 0usize;
    for c in 0..h.tile_cols as usize - 1 {
        cmb += h.tile_widths[c] as usize / 16;
        let m = cmb - 1;
        let mut r0 = 0;
        for &rows in &mbr {
            if rows > 2 {
                for rr in 1..rows - 1 {
                    let r = r0 + rr;
                    let (wi, we) = v_weights(side.at(m, r)[0], w);
                    for yy in 0..8 {
                        p.vedge_at(r * 8 + yy, m * 16 + 8, wi);
                        p.vedge_at(r * 8 + yy, m * 16 + 16, we);
                    }
                }
            }
            r0 += rows;
        }
    }
}

/// Horizontal-edge weights of a large-layout macroblock: four segments,
/// each a quarter of the macroblock wide.
#[inline]
fn h_weights_24(sb: &[u8], w: &Weights) -> [(u8, u8); 4] {
    [
        w[(sb[0] >> 6) as usize],
        w[((sb[0] >> 4) & 3) as usize],
        w[(sb[1] >> 6) as usize],
        w[((sb[1] >> 4) & 3) as usize],
    ]
}

/// Vertical-edge weights of a large-layout macroblock: `[inner top, inner bottom, right top, right bottom]`.
#[inline]
fn v_weights_24(sb: &[u8], w: &Weights) -> [(u8, u8); 4] {
    [
        w[((sb[0] >> 2) & 3) as usize],
        w[(sb[0] & 3) as usize],
        w[((sb[1] >> 2) & 3) as usize],
        w[(sb[1] & 3) as usize],
    ]
}

/// Vertical edges of one large-layout macroblock `px` samples wide and
/// `px / 2` high: the inner edge and the right edge, upper and lower half.
fn vedges_large(p: &mut Plane<'_>, e: &[(u8, u8); 4], px: usize, mbx: usize, mby: usize) {
    let ph = px / 2;
    for yy in 0..ph {
        let y = mby * ph + yy;
        let half = (yy >= ph / 2) as usize;
        p.vedge_at(y, mbx * px + px / 2, e[half]);
        p.vedge_at(y, mbx * px + px, e[2 + half]);
    }
}

fn hedges_large(
    p: &mut Plane<'_>,
    side: &SideCodes<'_>,
    w: &Weights,
    px: usize,
    mbx: usize,
    mby: usize,
) {
    let e = h_weights_24(side.at(mbx, mby), w);
    let seg = px / 4;
    for (k, we) in e.iter().enumerate() {
        p.hedge_at(mby * px / 2, mbx * px + seg * k, seg, *we);
    }
}

/// Deblock the interior of one tile of the large layout, whose macroblocks
/// are `px` samples wide (24 at full scale, 16 at half scale) and `px / 2` high.
#[allow(clippy::too_many_arguments)]
pub fn tile_large(
    p: &mut Plane<'_>,
    side: &SideCodes<'_>,
    w: &Weights,
    px: usize,
    mbx0: usize,
    mby0: usize,
    mbw: usize,
    mbh: usize,
) {
    if mbh < 2 || mbw == 0 {
        return;
    }
    for r in 1..mbh {
        for m in 0..mbw {
            hedges_large(p, side, w, px, mbx0 + m, mby0 + r);
        }
    }
    if mbh == 2 || mbw == 1 {
        return;
    }
    for r in 1..mbh - 1 {
        for m in 0..mbw - 1 {
            let e = v_weights_24(side.at(mbx0 + m, mby0 + r), w);
            vedges_large(p, &e, px, mbx0 + m, mby0 + r);
        }
    }
}

/// Deblock the tile boundaries of a large-layout picture whose macroblocks
/// are `px` samples wide.
pub fn frame_large(
    p: &mut Plane<'_>,
    side: &SideCodes<'_>,
    w: &Weights,
    h: &FrameHeader,
    px: usize,
) {
    let mbx = h.mbs_x() as usize;
    let trows = h.tile_rows as usize;
    let mbr: Vec<usize> = (0..trows)
        .map(|t| h.tile_row_height(t as u32) as usize / 12)
        .collect();
    let mut r0 = 0;
    for &rows in &mbr[..trows - 1] {
        r0 += rows;
        for m in 0..mbx {
            hedges_large(p, side, w, px, m, r0);
        }
    }
    let mut r0 = 0;
    for &rows in &mbr {
        let reps = if rows > 1 { 2 } else { 1 };
        for k in 0..reps {
            let r = r0 + if k == 1 { rows - 1 } else { 0 };
            for m in 0..mbx.saturating_sub(1) {
                let e = v_weights_24(side.at(m, r), w);
                vedges_large(p, &e, px, m, r);
            }
        }
        r0 += rows;
    }
    let mut cmb = 0usize;
    for c in 0..h.tile_cols as usize - 1 {
        cmb += h.tile_widths[c] as usize / 24;
        let m = cmb - 1;
        let mut r0 = 0;
        for &rows in &mbr {
            for rr in 1..rows.saturating_sub(1) {
                let r = r0 + rr;
                let e = v_weights_24(side.at(m, r), w);
                vedges_large(p, &e, px, m, r);
            }
            r0 += rows;
        }
    }
}

/// Deblock all tile boundaries of a decoded picture.
pub fn frame(p: &mut Plane<'_>, side: &SideCodes<'_>, w: &Weights, h: &FrameHeader) {
    if h.mode == Mode::Large {
        frame_large(p, side, w, h, 24);
    } else {
        frame_16x8(p, side, w, h);
    }
}
