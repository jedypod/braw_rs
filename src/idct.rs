//! Inverse transforms (`docs/format.md` section 8).
//!
//! All arithmetic is IEEE binary32 with one rounding per operation and no
//! fused multiply-add, in exactly the order written: bit-exact output
//! depends on it. Coefficient blocks are
//! stored with the vertical frequency varying fastest: `coef[W*a + b]` where
//! `a` is the horizontal frequency (output column) and `b` the vertical
//! frequency (output row).

#![allow(clippy::excessive_precision)]

use crate::tables::{PRESCALE_CHROMA_V1, PRESCALE_LUMA_V1};

const R2: f32 = 1.41421354;
const A: f32 = 1.84775901;
const B: f32 = 2.61312604;
const C: f32 = 1.08239222;
const H: f32 = 0.707106769;
const Q0: f32 = -1.30656302;
const Q1: f32 = 0.541196108;
const Q2: f32 = 1.30656302;
const LEVEL_SHIFT: f32 = 2048.5;
const K2: f32 = 0.866025388;
const K3: f32 = 0.612372398;

/// Truncate toward zero and clamp to the unsigned 12-bit range.
#[inline]
fn luma_out(z: f32) -> u16 {
    ((z + LEVEL_SHIFT) as i32).clamp(0, 4095) as u16
}

/// Round half away from zero and clamp to `[lo, hi]`.
#[inline]
fn chroma_out(w: f32, lo: i32, hi: i32) -> i16 {
    let m = (w.abs() + 0.5) as i32;
    let t = if w.is_sign_negative() {
        m.wrapping_neg()
    } else {
        m
    };
    t.clamp(lo, hi) as i16
}

/// 8-point butterfly of stream versions 1-2 (unnormalised; the scale is in the prescale).
#[inline]
fn idct8_v1(x: [f32; 8]) -> [f32; 8] {
    let s35 = x[3] + x[5];
    let d53 = x[5] - x[3];
    let s17 = x[1] + x[7];
    let d17 = x[1] - x[7];
    let d26 = x[2] - x[6];
    let s26 = x[2] + x[6];
    let g = s17 - s35;
    let h = s35 + s17;
    let s04 = x[0] + x[4];
    let d04 = x[0] - x[4];
    let k = d53 + d17;
    let e1 = R2 * d26;
    let k1 = A * k;
    let b1 = B * d53;
    let b2 = k1 - b1;
    let g1 = R2 * g;
    let o1 = b2 - h;
    let e2 = e1 - s26;
    let d1 = C * d17;
    let d2 = k1 - d1;
    let o2 = g1 - o1;
    let t0 = d04 + e2;
    let t1 = d04 - e2;
    let u0 = s04 + s26;
    let u1 = s04 - s26;
    let o3 = d2 - o2;
    [
        u0 + h,
        t0 + o1,
        t1 + o2,
        u1 + o3,
        u1 - o3,
        t1 - o2,
        t0 - o1,
        u0 - h,
    ]
}

/// 8-point butterfly of stream versions 3-5.
#[inline]
fn idct8_v5(k: [f32; 8]) -> [f32; 8] {
    let c1 = -B;
    let c2 = A;
    let c3 = -A;
    let c4 = C;
    let m8 = k[5] - k[3];
    let p9 = k[1] + k[7];
    let m2 = k[1] - k[7];
    let p4 = k[3] + k[5];
    let m7 = k[2] - k[6];
    let p5 = k[2] + k[6];
    let m6 = p9 - p4;
    let p3 = p9 + p4;
    let q4 = m8 + m2;
    let r8 = q4 * c2 + m8 * c1;
    let r9 = m2 * c4 + q4 * c3;
    let p0 = k[0] + k[4];
    let m10 = k[0] - k[4];
    let e7 = R2 * m7 - p5;
    let f1 = m10 + e7;
    let f7 = m10 - e7;
    let f10 = p0 + p5;
    let f0 = p0 - p5;
    let g5 = R2 * m6;
    let g6 = r8 - p3;
    let g5b = g5 - g6;
    let h8 = (-r9) - g5b;
    let i9 = h8 + f0;
    let i0 = f0 - h8;
    let j8 = f7 + g5b;
    let j7 = f7 - g5b;
    let l5 = f1 + g6;
    let l1 = f1 - g6;
    [f10 + p3, l5, j8, i9, i0, j7, l1, f10 - p3]
}

/// 12-point kernel of codec mode 2.
#[inline]
fn idct12_1d(p: [f32; 12]) -> [f32; 12] {
    let a17 = p[1] + p[7];
    let b511 = p[11] + p[5];
    let oa = a17 + p[9];
    let ob = b511 + p[3];
    let osum = oa + ob;
    let odif = H * (ob - oa);
    let o0s = osum + odif;
    let e08 = p[0] + p[8];
    let e08x2 = e08 + e08;
    let e210 = p[10] + p[2];
    let e26 = e210 + p[6];
    let ev0 = e08x2 + e26;
    let s0 = o0s + ev0;
    let d17 = p[1] - p[7];
    let d511 = p[5] - p[11];
    let q1 = (d17 + d511) * K3;
    let q2 = K2 * (p[2] - p[10]);
    let q3 = q1 + q2;
    let mb = b511 * -1.5;
    let ma = a17 * -1.5;
    let q4 = H * (mb - ma);
    let m8 = -1.5 * p[8];
    let m4 = -1.5 * p[4];
    let q5 = m8 - m4;
    let q6 = q4 + q5;
    let q7 = q3 + q6;
    let ev1 = e08x2 - e26;
    let r1 = odif + ev1;
    let m48 = m4 + m8;
    let me = e210 * -1.5;
    let r2 = m48 - me;
    let r3 = K2 * (d511 - d17);
    let r4 = r2 - r3;
    let r5 = ev1 - odif;
    let r6 = ev0 - o0s;
    let r7 = m48 + me;
    let r8 = ma + mb;
    let r9 = q5 - q4;
    let r10 = q2 - q1;
    let r11 = r9 - r10;
    let r12 = q6 - q3;
    let r13 = s0 + (r7 + r8);
    let r14 = r3 + r2;
    let r15 = r10 + r9;
    let o3 = r6 + (r7 - r8);
    [
        s0 + q7,
        (q7 + r1) + r4,
        r5 + r4,
        o3,
        o3 + r11,
        r5 + r11,
        r1 + r12,
        r13 + r12,
        r13,
        r1 + r14,
        (r14 + r5) + r15,
        r15 + r6,
    ]
}

/// 6-point kernel of codec mode 2.
#[inline]
fn idct6_1d(p: [f32; 6]) -> [f32; 6] {
    let e04 = p[0] + p[4];
    let e04x2 = e04 + e04;
    let o15 = p[1] + p[5];
    let o135 = o15 + p[3];
    let s0 = e04x2 + o135;
    let a = 1.5 * (p[4] - p[2]);
    let b = K2 * (p[1] - p[5]);
    let d0 = e04x2 - o135;
    let d1 = d0 - a;
    let f = o15 * 1.5;
    let g = (p[2] + p[4]) * 1.5;
    let c = f - g;
    let o3 = (s0 - f) - g;
    [s0 - (a - b), (b + d1) + c, d0 + c, o3, o3 - (b + a), d1 - b]
}

/// Luma 8x8 transform of stream versions 1-2: `coef[8a+b]` to 8 rows of `dst`
/// (`stride` elements apart), values 0..4095.
pub fn luma8x8_v1(coef: &[i16; 64], dst: &mut [u16], stride: usize) {
    let mut t = [[0f32; 8]; 8]; // t[b][n]
    for b in 0..8 {
        let mut x = [0f32; 8];
        for a in 0..8 {
            x[a] = coef[8 * a + b] as f32 * PRESCALE_LUMA_V1[8 * a + b];
        }
        t[b] = idct8_v1(x);
    }
    for n in 0..8 {
        let mut x = [0f32; 8];
        for b in 0..8 {
            x[b] = t[b][n];
        }
        let z = idct8_v1(x);
        for r in 0..8 {
            dst[r * stride + n] = luma_out(z[r]);
        }
    }
}

/// Chroma transform of stream versions 1-2: one 64-coefficient block holding
/// two 8x4 planes (`b` 0..3 plane 0, 4..7 plane 1), values -2047..2047.
pub fn chroma8x4x2_v1(coef: &[i16; 64], dst0: &mut [i16], dst1: &mut [i16], stride: usize) {
    let mut t = [[0f32; 8]; 8];
    for b in 0..8 {
        let mut x = [0f32; 8];
        for a in 0..8 {
            x[a] = coef[8 * a + b] as f32 * PRESCALE_CHROMA_V1[a];
        }
        t[b] = idct8_v1(x);
    }
    for n in 0..8 {
        for p in 0..2 {
            let z0 = t[4 * p][n];
            let z1 = t[4 * p + 1][n];
            let z2 = t[4 * p + 2][n];
            let z3 = t[4 * p + 3][n];
            let s02 = z0 + z2;
            let d02 = z0 - z2;
            let pp = z1 * Q1 + z3 * Q0;
            let qq = z1 * Q2 + z3 * Q1;
            let w = [s02 + qq, d02 + pp, d02 - pp, s02 - qq];
            let dst: &mut [i16] = if p == 0 { &mut *dst0 } else { &mut *dst1 };
            for r in 0..4 {
                dst[r * stride + n] = chroma_out(w[r], -2047, 2047);
            }
        }
    }
}

/// Luma 8x8 transform of stream versions 3-5 with per-pass prescale vectors.
pub fn luma8x8_v5(coef: &[i16; 64], rs: &[f32; 8], cs: &[f32; 8], dst: &mut [u16], stride: usize) {
    let mut t = [[0f32; 8]; 8]; // t[n][b]
    for b in 0..8 {
        let mut k = [0f32; 8];
        for a in 0..8 {
            k[a] = coef[8 * a + b] as f32 * rs[a];
        }
        let o = idct8_v5(k);
        for n in 0..8 {
            t[n][b] = o[n];
        }
    }
    for n in 0..8 {
        let mut k = [0f32; 8];
        for b in 0..8 {
            k[b] = t[n][b] * cs[b];
        }
        let z = idct8_v5(k);
        for r in 0..8 {
            dst[r * stride + n] = luma_out(z[r]);
        }
    }
}

/// Chroma 8x4 transform of stream versions 3-5: `coef[4a+b]`, values -2048..2047.
pub fn chroma8x4_v5(
    coef: &[i16; 32],
    s8: &[f32; 8],
    t4: &[f32; 4],
    dst: &mut [i16],
    stride: usize,
) {
    let mut o = [[0f32; 8]; 4];
    for b in 0..4 {
        let mut k = [0f32; 8];
        for a in 0..8 {
            k[a] = coef[4 * a + b] as f32 * s8[a];
        }
        o[b] = idct8_v5(k);
    }
    for n in 0..8 {
        let a0 = t4[0] * o[0][n];
        let a2 = t4[2] * o[2][n];
        let a1 = t4[1] * o[1][n];
        let a3 = t4[3] * o[3][n];
        let s = a0 + a2;
        let d = a0 - a2;
        let t = a1 + a3;
        let u = (a1 - a3) * H;
        let v5 = t + u;
        let w = [s + v5, d + u, d - u, s - v5];
        for r in 0..4 {
            dst[r * stride + n] = chroma_out(w[r], -2048, 2047);
        }
    }
}

/// Luma 12x12 transform of codec mode 2: `coef[v + 12u]`.
pub fn luma12x12(
    coef: &[i16; 144],
    hs: &[f32; 12],
    vs: &[f32; 12],
    dst: &mut [u16],
    stride: usize,
) {
    let mut h = [[0f32; 12]; 12]; // h[v][x]
    for v in 0..12 {
        let mut p = [0f32; 12];
        for u in 0..12 {
            p[u] = coef[v + 12 * u] as f32 * hs[u];
        }
        h[v] = idct12_1d(p);
    }
    for x in 0..12 {
        let mut q = [0f32; 12];
        for v in 0..12 {
            q[v] = h[v][x] * vs[v];
        }
        let y = idct12_1d(q);
        for r in 0..12 {
            dst[r * stride + x] = luma_out(y[r]);
        }
    }
}

/// Chroma 12x6 transform of codec mode 2: `coef[v + 6u]`, values -2048..2047.
pub fn chroma12x6(coef: &[i16; 72], hs: &[f32; 12], vs: &[f32; 6], dst: &mut [i16], stride: usize) {
    let mut h = [[0f32; 12]; 6];
    for v in 0..6 {
        let mut p = [0f32; 12];
        for u in 0..12 {
            p[u] = coef[v + 6 * u] as f32 * hs[u];
        }
        h[v] = idct12_1d(p);
    }
    for x in 0..12 {
        let mut q = [0f32; 6];
        for v in 0..6 {
            q[v] = h[v][x] * vs[v];
        }
        let y = idct6_1d(q);
        for r in 0..6 {
            dst[r * stride + x] = chroma_out(y[r], -2048, 2047);
        }
    }
}

// ----------------------------------------------------------------------
// Reduced-resolution transforms (`docs/format.md` section 8.4).
//
// A reduced scale evaluates the inverse transform on the block averages of
// 2, 4 or 8 neighbouring samples instead of on the samples themselves. The
// averaged basis functions are folded into the constants below, so each
// pass is a short matrix product on the coefficients. As for the full
// transforms, bit-exact output depends on the operand order and rounding
// written here.
// ----------------------------------------------------------------------

/// Truncate toward zero like a packed float-to-integer conversion: values
/// outside the 32-bit range (and NaN) give `i32::MIN`.
#[inline]
fn cvtt(z: f32) -> i32 {
    if z.is_nan() || z >= 2147483648.0 || z <= -2147483904.0 {
        i32::MIN
    } else {
        z as i32
    }
}

/// Luma output of the half and quarter scales: truncated, saturated to 16
/// bits and limited to 4095. There is no lower limit; a negative value is
/// kept as its two's-complement 16-bit pattern.
#[inline]
fn luma_out_reduced(z: f32) -> u16 {
    cvtt(z).clamp(-32768, 32767).min(4095) as i16 as u16
}

// Averaged 8-point basis: constant `a` is for horizontal frequency `a`.
pub(crate) const H4_0: f32 = 0.35355338;
pub(crate) const H4_1: [f32; 8] = [
    0.0,
    0.45306373,
    0.32664075,
    0.15909483,
    0.0,
    -0.10630376,
    -0.13529903,
    -0.09011998,
];
pub(crate) const H4_2: [f32; 8] = [
    0.0,
    0.18766513,
    0.0,
    -0.38408887,
    0.0,
    0.25664,
    0.0,
    -0.037328918,
];

/// 8 coefficients to 4 outputs (pairwise averages of the 8-point inverse).
/// The first pass sums the odd terms one after another, the second pass
/// sums them in two pairs.
#[inline]
fn fold8to4(c: [f32; 8], second: bool) -> [f32; 4] {
    let e = c[2] * H4_1[2] + c[6] * H4_1[6];
    let (o0, o1) = if second {
        (
            (c[1] * H4_1[1] + c[3] * H4_1[3]) + (c[5] * H4_1[5] + c[7] * H4_1[7]),
            (c[1] * H4_2[1] + c[3] * H4_2[3]) + (c[5] * H4_2[5] + c[7] * H4_2[7]),
        )
    } else {
        (
            ((c[1] * H4_1[1] + c[3] * H4_1[3]) + c[5] * H4_1[5]) + c[7] * H4_1[7],
            ((c[1] * H4_2[1] + c[3] * H4_2[3]) + c[5] * H4_2[5]) + c[7] * H4_2[7],
        )
    };
    let d = c[0];
    let dp = d + e;
    let dm = d - e;
    [dp + o0, dm + o1, dm - o1, dp - o0]
}

/// Luma 8x8 block of versions 1-2 to its 4x4 half-scale output.
pub fn luma8x8_to4x4_v1(coef: &[i16; 64], dst: &mut [u16], stride: usize) {
    let mut h = [[0f32; 8]; 4]; // h[n][b]
    for b in 0..8 {
        let mut c = [0f32; 8];
        for (a, v) in c.iter_mut().enumerate() {
            *v = coef[8 * a + b] as f32;
        }
        c[0] *= H4_0;
        let o = fold8to4(c, false);
        for n in 0..4 {
            h[n][b] = o[n];
        }
    }
    for (n, g) in h.iter().enumerate() {
        let mut c = *g;
        c[0] = c[0] * H4_0 + LEVEL_SHIFT;
        let rows = fold8to4(c, true);
        for (m, z) in rows.iter().enumerate() {
            dst[m * stride + n] = luma_out_reduced(*z);
        }
    }
}

// Averaged-by-four 8-point basis (odd frequencies only).
pub(crate) const H2_1: f32 = 0.32036445;
pub(crate) const H2_3: f32 = 0.112497024;
pub(crate) const H2_5: f32 = 0.07516811;
pub(crate) const H2_7: f32 = 0.06372445;

/// Luma 8x8 block of versions 1-2 to its 2x2 quarter-scale output.
pub fn luma8x8_to2x2_v1(coef: &[i16; 64], dst: &mut [u16], stride: usize) {
    let mut h = [[0f32; 8]; 2]; // h[n][b]
    for b in 0..8 {
        let c = |a: usize| coef[8 * a + b] as f32;
        let d = c(0) * H4_0;
        let o = ((c(1) * H2_1 - c(3) * H2_3) + c(5) * H2_5) - c(7) * H2_7;
        h[0][b] = d + o;
        h[1][b] = d - o;
    }
    for (n, g) in h.iter().enumerate() {
        let l0 = g[0] * H4_0 + g[4] * 0.0;
        let l1 = g[1] * H2_1 + g[5] * H2_5;
        let l3 = g[3] * -H2_3 + g[7] * -H2_7;
        let l1n = g[1] * -H2_1 + g[5] * -H2_5;
        let l3n = g[3] * H2_3 + g[7] * H2_7;
        dst[n] = luma_out_reduced(((l0 + l1) + l3) + LEVEL_SHIFT);
        dst[stride + n] = luma_out_reduced(((l0 + l1n) + l3n) + LEVEL_SHIFT);
    }
}

/// Luma 8x8 block of versions 1-2 to its single eighth-scale sample: only
/// the dequantised DC `dc` contributes.
pub fn luma8x8_to1x1_v1(dc: i16) -> u16 {
    let z = dc as f32 * 0.125 + LEVEL_SHIFT;
    let z = if z < 0.0 { 0.0 } else { z.min(4095.0) };
    z as i32 as u16
}

// Second pass of the quarter-scale chroma: the 4-point basis averaged
// over pairs, frequencies 0, 1 and 3 (frequency 2 averages to zero).
pub(crate) const C4_0: f32 = 0.5;
pub(crate) const C4_1: f32 = 0.46193975;
pub(crate) const C4_3: f32 = 0.19134171;

/// Chroma 8x4 block of versions 1-2 (`coef[4a+b]`, one plane) to its 4x2
/// quarter-scale output, values -2048..2047.
pub fn chroma8x4_to4x2_v1(coef: &[i16; 32], dst: &mut [i16], stride: usize) {
    let mut h = [[0f32; 4]; 4]; // h[n][b]
    for b in 0..4 {
        let mut c = [0f32; 8];
        for (a, v) in c.iter_mut().enumerate() {
            *v = coef[4 * a + b] as f32;
        }
        c[0] *= H4_0;
        let o = fold8to4(c, false);
        for n in 0..4 {
            h[n][b] = o[n];
        }
    }
    for (n, g) in h.iter().enumerate() {
        let v0 = g[0] * C4_0;
        let v1 = g[1] * C4_1;
        let s = v0 + v1;
        let d = v0 - v1;
        let t = g[3] * C4_3;
        dst[n] = chroma_out(s - t, -2048, 2047);
        dst[stride + n] = chroma_out(t + d, -2048, 2047);
    }
}

/// The rounding bias of the eighth-scale chroma output, just under one
/// half.
pub(crate) const EIGHTH_ROUND: f32 = 0.49999997;

// The eighth-scale chroma: weights of the coefficients at positions 0, 4,
// 12, 20 and 28 of an 8x4 block.
pub(crate) const E8_0: f32 = 0.17677669;
pub(crate) const E8_4: f32 = 0.16018221;
pub(crate) const E8_12: f32 = -0.16018222;
pub(crate) const E8_20: f32 = 0.037584055;
pub(crate) const E8_28: f32 = 0.031862225;

/// Round half away from zero with a bias just under one half, truncate and
/// clamp to -2048..2047 (the eighth-scale chroma output).
#[inline]
fn chroma_out_eighth(x: f32) -> i16 {
    let t = (x + EIGHTH_ROUND.copysign(x)).trunc();
    let t = if t < -2048.0 { -2048.0 } else { t.min(2047.0) };
    t as i32 as i16
}

/// Chroma 8x4 block of versions 1-2 (`coef[4a+b]`, one plane) to its two
/// eighth-scale samples `dst[0..2]`.
pub fn chroma8x4_to1x2_v1(coef: &[i16; 32], dst: &mut [i16]) {
    let c = |i: usize| coef[i] as f32;
    let f = (c(4) * E8_4 + c(20) * E8_20) + (c(12) * E8_12 - c(28) * E8_28);
    let d = c(0) * E8_0;
    dst[0] = chroma_out_eighth(d + f);
    dst[1] = chroma_out_eighth(d - f);
}

/// One-dimensional kernel of the reduced transforms of the banded,
/// four-colour and large layouts: 1, 2, 4 or 8 points. Inputs are already
/// scaled; the 8-point kernel is the one of the full 8x8 transform.
#[inline]
fn reduced_kernel(x: &[f32], out: &mut [f32]) {
    match x.len() {
        1 => out[0] = x[0],
        2 => {
            out[0] = x[0] + x[1];
            out[1] = x[0] - x[1];
        }
        4 => {
            let s = x[0] + x[2];
            let d = x[0] - x[2];
            let t = (x[1] - x[3]) * H;
            let u = (x[1] + x[3]) + t;
            out[0] = s + u;
            out[1] = d + t;
            out[2] = d - t;
            out[3] = s - u;
        }
        8 => out.copy_from_slice(&idct8_v5(x.try_into().unwrap())),
        _ => unreachable!(),
    }
}

/// Separable reduced transform of a `na` x `nb` coefficient block
/// (`coef[nb*a + b]`, `a` horizontal): the first pass runs along `a` with
/// scales `sa`, the second along `b` with scales `sb` applied to the first
/// pass results. Returns the samples row-major, `nb` rows of `na`.
fn reduced_2d(coef: &[i16], na: usize, nb: usize, sa: &[f32], sb: &[f32], out: &mut [f32]) {
    let mut t = [[0f32; 8]; 8]; // t[n][b]
    let mut k = [0f32; 8];
    let mut o = [0f32; 8];
    for b in 0..nb {
        for a in 0..na {
            k[a] = coef[nb * a + b] as f32 * sa[a];
        }
        reduced_kernel(&k[..na], &mut o[..na]);
        for n in 0..na {
            t[n][b] = o[n];
        }
    }
    for n in 0..na {
        for b in 0..nb {
            k[b] = t[n][b] * sb[b];
        }
        reduced_kernel(&k[..nb], &mut o[..nb]);
        for r in 0..nb {
            out[r * na + n] = o[r];
        }
    }
}

/// Reduced luma transform: an `n` x `n` block to `n` x `n` samples of `dst`.
pub fn luma_reduced(
    coef: &[i16],
    n: usize,
    sa: &[f32],
    sb: &[f32],
    dst: &mut [u16],
    stride: usize,
) {
    let mut z = [0f32; 64];
    reduced_2d(coef, n, n, sa, sb, &mut z);
    for r in 0..n {
        for c in 0..n {
            dst[r * stride + c] = luma_out(z[r * n + c]);
        }
    }
}

/// Reduced chroma transform: `na` x `nb` coefficients to `nb` rows of `na`
/// samples, values -2048..2047.
pub fn chroma_reduced(
    coef: &[i16],
    na: usize,
    nb: usize,
    sa: &[f32],
    sb: &[f32],
    dst: &mut [i16],
    stride: usize,
) {
    let mut z = [0f32; 64];
    reduced_2d(coef, na, nb, sa, sb, &mut z);
    for r in 0..nb {
        for c in 0..na {
            dst[r * stride + c] = chroma_out(z[r * na + c], -2048, 2047);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_blocks_are_flat() {
        let mut coef = [0i16; 64];
        coef[0] = 800;
        let mut dst = [0u16; 64];
        luma8x8_v1(&coef, &mut dst, 8);
        // DC gain of the v1 transform: 800 * 0.125 * 1 * 1 = 100 above the level shift
        assert!(dst.iter().all(|&v| v == 2148), "{dst:?}");
        let rs = [0.353553385f32; 8];
        let mut dst5 = [0u16; 64];
        luma8x8_v5(&coef, &rs, &rs, &mut dst5, 8);
        assert!(dst5.iter().all(|&v| v == 2148), "{dst5:?}");
        let mut c = [0i16; 144];
        c[0] = 1200;
        let hs = [0.144337565f32; 12];
        let mut d12 = [0u16; 144];
        luma12x12(&c, &hs, &hs, &mut d12, 12);
        assert!(d12.iter().all(|&v| v == 2148), "{:?}", &d12[..12]);
    }

    #[test]
    fn chroma_rounding_is_half_away() {
        assert_eq!(chroma_out(0.5, -2048, 2047), 1);
        assert_eq!(chroma_out(-0.5, -2048, 2047), -1);
        assert_eq!(chroma_out(-0.0, -2048, 2047), 0);
        assert_eq!(chroma_out(-9000.0, -2047, 2047), -2047);
    }
}
