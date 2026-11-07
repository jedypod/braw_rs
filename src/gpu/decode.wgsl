// Inverse transforms and deblocking of a picture on the GPU, at any decode
// scale, operation for operation the host's (src/idct.rs, src/tile.rs and
// src/deblock.rs).
//
// The transform pass runs one invocation per coefficient block and writes
// the block's samples; every block's output starts at an even column and
// is an even number of samples wide, so each invocation writes whole
// 32-bit words of the two-per-word planes. (The one exception, the
// one-sample luma blocks of the classic layout's eighth scale, are
// transformed in pairs.) Every product is rounded before it is added
// (`m`), as on the host, which uses no fused multiply-adds.
//
// The deblocking passes, at the full scale and the half scale of the large
// layout, run one invocation per macroblock, one pass per
// step of the host's order: the edges inside the tiles (horizontal, then
// vertical), then the tile boundaries (horizontal edges, vertical edges in
// the first and in the last macroblock row of every tile row, vertical
// edges of the last macroblock column of every tile column). Within a
// step no two edges touch the same sample or the same word, so the
// result does not depend on the order of the invocations and equals the
// host's sequential filter.
//
// PRESCALE_LUMA, PRESCALE_CHROMA and the constants of the classic layout's
// reduced transforms (H4_*, H2_*, C4_*, E8_*, EIGHTH_ROUND) are inserted
// by the host.

struct Params {
    // 0 classic, 1 banded, 2 four-colour, 3 large.
    mode: u32,
    mbs_x: u32,
    mbs_y: u32,
    // Coefficient values per macroblock.
    mb_values: u32,
    luma_w: u32,
    chroma_w: u32,
    tile_cols: u32,
    tile_rows: u32,
    // Nominal macroblock rows per tile row (the last may have fewer).
    mb_rows: u32,
    // Deblocking step of this block of parameters, 0..5.
    step: u32,
    // Invocations of the transform pass per macroblock.
    blocks: u32,
    // Decode scale: 0 full, 1 half, 2 quarter, 3 eighth.
    scale: u32,
    // Deblocking weights (w1, w2) by two-bit side code.
    weights: vec4<u32>,
    weights2: vec4<u32>,
    // First macroblock column of every tile column, and the macroblock
    // count after the last.
    col_mb: array<vec4<u32>, 8>,
    // Transform scales, of the reduced transform at a reduced scale.
    luma_h: array<vec4<f32>, 3>,
    luma_v: array<vec4<f32>, 3>,
    chroma_h: array<vec4<f32>, 3>,
    chroma_v: array<vec4<f32>, 2>,
    // Macroblock size at the decode scale: luma width and height, chroma
    // width and height.
    mb: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Coefficients, two signed 16-bit values per word.
@group(0) @binding(1) var<storage, read_write> coefs: array<u32>;
// One bit per macroblock: decoded; then a word of 0 for `opaque_zero`.
@group(0) @binding(2) var<storage, read_write> decoded: array<u32>;
// Side codes, four bytes per word.
@group(0) @binding(3) var<storage, read_write> side: array<u32>;
// Output planes, two samples per word.
@group(0) @binding(4) var<storage, read_write> luma: array<u32>;
@group(0) @binding(5) var<storage, read_write> chroma0: array<u32>;
@group(0) @binding(6) var<storage, read_write> chroma1: array<u32>;

// The arithmetic helpers (arith.wgsl) read their opaque zero here: the
// last word of the flags, which the host leaves 0.
fn opaque_zero() -> u32 {
    return decoded[arrayLength(&decoded) - 1u];
}

// `x`, opaque: every intermediate value of the transforms goes through
// this, because a compiler was seen simplifying across operations (such as
// `(x + y) - y` to `x`), which changes the rounding.
fn o(x: f32) -> f32 {
    return rounded(x);
}

// A product rounded on its own.
fn m(a: f32, b: f32) -> f32 {
    return rounded(a * b);
}

fn coef(i: u32) -> f32 {
    let w = coefs[i >> 1u];
    if (i & 1u) == 0u {
        return f32(bitcast<i32>(w << 16u) >> 16u);
    }
    return f32(bitcast<i32>(w) >> 16u);
}

fn sv(v: array<vec4<f32>, 3>, i: u32) -> f32 {
    return v[i / 4u][i % 4u];
}

// --- 1-D kernels -------------------------------------------------------------

const R2: f32 = 1.41421354f;
const KA: f32 = 1.84775901f;
const KB: f32 = 2.61312604f;
const KC: f32 = 1.08239222f;
const KH: f32 = 0.707106769f;
const Q0: f32 = -1.30656302f;
const Q1: f32 = 0.541196108f;
const Q2: f32 = 1.30656302f;
const LEVEL_SHIFT: f32 = 2048.5f;
const K2: f32 = 0.866025388f;
const K3: f32 = 0.612372398f;

fn idct8_v1(x: array<f32, 8>) -> array<f32, 8> {
    let s35 = o(x[3] + x[5]);
    let d53 = o(x[5] - x[3]);
    let s17 = o(x[1] + x[7]);
    let d17 = o(x[1] - x[7]);
    let d26 = o(x[2] - x[6]);
    let s26 = o(x[2] + x[6]);
    let g = o(s17 - s35);
    let h = o(s35 + s17);
    let s04 = o(x[0] + x[4]);
    let d04 = o(x[0] - x[4]);
    let k = o(d53 + d17);
    let e1 = m(R2, d26);
    let k1 = m(KA, k);
    let b1 = m(KB, d53);
    let b2 = o(k1 - b1);
    let g1 = m(R2, g);
    let o1 = o(b2 - h);
    let e2 = o(e1 - s26);
    let d1 = m(KC, d17);
    let d2 = o(k1 - d1);
    let o2 = o(g1 - o1);
    let t0 = o(d04 + e2);
    let t1 = o(d04 - e2);
    let u0 = o(s04 + s26);
    let u1 = o(s04 - s26);
    let o3 = o(d2 - o2);
    return array<f32, 8>(o(u0 + h), o(t0 + o1), o(t1 + o2), o(u1 + o3), o(u1 - o3), o(t1 - o2), o(t0 - o1), o(u0 - h));
}

fn idct8_v5(k: array<f32, 8>) -> array<f32, 8> {
    let c1 = -KB;
    let c2 = KA;
    let c3 = -KA;
    let c4 = KC;
    let m8 = o(k[5] - k[3]);
    let p9 = o(k[1] + k[7]);
    let m2 = o(k[1] - k[7]);
    let p4 = o(k[3] + k[5]);
    let m7 = o(k[2] - k[6]);
    let p5 = o(k[2] + k[6]);
    let m6 = o(p9 - p4);
    let p3 = o(p9 + p4);
    let q4 = o(m8 + m2);
    let r8 = o(m(q4, c2) + m(m8, c1));
    let r9 = o(m(m2, c4) + m(q4, c3));
    let p0 = o(k[0] + k[4]);
    let m10 = o(k[0] - k[4]);
    let e7 = o(m(R2, m7) - p5);
    let f1 = o(m10 + e7);
    let f7 = o(m10 - e7);
    let f10 = o(p0 + p5);
    let f0 = o(p0 - p5);
    let g5 = m(R2, m6);
    let g6 = o(r8 - p3);
    let g5b = o(g5 - g6);
    let h8 = o((-r9) - g5b);
    let i9 = o(h8 + f0);
    let i0 = o(f0 - h8);
    let j8 = o(f7 + g5b);
    let j7 = o(f7 - g5b);
    let l5 = o(f1 + g6);
    let l1 = o(f1 - g6);
    return array<f32, 8>(o(f10 + p3), l5, j8, i9, i0, j7, l1, o(f10 - p3));
}

fn idct12(p: array<f32, 12>) -> array<f32, 12> {
    let a17 = o(p[1] + p[7]);
    let b511 = o(p[11] + p[5]);
    let oa = o(a17 + p[9]);
    let ob = o(b511 + p[3]);
    let osum = o(oa + ob);
    let odif = o(m(KH, ob - oa));
    let o0s = o(osum + odif);
    let e08 = o(p[0] + p[8]);
    let e08x2 = o(e08 + e08);
    let e210 = o(p[10] + p[2]);
    let e26 = o(e210 + p[6]);
    let ev0 = o(e08x2 + e26);
    let s0 = o(o0s + ev0);
    let d17 = o(p[1] - p[7]);
    let d511 = o(p[5] - p[11]);
    let q1 = o(m(d17 + d511, K3));
    let q2 = o(m(K2, p[2] - p[10]));
    let q3 = o(q1 + q2);
    let mb = m(b511, -1.5);
    let ma = m(a17, -1.5);
    let q4 = o(m(KH, mb - ma));
    let m8 = m(-1.5, p[8]);
    let m4 = m(-1.5, p[4]);
    let q5 = o(m8 - m4);
    let q6 = o(q4 + q5);
    let q7 = o(q3 + q6);
    let ev1 = o(e08x2 - e26);
    let r1 = o(odif + ev1);
    let m48 = o(m4 + m8);
    let me = m(e210, -1.5);
    let r2 = o(m48 - me);
    let r3 = o(m(K2, d511 - d17));
    let r4 = o(r2 - r3);
    let r5 = o(ev1 - odif);
    let r6 = o(ev0 - o0s);
    let r7 = o(m48 + me);
    let r8 = o(ma + mb);
    let r9 = o(q5 - q4);
    let r10 = o(q2 - q1);
    let r11 = o(r9 - r10);
    let r12 = o(q6 - q3);
    let r13 = o(s0 + o(r7 + r8));
    let r14 = o(r3 + r2);
    let r15 = o(r10 + r9);
    let o3 = o(r6 + o(r7 - r8));
    return array<f32, 12>(
        o(s0 + q7),
        o(o(q7 + r1) + r4),
        o(r5 + r4),
        o3,
        o(o3 + r11),
        o(r5 + r11),
        o(r1 + r12),
        o(r13 + r12),
        r13,
        o(r1 + r14),
        o(o(r14 + r5) + r15),
        o(r15 + r6),
    );
}

fn idct6(p: array<f32, 6>) -> array<f32, 6> {
    let e04 = o(p[0] + p[4]);
    let e04x2 = o(e04 + e04);
    let o15 = o(p[1] + p[5]);
    let o135 = o(o15 + p[3]);
    let s0 = o(e04x2 + o135);
    let a = o(m(1.5, p[4] - p[2]));
    let b = o(m(K2, p[1] - p[5]));
    let d0 = o(e04x2 - o135);
    let d1 = o(d0 - a);
    let f = m(o15, 1.5);
    let g = o(m(p[2] + p[4], 1.5));
    let c = o(f - g);
    let o3 = o(o(s0 - f) - g);
    return array<f32, 6>(o(s0 - o(a - b)), o(o(b + d1) + c), o(d0 + c), o3, o(o3 - o(b + a)), o(d1 - b));
}

// --- outputs -----------------------------------------------------------------

fn luma_out(z: f32) -> u32 {
    return u32(clamp(i32(z + LEVEL_SHIFT), 0, 4095));
}

// Round half away from zero, clamped; a negative zero counts as negative,
// as the host's sign test does.
fn chroma_out(w: f32, lo: i32, hi: i32) -> u32 {
    // Opaque, so that the conversion is not recognised as a rounding.
    let mag = i32(rounded(abs(w) + 0.5));
    let negative = (bitcast<u32>(w) >> 31u) == 1u;
    return u32(clamp(select(mag, -mag, negative), lo, hi)) & 65535u;
}

fn put_luma(x: u32, y: u32, lo: u32, hi: u32) {
    luma[(y * params.luma_w + x) >> 1u] = lo | (hi << 16u);
}

fn put_chroma(plane: u32, x: u32, y: u32, lo: u32, hi: u32) {
    let i = (y * params.chroma_w + x) >> 1u;
    if plane == 0u {
        chroma0[i] = lo | (hi << 16u);
    } else {
        chroma1[i] = lo | (hi << 16u);
    }
}

// --- transforms of one block ------------------------------------------------------

// Luma 8x8 of stream versions 1-2 at coefficient `base`, samples at (x0, y0).
fn luma8_v1(base: u32, x0: u32, y0: u32) {
    var t: array<array<f32, 8>, 8>;
    for (var b = 0u; b < 8u; b++) {
        var x: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            x[a] = m(coef(base + 8u * a + b), PRESCALE_LUMA[8u * a + b]);
        }
        t[b] = idct8_v1(x);
    }
    var out: array<array<u32, 8>, 8>;
    for (var n = 0u; n < 8u; n++) {
        var x: array<f32, 8>;
        for (var b = 0u; b < 8u; b++) {
            x[b] = t[b][n];
        }
        let z = idct8_v1(x);
        for (var r = 0u; r < 8u; r++) {
            out[r][n] = luma_out(z[r]);
        }
    }
    for (var r = 0u; r < 8u; r++) {
        for (var n = 0u; n < 8u; n += 2u) {
            put_luma(x0 + n, y0 + r, out[r][n], out[r][n + 1u]);
        }
    }
}

// Chroma of stream versions 1-2: one block holding both 8x4 planes.
fn chroma8x4x2_v1(base: u32, x0: u32, y0: u32) {
    var t: array<array<f32, 8>, 8>;
    for (var b = 0u; b < 8u; b++) {
        var x: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            x[a] = m(coef(base + 8u * a + b), PRESCALE_CHROMA[a]);
        }
        t[b] = idct8_v1(x);
    }
    for (var p = 0u; p < 2u; p++) {
        var out: array<array<u32, 8>, 4>;
        for (var n = 0u; n < 8u; n++) {
            let z0 = t[4u * p][n];
            let z1 = o(t[4u * p + 1u][n]);
            let z2 = o(t[4u * p + 2u][n]);
            let z3 = o(t[4u * p + 3u][n]);
            let s02 = o(z0 + z2);
            let d02 = o(z0 - z2);
            let pp = o(m(z1, Q1) + m(z3, Q0));
            let qq = o(m(z1, Q2) + m(z3, Q1));
            let w = array<f32, 4>(o(s02 + qq), o(d02 + pp), o(d02 - pp), o(s02 - qq));
            for (var r = 0u; r < 4u; r++) {
                out[r][n] = chroma_out(w[r], -2047, 2047);
            }
        }
        for (var r = 0u; r < 4u; r++) {
            for (var n = 0u; n < 8u; n += 2u) {
                put_chroma(p, x0 + n, y0 + r, out[r][n], out[r][n + 1u]);
            }
        }
    }
}

// Luma 8x8 of stream versions 3-5.
fn luma8_v5(base: u32, x0: u32, y0: u32) {
    var t: array<array<f32, 8>, 8>;
    for (var b = 0u; b < 8u; b++) {
        var k: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            k[a] = m(coef(base + 8u * a + b), sv(params.luma_h, a));
        }
        let o = idct8_v5(k);
        for (var n = 0u; n < 8u; n++) {
            t[n][b] = o[n];
        }
    }
    var out: array<array<u32, 8>, 8>;
    for (var n = 0u; n < 8u; n++) {
        var k: array<f32, 8>;
        for (var b = 0u; b < 8u; b++) {
            k[b] = m(t[n][b], sv(params.luma_v, b));
        }
        let z = idct8_v5(k);
        for (var r = 0u; r < 8u; r++) {
            out[r][n] = luma_out(z[r]);
        }
    }
    for (var r = 0u; r < 8u; r++) {
        for (var n = 0u; n < 8u; n += 2u) {
            put_luma(x0 + n, y0 + r, out[r][n], out[r][n + 1u]);
        }
    }
}

// Chroma 8x4 of stream versions 3-5.
fn chroma8x4_v5(base: u32, plane: u32, x0: u32, y0: u32) {
    var cols: array<array<f32, 8>, 4>;
    for (var b = 0u; b < 4u; b++) {
        var k: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            k[a] = m(coef(base + 4u * a + b), sv(params.chroma_h, a));
        }
        cols[b] = idct8_v5(k);
    }
    let t4 = params.chroma_v[0];
    var out: array<array<u32, 8>, 4>;
    for (var n = 0u; n < 8u; n++) {
        let a0 = m(t4.x, cols[0][n]);
        let a2 = m(t4.z, cols[2][n]);
        let a1 = m(t4.y, cols[1][n]);
        let a3 = m(t4.w, cols[3][n]);
        let s = o(a0 + a2);
        let d = o(a0 - a2);
        let t = o(a1 + a3);
        let u = o(m(a1 - a3, KH));
        let v5 = o(t + u);
        let w = array<f32, 4>(o(s + v5), o(d + u), o(d - u), o(s - v5));
        for (var r = 0u; r < 4u; r++) {
            out[r][n] = chroma_out(w[r], -2048, 2047);
        }
    }
    for (var r = 0u; r < 4u; r++) {
        for (var n = 0u; n < 8u; n += 2u) {
            put_chroma(plane, x0 + n, y0 + r, out[r][n], out[r][n + 1u]);
        }
    }
}

// Luma 12x12 of the large layout.
fn luma12(base: u32, x0: u32, y0: u32) {
    var h: array<array<f32, 12>, 12>;
    for (var v = 0u; v < 12u; v++) {
        var p: array<f32, 12>;
        for (var u = 0u; u < 12u; u++) {
            p[u] = m(coef(base + v + 12u * u), sv(params.luma_h, u));
        }
        h[v] = idct12(p);
    }
    for (var x = 0u; x < 12u; x += 2u) {
        var q0: array<f32, 12>;
        var q1: array<f32, 12>;
        for (var v = 0u; v < 12u; v++) {
            q0[v] = m(h[v][x], sv(params.luma_v, v));
            q1[v] = m(h[v][x + 1u], sv(params.luma_v, v));
        }
        let y0v = idct12(q0);
        let y1v = idct12(q1);
        for (var r = 0u; r < 12u; r++) {
            put_luma(x0 + x, y0 + r, luma_out(y0v[r]), luma_out(y1v[r]));
        }
    }
}

// Chroma 12x6 of the large layout.
fn chroma12x6(base: u32, plane: u32, x0: u32, y0: u32) {
    var h: array<array<f32, 12>, 6>;
    for (var v = 0u; v < 6u; v++) {
        var p: array<f32, 12>;
        for (var u = 0u; u < 12u; u++) {
            p[u] = m(coef(base + v + 6u * u), sv(params.chroma_h, u));
        }
        h[v] = idct12(p);
    }
    let cv = array<f32, 6>(
        params.chroma_v[0].x, params.chroma_v[0].y, params.chroma_v[0].z,
        params.chroma_v[0].w, params.chroma_v[1].x, params.chroma_v[1].y,
    );
    for (var x = 0u; x < 12u; x += 2u) {
        var q0: array<f32, 6>;
        var q1: array<f32, 6>;
        for (var v = 0u; v < 6u; v++) {
            q0[v] = m(h[v][x], cv[v]);
            q1[v] = m(h[v][x + 1u], cv[v]);
        }
        let y0v = idct6(q0);
        let y1v = idct6(q1);
        for (var r = 0u; r < 6u; r++) {
            put_chroma(plane, x0 + x, y0 + r, chroma_out(y0v[r], -2048, 2047),
                chroma_out(y1v[r], -2048, 2047));
        }
    }
}

// --- reduced scales: the classic layout ---------------------------------------

// The host's truncation to i32 like a packed conversion: out of range gives
// i32::MIN.
fn cvtt(z: f32) -> i32 {
    if z >= 2147483648.0f || z <= -2147483904.0f {
        return -2147483647i - 1i;
    }
    return i32(z);
}

// Luma of the half and quarter scales: truncated, saturated to 16 bits and
// limited to 4095, a negative value kept as its 16-bit pattern.
fn luma_out_reduced(z: f32) -> u32 {
    return u32(min(clamp(cvtt(z), -32768, 32767), 4095)) & 65535u;
}

// A zero the compiler cannot see, for the host's product by zero.
fn zero_f32() -> f32 {
    return bitcast<f32>(opaque_zero());
}

// 8 coefficients to 4 outputs, pairwise averages of the 8-point inverse;
// the second pass sums the odd terms in two pairs.
fn fold8to4(c: array<f32, 8>, second: bool) -> array<f32, 4> {
    let e = o(m(c[2], H4_1[2]) + m(c[6], H4_1[6]));
    var o0: f32;
    var o1: f32;
    if second {
        o0 = o(o(m(c[1], H4_1[1]) + m(c[3], H4_1[3])) + o(m(c[5], H4_1[5]) + m(c[7], H4_1[7])));
        o1 = o(o(m(c[1], H4_2[1]) + m(c[3], H4_2[3])) + o(m(c[5], H4_2[5]) + m(c[7], H4_2[7])));
    } else {
        o0 = o(o(o(m(c[1], H4_1[1]) + m(c[3], H4_1[3])) + m(c[5], H4_1[5])) + m(c[7], H4_1[7]));
        o1 = o(o(o(m(c[1], H4_2[1]) + m(c[3], H4_2[3])) + m(c[5], H4_2[5])) + m(c[7], H4_2[7]));
    }
    let d = c[0];
    let dp = o(d + e);
    let dm = o(d - e);
    return array<f32, 4>(o(dp + o0), o(dm + o1), o(dm - o1), o(dp - o0));
}

// Luma 8x8 of stream versions 1-2 to its 4x4 half-scale output.
fn luma_v1_half(base: u32, x0: u32, y0: u32) {
    var h: array<array<f32, 8>, 4>;
    for (var b = 0u; b < 8u; b++) {
        var c: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            c[a] = coef(base + 8u * a + b);
        }
        c[0] = m(c[0], H4_0);
        let r = fold8to4(c, false);
        for (var n = 0u; n < 4u; n++) {
            h[n][b] = r[n];
        }
    }
    var out: array<array<u32, 4>, 4>;
    for (var n = 0u; n < 4u; n++) {
        var c = h[n];
        c[0] = o(m(c[0], H4_0) + LEVEL_SHIFT);
        let rows = fold8to4(c, true);
        for (var r = 0u; r < 4u; r++) {
            out[r][n] = luma_out_reduced(rows[r]);
        }
    }
    for (var r = 0u; r < 4u; r++) {
        put_luma(x0, y0 + r, out[r][0], out[r][1]);
        put_luma(x0 + 2u, y0 + r, out[r][2], out[r][3]);
    }
}

// Luma 8x8 of stream versions 1-2 to its 2x2 quarter-scale output.
fn luma_v1_quarter(base: u32, x0: u32, y0: u32) {
    var h: array<array<f32, 8>, 2>;
    for (var b = 0u; b < 8u; b++) {
        let d = m(coef(base + b), H4_0);
        let od = o(o(o(m(coef(base + 8u + b), H2_1) - m(coef(base + 24u + b), H2_3))
            + m(coef(base + 40u + b), H2_5)) - m(coef(base + 56u + b), H2_7));
        h[0][b] = o(d + od);
        h[1][b] = o(d - od);
    }
    var out: array<array<u32, 2>, 2>;
    for (var n = 0u; n < 2u; n++) {
        let g = h[n];
        let l0 = o(m(g[0], H4_0) + m(g[4], zero_f32()));
        let l1 = o(m(g[1], H2_1) + m(g[5], H2_5));
        let l3 = o(m(g[3], -H2_3) + m(g[7], -H2_7));
        let l1n = o(m(g[1], -H2_1) + m(g[5], -H2_5));
        let l3n = o(m(g[3], H2_3) + m(g[7], H2_7));
        out[0][n] = luma_out_reduced(o(o(o(l0 + l1) + l3) + LEVEL_SHIFT));
        out[1][n] = luma_out_reduced(o(o(o(l0 + l1n) + l3n) + LEVEL_SHIFT));
    }
    put_luma(x0, y0, out[0][0], out[0][1]);
    put_luma(x0, y0 + 1u, out[1][0], out[1][1]);
}

// The single eighth-scale sample of a luma block of versions 1-2, from its
// dequantised DC.
fn luma1x1(dc: f32) -> u32 {
    let z = o(m(dc, 0.125f) + LEVEL_SHIFT);
    return u32(i32(select(min(z, 4095.0f), 0.0f, z < 0.0f)));
}

// Both luma blocks of a classic macroblock at the eighth scale: their DCs
// at `base` and `base + 1`.
fn luma_v1_eighth(base: u32, x0: u32, y0: u32) {
    put_luma(x0, y0, luma1x1(coef(base)), luma1x1(coef(base + 1u)));
}

// Chroma 8x4 of versions 1-2, one plane, to its 4x2 quarter-scale output.
fn chroma_v1_quarter(base: u32, plane: u32, x0: u32, y0: u32) {
    var h: array<array<f32, 4>, 4>;
    for (var b = 0u; b < 4u; b++) {
        var c: array<f32, 8>;
        for (var a = 0u; a < 8u; a++) {
            c[a] = coef(base + 4u * a + b);
        }
        c[0] = m(c[0], H4_0);
        let r = fold8to4(c, false);
        for (var n = 0u; n < 4u; n++) {
            h[n][b] = r[n];
        }
    }
    var out: array<array<u32, 4>, 2>;
    for (var n = 0u; n < 4u; n++) {
        let g = h[n];
        let v0 = m(g[0], C4_0);
        let v1 = m(g[1], C4_1);
        let s = o(v0 + v1);
        let d = o(v0 - v1);
        let t = m(g[3], C4_3);
        out[0][n] = chroma_out(o(s - t), -2048, 2047);
        out[1][n] = chroma_out(o(t + d), -2048, 2047);
    }
    for (var r = 0u; r < 2u; r++) {
        put_chroma(plane, x0, y0 + r, out[r][0], out[r][1]);
        put_chroma(plane, x0 + 2u, y0 + r, out[r][2], out[r][3]);
    }
}

// The eighth-scale chroma output: half away from zero with a bias just
// under one half, truncated and clamped.
fn chroma_out_eighth(x: f32) -> u32 {
    let bias = select(EIGHTH_ROUND, -EIGHTH_ROUND, (bitcast<u32>(x) >> 31u) == 1u);
    let t = trunc(o(x + bias));
    return u32(i32(select(min(t, 2047.0f), -2048.0f, t < -2048.0f))) & 65535u;
}

// Chroma of versions 1-2, one plane, to its two eighth-scale samples: the
// coefficients at positions 0, 4, 12, 20 and 28, in that order at `base`.
fn chroma_v1_eighth(base: u32, plane: u32, x0: u32, y0: u32) {
    let f = o(o(m(coef(base + 1u), E8_4) + m(coef(base + 3u), E8_20))
        + o(m(coef(base + 2u), E8_12) - m(coef(base + 4u), E8_28)));
    let d = m(coef(base), E8_0);
    put_chroma(plane, x0, y0, chroma_out_eighth(o(d + f)), chroma_out_eighth(o(d - f)));
}

// --- reduced scales: the banded, four-colour and large layouts ---------------

// The 1-, 2-, 4- or 8-point kernel of the reduced transforms on the first
// `len` values of `x`.
fn reduced_kernel(x: array<f32, 8>, len: u32) -> array<f32, 8> {
    var out = x;
    switch len {
        case 2u: {
            out[0] = o(x[0] + x[1]);
            out[1] = o(x[0] - x[1]);
        }
        case 4u: {
            let s = o(x[0] + x[2]);
            let d = o(x[0] - x[2]);
            let t = m(o(x[1] - x[3]), KH);
            let u = o(o(x[1] + x[3]) + t);
            out[0] = o(s + u);
            out[1] = o(d + t);
            out[2] = o(d - t);
            out[3] = o(s - u);
        }
        case 8u: {
            out = idct8_v5(x);
        }
        default: {}
    }
    return out;
}

// Scale `i` of the reduced transform's first (`second` false) or second
// pass, of the luma or the chroma.
fn reduced_scale(chroma: bool, second: bool, i: u32) -> f32 {
    if chroma {
        if second {
            return params.chroma_v[i / 4u][i % 4u];
        }
        return sv(params.chroma_h, i);
    }
    if second {
        return sv(params.luma_v, i);
    }
    return sv(params.luma_h, i);
}

// The separable reduced transform of an `na` x `nb` block at `base`
// (`coef[nb*a + b]`): samples `z[row][column]`, `nb` rows of `na`.
fn reduced_2d(base: u32, na: u32, nb: u32, chroma: bool) -> array<array<f32, 8>, 8> {
    var t: array<array<f32, 8>, 8>;
    for (var b = 0u; b < nb; b++) {
        var k: array<f32, 8>;
        for (var a = 0u; a < na; a++) {
            k[a] = m(coef(base + nb * a + b), reduced_scale(chroma, false, a));
        }
        let r = reduced_kernel(k, na);
        for (var n = 0u; n < na; n++) {
            t[n][b] = r[n];
        }
    }
    var z: array<array<f32, 8>, 8>;
    for (var n = 0u; n < na; n++) {
        var k: array<f32, 8>;
        for (var b = 0u; b < nb; b++) {
            k[b] = m(t[n][b], reduced_scale(chroma, true, b));
        }
        let r = reduced_kernel(k, nb);
        for (var row = 0u; row < nb; row++) {
            z[row][n] = r[row];
        }
    }
    return z;
}

// A reduced `n` x `n` luma block.
fn luma_reduced(base: u32, n: u32, x0: u32, y0: u32) {
    let z = reduced_2d(base, n, n, false);
    for (var r = 0u; r < n; r++) {
        for (var c = 0u; c < n; c += 2u) {
            put_luma(x0 + c, y0 + r, luma_out(z[r][c]), luma_out(z[r][c + 1u]));
        }
    }
}

// A reduced chroma block, `cb` rows of `ca` samples.
fn chroma_reduced(base: u32, plane: u32, ca: u32, cb: u32, x0: u32, y0: u32) {
    let z = reduced_2d(base, ca, cb, true);
    for (var r = 0u; r < cb; r++) {
        for (var c = 0u; c < ca; c += 2u) {
            put_chroma(plane, x0 + c, y0 + r, chroma_out(z[r][c], -2048, 2047),
                chroma_out(z[r][c + 1u], -2048, 2047));
        }
    }
}

// The blocks of a classic macroblock at a reduced scale.
fn classic_reduced(base: u32, block: u32, mx: u32, my: u32) {
    switch params.scale {
        case 1u: {
            if block < 2u {
                luma_v1_half(base + 64u * block, 8u * mx + 4u * block, 4u * my);
            } else {
                // the chroma keeps its full resolution
                chroma8x4x2_v1(base + 128u, 8u * mx, 4u * my);
            }
        }
        case 2u: {
            if block < 2u {
                luma_v1_quarter(base + 64u * block, 4u * mx + 2u * block, 2u * my);
            } else {
                chroma_v1_quarter(base + 128u + 32u * (block - 2u), block - 2u, 4u * mx, 2u * my);
            }
        }
        default: {
            if block == 0u {
                luma_v1_eighth(base, 2u * mx, my);
            } else {
                chroma_v1_eighth(base + 2u + 5u * (block - 1u), block - 1u, 2u * mx, my);
            }
        }
    }
}

// The blocks of a banded, four-colour or large macroblock at a reduced
// scale: `n` x `n` luma blocks, chroma blocks the macroblock's chroma size.
fn banded_reduced(base: u32, block: u32, mx: u32, my: u32) {
    let g = params.mb;
    let n = g.x / 2u;
    let ny = n * n;
    if n == 8u {
        // The 8-point reduced transform (the half scale of the large
        // layout) is the banded layout's full transform, with the reduced
        // scales in the parameter block; its fixed loops run much faster
        // than the general form below.
        if block < 2u {
            luma8_v5(base + 64u * block, 16u * mx + 8u * block, 8u * my);
        } else {
            chroma8x4_v5(base + 128u + 32u * (block - 2u), block - 2u, 8u * mx, 4u * my);
        }
        return;
    }
    if block < 2u {
        luma_reduced(base + ny * block, n, g.x * mx + n * block, g.y * my);
    } else {
        chroma_reduced(base + 2u * ny + g.z * g.w * (block - 2u), block - 2u, g.z, g.w,
            g.z * mx, g.w * my);
    }
}

// One invocation per block of every decoded macroblock.
@compute @workgroup_size(64)
fn transform(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    let mbs = params.mbs_x * params.mbs_y;
    if index >= mbs * params.blocks {
        return;
    }
    let mb = index / params.blocks;
    let block = index % params.blocks;
    if ((decoded[mb >> 5u] >> (mb & 31u)) & 1u) == 0u {
        return;
    }
    let mx = mb % params.mbs_x;
    let my = mb / params.mbs_x;
    let base = mb * params.mb_values;
    if params.scale != 0u {
        if params.mode == 0u {
            classic_reduced(base, block, mx, my);
        } else {
            banded_reduced(base, block, mx, my);
        }
        return;
    }
    switch params.mode {
        case 0u: {
            if block < 2u {
                luma8_v1(base + 64u * block, 16u * mx + 8u * block, 8u * my);
            } else {
                chroma8x4x2_v1(base + 128u, 8u * mx, 4u * my);
            }
        }
        case 1u, 2u: {
            if block < 2u {
                luma8_v5(base + 64u * block, 16u * mx + 8u * block, 8u * my);
            } else {
                chroma8x4_v5(base + 128u + 32u * (block - 2u), block - 2u, 8u * mx, 4u * my);
            }
        }
        default: {
            if block < 2u {
                luma12(base + 144u * block, 24u * mx + 12u * block, 12u * my);
            } else {
                chroma12x6(base + 288u + 72u * (block - 2u), block - 2u, 12u * mx, 6u * my);
            }
        }
    }
}

// --- deblocking ----------------------------------------------------------------

fn sample(x: u32, y: u32) -> u32 {
    let i = y * params.luma_w + x;
    return (luma[i >> 1u] >> ((i & 1u) * 16u)) & 65535u;
}

// Store the pair of samples at an even column.
fn store_pair(x: u32, y: u32, lo: u32, hi: u32) {
    luma[(y * params.luma_w + x) >> 1u] = lo | (hi << 16u);
}

fn side_byte(mb: u32, k: u32) -> u32 {
    let i = mb * select(1u, 2u, params.mode == 3u) + k;
    return (side[i >> 2u] >> ((i & 3u) * 8u)) & 255u;
}

fn weight(code: u32) -> vec2<u32> {
    let w = select(params.weights2, params.weights, code < 2u);
    let c = code & 1u;
    return select(w.zw, w.xy, c == 0u);
}

// The horizontal edge above row y over `n` samples from the even column
// x, 16-bit wrapping arithmetic as `hedge`.
fn hedge(y: u32, x: u32, n: u32, w: vec2<u32>) {
    for (var i = 0u; i < n; i += 2u) {
        var p0v: array<u32, 2>;
        var q0v: array<u32, 2>;
        for (var k = 0u; k < 2u; k++) {
            let p1 = sample(x + i + k, y - 2u);
            let a = sample(x + i + k, y - 1u);
            let b = sample(x + i + k, y);
            let q1 = sample(x + i + k, y + 1u);
            p0v[k] = ((a * w.x + ((b + p1) & 65535u) * w.y) & 65535u) >> 4u;
            q0v[k] = ((b * w.x + ((a + q1) & 65535u) * w.y) & 65535u) >> 4u;
        }
        store_pair(x + i, y - 1u, p0v[0], p0v[1]);
        store_pair(x + i, y, q0v[0], q0v[1]);
    }
}

// The vertical edge between columns x - 1 and x (x even) of row y, 32-bit
// arithmetic as `vedge`.
fn vedge(y: u32, x: u32, w: vec2<u32>) {
    let pp = sample(x - 2u, y);
    let p0 = sample(x - 1u, y);
    let q0 = sample(x, y);
    let qq = sample(x + 1u, y);
    let np = ((p0 * w.x + (pp + q0) * w.y) >> 4u) & 65535u;
    let nq = ((q0 * w.x + (qq + p0) * w.y) >> 4u) & 65535u;
    store_pair(x - 2u, y, pp, np);
    store_pair(x, y, nq, qq);
}

// Horizontal edges of a macroblock at its top row. A large-layout
// macroblock is `px` samples wide (24 at the full scale, 16 at the half)
// and `px / 2` high, its edges four segments of `px / 4`.
fn hedges_mb(mx: u32, my: u32) {
    let mb = my * params.mbs_x + mx;
    let s0 = side_byte(mb, 0u);
    if params.mode == 3u {
        let s1 = side_byte(mb, 1u);
        let px = params.mb.x;
        let ph = params.mb.y;
        let seg = px / 4u;
        let codes = array<u32, 4>(s0 >> 6u, (s0 >> 4u) & 3u, s1 >> 6u, (s1 >> 4u) & 3u);
        for (var k = 0u; k < 4u; k++) {
            hedge(ph * my, px * mx + seg * k, seg, weight(codes[k]));
        }
    } else {
        hedge(8u * my, 16u * mx, 8u, weight(s0 >> 6u));
        hedge(8u * my, 16u * mx + 8u, 8u, weight((s0 >> 2u) & 3u));
    }
}

// Vertical edges of a macroblock: the inner and the right edge.
fn vedges_mb(mx: u32, my: u32) {
    let mb = my * params.mbs_x + mx;
    let s0 = side_byte(mb, 0u);
    if params.mode == 3u {
        let s1 = side_byte(mb, 1u);
        let px = params.mb.x;
        let ph = params.mb.y;
        let e = array<u32, 4>((s0 >> 2u) & 3u, s0 & 3u, (s1 >> 2u) & 3u, s1 & 3u);
        for (var yy = 0u; yy < ph; yy++) {
            let half = select(0u, 1u, yy >= ph / 2u);
            vedge(ph * my + yy, px * mx + px / 2u, weight(e[half]));
            vedge(ph * my + yy, px * mx + px, weight(e[2u + half]));
        }
    } else {
        let wi = weight((s0 >> 4u) & 3u);
        let we = weight(s0 & 3u);
        for (var yy = 0u; yy < 8u; yy++) {
            vedge(8u * my + yy, 16u * mx + 8u, wi);
            vedge(8u * my + yy, 16u * mx + 16u, we);
        }
    }
}

fn col_mb(c: u32) -> u32 {
    return params.col_mb[c / 4u][c % 4u];
}

// One invocation per macroblock; `params.step` selects the edges.
@compute @workgroup_size(64)
fn deblock(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let mb = id.x + id.y * groups.x * 64u;
    if mb >= params.mbs_x * params.mbs_y {
        return;
    }
    let mx = mb % params.mbs_x;
    let my = mb / params.mbs_x;
    // The macroblock's tile and its place in it.
    var c = 0u;
    while c + 1u < params.tile_cols && col_mb(c + 1u) <= mx {
        c++;
    }
    let mbw = col_mb(c + 1u) - col_mb(c);
    let m = mx - col_mb(c);
    let t = min(my / params.mb_rows, params.tile_rows - 1u);
    let r = my - t * params.mb_rows;
    let rows = select(params.mb_rows, params.mbs_y - t * params.mb_rows, t + 1u == params.tile_rows);
    let large = params.mode == 3u;
    switch params.step {
        // Inside the tiles: horizontal edges.
        case 0u: {
            if mbw > 0u && rows >= 2u && r >= 1u {
                hedges_mb(mx, my);
            }
        }
        // Inside the tiles: vertical edges.
        case 1u: {
            if rows > 2u && mbw > 1u && r >= 1u && r + 1u < rows && m + 1u < mbw {
                vedges_mb(mx, my);
            }
        }
        // Tile-row boundaries: horizontal edges.
        case 2u: {
            if t >= 1u && r == 0u {
                hedges_mb(mx, my);
            }
        }
        // The first macroblock row of every tile row: vertical edges.
        case 3u: {
            if r == 0u && mx + 1u < params.mbs_x {
                vedges_mb(mx, my);
            }
        }
        // The last macroblock row of every tile row, when the layout has
        // a second pass (the classic and banded layouts by the nominal
        // tile height, the large layout by the tile row's own).
        case 4u: {
            let twice = select(params.mb_rows > 1u, rows > 1u, large);
            if twice && r + 1u == rows && mx + 1u < params.mbs_x {
                vedges_mb(mx, my);
            }
        }
        // The last macroblock column of every tile column but the last,
        // interior rows.
        default: {
            if c + 1u < params.tile_cols && m + 1u == mbw && rows > 2u && r >= 1u && r + 1u < rows {
                vedges_mb(mx, my);
            }
        }
    }
}
