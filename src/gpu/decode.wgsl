// Inverse transforms and deblocking of a full-scale picture on the GPU,
// operation for operation the host's (src/idct.rs and src/deblock.rs).
//
// The transform pass runs one invocation per coefficient block and writes
// the block's samples; every block starts at an even column, so each
// invocation writes whole 32-bit words of the two-per-word planes. Every
// product is rounded before it is added (`m`), as on the host, which uses
// no fused multiply-adds.
//
// The deblocking passes run one invocation per macroblock, one pass per
// step of the host's order: the edges inside the tiles (horizontal, then
// vertical), then the tile boundaries (horizontal edges, vertical edges in
// the first and in the last macroblock row of every tile row, vertical
// edges of the last macroblock column of every tile column). Within a
// step no two edges touch the same sample or the same word, so the
// result does not depend on the order of the invocations and equals the
// host's sequential filter.
//
// PRESCALE_LUMA and PRESCALE_CHROMA are inserted by the host.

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
    // Blocks per macroblock.
    blocks: u32,
    pad0: u32,
    // Deblocking weights (w1, w2) by two-bit side code.
    weights: vec4<u32>,
    weights2: vec4<u32>,
    // First macroblock column of every tile column, and the macroblock
    // count after the last.
    col_mb: array<vec4<u32>, 8>,
    luma_h: array<vec4<f32>, 3>,
    luma_v: array<vec4<f32>, 3>,
    chroma_h: array<vec4<f32>, 3>,
    chroma_v: array<vec4<f32>, 2>,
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

// Horizontal edges of a macroblock at its top row.
fn hedges_mb(mx: u32, my: u32) {
    let mb = my * params.mbs_x + mx;
    let s0 = side_byte(mb, 0u);
    if params.mode == 3u {
        let s1 = side_byte(mb, 1u);
        let codes = array<u32, 4>(s0 >> 6u, (s0 >> 4u) & 3u, s1 >> 6u, (s1 >> 4u) & 3u);
        for (var k = 0u; k < 4u; k++) {
            hedge(12u * my, 24u * mx + 6u * k, 6u, weight(codes[k]));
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
        let e = array<u32, 4>((s0 >> 2u) & 3u, s0 & 3u, (s1 >> 2u) & 3u, s1 & 3u);
        for (var yy = 0u; yy < 12u; yy++) {
            let half = select(0u, 1u, yy >= 6u);
            vedge(12u * my + yy, 24u * mx + 12u, weight(e[half]));
            vedge(12u * my + yy, 24u * mx + 24u, weight(e[2u + half]));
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
