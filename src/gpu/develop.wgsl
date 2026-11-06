// Reconstruction and colour processing on the GPU, operation for operation
// the host's (src/reconstruct.rs and src/color.rs): the same arithmetic in
// the same order, every product rounded on its own where the host rounds
// it (`rounded`), divisions corrected to the correctly rounded quotient
// (`quot`), clamps with the host's semantics (`clamp_host`), and the
// lattice interpolation in emulated double precision (f64.wgsl), as the
// host computes it.
//
// One invocation per output pixel of the crop: it interpolates the colour
// differences at its pixel with the frame's method, converts luma and
// colour differences to linear camera RGB and runs the colour stages up to
// the requested one. The lattice method first needs the luma weights at
// the chroma sample centres, made by the `lattice_weights` pass for the
// half-size rows a band reads.
//
// The constants named C_* are inserted by the host as the bit patterns of
// its f32 constants.

struct Params {
    // Luma plane size, and chroma plane size (half the luma size, or the
    // luma size for the classic layout at a reduced scale).
    width: u32,
    height: u32,
    chroma_w: u32,
    chroma_h: u32,
    // The crop, in luma samples.
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    // The band: its first frame row and row count, and the half-size rows
    // of the lattice weights it reads.
    band_y0: u32,
    band_rows: u32,
    ys_y0: u32,
    ys_rows: u32,
    // Native sites (row, column) of the two colour-difference planes.
    site0_r: u32,
    site0_c: u32,
    site1_r: u32,
    site1_c: u32,
    // Luma-guided threshold, and the integer offset and floor of the
    // code-domain colour-ratio weights.
    guided_thr: i32,
    ratio_off: i32,
    ratio_floor: i32,
    pad3: u32,
    ycc_a: f32,
    ycc_b: f32,
    code_max: f32,
    chroma_zero: f32,
    // Companding curve.
    k1: f32,
    k0: f32,
    q2: f32,
    q1: f32,
    q0: f32,
    threshold: f32,
    curve_clamp: f32,
    chroma_floor: f32,
    chroma_offset: f32,
    // 1 when the planes are linear light before the conversion.
    linear: u32,
    // 1 when the shadow chroma stage applies.
    has_shadow: u32,
    // Luma weights of the lattice: 0 integer codes, 1 code values, 2
    // linear light.
    weight_kind: u32,
    sc_black: f32,
    sc_start: f32,
    sc_slope: f32,
    sc_offset: f32,
    sc_gain: f32,
    sc_target0: f32,
    sc_target1: f32,
    pad0: u32,
    // Per plane, the four f64 weights of the luma at a chroma sample
    // centre, as (low, high) word pairs: plane 0 in [0] and [1], plane 1 in
    // [2] and [3].
    ys_weights: array<vec4<u32>, 4>,
    // 0 camera RGB, 1 white balanced, 2 gamut, 3 XYZ, 4 soft clipped,
    // 5 encoded.
    stage: u32,
    // 0 linear, 1 Blackmagic Film gen 5, 2 Rec.709, 3 BT.1886, 4 sRGB.
    transfer: u32,
    has_clip: u32,
    black: f32,
    gain_r: f32,
    gain_g: f32,
    gain_b: f32,
    white_clamp: f32,
    scale: f32,
    clip_threshold: f32,
    knee_a: f32,
    knee_b: f32,
    shadow_scale: f32,
    clip_gain: f32,
    pad1: u32,
    pad2: u32,
    // The matrix of the gamut or XYZ stage, and the soft clip's
    // desaturation, rows in the first three lanes.
    matrix: array<vec4<f32>, 3>,
    desaturate: array<vec4<f32>, 3>,
}

// A uniform, for the constant cache. The storage bindings are all
// read_write, even those only read, so that a caller may place them all
// in one buffer.
@group(0) @binding(0) var<uniform> params: Params;
// Luma codes, two per word, the even sample in the low half.
@group(0) @binding(1) var<storage, read_write> luma: array<u32>;
// Colour differences, two signed 16-bit values per word.
@group(0) @binding(2) var<storage, read_write> chroma0: array<u32>;
@group(0) @binding(3) var<storage, read_write> chroma1: array<u32>;
// Lattice axis tables, per plane: for every row, then every column, the
// first neighbour index and its two f64 weights (five words); then a word
// of 0 for `opaque_zero`.
@group(0) @binding(4) var<storage, read_write> tables: array<u32>;
// Lattice luma weights at the chroma sample centres (f64), per plane, for
// the band's half-size rows.
@group(0) @binding(5) var<storage, read_write> ys: array<u32>;
// Output planes, crop.width x crop.height each.
@group(0) @binding(6) var<storage, read_write> out_r: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_g: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_b: array<f32>;

// The arithmetic helpers (arith.wgsl) read their opaque zero here: the
// last word of the tables, which the host leaves 0.
fn opaque_zero() -> u32 {
    return tables[arrayLength(&tables) - 1u];
}

// --- plane access ----------------------------------------------------------

fn luma_code(x: u32, y: u32) -> u32 {
    let i = y * params.width + x;
    return (luma[i >> 1u] >> ((i & 1u) * 16u)) & 65535u;
}

// Colour difference `plane` at chroma sample (k, m).
fn chroma_code(plane: u32, k: u32, m: u32) -> i32 {
    let i = m * params.chroma_w + k;
    var w: u32;
    if plane == 0u {
        w = chroma0[i >> 1u];
    } else {
        w = chroma1[i >> 1u];
    }
    if (i & 1u) == 0u {
        return bitcast<i32>(w << 16u) >> 16u;
    }
    return bitcast<i32>(w) >> 16u;
}

// --- companding ------------------------------------------------------------

// `Decompand::eval`.
fn decompand(x: f32) -> f32 {
    if x < params.threshold {
        return rounded(x * params.k1) + params.k0;
    }
    return params.q0 + rounded((rounded(params.q2 * x) + params.q1) * x);
}

// `linearise_chroma`: sign(c) * 0.5 * (curve(threshold + |4c|) - zero).
fn linearise(c: f32) -> f32 {
    let s = select(0.5, -0.5, c < 0.0);
    return s * (decompand(params.threshold + abs(4.0 * c)) - params.chroma_zero);
}

// Luma of the interpolated stage at (x, y): the code, or its curve when
// the planes are linear.
fn luma_value(x: u32, y: u32) -> f32 {
    let code = f32(luma_code(x, y));
    if params.linear != 0u {
        return decompand(code);
    }
    return code;
}

// Interpolation weight of the luma at (x, y), `params.weight_kind`.
fn weight(x: u32, y: u32) -> f32 {
    let code = luma_code(x, y);
    if params.weight_kind == 0u {
        return f32(max(i32(code) - params.ratio_off, params.ratio_floor));
    }
    var v = f32(code);
    if params.weight_kind == 2u {
        v = decompand(v);
    }
    return max(v - params.chroma_offset, params.chroma_floor);
}

// The half-size colour difference at (k, m) as the interpolation reads
// it: the code, or linearised.
fn chroma_value(plane: u32, k: u32, m: u32) -> f32 {
    let c = f32(chroma_code(plane, k, m));
    if params.linear != 0u {
        return linearise(c);
    }
    return c;
}

fn site(plane: u32) -> vec2<i32> {
    if plane == 0u {
        return vec2<i32>(i32(params.site0_r), i32(params.site0_c));
    }
    return vec2<i32>(i32(params.site1_r), i32(params.site1_c));
}

// --- luma-guided interpolation (integer, code domain) ----------------------

fn guided_part(cf: i32, cs: i32, yf: i32, y: i32, ys_: i32, thr: i32) -> i32 {
    let med = max(min(yf, ys_), min(max(yf, ys_), y));
    let a = abs(med - yf);
    let b = abs(ys_ - yf);
    let n = 2 * a - b;
    let rcp = quot(1.0, f32(max(b, thr)));
    let diff = clamp(cs - cf, -32768, 32767) * 2;
    let t = i32(round(f32(diff * n) * rcp));
    let s = clamp(cf + cs, -32768, 32767) * 2;
    return clamp(t + s, -32768, 32767);
}

fn guided_y(x: i32, r: i32) -> i32 {
    let cx = u32(clamp(x, 0, i32(params.width) - 1));
    let cy = u32(clamp(r, 0, i32(params.height) - 1));
    return i32(luma_code(cx, cy));
}

fn guided_c(plane: u32, k: i32, m: i32) -> i32 {
    let ck = u32(clamp(k, 0, i32(params.chroma_w) - 1));
    let cm = u32(clamp(m, 0, i32(params.chroma_h) - 1));
    return chroma_code(plane, ck, cm);
}

fn guided(plane: u32, x: i32, r: i32) -> f32 {
    let s = site(plane);
    let thr = params.guided_thr;
    let dr = (r - s.x) & 1;
    let m0 = (r - s.x - dr) / 2;
    let dc = (x - s.y) & 1;
    let k0 = (x - s.y - dc) / 2;
    let yc = guided_y(x, r);
    var v: i32;
    if dr == 0 && dc == 0 {
        v = guided_c(plane, k0, m0);
    } else if dr == 0 {
        v = (guided_part(guided_c(plane, k0, m0), guided_c(plane, k0 + 1, m0),
            guided_y(x - 1, r), yc, guided_y(x + 1, r), thr) + 2) >> 2u;
    } else if dc == 0 {
        v = (guided_part(guided_c(plane, k0, m0), guided_c(plane, k0, m0 + 1),
            guided_y(x, r - 1), yc, guided_y(x, r + 1), thr) + 2) >> 2u;
    } else {
        let p2 = guided_part(guided_c(plane, k0, m0 + 1), guided_c(plane, k0 + 1, m0),
            guided_y(x - 1, r + 1), yc, guided_y(x + 1, r - 1), thr);
        let p1 = guided_part(guided_c(plane, k0, m0), guided_c(plane, k0 + 1, m0 + 1),
            guided_y(x - 1, r - 1), yc, guided_y(x + 1, r + 1), thr);
        v = (p2 + p1 + 4) >> 3u;
    }
    return f32(v);
}

// --- colour-ratio interpolation --------------------------------------------

fn inside(x: i32, r: i32) -> bool {
    return x >= 0 && r >= 0 && x < i32(params.width) && r < i32(params.height);
}

// Colour difference at the native site (x, r), 0 outside the picture or
// past the half-size plane.
fn ratio_c(plane: u32, s: vec2<i32>, x: i32, r: i32) -> f32 {
    if !inside(x, r) {
        return 0.0;
    }
    let k = u32((x - s.y) / 2);
    let m = u32((r - s.x) / 2);
    if k < params.chroma_w && m < params.chroma_h {
        return chroma_value(plane, k, m);
    }
    return 0.0;
}

// Luma weight at the native site (x, r), 0 outside the picture.
fn ratio_y(x: i32, r: i32) -> f32 {
    if inside(x, r) {
        return weight(u32(x), u32(r));
    }
    return 0.0;
}

fn ratio(plane: u32, x: i32, r: i32) -> f32 {
    let s = site(plane);
    let dr = (r - s.x) & 1;
    let dc = (x - s.y) & 1;
    if dr == 0 && dc == 0 {
        return ratio_c(plane, s, x, r);
    }
    let w = weight(u32(x), u32(r));
    if dr == 0 {
        let n = ratio_c(plane, s, x - 1, r) + ratio_c(plane, s, x + 1, r);
        return quot(w * n, ratio_y(x - 1, r) + ratio_y(x + 1, r));
    }
    if dc == 0 {
        let n = ratio_c(plane, s, x, r - 1) + ratio_c(plane, s, x, r + 1);
        return quot(w * n, ratio_y(x, r - 1) + ratio_y(x, r + 1));
    }
    let n = ((ratio_c(plane, s, x - 1, r - 1) + ratio_c(plane, s, x + 1, r - 1))
        + ratio_c(plane, s, x - 1, r + 1)) + ratio_c(plane, s, x + 1, r + 1);
    let d = ((ratio_y(x - 1, r - 1) + ratio_y(x + 1, r - 1)) + ratio_y(x - 1, r + 1))
        + ratio_y(x + 1, r + 1);
    return quot(w * n, d);
}

// --- lattice interpolation (double precision) ------------------------------

fn ys_weight(plane: u32, k: u32) -> vec2<u32> {
    let v = params.ys_weights[plane * 2u + k / 2u];
    if (k & 1u) == 0u {
        return v.xy;
    }
    return v.zw;
}

// The luma weight at the centres of the chroma samples of the band's
// half-size rows: per plane, the four luma samples of the cell weighted by
// the bilinear weights of the centre, summed in double precision.
@compute @workgroup_size(16, 16, 1)
fn lattice_weights(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    let plane = id.z;
    if j >= params.chroma_w || id.y >= params.ys_rows {
        return;
    }
    let i = params.ys_y0 + id.y;
    let t00 = f64_mul(ys_weight(plane, 0u), f64_from_f32(weight(2u * j, 2u * i)));
    let t01 = f64_mul(ys_weight(plane, 1u), f64_from_f32(weight(2u * j + 1u, 2u * i)));
    let t10 = f64_mul(ys_weight(plane, 2u), f64_from_f32(weight(2u * j, 2u * i + 1u)));
    let t11 = f64_mul(ys_weight(plane, 3u), f64_from_f32(weight(2u * j + 1u, 2u * i + 1u)));
    let v = f64_add(f64_add(f64_add(t00, t01), t10), t11);
    let o = 2u * ((plane * params.ys_rows + id.y) * params.chroma_w + j);
    ys[o] = v.x;
    ys[o + 1u] = v.y;
}

struct Axis {
    k: i32,
    w0: vec2<u32>,
    w1: vec2<u32>,
}

fn axis(at: u32) -> Axis {
    let o = 5u * at;
    return Axis(
        bitcast<i32>(tables[o]),
        vec2<u32>(tables[o + 1u], tables[o + 2u]),
        vec2<u32>(tables[o + 3u], tables[o + 4u]),
    );
}

fn ys_at(plane: u32, k: u32, m: u32) -> vec2<u32> {
    let o = 2u * ((plane * params.ys_rows + (m - params.ys_y0)) * params.chroma_w + k);
    return vec2<u32>(ys[o], ys[o + 1u]);
}

fn clamp_index(k: i32, n: u32) -> u32 {
    return u32(clamp(k, 0, i32(n) - 1));
}

// a0 * (b0 * v00 + b1 * v01) + a1 * (b0 * v10 + b1 * v11).
fn bilinear(ay: Axis, ax: Axis, v00: vec2<u32>, v01: vec2<u32>, v10: vec2<u32>, v11: vec2<u32>) -> vec2<u32> {
    let top = f64_add(f64_mul(ax.w0, v00), f64_mul(ax.w1, v01));
    let bottom = f64_add(f64_mul(ax.w0, v10), f64_mul(ax.w1, v11));
    return f64_add(f64_mul(ay.w0, top), f64_mul(ay.w1, bottom));
}

fn lattice(plane: u32, x: u32, r: u32) -> f32 {
    let base = plane * (params.width + params.height);
    let ay = axis(base + r);
    let ax = axis(base + params.height + x);
    let y0 = clamp_index(ay.k, params.chroma_h);
    let y1 = clamp_index(ay.k + 1, params.chroma_h);
    let x0 = clamp_index(ax.k, params.chroma_w);
    let x1 = clamp_index(ax.k + 1, params.chroma_w);
    let cs = bilinear(ay, ax,
        f64_from_f32(chroma_value(plane, x0, y0)), f64_from_f32(chroma_value(plane, x1, y0)),
        f64_from_f32(chroma_value(plane, x0, y1)), f64_from_f32(chroma_value(plane, x1, y1)));
    let yw = bilinear(ay, ax,
        ys_at(plane, x0, y0), ys_at(plane, x1, y0), ys_at(plane, x0, y1), ys_at(plane, x1, y1));
    return f64_to_f32(f64_div(f64_mul(f64_from_f32(weight(x, r)), cs), yw));
}

// --- conversion to RGB ----------------------------------------------------

fn convert(y: f32, u_in: f32, v_in: f32) -> vec3<f32> {
    var u = u_in;
    var v = v_in;
    if params.has_shadow != 0u {
        let d = y - params.sc_black;
        var t = clamp_host((d - params.sc_start) * params.sc_slope, 0.0, 1.0);
        t = clamp_host(params.sc_offset + rounded(t * params.sc_gain), 0.0, 1.0);
        u = rounded(t * (rounded(params.sc_target0 * d) - u)) + u;
        v = rounded(t * (rounded(d * params.sc_target1) - v)) + v;
    }
    let a = params.ycc_a;
    let b = params.ycc_b;
    var rgb = vec3<f32>(
        clamp_host((y + rounded(b * u)) + rounded(a * v), 0.0, params.code_max),
        clamp_host((y + rounded(b * u)) + rounded(b * v), 0.0, params.code_max),
        clamp_host((y + rounded(a * u)) + rounded(b * v), 0.0, params.code_max),
    );
    if params.linear == 0u {
        rgb = vec3<f32>(
            clamp_host(decompand(rgb.x), 0.0, params.curve_clamp),
            clamp_host(decompand(rgb.y), 0.0, params.curve_clamp),
            clamp_host(decompand(rgb.z), 0.0, params.curve_clamp),
        );
    }
    return rgb;
}

// --- colour stages ----------------------------------------------------------

// `mat3_apply_f32`: (m0 * v0 + m1 * v1) + m2 * v2 per row.
fn mat_apply(m: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        (rounded(m[0].x * v.x) + rounded(m[0].y * v.y)) + rounded(m[0].z * v.z),
        (rounded(m[1].x * v.x) + rounded(m[1].y * v.y)) + rounded(m[1].z * v.z),
        (rounded(m[2].x * v.x) + rounded(m[2].y * v.y)) + rounded(m[2].z * v.z),
    );
}

// `SoftClipF32::apply`.
fn soft_clip(c: vec3<f32>) -> vec3<f32> {
    let black = params.black;
    let c3 = mat_apply(params.desaturate, c);
    let d = c - vec3<f32>(black);
    let sum = max((d.x + d.y) + d.z, C_SUM_FLOOR);
    let mx = max(max(d.x, d.y), d.z);
    let mn = min(min(d.x, d.y), d.z);
    let s = quot(0.5 * ((sum + mx) - 4.0 * mn), sum);
    var sp = s;
    if s > params.clip_threshold {
        sp = params.knee_b + rounded(params.knee_a * s);
    }
    var r = 0.0;
    if s > 0.0 {
        r = quot(sp, s) - 1.0;
    }
    let l = clamp_host(sum * params.shadow_scale, 0.0, 1.0);
    let w = -(l * r) * params.clip_gain;
    return vec3<f32>(
        c.x + rounded((c3.x - c.x) * w),
        c.y + rounded((c3.y - c.y) * w),
        c.z + rounded((c3.z - c.z) * w),
    );
}

// x^e for x >= 0, with the host's 0^e = 0.
fn power(x: f32, e: f32) -> f32 {
    return select(pow(x, e), 0.0, x == 0.0);
}

// `Transfer::encode`. The curves use the device's `log` and `pow`, which
// are not correctly rounded: this is the one step that may differ from the
// host.
fn encode(x: f32) -> f32 {
    switch params.transfer {
        case 1u: {
            if x < C_FILM_CUT {
                return rounded(C_FILM_D * x) + C_FILM_E;
            }
            return rounded(C_FILM_A * log(x + C_FILM_B)) + C_FILM_C;
        }
        case 2u: {
            if x < C_709_CUT {
                return C_709_SLOPE * x;
            }
            return rounded(C_709_GAIN * power(max(x, 0.0), C_709_POWER)) - C_709_OFFSET;
        }
        case 3u: {
            return power(clamp_host(x, 0.0, 1.0), C_INV_GAMMA);
        }
        case 4u: {
            let c = clamp_host(x, 0.0, 1.0);
            if c <= C_SRGB_CUT {
                return C_SRGB_SLOPE * c;
            }
            return rounded(C_SRGB_GAIN * power(c, C_INV_GAMMA)) - C_SRGB_OFFSET;
        }
        default: {
            return x;
        }
    }
}

// `v` unchanged and opaque, at the boundary between stages: the host
// stores every stage's values, and a compiler that sees `(x + black) -
// black` across two stages may otherwise fold it to `x`.
fn rounded3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(rounded(v.x), rounded(v.y), rounded(v.z));
}

fn colour(rgb_in: vec3<f32>) -> vec3<f32> {
    let rgb = rounded3(rgb_in);
    let stage = params.stage;
    if stage == 0u {
        return rgb;
    }
    let black = params.black;
    let gains = vec3<f32>(params.gain_r, params.gain_g, params.gain_b);
    var c = vec3<f32>(
        min(rounded((rgb.x - black) * gains.x) + black, params.white_clamp),
        min(rounded((rgb.y - black) * gains.y) + black, params.white_clamp),
        min(rounded((rgb.z - black) * gains.z) + black, params.white_clamp),
    );
    c = rounded3(c);
    if stage == 1u {
        return c;
    }
    // The gamut or XYZ matrix about black.
    c = rounded3(mat_apply(params.matrix, c - vec3<f32>(black)) + vec3<f32>(black));
    if stage <= 3u {
        return c;
    }
    if params.has_clip != 0u {
        c = rounded3(soft_clip(c));
    }
    if stage == 4u {
        return c;
    }
    let s = params.scale;
    return vec3<f32>(encode((c.x - black) * s), encode((c.y - black) * s), encode((c.z - black) * s));
}

// Convert, colour and store the pixel of the crop at (ox, oy).
fn finish(ox: u32, oy: u32, y: f32, u: f32, v: f32) {
    let out = colour(convert(y, u, v));
    let o = oy * params.crop_w + ox;
    out_r[o] = out.x;
    out_g[o] = out.y;
    out_b[o] = out.z;
}

// --- entry points, one per interpolation ------------------------------------

// The frame pixel of an invocation, or false past the band.
fn pixel(id: vec3<u32>) -> bool {
    return id.x < params.crop_w && id.y < params.band_rows;
}

@compute @workgroup_size(16, 16)
fn develop_direct(@builtin(global_invocation_id) id: vec3<u32>) {
    if !pixel(id) {
        return;
    }
    let x = params.crop_x + id.x;
    let r = params.band_y0 + id.y;
    let u = f32(chroma_code(0u, x, r));
    let v = f32(chroma_code(1u, x, r));
    finish(id.x, r - params.crop_y, f32(luma_code(x, r)), u, v);
}

@compute @workgroup_size(16, 16)
fn develop_guided(@builtin(global_invocation_id) id: vec3<u32>) {
    if !pixel(id) {
        return;
    }
    let x = params.crop_x + id.x;
    let r = params.band_y0 + id.y;
    let u = guided(0u, i32(x), i32(r));
    let v = guided(1u, i32(x), i32(r));
    finish(id.x, r - params.crop_y, f32(luma_code(x, r)), u, v);
}

@compute @workgroup_size(16, 16)
fn develop_ratio(@builtin(global_invocation_id) id: vec3<u32>) {
    if !pixel(id) {
        return;
    }
    let x = params.crop_x + id.x;
    let r = params.band_y0 + id.y;
    let u = ratio(0u, i32(x), i32(r));
    let v = ratio(1u, i32(x), i32(r));
    finish(id.x, r - params.crop_y, luma_value(x, r), u, v);
}

@compute @workgroup_size(16, 16)
fn develop_lattice(@builtin(global_invocation_id) id: vec3<u32>) {
    if !pixel(id) {
        return;
    }
    let x = params.crop_x + id.x;
    let r = params.band_y0 + id.y;
    let u = lattice(0u, x, r);
    let v = lattice(1u, x, r);
    finish(id.x, r - params.crop_y, luma_value(x, r), u, v);
}
