// IEEE 754 binary64 arithmetic from 32-bit integer operations, for the
// passes the host runs in double precision. WGSL has no portable f64, and
// the host's results must be repeated bit for bit, so each operation
// computes the exact result and rounds it to nearest, ties to even, as
// the host's f64 operation does.
//
// A value is its bit pattern as vec2<u32>(low word, high word). The
// operands and results of the passes are zero or normal numbers far from
// the overflow and underflow thresholds; subnormal operands count as zero
// and results that would overflow or underflow are not handled. Signed
// zeros follow IEEE 754 (x - x = +0, -0 + -0 = -0, signs of products and
// quotients).

const SIGN: u32 = 2147483648u;
const NO_SIGN: u32 = 2147483647u;
const HI_MANT: u32 = 1048575u;
const HI_ONE: u32 = 1048576u;

// --- 64-bit unsigned integers as vec2<u32>(low, high) ----------------------

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn ge64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

fn shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return vec2<u32>(0u, 0u);
    }
    if n >= 32u {
        return vec2<u32>(0u, a.x << (n - 32u));
    }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}

fn shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return vec2<u32>(0u, 0u);
    }
    if n >= 32u {
        return vec2<u32>(a.y >> (n - 32u), 0u);
    }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}

// `a >> n` with the bits shifted out ORed into bit 0 (the sticky bit).
fn shr64_sticky(a: vec2<u32>, n: u32) -> vec2<u32> {
    let r = shr64(a, n);
    let lost = any(shl64(r, n) != a);
    return vec2<u32>(r.x | select(0u, 1u, lost), r.y);
}

fn clz64(a: vec2<u32>) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}

// --- unpacked numbers ------------------------------------------------------

// A nonzero number is (-1)^s * m * 2^(e - 62) with m in [2^62, 2^63): the
// 53-bit significand shifted up by 10 bits, which leave room for the
// guard, round and sticky bits of the operations.
struct Unpacked {
    s: u32,
    e: i32,
    m: vec2<u32>,
    zero: bool,
}

fn unpack(a: vec2<u32>) -> Unpacked {
    let field = (a.y >> 20u) & 2047u;
    let m = vec2<u32>(a.x, (a.y & HI_MANT) | HI_ONE);
    return Unpacked(a.y >> 31u, i32(field) - 1023, shl64(m, 10u), field == 0u);
}

// Round m (leading bit at 62, 10 extra bits) to 53 bits, to nearest with
// ties to even, and pack.
fn pack(s: u32, e_in: i32, m_in: vec2<u32>) -> vec2<u32> {
    let extra = m_in.x & 1023u;
    var m = shr64(m_in, 10u);
    var e = e_in;
    if extra > 512u || (extra == 512u && (m.x & 1u) == 1u) {
        m = add64(m, vec2<u32>(1u, 0u));
        if m.y >= 2u * HI_ONE {
            m = shr64(m, 1u);
            e += 1;
        }
    }
    return vec2<u32>(m.x, (s << 31u) | (u32(e + 1023) << 20u) | (m.y & HI_MANT));
}

fn f64_zero(s: u32) -> vec2<u32> {
    return vec2<u32>(0u, s << 31u);
}

// |a| < |b|.
fn less_in_magnitude(a: vec2<u32>, b: vec2<u32>) -> bool {
    let ah = a.y & NO_SIGN;
    let bh = b.y & NO_SIGN;
    return ah < bh || (ah == bh && a.x < b.x);
}

// --- operations ------------------------------------------------------------

fn f64_from_f32(x: f32) -> vec2<u32> {
    let bits = bitcast<u32>(x);
    let field = (bits >> 23u) & 255u;
    if field == 0u {
        return f64_zero(bits >> 31u);
    }
    let mant = bits & 8388607u;
    let e = i32(field) - 127 + 1023;
    return vec2<u32>(mant << 29u, (bits & SIGN) | (u32(e) << 20u) | (mant >> 3u));
}

// Rounded to nearest f32, ties to even.
fn f64_to_f32(a: vec2<u32>) -> f32 {
    let u = unpack(a);
    if u.zero {
        return bitcast<f32>(u.s << 31u);
    }
    // 24 significand bits are bits 62..39 of m.
    var m = u.m.y >> 7u;
    var e = u.e;
    let rest = u.m.y & 127u;
    if rest > 64u || (rest == 64u && (u.m.x != 0u || (m & 1u) == 1u)) {
        m += 1u;
        if m >= 16777216u {
            m >>= 1u;
            e += 1;
        }
    }
    return bitcast<f32>((u.s << 31u) | (u32(e + 127) << 23u) | (m & 8388607u));
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = unpack(a);
    let ub = unpack(b);
    if ua.zero {
        if ub.zero {
            return f64_zero(ua.s & ub.s);
        }
        return b;
    }
    if ub.zero {
        return a;
    }
    var x = ua;
    var y = ub;
    if less_in_magnitude(a, b) {
        x = ub;
        y = ua;
    }
    let my = shr64_sticky(y.m, u32(x.e - y.e));
    var e = x.e;
    var m: vec2<u32>;
    if x.s == y.s {
        m = add64(x.m, my);
        if (m.y & SIGN) != 0u {
            m = shr64_sticky(m, 1u);
            e += 1;
        }
    } else {
        m = sub64(x.m, my);
        if m.x == 0u && m.y == 0u {
            return f64_zero(0u);
        }
        let shift = clz64(m) - 1u;
        m = shl64(m, shift);
        e -= i32(shift);
    }
    return pack(x.s, e, m);
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = unpack(a);
    let ub = unpack(b);
    let s = ua.s ^ ub.s;
    if ua.zero || ub.zero {
        return f64_zero(s);
    }
    // The 53-bit significands in 16-bit limbs, and their 106-bit product
    // in 16-bit columns.
    let ma = shr64(ua.m, 10u);
    let mb = shr64(ub.m, 10u);
    var la = array<u32, 4>(ma.x & 65535u, ma.x >> 16u, ma.y & 65535u, ma.y >> 16u);
    var lb = array<u32, 4>(mb.x & 65535u, mb.x >> 16u, mb.y & 65535u, mb.y >> 16u);
    var col = array<u32, 9>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) {
            let p = la[i] * lb[j];
            col[i + j] += p & 65535u;
            col[i + j + 1u] += p >> 16u;
        }
    }
    for (var k = 0u; k < 8u; k++) {
        col[k + 1u] += col[k] >> 16u;
        col[k] &= 65535u;
    }
    let w0 = col[0] | (col[1] << 16u);
    let w1 = col[2] | (col[3] << 16u);
    let w2 = col[4] | (col[5] << 16u);
    let w3 = col[6] | (col[7] << 16u);
    // The product's leading bit is bit 104 or 105; shift it to bit 62.
    let top = (w3 >> 9u) & 1u;
    let k = 10u + top;
    let lo = (w1 >> k) | (w2 << (32u - k));
    let hi = (w2 >> k) | (w3 << (32u - k));
    let sticky = w0 != 0u || (w1 << (32u - k)) != 0u;
    return pack(s, ua.e + ub.e + i32(top), vec2<u32>(lo | select(0u, 1u, sticky), hi));
}

// a / b for a nonzero b.
fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ua = unpack(a);
    let ub = unpack(b);
    let s = ua.s ^ ub.s;
    if ua.zero {
        return f64_zero(s);
    }
    var r = shr64(ua.m, 10u);
    let d = shr64(ub.m, 10u);
    var e = ua.e - ub.e;
    if !ge64(r, d) {
        r = shl64(r, 1u);
        e -= 1;
    }
    // Restoring division: 55 quotient bits (the leading one at bit 54),
    // then the sticky bit from the remainder.
    var q = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 55u; i++) {
        q = shl64(q, 1u);
        if ge64(r, d) {
            r = sub64(r, d);
            q.x |= 1u;
        }
        r = shl64(r, 1u);
    }
    let m = shl64(q, 8u);
    let sticky = r.x != 0u || r.y != 0u;
    return pack(s, e, vec2<u32>(m.x | select(0u, 1u, sticky), m.y));
}
