// Single-precision arithmetic with the host's rounding, for shaders that
// must repeat the host's results bit for bit. The including shader defines
// `opaque_zero()`, returning a 0 the compiler cannot see through: a word
// of a storage buffer. A zero from a uniform block is not enough: a
// driver was seen fusing a product with the following addition through
// an XOR with one.

// `x` unchanged, but opaque to the compiler: XOR with a zero it cannot
// see keeps a product from being fused with the following addition, which
// would skip the product's rounding.
fn rounded(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ opaque_zero());
}

// The next f32 after a finite nonzero x towards +infinity (up) or
// -infinity.
fn step_f32(x: f32, up: bool) -> f32 {
    let b = bitcast<u32>(x);
    // Away from zero adds one to the magnitude's bits, towards it subtracts.
    let away = up == (x > 0.0);
    return bitcast<f32>(select(b - 1u, b + 1u, away));
}

// a / b, correctly rounded like the host's division, which GPU division
// is not required to be. A first quotient from a reciprocal refined by one
// Newton step and corrected by its residual is within one unit in the last
// place; its exact residual a - q * b (a fused multiply-add) then says on
// which side the true quotient lies, and the neighbour on that side is
// taken when its residual is smaller. An exact quotient is kept as it is,
// which keeps the sign of a zero. The result is opaque, or a compiler may
// fold a following addition into the last multiply-add. Divisors here are
// nonzero and normal, and quotients normal or zero.
fn quot(a: f32, b: f32) -> f32 {
    let r0 = 1.0 / b;
    let r = fma(fma(-b, r0, 1.0), r0, r0);
    let q0 = a * r;
    let e0 = fma(-q0, b, a);
    if e0 == 0.0 {
        return rounded(q0);
    }
    let q = rounded(fma(e0, r, q0));
    let e = fma(-q, b, a);
    if e == 0.0 {
        return q;
    }
    let other = rounded(step_f32(q, (e > 0.0) == (b > 0.0)));
    let e2 = fma(-other, b, a);
    return select(q, other, abs(e2) < abs(e));
}

// The host's `f32::clamp`: below `lo` gives `lo`, above `hi` gives `hi`,
// anything else (a zero of either sign included) is kept.
fn clamp_host(x: f32, lo: f32, hi: f32) -> f32 {
    return select(select(x, hi, x > hi), lo, x < lo);
}
