//! From coded planes to linear camera RGB (`docs/format.md` section 10).
//!
//! The coded planes are a luma-like code plane `Y` at full resolution and
//! two half-resolution colour-difference planes `C0` and `C1` sampled at
//! the native sites of two of the sensor's colour filters. Reconstruction
//! has three steps: bring the colour differences to full resolution (the
//! method depends on the sensor family), convert the three codes to RGB
//! codes, and undo the camera's square-root companding to reach linear
//! sensor values on a 16-bit scale.
//!
//! The parameters of the sensor family are in [`CameraParams`]; known
//! cameras are listed in [`crate::camera`].

use crate::decoder::{Frame, PlaneSizes};
use crate::error::{Error, Result};
use crate::scale::Scale;

/// How the half-resolution colour differences are brought to full resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaMethod {
    /// Directional interpolation guided by luma differences, in the code domain.
    LumaGuided,
    /// Colour-ratio interpolation over the nearest native sites, in the code domain.
    Ratio,
    /// Colour-ratio interpolation in linear light (luma and chroma linearised first).
    RatioLinear,
    /// Bilinear colour-ratio interpolation on the anisotropic lattice of a
    /// four-colour sensor, in linear light.
    Lattice,
}

/// The piecewise companding curve from 12-bit codes to 16-bit linear values:
/// `k1*x + k0` below `threshold`, `q0 + (q2*x + q1)*x` from it on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decompand {
    /// Slope of the linear segment.
    pub k1: f32,
    /// Offset of the linear segment.
    pub k0: f32,
    /// Quadratic coefficient.
    pub q2: f32,
    /// Linear coefficient of the quadratic segment.
    pub q1: f32,
    /// Constant of the quadratic segment.
    pub q0: f32,
    /// Code at which the quadratic segment starts.
    pub threshold: f32,
    /// Upper clamp of the linear output (0 = none).
    pub clamp: f32,
}

impl Decompand {
    /// Evaluate the curve without clamping.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        if x < self.threshold {
            x * self.k1 + self.k0
        } else {
            self.q0 + (self.q2 * x + self.q1) * x
        }
    }

    /// Evaluate the curve and clamp to `[0, clamp]`.
    #[inline]
    pub fn eval_clamped(&self, x: f32) -> f32 {
        self.eval(x).clamp(0.0, self.clamp)
    }
}

/// Shadow chroma desaturation of four-colour sensors, applied to the
/// linearised codes before the RGB conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowChroma {
    /// Black level subtracted from luma.
    pub black: f32,
    /// Ramp start.
    pub start: f32,
    /// Ramp slope.
    pub slope: f32,
    /// Blend offset.
    pub offset: f32,
    /// Blend gain.
    pub gain: f32,
    /// Target chroma per unit luma, first plane.
    pub target0: f32,
    /// Target chroma per unit luma, second plane.
    pub target1: f32,
}

impl ShadowChroma {
    /// The shadow stage of a four-colour sensor with black level `black`,
    /// for a frame developed with white-balance gains `white_balance`
    /// (camera R, G, B multipliers, such as [`crate::color::Pipeline`]'s
    /// `gains`). The targets are the colour differences, per unit luma, of
    /// the camera RGB that the gains turn into neutral grey, so shadows
    /// fade towards the developed white.
    pub fn new(black: f32, white_balance: [f64; 3]) -> ShadowChroma {
        let [r, g, b] = white_balance.map(|v| 1.0 / v as f32);
        let sum = r + g + b;
        ShadowChroma {
            black,
            start: 0.0,
            slope: 0.02,
            offset: 0.5,
            gain: -0.5,
            target0: 1.5 * (b - g) / sum,
            target1: 1.5 * (r - g) / sum,
        }
    }
}

/// Sensor-family parameters needed to turn coded planes into linear RGB.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraParams {
    /// Chroma reconstruction method.
    pub method: ChromaMethod,
    /// Colour filter phase: which of the four positions of a 2x2 cell holds
    /// the native site of each difference plane (`docs/format.md` 10.1).
    pub phase: u8,
    /// Colour conversion coefficients `(a, b)`: `R = Y + b*C0 + a*C1`,
    /// `G = Y + b*C0 + b*C1`, `B = Y + a*C0 + b*C1`.
    pub ycc: (f32, f32),
    /// Upper clamp of the RGB codes before linearisation.
    pub code_max: f32,
    /// Companding curve.
    pub decompand: Decompand,
    /// Linear value of a zero colour difference (the curve at its threshold).
    pub chroma_zero: f32,
    /// Lower bound of the luma weight used by the ratio and lattice methods.
    pub chroma_floor: f32,
    /// Offset subtracted from luma before it is used as a weight.
    pub chroma_offset: f32,
    /// Black level of the linear output.
    pub black: f32,
    /// Shadow chroma stage of four-colour sensors.
    pub shadow_chroma: Option<ShadowChroma>,
}

impl CameraParams {
    /// Whether the planes are linearised before the RGB conversion.
    pub fn linear_input(&self) -> bool {
        matches!(
            self.method,
            ChromaMethod::RatioLinear | ChromaMethod::Lattice
        )
    }
}

/// A rectangle of the coded picture, in luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x: usize,
    /// Top edge.
    pub y: usize,
    /// Width.
    pub width: usize,
    /// Height.
    pub height: usize,
}

/// Linear camera RGB, interleaved `f32`, 16-bit scale (black at
/// [`CameraParams::black`]), not white balanced.
#[derive(Clone, Debug)]
pub struct Rgb {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` samples, row-major, R G B.
    pub data: Vec<f32>,
    /// Black level of the samples.
    pub black: f32,
}

impl Rgb {
    /// Samples (`3 * width * height`) of the RGB of a crop, the size an
    /// output buffer of [`convert_into`] or [`reconstruct_into`] needs.
    pub fn len_for(crop: Rect) -> usize {
        3 * crop.width * crop.height
    }

    /// The same image as three planes, R, G and B.
    pub fn to_planar(&self) -> RgbPlanes {
        let n = self.width * self.height;
        let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
        for px in self.data[..3 * n].chunks_exact(3) {
            for (plane, &v) in planes.iter_mut().zip(px) {
                plane.push(v);
            }
        }
        RgbPlanes {
            width: self.width,
            height: self.height,
            planes,
            black: self.black,
        }
    }

    /// The pixel at `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        let i = 3 * (y * self.width + x);
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }
}

/// Linear camera RGB like [`Rgb`], as three planes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RgbPlanes {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The R, G and B planes, each `width * height` samples, row-major.
    pub planes: [Vec<f32>; 3],
    /// Black level of the samples.
    pub black: f32,
}

impl RgbPlanes {
    /// Samples (`width * height`) of each plane of the RGB of a crop, the
    /// size each output plane of [`convert_planar_into`] needs.
    pub fn len_for(crop: Rect) -> usize {
        crop.width * crop.height
    }

    /// The pixel at `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        let i = y * self.width + x;
        [self.planes[0][i], self.planes[1][i], self.planes[2][i]]
    }
}

/// Native sites `(row, col)` within a 2x2 cell of `C0` and `C1` for each phase.
pub fn phase_sites(phase: u8) -> ((usize, usize), (usize, usize)) {
    match phase & 3 {
        0 => ((1, 0), (0, 1)),
        1 => ((0, 1), (1, 0)),
        2 => ((1, 1), (0, 0)),
        _ => ((0, 0), (1, 1)),
    }
}

/// A plane of `f32` samples, row-major and tightly packed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaneF {
    /// Width in samples.
    pub width: usize,
    /// Height in samples.
    pub height: usize,
    /// `width * height` samples.
    pub data: Vec<f32>,
}

impl PlaneF {
    /// A plane of zeros.
    pub fn new(width: usize, height: usize) -> Self {
        PlaneF {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    /// The sample at `(x, y)`.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Give the plane the size `width` x `height`, keeping its allocation
    /// when it is large enough. The samples are left unspecified: callers
    /// overwrite every one.
    fn reset(&mut self, width: usize, height: usize) {
        let n = width * height;
        if n > self.data.capacity() {
            // a fresh zeroed allocation is cheaper than growing and filling
            self.data = vec![0.0; n];
        } else {
            self.data.resize(n, 0.0);
        }
        self.width = width;
        self.height = height;
    }
}

// ---------------------------------------------------------------- luma-guided (code domain)

/// Directional half-step between the samples `cf` and `cs` whose luma
/// values are `yf` and `ys`, with the target luma `y`.
#[inline]
fn guided_part(cf: i32, cs: i32, yf: i32, y: i32, ys: i32, thr: i32) -> i32 {
    let med = yf.min(ys).max(yf.max(ys).min(y));
    let a = (med - yf).abs();
    let b = (ys - yf).abs();
    let n = 2 * a - b;
    let d = b.max(thr) as f32;
    let rcp = 1.0f32 / d;
    let diff = (cs - cf).clamp(-32768, 32767) * 2;
    let prod = (diff * n) as f32;
    let t = (prod * rcp).round_ties_even() as i32;
    let s = (cf + cs).clamp(-32768, 32767) * 2;
    (t + s).clamp(-32768, 32767)
}

/// Run `f(row, out_row)` over the rows of width `w` of `data`, in parallel
/// when enabled. Each output row is written by one call, so kernels that
/// read neighbouring rows read their inputs immutably and the result does
/// not depend on the scheduling.
fn for_rows<T: Send, F: Fn(usize, &mut [T]) + Sync>(data: &mut [T], w: usize, f: F) {
    if w == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, row)| f(r, row));
    }
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(w)
        .enumerate()
        .for_each(|(r, row)| f(r, row));
}

/// Run `f(row, out_row)` over the rows of a plane, in parallel when enabled.
fn rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut PlaneF, f: F) {
    let w = out.width;
    for_rows(&mut out.data, w, f);
}

/// `f` of every element of `src`, in order, in parallel when enabled.
fn map<S: Sync, T: Send, F: Fn(&S) -> T + Sync + Send>(src: &[S], f: F) -> Vec<T> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        src.par_iter().with_min_len(4096).map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    src.iter().map(f).collect()
}

/// Write `f` of every element of `src` to the same position of `dst`, in
/// parallel when enabled. The slices have equal lengths.
fn map_into<S: Sync, T: Send, F: Fn(&S) -> T + Sync + Send>(src: &[S], dst: &mut [T], f: F) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        dst.par_iter_mut()
            .with_min_len(4096)
            .zip(src.par_iter())
            .for_each(|(d, s)| *d = f(s));
    }
    #[cfg(not(feature = "parallel"))]
    dst.iter_mut().zip(src).for_each(|(d, s)| *d = f(s));
}

/// A plane of `width` x `height` holding `f` of every element of `src`.
fn map_plane<S: Sync, F: Fn(&S) -> f32 + Sync + Send>(
    src: &[S],
    width: usize,
    height: usize,
    f: F,
) -> PlaneF {
    PlaneF {
        width,
        height,
        data: map(src, f),
    }
}

fn upsample_guided(
    y: &[u16],
    w: usize,
    h: usize,
    c: &[i16],
    site: (usize, usize),
    thr: i32,
    out: &mut PlaneF,
) {
    let (hw, hh) = (w / 2, h / 2);
    let yv = |x: isize, r: isize| -> i32 {
        y[(r.clamp(0, h as isize - 1) as usize) * w + x.clamp(0, w as isize - 1) as usize] as i32
    };
    let cv = |k: isize, m: isize| -> i32 {
        c[(m.clamp(0, hh as isize - 1) as usize) * hw + k.clamp(0, hw as isize - 1) as usize] as i32
    };
    let (sr, sc) = (site.0 as isize, site.1 as isize);
    rows(out, |r, row| {
        let r = r as isize;
        let dr = (r - sr).rem_euclid(2);
        let m0 = (r - sr - dr).div_euclid(2);
        for x in 0..w as isize {
            let dc = (x - sc).rem_euclid(2);
            let k0 = (x - sc - dc).div_euclid(2);
            let yc = yv(x, r);
            let v = match (dr, dc) {
                (0, 0) => cv(k0, m0),
                (0, _) => {
                    (guided_part(
                        cv(k0, m0),
                        cv(k0 + 1, m0),
                        yv(x - 1, r),
                        yc,
                        yv(x + 1, r),
                        thr,
                    ) + 2)
                        >> 2
                }
                (_, 0) => {
                    (guided_part(
                        cv(k0, m0),
                        cv(k0, m0 + 1),
                        yv(x, r - 1),
                        yc,
                        yv(x, r + 1),
                        thr,
                    ) + 2)
                        >> 2
                }
                _ => {
                    let p2 = guided_part(
                        cv(k0, m0 + 1),
                        cv(k0 + 1, m0),
                        yv(x - 1, r + 1),
                        yc,
                        yv(x + 1, r - 1),
                        thr,
                    );
                    let p1 = guided_part(
                        cv(k0, m0),
                        cv(k0 + 1, m0 + 1),
                        yv(x - 1, r - 1),
                        yc,
                        yv(x + 1, r + 1),
                        thr,
                    );
                    (p2 + p1 + 4) >> 3
                }
            };
            row[x as usize] = v as f32;
        }
    });
}

// ---------------------------------------------------------------- colour ratio

/// Colour-ratio interpolation: `yw` is the full-resolution luma weight,
/// `cs` the half-size (`hw` x `hh`) chroma whose sample `(k, m)` sits at
/// luma position `(2k + site.1, 2m + site.0)`. Every neighbour read is a
/// native site; missing neighbours (outside the picture, or past the
/// half-size plane) count as zero and are still added, so the sums keep
/// their operation order. `cols_first` sums the luma weights of a diagonal
/// position in the order top-left, bottom-left, top-right, bottom-right
/// instead of top-left, top-right, bottom-left, bottom-right.
fn upsample_ratio(
    yw: &PlaneF,
    cs: &[f32],
    (hw, hh): (usize, usize),
    site: (usize, usize),
    cols_first: bool,
    out: &mut PlaneF,
) {
    let (w, h) = (yw.width, yw.height);
    let (sr, sc) = (site.0 as isize, site.1 as isize);
    let inside = |x: isize, r: isize| x >= 0 && r >= 0 && x < w as isize && r < h as isize;
    // chroma at the native site (x, r)
    let c = |x: isize, r: isize| -> f32 {
        if !inside(x, r) {
            return 0.0;
        }
        let (k, m) = (((x - sc) / 2) as usize, ((r - sr) / 2) as usize);
        if k < hw && m < hh {
            cs[m * hw + k]
        } else {
            0.0
        }
    };
    // luma weight at the native site (x, r)
    let y = |x: isize, r: isize| -> f32 {
        if inside(x, r) {
            yw.at(x as usize, r as usize)
        } else {
            0.0
        }
    };
    rows(out, |r, row| {
        let r = r as isize;
        let dr = (r - sr).rem_euclid(2);
        for x in 0..w as isize {
            let dc = (x - sc).rem_euclid(2);
            let v = match (dr, dc) {
                (0, 0) => c(x, r),
                (0, _) => {
                    yw.at(x as usize, r as usize) * (c(x - 1, r) + c(x + 1, r))
                        / (y(x - 1, r) + y(x + 1, r))
                }
                (_, 0) => {
                    yw.at(x as usize, r as usize) * (c(x, r - 1) + c(x, r + 1))
                        / (y(x, r - 1) + y(x, r + 1))
                }
                _ => {
                    let n = c(x - 1, r - 1) + c(x + 1, r - 1) + c(x - 1, r + 1) + c(x + 1, r + 1);
                    let d = if cols_first {
                        y(x - 1, r - 1) + y(x - 1, r + 1) + y(x + 1, r - 1) + y(x + 1, r + 1)
                    } else {
                        y(x - 1, r - 1) + y(x + 1, r - 1) + y(x - 1, r + 1) + y(x + 1, r + 1)
                    };
                    yw.at(x as usize, r as usize) * n / d
                }
            };
            row[x as usize] = v;
        }
    });
}

// ---------------------------------------------------------------- lattice

/// Per position along an axis of `n` samples, the first lattice neighbour
/// (index into the half-size plane, unclamped) and the bilinear weights of
/// it and the next, for samples centred at `c` within their 2x2 cell. The
/// weights are derived in double precision and stored as `f32` for the
/// single-precision sums of [`upsample_lattice`].
pub(crate) fn axis(n: usize, c: f64) -> Vec<(isize, f32, f32)> {
    (0..n)
        .map(|i| {
            let t = (i as f64 - c) / 2.0;
            let k0 = t.floor();
            let fr = t - k0;
            (k0 as isize, (1.0 - fr) as f32, fr as f32)
        })
        .collect()
}

/// Weights of the four luma samples of a cell at a chroma sample centre
/// `(cy, cx)`: top-left, top-right, bottom-left, bottom-right. Derived in
/// double precision, stored as `f32`.
pub(crate) fn centre_weights(centre: (f64, f64)) -> [f32; 4] {
    let (cy, cx) = centre;
    [
        ((1.0 - cy) * (1.0 - cx)) as f32,
        ((1.0 - cy) * cx) as f32,
        (cy * (1.0 - cx)) as f32,
        (cy * cx) as f32,
    ]
}

/// Lattice interpolation of one half-size plane `c` whose samples sit at
/// `(2i + cy, 2j + cx)` in luma samples. The per-sample sums are in single
/// precision, in this order: the luma weight at a sample centre is
/// `((s0 * y00 + s1 * y01) + s2 * y10) + s3 * y11` over the cell's samples;
/// a bilinear value is `a0 * (b0 * v00 + b1 * v01) + a1 * (b0 * v10 + b1 * v11)`;
/// the output is `yw * bilinear(c) / bilinear(ys)`.
fn upsample_lattice(yw: &PlaneF, c: &[f32], centre: (f64, f64), out: &mut PlaneF) {
    let (w, h) = (yw.width, yw.height);
    let (hw, hh) = (w / 2, h / 2);
    let s = centre_weights(centre);
    // luma weight at the chroma sample centres
    let mut ys = vec![0f32; hw * hh];
    for_rows(&mut ys, hw, |i, row| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((s[0] * yw.at(2 * j, 2 * i) + s[1] * yw.at(2 * j + 1, 2 * i))
                + s[2] * yw.at(2 * j, 2 * i + 1))
                + s[3] * yw.at(2 * j + 1, 2 * i + 1);
        }
    });
    let ay = axis(h, centre.0);
    let ax = axis(w, centre.1);
    let clampi = |k: isize, n: usize| k.clamp(0, n as isize - 1) as usize;
    rows(out, |r, row| {
        let (ky, a0, a1) = ay[r];
        let (y0, y1) = (clampi(ky, hh), clampi(ky + 1, hh));
        for (x, &(kx, b0, b1)) in ax.iter().enumerate() {
            let (x0, x1) = (clampi(kx, hw), clampi(kx + 1, hw));
            let bil = |a: &[f32]| {
                a0 * (b0 * a[y0 * hw + x0] + b1 * a[y0 * hw + x1])
                    + a1 * (b0 * a[y1 * hw + x0] + b1 * a[y1 * hw + x1])
            };
            row[x] = yw.at(x, r) * bil(c) / bil(&ys);
        }
    });
}

/// Linearise a colour difference: `sign(c) * 0.5 * (curve(threshold + 4|c|) - zero)`.
#[inline]
fn linearise_chroma(p: &CameraParams, c: f32) -> f32 {
    let s = if c < 0.0 { -0.5 } else { 0.5 };
    s * (p.decompand.eval(p.decompand.threshold + (4.0 * c).abs()) - p.chroma_zero)
}

/// Position `(cy, cx)` of the samples of each colour-difference plane inside
/// their 2x2 cell of luma samples, at the scale of `frame`
/// (`docs/format.md` section 10.5).
///
/// At full scale a plane sits on its native site (0 or 1 per axis) for the
/// two-colour sensors and at `(1/2, 1/6)` for the four-colour sensors. A plane
/// decoded at `1/f` of the full size averages `f` full-size samples per axis,
/// which moves the sample to `((f - 1)/2 + c) / f`.
pub fn lattice_centres(frame: &Frame, p: &CameraParams) -> [(f64, f64); 2] {
    centres(frame.header.mode, frame.scale, p)
}

/// [`lattice_centres`] of a frame of codec mode `mode` decoded at `scale`.
pub(crate) fn centres(
    mode: crate::header::Mode,
    scale: Scale,
    p: &CameraParams,
) -> [(f64, f64); 2] {
    let (n, d) = scale.ratio(mode);
    let f = d as f64 / n as f64;
    let at = |c: f64| ((f - 1.0) / 2.0 + c) / f;
    if p.method == ChromaMethod::Lattice {
        let c = (at(0.5), at(1.0 / 6.0));
        return [c, c];
    }
    let (s0, s1) = phase_sites(p.phase);
    [
        (at(s0.0 as f64), at(s0.1 as f64)),
        (at(s1.0 as f64), at(s1.1 as f64)),
    ]
}

/// The interpolated stage: luma and both colour differences at the full
/// size of the decoded picture, ready for the per-pixel conversion to RGB
/// ([`convert`]). Made by [`interpolate`].
///
/// What the samples hold depends on the chroma method of the
/// [`CameraParams`] they were made with ([`Planes::linear`] tells the two
/// cases apart):
///
/// - [`ChromaMethod::LumaGuided`] and [`ChromaMethod::Ratio`] (and every
///   classic-layout frame decoded at a reduced scale): code values. `luma`
///   holds the 12-bit luma codes (`0..=4095`), `c0` and `c1` the signed
///   colour differences on the same code scale, zero for a neutral sample.
/// - [`ChromaMethod::RatioLinear`] and [`ChromaMethod::Lattice`]: linear
///   light on the 16-bit scale. `luma` is the companding curve of the luma
///   code ([`Decompand::eval`], black at [`CameraParams::black`]); `c0` and
///   `c1` are the colour differences linearised about
///   [`CameraParams::chroma_zero`] (`sign(c) * 0.5 * (curve(threshold +
///   4|c|) - chroma_zero)`), zero for a neutral sample.
///
/// In both cases the luma is stored as it is: [`CameraParams::chroma_offset`]
/// and [`CameraParams::chroma_floor`] only shape the interpolation weights
/// and are not applied to `luma`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Planes {
    /// Luma, one sample per pixel of the decoded picture.
    pub luma: PlaneF,
    /// First colour difference, at the luma size.
    pub c0: PlaneF,
    /// Second colour difference, at the luma size.
    pub c1: PlaneF,
    /// Whether the planes are linear light (`true`) or code values.
    pub linear: bool,
}

impl Planes {
    /// The `(width, height)` of each plane [`interpolate`] makes from
    /// `frame`: the luma size. Each plane holds `width * height` samples.
    pub fn size_for(frame: &Frame) -> (usize, usize) {
        (frame.width(), frame.height())
    }

    /// Width of the planes, the width of the decoded picture.
    pub fn width(&self) -> usize {
        self.luma.width
    }

    /// Height of the planes, the height of the decoded picture.
    pub fn height(&self) -> usize {
        self.luma.height
    }
}

/// Linear luma, written to `yk`, and its weight `max(Y - offset, floor)`
/// for the linear methods.
fn linear_luma(frame: &Frame, p: &CameraParams, yk: &mut PlaneF) -> PlaneF {
    let (w, h) = (frame.width(), frame.height());
    yk.reset(w, h);
    map_into(&frame.luma, &mut yk.data, |&y| p.decompand.eval(y as f32));
    map_plane(&yk.data, w, h, |&yl| {
        (yl - p.chroma_offset).max(p.chroma_floor)
    })
}

/// The interpolation [`interpolate`] runs on a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// Classic layout at a reduced scale: the colour differences already
    /// have the luma size and are used as they are (code values).
    Direct,
    /// [`ChromaMethod::LumaGuided`] at the full scale.
    Guided,
    /// [`ChromaMethod::Ratio`] at the full scale.
    Ratio,
    /// [`ChromaMethod::RatioLinear`] at the full scale.
    RatioLinear,
    /// Lattice interpolation: four-colour cameras at any scale and the
    /// colour-ratio cameras at reduced scales; linear light unless the
    /// method is [`ChromaMethod::Ratio`].
    Lattice {
        /// Whether the planes are linearised first.
        linear: bool,
    },
}

/// The interpolation for planes of `sizes` decoded at `scale` with the
/// parameters `p`, or the error [`interpolate`] returns for them.
pub(crate) fn path(sizes: PlaneSizes, scale: Scale, p: &CameraParams) -> Result<Path> {
    let (w, h) = sizes.luma;
    let linear = p.linear_input();
    let reduced_classic = sizes.chroma == sizes.luma;
    let reduced = scale != Scale::Full;
    if reduced_classic && linear {
        return Err(Error::InvalidArgument(
            "full-size chroma planes with a linear-light method",
        ));
    }
    if !reduced_classic && sizes.chroma != (w / 2, h / 2) {
        return Err(Error::InvalidArgument(
            "chroma planes are neither half nor full luma size",
        ));
    }
    if !reduced_classic && reduced && p.method == ChromaMethod::LumaGuided {
        return Err(Error::InvalidArgument(
            "luma-guided reconstruction of a reduced frame with half-size chroma",
        ));
    }
    Ok(match (p.method, reduced_classic, reduced) {
        (_, true, _) => Path::Direct,
        (ChromaMethod::LumaGuided, _, _) => Path::Guided,
        (ChromaMethod::Ratio, _, false) => Path::Ratio,
        (ChromaMethod::RatioLinear, _, false) => Path::RatioLinear,
        (method, _, _) => Path::Lattice {
            linear: method != ChromaMethod::Ratio,
        },
    })
}

/// Bring the colour differences of `frame` to full resolution with the
/// method of `p` and return the luma and colour-difference planes before
/// the conversion to RGB (see [`Planes`] for what they hold).
///
/// Full-scale frames use the method of `p`. Reduced frames of the classic
/// layout carry colour differences at the luma size, which are used as
/// they are; reduced frames of the colour-ratio cameras are interpolated on
/// a lattice, like the four-colour cameras (`docs/format.md` section 10.5).
/// [`reconstruct`] is this followed by [`convert`].
pub fn interpolate(frame: &Frame, p: &CameraParams) -> Result<Planes> {
    let mut out = Planes::default();
    interpolate_into(frame, p, &mut out)?;
    Ok(out)
}

/// [`interpolate`] into existing planes, for reusing their allocations
/// across frames. Each plane is resized to [`Planes::size_for`] `frame`,
/// reallocating only when it has too little capacity, and every sample is
/// overwritten. On error `out` is left unchanged.
pub fn interpolate_into(frame: &Frame, p: &CameraParams, out: &mut Planes) -> Result<()> {
    let (w, h) = Planes::size_for(frame);
    let (hw, hh) = (w / 2, h / 2);
    let path = path(frame.sizes(), frame.scale, p)?;
    out.linear = p.linear_input();
    let Planes { luma, c0, c1, .. } = out;
    for plane in [&mut *luma, &mut *c0, &mut *c1] {
        plane.reset(w, h);
    }
    let codes = |v: &[i16]| map(v, |&v| v as f32);
    let luma_codes = |luma: &mut PlaneF| map_into(&frame.luma, &mut luma.data, |&y| y as f32);
    let (s0, s1) = phase_sites(p.phase);
    let linearised = |v: &[i16]| map(v, |&v| linearise_chroma(p, v as f32));
    match path {
        Path::Direct => {
            luma_codes(luma);
            map_into(&frame.chroma[0], &mut c0.data, |&v| v as f32);
            map_into(&frame.chroma[1], &mut c1.data, |&v| v as f32);
        }
        Path::Guided => {
            let thr = p.chroma_floor as i32;
            upsample_guided(&frame.luma, w, h, &frame.chroma[0], s0, thr, c0);
            upsample_guided(&frame.luma, w, h, &frame.chroma[1], s1, thr, c1);
            luma_codes(luma);
        }
        Path::Ratio => {
            let (off, flo) = (p.chroma_offset as i32, p.chroma_floor as i32);
            let yw = map_plane(&frame.luma, w, h, |&y| (y as i32 - off).max(flo) as f32);
            let (cs0, cs1) = (codes(&frame.chroma[0]), codes(&frame.chroma[1]));
            ratio_planes(&yw, &cs0, &cs1, hw, hh, s0, s1, c0, c1, [false; 2]);
            luma_codes(luma);
        }
        Path::RatioLinear => {
            let yw = linear_luma(frame, p, luma);
            let (cs0, cs1) = (linearised(&frame.chroma[0]), linearised(&frame.chroma[1]));
            ratio_planes(&yw, &cs0, &cs1, hw, hh, s0, s1, c0, c1, [false; 2]);
        }
        // Colour-ratio cameras at a reduced scale, and four-colour cameras at
        // any scale: lattice interpolation, in code values for the ratio
        // method and in linear light otherwise.
        Path::Lattice { linear } => {
            let [k0, k1] = lattice_centres(frame, p);
            let (yw, cs0, cs1) = if !linear {
                let yw = map_plane(&frame.luma, w, h, |&y| {
                    (y as f32 - p.chroma_offset).max(p.chroma_floor)
                });
                luma_codes(luma);
                (yw, codes(&frame.chroma[0]), codes(&frame.chroma[1]))
            } else {
                let yw = linear_luma(frame, p, luma);
                (
                    yw,
                    linearised(&frame.chroma[0]),
                    linearised(&frame.chroma[1]),
                )
            };
            upsample_lattice(&yw, &cs0, k0, c0);
            upsample_lattice(&yw, &cs1, k1, c1);
        }
    }
    Ok(())
}

/// Where the conversion writes: one interleaved RGB buffer, or one buffer
/// per channel. Each holds at least the samples of the output.
enum RgbOut<'a> {
    Interleaved(&'a mut [f32]),
    Planar([&'a mut [f32]; 3]),
}

/// Per-pixel conversion of full-size planes to linear RGB, written to
/// `out`: `yk`, `c0`, `c1` return the luma and colour differences of
/// output pixel `(xi, ri)`. Both layouts run the same per-pixel arithmetic,
/// so their values are identical.
fn convert_with<Fy, F0, F1>(
    p: &CameraParams,
    linear: bool,
    width: usize,
    height: usize,
    (yk, c0, c1): (Fy, F0, F1),
    out: RgbOut<'_>,
) where
    Fy: Fn(usize, usize) -> f32 + Sync,
    F0: Fn(usize, usize) -> f32 + Sync,
    F1: Fn(usize, usize) -> f32 + Sync,
{
    if width == 0 {
        return;
    }
    let (a, b) = p.ycc;
    let pixel = |xi: usize, ri: usize| -> [f32; 3] {
        let y = yk(xi, ri);
        let mut u = c0(xi, ri);
        let mut v = c1(xi, ri);
        if let Some(sc) = &p.shadow_chroma {
            let d = y - sc.black;
            let t = ((d - sc.start) * sc.slope).clamp(0.0, 1.0);
            let t = (sc.offset + t * sc.gain).clamp(0.0, 1.0);
            u = t * (sc.target0 * d - u) + u;
            v = t * (d * sc.target1 - v) + v;
        }
        let mut rgb = [
            (y + b * u + a * v).clamp(0.0, p.code_max),
            (y + b * u + b * v).clamp(0.0, p.code_max),
            (y + a * u + b * v).clamp(0.0, p.code_max),
        ];
        if !linear {
            for c in &mut rgb {
                *c = p.decompand.eval_clamped(*c);
            }
        }
        rgb
    };
    let n = width * height;
    match out {
        RgbOut::Interleaved(data) => {
            for_rows(&mut data[..3 * n], 3 * width, |ri, row| {
                for xi in 0..width {
                    row[3 * xi..3 * xi + 3].copy_from_slice(&pixel(xi, ri));
                }
            });
        }
        RgbOut::Planar([r, g, b]) => {
            type Rows<'r> = (usize, ((&'r mut [f32], &'r mut [f32]), &'r mut [f32]));
            let row = |(ri, ((rr, gr), br)): Rows<'_>| {
                for xi in 0..width {
                    let [vr, vg, vb] = pixel(xi, ri);
                    (rr[xi], gr[xi], br[xi]) = (vr, vg, vb);
                }
            };
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                r[..n]
                    .par_chunks_mut(width)
                    .zip(g[..n].par_chunks_mut(width))
                    .zip(b[..n].par_chunks_mut(width))
                    .enumerate()
                    .for_each(row);
            }
            #[cfg(not(feature = "parallel"))]
            r[..n]
                .chunks_mut(width)
                .zip(g[..n].chunks_mut(width))
                .zip(b[..n].chunks_mut(width))
                .enumerate()
                .for_each(row);
        }
    }
}

fn check_crop(w: usize, h: usize, crop: Rect) -> Result<()> {
    if crop.x + crop.width > w || crop.y + crop.height > h || crop.width == 0 || crop.height == 0 {
        return Err(Error::InvalidArgument("crop outside the coded picture"));
    }
    Ok(())
}

/// Check that a caller buffer holds at least `need` samples.
fn check_len(len: usize, need: usize) -> Result<()> {
    if len < need {
        return Err(Error::InvalidArgument("output buffer too small"));
    }
    Ok(())
}

/// Convert the rectangle `crop` of interpolated planes to linear camera
/// RGB: `R = Y + b*C0 + a*C1`, `G = Y + b*C0 + b*C1`, `B = Y + a*C0 + b*C1`
/// with `(a, b)` = [`CameraParams::ycc`], after the shadow chroma stage of
/// four-colour sensors, clamped to `[0, code_max]`; code-value planes are
/// then linearised with the companding curve.
///
/// `p` must be the parameters the planes were interpolated with.
pub fn convert(planes: &Planes, p: &CameraParams, crop: Rect) -> Result<Rgb> {
    let mut data = vec![0f32; Rgb::len_for(crop)];
    convert_into(planes, p, crop, &mut data)?;
    Ok(Rgb {
        width: crop.width,
        height: crop.height,
        data,
        black: p.black,
    })
}

/// [`convert`] into a caller buffer of interleaved RGB, for reusing one
/// buffer across frames. `out` must hold at least [`Rgb::len_for`] `crop`
/// samples; the first that many are written, row-major, and the rest are
/// left alone. Returns [`Error::InvalidArgument`] when `out` is too small
/// or the crop lies outside the planes.
pub fn convert_into(planes: &Planes, p: &CameraParams, crop: Rect, out: &mut [f32]) -> Result<()> {
    check_crop(planes.width(), planes.height(), crop)?;
    check_len(out.len(), Rgb::len_for(crop))?;
    let pl = planes;
    convert_with(
        p,
        pl.linear,
        crop.width,
        crop.height,
        (
            |x, r| pl.luma.at(crop.x + x, crop.y + r),
            |x, r| pl.c0.at(crop.x + x, crop.y + r),
            |x, r| pl.c1.at(crop.x + x, crop.y + r),
        ),
        RgbOut::Interleaved(out),
    );
    Ok(())
}

/// [`convert`] with the result as three planes, R, G and B, each row-major
/// and tightly packed, the layout GPU uploads and many raw developers want.
/// The values are identical to the interleaved form.
pub fn convert_planar(planes: &Planes, p: &CameraParams, crop: Rect) -> Result<RgbPlanes> {
    let n = crop.width * crop.height;
    let mut out: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; n]);
    let [r, g, b] = &mut out;
    convert_planar_into(planes, p, crop, [r, g, b])?;
    Ok(RgbPlanes {
        width: crop.width,
        height: crop.height,
        planes: out,
        black: p.black,
    })
}

/// [`convert_planar`] into caller-owned R, G and B planes, each holding at
/// least `crop.width * crop.height` samples ([`RgbPlanes::len_for`]); the
/// first that many of each are written. Returns
/// [`Error::InvalidArgument`] when a plane is too small or the crop lies
/// outside the planes.
pub fn convert_planar_into(
    planes: &Planes,
    p: &CameraParams,
    crop: Rect,
    out: [&mut [f32]; 3],
) -> Result<()> {
    check_crop(planes.width(), planes.height(), crop)?;
    for plane in &out {
        check_len(plane.len(), RgbPlanes::len_for(crop))?;
    }
    let pl = planes;
    convert_with(
        p,
        pl.linear,
        crop.width,
        crop.height,
        (
            |x, r| pl.luma.at(crop.x + x, crop.y + r),
            |x, r| pl.c0.at(crop.x + x, crop.y + r),
            |x, r| pl.c1.at(crop.x + x, crop.y + r),
        ),
        RgbOut::Planar(out),
    );
    Ok(())
}

/// Reconstruct linear camera RGB for the rectangle `crop` of the decoded
/// picture, at the scale the frame was decoded at (`crop` in samples of that
/// scale, see [`crate::Scale::apply`]).
///
/// This is [`interpolate`] followed by [`convert`]; call those to look at
/// the interpolated planes in between. Full-scale frames use the method of
/// `p`. Reduced frames of the classic layout carry colour differences at
/// the luma size and need no interpolation; reduced frames of the
/// colour-ratio cameras are interpolated on a lattice, like the four-colour
/// cameras (`docs/format.md` section 10.5).
pub fn reconstruct(frame: &Frame, p: &CameraParams, crop: Rect) -> Result<Rgb> {
    check_crop(frame.width(), frame.height(), crop)?;
    convert(&interpolate(frame, p)?, p, crop)
}

/// [`reconstruct`] into a caller buffer of interleaved RGB holding at least
/// [`Rgb::len_for`] `crop` samples (see [`convert_into`]). The interpolated
/// planes are temporary; to reuse them as well, call [`interpolate_into`]
/// and [`convert_into`].
pub fn reconstruct_into(
    frame: &Frame,
    p: &CameraParams,
    crop: Rect,
    out: &mut [f32],
) -> Result<()> {
    check_crop(frame.width(), frame.height(), crop)?;
    check_len(out.len(), Rgb::len_for(crop))?;
    convert_into(&interpolate(frame, p)?, p, crop, out)
}

// ---------------------------------------------------------------- anamorphic desqueeze

/// Vertical desqueeze of clips recorded through an anamorphic lens
/// (`docs/format.md` section 10.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Desqueeze {
    /// Two rows to one, for a 2x anamorphic lens.
    TwoToOne,
}

impl Desqueeze {
    /// The desqueeze for a clip's `anamorphic` metadata value (e.g. `"2x"`),
    /// if it is one this crate implements.
    pub fn from_metadata(value: &str) -> Option<Desqueeze> {
        match value.trim() {
            "2x" | "2.0x" => Some(Desqueeze::TwoToOne),
            _ => None,
        }
    }
}

/// Tap magnitudes of the 2:1 vertical filter: rows `2r-3 .. 2r+4` take
/// `-K0, -K1, K2, K3, K3, K2, -K1, -K0`.
#[allow(clippy::approx_constant)]
const DESQUEEZE_K: [f32; 4] = [0.00886, 0.04194, 0.1165, 0.4343];

/// Filter output row `r` of a plane from rows `y0 + 2r - 3 .. y0 + 2r + 4`,
/// each clamped to `[y0, y1]`, in single precision in the order written,
/// rounded half to even and clamped to `[lo, hi]`. `at(row, x)` reads the plane.
#[allow(clippy::too_many_arguments)]
fn desqueeze_row(
    at: impl Fn(usize, usize) -> f32,
    x: usize,
    r: usize,
    y0: usize,
    y1: usize,
    lo: f32,
    hi: f32,
) -> f32 {
    let k = DESQUEEZE_K;
    let c = (y0 + 2 * r) as isize;
    let v = |d: isize| at((c + d).clamp(y0 as isize, y1 as isize) as usize, x);
    let mut s = v(-3) * -k[0] - v(-2) * k[1];
    s += v(-1) * k[2];
    s += v(0) * k[3];
    s += v(1) * k[3];
    s += v(2) * k[2];
    s -= v(3) * k[1];
    s -= v(4) * k[0];
    s.round_ties_even().clamp(lo, hi)
}

/// Bilinear weights of the code-domain lattice used before a desqueeze, for
/// one plane with centre `(cy, cx)`: four pixel parities `(1,1), (1,0),
/// (0,1), (0,0)`, each with the weights of the bottom-left, bottom-right,
/// top-right and top-left neighbour, then the four luma weights of a site
/// (bottom row first). Products in double precision, stored as `f32`.
fn lattice_weights(centre: (f64, f64)) -> ([[f32; 4]; 4], [f32; 4]) {
    let (cy, cx) = centre;
    let mut g = [[0f32; 4]; 4];
    for (k, (pr, pc)) in [(1, 1), (1, 0), (0, 1), (0, 0)].into_iter().enumerate() {
        let t = (pr as f64 - cy) / 2.0;
        let a1 = t - t.floor();
        let a0 = 1.0 - a1;
        let t = (pc as f64 - cx) / 2.0;
        let b1 = t - t.floor();
        let b0 = 1.0 - b1;
        g[k] = [
            (a1 * b0) as f32,
            (a1 * b1) as f32,
            (a0 * b1) as f32,
            (a0 * b0) as f32,
        ];
    }
    let s = [
        (cy * (1.0 - cx)) as f32,
        (cy * cx) as f32,
        ((1.0 - cy) * cx) as f32,
        ((1.0 - cy) * (1.0 - cx)) as f32,
    ];
    (g, s)
}

/// Neighbour roles of the code-domain lattice.
#[derive(Clone, Copy)]
enum Nb {
    Bl,
    Br,
    Tr,
    Tl,
}

/// Summation order of the denominator and numerator of each pixel parity,
/// per plane (`docs/format.md` section 10.6): the four products are added
/// left to right.
const LATTICE_ORDER: [[([Nb; 4], [Nb; 4]); 4]; 2] = {
    use Nb::*;
    [
        [
            ([Bl, Br, Tr, Tl], [Bl, Br, Tr, Tl]),
            ([Tl, Bl, Br, Tr], [Bl, Br, Tr, Tl]),
            ([Tl, Bl, Br, Tr], [Br, Bl, Tr, Tl]),
            ([Tr, Bl, Br, Tl], [Bl, Br, Tr, Tl]),
        ],
        [
            ([Bl, Br, Tr, Tl], [Tl, Bl, Br, Tr]),
            ([Tl, Bl, Br, Tr], [Tr, Br, Bl, Tl]),
            ([Tl, Tr, Br, Bl], [Br, Bl, Tr, Tl]),
            ([Br, Bl, Tr, Tl], [Bl, Br, Tr, Tl]),
        ],
    ]
};

/// Code-domain lattice interpolation of plane `plane` to full size, in single
/// precision in the order the format prescribes, rounded half to even to
/// 16-bit codes.
fn lattice_codes(
    frame: &Frame,
    p: &CameraParams,
    plane: usize,
    centre: (f64, f64),
    linear: bool,
) -> Vec<i16> {
    let (w, h) = (frame.width(), frame.height());
    let (hw, hh) = (w / 2, h / 2);
    let (g, s) = lattice_weights(centre);
    let yv = |r: usize, x: usize| {
        let y = frame.luma[r * w + x] as f32;
        if linear { p.decompand.eval(y) } else { y }
    };
    let yp = |r: usize, x: usize| (yv(r, x) - p.chroma_offset).max(p.chroma_floor);
    let mut ys = vec![0f32; hw * hh];
    for_rows(&mut ys, hw, |i, row| {
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((yp(2 * i + 1, 2 * j) * s[0] + s[1] * yp(2 * i + 1, 2 * j + 1))
                + yp(2 * i, 2 * j + 1) * s[2])
                + yp(2 * i, 2 * j) * s[3];
        }
    });
    let cs = &frame.chroma[plane];
    let mut out = vec![0i16; w * h];
    let clampi = |k: isize, n: usize| k.clamp(0, n as isize - 1) as usize;
    let cv = |idx: usize| {
        let c = cs[idx] as f32;
        if linear {
            linearise_chroma_desqueeze(p, c)
        } else {
            c
        }
    };
    // Output row `r = 2i + pr`, column `x = 2j + pc`; the parity `(pr, pc)`
    // selects the weights `g[k]` for `k` in the order (1,1), (1,0), (0,1),
    // (0,0). Rows and columns past twice the half size stay zero.
    for_rows(&mut out, w, |r, row| {
        if r >= 2 * hh {
            return;
        }
        let (i, pr) = (r / 2, r % 2);
        let top = clampi(i as isize - 1 + pr as isize, hh);
        let bot = clampi(i as isize + pr as isize, hh);
        for (x, o) in row.iter_mut().enumerate().take(2 * hw) {
            let (j, pc) = (x / 2, x % 2);
            let k = 2 * (1 - pr) + (1 - pc);
            // the linear-light variant adds bottom-left, bottom-right,
            // top-right, top-left for every parity and plane
            let (dord, nord) = if linear {
                (
                    [Nb::Bl, Nb::Br, Nb::Tr, Nb::Tl],
                    [Nb::Bl, Nb::Br, Nb::Tr, Nb::Tl],
                )
            } else {
                LATTICE_ORDER[plane][k]
            };
            let wv = g[k];
            let left = clampi(j as isize - 1 + pc as isize, hw);
            let right = clampi(j as isize + pc as isize, hw);
            let site = |nb: Nb| match nb {
                Nb::Bl => (0, bot * hw + left),
                Nb::Br => (1, bot * hw + right),
                Nb::Tr => (2, top * hw + right),
                Nb::Tl => (3, top * hw + left),
            };
            let sum = |order: [Nb; 4], val: &dyn Fn(usize) -> f32| {
                let (wi, idx) = site(order[0]);
                let mut acc = wv[wi] * val(idx);
                for &nb in &order[1..] {
                    let (wi, idx) = site(nb);
                    acc += wv[wi] * val(idx);
                }
                acc
            };
            let q = sum(nord, &cv) / sum(dord, &|idx| ys[idx]);
            *o = (yp(r, x) * q).round_ties_even().clamp(-32768.0, 32767.0) as i16;
        }
    });
    out
}

/// Linearise a colour difference the way the desqueeze path does:
/// `v = threshold + |4c|`, `sign(c) * 0.5 * ((q2*(v*v) + (q0 + q1*v)) - zero)`
/// in single precision in that order (`docs/format.md` section 10.6).
fn linearise_chroma_desqueeze(p: &CameraParams, c: f32) -> f32 {
    let d = &p.decompand;
    let a = 4.0 * c;
    let v = d.threshold + a.max(0.0 - a);
    let curve = d.q2 * (v * v) + (d.q0 + d.q1 * v);
    let s = if c < 0.0 { -0.5 } else { 0.5 };
    s * (curve - p.chroma_zero)
}

/// Full-size linear planes of the linear colour-ratio method for the
/// desqueeze path: linear luma and colour differences in the summation order
/// the path prescribes.
fn ratio_linear_desqueeze(frame: &Frame, p: &CameraParams) -> (PlaneF, PlaneF, PlaneF) {
    let (w, h) = (frame.width(), frame.height());
    let mut yk = PlaneF::default();
    let yw = linear_luma(frame, p, &mut yk);
    let (s0, s1) = phase_sites(p.phase);
    let cs0 = map(&frame.chroma[0], |&v| {
        linearise_chroma_desqueeze(p, v as f32)
    });
    let cs1 = map(&frame.chroma[1], |&v| {
        linearise_chroma_desqueeze(p, v as f32)
    });
    let mut c0 = PlaneF::new(w, h);
    let mut c1 = PlaneF::new(w, h);
    ratio_planes(
        &yw,
        &cs0,
        &cs1,
        w / 2,
        h / 2,
        s0,
        s1,
        &mut c0,
        &mut c1,
        [true, false],
    );
    (yk, c0, c1)
}

/// Reconstruct linear camera RGB for `crop` and desqueeze it vertically
/// (`docs/format.md` section 10.6). The output has `crop.height / 2` rows.
///
/// Defined for the colour-ratio cameras, in code values and in linear light,
/// at every scale; the luma-guided and four-colour methods return
/// [`Error::InvalidArgument`].
///
/// The desqueeze is part of the reconstruction rather than a separate
/// step on the RGB: the vertical filter runs on the interpolated luma and
/// colour-difference planes, rounded to 16-bit values, before the
/// conversion to RGB, and the colour-ratio planes it filters are
/// interpolated with their own summation order. Filtering the output of
/// [`reconstruct`] would not give the same result, so there is no
/// RGB-to-RGB desqueeze.
pub fn reconstruct_desqueezed(
    frame: &Frame,
    p: &CameraParams,
    crop: Rect,
    d: Desqueeze,
) -> Result<Rgb> {
    let Desqueeze::TwoToOne = d;
    check_crop(frame.width(), frame.height(), crop)?;
    if !matches!(p.method, ChromaMethod::Ratio | ChromaMethod::RatioLinear) {
        return Err(Error::InvalidArgument(
            "desqueeze is defined for the colour-ratio methods only",
        ));
    }
    let (w, h) = (frame.width(), frame.height());
    let linear = p.linear_input();
    // Full-size planes as 16-bit integers: luma codes (or linear luma),
    // colour differences rounded half to even.
    let q16 = |pf: &PlaneF, lo: f32, hi: f32| -> Vec<f32> {
        map(&pf.data, |&v| v.round_ties_even().clamp(lo, hi))
    };
    let (ly, c0, c1): (Vec<f32>, Vec<f32>, Vec<f32>) =
        if frame.scale == crate::scale::Scale::Full && linear {
            let (yk, c0, c1) = ratio_linear_desqueeze(frame, p);
            (
                q16(&yk, 0.0, 65535.0),
                q16(&c0, -32768.0, 32767.0),
                q16(&c1, -32768.0, 32767.0),
            )
        } else if frame.scale == crate::scale::Scale::Full {
            let pl = interpolate(frame, p)?;
            (
                q16(&pl.luma, 0.0, 65535.0),
                q16(&pl.c0, -32768.0, 32767.0),
                q16(&pl.c1, -32768.0, 32767.0),
            )
        } else {
            if (frame.chroma_width, frame.chroma_height) != (w / 2, h / 2) {
                return Err(Error::InvalidArgument("unexpected chroma plane size"));
            }
            let [k0, k1] = lattice_centres(frame, p);
            let f = |v: Vec<i16>| map(&v, |&v| f32::from(v));
            let ly: Vec<f32> = if linear {
                map(&frame.luma, |&v| {
                    p.decompand
                        .eval(v as f32)
                        .round_ties_even()
                        .clamp(0.0, 65535.0)
                })
            } else {
                map(&frame.luma, |&v| v as f32)
            };
            (
                ly,
                f(lattice_codes(frame, p, 0, k0, linear)),
                f(lattice_codes(frame, p, 1, k1, linear)),
            )
        };
    let (y0, y1) = (crop.y, crop.y + crop.height - 1);
    let rows = crop.height / 2;
    let filt = |src: &[f32], lo: f32, hi: f32| -> PlaneF {
        let mut out = PlaneF::new(crop.width, rows);
        for_rows(&mut out.data, crop.width, |r, row| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = desqueeze_row(|r, x| src[r * w + x], crop.x + x, r, y0, y1, lo, hi);
            }
        });
        out
    };
    let fy = filt(&ly, 0.0, 65535.0);
    let l0 = filt(&c0, -32768.0, 32767.0);
    let l1 = filt(&c1, -32768.0, 32767.0);
    let mut data = vec![0f32; 3 * crop.width * rows];
    convert_with(
        p,
        linear,
        crop.width,
        rows,
        (|x, r| fy.at(x, r), |x, r| l0.at(x, r), |x, r| l1.at(x, r)),
        RgbOut::Interleaved(&mut data),
    );
    Ok(Rgb {
        width: crop.width,
        height: rows,
        data,
        black: p.black,
    })
}

/// Colour-ratio interpolation of both half-size planes `cs0`, `cs1`
/// (`hw` x `hh`) to full size, with native sites `s0` and `s1`.
#[allow(clippy::too_many_arguments)]
fn ratio_planes(
    yw: &PlaneF,
    cs0: &[f32],
    cs1: &[f32],
    hw: usize,
    hh: usize,
    s0: (usize, usize),
    s1: (usize, usize),
    c0: &mut PlaneF,
    c1: &mut PlaneF,
    cols_first: [bool; 2],
) {
    upsample_ratio(yw, cs0, (hw, hh), s0, cols_first[0], c0);
    upsample_ratio(yw, cs1, (hw, hh), s1, cols_first[1], c1);
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;

    #[test]
    fn shadow_targets_follow_the_white_balance() {
        let grey = ShadowChroma::new(512.0, [1.0; 3]);
        assert_eq!((grey.target0, grey.target1), (0.0, 0.0));
        // expected targets of two frames, bit for bit, from their gains
        for (gains, targets) in [
            (
                [0x401d01ff, 0x3f800000, 0x3f8b97b0],
                [0xbd5b7e88, 0xbec3b607],
            ),
            (
                [0x401b2228, 0x3f800000, 0x3f82377d],
                [0xbc2ea5a0, 0xbebc55f9],
            ),
        ] {
            let sc = ShadowChroma::new(512.0, gains.map(|g| f64::from(f32::from_bits(g))));
            assert_eq!(
                [sc.target0.to_bits(), sc.target1.to_bits()],
                targets,
                "{gains:x?}"
            );
            assert_eq!(
                (sc.black, sc.start, sc.slope, sc.offset, sc.gain),
                (512.0, 0.0, 0.02, 0.5, -0.5)
            );
        }
    }

    #[test]
    fn guided_part_matches_plain_average_on_flat_luma() {
        // equal luma on both sides: N = -b = 0 => plain sum
        assert_eq!(guided_part(10, 20, 100, 100, 100, 28), 60);
        // strong edge towards the first sample: med = y, a = |y - yf|, b = |ys - yf|
        let p = guided_part(0, 100, 0, 0, 1000, 28);
        assert_eq!(p, 2 * 100 + ((200.0f32 * -1000.0) / 1000.0).round() as i32);
    }

    #[test]
    fn decompand_is_continuous_at_the_threshold() {
        let d = Decompand {
            k1: 0.386640728,
            k0: 122.882492,
            q2: 0.00309246476,
            q1: -0.207112521,
            q0: 151.382645,
            threshold: 96.0,
            clamp: 51186.0,
        };
        assert!((d.eval(96.0) - 160.0).abs() < 0.01);
        assert!((d.eval(95.999) - 160.0).abs() < 0.01);
        assert_eq!(d.eval_clamped(9000.0), 51186.0);
    }
}
