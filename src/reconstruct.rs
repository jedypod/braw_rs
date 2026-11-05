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

use crate::decoder::Frame;
use crate::error::{Error, Result};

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
    /// The pixel at `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        let i = 3 * (y * self.width + x);
        [self.data[i], self.data[i + 1], self.data[i + 2]]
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

/// A full-resolution plane of `f32`.
struct PlaneF {
    w: usize,
    h: usize,
    d: Vec<f32>,
}

impl PlaneF {
    fn new(w: usize, h: usize) -> Self {
        PlaneF {
            w,
            h,
            d: vec![0.0; w * h],
        }
    }
    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        self.d[y * self.w + x]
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

/// Run `f(row, out_row)` over the rows of a plane, in parallel when enabled.
fn rows<F: Fn(usize, &mut [f32]) + Sync>(out: &mut PlaneF, f: F) {
    let w = out.w;
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.d
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, row)| f(r, row));
    }
    #[cfg(not(feature = "parallel"))]
    out.d
        .chunks_mut(w)
        .enumerate()
        .for_each(|(r, row)| f(r, row));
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
/// `cs` the chroma values at native sites (zero elsewhere), `ys` the luma
/// weights at native sites (zero elsewhere). Missing neighbours count as zero.
fn upsample_ratio(yw: &PlaneF, cs: &PlaneF, ys: &PlaneF, site: (usize, usize), out: &mut PlaneF) {
    let (w, h) = (yw.w, yw.h);
    let get = |p: &PlaneF, x: isize, r: isize| -> f32 {
        if x < 0 || r < 0 || x >= w as isize || r >= h as isize {
            0.0
        } else {
            p.at(x as usize, r as usize)
        }
    };
    rows(out, |r, row| {
        let r = r as isize;
        let dr = (r - site.0 as isize).rem_euclid(2);
        for x in 0..w as isize {
            let dc = (x - site.1 as isize).rem_euclid(2);
            let v = match (dr, dc) {
                (0, 0) => cs.at(x as usize, r as usize),
                (0, _) => {
                    yw.at(x as usize, r as usize) * (get(cs, x - 1, r) + get(cs, x + 1, r))
                        / (get(ys, x - 1, r) + get(ys, x + 1, r))
                }
                (_, 0) => {
                    yw.at(x as usize, r as usize) * (get(cs, x, r - 1) + get(cs, x, r + 1))
                        / (get(ys, x, r - 1) + get(ys, x, r + 1))
                }
                _ => {
                    let n = get(cs, x - 1, r - 1)
                        + get(cs, x + 1, r - 1)
                        + get(cs, x - 1, r + 1)
                        + get(cs, x + 1, r + 1);
                    let d = get(ys, x - 1, r - 1)
                        + get(ys, x + 1, r - 1)
                        + get(ys, x - 1, r + 1)
                        + get(ys, x + 1, r + 1);
                    yw.at(x as usize, r as usize) * n / d
                }
            };
            row[x as usize] = v;
        }
    });
}

fn scatter(src: &[f32], hw: usize, hh: usize, w: usize, h: usize, site: (usize, usize)) -> PlaneF {
    let mut p = PlaneF::new(w, h);
    for m in 0..hh {
        for k in 0..hw {
            let (r, x) = (2 * m + site.0, 2 * k + site.1);
            if r < h && x < w {
                p.d[r * w + x] = src[m * hw + k];
            }
        }
    }
    p
}

// ---------------------------------------------------------------- lattice

fn axis(n: usize, c: f32) -> Vec<(isize, f32, f32)> {
    (0..n)
        .map(|i| {
            let t = (i as f32 - c) / 2.0;
            let k0 = t.floor();
            let fr = t - k0;
            (k0 as isize, 1.0 - fr, fr)
        })
        .collect()
}

fn upsample_lattice(yw: &PlaneF, c: &[f32], out: &mut PlaneF) {
    let (w, h) = (yw.w, yw.h);
    let (hw, hh) = (w / 2, h / 2);
    let (cy, cx) = (0.5f32, 1.0f32 / 6.0);
    // luma weight at the chroma sample centres
    let mut ys = vec![0f32; hw * hh];
    for i in 0..hh {
        for j in 0..hw {
            ys[i * hw + j] = (1.0 - cy) * (1.0 - cx) * yw.at(2 * j, 2 * i)
                + (1.0 - cy) * cx * yw.at(2 * j + 1, 2 * i)
                + cy * (1.0 - cx) * yw.at(2 * j, 2 * i + 1)
                + cy * cx * yw.at(2 * j + 1, 2 * i + 1);
        }
    }
    let ay = axis(h, cy);
    let ax = axis(w, cx);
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

/// Reconstruct linear camera RGB for the rectangle `crop` of the coded picture.
///
/// The frame must have chroma planes half the size of the luma plane: any
/// full-scale frame, and frames of the banded, four-colour and large layouts
/// at a reduced scale. Reduced-scale frames are interpolated as if they were
/// full-scale pictures of the smaller size, which approximates the expected
/// reduced-scale output but does not reproduce it exactly.
pub fn reconstruct(frame: &Frame, p: &CameraParams, crop: Rect) -> Result<Rgb> {
    let (w, h) = (frame.width(), frame.height());
    if crop.x + crop.width > w || crop.y + crop.height > h || crop.width == 0 || crop.height == 0 {
        return Err(Error::InvalidArgument("crop outside the coded picture"));
    }
    let (hw, hh) = (w / 2, h / 2);
    if (frame.chroma_width, frame.chroma_height) != (hw, hh) {
        return Err(Error::InvalidArgument(
            "chroma planes are not half the luma size (classic layout at a reduced scale)",
        ));
    }
    let (s0, s1) = phase_sites(p.phase);
    // full-resolution luma (codes or linear) and chroma planes
    let mut yk = PlaneF::new(w, h);
    let mut c0 = PlaneF::new(w, h);
    let mut c1 = PlaneF::new(w, h);
    match p.method {
        ChromaMethod::LumaGuided => {
            for (d, &y) in yk.d.iter_mut().zip(&frame.luma) {
                *d = y as f32;
            }
            upsample_guided(
                &frame.luma,
                w,
                h,
                &frame.chroma[0],
                s0,
                p.chroma_floor as i32,
                &mut c0,
            );
            upsample_guided(
                &frame.luma,
                w,
                h,
                &frame.chroma[1],
                s1,
                p.chroma_floor as i32,
                &mut c1,
            );
        }
        ChromaMethod::Ratio => {
            let mut yw = PlaneF::new(w, h);
            let (off, flo) = (p.chroma_offset as i32, p.chroma_floor as i32);
            for (i, &y) in frame.luma.iter().enumerate() {
                yk.d[i] = y as f32;
                yw.d[i] = (y as i32 - off).max(flo) as f32;
            }
            let cs0: Vec<f32> = frame.chroma[0].iter().map(|&v| v as f32).collect();
            let cs1: Vec<f32> = frame.chroma[1].iter().map(|&v| v as f32).collect();
            ratio_planes(&yw, &cs0, &cs1, hw, hh, s0, s1, &mut c0, &mut c1);
        }
        ChromaMethod::RatioLinear => {
            let mut yw = PlaneF::new(w, h);
            for (i, &y) in frame.luma.iter().enumerate() {
                let yl = p.decompand.eval(y as f32);
                yk.d[i] = yl;
                yw.d[i] = (yl - p.chroma_offset).max(p.chroma_floor);
            }
            let cs0: Vec<f32> = frame.chroma[0]
                .iter()
                .map(|&v| linearise_chroma(p, v as f32))
                .collect();
            let cs1: Vec<f32> = frame.chroma[1]
                .iter()
                .map(|&v| linearise_chroma(p, v as f32))
                .collect();
            ratio_planes(&yw, &cs0, &cs1, hw, hh, s0, s1, &mut c0, &mut c1);
        }
        ChromaMethod::Lattice => {
            let mut yw = PlaneF::new(w, h);
            for (i, &y) in frame.luma.iter().enumerate() {
                let yl = p.decompand.eval(y as f32);
                yk.d[i] = yl;
                yw.d[i] = (yl - p.chroma_offset).max(p.chroma_floor);
            }
            let cs0: Vec<f32> = frame.chroma[0]
                .iter()
                .map(|&v| linearise_chroma(p, v as f32))
                .collect();
            let cs1: Vec<f32> = frame.chroma[1]
                .iter()
                .map(|&v| linearise_chroma(p, v as f32))
                .collect();
            upsample_lattice(&yw, &cs0, &mut c0);
            upsample_lattice(&yw, &cs1, &mut c1);
        }
    }
    // per-pixel conversion
    let (a, b) = p.ycc;
    let linear = p.linear_input();
    let mut data = vec![0f32; crop.width * crop.height * 3];
    let kernel = |(ri, row): (usize, &mut [f32])| {
        let r = crop.y + ri;
        for xi in 0..crop.width {
            let x = crop.x + xi;
            let y = yk.at(x, r);
            let mut u = c0.at(x, r);
            let mut v = c1.at(x, r);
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
            row[3 * xi..3 * xi + 3].copy_from_slice(&rgb);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(crop.width * 3)
            .enumerate()
            .for_each(kernel);
    }
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(crop.width * 3).enumerate().for_each(kernel);
    Ok(Rgb {
        width: crop.width,
        height: crop.height,
        data,
        black: p.black,
    })
}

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
) {
    let (w, h) = (yw.w, yw.h);
    let sc0 = scatter(cs0, hw, hh, w, h, s0);
    let sc1 = scatter(cs1, hw, hh, w, h, s1);
    let ys0 = scatter_from(yw, s0);
    let ys1 = scatter_from(yw, s1);
    upsample_ratio(yw, &sc0, &ys0, s0, c0);
    upsample_ratio(yw, &sc1, &ys1, s1, c1);
}

fn scatter_from(yw: &PlaneF, site: (usize, usize)) -> PlaneF {
    let mut p = PlaneF::new(yw.w, yw.h);
    for r in (site.0..yw.h).step_by(2) {
        for x in (site.1..yw.w).step_by(2) {
            p.d[r * yw.w + x] = yw.at(x, r);
        }
    }
    p
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;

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
