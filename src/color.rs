//! Colour processing of linear camera RGB (`docs/format.md` section 11):
//! white balance, the camera-to-gamut matrix, the generation-5 saturation
//! soft clip, exposure and the output transfer function.
//!
//! The camera calibration (two-illuminant colour model) is in
//! [`crate::camera_color`]; the output gamuts are defined by their CIE xy
//! primaries.

use crate::camera_color::{self, CameraColor};
use crate::reconstruct::Rgb;

/// A 3x3 matrix, row-major: `out[i] = sum_j m[i][j] * in[j]`.
pub type Mat3 = [[f64; 3]; 3];

/// The matrix product `a * b`.
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

/// The matrix-vector product `m * v`.
#[inline]
pub fn mat3_apply(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// The inverse of a non-singular matrix.
pub fn mat3_invert(m: &Mat3) -> Mat3 {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * d,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * d,
        ],
    ]
}

/// Output colour gamuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gamut {
    /// Blackmagic Wide Gamut (generation 5).
    BlackmagicWide,
    /// Rec. 709 / sRGB primaries, D65.
    Rec709,
    /// Rec. 2020 primaries, D65.
    Rec2020,
    /// DCI-P3 primaries, D65 white.
    P3D65,
    /// CIE 1931 XYZ, scaled so that a neutral maps to equal values.
    Xyz,
}

impl Gamut {
    /// CIE xy of the red, green, blue primaries and the white point.
    pub fn primaries(self) -> [[f64; 2]; 4] {
        match self {
            Gamut::BlackmagicWide => [
                [0.7177215, 0.3171181],
                [0.2280410, 0.8615690],
                [0.1005841, -0.0820452],
                [0.3127170, 0.3290312],
            ],
            Gamut::Rec709 => [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.3127, 0.3290]],
            Gamut::Rec2020 => [
                [0.708, 0.292],
                [0.170, 0.797],
                [0.131, 0.046],
                [0.3127, 0.3290],
            ],
            Gamut::P3D65 => [
                [0.680, 0.320],
                [0.265, 0.690],
                [0.150, 0.060],
                [0.3127, 0.3290],
            ],
            Gamut::Xyz => [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]],
        }
    }

    /// Matrix from linear gamut RGB to CIE XYZ.
    pub fn to_xyz(self) -> Mat3 {
        if self == Gamut::Xyz {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        rgb_to_xyz(&self.primaries())
    }

    /// Matrix from CIE XYZ to linear gamut RGB.
    pub fn from_xyz(self) -> Mat3 {
        mat3_invert(&self.to_xyz())
    }
}

/// RGB-to-XYZ matrix of a gamut given its xy primaries and white point.
pub fn rgb_to_xyz(p: &[[f64; 2]; 4]) -> Mat3 {
    let xyz = |c: [f64; 2]| [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]];
    let (r, g, b, w) = (xyz(p[0]), xyz(p[1]), xyz(p[2]), xyz(p[3]));
    let prim = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let s = mat3_apply(&mat3_invert(&prim), w);
    [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ]
}

/// Isotherm table of the colour temperature model: mired, u, v, slope.
const TEMP_TABLE: [[f32; 4]; 31] = [
    [0.0, 0.18006, 0.26352, -0.24341],
    [10.0, 0.18066, 0.26589, -0.25479],
    [20.0, 0.18113, 0.26846, -0.26876],
    [30.0, 0.18208, 0.27119, -0.28539],
    [40.0, 0.18293, 0.27407, -0.30470],
    [50.0, 0.18388, 0.27709, -0.32675],
    [60.0, 0.18494, 0.28021, -0.35156],
    [70.0, 0.18611, 0.28342, -0.37915],
    [80.0, 0.18740, 0.28668, -0.40955],
    [90.0, 0.18880, 0.28997, -0.44278],
    [100.0, 0.19032, 0.29326, -0.47888],
    [125.0, 0.19462, 0.30141, -0.58204],
    [150.0, 0.19962, 0.30921, -0.70471],
    [175.0, 0.20525, 0.31647, -0.84901],
    [200.0, 0.21142, 0.32312, -1.0182],
    [225.0, 0.21807, 0.32909, -1.2168],
    [250.0, 0.22511, 0.33439, -1.4512],
    [275.0, 0.23247, 0.33904, -1.7298],
    [300.0, 0.24010, 0.34308, -2.0637],
    [325.0, 0.24792, 0.34655, -2.4681],
    [350.0, 0.25591, 0.34951, -2.9641],
    [375.0, 0.26400, 0.35200, -3.5814],
    [400.0, 0.27218, 0.35407, -4.3633],
    [425.0, 0.28039, 0.35577, -5.3762],
    [450.0, 0.28863, 0.35714, -6.7262],
    [475.0, 0.29685, 0.35823, -8.5955],
    [500.0, 0.30505, 0.35907, -11.324],
    [525.0, 0.31320, 0.35968, -15.628],
    [550.0, 0.32129, 0.36011, -23.325],
    [575.0, 0.32931, 0.36038, -40.770],
    [600.0, 0.33724, 0.36051, -116.45],
];

/// CIE xy of a white point given as correlated colour temperature and tint
/// (tint in the usual camera units; positive is towards green... the sign
/// follows the clip metadata convention).
pub fn white_point_xy(kelvin: f32, tint: f32) -> (f32, f32) {
    let r = 1.0e6 / kelvin;
    let mut i = 1;
    while i < 30 && TEMP_TABLE[i][0] <= r {
        i += 1;
    }
    let (a, b) = (TEMP_TABLE[i - 1], TEMP_TABLE[i]);
    let w = (b[0] - r) / (b[0] - a[0]);
    let n1 = [
        1.0f32 / (a[3] * a[3] + 1.0).sqrt(),
        a[3] / (a[3] * a[3] + 1.0).sqrt(),
    ];
    let n2 = [
        1.0f32 / (b[3] * b[3] + 1.0).sqrt(),
        b[3] / (b[3] * b[3] + 1.0).sqrt(),
    ];
    let mut du = [(1.0 - w) * n2[0] + w * n1[0], (1.0 - w) * n2[1] + w * n1[1]];
    let len = (du[0] * du[0] + du[1] * du[1]).sqrt();
    du[0] /= len;
    du[1] /= len;
    let off = tint / -3000.0;
    let u = a[1] * w + b[1] * (1.0 - w) + off * du[0];
    let v = a[2] * w + b[2] * (1.0 - w) + off * du[1];
    let den = u - 4.0 * v + 2.0;
    (1.5 * u / den, v / den)
}

/// Mired-space blend weight of the second calibration illuminant: the
/// temperature is clamped to the camera's range, the weight is taken
/// against the two calibration illuminants (it may exceed 1).
fn blend_weight(cc: &CameraColor, kelvin: f32) -> f64 {
    let k = (kelvin as f64).clamp(cc.cct_min as f64, cc.cct_max as f64);
    (1e6 / k - 1e6 / cc.cct1 as f64) / (1e6 / cc.cct2 as f64 - 1e6 / cc.cct1 as f64)
}

fn blend(m1: &[[f32; 3]; 3], m2: &[[f32; 3]; 3], w: f64) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (1.0 - w) * m1[i][j] as f64 + w * m2[i][j] as f64;
        }
    }
    r
}

/// White balance gains `(R, G, B)` for a camera at the given kelvin and tint.
pub fn white_balance_gains(cc: &CameraColor, kelvin: f32, tint: f32) -> [f64; 3] {
    let (x, y) = white_point_xy(kelvin, tint);
    let (mut x, mut y) = (x as f64, y as f64);
    if x + y > 0.999999 {
        let s = 0.999999 / (x + y);
        x *= s;
        y *= s;
    }
    if cc.unity_wb_gains {
        return [1.0, 1.0, 1.0];
    }
    let cm = blend(
        &cc.color_matrix1,
        &cc.color_matrix2,
        blend_weight(cc, kelvin),
    );
    let n = mat3_apply(&cm, [x / y, 1.0, (1.0 - x - y) / y]);
    let g = [n[1] / n[0], 1.0, n[1] / n[2]];
    let mn = g[0].min(g[1]).min(g[2]);
    [
        g[0] / mn * cc.gain_floor as f64,
        g[1] / mn * cc.gain_floor as f64,
        g[2] / mn * cc.gain_floor as f64,
    ]
}

/// The colour calibration of a camera for a colour science generation,
/// falling back to the generation-5 calibration when the camera has none
/// for `generation`.
pub fn calibration(camera_type: &str, generation: u8) -> Option<&'static CameraColor> {
    camera_color::camera_color(camera_type, generation)
        .or_else(|| camera_color::camera_color(camera_type, 5))
}

/// Matrix from white-balanced camera RGB to CIE XYZ (D65 white): the
/// mired-weighted blend of the two forward matrices. Unlike
/// [`camera_to_gamut`] it is not normalised, so a white-balanced neutral
/// maps to the XYZ of the white point rather than to equal values.
pub fn camera_to_xyz(cc: &CameraColor, kelvin: f32) -> Mat3 {
    blend(
        &cc.forward_matrix1,
        &cc.forward_matrix2,
        blend_weight(cc, kelvin),
    )
}

/// Matrix from white-balanced camera RGB to the output gamut, normalised so
/// that a neutral maps to equal values: `gamut.from_xyz() *`
/// [`camera_to_xyz`] with the third column of every row replaced by one
/// minus the other two.
pub fn camera_to_gamut(cc: &CameraColor, kelvin: f32, gamut: Gamut) -> Mat3 {
    let mut m = mat3_mul(&gamut.from_xyz(), &camera_to_xyz(cc, kelvin));
    for row in &mut m {
        row[2] = 1.0 - row[0] - row[1];
    }
    m
}

/// Whether the saturation soft clip applies to a recording: it is skipped
/// for the four-colour (lattice) recordings of the large-format sensors
/// listed here; other cameras default to on.
pub fn soft_clip_enabled(camera_type: &str, method: crate::reconstruct::ChromaMethod) -> bool {
    const NO_CLIP_IN_LATTICE: [&str; 6] = [
        "Blackmagic PYXIS 12K",
        "Blackmagic URSA Cine 12K LF",
        "Blackmagic URSA Cine 12K LF 100G",
        "Blackmagic URSA Cine 17K 65",
        "Blackmagic URSA Cine Immersive",
        "Blackmagic URSA Cine Immersive 100G",
    ];
    !(method == crate::reconstruct::ChromaMethod::Lattice
        && NO_CLIP_IN_LATTICE.contains(&camera_type))
}

/// Output transfer functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Scene-linear, 18% grey at 0.18.
    Linear,
    /// Blackmagic Film, generation 5.
    FilmGen5,
    /// Rec. 709 OETF (BT.709 camera curve, unclamped above 1).
    Rec709,
    /// Inverse of the BT.1886 display EOTF (gamma 2.4), clamped to 0..1.
    Bt1886,
    /// sRGB piecewise curve, clamped to 0..1.
    Srgb,
}

impl Transfer {
    /// Encode a linear value.
    pub fn encode(self, x: f32) -> f32 {
        match self {
            Transfer::Linear => x,
            Transfer::FilmGen5 => film_gen5(x),
            Transfer::Rec709 => {
                if x < 0.018 {
                    4.5 * x
                } else {
                    1.099 * x.max(0.0).powf(0.45) - 0.099
                }
            }
            Transfer::Bt1886 => x.clamp(0.0, 1.0).powf(1.0 / 2.4),
            Transfer::Srgb => {
                let x = x.clamp(0.0, 1.0);
                if x <= 0.0031308 {
                    12.92 * x
                } else {
                    1.055 * x.powf(1.0 / 2.4) - 0.055
                }
            }
        }
    }

    /// Decode an encoded value (inverse of [`Transfer::encode`] where it exists).
    pub fn decode(self, y: f32) -> f32 {
        match self {
            Transfer::Linear => y,
            Transfer::FilmGen5 => film_gen5_inverse(y),
            Transfer::Rec709 => {
                if y < 0.081 {
                    y / 4.5
                } else {
                    ((y + 0.099) / 1.099).powf(1.0 / 0.45)
                }
            }
            Transfer::Bt1886 => y.clamp(0.0, 1.0).powf(2.4),
            Transfer::Srgb => {
                let y = y.clamp(0.0, 1.0);
                if y <= 0.04045 {
                    y / 12.92
                } else {
                    ((y + 0.055) / 1.055).powf(2.4)
                }
            }
        }
    }
}

#[allow(clippy::excessive_precision)]
const FILM5_A: f32 = 0.08692876065491224;
#[allow(clippy::excessive_precision)]
const FILM5_B: f32 = 0.005494072432257808;
#[allow(clippy::excessive_precision)]
const FILM5_C: f32 = 0.5300133392291939;
#[allow(clippy::excessive_precision)]
const FILM5_D: f32 = 8.283605932402494;
#[allow(clippy::excessive_precision)]
const FILM5_E: f32 = 0.09246575342465753;
const FILM5_CUT: f32 = 0.005;

/// Blackmagic Film generation 5 encoding of linear light.
pub fn film_gen5(x: f32) -> f32 {
    if x < FILM5_CUT {
        FILM5_D * x + FILM5_E
    } else {
        FILM5_A * (x + FILM5_B).ln() + FILM5_C
    }
}

/// Inverse of [`film_gen5`].
pub fn film_gen5_inverse(y: f32) -> f32 {
    let cut = FILM5_D * FILM5_CUT + FILM5_E;
    if y < cut {
        (y - FILM5_E) / FILM5_D
    } else {
        ((y - FILM5_C) / FILM5_A).exp() - FILM5_B
    }
}

/// Generation-5 saturation soft clip: the parameters of the knee.
#[derive(Clone, Copy, Debug)]
pub struct SoftClip {
    /// Second matrix (towards the desaturated colours).
    pub m3: Mat3,
    /// Saturation above which the knee applies.
    pub threshold: f64,
    /// Knee slope.
    pub knee_a: f64,
    /// Knee offset.
    pub knee_b: f64,
    /// Reciprocal of the shadow end, per mean channel value above black.
    pub shadow_scale: f64,
    /// Gain of the blend towards `m3`.
    pub gain: f64,
}

/// An encoded output image: interleaved RGB `f32`.
#[derive(Clone, Debug)]
pub struct Image {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` samples, row-major.
    pub data: Vec<f32>,
}

/// A configured colour pipeline from linear camera RGB to encoded output.
#[derive(Clone, Debug)]
pub struct Pipeline {
    /// White-balance gains, applied about black.
    pub gains: [f64; 3],
    /// Black level of the input.
    pub black: f64,
    /// Upper clamp after white balance.
    pub white_clamp: f64,
    /// Camera-to-gamut matrix.
    pub matrix: Mat3,
    /// Saturation soft clip, if enabled.
    pub soft_clip: Option<SoftClip>,
    /// Linear scale from 16-bit values above black to scene linear (18% grey = 0.18),
    /// including ISO and exposure.
    pub scale: f64,
    /// Output transfer function.
    pub transfer: Transfer,
}

impl Pipeline {
    /// A pipeline for a known camera. `generation` is the colour science
    /// generation (`viewing_bmdgen`), `exposure` is in stops. Returns `None`
    /// when the camera has no calibration for that generation.
    #[allow(clippy::too_many_arguments)]
    pub fn for_camera(
        camera_type: &str,
        generation: u8,
        kelvin: u32,
        tint: f32,
        iso: u32,
        exposure: f32,
        gamut: Gamut,
        transfer: Transfer,
    ) -> Option<Pipeline> {
        let cc = calibration(camera_type, generation)?;
        let black = crate::camera::sensor(camera_type)
            .map(|s| s.black as f64)
            .unwrap_or(0.0);
        Some(Pipeline::from_calibration(
            cc,
            black,
            kelvin,
            tint,
            iso,
            exposure,
            gamut,
            transfer,
            generation >= 5,
        ))
    }

    /// Disable the saturation soft clip.
    pub fn without_soft_clip(mut self) -> Pipeline {
        self.soft_clip = None;
        self
    }

    /// A pipeline from an explicit calibration record.
    #[allow(clippy::too_many_arguments)]
    pub fn from_calibration(
        cc: &CameraColor,
        black: f64,
        kelvin: u32,
        tint: f32,
        iso: u32,
        exposure: f32,
        gamut: Gamut,
        transfer: Transfer,
        soft_clip: bool,
    ) -> Pipeline {
        let k = kelvin as f32;
        let gains = white_balance_gains(cc, k, tint);
        let matrix = camera_to_gamut(cc, k, gamut);
        let soft_clip = if soft_clip {
            cc.desaturation.map(|(thr, shadow_end, sat1)| {
                let (thr, sat1) = (thr as f64, sat1 as f64);
                let keep = sat1;
                let mut m3 = [[0.0; 3]; 3];
                for (i, row) in m3.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = (0..3)
                            .map(|k| {
                                (if i == k { keep } else { 0.0 } + (1.0 - keep) / 3.0)
                                    * matrix[k][j]
                            })
                            .sum();
                    }
                }
                let knee_a = (sat1 - thr) / (1.0 - thr);
                SoftClip {
                    m3,
                    threshold: thr,
                    knee_a,
                    knee_b: thr - knee_a * thr,
                    shadow_scale: 1.0 / (3.0 * shadow_end as f64),
                    gain: 1.0 / (1.0 - sat1),
                }
            })
        } else {
            None
        };
        // the sensor's linear scale is per two 16-bit codes
        let linear_scale = cc
            .linear_scale
            .map(|s| s as f64 * 0.5)
            .unwrap_or(1.0 / 6305.6);
        let scale =
            linear_scale * 2f64.powf(exposure as f64) * iso as f64 / cc.base_iso.max(1) as f64;
        Pipeline {
            gains,
            black,
            white_clamp: 65535.0,
            matrix,
            soft_clip,
            scale,
            transfer,
        }
    }

    /// Process one linear camera RGB pixel.
    #[inline]
    pub fn pixel(&self, rgb: [f32; 3]) -> [f32; 3] {
        let b = self.black;
        let mut c = [0f64; 3];
        for i in 0..3 {
            c[i] = ((rgb[i] as f64 - b) * self.gains[i] + b).min(self.white_clamp);
        }
        let c1 = mat3_apply(&self.matrix, c);
        let out = match &self.soft_clip {
            None => c1,
            Some(sc) => {
                let c3 = mat3_apply(&sc.m3, c);
                let d = [c1[0] - b, c1[1] - b, c1[2] - b];
                let sum = (d[0] + d[1] + d[2]).max(1e-4);
                let mx = d[0].max(d[1]).max(d[2]);
                let mn = d[0].min(d[1]).min(d[2]);
                let s = 0.5 * ((sum + mx) - 4.0 * mn) / sum;
                let sp = if s > sc.threshold {
                    sc.knee_b + sc.knee_a * s
                } else {
                    s
                };
                let r = if s > 0.0 { sp / s - 1.0 } else { 0.0 };
                let l = (sum * sc.shadow_scale).clamp(0.0, 1.0);
                let w = -(l * r) * sc.gain;
                [
                    c1[0] + (c3[0] - c1[0]) * w,
                    c1[1] + (c3[1] - c1[1]) * w,
                    c1[2] + (c3[2] - c1[2]) * w,
                ]
            }
        };
        let mut e = [0f32; 3];
        for i in 0..3 {
            e[i] = self.transfer.encode(((out[i] - b) * self.scale) as f32);
        }
        e
    }

    /// Process a whole image.
    pub fn apply(&self, rgb: &Rgb) -> Image {
        let mut data = vec![0f32; rgb.data.len()];
        let w = rgb.width;
        let row = |(y, out): (usize, &mut [f32])| {
            for x in 0..w {
                let p = self.pixel(rgb.pixel(x, y));
                out[3 * x..3 * x + 3].copy_from_slice(&p);
            }
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            data.par_chunks_mut(3 * w).enumerate().for_each(row);
        }
        #[cfg(not(feature = "parallel"))]
        data.chunks_mut(3 * w).enumerate().for_each(row);
        Image {
            width: rgb.width,
            height: rgb.height,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_curve_known_points() {
        assert!((film_gen5(0.0) - 0.0924658).abs() < 1e-6);
        assert!((film_gen5(0.18) - 0.3835616).abs() < 1e-6);
        assert!((film_gen5_inverse(film_gen5(0.5)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn gamut_matrices_map_white_to_white() {
        for g in [
            Gamut::BlackmagicWide,
            Gamut::Rec709,
            Gamut::Rec2020,
            Gamut::P3D65,
        ] {
            let m = g.to_xyz();
            let w = mat3_apply(&m, [1.0, 1.0, 1.0]);
            assert!((w[1] - 1.0).abs() < 1e-9, "{g:?}: {w:?}");
            let p = g.primaries()[3];
            assert!((w[0] / (w[0] + w[1] + w[2]) - p[0]).abs() < 1e-6);
        }
        let m = Gamut::BlackmagicWide.to_xyz();
        assert!(
            (m[0][0] - 0.606530).abs() < 1e-5 && (m[2][2] - 1.204861).abs() < 1e-5,
            "{m:?}"
        );
    }

    #[test]
    fn camera_to_xyz_maps_a_neutral_to_d65() {
        for camera in [
            "Blackmagic URSA Mini Pro 4.6K",
            "Blackmagic Pocket Cinema Camera 4K",
            "Blackmagic PYXIS 6K",
            "Blackmagic URSA Cine 12K LF",
        ] {
            let cc = calibration(camera, 5).expect("calibration");
            for kelvin in [3200.0, 5600.0, 7500.0] {
                let w = mat3_apply(&camera_to_xyz(cc, kelvin), [1.0, 1.0, 1.0]);
                let sum = w[0] + w[1] + w[2];
                assert!((w[1] - 1.0).abs() < 1e-5, "{camera} {kelvin}: {w:?}");
                assert!(
                    (w[0] / sum - 0.312717).abs() < 1e-5 && (w[1] / sum - 0.329031).abs() < 1e-5,
                    "{camera} {kelvin}: {w:?}"
                );
                let g = camera_to_gamut(cc, kelvin, Gamut::Rec709);
                let n = mat3_apply(&g, [1.0, 1.0, 1.0]);
                assert!(n.iter().all(|v| (v - 1.0).abs() < 1e-12), "{n:?}");
            }
        }
    }

    #[test]
    fn white_point_follows_the_planckian_locus() {
        for (k, t, ex, ey) in [
            (6504.0, 0.0, 0.31346565, 0.32347557),
            (3200.0, 0.0, 0.42326114, 0.39874536),
            (5600.0, -50.0, 0.3304179, 0.30868742),
        ] {
            let (x, y) = white_point_xy(k, t);
            assert!(
                (x - ex).abs() < 1e-5 && (y - ey).abs() < 1e-5,
                "{k} {t}: {x} {y}"
            );
        }
    }
}
