//! Colour processing of linear camera RGB (`docs/format.md` section 11):
//! white balance, the camera-to-gamut matrix, the generation-5 saturation
//! soft clip, exposure and the output transfer function.
//!
//! The camera calibration (two-illuminant colour model) is in
//! [`crate::camera_color`]; the output gamuts are defined by their CIE xy
//! primaries.

use crate::camera_color::{self, CameraColor};
use crate::error::{Error, Result};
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

/// A 3x3 matrix in single precision, row-major, for per-pixel work.
pub type Mat3F = [[f32; 3]; 3];

/// `m` rounded to single precision.
pub fn mat3_to_f32(m: &Mat3) -> Mat3F {
    m.map(|row| row.map(|v| v as f32))
}

/// The matrix-vector product `m * v` in single precision, each row summed
/// left to right: `(m[i][0] * v[0] + m[i][1] * v[1]) + m[i][2] * v[2]`,
/// every product rounded before it is added.
#[inline]
pub fn mat3_apply_f32(m: &Mat3F, v: [f32; 3]) -> [f32; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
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
    calibration_variant(camera_type, 1, generation)
}

/// [`calibration`] of calibration variant `variant`
/// ([`crate::Clip::calibration_variant`]). A `camera_type` the colour
/// table does not list under its own name, but which names a known sensor
/// (one of its aliases), takes the calibration of the sensor's name.
pub fn calibration_variant(
    camera_type: &str,
    variant: u32,
    generation: u8,
) -> Option<&'static CameraColor> {
    let variant = u8::try_from(variant).ok()?;
    let lookup = |name: &str| {
        camera_color::camera_color_variant(name, variant, generation)
            .or_else(|| camera_color::camera_color_variant(name, variant, 5))
    };
    lookup(camera_type).or_else(|| {
        crate::camera::sensor(camera_type, u32::from(variant))
            .and_then(|s| s.camera_type)
            .and_then(lookup)
    })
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
                if x < REC709_CUT {
                    REC709_SLOPE * x
                } else {
                    REC709_GAIN * x.max(0.0).powf(REC709_POWER) - REC709_OFFSET
                }
            }
            Transfer::Bt1886 => x.clamp(0.0, 1.0).powf(INV_GAMMA),
            Transfer::Srgb => {
                let x = x.clamp(0.0, 1.0);
                if x <= SRGB_CUT {
                    SRGB_SLOPE * x
                } else {
                    SRGB_GAIN * x.powf(INV_GAMMA) - SRGB_OFFSET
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

// The constants of the transfer functions, shared with the GPU shader.
pub(crate) const REC709_CUT: f32 = 0.018;
pub(crate) const REC709_SLOPE: f32 = 4.5;
pub(crate) const REC709_GAIN: f32 = 1.099;
pub(crate) const REC709_POWER: f32 = 0.45;
pub(crate) const REC709_OFFSET: f32 = 0.099;
pub(crate) const INV_GAMMA: f32 = 1.0 / 2.4;
pub(crate) const SRGB_CUT: f32 = 0.0031308;
pub(crate) const SRGB_SLOPE: f32 = 12.92;
pub(crate) const SRGB_GAIN: f32 = 1.055;
pub(crate) const SRGB_OFFSET: f32 = 0.055;
/// Lower bound of the soft clip's channel sum.
pub(crate) const SOFT_CLIP_SUM_FLOOR: f32 = 1e-4;

#[allow(clippy::excessive_precision)]
pub(crate) const FILM5_A: f32 = 0.08692876065491224;
#[allow(clippy::excessive_precision)]
pub(crate) const FILM5_B: f32 = 0.005494072432257808;
#[allow(clippy::excessive_precision)]
pub(crate) const FILM5_C: f32 = 0.5300133392291939;
#[allow(clippy::excessive_precision)]
pub(crate) const FILM5_D: f32 = 8.283605932402494;
#[allow(clippy::excessive_precision)]
pub(crate) const FILM5_E: f32 = 0.09246575342465753;
pub(crate) const FILM5_CUT: f32 = 0.005;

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
    /// Second matrix (towards the desaturated colours), from white-balanced
    /// camera RGB: `desaturate * matrix`.
    pub m3: Mat3,
    /// Desaturation in the output gamut: every entry is `(1 - keep) / 3`,
    /// plus `keep` on the diagonal. Rows sum to one, so black and neutrals
    /// are unchanged.
    pub desaturate: Mat3,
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

impl SoftClip {
    /// The per-pixel form: every parameter rounded to single precision.
    pub fn to_f32(&self) -> SoftClipF32 {
        SoftClipF32 {
            desaturate: mat3_to_f32(&self.desaturate),
            threshold: self.threshold as f32,
            knee_a: self.knee_a as f32,
            knee_b: self.knee_b as f32,
            shadow_scale: self.shadow_scale as f32,
            gain: self.gain as f32,
        }
    }
}

/// The parameters of a [`SoftClip`] in single precision, as the per-pixel
/// work uses them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftClipF32 {
    /// [`SoftClip::desaturate`].
    pub desaturate: Mat3F,
    /// [`SoftClip::threshold`].
    pub threshold: f32,
    /// [`SoftClip::knee_a`].
    pub knee_a: f32,
    /// [`SoftClip::knee_b`].
    pub knee_b: f32,
    /// [`SoftClip::shadow_scale`].
    pub shadow_scale: f32,
    /// [`SoftClip::gain`].
    pub gain: f32,
}

impl SoftClipF32 {
    /// The soft clip of one pixel `c` in the output gamut, on the 16-bit
    /// scale with black at `black`: `c` blended towards
    /// `desaturate * c` by the knee of its saturation.
    ///
    /// Single precision in this order, each operation rounded:
    /// `d = c - black`; `sum = max((d0 + d1) + d2, 1e-4)`; `s = 0.5 *
    /// ((sum + max(d)) - 4 * min(d)) / sum`; `s' = knee_b + knee_a * s`
    /// above the threshold, else `s`; `r = s' / s - 1` (0 unless `s >
    /// 0`); `l = clamp(sum * shadow_scale, 0, 1)`; `w = -(l * r) * gain`;
    /// `out = c + (desaturate * c - c) * w`.
    #[inline]
    pub fn apply(&self, c: [f32; 3], black: f32) -> [f32; 3] {
        let c3 = mat3_apply_f32(&self.desaturate, c);
        let d = [c[0] - black, c[1] - black, c[2] - black];
        let sum = (d[0] + d[1] + d[2]).max(SOFT_CLIP_SUM_FLOOR);
        let mx = d[0].max(d[1]).max(d[2]);
        let mn = d[0].min(d[1]).min(d[2]);
        let s = 0.5 * ((sum + mx) - 4.0 * mn) / sum;
        let sp = if s > self.threshold {
            self.knee_b + self.knee_a * s
        } else {
            s
        };
        let r = if s > 0.0 { sp / s - 1.0 } else { 0.0 };
        let l = (sum * self.shadow_scale).clamp(0.0, 1.0);
        let w = -(l * r) * self.gain;
        [
            c[0] + (c3[0] - c[0]) * w,
            c[1] + (c3[1] - c[1]) * w,
            c[2] + (c3[2] - c[2]) * w,
        ]
    }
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

impl Image {
    /// Samples (`3 * width * height`) of an image of `width` x `height`,
    /// the size an output buffer of [`Pipeline::apply_into`] or
    /// [`Pipeline::encode_into`] needs.
    pub fn len_for(width: usize, height: usize) -> usize {
        3 * width * height
    }
}

/// The user-facing settings of a colour pipeline, for
/// [`crate::Camera::pipeline`].
///
/// The default is colour science generation 5, 5600 K, tint 0, ISO 800,
/// no exposure offset, Blackmagic Wide Gamut, Blackmagic Film generation 5,
/// and the saturation soft clip decided by the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelineSettings {
    /// Colour science generation (the clip's `viewing_bmdgen`). The soft
    /// clip exists from generation 5 on.
    pub generation: u8,
    /// White balance colour temperature, kelvin.
    pub kelvin: u32,
    /// White balance tint.
    pub tint: f32,
    /// ISO.
    pub iso: u32,
    /// Exposure offset, stops.
    pub exposure: f32,
    /// Output gamut.
    pub gamut: Gamut,
    /// Output transfer function.
    pub transfer: Transfer,
    /// Saturation soft clip: `None` lets the camera decide
    /// ([`soft_clip_enabled`] for the frame's chroma method), `Some(on)`
    /// forces it. It never applies before generation 5.
    pub soft_clip: Option<bool>,
}

impl Default for PipelineSettings {
    fn default() -> Self {
        PipelineSettings {
            generation: 5,
            kelvin: 5600,
            tint: 0.0,
            iso: 800,
            exposure: 0.0,
            gamut: Gamut::BlackmagicWide,
            transfer: Transfer::FilmGen5,
            soft_clip: None,
        }
    }
}

impl PipelineSettings {
    /// The default settings with the white balance (kelvin, tint) and ISO
    /// a frame was recorded with, where its metadata carries them.
    pub fn from_frame_metadata(meta: &crate::container::FrameMetadata) -> PipelineSettings {
        let d = PipelineSettings::default();
        PipelineSettings {
            kelvin: meta.white_balance_kelvin().unwrap_or(d.kelvin),
            tint: meta.white_balance_tint().map_or(d.tint, f32::from),
            iso: meta.iso().unwrap_or(d.iso),
            ..d
        }
    }
}

/// A configured colour pipeline from linear camera RGB to encoded output.
///
/// [`Pipeline::apply`] runs every stage in one pass. To look at the image
/// between stages, run them one at a time instead:
///
/// ```no_run
/// # fn f(rgb: &braw_rs::Rgb, pipeline: &braw_rs::color::Pipeline) {
/// let wb = pipeline.white_balance(rgb); // white-balanced camera RGB
/// let xyz = pipeline.to_xyz(&wb); // CIE XYZ, D65 white
/// let gamut = pipeline.to_gamut(&wb); // output gamut, linear
/// let clipped = pipeline.soft_clip(&gamut); // saturation soft clip
/// let out = pipeline.encode(&clipped); // exposure and transfer function
/// # }
/// ```
///
/// The intermediate images stay on the input's 16-bit scale with black at
/// [`Pipeline::black`]; [`Pipeline::encode`] (or [`encode`] with
/// [`Transfer::Linear`]) turns any of them into scene-linear values.
///
/// The fields are derived in double precision; the per-pixel work runs in
/// single precision on their rounded values ([`Pipeline::to_f32`]), one
/// operation at a time in a fixed order, so the staged result equals
/// [`Pipeline::apply`] exactly and a GPU can repeat it bit for bit.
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
    /// Camera-to-XYZ matrix ([`camera_to_xyz`]). Not used by
    /// [`Pipeline::apply`]; it is the matrix of [`Pipeline::to_xyz`].
    pub xyz: Mat3,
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
    ///
    /// The soft clip is on from generation 5 whatever the recording; see
    /// [`crate::Camera::pipeline`], which also applies the per-camera rule
    /// of [`soft_clip_enabled`], for the usual entry point.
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
        let settings = PipelineSettings {
            generation,
            kelvin,
            tint,
            iso,
            exposure,
            gamut,
            transfer,
            soft_clip: Some(true),
        };
        Pipeline::from_settings(camera_type, 1, &settings, true)
    }

    /// The pipeline of `settings` for a camera and calibration variant, with
    /// the soft clip on when `soft_clip` is set and the generation has one.
    pub(crate) fn from_settings(
        camera_type: &str,
        variant: u32,
        s: &PipelineSettings,
        soft_clip: bool,
    ) -> Option<Pipeline> {
        let cc = calibration_variant(camera_type, variant, s.generation)?;
        let black = crate::camera::sensor(camera_type, variant)
            .map(|s| s.black as f64)
            .unwrap_or(0.0);
        Some(Pipeline::from_calibration(
            cc,
            black,
            s.kelvin,
            s.tint,
            s.iso,
            s.exposure,
            s.gamut,
            s.transfer,
            soft_clip && s.generation >= 5,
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
                let mut desaturate = [[0.0; 3]; 3];
                for (i, row) in desaturate.iter_mut().enumerate() {
                    for (k, v) in row.iter_mut().enumerate() {
                        *v = if i == k { keep } else { 0.0 } + (1.0 - keep) / 3.0;
                    }
                }
                let knee_a = (sat1 - thr) / (1.0 - thr);
                SoftClip {
                    m3: mat3_mul(&desaturate, &matrix),
                    desaturate,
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
            xyz: camera_to_xyz(cc, k),
            soft_clip,
            scale,
            transfer,
        }
    }

    /// The per-pixel form of the pipeline: its gains, levels, matrices
    /// and soft clip rounded to single precision. The image methods build
    /// it once per call; [`Pipeline::pixel`] builds it every time, so to
    /// process many pixels one by one, build it once and call
    /// [`PipelineF32::pixel`].
    pub fn to_f32(&self) -> PipelineF32 {
        PipelineF32 {
            gains: self.gains.map(|g| g as f32),
            black: self.black as f32,
            white_clamp: self.white_clamp as f32,
            matrix: mat3_to_f32(&self.matrix),
            xyz: mat3_to_f32(&self.xyz),
            soft_clip: self.soft_clip.as_ref().map(SoftClip::to_f32),
            scale: self.scale as f32,
            transfer: self.transfer,
        }
    }

    /// Process one linear camera RGB pixel: every stage
    /// ([`PipelineF32::pixel`]).
    #[inline]
    pub fn pixel(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.to_f32().pixel(rgb)
    }

    /// Process a whole image: every stage in one pass.
    pub fn apply(&self, rgb: &Rgb) -> Image {
        let mut data = vec![0f32; Image::len_for(rgb.width, rgb.height)];
        let px = self.to_f32();
        map_pixels_into(rgb, &mut data, |p| px.pixel(p));
        Image {
            width: rgb.width,
            height: rgb.height,
            data,
        }
    }

    /// [`Pipeline::apply`] into a caller buffer of at least
    /// [`Image::len_for`] the size of `rgb`, for reusing one buffer across
    /// frames. The first that many samples are written, interleaved and
    /// row-major; the rest are left alone. Returns
    /// [`Error::InvalidArgument`] when `out` is too small.
    ///
    /// The other stages have `_into` forms with the same contract; the
    /// allocating forms call them.
    pub fn apply_into(&self, rgb: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(rgb, out)?;
        let px = self.to_f32();
        map_pixels_into(rgb, out, |p| px.pixel(p));
        Ok(())
    }

    /// Stage 1: white balance ([`white_balance`] about [`Pipeline::black`]).
    pub fn white_balance(&self, rgb: &Rgb) -> Rgb {
        self.stage(rgb, |rgb, out| self.white_balance_into(rgb, out))
    }

    /// [`Pipeline::white_balance`] into a caller buffer (see
    /// [`Pipeline::apply_into`]).
    pub fn white_balance_into(&self, rgb: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(rgb, out)?;
        let px = self.to_f32();
        map_pixels_into(rgb, out, |c| px.white_balance(c));
        Ok(())
    }

    /// Stage 2: white-balanced camera RGB to the output gamut
    /// ([`Pipeline::matrix`]).
    pub fn to_gamut(&self, wb: &Rgb) -> Rgb {
        self.stage(wb, |rgb, out| self.to_gamut_into(rgb, out))
    }

    /// [`Pipeline::to_gamut`] into a caller buffer (see
    /// [`Pipeline::apply_into`]).
    pub fn to_gamut_into(&self, wb: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(wb, out)?;
        let px = self.to_f32();
        map_pixels_into(wb, out, |c| px.to_gamut(c));
        Ok(())
    }

    /// White-balanced camera RGB to CIE XYZ, D65 white ([`Pipeline::xyz`]).
    /// An alternative to [`Pipeline::to_gamut`]; the later stages do not use it.
    pub fn to_xyz(&self, wb: &Rgb) -> Rgb {
        self.stage(wb, |rgb, out| self.to_xyz_into(rgb, out))
    }

    /// [`Pipeline::to_xyz`] into a caller buffer (see
    /// [`Pipeline::apply_into`]).
    pub fn to_xyz_into(&self, wb: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(wb, out)?;
        let px = self.to_f32();
        map_pixels_into(wb, out, |c| px.to_xyz(c));
        Ok(())
    }

    /// Stage 3: the saturation soft clip of an image in the output gamut, or
    /// a copy of it when the soft clip is disabled.
    pub fn soft_clip(&self, gamut: &Rgb) -> Rgb {
        self.stage(gamut, |rgb, out| self.soft_clip_into(rgb, out))
    }

    /// [`Pipeline::soft_clip`] into a caller buffer (see
    /// [`Pipeline::apply_into`]).
    pub fn soft_clip_into(&self, gamut: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(gamut, out)?;
        match &self.soft_clip {
            Some(sc) => soft_clip_about(gamut, out, self.black as f32, &sc.to_f32()),
            None => {
                let n = Image::len_for(gamut.width, gamut.height);
                out[..n].copy_from_slice(&gamut.data[..n]);
            }
        }
        Ok(())
    }

    /// Stage 4: exposure scale and output transfer function.
    pub fn encode(&self, rgb: &Rgb) -> Image {
        let mut data = vec![0f32; Image::len_for(rgb.width, rgb.height)];
        self.encode_into(rgb, &mut data)
            .expect("buffer sized for the image");
        Image {
            width: rgb.width,
            height: rgb.height,
            data,
        }
    }

    /// [`Pipeline::encode`] into a caller buffer (see
    /// [`Pipeline::apply_into`]).
    pub fn encode_into(&self, rgb: &Rgb, out: &mut [f32]) -> Result<()> {
        check_out(rgb, out)?;
        let px = self.to_f32();
        map_pixels_into(rgb, out, |c| px.encode(c));
        Ok(())
    }

    /// Run a linear stage into a new image with black at [`Pipeline::black`].
    fn stage(&self, rgb: &Rgb, f: impl FnOnce(&Rgb, &mut [f32]) -> Result<()>) -> Rgb {
        let mut data = vec![0f32; Image::len_for(rgb.width, rgb.height)];
        f(rgb, &mut data).expect("buffer sized for the image");
        Rgb {
            width: rgb.width,
            height: rgb.height,
            data,
            black: self.black as f32,
        }
    }
}

/// The per-pixel form of a [`Pipeline`] ([`Pipeline::to_f32`]): its
/// parameters rounded to single precision, and the stages as functions of
/// one pixel. Every operation is single precision and rounded on its own
/// (no fused multiply-adds), in the order the stage functions document,
/// so the result is reproducible on any IEEE 754 machine, a GPU included,
/// up to the transfer functions' `powf`, `ln` and `exp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelineF32 {
    /// White-balance gains.
    pub gains: [f32; 3],
    /// Black level of the input.
    pub black: f32,
    /// Upper clamp after white balance.
    pub white_clamp: f32,
    /// Camera-to-gamut matrix.
    pub matrix: Mat3F,
    /// Camera-to-XYZ matrix.
    pub xyz: Mat3F,
    /// Saturation soft clip, if enabled.
    pub soft_clip: Option<SoftClipF32>,
    /// Scale from 16-bit values above black to scene linear.
    pub scale: f32,
    /// Output transfer function.
    pub transfer: Transfer,
}

impl PipelineF32 {
    /// Stage 1 of one pixel ([`white_balance_pixel`]).
    #[inline]
    pub fn white_balance(&self, c: [f32; 3]) -> [f32; 3] {
        white_balance_pixel(c, self.black, self.gains, self.white_clamp)
    }

    /// Stage 2 of one white-balanced pixel ([`transform_pixel`] with the
    /// camera-to-gamut matrix).
    #[inline]
    pub fn to_gamut(&self, c: [f32; 3]) -> [f32; 3] {
        transform_pixel(&self.matrix, c, self.black)
    }

    /// One white-balanced pixel to CIE XYZ ([`transform_pixel`] with the
    /// camera-to-XYZ matrix).
    #[inline]
    pub fn to_xyz(&self, c: [f32; 3]) -> [f32; 3] {
        transform_pixel(&self.xyz, c, self.black)
    }

    /// Stage 3 of one pixel in the output gamut ([`SoftClipF32::apply`]),
    /// or the pixel unchanged without a soft clip.
    #[inline]
    pub fn soft_clip(&self, c: [f32; 3]) -> [f32; 3] {
        match &self.soft_clip {
            Some(sc) => sc.apply(c, self.black),
            None => c,
        }
    }

    /// Stage 4 of one pixel ([`encode_pixel`]).
    #[inline]
    pub fn encode(&self, c: [f32; 3]) -> [f32; 3] {
        encode_pixel(c, self.black, self.scale, self.transfer)
    }

    /// Every stage of one linear camera RGB pixel, one after another.
    #[inline]
    pub fn pixel(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.encode(self.soft_clip(self.to_gamut(self.white_balance(rgb))))
    }
}

/// Check that `out` holds the samples of an image the size of `rgb`.
fn check_out(rgb: &Rgb, out: &[f32]) -> Result<()> {
    if out.len() < Image::len_for(rgb.width, rgb.height) {
        return Err(Error::InvalidArgument("output buffer too small"));
    }
    Ok(())
}

/// Write `f` of every pixel of `rgb` to the first `3 * width * height`
/// samples of `out`, a row per task.
fn map_pixels_into(rgb: &Rgb, out: &mut [f32], f: impl Fn([f32; 3]) -> [f32; 3] + Sync) {
    let w = rgb.width;
    if w == 0 {
        return;
    }
    let out = &mut out[..Image::len_for(w, rgb.height)];
    let row = |(y, out): (usize, &mut [f32])| {
        for x in 0..w {
            let p = f(rgb.pixel(x, y));
            out[3 * x..3 * x + 3].copy_from_slice(&p);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(3 * w).enumerate().for_each(row);
    }
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(3 * w).enumerate().for_each(row);
}

/// A linear image the size of `rgb` and with its black level, its samples
/// written by `f`.
fn linear_image(rgb: &Rgb, f: impl FnOnce(&mut [f32])) -> Rgb {
    let mut data = vec![0f32; Image::len_for(rgb.width, rgb.height)];
    f(&mut data);
    Rgb {
        width: rgb.width,
        height: rgb.height,
        data,
        black: rgb.black,
    }
}

/// White balance of one pixel: `min((c - black) * gain + black,
/// white_clamp)` per channel, in single precision in that order.
#[inline]
pub fn white_balance_pixel(c: [f32; 3], black: f32, gains: [f32; 3], white_clamp: f32) -> [f32; 3] {
    [0, 1, 2].map(|i| ((c[i] - black) * gains[i] + black).min(white_clamp))
}

/// A matrix applied to one pixel about black: `m * (c - black) + black`,
/// in single precision with the rows summed as in [`mat3_apply_f32`].
#[inline]
pub fn transform_pixel(m: &Mat3F, c: [f32; 3], black: f32) -> [f32; 3] {
    mat3_apply_f32(m, [c[0] - black, c[1] - black, c[2] - black]).map(|v| v + black)
}

/// One pixel encoded: `transfer((c - black) * scale)` per channel, the
/// argument in single precision.
#[inline]
pub fn encode_pixel(c: [f32; 3], black: f32, scale: f32, transfer: Transfer) -> [f32; 3] {
    c.map(|v| transfer.encode((v - black) * scale))
}

fn soft_clip_about(rgb: &Rgb, out: &mut [f32], black: f32, sc: &SoftClipF32) {
    map_pixels_into(rgb, out, |c| sc.apply(c, black))
}

/// White balance: `(c - black) * gains + black`, clamped above at
/// `white_clamp` (65535 in [`Pipeline`]), with black at `rgb.black`.
pub fn white_balance(rgb: &Rgb, gains: [f64; 3], white_clamp: f64) -> Rgb {
    let (black, gains, clamp) = (rgb.black, gains.map(|g| g as f32), white_clamp as f32);
    linear_image(rgb, |out| {
        map_pixels_into(rgb, out, |c| white_balance_pixel(c, black, gains, clamp))
    })
}

/// Apply a 3x3 colour matrix about black: `m * (c - black) + black`, with
/// black at `rgb.black`. With [`camera_to_gamut`] or [`camera_to_xyz`] on a
/// white-balanced image this gives the output gamut or CIE XYZ.
pub fn transform(rgb: &Rgb, m: &Mat3) -> Rgb {
    let (black, m) = (rgb.black, mat3_to_f32(m));
    linear_image(rgb, |out| {
        map_pixels_into(rgb, out, |c| transform_pixel(&m, c, black))
    })
}

/// The saturation soft clip of an image in the output gamut the
/// [`SoftClip`] was made for, with black at `rgb.black`.
pub fn soft_clip(rgb: &Rgb, sc: &SoftClip) -> Rgb {
    let sc = sc.to_f32();
    linear_image(rgb, |out| soft_clip_about(rgb, out, rgb.black, &sc))
}

/// Encode a linear image: `transfer((c - black) * scale)`, with black at
/// `rgb.black`. With [`Transfer::Linear`] this gives scene-linear values
/// (18% grey at 0.18 for [`Pipeline::scale`]).
pub fn encode(rgb: &Rgb, scale: f64, transfer: Transfer) -> Image {
    let mut data = vec![0f32; Image::len_for(rgb.width, rgb.height)];
    let (black, scale) = (rgb.black, scale as f32);
    map_pixels_into(rgb, &mut data, |c| encode_pixel(c, black, scale, transfer));
    Image {
        width: rgb.width,
        height: rgb.height,
        data,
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

    /// A synthetic camera RGB image: a sweep of hues, saturations and
    /// levels from below black to past the white clamp.
    fn sweep(black: f32) -> Rgb {
        let (w, h) = (64, 48);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            let level = black - 50.0 + (70000.0 - black) * (y as f32 / (h - 1) as f32).powi(3);
            for x in 0..w {
                let hue = x as f32 / w as f32 * std::f32::consts::TAU;
                let sat = (x % 4) as f32 / 3.0;
                for k in 0..3 {
                    let t = 0.5 + 0.5 * (hue + k as f32 * std::f32::consts::TAU / 3.0).cos();
                    data.push(black + (level - black) * (1.0 - sat + sat * t));
                }
            }
        }
        Rgb {
            width: w,
            height: h,
            data,
            black,
        }
    }

    #[test]
    fn staged_pipeline_matches_fused() {
        for (camera, transfer, gamut) in [
            (
                "Blackmagic URSA Mini Pro 4.6K",
                Transfer::Linear,
                Gamut::BlackmagicWide,
            ),
            (
                "Blackmagic Pocket Cinema Camera 4K",
                Transfer::FilmGen5,
                Gamut::Rec709,
            ),
            ("Blackmagic PYXIS 6K", Transfer::Linear, Gamut::Rec2020),
            (
                "Blackmagic URSA Cine 12K LF",
                Transfer::Bt1886,
                Gamut::P3D65,
            ),
        ] {
            let pipe = Pipeline::for_camera(camera, 5, 4300, 7.0, 800, 0.5, gamut, transfer)
                .expect("calibration");
            assert!(pipe.soft_clip.is_some(), "{camera}: no soft clip to test");
            let rgb = sweep(pipe.black as f32);
            let fused = pipe.apply(&rgb);
            let wb = pipe.white_balance(&rgb);
            let staged = pipe.encode(&pipe.soft_clip(&pipe.to_gamut(&wb)));
            // the free functions with the pipeline's parameters agree too
            let sc = pipe.soft_clip.as_ref().unwrap();
            let free = encode(
                &soft_clip(
                    &transform(&white_balance(&rgb, pipe.gains, 65535.0), &pipe.matrix),
                    sc,
                ),
                pipe.scale,
                pipe.transfer,
            );
            let mut worst = 0f32;
            for ((f, s), r) in fused.data.iter().zip(&staged.data).zip(&free.data) {
                assert_eq!(s, r, "{camera}");
                worst = worst.max((f - s).abs() / f.abs().max(1.0));
            }
            // f32 rounding of the intermediate images, magnified by the
            // steep start of the curved transfer functions; well under one
            // 16-bit output code
            assert!(worst < 4e-6, "{camera}: worst difference {worst:e}");
            // the one-pass form runs the stages' own single-precision
            // arithmetic, so it is not just close but equal
            assert!(fused.data == staged.data, "{camera}: one pass differs");

            // XYZ: a white-balanced neutral above black lands on D65
            let xyz = pipe.to_xyz(&wb);
            let b = pipe.black as f32;
            let lin = encode(&xyz, pipe.scale, Transfer::Linear);
            assert_eq!(lin.width, rgb.width);
            let mut neutral = rgb.clone();
            for v in neutral.data.chunks_mut(3) {
                let g = [
                    1.0 / pipe.gains[0],
                    1.0 / pipe.gains[1],
                    1.0 / pipe.gains[2],
                ];
                for k in 0..3 {
                    v[k] = b + 1000.0 * g[k] as f32;
                }
            }
            let n = pipe.to_xyz(&pipe.white_balance(&neutral)).pixel(0, 0);
            let d = [n[0] - b, n[1] - b, n[2] - b];
            let sum = d[0] + d[1] + d[2];
            assert!((d[1] - 1000.0).abs() < 1e-2, "{camera}: {d:?}");
            assert!((d[0] / sum - 0.312717).abs() < 1e-5, "{camera}: {d:?}");
        }
    }

    #[test]
    fn staged_into_forms_match_the_allocating_forms() {
        let pipe = Pipeline::for_camera(
            "Blackmagic PYXIS 6K",
            5,
            4300,
            7.0,
            800,
            0.5,
            Gamut::Rec709,
            Transfer::FilmGen5,
        )
        .expect("calibration");
        let rgb = sweep(pipe.black as f32);
        let n = Image::len_for(rgb.width, rgb.height);
        assert_eq!(n, rgb.data.len());
        // one buffer, larger than needed, reused by every stage
        let mut out = vec![-1.0f32; n + 5];
        let wb = pipe.white_balance(&rgb);
        let gamut = pipe.to_gamut(&wb);
        type Stage<'a> = Box<dyn Fn(&mut [f32]) -> Result<()> + 'a>;
        let cases: [(Vec<f32>, Stage<'_>); 6] = [
            (
                pipe.apply(&rgb).data,
                Box::new(|o| pipe.apply_into(&rgb, o)),
            ),
            (
                wb.data.clone(),
                Box::new(|o| pipe.white_balance_into(&rgb, o)),
            ),
            (gamut.data.clone(), Box::new(|o| pipe.to_gamut_into(&wb, o))),
            (
                pipe.to_xyz(&wb).data,
                Box::new(|o| pipe.to_xyz_into(&wb, o)),
            ),
            (
                pipe.soft_clip(&gamut).data,
                Box::new(|o| pipe.soft_clip_into(&gamut, o)),
            ),
            (
                pipe.encode(&gamut).data,
                Box::new(|o| pipe.encode_into(&gamut, o)),
            ),
        ];
        for (i, (expect, run)) in cases.iter().enumerate() {
            run(&mut out).unwrap();
            assert!(out[..n] == expect[..], "stage {i}");
            assert!(
                out[n..].iter().all(|&v| v == -1.0),
                "stage {i} wrote past the image"
            );
            assert!(run(&mut vec![0.0; n - 1]).is_err(), "stage {i}");
        }
        let off = pipe.clone().without_soft_clip();
        off.soft_clip_into(&gamut, &mut out).unwrap();
        assert!(out[..n] == gamut.data[..]);
    }

    #[test]
    fn soft_clip_matrix_factors_through_the_gamut() {
        let pipe = Pipeline::for_camera(
            "Blackmagic URSA Mini Pro 4.6K",
            5,
            5600,
            0.0,
            800,
            0.0,
            Gamut::BlackmagicWide,
            Transfer::Linear,
        )
        .unwrap();
        let sc = pipe.soft_clip.unwrap();
        let m3 = mat3_mul(&sc.desaturate, &pipe.matrix);
        assert_eq!(m3, sc.m3);
        for row in sc.desaturate {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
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
