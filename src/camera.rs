//! Reconstruction parameters of known cameras (`docs/format.md` section 10.4).
//!
//! Keyed by the `camera_type` clip metadata string. The chroma method and
//! colour-conversion coefficients follow from the codec mode of the frame;
//! the companding curve, black level and chroma weights are per sensor.
//!
//! This file is generated; do not edit by hand.

#![allow(clippy::excessive_precision, clippy::unreadable_literal)]

use crate::header::Mode;
use crate::reconstruct::{CameraParams, ChromaMethod, Decompand, ShadowChroma};

/// Per-sensor constants.
#[derive(Clone, Copy, Debug)]
pub struct SensorParams {
    /// `camera_type` metadata string.
    pub camera_type: &'static str,
    /// Colour filter phase.
    pub phase: u8,
    /// Companding curve `(k1, k0, q2, q1, q0, threshold, clamp)`.
    pub decompand: [f32; 7],
    /// Linear value of a zero colour difference.
    pub chroma_zero: f32,
    /// Lower bound of the luma weight.
    pub chroma_floor: f32,
    /// Black level.
    pub black: f32,
    /// Shadow chroma stage of four-colour sensors in the scaled (four-colour) codec mode: `(start, slope, offset, gain, target0, target1)`.
    pub shadow_four_color: Option<[f32; 6]>,
    /// Shadow chroma stage in the full-resolution (large-block) codec mode.
    pub shadow_large: Option<[f32; 6]>,
    /// Whether the sensor is a four-colour type whose planes are linearised before conversion.
    pub four_color: bool,
}

/// Known sensors.
pub const SENSORS: [SensorParams; 13] = [
    SensorParams {
        camera_type: "Blackmagic Cinema Camera 6K",
        phase: 2,
        decompand: [
            1.30538476,
            386.683075,
            0.00373765384,
            0.587755203,
            421.129272,
            96.0,
            65535.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 18.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic PYXIS 12K",
        phase: 3,
        decompand: [
            0.410959959,
            472.547852,
            0.00898989011,
            -1.31509888,
            555.398682,
            96.0,
            0.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 37.0,
        black: 512.0,
        shadow_four_color: Some([0.0, 0.0199999996, 0.5, -0.5, -0.0133890649, -0.410531819]),
        shadow_large: None,
        four_color: true,
    },
    SensorParams {
        camera_type: "Blackmagic PYXIS 6K",
        phase: 2,
        decompand: [
            1.30538476,
            386.683075,
            0.00373765384,
            0.587755203,
            421.129272,
            96.0,
            65535.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 18.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic Pocket Cinema Camera 4K",
        phase: 2,
        decompand: [
            1.446105,
            373.17392,
            0.00370247383,
            0.735230029,
            407.295929,
            96.0,
            65535.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 22.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic Pocket Cinema Camera 6K",
        phase: 2,
        decompand: [
            1.0006479,
            415.937805,
            0.00381383812,
            0.268391073,
            451.086121,
            96.0,
            65535.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 25.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic Pocket Cinema Camera 6K Pro",
        phase: 2,
        decompand: [
            1.0006479,
            415.937805,
            0.00381383812,
            0.268391073,
            451.086121,
            96.0,
            65535.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 25.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Cine 12K LF",
        phase: 3,
        decompand: [
            0.27214244,
            485.874329,
            0.0039959643,
            -0.495082706,
            522.701111,
            96.0,
            0.0,
        ],
        chroma_zero: 511.999969,
        chroma_floor: 35.0,
        black: 512.0,
        shadow_four_color: None,
        shadow_large: Some([0.0, 0.0199999996, 0.5, -0.5, -0.0208837576, -0.425908476]),
        four_color: true,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Cine 17K 65",
        phase: 3,
        decompand: [
            0.273973316,
            485.698547,
            0.00399550656,
            -0.493163973,
            522.521179,
            96.0,
            0.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 37.0,
        black: 512.0,
        shadow_four_color: Some([0.0, 0.0199999996, 0.5, -0.5, -0.0133890649, -0.410531819]),
        shadow_large: None,
        four_color: true,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Mini Pro 12K",
        phase: 3,
        decompand: [
            0.949712634,
            420.827576,
            0.00382657186,
            0.215010837,
            456.093262,
            96.0,
            0.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 48.0,
        black: 512.0,
        shadow_four_color: Some([0.0, 0.0199999996, 0.5, -0.5, -0.152441099, -0.38777113]),
        shadow_large: Some([0.0, 0.0199999996, 0.5, -0.5, -0.0106596053, -0.367843419]),
        four_color: true,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Mini Pro 12K OLPF",
        phase: 3,
        decompand: [
            0.949712634,
            420.827576,
            0.00382657186,
            0.215010837,
            456.093262,
            96.0,
            0.0,
        ],
        chroma_zero: 512.0,
        chroma_floor: 48.0,
        black: 512.0,
        shadow_four_color: Some([0.0, 0.0199999996, 0.5, -0.5, -0.0535874665, -0.382248133]),
        shadow_large: None,
        four_color: true,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Mini Pro 4.6K",
        phase: 1,
        decompand: [
            0.386640728,
            122.882492,
            0.00309246476,
            -0.207112521,
            151.382645,
            96.0,
            51186.0,
        ],
        chroma_zero: 160.0,
        chroma_floor: 28.0,
        black: 160.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "Blackmagic URSA Mini Pro 4.6K G2",
        phase: 1,
        decompand: [
            0.495375395,
            112.443962,
            0.00396215636,
            -0.265358597,
            148.959198,
            96.0,
            65535.0,
        ],
        chroma_zero: 160.0,
        chroma_floor: 28.0,
        black: 160.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
    SensorParams {
        camera_type: "EVA1",
        phase: 0,
        decompand: [
            0.503994405,
            975.616516,
            0.00259000133,
            0.00671413727,
            999.485962,
            96.0,
            44480.0,
        ],
        chroma_zero: 1023.99994,
        chroma_floor: 28.0,
        black: 1024.0,
        shadow_four_color: None,
        shadow_large: None,
        four_color: false,
    },
];

/// The sensor record for a `camera_type` string, if known.
pub fn sensor(camera_type: &str) -> Option<&'static SensorParams> {
    SENSORS.iter().find(|s| s.camera_type == camera_type)
}

/// Reconstruction parameters for a known camera and the codec mode of a frame.
pub fn params(camera_type: &str, mode: Mode) -> Option<CameraParams> {
    sensor(camera_type).map(|s| s.params(mode))
}

impl SensorParams {
    /// Reconstruction parameters for frames of codec mode `mode`.
    pub fn params(&self, mode: Mode) -> CameraParams {
        let d = self.decompand;
        let shadow = |p: Option<[f32; 6]>| {
            p.map(|v| ShadowChroma {
                black: self.black,
                start: v[0],
                slope: v[1],
                offset: v[2],
                gain: v[3],
                target0: v[4],
                target1: v[5],
            })
        };
        let (method, shadow_chroma) = if self.four_color {
            match mode {
                Mode::Large => (ChromaMethod::RatioLinear, shadow(self.shadow_large)),
                _ => (ChromaMethod::Lattice, shadow(self.shadow_four_color)),
            }
        } else {
            match mode {
                Mode::Classic => (ChromaMethod::LumaGuided, None),
                _ => (ChromaMethod::Ratio, None),
            }
        };
        let linear = matches!(method, ChromaMethod::RatioLinear | ChromaMethod::Lattice);
        CameraParams {
            method,
            phase: self.phase,
            ycc: if linear {
                (4.0 / 3.0, -2.0 / 3.0)
            } else {
                (1.5, -0.5)
            },
            code_max: if linear { 65535.0 } else { 4095.0 },
            decompand: Decompand {
                k1: d[0],
                k0: d[1],
                q2: d[2],
                q1: d[3],
                q0: d[4],
                threshold: d[5],
                clamp: d[6],
            },
            chroma_zero: self.chroma_zero,
            chroma_floor: self.chroma_floor,
            chroma_offset: if linear { self.black } else { 96.0 },
            black: self.black,
            shadow_chroma,
        }
    }
}
