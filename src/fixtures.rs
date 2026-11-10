//! The test frames under `BRAW_FIXTURES`: one coded sample per file,
//! `<name>.frame`, each a whole sample (the `bmdf` frame metadata atom and
//! the coded picture) cut from a real clip.
//!
//! A sample carries no clip metadata, so [`FIXTURES`] records, per frame,
//! what its source clip said: the `camera_type` and calibration variant
//! that select the sensor parameters and calibration, the crop, the colour
//! generation, the anamorphic squeeze and the frame rate. Tests here and in applications
//! that wrap these frames in a container of their own read the same list,
//! so a camera is named in one place.
//!
//! Each entry was taken from its clip by matching the sample bytes against
//! every sample of the footage; a clip's folder name can mislead (the
//! `pocket6k` frame comes from a clip whose metadata names the Pocket
//! Cinema Camera 4K, and that is what the decoder needs).

use crate::setup::Camera;
use std::path::{Path, PathBuf};

/// One test frame and the clip metadata of the clip it was cut from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixture {
    /// File stem: the sample is `<name>.frame` in the fixture directory.
    pub name: &'static str,
    /// The clip's `camera_type`.
    pub camera_type: &'static str,
    /// The clip's calibration variant ([`crate::Clip::calibration_variant`]).
    pub variant: u32,
    /// The clip's `manufacturer`.
    pub manufacturer: &'static str,
    /// The clip's `crop_origin`, in coded pixels.
    pub crop_origin: [f32; 2],
    /// The clip's `crop_size`, in coded pixels.
    pub crop_size: [f32; 2],
    /// The clip's `viewing_bmdgen` (colour science generation).
    pub viewing_bmdgen: u32,
    /// The clip's `anamorphic` squeeze, such as `"2x"`, when it has one.
    pub anamorphic: Option<&'static str>,
    /// The video track's timescale (units per second).
    pub timescale: u32,
    /// The clip's sample duration, in timescale units.
    pub frame_duration: u32,
    /// File name of the source clip.
    pub source: &'static str,
    /// Index of the frame in the source clip.
    pub source_frame: usize,
}

/// Every fixture frame.
pub const FIXTURES: [Fixture; 28] = [
    Fixture {
        name: "ump46k",
        camera_type: "Blackmagic URSA Mini Pro 4.6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 16.0],
        crop_size: [4608.0, 2592.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "sample.braw (Blackmagic RAW SDK Media)",
        source_frame: 0,
    },
    Fixture {
        name: "wedding",
        camera_type: "Blackmagic URSA Mini Pro 4.6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 16.0],
        crop_size: [4608.0, 2592.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A056_08251956_C074.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pocket4k",
        camera_type: "Blackmagic Pocket Cinema Camera 4K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [3840.0, 2160.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "awesome-pocket4k-a.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pocket6k",
        camera_type: "Blackmagic Pocket Cinema Camera 4K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [4096.0, 2160.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 60,
        frame_duration: 1,
        source: "bridge_01.braw",
        source_frame: 0,
    },
    Fixture {
        name: "hadefilms",
        camera_type: "Blackmagic Pocket Cinema Camera 4K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [4096.0, 2160.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 25,
        frame_duration: 1,
        source: "A024_07130221_C005.braw",
        source_frame: 0,
    },
    Fixture {
        name: "eva1_3to1",
        camera_type: "EVA1",
        variant: 1,
        manufacturer: "Panasonic",
        crop_origin: [8.0, 8.0],
        crop_size: [5760.0, 3072.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "5.7k_3to1.braw",
        source_frame: 0,
    },
    Fixture {
        name: "eva1_12to1",
        camera_type: "EVA1",
        variant: 1,
        manufacturer: "Panasonic",
        crop_origin: [8.0, 8.0],
        crop_size: [5760.0, 3072.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "5.7k_12to1.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pyxis6k",
        camera_type: "Blackmagic PYXIS 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [8.0, 8.0],
        crop_size: [6048.0, 4032.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "A006_01011013_C003.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pyxis6k_f1234",
        camera_type: "Blackmagic PYXIS 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [8.0, 8.0],
        crop_size: [6048.0, 4032.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "A006_01011013_C003.braw",
        source_frame: 1234,
    },
    Fixture {
        name: "cc6k_c116",
        camera_type: "Blackmagic Cinema Camera 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [8.0, 8.0],
        crop_size: [4832.0, 4032.0],
        viewing_bmdgen: 5,
        anamorphic: Some("2x"),
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_09091750_C116.braw",
        source_frame: 0,
    },
    Fixture {
        name: "cc6k_c013",
        camera_type: "Blackmagic Cinema Camera 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [8.0, 8.0],
        crop_size: [6048.0, 4032.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_09150935_C013.braw",
        source_frame: 0,
    },
    Fixture {
        name: "cc6k_c019",
        camera_type: "Blackmagic Cinema Camera 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [8.0, 8.0],
        crop_size: [6048.0, 4032.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_09081923_C019.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pyxis12k",
        camera_type: "Blackmagic PYXIS 12K",
        variant: 2,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [8192.0, 3408.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_08112006_C220.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump_a001",
        camera_type: "Blackmagic URSA Mini Pro 12K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [7680.0, 4320.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_10031121_C004.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump12k_headlight",
        camera_type: "Blackmagic URSA Mini Pro 12K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [7680.0, 4320.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 60,
        frame_duration: 1,
        source: "Headlight.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump12k_lenkrad",
        camera_type: "Blackmagic URSA Mini Pro 12K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [7680.0, 4320.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 30,
        frame_duration: 1,
        source: "Lenkrad.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump12k_beach",
        camera_type: "Blackmagic URSA Mini Pro 12K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [24.0, 12.0],
        crop_size: [7680.0, 6408.0],
        viewing_bmdgen: 5,
        anamorphic: Some("2x"),
        timescale: 24,
        frame_duration: 1,
        source: "Walking-on-the-beach.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ursacine12k_c031",
        camera_type: "Blackmagic URSA Cine 12K LF",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [24.0, 12.0],
        crop_size: [12288.0, 8040.0],
        viewing_bmdgen: 5,
        anamorphic: Some("1.5x"),
        timescale: 24,
        frame_duration: 1,
        source: "A002_03301845_C031.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ursacine12k_c032",
        camera_type: "Blackmagic URSA Cine 12K LF",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [24.0, 12.0],
        crop_size: [12288.0, 8040.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "A001_03301623_C032.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ursacine12k_c066",
        camera_type: "Blackmagic URSA Cine 12K LF",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [24.0, 12.0],
        crop_size: [7680.0, 6408.0],
        viewing_bmdgen: 5,
        anamorphic: Some("2x"),
        timescale: 24000,
        frame_duration: 1001,
        source: "A001_05111831_C066.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ursacine17k_c077",
        camera_type: "Blackmagic URSA Cine 17K 65",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [11680.0, 5360.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "A001_02151306_C077.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ursacine17k_c078",
        camera_type: "Blackmagic URSA Cine 17K 65",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [24.0, 12.0],
        crop_size: [15360.0, 8040.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "B004_02260938_C078.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pocket6k_c049",
        camera_type: "Blackmagic Pocket Cinema Camera 6K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [6144.0, 2560.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A002_01131028_C049.braw",
        source_frame: 0,
    },
    Fixture {
        name: "pocket6kpro",
        camera_type: "Blackmagic Pocket Cinema Camera 6K Pro",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [6144.0, 3456.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 25,
        frame_duration: 1,
        source: "Through-The-Watchmakers-Eye-1.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump46kg2",
        camera_type: "Blackmagic URSA Mini Pro 4.6K G2",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 16.0],
        crop_size: [4096.0, 2304.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "A004_07092043_C006.braw",
        source_frame: 0,
    },
    Fixture {
        name: "ump12kolpf",
        camera_type: "Blackmagic URSA Mini Pro 12K OLPF",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [8192.0, 4320.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24,
        frame_duration: 1,
        source: "The-Baker.braw",
        source_frame: 0,
    },
    Fixture {
        name: "sigmafpl",
        camera_type: "SIGMA fp L",
        variant: 1,
        manufacturer: "SIGMA",
        crop_origin: [8.0, 8.0],
        crop_size: [3840.0, 2160.0],
        viewing_bmdgen: 4,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "FP_BMVA_002_Q0.braw",
        source_frame: 0,
    },
    // A constant-quality frame on built-in quantisation matrix 1 (every
    // other fixture uses matrix 0). Its expected decode is the SDK's own
    // decoded buffer, as the reference decoder gets this matrix wrong.
    Fixture {
        name: "ump12k_mother_f1",
        camera_type: "Blackmagic URSA Mini Pro 12K",
        variant: 1,
        manufacturer: "Blackmagic Design",
        crop_origin: [16.0, 8.0],
        crop_size: [4096.0, 2160.0],
        viewing_bmdgen: 5,
        anamorphic: None,
        timescale: 24000,
        frame_duration: 1001,
        source: "Mother-and-Child.braw",
        source_frame: 1,
    },
];

/// The fixture directory named by the `BRAW_FIXTURES` environment variable,
/// or `None` when it is not set.
pub fn dir() -> Option<PathBuf> {
    std::env::var_os("BRAW_FIXTURES").map(PathBuf::from)
}

/// The fixture called `name`, if there is one.
pub fn find(name: &str) -> Option<&'static Fixture> {
    FIXTURES.iter().find(|f| f.name == name)
}

impl Fixture {
    /// Path of the sample in the fixture directory `dir`.
    pub fn path(&self, dir: &Path) -> PathBuf {
        dir.join(format!("{}.frame", self.name))
    }

    /// The sample's bytes, read from the fixture directory `dir`.
    pub fn read(&self, dir: &Path) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.path(dir))
    }

    /// The camera of the source clip.
    pub fn camera(&self) -> Camera {
        Camera::with_variant(self.camera_type, self.variant)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fixture_names_a_known_sensor_and_calibration() {
        for f in &FIXTURES {
            let camera = f.camera();
            assert!(camera.sensor().is_some(), "{}: no sensor", f.name);
            assert!(
                camera.calibration(f.viewing_bmdgen as u8).is_some(),
                "{}: no calibration",
                f.name
            );
        }
    }

    #[test]
    fn names_are_unique() {
        for (i, f) in FIXTURES.iter().enumerate() {
            assert_eq!(find(f.name), Some(&FIXTURES[i]));
        }
    }
}
