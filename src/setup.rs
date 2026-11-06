//! One handle for a clip's camera: its reconstruction parameters, colour
//! calibration and the soft-clip rule, looked up once from the clip.
//!
//! ```no_run
//! # fn f(clip: &mut braw_rs::Clip) -> braw_rs::Result<()> {
//! use braw_rs::{Camera, PipelineSettings, FrameMetadata};
//! let camera = Camera::from_clip(clip);
//! let sample = clip.read_frame(0)?;
//! let frame = braw_rs::decode_frame(&sample)?;
//! let meta = FrameMetadata::parse(&sample)?;
//! let settings = meta
//!     .as_ref()
//!     .map(PipelineSettings::from_frame_metadata)
//!     .unwrap_or_default();
//! let pipeline = camera.pipeline(frame.header.mode, &settings).expect("calibrated");
//! let gain = camera.analog_gain(meta.as_ref(), clip.metadata());
//! let params = camera
//!     .params(frame.header.mode, pipeline.gains, gain)
//!     .expect("known sensor");
//! # let _ = (params, pipeline);
//! # Ok(())
//! # }
//! ```

use crate::camera::{self, SensorParams};
use crate::camera_color::CameraColor;
use crate::color::{self, Pipeline, PipelineSettings};
use crate::container::{Clip, ClipMetadata, FrameMetadata};
use crate::header::Mode;
use crate::reconstruct::CameraParams;

/// The camera a clip was recorded with, resolved once from its
/// `camera_type` metadata string and calibration variant.
///
/// Cameras the crate has no sensor record for still make a `Camera`;
/// [`Camera::params`] and [`Camera::pipeline`] then return `None` (or
/// the pipeline only, when a colour calibration exists without a sensor
/// record).
#[derive(Clone, Debug)]
pub struct Camera {
    camera_type: String,
    variant: u32,
    sensor: Option<&'static SensorParams>,
}

impl Camera {
    /// The camera with metadata string `camera_type`, in its first
    /// calibration variant.
    pub fn new(camera_type: &str) -> Camera {
        Camera::with_variant(camera_type, 1)
    }

    /// The camera with metadata string `camera_type` in calibration
    /// variant `variant` ([`Clip::calibration_variant`]).
    pub fn with_variant(camera_type: &str, variant: u32) -> Camera {
        Camera {
            camera_type: camera_type.to_string(),
            variant,
            sensor: camera::sensor(camera_type, variant),
        }
    }

    /// The camera a clip was recorded with: its `camera_type` (an unnamed
    /// camera when the clip has none) and calibration variant.
    pub fn from_clip(clip: &Clip) -> Camera {
        Camera::with_variant(
            clip.metadata().camera_type().unwrap_or_default(),
            clip.calibration_variant(),
        )
    }

    /// The `camera_type` metadata string.
    pub fn camera_type(&self) -> &str {
        &self.camera_type
    }

    /// The calibration variant.
    pub fn variant(&self) -> u32 {
        self.variant
    }

    /// The analog gain a frame was recorded at, which selects the sensor's
    /// companding curve: the frame's own, else the clip's, else 1.
    pub fn analog_gain(&self, frame: Option<&FrameMetadata>, clip: &ClipMetadata) -> f32 {
        frame
            .and_then(FrameMetadata::analog_gain)
            .or_else(|| clip.analog_gain())
            .filter(|g| g.is_finite() && *g > 0.0)
            .unwrap_or(1.0)
    }

    /// The sensor record, if the camera is known.
    pub fn sensor(&self) -> Option<&'static SensorParams> {
        self.sensor
    }

    /// Reconstruction parameters for frames of codec mode `mode` recorded
    /// at analog gain `analog_gain` ([`Camera::analog_gain`]) and developed
    /// with white-balance gains `white_balance` (the frame's [`Pipeline`]'s
    /// `gains`), if the sensor is known.
    pub fn params(
        &self,
        mode: Mode,
        white_balance: [f64; 3],
        analog_gain: f32,
    ) -> Option<CameraParams> {
        self.sensor
            .map(|s| s.params(mode, white_balance, analog_gain))
    }

    /// The colour calibration for colour science generation `generation`.
    pub fn calibration(&self, generation: u8) -> Option<&'static CameraColor> {
        color::calibration_variant(&self.camera_type, self.variant, generation)
    }

    /// Whether the saturation soft clip applies to frames of codec mode
    /// `mode` ([`color::soft_clip_enabled`]; on for cameras without a
    /// sensor record).
    pub fn soft_clip_enabled(&self, mode: Mode) -> bool {
        self.sensor
            .is_none_or(|s| color::soft_clip_enabled(&self.camera_type, s.method(mode)))
    }

    /// The colour pipeline for frames of codec mode `mode` with
    /// `settings`, or `None` when the camera has no calibration for the
    /// generation. The soft clip follows [`PipelineSettings::soft_clip`],
    /// defaulting to [`Camera::soft_clip_enabled`].
    pub fn pipeline(&self, mode: Mode, settings: &PipelineSettings) -> Option<Pipeline> {
        let soft_clip = settings
            .soft_clip
            .unwrap_or_else(|| self.soft_clip_enabled(mode));
        Pipeline::from_settings(&self.camera_type, self.variant, settings, soft_clip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{Gamut, Transfer};
    use crate::reconstruct::ChromaMethod;

    #[test]
    fn lookups_match_the_string_keyed_functions() {
        let name = "Blackmagic URSA Mini Pro 4.6K";
        let cam = Camera::new(name);
        assert_eq!(cam.camera_type(), name);
        assert!(cam.sensor().is_some());
        let wb = [2.0, 1.0, 1.5];
        assert_eq!(
            cam.params(Mode::Classic, wb, 1.0),
            camera::sensor(name, 1).map(|s| s.params(Mode::Classic, wb, 1.0))
        );
        assert!(cam.calibration(5).is_some());
        let unknown = Camera::new("no such camera");
        assert!(
            unknown.sensor().is_none() && unknown.params(Mode::Banded, [1.0; 3], 1.0).is_none()
        );
        assert!(unknown.soft_clip_enabled(Mode::Banded));
        assert!(
            unknown
                .pipeline(Mode::Banded, &PipelineSettings::default())
                .is_none()
        );
    }

    #[test]
    fn variants_and_aliases_select_their_records() {
        let pyxis = Camera::with_variant("Blackmagic PYXIS 12K", 2);
        assert_eq!(pyxis.sensor().unwrap().variant, 2);
        assert_eq!(pyxis.calibration(5).unwrap().variant, 2);
        assert!(
            Camera::with_variant("Blackmagic PYXIS 12K", 3)
                .sensor()
                .is_none()
        );
        // an alias of the URSA Cine 12K LF
        let alias = Camera::new("Blackmagic URSA Cine 12K");
        let lf = Camera::new("Blackmagic URSA Cine 12K LF");
        assert_eq!(alias.sensor().unwrap().id, lf.sensor().unwrap().id);
        assert!(alias.calibration(5).is_some());
    }

    #[test]
    fn the_analog_gain_selects_the_curve() {
        let fp = Camera::new("SIGMA fp L");
        let s = fp.sensor().unwrap();
        assert_eq!(s.curve(1.0).gain, 1.0);
        assert_eq!(s.curve(1.2599211).chroma_floor, 12.0);
        // between two listed gains: the nearer in stops
        assert_eq!(s.curve(1.2).gain, s.curve(1.2599211).gain);
        let meta = ClipMetadata::default();
        assert_eq!(fp.analog_gain(None, &meta), 1.0);
    }

    #[test]
    fn pipeline_applies_the_soft_clip_rule() {
        let name = "Blackmagic URSA Cine 12K LF";
        let cam = Camera::new(name);
        let lattice = cam.sensor().unwrap().method(Mode::FourColor);
        assert_eq!(lattice, ChromaMethod::Lattice);
        assert!(!cam.soft_clip_enabled(Mode::FourColor));
        assert!(cam.soft_clip_enabled(Mode::Large));
        let s = PipelineSettings {
            kelvin: 4300,
            tint: 7.0,
            exposure: 0.5,
            gamut: Gamut::Rec2020,
            transfer: Transfer::Linear,
            ..PipelineSettings::default()
        };
        let p = cam.pipeline(Mode::FourColor, &s).unwrap();
        assert!(p.soft_clip.is_none());
        assert!(cam.pipeline(Mode::Large, &s).unwrap().soft_clip.is_some());
        let forced = PipelineSettings {
            soft_clip: Some(true),
            ..s
        };
        assert!(
            cam.pipeline(Mode::FourColor, &forced)
                .unwrap()
                .soft_clip
                .is_some()
        );
        // the same pipeline as the positional constructor
        let q = Pipeline::for_camera(
            name,
            5,
            4300,
            7.0,
            800,
            0.5,
            Gamut::Rec2020,
            Transfer::Linear,
        )
        .unwrap()
        .without_soft_clip();
        assert_eq!(
            (p.gains, p.black, p.matrix, p.scale),
            (q.gains, q.black, q.matrix, q.scale)
        );
        // no soft clip before generation 5, even when asked for
        let gen4 = PipelineSettings {
            generation: 4,
            ..forced
        };
        if let Some(p4) = cam.pipeline(Mode::Large, &gen4) {
            assert!(p4.soft_clip.is_none());
        }
    }
}
