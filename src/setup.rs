//! One handle for a clip's camera: its reconstruction parameters, colour
//! calibration and the soft-clip rule, looked up once from the clip
//! metadata.
//!
//! ```no_run
//! # fn f(clip: &mut braw_rs::Clip) -> braw_rs::Result<()> {
//! use braw_rs::{Camera, PipelineSettings, FrameMetadata};
//! let camera = Camera::from_metadata(clip.metadata());
//! let sample = clip.read_frame(0)?;
//! let frame = braw_rs::decode_frame(&sample)?;
//! let params = camera.params(frame.header.mode).expect("known sensor");
//! let settings = FrameMetadata::parse(&sample)?
//!     .map(|m| PipelineSettings::from_frame_metadata(&m))
//!     .unwrap_or_default();
//! let pipeline = camera.pipeline(frame.header.mode, &settings).expect("calibrated");
//! # let _ = (params, pipeline);
//! # Ok(())
//! # }
//! ```

use crate::camera::{self, SensorParams};
use crate::camera_color::CameraColor;
use crate::color::{self, Pipeline, PipelineSettings};
use crate::container::ClipMetadata;
use crate::header::Mode;
use crate::reconstruct::CameraParams;

/// The camera a clip was recorded with, resolved once from its
/// `camera_type` metadata string.
///
/// Cameras the crate has no sensor record for still make a `Camera`;
/// [`Camera::params`] and [`Camera::pipeline`] then return `None` (or
/// the pipeline only, when a colour calibration exists without a sensor
/// record).
#[derive(Clone, Debug)]
pub struct Camera {
    camera_type: String,
    sensor: Option<&'static SensorParams>,
}

impl Camera {
    /// The camera with metadata string `camera_type`.
    pub fn new(camera_type: &str) -> Camera {
        Camera {
            camera_type: camera_type.to_string(),
            sensor: camera::sensor(camera_type),
        }
    }

    /// The camera named by a clip's metadata (an unnamed camera when the
    /// clip has no `camera_type`).
    pub fn from_metadata(meta: &ClipMetadata) -> Camera {
        Camera::new(meta.camera_type().unwrap_or_default())
    }

    /// The `camera_type` metadata string.
    pub fn camera_type(&self) -> &str {
        &self.camera_type
    }

    /// The sensor record, if the camera is known.
    pub fn sensor(&self) -> Option<&'static SensorParams> {
        self.sensor
    }

    /// Reconstruction parameters for frames of codec mode `mode`, if the
    /// sensor is known.
    pub fn params(&self, mode: Mode) -> Option<CameraParams> {
        self.sensor.map(|s| s.params(mode))
    }

    /// The colour calibration for colour science generation `generation`.
    pub fn calibration(&self, generation: u8) -> Option<&'static CameraColor> {
        color::calibration(&self.camera_type, generation)
    }

    /// Whether the saturation soft clip applies to frames of codec mode
    /// `mode` ([`color::soft_clip_enabled`]; on for cameras without a
    /// sensor record).
    pub fn soft_clip_enabled(&self, mode: Mode) -> bool {
        self.params(mode)
            .is_none_or(|p| color::soft_clip_enabled(&self.camera_type, p.method))
    }

    /// The colour pipeline for frames of codec mode `mode` with
    /// `settings`, or `None` when the camera has no calibration for the
    /// generation. The soft clip follows [`PipelineSettings::soft_clip`],
    /// defaulting to [`Camera::soft_clip_enabled`].
    pub fn pipeline(&self, mode: Mode, settings: &PipelineSettings) -> Option<Pipeline> {
        let soft_clip = settings
            .soft_clip
            .unwrap_or_else(|| self.soft_clip_enabled(mode));
        Pipeline::from_settings(&self.camera_type, settings, soft_clip)
    }
}
