//! Blackmagic RAW decoder in pure Rust.
//!
//! A `.braw` file is a QuickTime container whose video track holds one
//! intra-coded picture per frame. This crate reads the container
//! ([`container`]), decodes a picture into its coded planes ([`decode_frame`]:
//! a 12-bit luma plane and two half-size chroma difference planes), rebuilds
//! full-resolution camera RGB from them ([`reconstruct`], or one step at a
//! time: [`reconstruct::interpolate`] to full-size [`Planes`], then
//! [`reconstruct::convert`]) and provides the colour transforms needed to
//! display the result ([`color`]), either in one pass or one stage at a time (white balance, camera to XYZ or output gamut,
//! saturation soft clip, transfer function; see [`color::Pipeline`]).
//!
//! Frames can be decoded at a half, quarter or eighth of their size
//! straight from the coefficients ([`decode_frame_scaled`], [`Scale`]) and
//! reconstructed at that size; anamorphic recordings are desqueezed by
//! [`reconstruct_desqueezed`].
//!
//! The format is described in `docs/format.md`.
//!
//! ```no_run
//! let mut clip = braw_rs::Clip::open("clip.braw").unwrap();
//! let sample = clip.read_frame(0).unwrap();
//! let frame = braw_rs::decode_frame(&sample).unwrap();
//! println!("{}x{} coded, {} incomplete tiles", frame.width(), frame.height(), frame.incomplete_tiles.len());
//! ```

pub mod bits;
pub mod camera;
pub mod camera_color;
pub mod codebook;
#[allow(clippy::unreadable_literal)]
pub mod codebook_data;
pub mod color;
pub mod container;
pub mod deblock;
pub mod decoder;
pub mod error;
pub mod fixtures;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod header;
pub mod idct;
pub mod noise;
#[cfg(feature = "bench")]
pub mod profile;
#[cfg(not(feature = "bench"))]
#[allow(dead_code)]
mod profile;
pub mod quant;
pub mod reconstruct;
pub mod scale;
pub mod setup;
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
pub mod tables;
pub mod tile;

pub use color::PipelineSettings;
pub use container::{Clip, ClipMetadata, FrameMetadata, MetaValue};
pub use decoder::{
    Coefficients, DecodeOptions, Frame, PlaneSizes, decode_coefficients,
    decode_coefficients_scaled, decode_frame, decode_frame_scaled, decode_frame_with,
    decode_picture, decode_picture_scaled, decode_picture_with,
};
pub use error::{Error, Result};
pub use header::{FrameHeader, Mode};
pub use reconstruct::{
    CameraParams, Desqueeze, Planes, Rgb, RgbPlanes, reconstruct as reconstruct_rgb,
    reconstruct_desqueezed,
};
pub use scale::Scale;
pub use setup::Camera;

/// QuickTime sample description FourCCs of Blackmagic RAW video tracks.
pub const FOURCCS: [&[u8; 4]; 2] = [b"brxq", b"brvn"];
