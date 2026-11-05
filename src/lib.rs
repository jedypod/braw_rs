//! Blackmagic RAW decoder in pure Rust.
//!
//! A `.braw` file is a QuickTime container whose video track holds one
//! intra-coded picture per frame. This crate reads the container
//! ([`container`]).
//!
//! The format is described in `docs/format.md`.

pub mod bits;
pub mod codebook;
#[allow(clippy::unreadable_literal)]
pub mod codebook_data;
pub mod container;
pub mod deblock;
pub mod error;
pub mod header;
pub mod idct;
pub mod noise;
pub mod quant;
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
pub mod tables;

pub use container::{Clip, ClipMetadata, FrameMetadata, MetaValue};
pub use error::{Error, Result};
pub use header::{FrameHeader, Mode};

/// QuickTime sample description FourCCs of Blackmagic RAW video tracks.
pub const FOURCCS: [&[u8; 4]; 2] = [b"brxq", b"brvn"];
