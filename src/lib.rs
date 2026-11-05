//! Blackmagic RAW decoder in pure Rust.
//!
//! A `.braw` file is a QuickTime container whose video track holds one
//! intra-coded picture per frame. This crate reads the container
//! ([`container`]).
//!
//! The format is described in `docs/format.md`.

pub mod container;
pub mod error;

pub use container::{Clip, ClipMetadata, FrameMetadata, MetaValue};
pub use error::{Error, Result};

/// QuickTime sample description FourCCs of Blackmagic RAW video tracks.
pub const FOURCCS: [&[u8; 4]; 2] = [b"brxq", b"brvn"];
