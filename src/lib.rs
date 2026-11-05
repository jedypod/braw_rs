//! Blackmagic RAW decoder in pure Rust.
//!
//! The format is described in `docs/format.md`.

pub mod error;

pub use error::{Error, Result};

/// QuickTime sample description FourCCs of Blackmagic RAW video tracks.
pub const FOURCCS: [&[u8; 4]; 2] = [b"brxq", b"brvn"];
