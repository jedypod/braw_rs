//! Decoder errors.

use std::fmt;

/// Why a frame or file could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The data ends before the named structure is complete.
    Truncated {
        /// What was being read.
        what: &'static str,
        /// Bytes the structure needs.
        needed: usize,
        /// Bytes that were available.
        available: usize,
    },
    /// The frame sample contains no coded-picture atom.
    NoCodedPicture,
    /// The coded-picture atom does not carry a known tag.
    BadTag([u8; 4]),
    /// The bitstream version is not one this decoder knows.
    UnsupportedVersion(u8),
    /// The header flags select a stream layout this decoder does not know.
    UnsupportedLayout {
        /// Bitstream version.
        version: u8,
        /// Number of coefficient streams per tile.
        streams: u8,
        /// Codec mode.
        mode: u8,
    },
    /// The header selects a built-in quantisation matrix the layout lacks
    /// (the selector byte, luma in the low nibble, chroma in the high).
    UnsupportedQuantMatrix(u8),
    /// The frame geometry is inconsistent (zero or unaligned sizes, too many tiles).
    BadGeometry(&'static str),
    /// A tile's stream offsets do not fit inside the frame.
    TileOutOfBounds {
        /// Index of the tile in the frame (column-major).
        tile: usize,
    },
    /// The file is not a QuickTime container with a Blackmagic RAW video track.
    NotBraw(&'static str),
    /// A processing parameter set is needed but none is known for the camera.
    UnknownCamera(String),
    /// The caller supplied inconsistent data (for instance a plane of the wrong size).
    InvalidArgument(&'static str),
    /// An I/O error while reading a file.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated {
                what,
                needed,
                available,
            } => {
                write!(f, "{what} truncated: need {needed} bytes, have {available}")
            }
            Error::NoCodedPicture => write!(f, "frame sample has no coded-picture atom"),
            Error::BadTag(t) => write!(f, "bad coded-picture tag {:?}", String::from_utf8_lossy(t)),
            Error::UnsupportedVersion(v) => write!(f, "unsupported bitstream version {v}"),
            Error::UnsupportedLayout {
                version,
                streams,
                mode,
            } => {
                write!(
                    f,
                    "unsupported layout: version {version}, {streams} streams, mode {mode}"
                )
            }
            Error::UnsupportedQuantMatrix(s) => {
                write!(f, "unsupported quantisation matrix selector {s:#04x}")
            }
            Error::BadGeometry(s) => write!(f, "bad frame geometry: {s}"),
            Error::TileOutOfBounds { tile } => write!(f, "tile {tile} lies outside the frame"),
            Error::NotBraw(s) => write!(f, "not a Blackmagic RAW file: {s}"),
            Error::UnknownCamera(s) => write!(f, "no processing parameters known for camera {s:?}"),
            Error::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Error::Io(s) => write!(f, "i/o error: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
