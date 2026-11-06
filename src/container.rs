//! QuickTime container reader.
//!
//! A `.braw` file is a QuickTime (ISO base media) file. Every atom starts
//! with a big-endian `size: u32` and a `type: [u8; 4]`; a size of 1 means a
//! 64-bit size follows the type and a size of 0 means the atom runs to the
//! end of its parent (or of the file). The top level holds `wide`, `mdat`
//! (the coded samples) and `moov` (the movie description).
//!
//! Inside `moov`, each `trak` describes one track. The handler type in
//! `trak/mdia/hdlr` tells the tracks apart (`vide`, `soun`, `tmcd`, ...);
//! `trak/mdia/mdhd` gives the track timescale. The sample table in
//! `trak/mdia/minf/stbl` locates every sample in the file:
//!
//! - `stsd` — sample descriptions; the video track's first entry has the
//!   format `brxq`;
//! - `stsz` — sample sizes (one uniform size or a per-sample table);
//! - `stsc` — runs of chunks sharing the same number of samples per chunk;
//! - `stco` / `co64` — file offsets of the chunks (32 or 64 bit);
//! - `stts` — runs of samples sharing the same duration.
//!
//! Clip-level metadata lives in `moov/meta` (or `moov/udta/meta`) as a
//! `keys` atom listing key names and an `ilst` atom whose items are named by
//! the 1-based key index and hold a typed `data` atom.
//!
//! Each video sample starts with a `bmdf` atom carrying per-frame metadata
//! as a list of small child atoms (white balance, ISO, shutter, lens data,
//! ...), followed by the coded picture.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::header::Mode;
use crate::reconstruct::Rect;
use crate::scale::Scale;

// ---------------------------------------------------------------------------
// Byte helpers
// ---------------------------------------------------------------------------

fn slice<'a>(d: &'a [u8], off: usize, n: usize, what: &'static str) -> Result<&'a [u8]> {
    match off.checked_add(n) {
        Some(end) if end <= d.len() => Ok(&d[off..end]),
        _ => Err(Error::Truncated {
            what,
            needed: off.saturating_add(n),
            available: d.len(),
        }),
    }
}

fn be_u32(d: &[u8], off: usize, what: &'static str) -> Result<u32> {
    let s = slice(d, off, 4, what)?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn be_u64(d: &[u8], off: usize, what: &'static str) -> Result<u64> {
    let s = slice(d, off, 8, what)?;
    let mut b = [0u8; 8];
    b.copy_from_slice(s);
    Ok(u64::from_be_bytes(b))
}

fn fourcc(d: &[u8], off: usize, what: &'static str) -> Result<[u8; 4]> {
    let s = slice(d, off, 4, what)?;
    Ok([s[0], s[1], s[2], s[3]])
}

/// One atom inside an in-memory buffer.
struct Atom<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
}

/// Splits `data` into its sequence of child atoms. Fewer than 8 trailing
/// bytes (for instance a 32-bit zero terminator) are ignored.
fn children(data: &[u8]) -> Result<Vec<Atom<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while data.len() - pos >= 8 {
        let size32 = be_u32(data, pos, "atom header")?;
        let kind = fourcc(data, pos + 4, "atom header")?;
        let remaining = data.len() - pos;
        let (header, size) = match size32 {
            0 => (8, remaining),
            1 => {
                let large = be_u64(data, pos + 8, "atom largesize")?;
                let size = usize::try_from(large).map_err(|_| Error::Truncated {
                    what: "atom",
                    needed: usize::MAX,
                    available: remaining,
                })?;
                (16, size)
            }
            s => (8, s as usize),
        };
        if size < header {
            return Err(Error::NotBraw("atom size smaller than its header"));
        }
        if size > remaining {
            return Err(Error::Truncated {
                what: "atom",
                needed: size,
                available: remaining,
            });
        }
        out.push(Atom {
            kind,
            payload: &data[pos + header..pos + size],
        });
        pos += size;
    }
    Ok(out)
}

/// Payload of the first child of `data` with type `kind`.
fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    Ok(children(data)?
        .into_iter()
        .find(|a| &a.kind == kind)
        .map(|a| a.payload))
}

/// Children of a `meta` atom: either directly after the header (QuickTime
/// style) or after a 4-byte version/flags field (ISO / iTunes style).
fn meta_children(payload: &[u8]) -> Result<Vec<Atom<'_>>> {
    let direct = payload.len() >= 8 && matches!(&payload[4..8], b"hdlr" | b"keys");
    if direct {
        children(payload)
    } else if payload.len() >= 4 {
        children(&payload[4..])
    } else {
        Ok(Vec::new())
    }
}

/// Bytes up to the first NUL, decoded as UTF-8 (lossily).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

// ---------------------------------------------------------------------------
// Clip metadata
// ---------------------------------------------------------------------------

/// A typed clip-level metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    /// UTF-8 text.
    Str(String),
    /// Signed integer.
    Int(i64),
    /// Unsigned integer.
    UInt(u64),
    /// Single-precision float.
    F32(f32),
    /// Double-precision float.
    F64(f64),
    /// Two single-precision floats (a point or a size).
    Point([f32; 2]),
    /// Any other value, as raw bytes.
    Bytes(Vec<u8>),
}

impl MetaValue {
    /// Decodes the value bytes of a `data` atom with the given well-known type.
    fn decode(kind: u32, v: &[u8]) -> MetaValue {
        let f32_at = |o: usize| f32::from_be_bytes([v[o], v[o + 1], v[o + 2], v[o + 3]]);
        match (kind, v.len()) {
            (1, _) => {
                let s = String::from_utf8_lossy(v);
                MetaValue::Str(s.trim_end_matches('\0').to_owned())
            }
            (21, 1) => MetaValue::Int(i64::from(v[0] as i8)),
            (21, 2) => MetaValue::Int(i64::from(i16::from_be_bytes([v[0], v[1]]))),
            (21, 4) | (67, 4) => {
                MetaValue::Int(i64::from(i32::from_be_bytes([v[0], v[1], v[2], v[3]])))
            }
            (21, 8) => {
                let mut b = [0u8; 8];
                b.copy_from_slice(v);
                MetaValue::Int(i64::from_be_bytes(b))
            }
            (22, 1) => MetaValue::UInt(u64::from(v[0])),
            (22, 2) | (76, 2) => MetaValue::UInt(u64::from(u16::from_be_bytes([v[0], v[1]]))),
            (22, 4) | (77, 4) => {
                MetaValue::UInt(u64::from(u32::from_be_bytes([v[0], v[1], v[2], v[3]])))
            }
            (22, 8) => {
                let mut b = [0u8; 8];
                b.copy_from_slice(v);
                MetaValue::UInt(u64::from_be_bytes(b))
            }
            (23, 4) => MetaValue::F32(f32_at(0)),
            (24, 8) => {
                let mut b = [0u8; 8];
                b.copy_from_slice(v);
                MetaValue::F64(f64::from_be_bytes(b))
            }
            (71, 8) => MetaValue::Point([f32_at(0), f32_at(4)]),
            _ => MetaValue::Bytes(v.to_vec()),
        }
    }
}

/// Tone curve parameters stored in the clip metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneCurve {
    /// Contrast.
    pub contrast: f32,
    /// Saturation.
    pub saturation: f32,
    /// Midpoint (middle grey).
    pub midpoint: f32,
    /// Highlight roll-off.
    pub highlights: f32,
    /// Shadow roll-off.
    pub shadows: f32,
    /// Whether video black level is used.
    pub video_black_level: bool,
}

/// A 3D lookup table embedded in the clip metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3d {
    /// Number of points along each axis.
    pub size: u32,
    /// Title of the table (may be empty).
    pub title: String,
    /// `size³ × 3` RGB values, red varying fastest.
    pub data: Vec<f32>,
}

/// Clip-level metadata: the `keys`/`ilst` entries of the movie, in file order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClipMetadata {
    /// `(key, value)` pairs in file order.
    pub entries: Vec<(String, MetaValue)>,
}

impl ClipMetadata {
    /// Parses the payload of a `meta` atom.
    fn parse_meta(payload: &[u8]) -> Result<ClipMetadata> {
        let atoms = meta_children(payload)?;
        let Some(keys) = atoms.iter().find(|a| &a.kind == b"keys") else {
            return Ok(ClipMetadata::default());
        };
        let names = parse_keys(keys.payload)?;
        let mut entries = Vec::new();
        if let Some(ilst) = atoms.iter().find(|a| &a.kind == b"ilst") {
            for item in children(ilst.payload)? {
                let index = u32::from_be_bytes(item.kind) as usize;
                if index == 0 || index > names.len() {
                    continue;
                }
                let Some(data) = child(item.payload, b"data")? else {
                    continue;
                };
                let kind = be_u32(data, 0, "metadata data atom")? & 0x00FF_FFFF;
                let value = slice(data, 8, data.len().saturating_sub(8), "metadata data atom")?;
                entries.push((names[index - 1].clone(), MetaValue::decode(kind, value)));
            }
        }
        Ok(ClipMetadata { entries })
    }

    /// The value of `key`, if present.
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The string value of `key`.
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The floating-point value of `key` (`F32`, or `F64` narrowed).
    pub fn f32(&self, key: &str) -> Option<f32> {
        match *self.get(key)? {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    /// The integer value of `key` (`Int` or `UInt`) if it fits in a `u32`.
    pub fn u32(&self, key: &str) -> Option<u32> {
        match *self.get(key)? {
            MetaValue::Int(v) => u32::try_from(v).ok(),
            MetaValue::UInt(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    /// The two-float value of `key`.
    pub fn point(&self, key: &str) -> Option<[f32; 2]> {
        match *self.get(key)? {
            MetaValue::Point(p) => Some(p),
            _ => None,
        }
    }

    /// Camera model (`camera_type`).
    pub fn camera_type(&self) -> Option<&str> {
        self.str("camera_type")
    }

    /// Camera manufacturer (`manufacturer`).
    pub fn manufacturer(&self) -> Option<&str> {
        self.str("manufacturer")
    }

    /// Camera firmware version (`firmware_version`).
    pub fn firmware_version(&self) -> Option<&str> {
        self.str("firmware_version")
    }

    /// Unique camera identifier (`camera_id`).
    pub fn camera_id(&self) -> Option<&str> {
        self.str("camera_id")
    }

    /// Clip name (`clip_number`).
    pub fn clip_number(&self) -> Option<&str> {
        self.str("clip_number")
    }

    /// Top-left corner of the recorded area on the sensor, in pixels (`crop_origin`).
    pub fn crop_origin(&self) -> Option<[f32; 2]> {
        self.point("crop_origin")
    }

    /// Width and height of the recorded area, in pixels (`crop_size`).
    pub fn crop_size(&self) -> Option<[f32; 2]> {
        self.point("crop_size")
    }

    /// The recorded area as a rectangle of a picture of codec mode `mode`
    /// decoded at `scale`, ready for [`crate::reconstruct::reconstruct`]:
    /// [`ClipMetadata::crop_origin`] (zero when absent) and
    /// [`ClipMetadata::crop_size`] through [`Scale::apply`]. `None` when the
    /// clip has no `crop_size`; [`crate::Frame::rect`] is then the whole
    /// picture.
    pub fn crop_rect(&self, mode: Mode, scale: Scale) -> Option<Rect> {
        let at = |v: f32| scale.apply(mode, v as u32) as usize;
        let [w, h] = self.crop_size()?;
        let [x, y] = self.crop_origin().unwrap_or([0.0; 2]);
        Some(Rect {
            x: at(x),
            y: at(y),
            width: at(w),
            height: at(h),
        })
    }

    /// Anamorphic squeeze the clip was recorded with (`anamorphic`, e.g. `"2x"`),
    /// when `anamorphic_enable` is set. See [`crate::reconstruct::Desqueeze`].
    pub fn anamorphic(&self) -> Option<&str> {
        match self.u32("anamorphic_enable") {
            Some(0) => None,
            _ => self.str("anamorphic").filter(|s| !s.is_empty()),
        }
    }

    /// Display gamma name (`viewing_gamma`).
    pub fn viewing_gamma(&self) -> Option<&str> {
        self.str("viewing_gamma")
    }

    /// Display gamut name (`viewing_gamut`).
    pub fn viewing_gamut(&self) -> Option<&str> {
        self.str("viewing_gamut")
    }

    /// Colour science generation (`viewing_bmdgen`).
    pub fn viewing_bmdgen(&self) -> Option<u32> {
        self.u32("viewing_bmdgen")
    }

    /// Compression setting, such as `"3:1"` or `"Q1"` (`braw_compression_ratio`).
    pub fn braw_compression_ratio(&self) -> Option<&str> {
        self.str("braw_compression_ratio")
    }

    /// Analog gain (`analog_gain`).
    pub fn analog_gain(&self) -> Option<f32> {
        self.f32("analog_gain")
    }

    /// Recording date, `YYYY:MM:DD` (`date_recorded`).
    pub fn date_recorded(&self) -> Option<&str> {
        self.str("date_recorded")
    }

    /// Lens description (`lens_type`).
    pub fn lens_type(&self) -> Option<&str> {
        self.str("lens_type")
    }

    /// Tone curve parameters (`tone_curve_*`), if all five values are present.
    pub fn tone_curve(&self) -> Option<ToneCurve> {
        Some(ToneCurve {
            contrast: self.f32("tone_curve_contrast")?,
            saturation: self.f32("tone_curve_saturation")?,
            midpoint: self.f32("tone_curve_midpoint")?,
            highlights: self.f32("tone_curve_highlights")?,
            shadows: self.f32("tone_curve_shadows")?,
            video_black_level: self
                .u32("tone_curve_video_black_level")
                .is_some_and(|v| v != 0),
        })
    }

    /// The embedded 3D LUT, when `post_3dlut_mode` is `"Embedded"` and
    /// `post_3dlut_embedded_data` holds `size³ × 3` little-endian floats.
    pub fn post_3dlut(&self) -> Option<Lut3d> {
        if self.str("post_3dlut_mode")? != "Embedded" {
            return None;
        }
        let size = self.u32("post_3dlut_embedded_size")?;
        let MetaValue::Bytes(bytes) = self.get("post_3dlut_embedded_data")? else {
            return None;
        };
        let n = (size as usize).checked_pow(3)?.checked_mul(3)?;
        if size == 0 || bytes.len() != n.checked_mul(4)? {
            return None;
        }
        let data = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let title = self
            .str("post_3dlut_embedded_title")
            .or_else(|| self.str("post_3dlut_embedded_name"))
            .unwrap_or("")
            .to_owned();
        Some(Lut3d { size, title, data })
    }
}

/// Parses a `keys` payload into the list of key names.
fn parse_keys(d: &[u8]) -> Result<Vec<String>> {
    let count = be_u32(d, 4, "metadata keys")?;
    let mut names = Vec::new();
    let mut pos = 8usize;
    for _ in 0..count {
        let size = be_u32(d, pos, "metadata key")? as usize;
        if size < 8 {
            return Err(Error::NotBraw("metadata key entry smaller than its header"));
        }
        let entry = slice(d, pos, size, "metadata key")?;
        names.push(String::from_utf8_lossy(&entry[8..]).into_owned());
        pos += size;
    }
    Ok(names)
}

// ---------------------------------------------------------------------------
// Frame metadata
// ---------------------------------------------------------------------------

/// Per-frame metadata from the `bmdf` atom at the start of a video sample.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameMetadata {
    /// `(tag, payload)` pairs of the `bmdf` child atoms, in sample order.
    pub entries: Vec<([u8; 4], Vec<u8>)>,
}

impl FrameMetadata {
    /// Parses the `bmdf` atom at the start of `sample` (a whole sample or at
    /// least its `bmdf` prefix). Returns `None` when the sample does not
    /// start with a `bmdf` atom.
    pub fn parse(sample: &[u8]) -> Result<Option<FrameMetadata>> {
        if sample.len() < 8 || &sample[4..8] != b"bmdf" {
            return Ok(None);
        }
        let size = be_u32(sample, 0, "bmdf atom")? as usize;
        if size < 8 {
            return Err(Error::NotBraw("bmdf atom size smaller than its header"));
        }
        let atom = slice(sample, 0, size, "bmdf atom")?;
        let entries = children(&atom[8..])?
            .into_iter()
            .map(|a| (a.kind, a.payload.to_vec()))
            .collect();
        Ok(Some(FrameMetadata { entries }))
    }

    /// Payload of the first child atom with tag `tag`.
    pub fn raw(&self, tag: &[u8; 4]) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|(t, _)| t == tag)
            .map(|(_, p)| p.as_slice())
    }

    fn u16_of(&self, tag: &[u8; 4]) -> Option<u16> {
        let p = self.raw(tag)?;
        Some(u16::from_be_bytes([*p.first()?, *p.get(1)?]))
    }

    fn u32_of(&self, tag: &[u8; 4]) -> Option<u32> {
        let p = self.raw(tag)?.get(..4)?;
        Some(u32::from_be_bytes([p[0], p[1], p[2], p[3]]))
    }

    fn f32_of(&self, tag: &[u8; 4]) -> Option<f32> {
        self.u32_of(tag).map(f32::from_bits)
    }

    fn string_of(&self, tag: &[u8; 4]) -> Option<String> {
        self.raw(tag).map(c_string)
    }

    /// White balance in kelvin (`wkel`).
    pub fn white_balance_kelvin(&self) -> Option<u32> {
        self.u32_of(b"wkel")
    }

    /// White balance tint (`wtin`).
    pub fn white_balance_tint(&self) -> Option<i16> {
        self.u16_of(b"wtin").map(|v| v as i16)
    }

    /// Exposure index / ISO (`isoe`).
    pub fn iso(&self) -> Option<u32> {
        match self.raw(b"isoe") {
            Some(p) if p.len() >= 4 => Some(u32::from_be_bytes([p[0], p[1], p[2], p[3]])),
            _ => self.u16_of(b"isoe").map(u32::from),
        }
    }

    /// Exposure value (`expo`).
    pub fn exposure(&self) -> Option<f32> {
        self.f32_of(b"expo")
    }

    /// Shutter angle or speed as text, for instance `"180°"` (`shtv`).
    pub fn shutter(&self) -> Option<String> {
        self.string_of(b"shtv")
    }

    /// Aperture as text, for instance `"f1.7"` (`aptr`).
    pub fn aperture(&self) -> Option<String> {
        self.string_of(b"aptr")
    }

    /// Focal length as text, for instance `"18mm"` (`fcln`).
    pub fn focal_length(&self) -> Option<String> {
        self.string_of(b"fcln")
    }

    /// Focus distance as text (`dsnc`).
    pub fn focus_distance(&self) -> Option<String> {
        self.string_of(b"dsnc")
    }

    /// Neutral density filter strength (`innd`).
    pub fn nd_filter(&self) -> Option<f32> {
        self.f32_of(b"innd")
    }

    /// Analog gain of the frame (`agpf`), which selects the sensor's
    /// companding curve; clips whose gain does not change carry it in the
    /// clip metadata as well ([`ClipMetadata::analog_gain`]).
    pub fn analog_gain(&self) -> Option<f32> {
        self.f32_of(b"agpf")
    }
}

// ---------------------------------------------------------------------------
// Tracks and sample tables
// ---------------------------------------------------------------------------

/// Readable and seekable byte source.
trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

/// The sample table of the selected video track.
struct SampleTable {
    timescale: u32,
    samples: Vec<(u64, usize)>,
    durations: Vec<u32>,
}

/// Handler type and first sample-description format of a track.
fn track_kind(trak: &[u8]) -> Result<Option<([u8; 4], [u8; 4])>> {
    let Some(mdia) = child(trak, b"mdia")? else {
        return Ok(None);
    };
    let Some(hdlr) = child(mdia, b"hdlr")? else {
        return Ok(None);
    };
    let handler = fourcc(hdlr, 8, "hdlr atom")?;
    if &handler != b"vide" {
        return Ok(Some((handler, [0; 4])));
    }
    let stbl = stbl_of(mdia)?;
    let stsd = child(stbl, b"stsd")?.ok_or(Error::NotBraw("video track has no stsd"))?;
    if be_u32(stsd, 4, "stsd atom")? == 0 {
        return Err(Error::NotBraw("video track has no sample description"));
    }
    Ok(Some((handler, fourcc(stsd, 12, "stsd atom")?)))
}

/// The calibration variant of a video track: the `ctrn` child of its
/// first sample description, after the 78 bytes of the visual sample
/// entry; 1 when there is none.
fn calibration_variant(trak: &[u8]) -> Result<u32> {
    let Some(mdia) = child(trak, b"mdia")? else {
        return Ok(1);
    };
    let stsd = child(stbl_of(mdia)?, b"stsd")?.ok_or(Error::NotBraw("video track has no stsd"))?;
    let size = be_u32(stsd, 8, "sample description")? as usize;
    let Some(entry) = stsd.get(8..8usize.saturating_add(size)) else {
        return Ok(1);
    };
    let Some(extensions) = entry.get(86..) else {
        return Ok(1);
    };
    match child(extensions, b"ctrn")? {
        Some(ctrn) => be_u32(ctrn, 0, "ctrn atom"),
        None => Ok(1),
    }
}

fn stbl_of(mdia: &[u8]) -> Result<&[u8]> {
    let minf = child(mdia, b"minf")?.ok_or(Error::NotBraw("track has no minf"))?;
    child(minf, b"stbl")?.ok_or(Error::NotBraw("track has no stbl"))
}

/// Builds the sample table of a video `trak`.
fn sample_table(trak: &[u8], file_len: u64) -> Result<SampleTable> {
    let mdia = child(trak, b"mdia")?.ok_or(Error::NotBraw("track has no mdia"))?;
    let timescale = match child(mdia, b"mdhd")? {
        Some(mdhd) if mdhd.first() == Some(&1) => be_u32(mdhd, 20, "mdhd atom")?,
        Some(mdhd) => be_u32(mdhd, 12, "mdhd atom")?,
        None => 0,
    };
    let stbl = stbl_of(mdia)?;
    let atoms = children(stbl)?;
    let find = |k: &[u8; 4]| atoms.iter().find(|a| &a.kind == k).map(|a| a.payload);

    // Sample sizes.
    let stsz = find(b"stsz").ok_or(Error::NotBraw("video track has no stsz"))?;
    let uniform = be_u32(stsz, 4, "stsz atom")? as usize;
    let count = be_u32(stsz, 8, "stsz atom")? as usize;
    let sizes: Option<&[u8]> = if uniform == 0 {
        Some(slice(stsz, 12, count.saturating_mul(4), "stsz table")?)
    } else {
        if count as u64 > file_len / uniform as u64 {
            return Err(Error::NotBraw("sample sizes exceed the file length"));
        }
        None
    };
    let size_of = |i: usize| match sizes {
        Some(t) => {
            u32::from_be_bytes([t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]]) as usize
        }
        None => uniform,
    };

    // Chunk offsets.
    let chunks: Vec<u64> = if let Some(stco) = find(b"stco") {
        let n = be_u32(stco, 4, "stco atom")? as usize;
        let t = slice(stco, 8, n.saturating_mul(4), "stco table")?;
        t.chunks_exact(4)
            .map(|c| u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]])))
            .collect()
    } else if let Some(co64) = find(b"co64") {
        let n = be_u32(co64, 4, "co64 atom")? as usize;
        let t = slice(co64, 8, n.saturating_mul(8), "co64 table")?;
        t.chunks_exact(8)
            .map(|c| u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    } else {
        return Err(Error::NotBraw("video track has no chunk offsets"));
    };

    // Sample-to-chunk runs: (first_chunk, samples_per_chunk).
    let stsc = find(b"stsc").ok_or(Error::NotBraw("video track has no stsc"))?;
    let n = be_u32(stsc, 4, "stsc atom")? as usize;
    let t = slice(stsc, 8, n.saturating_mul(12), "stsc table")?;
    let runs: Vec<(u64, usize)> = t
        .chunks_exact(12)
        .map(|c| {
            (
                u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]])),
                u32::from_be_bytes([c[4], c[5], c[6], c[7]]) as usize,
            )
        })
        .collect();

    let mut samples = Vec::with_capacity(count.min(chunks.len().saturating_mul(16)));
    let mut run = 0usize;
    'chunks: for (ci, &chunk_offset) in chunks.iter().enumerate() {
        let chunk_number = ci as u64 + 1;
        while run + 1 < runs.len() && runs[run + 1].0 <= chunk_number {
            run += 1;
        }
        let per_chunk = runs.get(run).map_or(0, |r| r.1);
        let mut offset = chunk_offset;
        for _ in 0..per_chunk {
            if samples.len() >= count {
                break 'chunks;
            }
            let size = size_of(samples.len());
            samples.push((offset, size));
            offset = offset.saturating_add(size as u64);
        }
    }
    if samples.len() < count {
        return Err(Error::NotBraw(
            "sample table has fewer chunk slots than samples",
        ));
    }

    // Sample durations.
    let mut durations = Vec::new();
    if let Some(stts) = find(b"stts") {
        let n = be_u32(stts, 4, "stts atom")? as usize;
        let t = slice(stts, 8, n.saturating_mul(8), "stts table")?;
        'runs: for c in t.chunks_exact(8) {
            let run_len = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
            let delta = u32::from_be_bytes([c[4], c[5], c[6], c[7]]);
            for _ in 0..run_len {
                if durations.len() >= count {
                    break 'runs;
                }
                durations.push(delta);
            }
        }
    }

    Ok(SampleTable {
        timescale,
        samples,
        durations,
    })
}

// ---------------------------------------------------------------------------
// Clip
// ---------------------------------------------------------------------------

/// Read the sample at `location`, an `(offset, size)` pair from
/// [`Clip::sample_location`], from any reader of the clip's bytes. With one
/// reader per thread this reads frames in parallel (see
/// [`Clip::read_frame`]). A sample that runs past the end of the data is
/// [`Error::Truncated`], checked before anything is allocated.
pub fn read_sample<R: Read + Seek + ?Sized>(
    reader: &mut R,
    location: (u64, usize),
) -> Result<Vec<u8>> {
    let (offset, size) = location;
    let available = reader.seek(SeekFrom::End(0))?.saturating_sub(offset);
    if size as u64 > available {
        return Err(Error::Truncated {
            what: "frame sample",
            needed: size,
            available: usize::try_from(available).unwrap_or(usize::MAX),
        });
    }
    reader.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; size];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

/// An open `.braw` clip: the video track's sample table, the clip metadata
/// and the byte source the samples are read from.
pub struct Clip {
    reader: Box<dyn ReadSeek>,
    path: Option<PathBuf>,
    len: u64,
    fourcc: [u8; 4],
    variant: u32,
    table: SampleTable,
    metadata: ClipMetadata,
}

impl fmt::Debug for Clip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Clip")
            .field("len", &self.len)
            .field("fourcc", &String::from_utf8_lossy(&self.fourcc))
            .field("frames", &self.table.samples.len())
            .field("timescale", &self.table.timescale)
            .field("metadata_entries", &self.metadata.entries.len())
            .finish_non_exhaustive()
    }
}

impl Clip {
    /// Opens the clip at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Clip> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let mut clip = Clip::from_reader(BufReader::new(file))?;
        clip.path = Some(path.to_path_buf());
        Ok(clip)
    }

    /// The path the clip was opened from, if it was opened with
    /// [`Clip::open`] (not from a reader).
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Reads the clip structure from any seekable byte source.
    pub fn from_reader<R: Read + Seek + 'static>(r: R) -> Result<Clip> {
        let mut reader: Box<dyn ReadSeek> = Box::new(r);
        let len = reader.seek(SeekFrom::End(0))?;

        // Find the top-level moov atom.
        let mut pos = 0u64;
        let mut moov = None;
        while len.saturating_sub(pos) >= 8 {
            reader.seek(SeekFrom::Start(pos))?;
            let mut h = [0u8; 16];
            reader.read_exact(&mut h[..8])?;
            let size32 = u32::from_be_bytes([h[0], h[1], h[2], h[3]]);
            let (header, size) = match size32 {
                0 => (8, len - pos),
                1 => {
                    if len - pos < 16 {
                        return Err(Error::Truncated {
                            what: "atom largesize",
                            needed: 16,
                            available: (len - pos) as usize,
                        });
                    }
                    reader.read_exact(&mut h[8..16])?;
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&h[8..16]);
                    (16, u64::from_be_bytes(b))
                }
                s => (8, u64::from(s)),
            };
            if size < header {
                return Err(Error::NotBraw(
                    "top-level atom size smaller than its header",
                ));
            }
            if &h[4..8] == b"moov" {
                let available = len - pos;
                if size > available {
                    return Err(Error::Truncated {
                        what: "moov atom",
                        needed: usize::try_from(size).unwrap_or(usize::MAX),
                        available: usize::try_from(available).unwrap_or(usize::MAX),
                    });
                }
                moov = Some((pos + header, size - header));
                break;
            }
            pos = pos.saturating_add(size);
        }
        let (moov_pos, moov_len) = moov.ok_or(Error::NotBraw("no moov atom"))?;
        let moov_len =
            usize::try_from(moov_len).map_err(|_| Error::NotBraw("moov atom too large"))?;
        reader.seek(SeekFrom::Start(moov_pos))?;
        let mut moov = vec![0u8; moov_len];
        reader.read_exact(&mut moov)?;

        let atoms = children(&moov)?;

        // Select the video track.
        let mut videos = Vec::new();
        for trak in atoms.iter().filter(|a| &a.kind == b"trak") {
            if let Some((handler, format)) = track_kind(trak.payload)? {
                if &handler == b"vide" {
                    videos.push((format, trak.payload));
                }
            }
        }
        let (fourcc, trak) = match videos.iter().find(|(f, _)| crate::FOURCCS.contains(&f)) {
            Some(&v) => v,
            None if videos.len() == 1 => videos[0],
            None if videos.is_empty() => return Err(Error::NotBraw("no video track")),
            None => return Err(Error::NotBraw("no brxq video track")),
        };
        let table = sample_table(trak, len)?;
        let variant = calibration_variant(trak)?;

        // Clip metadata: moov/meta, else moov/udta/meta.
        let mut metadata = ClipMetadata::default();
        if let Some(meta) = atoms.iter().find(|a| &a.kind == b"meta") {
            metadata = ClipMetadata::parse_meta(meta.payload)?;
        }
        if metadata.entries.is_empty() {
            if let Some(udta) = atoms.iter().find(|a| &a.kind == b"udta") {
                if let Some(meta) = child(udta.payload, b"meta")? {
                    metadata = ClipMetadata::parse_meta(meta)?;
                }
            }
        }

        Ok(Clip {
            reader,
            path: None,
            len,
            fourcc,
            variant,
            table,
            metadata,
        })
    }

    /// Number of frames (video samples).
    pub fn frame_count(&self) -> usize {
        self.table.samples.len()
    }

    /// Nominal frame rate: the track timescale divided by the first sample
    /// duration, or 0 when either is unknown.
    pub fn frame_rate(&self) -> f64 {
        match self.table.durations.first() {
            Some(&d) if d != 0 && self.table.timescale != 0 => {
                f64::from(self.table.timescale) / f64::from(d)
            }
            _ => 0.0,
        }
    }

    /// Time units per second of the video track (0 when unknown).
    pub fn timescale(&self) -> u32 {
        self.table.timescale
    }

    /// Duration of sample `index` in timescale units, if known.
    pub fn sample_duration(&self, index: usize) -> Option<u32> {
        self.table.durations.get(index).copied()
    }

    /// Sample description format of the video track (normally `brxq`).
    pub fn fourcc(&self) -> [u8; 4] {
        self.fourcc
    }

    /// Which of its camera's calibrations a clip was recorded with (the
    /// `ctrn` atom of the video sample description), 1 when the clip does
    /// not say. Some cameras have several sets of sensor parameters and
    /// colour calibrations under one `camera_type`; this selects one
    /// ([`crate::Camera::from_clip`]).
    pub fn calibration_variant(&self) -> u32 {
        self.variant
    }

    /// Clip-level metadata.
    pub fn metadata(&self) -> &ClipMetadata {
        &self.metadata
    }

    /// File offset and size of sample `index`, for reading it with
    /// [`read_sample`] from another reader of the same file.
    pub fn sample_location(&self, index: usize) -> Option<(u64, usize)> {
        self.table.samples.get(index).copied()
    }

    fn checked_location(&self, index: usize) -> Result<(u64, usize)> {
        let (offset, size) = self
            .sample_location(index)
            .ok_or(Error::InvalidArgument("frame index out of range"))?;
        let available = self.len.saturating_sub(offset);
        if size as u64 > available {
            return Err(Error::Truncated {
                what: "frame sample",
                needed: size,
                available: usize::try_from(available).unwrap_or(usize::MAX),
            });
        }
        Ok((offset, size))
    }

    /// Reads the whole sample of frame `index` (the `bmdf` atom followed by
    /// the coded picture).
    ///
    /// This reads through the clip's own reader and so needs `&mut self`.
    /// To read frames from several threads, take the sample locations from
    /// the `Clip` ([`Clip::sample_location`]) and give each thread its own
    /// reader of the file, reading by position with [`read_sample`]:
    ///
    /// ```no_run
    /// # fn f() -> braw_rs::Result<()> {
    /// use braw_rs::container::read_sample;
    /// let clip = braw_rs::Clip::open("clip.braw")?;
    /// let path = clip.path().unwrap();
    /// let locations: Vec<(u64, usize)> =
    ///     (0..clip.frame_count()).filter_map(|i| clip.sample_location(i)).collect();
    /// std::thread::scope(|s| {
    ///     for t in 0..4 {
    ///         let locations = &locations;
    ///         s.spawn(move || -> braw_rs::Result<()> {
    ///             let mut file = std::fs::File::open(path)?;
    ///             for &location in locations.iter().skip(t).step_by(4) {
    ///                 let frame = braw_rs::decode_frame(&read_sample(&mut file, location)?)?;
    ///                 # let _ = frame;
    ///             }
    ///             Ok(())
    ///         });
    ///     }
    /// });
    /// # Ok(())
    /// # }
    /// ```
    pub fn read_frame(&mut self, index: usize) -> Result<Vec<u8>> {
        let location = self.checked_location(index)?;
        read_sample(&mut self.reader, location)
    }

    /// Reads and parses only the `bmdf` prefix of frame `index`. Returns
    /// `None` when the sample does not start with a `bmdf` atom.
    pub fn frame_metadata(&mut self, index: usize) -> Result<Option<FrameMetadata>> {
        let (offset, size) = self.checked_location(index)?;
        if size < 8 {
            return Ok(None);
        }
        self.reader.seek(SeekFrom::Start(offset))?;
        let mut head = [0u8; 8];
        self.reader.read_exact(&mut head)?;
        if &head[4..8] != b"bmdf" {
            return Ok(None);
        }
        let atom_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        if atom_size < 8 {
            return Err(Error::NotBraw("bmdf atom size smaller than its header"));
        }
        if atom_size > size {
            return Err(Error::Truncated {
                what: "bmdf atom",
                needed: atom_size,
                available: size,
            });
        }
        let mut buf = vec![0u8; atom_size];
        buf[..8].copy_from_slice(&head);
        self.reader.read_exact(&mut buf[8..])?;
        FrameMetadata::parse(&buf)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn atom(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut v = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        v.extend_from_slice(kind);
        v.extend_from_slice(payload);
        v
    }

    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn u32s(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_be_bytes()).collect()
    }

    fn data_item(index: u32, kind: u32, value: &[u8]) -> Vec<u8> {
        let data = atom(b"data", &cat(&[&kind.to_be_bytes(), &[0; 4], value]));
        atom(&index.to_be_bytes(), &data)
    }

    fn sample(kelvin: u32, tint: i16, iso: u16) -> Vec<u8> {
        let mut shtv = b"180\xc2\xb0".to_vec();
        shtv.resize(24, 0);
        let bmdf = atom(
            b"bmdf",
            &cat(&[
                &atom(b"wkel", &kelvin.to_be_bytes()),
                &atom(b"wtin", &tint.to_be_bytes()),
                &atom(b"isoe", &iso.to_be_bytes()),
                &atom(b"expo", &(-1.5f32).to_be_bytes()),
                &atom(b"shtv", &shtv),
                &atom(b"innd", &4.0f32.to_be_bytes()),
                &atom(b"agpf", &1.2599211f32.to_be_bytes()),
            ]),
        );
        cat(&[&bmdf, b"braw", &[0xAB; 20]])
    }

    /// Builds a small clip: `wide`, `mdat` with two samples, `moov`.
    fn build(itunes_meta_in_udta: bool) -> (Vec<u8>, Vec<Vec<u8>>) {
        build_with(itunes_meta_in_udta, None)
    }

    /// [`build`] with a `ctrn` atom in the sample description when given.
    fn build_with(itunes_meta_in_udta: bool, ctrn: Option<u32>) -> (Vec<u8>, Vec<Vec<u8>>) {
        let samples = vec![sample(5600, -7, 800), sample(3200, 3, 1600)];
        let wide = atom(b"wide", &[]);
        let mdat = atom(b"mdat", &samples.concat());
        let first = (wide.len() + 8) as u32;

        let entry = match ctrn {
            // the full visual sample entry, then its extensions
            Some(v) => atom(b"brxq", &cat(&[&[0; 78], &atom(b"ctrn", &v.to_be_bytes())])),
            None => atom(b"brxq", &[0; 70]),
        };
        let stsd = atom(b"stsd", &cat(&[&u32s(&[0, 1]), &entry]));
        let stts = atom(b"stts", &u32s(&[0, 1, 2, 1001]));
        let stsc = atom(b"stsc", &u32s(&[0, 1, 1, 2, 1]));
        let stsz = atom(
            b"stsz",
            &u32s(&[0, 0, 2, samples[0].len() as u32, samples[1].len() as u32]),
        );
        let stco = atom(b"stco", &u32s(&[0, 1, first]));
        let stbl = atom(b"stbl", &cat(&[&stsd, &stts, &stsc, &stsz, &stco]));
        let dhlr = atom(b"hdlr", &cat(&[&u32s(&[0]), b"dhlr", b"alis", &[0; 12]]));
        let minf = atom(b"minf", &cat(&[&dhlr, &stbl]));
        let mdhd = atom(b"mdhd", &u32s(&[0, 0, 0, 24000, 2002, 0]));
        let hdlr = atom(b"hdlr", &cat(&[&u32s(&[0]), b"mhlr", b"vide", &[0; 12]]));
        let mdia = atom(b"mdia", &cat(&[&mdhd, &hdlr, &minf]));
        let trak = atom(b"trak", &mdia);

        // A sound track that must be ignored.
        let shdlr = atom(b"hdlr", &cat(&[&u32s(&[0]), b"mhlr", b"soun", &[0; 12]]));
        let strak = atom(b"trak", &atom(b"mdia", &shdlr));

        let names = [
            "camera_type",
            "viewing_bmdgen",
            "crop_size",
            "analog_gain",
            "tone_curve_contrast",
            "tone_curve_saturation",
            "tone_curve_midpoint",
            "tone_curve_highlights",
            "tone_curve_shadows",
            "tone_curve_video_black_level",
            "post_3dlut_mode",
            "post_3dlut_embedded_title",
            "post_3dlut_embedded_size",
            "post_3dlut_embedded_data",
            "braw_codec_bitrate",
        ];
        let mut keys = u32s(&[0, names.len() as u32]);
        for n in names {
            keys.extend(atom(b"mdta", n.as_bytes()));
        }
        let lut: Vec<u8> = (0..24)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let ilst = atom(
            b"ilst",
            &cat(&[
                &data_item(1, 1, b"Test Camera 6K"),
                &data_item(2, 76, &5u16.to_be_bytes()),
                &data_item(
                    3,
                    71,
                    &cat(&[&6048f32.to_be_bytes(), &4032f32.to_be_bytes()]),
                ),
                &data_item(4, 23, &1.25f32.to_be_bytes()),
                &data_item(5, 23, &1.5f32.to_be_bytes()),
                &data_item(6, 23, &1.0f32.to_be_bytes()),
                &data_item(7, 23, &0.4f32.to_be_bytes()),
                &data_item(8, 23, &0.6f32.to_be_bytes()),
                &data_item(9, 23, &1.8f32.to_be_bytes()),
                &data_item(10, 76, &1u16.to_be_bytes()),
                &data_item(11, 1, b"Embedded"),
                &data_item(12, 1, b"Look"),
                &data_item(13, 76, &2u16.to_be_bytes()),
                &data_item(14, 22, &lut),
                &data_item(15, 77, &123_456u32.to_be_bytes()),
                &data_item(99, 1, b"ignored: no such key"),
            ]),
        );
        let mhdlr = atom(b"hdlr", &cat(&[&u32s(&[0, 0]), b"mdta", &[0; 12]]));
        let mvhd = atom(b"mvhd", &[0; 100]);
        let moov = if itunes_meta_in_udta {
            let meta = atom(
                b"meta",
                &cat(&[&u32s(&[0]), &mhdlr, &atom(b"keys", &keys), &ilst]),
            );
            atom(
                b"moov",
                &cat(&[&mvhd, &strak, &trak, &atom(b"udta", &meta)]),
            )
        } else {
            let meta = atom(b"meta", &cat(&[&mhdlr, &atom(b"keys", &keys), &ilst]));
            atom(b"moov", &cat(&[&mvhd, &strak, &trak, &meta]))
        };
        (cat(&[&wide, &mdat, &moov]), samples)
    }

    fn check_clip(file: Vec<u8>, samples: &[Vec<u8>]) {
        let file_copy = file.clone();
        let mut clip = Clip::from_reader(Cursor::new(file)).unwrap();
        assert_eq!(clip.frame_count(), 2);
        assert_eq!(&clip.fourcc(), b"brxq");
        assert_eq!(clip.timescale(), 24000);
        assert_eq!(clip.sample_duration(1), Some(1001));
        assert_eq!(clip.sample_duration(2), None);
        assert!((clip.frame_rate() - 24000.0 / 1001.0).abs() < 1e-9);
        assert_eq!(clip.sample_location(0), Some((16, samples[0].len())));
        assert_eq!(
            clip.sample_location(1),
            Some((16 + samples[0].len() as u64, samples[1].len()))
        );
        assert_eq!(clip.sample_location(2), None);

        let m = clip.metadata();
        assert_eq!(m.entries.len(), 15);
        assert_eq!(m.camera_type(), Some("Test Camera 6K"));
        assert_eq!(m.str("camera_type"), Some("Test Camera 6K"));
        assert_eq!(m.get("viewing_bmdgen"), Some(&MetaValue::UInt(5)));
        assert_eq!(m.viewing_bmdgen(), Some(5));
        assert_eq!(m.crop_size(), Some([6048.0, 4032.0]));
        assert_eq!(m.point("crop_size"), Some([6048.0, 4032.0]));
        assert_eq!(m.analog_gain(), Some(1.25));
        assert_eq!(m.f32("analog_gain"), Some(1.25));
        assert_eq!(m.u32("braw_codec_bitrate"), Some(123_456));
        assert_eq!(m.crop_origin(), None);
        // no origin: the crop starts at zero; sizes follow the scale
        let full = Rect {
            x: 0,
            y: 0,
            width: 6048,
            height: 4032,
        };
        assert_eq!(m.crop_rect(Mode::Banded, Scale::Full), Some(full));
        assert_eq!(
            m.crop_rect(Mode::Large, Scale::Half),
            Some(Rect {
                width: 4032,
                height: 2688,
                ..full
            })
        );
        assert_eq!(
            ClipMetadata::default().crop_rect(Mode::Banded, Scale::Full),
            None
        );
        assert_eq!(m.manufacturer(), None);
        assert_eq!(m.str("viewing_bmdgen"), None);
        assert_eq!(
            m.tone_curve(),
            Some(ToneCurve {
                contrast: 1.5,
                saturation: 1.0,
                midpoint: 0.4,
                highlights: 0.6,
                shadows: 1.8,
                video_black_level: true,
            })
        );
        let lut = m.post_3dlut().unwrap();
        assert_eq!(lut.size, 2);
        assert_eq!(lut.title, "Look");
        assert_eq!(lut.data.len(), 24);
        assert_eq!(lut.data[3], 1.5);

        let f0 = clip.read_frame(0).unwrap();
        assert_eq!(f0, samples[0]);
        let f1 = clip.read_frame(1).unwrap();
        assert_eq!(f1, samples[1]);
        assert!(clip.read_frame(2).is_err());
        // positional reads through a second reader equal read_frame
        let mut second = Cursor::new(file_copy);
        for (i, sample) in samples.iter().enumerate() {
            let location = clip.sample_location(i).unwrap();
            assert_eq!(&read_sample(&mut second, location).unwrap(), sample);
        }
        assert!(read_sample(&mut second, (16, usize::MAX >> 8)).is_err());
        assert_eq!(clip.path(), None);

        let fm = clip.frame_metadata(0).unwrap().unwrap();
        assert_eq!(fm, FrameMetadata::parse(&f0).unwrap().unwrap());
        assert_eq!(fm.white_balance_kelvin(), Some(5600));
        assert_eq!(fm.white_balance_tint(), Some(-7));
        assert_eq!(fm.iso(), Some(800));
        assert_eq!(fm.exposure(), Some(-1.5));
        assert_eq!(fm.shutter().as_deref(), Some("180°"));
        assert_eq!(fm.nd_filter(), Some(4.0));
        assert_eq!(fm.aperture(), None);
        assert_eq!(fm.focal_length(), None);
        assert_eq!(fm.focus_distance(), None);
        assert_eq!(fm.raw(b"wkel"), Some(&5600u32.to_be_bytes()[..]));
        let fm1 = clip.frame_metadata(1).unwrap().unwrap();
        assert_eq!(fm1.white_balance_kelvin(), Some(3200));
        assert_eq!(fm1.iso(), Some(1600));
    }

    #[test]
    fn synthetic_clip() {
        let (file, samples) = build(false);
        check_clip(file, &samples);
    }

    #[test]
    fn synthetic_clip_versioned_meta_in_udta() {
        let (file, samples) = build(true);
        check_clip(file, &samples);
    }

    #[test]
    fn frame_metadata_absent() {
        assert_eq!(
            FrameMetadata::parse(b"\0\0\0\x10brawxxxxxxxx").unwrap(),
            None
        );
        assert_eq!(FrameMetadata::parse(b"bm").unwrap(), None);
        assert!(FrameMetadata::parse(b"\0\0\0\x40bmdf\0\0").is_err());
    }

    #[test]
    fn meta_value_types() {
        assert_eq!(MetaValue::decode(21, &[0xFF, 0xFE]), MetaValue::Int(-2));
        assert_eq!(
            MetaValue::decode(67, &(-5i32).to_be_bytes()),
            MetaValue::Int(-5)
        );
        assert_eq!(
            MetaValue::decode(22, &[1, 0, 0, 0, 0, 0, 0, 0]),
            MetaValue::UInt(1 << 56)
        );
        assert_eq!(
            MetaValue::decode(24, &2.5f64.to_be_bytes()),
            MetaValue::F64(2.5)
        );
        assert_eq!(
            MetaValue::decode(23, &[1, 2, 3]),
            MetaValue::Bytes(vec![1, 2, 3])
        );
        assert_eq!(MetaValue::decode(99, &[7]), MetaValue::Bytes(vec![7]));
    }

    #[test]
    fn malformed_input_does_not_panic() {
        let (file, _) = build(false);
        for len in 0..file.len() {
            let _ = Clip::from_reader(Cursor::new(file[..len].to_vec()));
        }
        // Corrupt single bytes inside moov.
        let moov_start = file.len() - 600;
        for i in moov_start..file.len() {
            let mut f = file.clone();
            f[i] ^= 0xFF;
            if let Ok(mut clip) = Clip::from_reader(Cursor::new(f)) {
                for i in 0..clip.frame_count() {
                    let _ = clip.read_frame(i);
                    let _ = clip.frame_metadata(i);
                }
            }
        }
        assert!(matches!(
            Clip::from_reader(Cursor::new(b"not a quicktime file at all".to_vec())),
            Err(Error::NotBraw(_) | Error::Truncated { .. })
        ));
        assert!(matches!(
            Clip::from_reader(Cursor::new(Vec::new())),
            Err(Error::NotBraw(_))
        ));
    }

    #[test]
    fn calibration_variant_comes_from_the_sample_description() {
        let (file, _) = build(false);
        assert_eq!(
            Clip::from_reader(Cursor::new(file))
                .unwrap()
                .calibration_variant(),
            1
        );
        let (file, _) = build_with(false, Some(2));
        assert_eq!(
            Clip::from_reader(Cursor::new(file))
                .unwrap()
                .calibration_variant(),
            2
        );
    }

    #[test]
    fn frame_analog_gain() {
        let fm = FrameMetadata::parse(&sample(5600, 0, 800))
            .unwrap()
            .unwrap();
        assert_eq!(fm.analog_gain(), Some(1.2599211));
    }
}
