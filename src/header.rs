//! Frame sample layout and coded-picture header (`docs/format.md` sections 2-4).

use crate::error::{Error, Result};

/// Length of the fixed coded-picture header in bytes.
pub const HEADER_LEN: usize = 0x1200;

/// Block geometry family of a coded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Stream versions 1-2: one coefficient stream per tile, 16x8 macroblocks.
    Classic,
    /// Four frequency-band streams per tile, 16x8 macroblocks.
    Banded,
    /// 24x12 macroblocks with 12x12 luma and 12x6 chroma blocks.
    Large,
    /// Four-colour sensor layout: header sizes in sensor units, three streams, 16x8 macroblocks.
    FourColor,
}

/// Parsed coded-picture header.
#[derive(Clone, Debug)]
pub struct FrameHeader {
    /// Bitstream version (1..=5).
    pub version: u8,
    /// Quantiser scale index.
    pub qscale: u8,
    /// Flags word at offset 0x12.
    pub flags: u16,
    /// Block geometry family.
    pub mode: Mode,
    /// Coefficient streams per tile.
    pub streams: u8,
    /// Offset-table slots per tile.
    pub slots: u8,
    /// Tile columns.
    pub tile_cols: u8,
    /// Tile rows.
    pub tile_rows: u8,
    /// Width of the coded luma plane in samples.
    pub coded_width: u32,
    /// Height of the coded luma plane in samples.
    pub coded_height: u32,
    /// Height of all tile rows but the last, in luma samples.
    pub tile_height: u32,
    /// Width of each tile column in luma samples.
    pub tile_widths: Vec<u32>,
    /// Stream byte offsets relative to the start of the coded-picture atom,
    /// `tiles * slots` entries, then the end of the atom as a sentinel.
    pub stream_offsets: Vec<u32>,
    /// Deblocking weight pairs `(w1, w2)`, `w1 + 2*w2 == 16`.
    pub deblock_weights: [(u8, u8); 4],
    /// Whether every macroblock carries a deblocking side code.
    pub side_codes: bool,
    /// Luma noise level.
    pub noise_luma: u16,
    /// Chroma noise level.
    pub noise_chroma: u16,
    /// Luma DC step limit (65535 = none).
    pub dc_limit_luma: u16,
    /// Chroma DC step limit (65535 = none).
    pub dc_limit_chroma: u16,
    /// Luma quantisation-matrix selector (modes other than classic).
    pub quant_select_luma: u8,
    /// Chroma quantisation-matrix selector.
    pub quant_select_chroma: u8,
    /// Luma quantisation matrix of the classic mode, row-major 8x8 (all zero = flat).
    pub quant_luma: [i16; 64],
    /// Chroma quantisation matrix of the classic mode, 4 rows of 8 (all zero = flat).
    pub quant_chroma: [i16; 32],
    /// Noise generator seeds.
    pub seed: [u64; 2],
    /// Byte length of the coded-picture atom (header plus streams).
    pub atom_len: usize,
}

impl FrameHeader {
    /// Macroblock width in luma samples.
    pub fn mb_width(&self) -> u32 {
        if self.mode == Mode::Large { 24 } else { 16 }
    }

    /// Macroblock height in luma samples.
    pub fn mb_height(&self) -> u32 {
        if self.mode == Mode::Large { 12 } else { 8 }
    }

    /// Macroblocks per row of the coded picture.
    pub fn mbs_x(&self) -> u32 {
        self.coded_width / self.mb_width()
    }

    /// Macroblock rows of the coded picture.
    pub fn mbs_y(&self) -> u32 {
        self.coded_height / self.mb_height()
    }

    /// Side-code bytes per macroblock.
    pub fn side_bytes(&self) -> usize {
        if self.mode == Mode::Large { 2 } else { 1 }
    }

    /// Height of tile row `row` in luma samples.
    pub fn tile_row_height(&self, row: u32) -> u32 {
        if row + 1 == self.tile_rows as u32 {
            self.coded_height - row * self.tile_height
        } else {
            self.tile_height
        }
    }

    /// Byte range (relative to the coded-picture atom) of stream `stream` of
    /// the tile at `(col, row)`.
    pub fn stream_range(&self, col: u32, row: u32, stream: u32) -> (usize, usize) {
        let rows = self.tile_rows as u32;
        let j = (col * rows * self.slots as u32 + stream * rows + row) as usize;
        (
            self.stream_offsets[j] as usize,
            self.stream_offsets[j + 1] as usize,
        )
    }
}

/// A frame sample split into its per-frame metadata atom and coded picture.
#[derive(Clone, Copy, Debug)]
pub struct FrameSample<'a> {
    /// Payload of the `bmdf` metadata atom (without its size and tag), if present.
    pub metadata: Option<&'a [u8]>,
    /// The coded-picture atom: tag, size and header followed by the streams.
    pub picture: &'a [u8],
}

fn be16(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([b[o], b[o + 1]])
}
fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

/// Locate the coded picture inside one frame sample.
pub fn split_sample(sample: &[u8]) -> Result<FrameSample<'_>> {
    if sample.len() < 8 {
        return Err(Error::Truncated {
            what: "frame sample",
            needed: 8,
            available: sample.len(),
        });
    }
    let mut metadata = None;
    let mut off = 0usize;
    if &sample[4..8] == b"bmdf" {
        let size = be32(sample, 0) as usize;
        if size < 8 || size > sample.len() {
            return Err(Error::Truncated {
                what: "frame metadata atom",
                needed: size,
                available: sample.len(),
            });
        }
        metadata = Some(&sample[8..size]);
        off = size;
    }
    if off + 4 > sample.len() || &sample[off..off + 4] != b"braw" {
        // tolerate other leading atoms: scan the first 4 KiB on 4-byte alignment
        let limit = sample.len().min(0x1000);
        off = (0..limit.saturating_sub(4))
            .step_by(4)
            .find(|&o| &sample[o..o + 4] == b"braw")
            .ok_or(Error::NoCodedPicture)?;
    }
    Ok(FrameSample {
        metadata,
        picture: &sample[off..],
    })
}

/// Parse the coded-picture header at the start of `picture`.
pub fn parse_header(picture: &[u8]) -> Result<FrameHeader> {
    if picture.len() < HEADER_LEN {
        return Err(Error::Truncated {
            what: "coded-picture header",
            needed: HEADER_LEN,
            available: picture.len(),
        });
    }
    if &picture[0..4] != b"braw" {
        return Err(Error::BadTag(picture[0..4].try_into().unwrap()));
    }
    let atom_len = be32(picture, 4) as usize;
    let version = picture[8];
    if !(1..=5).contains(&version) {
        return Err(Error::UnsupportedVersion(version));
    }
    let flags = be16(picture, 0x12);
    let (mode, streams) = if version >= 3 {
        let streams = 4 - (flags >> 8 & 3) as u8;
        let mode = match (flags >> 3) & 3 {
            0 => Mode::Banded,
            1 => Mode::Large,
            2 => Mode::FourColor,
            _ => {
                return Err(Error::UnsupportedLayout {
                    version,
                    streams,
                    mode: 4,
                });
            }
        };
        if mode == Mode::FourColor && streams >= 4 {
            return Err(Error::UnsupportedLayout {
                version,
                streams,
                mode: 3,
            });
        }
        (mode, streams)
    } else {
        if flags & 0x0018 != 0 || flags & 0x0300 != 0 {
            return Err(Error::UnsupportedLayout {
                version,
                streams: 1,
                mode: 0,
            });
        }
        (Mode::Classic, 1)
    };
    let slots = if mode == Mode::Classic { 1 } else { 4 };
    let tile_cols = picture[0x0a];
    let tile_rows = picture[0x0b];
    let mut coded_width = be16(picture, 0x0c) as u32;
    let mut coded_height = be16(picture, 0x0e) as u32;
    let mut tile_height = be16(picture, 0x10) as u32;
    let mut tile_widths: Vec<u32> = (0..tile_cols as usize)
        .map(|i| be16(picture, 0x40 + 2 * i) as u32)
        .collect();
    if mode == Mode::FourColor {
        coded_width = coded_width * 2 / 3;
        coded_height = coded_height * 4 / 3;
        tile_height = tile_height * 4 / 3;
        for w in &mut tile_widths {
            *w = *w * 2 / 3;
        }
    }
    let tiles = tile_cols as usize * tile_rows as usize;
    if tiles == 0 || tiles * slots as usize > 1024 {
        return Err(Error::BadGeometry("tile count"));
    }
    let mbw = if mode == Mode::Large { 24 } else { 16 };
    let mbh = if mode == Mode::Large { 12 } else { 8 };
    if coded_width == 0
        || coded_height == 0
        || coded_width % mbw != 0
        || coded_height % mbh != 0
        || tile_height % mbh != 0
    {
        return Err(Error::BadGeometry("picture size"));
    }
    if tile_widths.iter().sum::<u32>() != coded_width
        || tile_widths.iter().any(|&w| w == 0 || w % mbw != 0)
    {
        return Err(Error::BadGeometry("tile widths"));
    }
    if tile_height == 0 || tile_height * (tile_rows as u32 - 1) >= coded_height {
        return Err(Error::BadGeometry("tile height"));
    }
    let n = tiles * slots as usize;
    if 0x80 + 4 * n > 0x1080 {
        return Err(Error::BadGeometry("offset table"));
    }
    let mut stream_offsets: Vec<u32> = (0..n).map(|i| be32(picture, 0x80 + 4 * i)).collect();
    stream_offsets.push(atom_len as u32);
    let mut deblock_weights = [(0u8, 0u8); 4];
    for (i, w) in deblock_weights.iter_mut().enumerate() {
        *w = (picture[0x15 + 2 * i], picture[0x14 + 2 * i]);
    }
    let (dc_limit_luma, dc_limit_chroma) = if version == 1 {
        (0xffff, 0x0100)
    } else {
        let l = be16(picture, 0x20);
        let c = be16(picture, 0x22);
        (
            if l == 0 { 0xffff } else { l },
            if c == 0 { 0xffff } else { c },
        )
    };
    let sel = |n: u8| if n == 0 { 0 } else { n - 1 };
    let mut quant_luma = [0i16; 64];
    for (i, q) in quant_luma.iter_mut().enumerate() {
        *q = be16(picture, 0x1080 + 2 * i) as i16;
    }
    let mut quant_chroma = [0i16; 32];
    for (i, q) in quant_chroma.iter_mut().enumerate() {
        *q = be16(picture, 0x1100 + 2 * i) as i16;
    }
    let (quant_select_luma, quant_select_chroma) =
        (sel(picture[0x24] & 7), sel((picture[0x24] >> 4) & 7));
    // The four-colour layout has four built-in matrices.
    if mode == Mode::FourColor && quant_select_luma.max(quant_select_chroma) > 3 {
        return Err(Error::UnsupportedQuantMatrix(picture[0x24]));
    }
    Ok(FrameHeader {
        version,
        qscale: picture[9],
        flags,
        mode,
        streams,
        slots,
        tile_cols,
        tile_rows,
        coded_width,
        coded_height,
        tile_height,
        tile_widths,
        stream_offsets,
        deblock_weights,
        side_codes: mode != Mode::Large || flags & 0x0004 != 0,
        noise_luma: be16(picture, 0x1c),
        noise_chroma: be16(picture, 0x1e),
        dc_limit_luma,
        dc_limit_chroma,
        quant_select_luma,
        quant_select_chroma,
        quant_luma,
        quant_chroma,
        seed: [
            u64::from_be_bytes(picture[0x11f0..0x11f8].try_into().unwrap()),
            u64::from_be_bytes(picture[0x11f8..0x1200].try_into().unwrap()),
        ],
        atom_len,
    })
}
