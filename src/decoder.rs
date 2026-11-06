//! Frame decoding: tiles to full planes (`docs/format.md` sections 2-9).

use crate::deblock::{self, FIXED_WEIGHTS, Plane, SideCodes, Weights};
use crate::error::Result;
use crate::header::{self, FrameHeader};
use crate::noise::Amplitudes;
use crate::quant::Quant;
use crate::scale::{Scale, mb_geometry};
use crate::tile::{FrameContext, Scales, TileOutput, decode_tile};

/// A decoded frame: the coded planes before any colour processing.
///
/// The luma plane holds 12-bit codes (`0..=4095`) and the two chroma planes
/// hold signed differences. At the full scale the chroma planes are half the
/// luma size in both directions; at a reduced scale the plane sizes follow
/// [`crate::scale::mb_geometry`]. What the planes mean in terms of sensor
/// colours depends on the camera and is described by [`crate::reconstruct`].
#[derive(Clone, Debug)]
pub struct Frame {
    /// The parsed header.
    pub header: FrameHeader,
    /// The scale the planes were decoded at (see [`Scale::effective`]).
    pub scale: Scale,
    /// Luma plane, `luma_width` x `luma_height`, row-major.
    pub luma: Vec<u16>,
    /// Width of the luma plane.
    pub luma_width: usize,
    /// Height of the luma plane.
    pub luma_height: usize,
    /// Chroma planes, each `chroma_width` x `chroma_height`, row-major.
    pub chroma: [Vec<i16>; 2],
    /// Width of each chroma plane.
    pub chroma_width: usize,
    /// Height of each chroma plane.
    pub chroma_height: usize,
    /// Deblocking side codes, `side_bytes()` per macroblock, row-major
    /// (empty at the scales that are not deblocked).
    pub side: Vec<u8>,
    /// Tiles `(col, row)` whose streams ended early; their remaining
    /// macroblocks hold zeros.
    pub incomplete_tiles: Vec<(u32, u32)>,
    /// Whether the luma plane is in its final, deblocked state: `true`
    /// after deblocking and at the scales that have none, `false` for a
    /// frame decoded with [`DecodeOptions::deblock`] off at a scale that
    /// is deblocked. [`deblock()`] finishes such a frame.
    pub deblocked: bool,
}

/// Sizes of the coded planes of a picture at a decode scale, known from
/// the header alone ([`Frame::plane_sizes`]), for allocating buffers
/// before decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSizes {
    /// Luma plane `(width, height)`.
    pub luma: (usize, usize),
    /// Size of each of the two chroma planes, `(width, height)`.
    pub chroma: (usize, usize),
}

impl PlaneSizes {
    /// Samples in the luma plane.
    pub fn luma_len(&self) -> usize {
        self.luma.0 * self.luma.1
    }

    /// Samples in each chroma plane.
    pub fn chroma_len(&self) -> usize {
        self.chroma.0 * self.chroma.1
    }
}

impl Frame {
    /// The plane sizes a picture with header `header` decodes to at
    /// `scale` (after [`Scale::effective`]); equal to the sizes of the
    /// [`Frame`] the decode returns.
    pub fn plane_sizes(header: &FrameHeader, scale: Scale) -> PlaneSizes {
        let g = mb_geometry(header.mode, scale.effective(header.mode));
        let (mbs_x, mbs_y) = (header.mbs_x() as usize, header.mbs_y() as usize);
        PlaneSizes {
            luma: (mbs_x * g.luma.0, mbs_y * g.luma.1),
            chroma: (mbs_x * g.chroma.0, mbs_y * g.chroma.1),
        }
    }

    /// The sizes of this frame's planes.
    pub fn sizes(&self) -> PlaneSizes {
        PlaneSizes {
            luma: (self.luma_width, self.luma_height),
            chroma: (self.chroma_width, self.chroma_height),
        }
    }

    /// The whole decoded picture as a rectangle, for reconstructing all of
    /// it (see [`crate::ClipMetadata::crop_rect`] for the recorded area).
    pub fn rect(&self) -> crate::reconstruct::Rect {
        crate::reconstruct::Rect {
            x: 0,
            y: 0,
            width: self.luma_width,
            height: self.luma_height,
        }
    }

    /// Width of the luma plane.
    pub fn width(&self) -> usize {
        self.luma_width
    }

    /// Height of the luma plane.
    pub fn height(&self) -> usize {
        self.luma_height
    }
}

/// Options of a decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Apply the in-loop deblocking filter to the luma plane (default
    /// `true`). With `false` the frame holds the luma as it leaves the
    /// inverse transform, with [`Frame::deblocked`] unset; [`deblock()`]
    /// applies the filter later, with the same result as a decode with
    /// `true`.
    pub deblock: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        DecodeOptions { deblock: true }
    }
}

/// Decode one frame sample (a QuickTime sample of the video track) at full scale.
pub fn decode_frame(sample: &[u8]) -> Result<Frame> {
    decode_frame_scaled(sample, Scale::Full)
}

/// Decode one frame sample at `scale`.
pub fn decode_frame_scaled(sample: &[u8], scale: Scale) -> Result<Frame> {
    decode_frame_with(sample, scale, &DecodeOptions::default())
}

/// Decode one frame sample at `scale` with explicit options.
pub fn decode_frame_with(sample: &[u8], scale: Scale, options: &DecodeOptions) -> Result<Frame> {
    let fs = header::split_sample(sample)?;
    decode_picture_with(fs.picture, scale, options)
}

/// Decode a coded picture (the `braw` atom of a frame sample) at full scale.
pub fn decode_picture(picture: &[u8]) -> Result<Frame> {
    decode_picture_scaled(picture, Scale::Full)
}

/// Decode a coded picture at `scale`.
pub fn decode_picture_scaled(picture: &[u8], scale: Scale) -> Result<Frame> {
    decode_picture_with(picture, scale, &DecodeOptions::default())
}

/// Decode a coded picture at `scale` with explicit options.
pub fn decode_picture_with(picture: &[u8], scale: Scale, options: &DecodeOptions) -> Result<Frame> {
    let h = header::parse_header(picture)?;
    let scale = scale.effective(h.mode);
    let picture = &picture[..h.atom_len.min(picture.len())];
    let quant = Quant::new(&h);
    let amps = Amplitudes::new(
        h.noise_luma,
        h.noise_chroma,
        h.mode == header::Mode::Classic,
    );
    let weights = deblock_weights(&h);
    let ctx = FrameContext {
        header: &h,
        quant: &quant,
        amps: &amps,
        scales: Scales::for_mode(h.mode),
        weights,
        picture,
        scale,
    };
    let tiles: Vec<(u32, u32)> = (0..h.tile_cols as u32)
        .flat_map(|c| (0..h.tile_rows as u32).map(move |r| (c, r)))
        .collect();
    let outputs: Vec<TileOutput> = run_tiles(&ctx, &tiles);

    let g = mb_geometry(h.mode, scale);
    let mbs_x = h.mbs_x() as usize;
    let mbs_y = h.mbs_y() as usize;
    let sizes = Frame::plane_sizes(&h, scale);
    let ((lw, lh), (cw, ch)) = (sizes.luma, sizes.chroma);
    let mut luma = vec![0u16; lw * lh];
    let mut chroma = [vec![0i16; cw * ch], vec![0i16; cw * ch]];
    let sb = h.side_bytes();
    let deblocked = has_deblocking(&h, scale);
    let mut side = vec![0xffu8; if deblocked { mbs_x * mbs_y * sb } else { 0 }];
    let mut incomplete = Vec::new();
    // first macroblock column of each tile column
    let col_mb: Vec<usize> = h
        .tile_widths
        .iter()
        .scan(0usize, |acc, &w| {
            let x = *acc;
            *acc += (w / h.mb_width()) as usize;
            Some(x)
        })
        .collect();
    let mb_rows = (h.tile_height / h.mb_height()) as usize;
    for t in &outputs {
        let mbx0 = col_mb[t.col as usize];
        let mby0 = t.row as usize * mb_rows;
        let x0 = mbx0 * g.luma.0;
        let y0 = mby0 * g.luma.1;
        for y in 0..t.height {
            luma[(y0 + y) * lw + x0..(y0 + y) * lw + x0 + t.width]
                .copy_from_slice(&t.luma[y * t.width..(y + 1) * t.width]);
        }
        let (tcw, tch) = (t.chroma_width, t.chroma_height);
        let cx0 = mbx0 * g.chroma.0;
        let cy0 = mby0 * g.chroma.1;
        for (dst, src) in chroma.iter_mut().zip(&t.chroma) {
            for y in 0..tch {
                let d = (cy0 + y) * cw + cx0;
                dst[d..d + tcw].copy_from_slice(&src[y * tcw..(y + 1) * tcw]);
            }
        }
        if deblocked {
            let mbw = t.width / g.luma.0;
            let mbh = t.height / g.luma.1;
            for my in 0..mbh {
                let d = ((mby0 + my) * mbs_x + mbx0) * sb;
                side[d..d + mbw * sb].copy_from_slice(&t.side[my * mbw * sb..(my + 1) * mbw * sb]);
            }
        }
        if !t.complete {
            incomplete.push((t.col, t.row));
        }
    }
    incomplete.sort_unstable();
    let mut frame = Frame {
        header: h,
        scale,
        luma,
        luma_width: lw,
        luma_height: lh,
        chroma,
        chroma_width: cw,
        chroma_height: ch,
        side,
        incomplete_tiles: incomplete,
        deblocked: !deblocked,
    };
    if options.deblock {
        deblock(&mut frame);
    }
    Ok(frame)
}

/// The deblocking weights of a picture: from the header when it carries
/// side codes, the fixed set otherwise.
fn deblock_weights(h: &FrameHeader) -> Weights {
    if h.side_codes {
        h.deblock_weights
    } else {
        FIXED_WEIGHTS
    }
}

/// Whether the luma of a picture decoded at `scale` is deblocked: at the
/// full scale, and at the half scale of the large layout.
fn has_deblocking(h: &FrameHeader, scale: Scale) -> bool {
    scale == Scale::Full || (h.mode == header::Mode::Large && scale == Scale::Half)
}

/// Apply the in-loop deblocking filter to a frame decoded with
/// [`DecodeOptions::deblock`] off, leaving it as a default decode would
/// have returned it, and set [`Frame::deblocked`]. Does nothing to a frame
/// that is already deblocked or decoded at a scale without deblocking.
///
/// This lets a consumer look at the luma before and after the filter:
///
/// ```no_run
/// # let sample: Vec<u8> = Vec::new();
/// use braw_rs::decoder::{DecodeOptions, decode_frame_with, deblock};
/// let options = DecodeOptions { deblock: false };
/// let mut frame = decode_frame_with(&sample, braw_rs::Scale::Full, &options).unwrap();
/// let before = frame.luma.clone();
/// deblock(&mut frame);
/// assert!(frame.deblocked);
/// # let _ = before;
/// ```
pub fn deblock(frame: &mut Frame) {
    if frame.deblocked || !has_deblocking(&frame.header, frame.scale) {
        frame.deblocked = true;
        return;
    }
    let h = &frame.header;
    let weights = deblock_weights(h);
    let mut plane = Plane {
        y: &mut frame.luma,
        stride: frame.luma_width,
    };
    let codes = SideCodes {
        data: &frame.side,
        mbs_x: h.mbs_x() as usize,
        bytes_per_mb: h.side_bytes(),
    };
    let mut clock = crate::profile::Clock::start();
    if frame.scale == Scale::Full {
        deblock::frame(&mut plane, &codes, &weights, h);
    } else {
        deblock::frame_large(&mut plane, &codes, &weights, h, 16);
    }
    clock.lap(crate::profile::Stage::FrameDeblock);
    frame.deblocked = true;
}

#[cfg(feature = "parallel")]
fn run_tiles(ctx: &FrameContext<'_>, tiles: &[(u32, u32)]) -> Vec<TileOutput> {
    use rayon::prelude::*;
    tiles
        .par_iter()
        .map(|&(c, r)| decode_tile(ctx, c, r))
        .collect()
}

#[cfg(not(feature = "parallel"))]
fn run_tiles(ctx: &FrameContext<'_>, tiles: &[(u32, u32)]) -> Vec<TileOutput> {
    tiles.iter().map(|&(c, r)| decode_tile(ctx, c, r)).collect()
}
