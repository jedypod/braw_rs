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
    /// Finish the in-loop deblocking filter of the luma plane (default
    /// `true`). The edges inside each tile are filtered as the tile is
    /// decoded, whatever this says; with `false` the edges on the tile
    /// boundaries are left unfiltered, with [`Frame::deblocked`] unset,
    /// and [`deblock()`] filters them later, with the same result as a
    /// decode with `true`.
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
    let amps = amplitudes(&h);
    let ctx = context(&h, &quant, &amps, picture, scale);
    let outputs: Vec<TileOutput> = run_tiles(&tiles(&h), |c, r| decode_tile(&ctx, c, r));
    Ok(assemble(h, scale, &outputs, options))
}

fn amplitudes(h: &FrameHeader) -> Amplitudes {
    Amplitudes::new(
        h.noise_luma,
        h.noise_chroma,
        h.mode == header::Mode::Classic,
    )
}

fn context<'a>(
    h: &'a FrameHeader,
    quant: &'a Quant,
    amps: &'a Amplitudes,
    picture: &'a [u8],
    scale: Scale,
) -> FrameContext<'a> {
    FrameContext {
        header: h,
        quant,
        amps,
        scales: Scales::for_mode(h.mode),
        weights: deblock_weights(h),
        picture,
        scale,
    }
}

/// Every tile `(col, row)` of a picture.
fn tiles(h: &FrameHeader) -> Vec<(u32, u32)> {
    (0..h.tile_cols as u32)
        .flat_map(|c| (0..h.tile_rows as u32).map(move |r| (c, r)))
        .collect()
}

/// First macroblock column of each tile column.
fn tile_col_mbs(h: &FrameHeader) -> Vec<usize> {
    h.tile_widths
        .iter()
        .scan(0usize, |acc, &w| {
            let x = *acc;
            *acc += (w / h.mb_width()) as usize;
            Some(x)
        })
        .collect()
}

/// The frame made of decoded tiles, deblocked as `options` say.
fn assemble(
    h: FrameHeader,
    scale: Scale,
    outputs: &[TileOutput],
    options: &DecodeOptions,
) -> Frame {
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
    let col_mb = tile_col_mbs(&h);
    let mb_rows = (h.tile_height / h.mb_height()) as usize;
    for t in outputs {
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
    frame
}

/// The coefficient stage of a decode: every macroblock's dequantised
/// coefficients, with the coefficient noise in place, before the inverse
/// transform (`docs/format.md` sections 5-8). Made by
/// [`decode_coefficients`] (full scale) or [`decode_coefficients_scaled`];
/// [`transform`] turns it into the [`Frame`] that [`decode_frame_scaled`]
/// returns at the same scale.
///
/// A reduced scale decodes only the coefficients its shorter transforms
/// use (see [`Coefficients::per_macroblock`]), so its stage is smaller.
#[derive(Clone, Debug)]
pub struct Coefficients {
    /// The parsed header.
    pub header: FrameHeader,
    /// The scale the coefficients were decoded for (see
    /// [`Scale::effective`]).
    pub scale: Scale,
    /// [`Coefficients::per_macroblock`] values per macroblock, macroblocks
    /// row-major over the picture. Within a macroblock: the two luma
    /// blocks, then the chroma: for the classic layout at the full and
    /// half scales one 64-value block holding both 8x4 chroma planes,
    /// otherwise one block per plane. Blocks store the vertical frequency
    /// fastest (see [`crate::idct`]).
    pub blocks: Vec<i16>,
    /// Per macroblock, row-major, whether it was decoded. A tile whose
    /// streams end early stops after the macroblock that failed; the rest
    /// of its macroblocks hold zero coefficients and decode to zero
    /// samples rather than through the transform.
    pub decoded: Vec<bool>,
    /// Deblocking side codes, as in [`Frame::side`] (empty at the scales
    /// that are not deblocked).
    pub side: Vec<u8>,
    /// Tiles whose streams ended early, as in [`Frame::incomplete_tiles`].
    pub incomplete_tiles: Vec<(u32, u32)>,
}

impl Coefficients {
    /// Coefficient values per macroblock in a picture of codec mode `mode`
    /// decoded at `scale` (after [`Scale::effective`]). At the full scale
    /// 192 (two 8x8 luma blocks and 64 chroma values), or 432 in the large
    /// layout (two 12x12 luma blocks and two 12x6 chroma blocks); the
    /// reduced scales keep the low-frequency part of each block, as
    /// [`crate::tile::mb_coefficients`] lists.
    pub fn per_macroblock(mode: header::Mode, scale: Scale) -> usize {
        crate::tile::mb_coefficients(mode, scale)
    }
}

/// Decode one frame sample to its coefficient stage at the full scale.
pub fn decode_coefficients(sample: &[u8]) -> Result<Coefficients> {
    decode_coefficients_scaled(sample, Scale::Full)
}

/// Decode one frame sample to its coefficient stage at `scale`.
pub fn decode_coefficients_scaled(sample: &[u8], scale: Scale) -> Result<Coefficients> {
    decode_picture_coefficients_scaled(header::split_sample(sample)?.picture, scale)
}

/// Decode a coded picture to its coefficient stage at the full scale.
pub fn decode_picture_coefficients(picture: &[u8]) -> Result<Coefficients> {
    decode_picture_coefficients_scaled(picture, Scale::Full)
}

/// Decode a coded picture to its coefficient stage at `scale`: entropy
/// decoding, dequantisation and the coefficient noise, without the
/// inverse transform.
pub fn decode_picture_coefficients_scaled(picture: &[u8], scale: Scale) -> Result<Coefficients> {
    let h = header::parse_header(picture)?;
    let scale = scale.effective(h.mode);
    let picture = &picture[..h.atom_len.min(picture.len())];
    let quant = Quant::new(&h);
    let amps = amplitudes(&h);
    let ctx = context(&h, &quant, &amps, picture, scale);
    let tcs = run_tiles(&tiles(&h), |c, r| {
        crate::tile::tile_coefficients(&ctx, c, r)
    });
    let n = Coefficients::per_macroblock(h.mode, scale);
    let (mbs_x, mbs_y) = (h.mbs_x() as usize, h.mbs_y() as usize);
    let sb = if has_deblocking(&h, scale) {
        h.side_bytes()
    } else {
        0
    };
    let mut blocks = vec![0i16; mbs_x * mbs_y * n];
    let mut decoded = vec![false; mbs_x * mbs_y];
    let mut side = vec![0xffu8; mbs_x * mbs_y * sb];
    let mut incomplete = Vec::new();
    let col_mb = tile_col_mbs(&h);
    let mb_rows = (h.tile_height / h.mb_height()) as usize;
    for t in &tcs {
        let (mbx0, mby0) = (col_mb[t.col as usize], t.row as usize * mb_rows);
        for my in 0..t.mbh {
            let d = (mby0 + my) * mbs_x + mbx0;
            let s = my * t.mbw;
            side[d * sb..(d + t.mbw) * sb].copy_from_slice(&t.side[s * sb..(s + t.mbw) * sb]);
            for (k, flag) in decoded[d..d + t.mbw].iter_mut().enumerate() {
                *flag = s + k < t.decoded;
            }
        }
        if !t.complete {
            incomplete.push((t.col, t.row));
        }
    }
    incomplete.sort_unstable();
    // The blocks, the bulk of the data, a macroblock row per task.
    let tile_rows = h.tile_rows as usize;
    let fill = |(y, row): (usize, &mut [i16])| {
        let r = (y / mb_rows).min(tile_rows - 1);
        let my = y - r * mb_rows;
        for (c, &d) in col_mb.iter().enumerate() {
            let t = &tcs[c * tile_rows + r];
            let s = my * t.mbw;
            row[d * n..(d + t.mbw) * n].copy_from_slice(&t.blocks[s * n..(s + t.mbw) * n]);
        }
    };
    if n * mbs_x > 0 {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            blocks.par_chunks_mut(mbs_x * n).enumerate().for_each(fill);
        }
        #[cfg(not(feature = "parallel"))]
        blocks.chunks_mut(mbs_x * n).enumerate().for_each(fill);
    }
    Ok(Coefficients {
        header: h,
        scale,
        blocks,
        decoded,
        side,
        incomplete_tiles: incomplete,
    })
}

/// Inverse-transform and deblock a coefficient stage: the [`Frame`]
/// [`decode_frame_scaled`] returns for the same sample and scale.
pub fn transform(c: &Coefficients) -> Frame {
    transform_with(c, &DecodeOptions::default())
}

/// [`transform`] with explicit options; with [`DecodeOptions::deblock`]
/// off it equals [`decode_frame_with`] with the same options.
pub fn transform_with(c: &Coefficients, options: &DecodeOptions) -> Frame {
    let h = &c.header;
    let quant = Quant::new(h);
    let amps = amplitudes(h);
    let ctx = context(h, &quant, &amps, &[], c.scale);
    let n = Coefficients::per_macroblock(h.mode, c.scale);
    let mbs_x = h.mbs_x() as usize;
    let sb = if c.side.is_empty() { 0 } else { h.side_bytes() };
    let col_mb = tile_col_mbs(h);
    let mb_rows = (h.tile_height / h.mb_height()) as usize;
    let outputs = run_tiles(&tiles(h), |col, row| {
        let mbw = (h.tile_widths[col as usize] / h.mb_width()) as usize;
        let mbh = (h.tile_row_height(row) / h.mb_height()) as usize;
        let (mbx0, mby0) = (col_mb[col as usize], row as usize * mb_rows);
        let mut tc = crate::tile::TileCoefficients {
            col,
            row,
            mbw,
            mbh,
            blocks: Vec::with_capacity(mbw * mbh * n),
            side: Vec::with_capacity(mbw * mbh * sb),
            decoded: 0,
            complete: !c.incomplete_tiles.contains(&(col, row)),
        };
        for my in 0..mbh {
            let d = (mby0 + my) * mbs_x + mbx0;
            tc.blocks.extend_from_slice(&c.blocks[d * n..(d + mbw) * n]);
            tc.side.extend_from_slice(&c.side[d * sb..(d + mbw) * sb]);
            tc.decoded += c.decoded[d..d + mbw].iter().filter(|&&f| f).count();
        }
        let mut out = crate::tile::TileOutput::new(&ctx, col, row);
        crate::tile::transform_tile(&ctx, &tc, &mut out);
        out
    });
    assemble(h.clone(), c.scale, &outputs, options)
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
    crate::scale::has_deblocking(h.mode, scale)
}

/// Filter the tile-boundary edges of a frame decoded with
/// [`DecodeOptions::deblock`] off, leaving it as a default decode would
/// have returned it, and set [`Frame::deblocked`]. Does nothing to a frame
/// that is already deblocked or decoded at a scale without deblocking.
/// (The edges inside the tiles are filtered while the tiles are decoded.)
///
/// This lets a consumer look at the luma before and after the
/// tile-boundary filter:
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

/// `f(col, row)` of every tile, in parallel when enabled.
#[cfg(feature = "parallel")]
fn run_tiles<T: Send>(tiles: &[(u32, u32)], f: impl Fn(u32, u32) -> T + Sync) -> Vec<T> {
    use rayon::prelude::*;
    tiles.par_iter().map(|&(c, r)| f(c, r)).collect()
}

/// `f(col, row)` of every tile, in parallel when enabled.
#[cfg(not(feature = "parallel"))]
fn run_tiles<T: Send>(tiles: &[(u32, u32)], f: impl Fn(u32, u32) -> T + Sync) -> Vec<T> {
    tiles.iter().map(|&(c, r)| f(c, r)).collect()
}
