//! Frame decoding: tiles to full planes (`docs/format.md` sections 2-9).

use crate::deblock::{self, FIXED_WEIGHTS, Plane, SideCodes, Weights};
use crate::error::Result;
use crate::header::{self, FrameHeader};
use crate::noise::Amplitudes;
use crate::quant::Quant;
use crate::tile::{FrameContext, Scales, TileOutput, decode_tile};

/// A decoded frame: the coded planes before any colour processing.
///
/// The luma plane holds 12-bit codes (`0..=4095`); the two chroma planes
/// are half size in both directions and hold signed differences. What the
/// planes mean in terms of sensor colours depends on the camera and is
/// described in `docs/format.md` section 10.
#[derive(Clone, Debug)]
pub struct Frame {
    /// The parsed header.
    pub header: FrameHeader,
    /// Luma plane, `coded_width` x `coded_height`, row-major.
    pub luma: Vec<u16>,
    /// Chroma planes, each `coded_width/2` x `coded_height/2`, row-major.
    pub chroma: [Vec<i16>; 2],
    /// Deblocking side codes, `side_bytes()` per macroblock, row-major.
    pub side: Vec<u8>,
    /// Tiles `(col, row)` whose streams ended early; their remaining
    /// macroblocks hold zeros.
    pub incomplete_tiles: Vec<(u32, u32)>,
}

impl Frame {
    /// Width of the coded luma plane.
    pub fn width(&self) -> usize {
        self.header.coded_width as usize
    }

    /// Height of the coded luma plane.
    pub fn height(&self) -> usize {
        self.header.coded_height as usize
    }
}

/// Decode one frame sample (a QuickTime sample of the video track).
pub fn decode_frame(sample: &[u8]) -> Result<Frame> {
    let fs = header::split_sample(sample)?;
    decode_picture(fs.picture)
}

/// Decode a coded picture (the `braw` atom of a frame sample).
pub fn decode_picture(picture: &[u8]) -> Result<Frame> {
    let h = header::parse_header(picture)?;
    let picture = &picture[..h.atom_len.min(picture.len())];
    let quant = Quant::new(&h);
    let amps = Amplitudes::new(
        h.noise_luma,
        h.noise_chroma,
        h.mode == header::Mode::Classic,
    );
    let weights: Weights = if h.side_codes {
        h.deblock_weights
    } else {
        FIXED_WEIGHTS
    };
    let ctx = FrameContext {
        header: &h,
        quant: &quant,
        amps: &amps,
        scales: Scales::for_mode(h.mode),
        weights,
        picture,
    };
    let tiles: Vec<(u32, u32)> = (0..h.tile_cols as u32)
        .flat_map(|c| (0..h.tile_rows as u32).map(move |r| (c, r)))
        .collect();
    let outputs: Vec<TileOutput> = run_tiles(&ctx, &tiles);

    let cw = h.coded_width as usize;
    let ch = h.coded_height as usize;
    let mut luma = vec![0u16; cw * ch];
    let mut chroma = [vec![0i16; cw * ch / 4], vec![0i16; cw * ch / 4]];
    let sb = h.side_bytes();
    let mbs_x = h.mbs_x() as usize;
    let mut side = vec![0xffu8; mbs_x * h.mbs_y() as usize * sb];
    let mut incomplete = Vec::new();
    let col_x: Vec<usize> = h
        .tile_widths
        .iter()
        .scan(0usize, |acc, &w| {
            let x = *acc;
            *acc += w as usize;
            Some(x)
        })
        .collect();
    for t in &outputs {
        let x0 = col_x[t.col as usize];
        let y0 = t.row as usize * h.tile_height as usize;
        for y in 0..t.height {
            luma[(y0 + y) * cw + x0..(y0 + y) * cw + x0 + t.width]
                .copy_from_slice(&t.luma[y * t.width..(y + 1) * t.width]);
        }
        let (tw2, th2) = (t.width / 2, t.height / 2);
        for (dst, src) in chroma.iter_mut().zip(&t.chroma) {
            for y in 0..th2 {
                let d = (y0 / 2 + y) * (cw / 2) + x0 / 2;
                dst[d..d + tw2].copy_from_slice(&src[y * tw2..(y + 1) * tw2]);
            }
        }
        let mbw = t.width / h.mb_width() as usize;
        let mbh = t.height / h.mb_height() as usize;
        let mbx0 = x0 / h.mb_width() as usize;
        let mby0 = y0 / h.mb_height() as usize;
        for my in 0..mbh {
            let d = ((mby0 + my) * mbs_x + mbx0) * sb;
            side[d..d + mbw * sb].copy_from_slice(&t.side[my * mbw * sb..(my + 1) * mbw * sb]);
        }
        if !t.complete {
            incomplete.push((t.col, t.row));
        }
    }
    {
        let mut plane = Plane {
            y: &mut luma,
            stride: cw,
        };
        let codes = SideCodes {
            data: &side,
            mbs_x,
            bytes_per_mb: sb,
        };
        deblock::frame(&mut plane, &codes, &weights, &h);
    }
    incomplete.sort_unstable();
    Ok(Frame {
        header: h,
        luma,
        chroma,
        side,
        incomplete_tiles: incomplete,
    })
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
