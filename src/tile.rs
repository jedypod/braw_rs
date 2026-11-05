//! Decoding of one tile: macroblock loop, block decoding, noise, transform
//! and the in-tile deblocking (`docs/format.md` sections 5-9).

use crate::bits::BitReader;
use crate::codebook::{AcSymbol, read_ac, read_dc};
use crate::deblock::{self, Plane, SideCodes, Weights};
use crate::header::{FrameHeader, Mode};
use crate::idct;
use crate::noise::{self, Amplitudes, Rng};
use crate::quant::{Quant, dequant};
use crate::tables::{self, NoiseSlot};

/// DC predictor value marking a block that failed to decode.
const FAILED: i32 = i32::MAX;

/// Per-frame constants shared by all tiles.
pub struct FrameContext<'a> {
    /// Parsed header.
    pub header: &'a FrameHeader,
    /// Dequantisation steps.
    pub quant: &'a Quant,
    /// Noise amplitudes.
    pub amps: &'a Amplitudes,
    /// Transform scale vectors for the current mode.
    pub scales: Scales,
    /// Deblocking weights.
    pub weights: Weights,
    /// Coded picture (atom tag onwards).
    pub picture: &'a [u8],
}

/// Transform scale vectors selected by the codec mode (`docs/format.md` section 8).
#[derive(Clone, Copy, Debug)]
pub struct Scales {
    /// Luma first-pass (horizontal) scales.
    pub luma_h: [f32; 12],
    /// Luma second-pass (vertical) scales.
    pub luma_v: [f32; 12],
    /// Chroma long-axis scales.
    pub chroma_h: [f32; 12],
    /// Chroma short-axis scales.
    pub chroma_v: [f32; 6],
}

impl Scales {
    /// Scales for `mode`.
    pub fn for_mode(mode: Mode) -> Scales {
        fn take<const N: usize>(t: &[f32], rec: usize, off: usize) -> [f32; N] {
            let mut v = [0f32; N];
            v.copy_from_slice(&t[48 * rec + off..48 * rec + off + N]);
            v
        }
        match mode {
            Mode::Classic => Scales {
                luma_h: [1.0; 12],
                luma_v: [1.0; 12],
                chroma_h: [1.0; 12],
                chroma_v: [1.0; 6],
            },
            Mode::Banded => Scales {
                luma_h: pad(take::<8>(&tables::SCALE_A, 1, 0)),
                luma_v: pad(take::<8>(&tables::SCALE_B, 1, 0)),
                chroma_h: pad(take::<8>(&tables::SCALE_C, 1, 0)),
                chroma_v: pad6(take::<4>(&tables::SCALE_D, 1, 0)),
            },
            Mode::FourColor => Scales {
                luma_h: pad(take::<8>(&tables::SCALE_A, 3, 12)),
                luma_v: pad(take::<8>(&tables::SCALE_B, 3, 12)),
                chroma_h: pad(take::<8>(&tables::SCALE_C, 3, 12)),
                chroma_v: pad6(take::<4>(&tables::SCALE_D, 3, 12)),
            },
            Mode::Large => Scales {
                luma_h: take::<12>(&tables::SCALE_A, 2, 0),
                luma_v: take::<12>(&tables::SCALE_B, 2, 0),
                chroma_h: take::<12>(&tables::SCALE_C, 2, 0),
                chroma_v: take::<6>(&tables::SCALE_D, 2, 0),
            },
        }
    }
}

fn pad(v: [f32; 8]) -> [f32; 12] {
    let mut o = [0f32; 12];
    o[..8].copy_from_slice(&v);
    o
}
fn pad6(v: [f32; 4]) -> [f32; 6] {
    let mut o = [0f32; 6];
    o[..4].copy_from_slice(&v);
    o
}

/// Decoded samples of one tile.
pub struct TileOutput {
    /// Tile column and row.
    pub col: u32,
    /// Tile row.
    pub row: u32,
    /// Luma samples, `width` x `height`.
    pub luma: Vec<u16>,
    /// Chroma planes, `width/2` x `height/2`.
    pub chroma: [Vec<i16>; 2],
    /// Side codes, row-major over the tile's macroblocks.
    pub side: Vec<u8>,
    /// Tile width in luma samples.
    pub width: usize,
    /// Tile height in luma samples.
    pub height: usize,
    /// False when a stream ended early; the remaining macroblocks hold zeros.
    pub complete: bool,
}

/// Decode a block of the classic mode (versions 1-2) from the single stream.
/// Returns the DC value for prediction, or [`FAILED`].
fn decode_block_v1(
    out: &mut [i16; 64],
    q: &[i32; 64],
    r: &mut BitReader<'_>,
    scan: &[u8; 64],
    pred: i32,
    second: bool,
) -> i32 {
    let Some(delta) = read_dc(r) else {
        return FAILED;
    };
    let dc = pred.wrapping_add(delta);
    let dci = if second { 4 } else { 0 };
    out[dci] = dequant(dc, q[dci]);
    let mut k: usize = if second { 32 } else { 0 };
    loop {
        match read_ac(r) {
            None => return FAILED,
            Some(AcSymbol::Eob) => return dc,
            Some(AcSymbol::Coef { run, level }) => {
                k = (k + run as usize + 1) & 63;
                let ci = scan[k] as usize;
                if level != 0 {
                    out[ci] = dequant(level, q[ci]);
                }
            }
        }
    }
}

/// Decode a block whose symbols are spread over several streams.
/// `cur` is the stream the next symbol comes from; it is left at 0 when the
/// block ends. `last_ends` makes a coefficient at `maxpos` end the block.
#[allow(clippy::too_many_arguments)]
fn decode_block_banded(
    out: &mut [i16],
    q: &[i32],
    streams: &mut [BitReader<'_>],
    cur: &mut usize,
    scan: &[u8],
    part: &[u8],
    maxpos: usize,
    pred: i32,
    last_ends: bool,
) -> i32 {
    let Some(delta) = read_dc(&mut streams[*cur]) else {
        return FAILED;
    };
    let dc = pred.wrapping_add(delta);
    out[0] = dequant(dc, q[0]);
    let mut k = 0usize;
    loop {
        match read_ac(&mut streams[*cur]) {
            None => {
                *cur = 0;
                return FAILED;
            }
            Some(AcSymbol::Eob) => {
                *cur = 0;
                return dc;
            }
            Some(AcSymbol::Coef { run, level }) => {
                k += run as usize + 1;
                if k > maxpos {
                    *cur = 0;
                    return dc;
                }
                let ci = scan[k] as usize;
                if level != 0 {
                    out[ci] = dequant(level, q[ci]);
                }
                if last_ends && k == maxpos {
                    *cur = 0;
                    return dc;
                }
                *cur = part[k] as usize;
            }
        }
    }
}

fn zeroed<const N: usize>() -> [i16; N] {
    [0i16; N]
}

fn noise_block<const N: usize>(
    map: &[NoiseSlot],
    bytes: &[i8],
    amps: &Amplitudes,
    chroma: bool,
    shift: u32,
) -> [i16; N] {
    let mut b = zeroed::<N>();
    noise::fill(&mut b, map, bytes, amps, chroma, shift);
    b
}

/// Decode the tile at `(col, row)`.
pub fn decode_tile(ctx: &FrameContext<'_>, col: u32, row: u32) -> TileOutput {
    let h = ctx.header;
    let width = h.tile_widths[col as usize] as usize;
    let height = h.tile_row_height(row) as usize;
    let mbw = width / h.mb_width() as usize;
    let mbh = height / h.mb_height() as usize;
    let side_bytes = h.side_bytes();
    let mut out = TileOutput {
        col,
        row,
        luma: vec![0u16; width * height],
        chroma: [
            vec![0i16; width * height / 4],
            vec![0i16; width * height / 4],
        ],
        side: vec![if h.side_codes { 0xff } else { 0 }; mbw * mbh * side_bytes],
        width,
        height,
        complete: true,
    };
    let mut streams: Vec<BitReader<'_>> = (0..h.streams as u32)
        .map(|s| {
            let (a, b) = h.stream_range(col, row, s);
            let a = a.min(ctx.picture.len());
            let b = b.clamp(a, ctx.picture.len());
            BitReader::new(&ctx.picture[a..b])
        })
        .collect();
    let mut rng = Rng::for_tile(h.seed[0], h.seed[1], col, row);
    let amps = ctx.amps;
    let q = ctx.quant;
    let cs = width / 2;
    let (mut py, mut pc0, mut pc1) = (0i32, 0i32, 0i32);
    let mut cur = 0usize;
    match h.mode {
        Mode::Classic => {
            let r = &mut streams[0];
            let ql: &[i32; 64] = q.luma.as_slice().try_into().unwrap();
            let qc = &q.chroma_paired;
            'rows: for my in 0..mbh {
                for mx in 0..mbw {
                    let mut bytes = [0i8; 80];
                    rng.shaped_bytes(&mut bytes);
                    let mut ba =
                        noise_block::<64>(&tables::NOISE_LUMA_V1, &bytes[0..32], amps, false, 5);
                    let mut bb =
                        noise_block::<64>(&tables::NOISE_LUMA_V1, &bytes[32..64], amps, false, 5);
                    let mut bc =
                        noise_block::<64>(&tables::NOISE_CHROMA_V1, &bytes[64..80], amps, true, 4);
                    let yo = (8 * my) * width + 16 * mx;
                    py = decode_block_v1(&mut ba, ql, r, &tables::SCAN_LUMA_V1, py, false);
                    idct::luma8x8_v1(&ba, &mut out.luma[yo..], width);
                    py = decode_block_v1(&mut bb, ql, r, &tables::SCAN_LUMA_V1, py, false);
                    idct::luma8x8_v1(&bb, &mut out.luma[yo + 8..], width);
                    pc0 = decode_block_v1(&mut bc, qc, r, &tables::SCAN_CHROMA_V1, pc0, false);
                    pc1 = decode_block_v1(&mut bc, qc, r, &tables::SCAN_CHROMA_V1, pc1, true);
                    let co = (4 * my) * cs + 8 * mx;
                    let (c0, c1) = out.chroma.split_at_mut(1);
                    idct::chroma8x4x2_v1(&bc, &mut c0[0][co..], &mut c1[0][co..], cs);
                    if pc1 == FAILED {
                        out.complete = false;
                        break 'rows;
                    }
                    out.side[my * mbw + mx] = r.read(8) as u8;
                }
            }
        }
        Mode::Banded | Mode::FourColor => {
            let four = h.mode == Mode::FourColor;
            let (scan_y, scan_c, part_y, part_c): (&[u8], &[u8], &[u8], &[u8]) = if four {
                (
                    &tables::SCAN_LUMA_M3,
                    &tables::SCAN_CHROMA_M3,
                    &tables::PART_LUMA_M3,
                    &tables::PART_CHROMA_M3,
                )
            } else {
                (
                    &tables::SCAN_LUMA_V3,
                    &tables::SCAN_CHROMA_V3,
                    &tables::PART_LUMA_V3,
                    &tables::PART_CHROMA_V3,
                )
            };
            let rs: [f32; 8] = ctx.scales.luma_h[..8].try_into().unwrap();
            let cs8: [f32; 8] = ctx.scales.luma_v[..8].try_into().unwrap();
            let s8: [f32; 8] = ctx.scales.chroma_h[..8].try_into().unwrap();
            let t4: [f32; 4] = ctx.scales.chroma_v[..4].try_into().unwrap();
            'rows: for my in 0..mbh {
                for mx in 0..mbw {
                    let mut bytes = [0i8; 160];
                    rng.shaped_bytes(&mut bytes);
                    let mut ba =
                        noise_block::<64>(&tables::NOISE_LUMA_V3, &bytes[0..64], amps, false, 5);
                    let mut bb =
                        noise_block::<64>(&tables::NOISE_LUMA_V3, &bytes[64..128], amps, false, 5);
                    let mut c0b = noise_block::<32>(
                        &tables::NOISE_CHROMA0_V3,
                        &bytes[128..160],
                        amps,
                        true,
                        4,
                    );
                    let mut c1b = noise_block::<32>(
                        &tables::NOISE_CHROMA1_V3,
                        &bytes[128..160],
                        amps,
                        true,
                        4,
                    );
                    let yo = (8 * my) * width + 16 * mx;
                    py = decode_block_banded(
                        &mut ba,
                        &q.luma,
                        &mut streams,
                        &mut cur,
                        scan_y,
                        part_y,
                        63,
                        py,
                        four,
                    );
                    idct::luma8x8_v5(&ba, &rs, &cs8, &mut out.luma[yo..], width);
                    py = decode_block_banded(
                        &mut bb,
                        &q.luma,
                        &mut streams,
                        &mut cur,
                        scan_y,
                        part_y,
                        63,
                        py,
                        four,
                    );
                    idct::luma8x8_v5(&bb, &rs, &cs8, &mut out.luma[yo + 8..], width);
                    pc0 = decode_block_banded(
                        &mut c0b,
                        &q.chroma,
                        &mut streams,
                        &mut cur,
                        scan_c,
                        part_c,
                        31,
                        pc0,
                        four,
                    );
                    pc1 = decode_block_banded(
                        &mut c1b,
                        &q.chroma,
                        &mut streams,
                        &mut cur,
                        scan_c,
                        part_c,
                        31,
                        pc1,
                        four,
                    );
                    let co = (4 * my) * cs + 8 * mx;
                    idct::chroma8x4_v5(&c0b, &s8, &t4, &mut out.chroma[0][co..], cs);
                    idct::chroma8x4_v5(&c1b, &s8, &t4, &mut out.chroma[1][co..], cs);
                    if py == FAILED || pc1 == FAILED {
                        out.complete = false;
                        break 'rows;
                    }
                    out.side[my * mbw + mx] = streams[cur].read(8) as u8;
                }
            }
        }
        Mode::Large => {
            let hs = &ctx.scales.luma_h;
            let vs = &ctx.scales.luma_v;
            let ch = &ctx.scales.chroma_h;
            let cv = &ctx.scales.chroma_v;
            'rows: for my in 0..mbh {
                for mx in 0..mbw {
                    let mut bytes = [0i8; 160];
                    rng.shaped_bytes(&mut bytes);
                    let mut ba =
                        noise_block::<144>(&tables::NOISE_LUMA_M2, &bytes[0..64], amps, false, 5);
                    let mut bb =
                        noise_block::<144>(&tables::NOISE_LUMA_M2, &bytes[64..128], amps, false, 5);
                    let mut c0b = noise_block::<72>(
                        &tables::NOISE_CHROMA0_M2,
                        &bytes[128..160],
                        amps,
                        true,
                        4,
                    );
                    let mut c1b = noise_block::<72>(
                        &tables::NOISE_CHROMA1_M2,
                        &bytes[128..160],
                        amps,
                        true,
                        4,
                    );
                    let yo = (12 * my) * width + 24 * mx;
                    py = decode_block_banded(
                        &mut ba,
                        &q.luma,
                        &mut streams,
                        &mut cur,
                        &tables::SCAN_LUMA_M2,
                        &tables::PART_LUMA_M2,
                        143,
                        py,
                        false,
                    );
                    idct::luma12x12(&ba, hs, vs, &mut out.luma[yo..], width);
                    py = decode_block_banded(
                        &mut bb,
                        &q.luma,
                        &mut streams,
                        &mut cur,
                        &tables::SCAN_LUMA_M2,
                        &tables::PART_LUMA_M2,
                        143,
                        py,
                        false,
                    );
                    idct::luma12x12(&bb, hs, vs, &mut out.luma[yo + 12..], width);
                    let co = (6 * my) * cs + 12 * mx;
                    pc0 = decode_block_banded(
                        &mut c0b,
                        &q.chroma,
                        &mut streams,
                        &mut cur,
                        &tables::SCAN_CHROMA_M2,
                        &tables::PART_CHROMA_M2,
                        71,
                        pc0,
                        false,
                    );
                    idct::chroma12x6(&c0b, ch, cv, &mut out.chroma[0][co..], cs);
                    pc1 = decode_block_banded(
                        &mut c1b,
                        &q.chroma,
                        &mut streams,
                        &mut cur,
                        &tables::SCAN_CHROMA_M2,
                        &tables::PART_CHROMA_M2,
                        71,
                        pc1,
                        false,
                    );
                    idct::chroma12x6(&c1b, ch, cv, &mut out.chroma[1][co..], cs);
                    if pc1 == FAILED {
                        out.complete = false;
                        break 'rows;
                    }
                    if h.side_codes {
                        let v = streams[0].read(16);
                        let i = (my * mbw + mx) * 2;
                        out.side[i] = v as u8;
                        out.side[i + 1] = (v >> 8) as u8;
                    }
                }
            }
        }
    }
    let _ = pc0;
    let mut plane = Plane {
        y: &mut out.luma,
        stride: width,
    };
    let side = SideCodes {
        data: &out.side,
        mbs_x: mbw,
        bytes_per_mb: side_bytes,
    };
    if h.mode == Mode::Large {
        deblock::tile_large(&mut plane, &side, &ctx.weights, 24, 0, 0, mbw, mbh);
    } else {
        deblock::tile_16x8(&mut plane, &side, &ctx.weights, 0, 0, mbw, mbh);
    }
    out
}
