//! Decoding of one tile: macroblock loop, block decoding, noise, transform
//! and the in-tile deblocking (`docs/format.md` sections 5-9).

use crate::bits::BitReader;
use crate::codebook::{AcSymbol, read_ac, read_dc};
use crate::deblock::{self, Plane, SideCodes, Weights};
use crate::header::{FrameHeader, Mode};
use crate::idct;
use crate::noise::{self, Amplitudes, Rng};
use crate::profile::{Clock, Stage};
use crate::quant::{Quant, dequant};
use crate::scale::{Scale, mb_geometry};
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
    /// Decode scale (already [`Scale::effective`]).
    pub scale: Scale,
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
    /// Chroma planes, `chroma_width` x `chroma_height`.
    pub chroma: [Vec<i16>; 2],
    /// Width of the chroma planes.
    pub chroma_width: usize,
    /// Height of the chroma planes.
    pub chroma_height: usize,
    /// Side codes, row-major over the tile's macroblocks.
    pub side: Vec<u8>,
    /// Tile width in luma samples.
    pub width: usize,
    /// Tile height in luma samples.
    pub height: usize,
    /// False when a stream ended early; the remaining macroblocks hold zeros.
    pub complete: bool,
}

impl TileOutput {
    /// The zeroed output of the tile at `(col, row)` at the context's scale.
    pub fn new(ctx: &FrameContext<'_>, col: u32, row: u32) -> TileOutput {
        let h = ctx.header;
        let mbw = (h.tile_widths[col as usize] / h.mb_width()) as usize;
        let mbh = (h.tile_row_height(row) / h.mb_height()) as usize;
        let g = mb_geometry(h.mode, ctx.scale);
        let (width, height) = (mbw * g.luma.0, mbh * g.luma.1);
        let (chroma_width, chroma_height) = (mbw * g.chroma.0, mbh * g.chroma.1);
        TileOutput {
            col,
            row,
            luma: vec![0u16; width * height],
            chroma: [
                vec![0i16; chroma_width * chroma_height],
                vec![0i16; chroma_width * chroma_height],
            ],
            chroma_width,
            chroma_height,
            side: vec![if h.side_codes { 0xff } else { 0 }; mbw * mbh * h.side_bytes()],
            width,
            height,
            complete: true,
        }
    }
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

/// Decode a block of the classic mode through `scan`, which may be shorter
/// than 64 positions and may drop coefficients (255): symbols are parsed
/// but only kept coefficients are stored. Returns the DC value or [`FAILED`].
fn decode_block_scan(
    out: &mut [i16],
    q: &[i32],
    r: &mut BitReader<'_>,
    scan: &[u8],
    pred: i32,
) -> i32 {
    let Some(delta) = read_dc(r) else {
        return FAILED;
    };
    let dc = pred.wrapping_add(delta);
    out[0] = dequant(dc, q[0]);
    let mut k = 0usize;
    loop {
        match read_ac(r) {
            None => return FAILED,
            Some(AcSymbol::Eob) => return dc,
            Some(AcSymbol::Coef { run, level }) => {
                k = (k + run as usize + 1) & 63;
                if let Some(&ci) = scan.get(k) {
                    let ci = ci as usize;
                    if ci != 255 && level != 0 {
                        out[ci] = dequant(level, q[ci]);
                    }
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

/// Readers of the streams of the tile at `(col, row)`.
fn tile_streams<'a>(ctx: &FrameContext<'a>, col: u32, row: u32) -> Vec<BitReader<'a>> {
    let h = ctx.header;
    (0..h.streams as u32)
        .map(|s| {
            let (a, b) = h.stream_range(col, row, s);
            let a = a.min(ctx.picture.len());
            let b = b.clamp(a, ctx.picture.len());
            BitReader::new(&ctx.picture[a..b])
        })
        .collect()
}

/// Decode the tile at `(col, row)`.
pub fn decode_tile(ctx: &FrameContext<'_>, col: u32, row: u32) -> TileOutput {
    let h = ctx.header;
    let mut out = TileOutput::new(ctx, col, row);
    let g = mb_geometry(h.mode, ctx.scale);
    let (mbw, mbh) = (out.width / g.luma.0, out.height / g.luma.1);
    if ctx.scale != Scale::Full {
        let mut streams = tile_streams(ctx, col, row);
        let mut rng = Rng::for_tile(h.seed[0], h.seed[1], col, row);
        match h.mode {
            Mode::Classic => classic_scaled(ctx, &mut out, &mut streams[0], &mut rng, mbw, mbh),
            _ => banded_scaled(ctx, &mut out, &mut streams, &mut rng, mbw, mbh),
        }
        return out;
    }
    let coefficients = tile_coefficients(ctx, col, row);
    transform_tile(ctx, &coefficients, &mut out);
    out
}

/// Coefficient values of one macroblock at the full scale: two luma blocks
/// and the chroma, `docs/format.md` sections 6-7. Classic: two 8x8 luma
/// blocks and one 64-value block holding both 8x4 chroma planes; banded and
/// four-colour: two 8x8 luma blocks and two 8x4 chroma blocks; large: two
/// 12x12 luma blocks and two 12x6 chroma blocks.
pub fn mb_coefficients(mode: Mode) -> usize {
    match mode {
        Mode::Large => 2 * 144 + 2 * 72,
        _ => 192,
    }
}

/// The dequantised coefficients of one tile at the full scale, noise
/// included, before the inverse transform.
pub struct TileCoefficients {
    /// Tile column.
    pub col: u32,
    /// Tile row.
    pub row: u32,
    /// Width in macroblocks.
    pub mbw: usize,
    /// Height in macroblocks.
    pub mbh: usize,
    /// [`mb_coefficients`] values per macroblock, macroblocks row-major.
    pub blocks: Vec<i16>,
    /// Side codes, row-major over the tile's macroblocks.
    pub side: Vec<u8>,
    /// Macroblocks decoded, in row-major order: all of them unless a
    /// stream ended early, in which case the rest hold zeros after the
    /// transform.
    pub decoded: usize,
    /// False when a stream ended early, even in the last macroblock,
    /// which then counts as decoded with the coefficients read before the
    /// end.
    pub complete: bool,
}

/// Entropy-decode and dequantise the tile at `(col, row)` of a full-scale
/// decode, with its coefficient noise, without transforming it.
pub fn tile_coefficients(ctx: &FrameContext<'_>, col: u32, row: u32) -> TileCoefficients {
    let h = ctx.header;
    let mbw = (h.tile_widths[col as usize] / h.mb_width()) as usize;
    let mbh = (h.tile_row_height(row) / h.mb_height()) as usize;
    let n = mb_coefficients(h.mode);
    let side_bytes = h.side_bytes();
    let mut tc = TileCoefficients {
        col,
        row,
        mbw,
        mbh,
        blocks: vec![0i16; mbw * mbh * n],
        side: vec![if h.side_codes { 0xff } else { 0 }; mbw * mbh * side_bytes],
        decoded: mbw * mbh,
        complete: true,
    };
    let mut streams = tile_streams(ctx, col, row);
    let mut rng = Rng::for_tile(h.seed[0], h.seed[1], col, row);
    let amps = ctx.amps;
    let q = ctx.quant;
    let (mut py, mut pc0, mut pc1) = (0i32, 0i32, 0i32);
    let mut cur = 0usize;
    let mut clock = Clock::start();
    let mut mbs = tc.blocks.chunks_exact_mut(n).enumerate();
    match h.mode {
        Mode::Classic => {
            let r = &mut streams[0];
            let ql: &[i32; 64] = q.luma.as_slice().try_into().unwrap();
            let qc = &q.chroma_paired;
            for (i, mb) in &mut mbs {
                let (ba, rest) = mb.split_at_mut(64);
                let (bb, bc) = rest.split_at_mut(64);
                let (ba, bb, bc): (&mut [i16; 64], &mut [i16; 64], &mut [i16; 64]) = (
                    ba.try_into().unwrap(),
                    bb.try_into().unwrap(),
                    bc.try_into().unwrap(),
                );
                let mut bytes = [0i8; 80];
                rng.shaped_bytes(&mut bytes);
                noise::fill(ba, &tables::NOISE_LUMA_V1, &bytes[0..32], amps, false, 5);
                noise::fill(bb, &tables::NOISE_LUMA_V1, &bytes[32..64], amps, false, 5);
                noise::fill(bc, &tables::NOISE_CHROMA_V1, &bytes[64..80], amps, true, 4);
                clock.lap(Stage::Noise);
                py = decode_block_v1(ba, ql, r, &tables::SCAN_LUMA_V1, py, false);
                py = decode_block_v1(bb, ql, r, &tables::SCAN_LUMA_V1, py, false);
                pc0 = decode_block_v1(bc, qc, r, &tables::SCAN_CHROMA_V1, pc0, false);
                pc1 = decode_block_v1(bc, qc, r, &tables::SCAN_CHROMA_V1, pc1, true);
                if pc1 == FAILED {
                    tc.decoded = i + 1;
                    tc.complete = false;
                    break;
                }
                tc.side[i] = r.read(8) as u8;
                clock.lap(Stage::Entropy);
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
            for (i, mb) in &mut mbs {
                let (ba, rest) = mb.split_at_mut(64);
                let (bb, rest) = rest.split_at_mut(64);
                let (c0b, c1b) = rest.split_at_mut(32);
                let mut bytes = [0i8; 160];
                rng.shaped_bytes(&mut bytes);
                noise::fill(ba, &tables::NOISE_LUMA_V3, &bytes[0..64], amps, false, 5);
                noise::fill(bb, &tables::NOISE_LUMA_V3, &bytes[64..128], amps, false, 5);
                noise::fill(
                    c0b,
                    &tables::NOISE_CHROMA0_V3,
                    &bytes[128..160],
                    amps,
                    true,
                    4,
                );
                noise::fill(
                    c1b,
                    &tables::NOISE_CHROMA1_V3,
                    &bytes[128..160],
                    amps,
                    true,
                    4,
                );
                clock.lap(Stage::Noise);
                let mut block = |b: &mut [i16], luma: bool, pred: i32| {
                    let (qv, scan, part, maxpos) = if luma {
                        (&q.luma, scan_y, part_y, 63)
                    } else {
                        (&q.chroma, scan_c, part_c, 31)
                    };
                    decode_block_banded(
                        b,
                        qv,
                        &mut streams,
                        &mut cur,
                        scan,
                        part,
                        maxpos,
                        pred,
                        four,
                    )
                };
                py = block(ba, true, py);
                py = block(bb, true, py);
                pc0 = block(c0b, false, pc0);
                pc1 = block(c1b, false, pc1);
                if py == FAILED || pc1 == FAILED {
                    tc.decoded = i + 1;
                    tc.complete = false;
                    break;
                }
                tc.side[i] = streams[cur].read(8) as u8;
                clock.lap(Stage::Entropy);
            }
        }
        Mode::Large => {
            for (i, mb) in &mut mbs {
                let (ba, rest) = mb.split_at_mut(144);
                let (bb, rest) = rest.split_at_mut(144);
                let (c0b, c1b) = rest.split_at_mut(72);
                let mut bytes = [0i8; 160];
                rng.shaped_bytes(&mut bytes);
                noise::fill(ba, &tables::NOISE_LUMA_M2, &bytes[0..64], amps, false, 5);
                noise::fill(bb, &tables::NOISE_LUMA_M2, &bytes[64..128], amps, false, 5);
                noise::fill(
                    c0b,
                    &tables::NOISE_CHROMA0_M2,
                    &bytes[128..160],
                    amps,
                    true,
                    4,
                );
                noise::fill(
                    c1b,
                    &tables::NOISE_CHROMA1_M2,
                    &bytes[128..160],
                    amps,
                    true,
                    4,
                );
                clock.lap(Stage::Noise);
                let mut block = |b: &mut [i16], luma: bool, pred: i32| {
                    let (qv, scan, part, maxpos) = if luma {
                        (
                            &q.luma,
                            &tables::SCAN_LUMA_M2[..],
                            &tables::PART_LUMA_M2[..],
                            143,
                        )
                    } else {
                        (
                            &q.chroma,
                            &tables::SCAN_CHROMA_M2[..],
                            &tables::PART_CHROMA_M2[..],
                            71,
                        )
                    };
                    decode_block_banded(
                        b,
                        qv,
                        &mut streams,
                        &mut cur,
                        scan,
                        part,
                        maxpos,
                        pred,
                        false,
                    )
                };
                py = block(ba, true, py);
                py = block(bb, true, py);
                pc0 = block(c0b, false, pc0);
                pc1 = block(c1b, false, pc1);
                if pc1 == FAILED {
                    tc.decoded = i + 1;
                    tc.complete = false;
                    break;
                }
                if h.side_codes {
                    let v = streams[0].read(16);
                    tc.side[2 * i] = v as u8;
                    tc.side[2 * i + 1] = (v >> 8) as u8;
                }
                clock.lap(Stage::Entropy);
            }
        }
    }
    let _ = (py, pc0);
    tc
}

/// Inverse-transform the decoded macroblocks of a tile's coefficients into
/// `out` (sized for the tile, zeroed) and deblock the tile's interior.
pub fn transform_tile(ctx: &FrameContext<'_>, tc: &TileCoefficients, out: &mut TileOutput) {
    let h = ctx.header;
    let mut clock = Clock::start();
    let n = mb_coefficients(h.mode);
    let (mbw, mbh) = (tc.mbw, tc.mbh);
    let width = out.width;
    let cs = out.chroma_width;
    for (i, mb) in tc.blocks.chunks_exact(n).take(tc.decoded).enumerate() {
        let (my, mx) = (i / mbw, i % mbw);
        match h.mode {
            Mode::Classic => {
                let yo = (8 * my) * width + 16 * mx;
                idct::luma8x8_v1(mb[..64].try_into().unwrap(), &mut out.luma[yo..], width);
                idct::luma8x8_v1(
                    mb[64..128].try_into().unwrap(),
                    &mut out.luma[yo + 8..],
                    width,
                );
                let co = (4 * my) * cs + 8 * mx;
                let (c0, c1) = out.chroma.split_at_mut(1);
                idct::chroma8x4x2_v1(
                    mb[128..].try_into().unwrap(),
                    &mut c0[0][co..],
                    &mut c1[0][co..],
                    cs,
                );
            }
            Mode::Banded | Mode::FourColor => {
                let rs: &[f32; 8] = ctx.scales.luma_h[..8].try_into().unwrap();
                let cs8: &[f32; 8] = ctx.scales.luma_v[..8].try_into().unwrap();
                let s8: &[f32; 8] = ctx.scales.chroma_h[..8].try_into().unwrap();
                let t4: &[f32; 4] = ctx.scales.chroma_v[..4].try_into().unwrap();
                let yo = (8 * my) * width + 16 * mx;
                idct::luma8x8_v5(
                    mb[..64].try_into().unwrap(),
                    rs,
                    cs8,
                    &mut out.luma[yo..],
                    width,
                );
                idct::luma8x8_v5(
                    mb[64..128].try_into().unwrap(),
                    rs,
                    cs8,
                    &mut out.luma[yo + 8..],
                    width,
                );
                let co = (4 * my) * cs + 8 * mx;
                for (p, b) in mb[128..].chunks_exact(32).enumerate() {
                    idct::chroma8x4_v5(b.try_into().unwrap(), s8, t4, &mut out.chroma[p][co..], cs);
                }
            }
            Mode::Large => {
                let sc = &ctx.scales;
                let yo = (12 * my) * width + 24 * mx;
                idct::luma12x12(
                    mb[..144].try_into().unwrap(),
                    &sc.luma_h,
                    &sc.luma_v,
                    &mut out.luma[yo..],
                    width,
                );
                idct::luma12x12(
                    mb[144..288].try_into().unwrap(),
                    &sc.luma_h,
                    &sc.luma_v,
                    &mut out.luma[yo + 12..],
                    width,
                );
                let co = (6 * my) * cs + 12 * mx;
                for (p, b) in mb[288..].chunks_exact(72).enumerate() {
                    idct::chroma12x6(
                        b.try_into().unwrap(),
                        &sc.chroma_h,
                        &sc.chroma_v,
                        &mut out.chroma[p][co..],
                        cs,
                    );
                }
            }
        }
    }
    clock.lap(Stage::Transform);
    out.side.copy_from_slice(&tc.side);
    out.complete = tc.complete;
    let side = SideCodes {
        data: &out.side,
        mbs_x: mbw,
        bytes_per_mb: h.side_bytes(),
    };
    let mut plane = Plane {
        y: &mut out.luma,
        stride: width,
    };
    if h.mode == Mode::Large {
        deblock::tile_large(&mut plane, &side, &ctx.weights, 24, 0, 0, mbw, mbh);
    } else {
        deblock::tile_16x8(&mut plane, &side, &ctx.weights, 0, 0, mbw, mbh);
    }
    clock.lap(Stage::TileDeblock);
}

/// Decode the macroblocks of a classic-mode tile at a reduced scale
/// (`docs/format.md` section 8.4). The reduced scales are not deblocked.
fn classic_scaled(
    ctx: &FrameContext<'_>,
    out: &mut TileOutput,
    r: &mut BitReader<'_>,
    rng: &mut Rng,
    mbw: usize,
    mbh: usize,
) {
    let scale = ctx.scale;
    let amps = ctx.amps;
    let q = ctx.quant;
    let ql: &[i32; 64] = q.luma.as_slice().try_into().unwrap();
    let qc: &[i32; 32] = q.chroma.as_slice().try_into().unwrap();
    let g = mb_geometry(Mode::Classic, scale);
    let (lw, lh) = g.luma;
    let (cw, ch) = g.chroma;
    let width = out.width;
    let cs = out.chroma_width;
    let eighth = scale == Scale::Eighth;
    let (mut py, mut pc0, mut pc1) = (0i32, 0i32, 0i32);
    'rows: for my in 0..mbh {
        for mx in 0..mbw {
            // The eighth scale draws no luma noise: six random words per
            // macroblock instead of ten, the chroma noise being the last two.
            let mut bytes = [0i8; 80];
            let n = if eighth { 48 } else { 80 };
            rng.shaped_bytes(&mut bytes[..n]);
            let cbytes = if eighth {
                &bytes[32..48]
            } else {
                &bytes[64..80]
            };
            let mut blocks = [[0i16; 64]; 2];
            if !eighth {
                blocks[0] =
                    noise_block::<64>(&tables::NOISE_LUMA_V1, &bytes[0..32], amps, false, 5);
                blocks[1] =
                    noise_block::<64>(&tables::NOISE_LUMA_V1, &bytes[32..64], amps, false, 5);
            }
            let yo = (lh * my) * width + lw * mx;
            for (i, b) in blocks.iter_mut().enumerate() {
                py = decode_block_v1(b, ql, r, &tables::SCAN_LUMA_V1, py, false);
                let dst = &mut out.luma[yo + i * (lw / 2)..];
                match scale {
                    Scale::Half => idct::luma8x8_to4x4_v1(b, dst, width),
                    Scale::Quarter => idct::luma8x8_to2x2_v1(b, dst, width),
                    _ => dst[0] = idct::luma8x8_to1x1_v1(b[0]),
                }
            }
            let co = (ch * my) * cs + cw * mx;
            let (c0, c1) = out.chroma.split_at_mut(1);
            let (c0, c1) = (&mut c0[0][co..], &mut c1[0][co..]);
            if scale == Scale::Half {
                // chroma keeps its full resolution: same as the full scale
                let mut bc = noise_block::<64>(&tables::NOISE_CHROMA_V1, cbytes, amps, true, 4);
                pc0 = decode_block_v1(
                    &mut bc,
                    &q.chroma_paired,
                    r,
                    &tables::SCAN_CHROMA_V1,
                    pc0,
                    false,
                );
                pc1 = decode_block_v1(
                    &mut bc,
                    &q.chroma_paired,
                    r,
                    &tables::SCAN_CHROMA_V1,
                    pc1,
                    true,
                );
                idct::chroma8x4x2_v1(&bc, c0, c1, cs);
            } else {
                let scan: &[u8] = if eighth {
                    &tables::SCAN_CHROMA_V1_EIGHTH
                } else {
                    &tables::SCAN_CHROMA_V1_SINGLE
                };
                let mut b0 =
                    noise_block::<32>(&tables::NOISE_CHROMA0_V1_REDUCED, cbytes, amps, true, 4);
                let mut b1 =
                    noise_block::<32>(&tables::NOISE_CHROMA1_V1_REDUCED, cbytes, amps, true, 4);
                pc0 = decode_block_scan(&mut b0, qc, r, scan, pc0);
                pc1 = decode_block_scan(&mut b1, qc, r, scan, pc1);
                if eighth {
                    idct::chroma8x4_to1x2_v1(&b0, c0);
                    idct::chroma8x4_to1x2_v1(&b1, c1);
                } else {
                    idct::chroma8x4_to4x2_v1(&b0, c0, cs);
                    idct::chroma8x4_to4x2_v1(&b1, c1, cs);
                }
            }
            if pc1 == FAILED {
                out.complete = false;
                break 'rows;
            }
            r.read(8); // side code, unused at the reduced scales
        }
    }
    let _ = pc0;
}

/// Steps of the low-frequency `n` x `m` corner of a block whose rows (index
/// `a`) are `w` coefficients apart, in the compact order `m*a + b`.
fn compact_steps(full: &[i32], w: usize, n: usize, m: usize) -> Vec<i32> {
    let mut v = vec![0i32; n * m];
    for a in 0..n {
        for b in 0..m {
            v[m * a + b] = full[w * a + b];
        }
    }
    v
}

/// Block sizes and constants of one layout at one reduced scale.
struct Reduced {
    /// Luma block side.
    n: usize,
    /// Chroma block size along the long and short axis.
    ca: usize,
    cb: usize,
    /// Transform scales: luma first and second pass, chroma long and short axis.
    sa: Vec<f32>,
    sb: Vec<f32>,
    sc: Vec<f32>,
    sd: Vec<f32>,
}

impl Reduced {
    fn new(mode: Mode, scale: Scale) -> Reduced {
        // steps below the full transform; the four-colour layout starts one
        // step further down the scale records
        let level = match scale {
            Scale::Full => 0,
            Scale::Half => 1,
            Scale::Quarter => 2,
            Scale::Eighth => 3,
        };
        let (rec, start) = match mode {
            Mode::Large => (2, 0),
            Mode::FourColor => (3, 1),
            _ => (1, 0),
        };
        let off = 48 * rec + 12 * (level + start);
        let (n, ca, cb) = if mode == Mode::Large {
            [(12, 12, 6), (8, 8, 4), (4, 4, 2), (2, 2, 1)][level]
        } else {
            [(8, 8, 4), (4, 4, 2), (2, 2, 1), (1, 1, 1)][level]
        };
        let take = |t: &[f32], k: usize| t[off..off + k].to_vec();
        Reduced {
            n,
            ca,
            cb,
            sa: take(&tables::SCALE_A, n),
            sb: take(&tables::SCALE_B, n),
            sc: take(&tables::SCALE_C, ca),
            sd: take(&tables::SCALE_D, cb),
        }
    }
}

/// Decode the macroblocks of a banded, four-colour or large tile at a
/// reduced scale (`docs/format.md` section 8.4): only the low-frequency
/// corner of every block is decoded and transformed with a shorter kernel.
fn banded_scaled(
    ctx: &FrameContext<'_>,
    out: &mut TileOutput,
    streams: &mut [BitReader<'_>],
    rng: &mut Rng,
    mbw: usize,
    mbh: usize,
) {
    let h = ctx.header;
    let mode = h.mode;
    let amps = ctx.amps;
    let large = mode == Mode::Large;
    let r = Reduced::new(mode, ctx.scale);
    let (n, ca, cb) = (r.n, r.ca, r.cb);
    let (scan_y, scan_c): (&[u8], &[u8]) = match n {
        8 => (&tables::SCAN_LUMA_V3, &tables::SCAN_CHROMA_V3),
        4 => (&tables::SCAN_LUMA_R4, &tables::SCAN_CHROMA_R4X2),
        _ => (&tables::SCAN_LUMA_R2, &tables::SCAN_CHROMA_R2X1),
    };
    let (part_y, part_c): (&[u8], &[u8]) = match mode {
        Mode::Banded => (&tables::PART_LUMA_V3, &tables::PART_CHROMA_V3),
        Mode::FourColor => (&tables::PART_LUMA_M3, &tables::PART_CHROMA_M3),
        _ => (&tables::PART_LUMA_M2, &tables::PART_CHROMA_M2),
    };
    // a coefficient at the last kept position ends the block, except in the
    // banded layout where the next symbol is read and found out of range
    let last_ends = mode != Mode::Banded;
    let (full_w, full_cb) = if large { (12, 6) } else { (8, 4) };
    let ql = compact_steps(&ctx.quant.luma, full_w, n, n);
    let qc = compact_steps(&ctx.quant.chroma, full_cb, ca, cb);
    // Noise placement per block size. 8x8 and 8x4 blocks (large layout,
    // half scale) use the placement of the banded layout at full scale.
    // 2x2 blocks draw twelve generator outputs per macroblock, the others
    // twenty; unused outputs are drawn all the same.
    let (noise_y, noise_c): ([&[NoiseSlot]; 2], [&[NoiseSlot]; 2]) = match n {
        8 => (
            [&tables::NOISE_LUMA_V3, &tables::NOISE_LUMA_V3],
            [&tables::NOISE_CHROMA0_V3, &tables::NOISE_CHROMA1_V3],
        ),
        4 => (
            [&tables::NOISE_LUMA_R4, &tables::NOISE_LUMA_R4],
            [&tables::NOISE_CHROMA0_R4, &tables::NOISE_CHROMA1_R4],
        ),
        _ => (
            [&tables::NOISE_LUMA0_R2, &tables::NOISE_LUMA1_R2],
            [&tables::NOISE_CHROMA0_R2, &tables::NOISE_CHROMA1_R2],
        ),
    };
    let narrow = n == 2;
    let g = mb_geometry(mode, ctx.scale);
    let width = out.width;
    let cs = out.chroma_width;
    let mut py = 0i32;
    let mut pc = [0i32; 2];
    let mut cur = 0usize;
    'rows: for my in 0..mbh {
        for mx in 0..mbw {
            let mut bytes = [0i8; 160];
            rng.shaped_bytes(&mut bytes[..if narrow { 96 } else { 160 }]);
            let yo = (g.luma.1 * my) * width + g.luma.0 * mx;
            for (i, map) in noise_y.iter().enumerate() {
                let src = if narrow {
                    &bytes[..32]
                } else {
                    &bytes[64 * i..64 * i + 64]
                };
                let mut b = [0i16; 64];
                noise::fill(&mut b[..n * n], map, src, amps, false, 5);
                py = decode_block_banded(
                    &mut b,
                    &ql,
                    streams,
                    &mut cur,
                    scan_y,
                    part_y,
                    n * n - 1,
                    py,
                    last_ends,
                );
                idct::luma_reduced(&b, n, &r.sa, &r.sb, &mut out.luma[yo + i * n..], width);
            }
            let co = (g.chroma.1 * my) * cs + g.chroma.0 * mx;
            for (p, map) in noise_c.iter().enumerate() {
                let src = if narrow {
                    &bytes[64..80]
                } else {
                    &bytes[128..160]
                };
                let mut b = [0i16; 32];
                noise::fill(&mut b[..ca * cb], map, src, amps, true, 4);
                pc[p] = decode_block_banded(
                    &mut b,
                    &qc,
                    streams,
                    &mut cur,
                    scan_c,
                    part_c,
                    ca * cb - 1,
                    pc[p],
                    last_ends,
                );
                idct::chroma_reduced(&b, ca, cb, &r.sc, &r.sd, &mut out.chroma[p][co..], cs);
            }
            if py == FAILED || pc[1] == FAILED {
                out.complete = false;
                break 'rows;
            }
            if large {
                if h.side_codes {
                    let v = streams[0].read(16);
                    let i = (my * mbw + mx) * 2;
                    out.side[i] = v as u8;
                    out.side[i + 1] = (v >> 8) as u8;
                }
            } else {
                streams[cur].read(8); // side code, unused at the reduced scales
            }
        }
    }
    if large && n == 8 {
        // the half scale of the large layout keeps the deblocking filter,
        // on its 16x8 macroblocks
        let mut plane = Plane {
            y: &mut out.luma,
            stride: width,
        };
        let side = SideCodes {
            data: &out.side,
            mbs_x: mbw,
            bytes_per_mb: 2,
        };
        deblock::tile_large(&mut plane, &side, &ctx.weights, 16, 0, 0, mbw, mbh);
    }
}
