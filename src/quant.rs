//! Dequantisation steps (`docs/format.md` section 5).
//!
//! Every coefficient is multiplied by a step in 16.16 fixed point; the
//! product is rounded and truncated to 16 bits. Steps come from the
//! quantiser scale, the quantisation matrix and the DC step limits.

use crate::header::{FrameHeader, Mode};
use crate::tables::{
    QUANT_CHROMA_M1, QUANT_CHROMA_M2, QUANT_CHROMA_M3, QUANT_LUMA_M1, QUANT_LUMA_M2, QUANT_LUMA_M3,
};

/// Dequantisation steps of one frame, in the coefficient index order of the
/// transform (`docs/format.md` section 8).
#[derive(Clone, Debug)]
pub struct Quant {
    /// Luma steps (64 entries, or 144 in the large mode).
    pub luma: Vec<i32>,
    /// Chroma steps for one plane (32 entries `4a+b`, or 72 in the large mode).
    pub chroma: Vec<i32>,
    /// Chroma steps in the paired 64-coefficient layout of the classic mode.
    pub chroma_paired: [i32; 64],
}

/// Multiply a level by a 16.16 step and round to a 16-bit coefficient.
#[inline]
pub fn dequant(level: i32, step: i32) -> i16 {
    (level.wrapping_mul(step).wrapping_add(0x8000) >> 16) as i16
}

/// Scale factors of the quantiser index: luma `(q+4)/32`, chroma
/// `max(4, round((q+4)/2))/32`.
fn scales(q: u8) -> (f32, f32) {
    let qs = (q as f32 + 4.0) * 0.03125;
    let mut qc = ((q as f32 + 4.0) * 0.5 + 0.5).floor();
    if qc < 4.0 {
        qc = 4.0;
    }
    (qs, qc * 0.03125)
}

#[inline]
fn fixed(v: f32) -> i32 {
    (v * 65536.0) as i32
}

impl Quant {
    /// Steps for `h`.
    pub fn new(h: &FrameHeader) -> Quant {
        let (qs, qc) = scales(h.qscale);
        let dcl = h.dc_limit_luma as f32 * 0.03125;
        let dcc = h.dc_limit_chroma as f32 * 0.03125;
        if h.mode == Mode::Large {
            let ty = &QUANT_LUMA_M2[144 * h.quant_select_luma as usize..][..144];
            let tc = &QUANT_CHROMA_M2[72 * h.quant_select_chroma as usize..][..72];
            let mut luma = vec![0i32; 144];
            for i in 0..12 {
                for j in 0..12 {
                    let mut f = qs * ty[12 * i + j] as f32;
                    if i == 0 && j == 0 && dcl < f {
                        f = dcl;
                    }
                    luma[i + 12 * j] = fixed(f);
                }
            }
            let mut chroma = vec![0i32; 72];
            for i in 0..6 {
                for j in 0..12 {
                    let mut f = qc * tc[12 * i + j] as f32;
                    if i == 0 && j == 0 && dcc < f {
                        f = dcc;
                    }
                    chroma[i + 6 * j] = fixed(f);
                }
            }
            return Quant {
                luma,
                chroma,
                chroma_paired: [0; 64],
            };
        }
        // 8x8 luma and 4x8 chroma matrices, row-major as stored
        let (ly, lc): (Vec<i16>, Vec<i16>) = match h.mode {
            Mode::Classic => {
                let flat = |m: &[i16], d: i16| {
                    if m.iter().all(|&v| v == 0) {
                        vec![d; m.len()]
                    } else {
                        m.to_vec()
                    }
                };
                (flat(&h.quant_luma, 33), flat(&h.quant_chroma, 33))
            }
            Mode::Banded => (
                QUANT_LUMA_M1[64 * h.quant_select_luma as usize..][..64].to_vec(),
                QUANT_CHROMA_M1[32 * h.quant_select_chroma as usize..][..32].to_vec(),
            ),
            // Rows of 12 entries, of which the first 8 are used.
            Mode::FourColor => {
                let ty = &QUANT_LUMA_M3[96 * h.quant_select_luma as usize..][..96];
                let tc = &QUANT_CHROMA_M3[72 * h.quant_select_chroma as usize..][..72];
                (
                    (0..64).map(|k| ty[12 * (k / 8) + k % 8]).collect(),
                    (0..32).map(|k| tc[12 * (k / 8) + k % 8]).collect(),
                )
            }
            Mode::Large => unreachable!(),
        };
        let mut qy = [0f32; 64];
        for i in 0..8 {
            for j in 0..8 {
                qy[i + 8 * j] = qs * ly[8 * i + j] as f32;
            }
        }
        if dcl < qy[0] {
            qy[0] = dcl;
        }
        let mut qcf = [0f32; 64];
        for i in 0..4 {
            for j in 0..8 {
                let v = qc * lc[8 * i + j] as f32;
                qcf[i + 8 * j] = v;
                qcf[i + 4 + 8 * j] = v;
            }
        }
        if dcc < qcf[0] {
            qcf[0] = dcc;
            qcf[4] = dcc;
        }
        let mut luma: Vec<i32> = qy.iter().map(|&v| fixed(v)).collect();
        if h.mode == Mode::FourColor {
            for (i, q) in luma.iter_mut().enumerate() {
                if i & 7 >= 6 {
                    *q = 0;
                }
            }
        }
        let mut chroma_paired = [0i32; 64];
        for (i, q) in chroma_paired.iter_mut().enumerate() {
            *q = fixed(qcf[i]);
        }
        let chroma: Vec<i32> = (0..32)
            .map(|i| chroma_paired[(i / 4) * 8 + i % 4])
            .collect();
        Quant {
            luma,
            chroma,
            chroma_paired,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequant_rounds_like_q16() {
        assert_eq!(dequant(1, 337920), 5);
        assert_eq!(dequant(-1, 337920), -5);
        assert_eq!(dequant(3, 337920), 15);
        assert_eq!(dequant(10, 337920), 52);
    }

    #[test]
    fn four_colour_matrices_are_rows_of_twelve() {
        // Four matrices each; luma rows 6 and 7 are zero, the 6-wide band.
        assert_eq!(
            (QUANT_LUMA_M3.len(), QUANT_CHROMA_M3.len()),
            (4 * 96, 4 * 72)
        );
        for m in QUANT_LUMA_M3.chunks_exact(96) {
            assert!(m[72..].iter().all(|&v| v == 0), "{m:?}");
            assert!(m[..72].iter().all(|&v| v >= 35), "{m:?}");
        }
        assert!(QUANT_CHROMA_M3.iter().all(|&v| v >= 35));
        // Matrix 0 is flat 35; matrix 1 starts as the SDK's table does.
        assert!(QUANT_LUMA_M3[..72].iter().all(|&v| v == 35));
        assert_eq!(QUANT_LUMA_M3[96..104], [40, 37, 35, 35, 43, 54, 68, 68]);
        assert_eq!(QUANT_CHROMA_M3[72..80], [38, 36, 36, 38, 43, 49, 53, 65]);
    }

    #[test]
    fn scale_formulas() {
        assert_eq!(scales(1), (5.0 * 0.03125, 4.0 * 0.03125));
        assert_eq!(scales(9), (13.0 * 0.03125, 7.0 * 0.03125));
    }
}
