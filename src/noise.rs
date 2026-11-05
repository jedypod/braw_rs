//! Pseudo-random coefficient noise (`docs/format.md` section 7).
//!
//! Before a block is decoded, its low-frequency coefficients are filled with
//! shaped pseudo-random values; coded coefficients overwrite them. The
//! generator is xoroshiro128+ seeded per tile from the frame header.

use crate::tables::{NOISE_CASCADE, NoiseSlot};

/// xoroshiro128+ state.
#[derive(Clone, Debug)]
pub struct Rng {
    s0: u64,
    s1: u64,
}

impl Rng {
    /// Seed for the tile at `(col, row)` from the frame's two seed words.
    pub fn for_tile(seed0: u64, seed1: u64, col: u32, row: u32) -> Self {
        let mix = ((col as u64) << 5 | row as u64).wrapping_mul(0x0001_0001_0001_0001);
        let mut rng = Rng {
            s0: seed0,
            s1: seed1 ^ mix,
        };
        rng.next_u64(); // one output is discarded at the start of every tile
        rng
    }

    /// Next 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s0 = self.s0;
        let mut s1 = self.s1;
        let r = s0.wrapping_add(s1);
        s1 ^= s0;
        self.s0 = s0.rotate_left(55) ^ s1 ^ (s1 << 14);
        self.s1 = s1.rotate_left(36);
        r
    }

    /// Fill `out` with the little-endian bytes of `out.len() / 8` outputs,
    /// each already shaped by [`shape`].
    pub fn shaped_bytes(&mut self, out: &mut [i8]) {
        for chunk in out.chunks_exact_mut(8) {
            let v = self.next_u64();
            for (i, b) in chunk.iter_mut().enumerate() {
                *b = shape((v >> (8 * i)) as u8);
            }
        }
    }
}

/// Shape one random byte: the low six bits are folded by a three-step
/// threshold cascade and the sign of the byte is applied.
#[inline]
pub fn shape(b: u8) -> i8 {
    let mut v = (b & NOISE_CASCADE[0]) as i8;
    if v > NOISE_CASCADE[1] as i8 {
        v = v.wrapping_add(NOISE_CASCADE[2] as i8);
    }
    if v > NOISE_CASCADE[3] as i8 {
        v = v.wrapping_add(NOISE_CASCADE[4] as i8);
    }
    if v > NOISE_CASCADE[5] as i8 {
        v = v.wrapping_add(NOISE_CASCADE[6] as i8);
    }
    let s = b as i8;
    if s < 0 {
        v.wrapping_neg()
    } else if s == 0 {
        0
    } else {
        v
    }
}

/// Rounded high half of a 16-bit product with 15 fractional bits.
#[inline]
pub fn mul_q15(a: i16, b: i16) -> i16 {
    (((a as i32 * b as i32) + 0x4000) >> 15) as i16
}

/// Noise amplitudes for one frame, derived from the header noise levels.
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// Four 16-lane luma amplitude vectors.
    pub luma: [[i16; 16]; 4],
    /// Chroma amplitude (all lanes equal).
    pub chroma: i16,
}

impl Amplitudes {
    /// Amplitudes from the header noise levels (`docs/format.md` section 7.2).
    /// `v1` selects the lane patterns of stream versions 1-2.
    pub fn new(luma_level: u16, chroma_level: u16, v1: bool) -> Self {
        let a = ((luma_level as f32 * 0.00390625f32 / 11.9f32) * 256.0f32 * 4.0f32) as i32;
        let d = ((chroma_level as f32 * 0.00390625f32 / 11.9f32) * 256.0f32 * 8.0f32) as i32;
        let a = a as i16;
        let c = a.wrapping_mul(2);
        let pat = |s: &str| -> [i16; 16] {
            let mut v = [0i16; 16];
            for (i, ch) in s.bytes().enumerate() {
                v[i] = if ch == b'c' { c } else { a };
            }
            v
        };
        let luma = if v1 {
            [
                pat("ccccaaaaccccaaaa"),
                pat("cccaaaacaaaaacac"),
                [0; 16],
                [0; 16],
            ]
        } else {
            [
                pat("ccccccaaaccccccc"),
                pat("ccccaaaaccccccaa"),
                pat("ccccccaaccaacccc"),
                pat("aaaaaaaaaaaaaaaa"),
            ]
        };
        Amplitudes {
            luma,
            chroma: d as i16,
        }
    }
}

/// Place noise into a coefficient block: `block[i]` receives the shaped byte
/// `map[i].byte` scaled by amplitude lane `map[i].amp`, shifted left by
/// `shift` before the rounded multiply. Slots without noise are left as they
/// are (callers zero the block first).
pub fn fill(
    block: &mut [i16],
    map: &[NoiseSlot],
    bytes: &[i8],
    amps: &Amplitudes,
    chroma: bool,
    shift: u32,
) {
    for (i, slot) in map.iter().enumerate() {
        if slot.byte == u8::MAX {
            continue;
        }
        let amp = if chroma {
            amps.chroma
        } else {
            amps.luma[(slot.amp >> 4) as usize][(slot.amp & 15) as usize]
        };
        let x = (bytes[slot.byte as usize] as i16) << shift;
        block[i] = mul_q15(x, amp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_folds_and_signs() {
        assert_eq!(shape(0), 0);
        assert_eq!(shape(1), 1);
        assert_eq!(shape(0x3f), 6);
        assert_eq!(shape(0x81), -1);
        assert_eq!(shape(0x80), 0);
        assert_eq!(shape(46), 46 - 45);
        assert_eq!(shape(27), 27 - 27);
    }

    #[test]
    fn mul_q15_rounds() {
        assert_eq!(mul_q15(32, 0x4000), 16);
        assert_eq!(mul_q15(-32, 0x4000), -16);
        assert_eq!(mul_q15(1, 0x4000), 1);
    }

    #[test]
    fn xoroshiro_known_values() {
        let mut r = Rng { s0: 1, s1: 2 };
        assert_eq!(r.next_u64(), 3);
        // after one step: s1' = 2^1 = 3 ; s0' = rotl(1,55) ^ 3 ^ (3<<14)
        let s0 = 1u64.rotate_left(55) ^ 3 ^ (3u64 << 14);
        let s1 = 3u64.rotate_left(36);
        assert_eq!(r.next_u64(), s0.wrapping_add(s1));
    }
}
