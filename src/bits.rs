//! Big-endian bit reader over one coefficient stream.
//!
//! Streams are read most-significant bit first. Reads past the end of the
//! data see zero bits; the position is tracked in bits so that the decoder
//! can detect a stream that was consumed beyond its length (`docs/format.md`
//! section 6.4).

/// A bit reader over a byte slice.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Current position in bits from the start of `data`.
    pos: u64,
    /// Length of the stream in bits.
    end: u64,
}

impl<'a> BitReader<'a> {
    /// A reader over `data` whose stream is `data.len()` bytes long.
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            end: data.len() as u64 * 8,
        }
    }

    /// Current position in bits.
    #[inline]
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// True once more bits have been consumed than the stream holds.
    #[inline]
    pub fn overrun(&self) -> bool {
        self.pos > self.end
    }

    /// The next 64 bits, MSB first, zero-padded past the end of the data.
    #[inline]
    pub fn peek64(&self) -> u64 {
        let byte = (self.pos >> 3) as usize;
        let shift = (self.pos & 7) as u32;
        if byte + 9 <= self.data.len() {
            let hi = u64::from_be_bytes(self.data[byte..byte + 8].try_into().unwrap());
            if shift == 0 {
                return hi;
            }
            let lo = self.data[byte + 8] as u64;
            return (hi << shift) | (lo >> (8 - shift));
        }
        let mut x: u128 = 0;
        for i in 0..9 {
            x = (x << 8) | self.data.get(byte + i).copied().unwrap_or(0) as u128;
        }
        ((x << shift) >> 8) as u64
    }

    /// The next `n` bits (`n` <= 32) as an unsigned value, without consuming them.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        (self.peek64() >> (64 - n)) as u32
    }

    /// Advance by `n` bits.
    #[inline]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as u64;
    }

    /// Read `n` bits (`n` <= 32) as an unsigned value.
    #[inline]
    pub fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.pos += n as u64;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peeks_across_bytes_and_past_end() {
        let data = [0b1010_0000u8, 0b1111_0000, 0x12];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(3), 0b101);
        assert_eq!(r.peek(8), 0b0000_0111);
        r.skip(8);
        assert_eq!(r.read(16), 0x8090);
        assert!(r.overrun());
        assert_eq!(r.peek(32), 0);
    }

    #[test]
    fn fast_and_slow_paths_agree() {
        let data: Vec<u8> = (0..40u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        for pos in 0..(data.len() as u64 * 8) {
            let r = BitReader {
                data: &data,
                pos,
                end: data.len() as u64 * 8,
            };
            let mut x: u128 = 0;
            for i in 0..9 {
                x = (x << 8) | data.get((pos >> 3) as usize + i).copied().unwrap_or(0) as u128;
            }
            let expect = ((x << (pos & 7)) >> 8) as u64;
            assert_eq!(r.peek64(), expect, "pos {pos}");
        }
    }
}
