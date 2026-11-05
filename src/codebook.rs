//! Prefix codes of the coefficient streams and their lookup tables
//! (`docs/format.md` section 6).
//!
//! A DC difference is coded as a magnitude category followed by that many
//! category bits; an AC symbol is coded as a (run, category) prefix followed
//! by the category bits of the level. The code assignments are in
//! [`codebook_data`](crate::codebook_data).

use crate::bits::BitReader;
use crate::codebook_data::{AC_CODES, AC_EOB, Code, DC_CODES};
use std::sync::OnceLock;

/// Bits of look-ahead used by the DC lookup table (longest DC prefix).
const DC_LOOKUP_BITS: u32 = 12;
/// Bits of look-ahead used by the AC lookup table (longest AC prefix).
const AC_LOOKUP_BITS: u32 = 18;

/// Packed AC lookup entry: `len | run << 8 | category << 16`, or 0 when unused.
/// End of block has category [`EOB_CATEGORY`].
type AcEntry = u32;
const EOB_CATEGORY: u32 = 0xff;

struct Tables {
    dc: Vec<u16>,
    ac: Vec<AcEntry>,
}

fn fill(table: &mut [u32], lookup_bits: u32, code: Code, value: u32) {
    if code.len == 0 {
        return;
    }
    let span = 1usize << (lookup_bits - code.len as u32);
    let start = (code.bits as usize) << (lookup_bits - code.len as u32);
    for e in &mut table[start..start + span] {
        debug_assert_eq!(*e, 0, "overlapping codes");
        *e = value;
    }
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut dc32 = vec![0u32; 1 << DC_LOOKUP_BITS];
        for (cat, code) in DC_CODES.iter().enumerate() {
            fill(
                &mut dc32,
                DC_LOOKUP_BITS,
                *code,
                code.len as u32 | (cat as u32) << 8,
            );
        }
        let mut ac = vec![0u32; 1 << AC_LOOKUP_BITS];
        fill(
            &mut ac,
            AC_LOOKUP_BITS,
            AC_EOB,
            AC_EOB.len as u32 | EOB_CATEGORY << 16,
        );
        for (run, cats) in AC_CODES.iter().enumerate() {
            for (cat, code) in cats.iter().enumerate() {
                fill(
                    &mut ac,
                    AC_LOOKUP_BITS,
                    *code,
                    code.len as u32 | (run as u32) << 8 | (cat as u32) << 16,
                );
            }
        }
        Tables {
            dc: dc32.into_iter().map(|v| v as u16).collect(),
            ac,
        }
    })
}

/// Map `cat` category bits `v` to a signed value: the top bit set means the
/// value is `v` itself, otherwise `v - (2^cat - 1)`.
#[inline]
fn category_value(cat: u32, v: u32) -> i32 {
    if cat == 0 {
        0
    } else if v >> (cat - 1) != 0 {
        v as i32
    } else {
        v as i32 - ((1i32 << cat) - 1)
    }
}

/// Decoded AC symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcSymbol {
    /// End of block.
    Eob,
    /// `run` zero coefficients followed by a coefficient of value `level`
    /// (`level` is 0 only for the sixteen-zeros symbol).
    Coef {
        /// Zero run before the coefficient.
        run: u8,
        /// Coefficient level.
        level: i32,
    },
}

/// Read a DC difference. `None` when the code is invalid or the stream has
/// been consumed past its end by the prefix.
#[inline]
pub fn read_dc(r: &mut BitReader<'_>) -> Option<i32> {
    let e = tables().dc[r.peek(DC_LOOKUP_BITS) as usize];
    let len = (e & 0xff) as u32;
    if len == 0 {
        return None;
    }
    r.skip(len);
    if r.overrun() {
        return None;
    }
    let cat = (e >> 8) as u32;
    let v = r.read(cat);
    Some(category_value(cat, v))
}

/// Read an AC symbol. `None` when the code is invalid or the stream has been
/// consumed past its end.
#[inline]
pub fn read_ac(r: &mut BitReader<'_>) -> Option<AcSymbol> {
    let w = r.peek64();
    let e = tables().ac[(w >> (64 - AC_LOOKUP_BITS)) as usize];
    let len = e & 0xff;
    if len == 0 {
        return None;
    }
    let cat = e >> 16;
    if cat == EOB_CATEGORY {
        r.skip(len);
        if r.overrun() {
            return None;
        }
        return Some(AcSymbol::Eob);
    }
    r.skip(len + cat);
    if r.overrun() {
        return None;
    }
    let v = if cat == 0 {
        0
    } else {
        ((w << len) >> (64 - cat)) as u32
    };
    Some(AcSymbol::Coef {
        run: ((e >> 8) & 0xff) as u8,
        level: category_value(cat, v),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_cover_the_signed_range() {
        for cat in 1..=13u32 {
            let vals: Vec<i32> = (0..1u32 << cat).map(|v| category_value(cat, v)).collect();
            let lo = 1i32 << (cat - 1);
            let hi = (1i32 << cat) - 1;
            for v in &vals {
                assert!((lo..=hi).contains(&v.abs()), "cat {cat} value {v}");
            }
            let mut sorted = vals.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), vals.len());
        }
    }

    #[test]
    fn codes_are_prefix_free() {
        let t = tables();
        assert!(t.ac.iter().filter(|&&e| e != 0).count() > 0);
        // every used entry of a code range maps to the same value
        for cats in AC_CODES.iter() {
            for code in cats {
                if code.len == 0 {
                    continue;
                }
                let start = (code.bits as usize) << (AC_LOOKUP_BITS - code.len as u32);
                let e = t.ac[start];
                assert_eq!(e & 0xff, code.len as u32);
            }
        }
    }

    #[test]
    fn reads_simple_symbols() {
        // DC category 0 ("00"), then AC run 0 level +1 ("00" + "1"), then EOB ("1010").
        let data = [0b0000_1101u8, 0b0000_0000];
        let mut r = BitReader::new(&data);
        assert_eq!(read_dc(&mut r), Some(0));
        assert_eq!(read_ac(&mut r), Some(AcSymbol::Coef { run: 0, level: 1 }));
        assert_eq!(read_ac(&mut r), Some(AcSymbol::Eob));
        // run 0, level -1: "00" + "0"
        let data = [0b0000_0000u8];
        let mut r = BitReader::new(&data);
        assert_eq!(read_ac(&mut r), Some(AcSymbol::Coef { run: 0, level: -1 }));
    }
}
