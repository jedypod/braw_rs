//! Entropy-coding codebooks of the coefficient streams. See `docs/format.md` section 6.
//!
//! This file is generated; do not edit by hand.

/// A prefix code: the code value (MSB first) and its length in bits; length 0 = unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Code {
    /// Code bits, right-aligned.
    pub bits: u32,
    /// Number of bits.
    pub len: u8,
}

/// DC difference prefix codes by magnitude category (index = category 0..=14).
pub const DC_CODES: [Code; 15] = [
    Code { bits: 0b00, len: 2 }, // category 0
    Code {
        bits: 0b010,
        len: 3,
    }, // category 1
    Code {
        bits: 0b011,
        len: 3,
    }, // category 2
    Code {
        bits: 0b100,
        len: 3,
    }, // category 3
    Code {
        bits: 0b101,
        len: 3,
    }, // category 4
    Code {
        bits: 0b110,
        len: 3,
    }, // category 5
    Code {
        bits: 0b11100,
        len: 5,
    }, // category 6
    Code {
        bits: 0b11101,
        len: 5,
    }, // category 7
    Code {
        bits: 0b111110,
        len: 6,
    }, // category 8
    Code {
        bits: 0b111111110100,
        len: 12,
    }, // category 9
    Code {
        bits: 0b111111110101,
        len: 12,
    }, // category 10
    Code {
        bits: 0b111111110111,
        len: 12,
    }, // category 11
    Code {
        bits: 0b111111101101,
        len: 12,
    }, // category 12
    Code {
        bits: 0b11110,
        len: 5,
    }, // category 13
    Code { bits: 0, len: 0 },    // category 14: not coded
];

/// End-of-block code.
pub const AC_EOB: Code = Code {
    bits: 0b1010,
    len: 4,
};

/// AC run/level prefix codes: `AC_CODES[run][category]` for runs 0..=15 and magnitude
/// categories 0..=12. Category 0 exists only for run 15 (sixteen zero coefficients).
pub const AC_CODES: [[Code; 13]; 16] = [
    [
        Code { bits: 0, len: 0 },
        Code { bits: 0b00, len: 2 },
        Code { bits: 0b01, len: 2 },
        Code {
            bits: 0b100,
            len: 3,
        },
        Code {
            bits: 0b1011,
            len: 4,
        },
        Code {
            bits: 0b11010,
            len: 5,
        },
        Code {
            bits: 0b1111000,
            len: 7,
        },
        Code {
            bits: 0b11111000,
            len: 8,
        },
        Code {
            bits: 0b1111110110,
            len: 10,
        },
        Code {
            bits: 0b111111110100,
            len: 12,
        },
        Code {
            bits: 0b111111110101,
            len: 12,
        },
        Code {
            bits: 0b111111110111,
            len: 12,
        },
        Code {
            bits: 0b111111101101,
            len: 12,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1100,
            len: 4,
        },
        Code {
            bits: 0b11011,
            len: 5,
        },
        Code {
            bits: 0b1111001,
            len: 7,
        },
        Code {
            bits: 0b111110110,
            len: 9,
        },
        Code {
            bits: 0b111111101100,
            len: 12,
        },
        Code {
            bits: 0b1111111110000100,
            len: 16,
        },
        Code {
            bits: 0b1111111110000101,
            len: 16,
        },
        Code {
            bits: 0b1111111110000110,
            len: 16,
        },
        Code {
            bits: 0b1111111110000111,
            len: 16,
        },
        Code {
            bits: 0b1111111110001000,
            len: 16,
        },
        Code {
            bits: 0b111111111010110101,
            len: 18,
        },
        Code {
            bits: 0b111111111010110110,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b11100,
            len: 5,
        },
        Code {
            bits: 0b11111001,
            len: 8,
        },
        Code {
            bits: 0b1111110111,
            len: 10,
        },
        Code {
            bits: 0b1111111011100,
            len: 13,
        },
        Code {
            bits: 0b1111111110001001,
            len: 16,
        },
        Code {
            bits: 0b1111111110001010,
            len: 16,
        },
        Code {
            bits: 0b1111111110001011,
            len: 16,
        },
        Code {
            bits: 0b1111111110001100,
            len: 16,
        },
        Code {
            bits: 0b1111111110001101,
            len: 16,
        },
        Code {
            bits: 0b1111111110001110,
            len: 16,
        },
        Code {
            bits: 0b111111111010110111,
            len: 18,
        },
        Code {
            bits: 0b111111111011010101,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b111010,
            len: 6,
        },
        Code {
            bits: 0b111110111,
            len: 9,
        },
        Code {
            bits: 0b1111111011101,
            len: 13,
        },
        Code {
            bits: 0b1111111110001111,
            len: 16,
        },
        Code {
            bits: 0b1111111110010000,
            len: 16,
        },
        Code {
            bits: 0b1111111110010001,
            len: 16,
        },
        Code {
            bits: 0b1111111110010010,
            len: 16,
        },
        Code {
            bits: 0b1111111110010011,
            len: 16,
        },
        Code {
            bits: 0b1111111110010100,
            len: 16,
        },
        Code {
            bits: 0b1111111110010101,
            len: 16,
        },
        Code {
            bits: 0b111111111011010110,
            len: 18,
        },
        Code {
            bits: 0b111111111011010111,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b111011,
            len: 6,
        },
        Code {
            bits: 0b1111111000,
            len: 10,
        },
        Code {
            bits: 0b1111111110010110,
            len: 16,
        },
        Code {
            bits: 0b1111111110010111,
            len: 16,
        },
        Code {
            bits: 0b1111111110011000,
            len: 16,
        },
        Code {
            bits: 0b1111111110011001,
            len: 16,
        },
        Code {
            bits: 0b1111111110011010,
            len: 16,
        },
        Code {
            bits: 0b1111111110011011,
            len: 16,
        },
        Code {
            bits: 0b1111111110011100,
            len: 16,
        },
        Code {
            bits: 0b1111111110011101,
            len: 16,
        },
        Code {
            bits: 0b111111111011110101,
            len: 18,
        },
        Code {
            bits: 0b111111111011110110,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1111010,
            len: 7,
        },
        Code {
            bits: 0b1111111011110,
            len: 13,
        },
        Code {
            bits: 0b1111111110011110,
            len: 16,
        },
        Code {
            bits: 0b1111111110011111,
            len: 16,
        },
        Code {
            bits: 0b1111111110100000,
            len: 16,
        },
        Code {
            bits: 0b1111111110100001,
            len: 16,
        },
        Code {
            bits: 0b1111111110100010,
            len: 16,
        },
        Code {
            bits: 0b1111111110100011,
            len: 16,
        },
        Code {
            bits: 0b1111111110100100,
            len: 16,
        },
        Code {
            bits: 0b1111111110100101,
            len: 16,
        },
        Code {
            bits: 0b111111111011110111,
            len: 18,
        },
        Code {
            bits: 0b111111111100011001,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1111011,
            len: 7,
        },
        Code {
            bits: 0b111111110110,
            len: 12,
        },
        Code {
            bits: 0b1111111110100110,
            len: 16,
        },
        Code {
            bits: 0b1111111110100111,
            len: 16,
        },
        Code {
            bits: 0b1111111110101000,
            len: 16,
        },
        Code {
            bits: 0b1111111110101001,
            len: 16,
        },
        Code {
            bits: 0b1111111110101010,
            len: 16,
        },
        Code {
            bits: 0b1111111110101011,
            len: 16,
        },
        Code {
            bits: 0b1111111110101100,
            len: 16,
        },
        Code {
            bits: 0b111111111010110100,
            len: 18,
        },
        Code {
            bits: 0b111111111100011010,
            len: 18,
        },
        Code {
            bits: 0b111111111100011011,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b11111010,
            len: 8,
        },
        Code {
            bits: 0b1111111011111,
            len: 13,
        },
        Code {
            bits: 0b1111111110101110,
            len: 16,
        },
        Code {
            bits: 0b1111111110101111,
            len: 16,
        },
        Code {
            bits: 0b1111111110110000,
            len: 16,
        },
        Code {
            bits: 0b1111111110110001,
            len: 16,
        },
        Code {
            bits: 0b1111111110110010,
            len: 16,
        },
        Code {
            bits: 0b1111111110110011,
            len: 16,
        },
        Code {
            bits: 0b1111111110110100,
            len: 16,
        },
        Code {
            bits: 0b111111111011010100,
            len: 18,
        },
        Code {
            bits: 0b111111111100111101,
            len: 18,
        },
        Code {
            bits: 0b111111111100111110,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b111111000,
            len: 9,
        },
        Code {
            bits: 0b111111111000000,
            len: 15,
        },
        Code {
            bits: 0b1111111110110110,
            len: 16,
        },
        Code {
            bits: 0b1111111110110111,
            len: 16,
        },
        Code {
            bits: 0b1111111110111000,
            len: 16,
        },
        Code {
            bits: 0b1111111110111001,
            len: 16,
        },
        Code {
            bits: 0b1111111110111010,
            len: 16,
        },
        Code {
            bits: 0b1111111110111011,
            len: 16,
        },
        Code {
            bits: 0b1111111110111100,
            len: 16,
        },
        Code {
            bits: 0b111111111011110100,
            len: 18,
        },
        Code {
            bits: 0b111111111100111111,
            len: 18,
        },
        Code {
            bits: 0b111111111101100001,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b111111001,
            len: 9,
        },
        Code {
            bits: 0b1111111110111110,
            len: 16,
        },
        Code {
            bits: 0b1111111110111111,
            len: 16,
        },
        Code {
            bits: 0b1111111111000000,
            len: 16,
        },
        Code {
            bits: 0b1111111111000001,
            len: 16,
        },
        Code {
            bits: 0b1111111111000010,
            len: 16,
        },
        Code {
            bits: 0b1111111111000011,
            len: 16,
        },
        Code {
            bits: 0b1111111111000100,
            len: 16,
        },
        Code {
            bits: 0b1111111111000101,
            len: 16,
        },
        Code {
            bits: 0b111111111100011000,
            len: 18,
        },
        Code {
            bits: 0b111111111101100010,
            len: 18,
        },
        Code {
            bits: 0b111111111101100011,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b111111010,
            len: 9,
        },
        Code {
            bits: 0b1111111111000111,
            len: 16,
        },
        Code {
            bits: 0b1111111111001000,
            len: 16,
        },
        Code {
            bits: 0b1111111111001001,
            len: 16,
        },
        Code {
            bits: 0b1111111111001010,
            len: 16,
        },
        Code {
            bits: 0b1111111111001011,
            len: 16,
        },
        Code {
            bits: 0b1111111111001100,
            len: 16,
        },
        Code {
            bits: 0b1111111111001101,
            len: 16,
        },
        Code {
            bits: 0b1111111111001110,
            len: 16,
        },
        Code {
            bits: 0b111111111100111100,
            len: 18,
        },
        Code {
            bits: 0b111111111110000101,
            len: 18,
        },
        Code {
            bits: 0b111111111110000110,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1111111001,
            len: 10,
        },
        Code {
            bits: 0b1111111111010000,
            len: 16,
        },
        Code {
            bits: 0b1111111111010001,
            len: 16,
        },
        Code {
            bits: 0b1111111111010010,
            len: 16,
        },
        Code {
            bits: 0b1111111111010011,
            len: 16,
        },
        Code {
            bits: 0b1111111111010100,
            len: 16,
        },
        Code {
            bits: 0b1111111111010101,
            len: 16,
        },
        Code {
            bits: 0b1111111111010110,
            len: 16,
        },
        Code {
            bits: 0b1111111111010111,
            len: 16,
        },
        Code {
            bits: 0b111111111101100000,
            len: 18,
        },
        Code {
            bits: 0b111111111110000111,
            len: 18,
        },
        Code {
            bits: 0b111111111110101001,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1111111010,
            len: 10,
        },
        Code {
            bits: 0b1111111111011001,
            len: 16,
        },
        Code {
            bits: 0b1111111111011010,
            len: 16,
        },
        Code {
            bits: 0b1111111111011011,
            len: 16,
        },
        Code {
            bits: 0b1111111111011100,
            len: 16,
        },
        Code {
            bits: 0b1111111111011101,
            len: 16,
        },
        Code {
            bits: 0b1111111111011110,
            len: 16,
        },
        Code {
            bits: 0b1111111111011111,
            len: 16,
        },
        Code {
            bits: 0b1111111111100000,
            len: 16,
        },
        Code {
            bits: 0b111111111110000100,
            len: 18,
        },
        Code {
            bits: 0b111111111110101010,
            len: 18,
        },
        Code {
            bits: 0b111111111110101011,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b11111111000,
            len: 11,
        },
        Code {
            bits: 0b1111111111100010,
            len: 16,
        },
        Code {
            bits: 0b1111111111100011,
            len: 16,
        },
        Code {
            bits: 0b1111111111100100,
            len: 16,
        },
        Code {
            bits: 0b1111111111100101,
            len: 16,
        },
        Code {
            bits: 0b1111111111100110,
            len: 16,
        },
        Code {
            bits: 0b1111111111100111,
            len: 16,
        },
        Code {
            bits: 0b1111111111101000,
            len: 16,
        },
        Code {
            bits: 0b1111111111101001,
            len: 16,
        },
        Code {
            bits: 0b111111111110101000,
            len: 18,
        },
        Code {
            bits: 0b111111111111010001,
            len: 18,
        },
        Code {
            bits: 0b111111111111010010,
            len: 18,
        },
    ],
    [
        Code { bits: 0, len: 0 },
        Code {
            bits: 0b1111111111101011,
            len: 16,
        },
        Code {
            bits: 0b1111111111101100,
            len: 16,
        },
        Code {
            bits: 0b1111111111101101,
            len: 16,
        },
        Code {
            bits: 0b1111111111101110,
            len: 16,
        },
        Code {
            bits: 0b1111111111101111,
            len: 16,
        },
        Code {
            bits: 0b1111111111110000,
            len: 16,
        },
        Code {
            bits: 0b1111111111110001,
            len: 16,
        },
        Code {
            bits: 0b1111111111110010,
            len: 16,
        },
        Code {
            bits: 0b1111111111110011,
            len: 16,
        },
        Code {
            bits: 0b111111111111010000,
            len: 18,
        },
        Code {
            bits: 0b111111111111010011,
            len: 18,
        },
        Code {
            bits: 0b111111111111111001,
            len: 18,
        },
    ],
    [
        Code {
            bits: 0b11111111001,
            len: 11,
        },
        Code {
            bits: 0b1111111111110101,
            len: 16,
        },
        Code {
            bits: 0b1111111111110110,
            len: 16,
        },
        Code {
            bits: 0b1111111111110111,
            len: 16,
        },
        Code {
            bits: 0b1111111111111000,
            len: 16,
        },
        Code {
            bits: 0b1111111111111001,
            len: 16,
        },
        Code {
            bits: 0b1111111111111010,
            len: 16,
        },
        Code {
            bits: 0b1111111111111011,
            len: 16,
        },
        Code {
            bits: 0b1111111111111100,
            len: 16,
        },
        Code {
            bits: 0b1111111111111101,
            len: 16,
        },
        Code {
            bits: 0b111111111111111000,
            len: 18,
        },
        Code {
            bits: 0b111111111111111010,
            len: 18,
        },
        Code {
            bits: 0b111111111111111011,
            len: 18,
        },
    ],
];
