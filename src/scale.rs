//! Decode scales: the coded picture can be decoded at full, half, quarter or
//! eighth resolution straight from the coefficients (`docs/format.md`
//! section 8.4).

use crate::header::Mode;

/// Resolution at which a frame is decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Scale {
    /// Every coded sample.
    #[default]
    Full,
    /// Half the coded width and height (two thirds in the large layout).
    Half,
    /// A quarter of the coded width and height (a third in the large layout).
    Quarter,
    /// An eighth of the coded width and height (a sixth in the large
    /// layout). The banded and four-colour layouts have no eighth scale and
    /// decode the quarter scale instead.
    Eighth,
}

impl Scale {
    /// Size of the luma plane relative to the coded picture in `mode`, as
    /// `(numerator, denominator)`: 1/2, 1/4, 1/8 in general; 2/3, 1/3, 1/6
    /// in the large layout, whose 12-sample blocks shrink to 8, 4 and 2.
    pub fn ratio(self, mode: Mode) -> (u32, u32) {
        match (self.effective(mode), mode) {
            (Scale::Full, _) => (1, 1),
            (Scale::Half, Mode::Large) => (2, 3),
            (Scale::Quarter, Mode::Large) => (1, 3),
            (Scale::Eighth, Mode::Large) => (1, 6),
            (Scale::Half, _) => (1, 2),
            (Scale::Quarter, _) => (1, 4),
            (Scale::Eighth, _) => (1, 8),
        }
    }

    /// Scale a length or position of the coded picture (a crop rectangle,
    /// say) to this scale, rounding down.
    pub fn apply(self, mode: Mode, v: u32) -> u32 {
        let (n, d) = self.ratio(mode);
        v * n / d
    }

    /// The scale actually decoded for `mode`.
    pub fn effective(self, mode: Mode) -> Scale {
        match (self, mode) {
            (Scale::Eighth, Mode::Banded | Mode::FourColor) => Scale::Quarter,
            _ => self,
        }
    }
}

/// Whether the luma of a picture of codec mode `mode` decoded at `scale`
/// is deblocked: at the full scale, and at the half scale of the large
/// layout. The other reduced scales have no deblocking filter.
pub fn has_deblocking(mode: Mode, scale: Scale) -> bool {
    match scale.effective(mode) {
        Scale::Full => true,
        Scale::Half => mode == Mode::Large,
        _ => false,
    }
}

/// Output sizes of one macroblock at a decode scale, in samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MbGeometry {
    /// Luma samples per macroblock, `(width, height)`.
    pub luma: (usize, usize),
    /// Chroma samples per macroblock in each plane, `(width, height)`.
    pub chroma: (usize, usize),
}

/// Macroblock output geometry of `mode` at `scale` (after [`Scale::effective`]).
pub fn mb_geometry(mode: Mode, scale: Scale) -> MbGeometry {
    let (luma, chroma) = match (mode, scale.effective(mode)) {
        (Mode::Classic, Scale::Full) => ((16, 8), (8, 4)),
        (Mode::Classic, Scale::Half) => ((8, 4), (8, 4)),
        (Mode::Classic, Scale::Quarter) => ((4, 2), (4, 2)),
        (Mode::Classic, Scale::Eighth) => ((2, 1), (2, 1)),
        (Mode::Banded | Mode::FourColor, Scale::Full) => ((16, 8), (8, 4)),
        (Mode::Banded | Mode::FourColor, Scale::Half) => ((8, 4), (4, 2)),
        (Mode::Banded | Mode::FourColor, _) => ((4, 2), (2, 1)),
        (Mode::Large, Scale::Full) => ((24, 12), (12, 6)),
        (Mode::Large, Scale::Half) => ((16, 8), (8, 4)),
        (Mode::Large, Scale::Quarter) => ((8, 4), (4, 2)),
        (Mode::Large, Scale::Eighth) => ((4, 2), (2, 1)),
    };
    MbGeometry { luma, chroma }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_scale_matches_the_block_layouts() {
        assert_eq!(mb_geometry(Mode::Classic, Scale::Full).luma, (16, 8));
        assert_eq!(mb_geometry(Mode::Large, Scale::Full).chroma, (12, 6));
        assert_eq!(Scale::Eighth.effective(Mode::Banded), Scale::Quarter);
        assert_eq!(Scale::Eighth.effective(Mode::Large), Scale::Eighth);
    }

    #[test]
    fn deblocking_stops_below_the_half_scale_of_the_large_layout() {
        for mode in [Mode::Classic, Mode::Banded, Mode::FourColor, Mode::Large] {
            assert!(has_deblocking(mode, Scale::Full));
            assert_eq!(has_deblocking(mode, Scale::Half), mode == Mode::Large);
            assert!(!has_deblocking(mode, Scale::Quarter));
            assert!(!has_deblocking(mode, Scale::Eighth));
        }
    }

    #[test]
    fn ratios_match_the_macroblock_geometry() {
        for mode in [Mode::Classic, Mode::Banded, Mode::FourColor, Mode::Large] {
            let full = mb_geometry(mode, Scale::Full).luma;
            for s in [Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth] {
                let g = mb_geometry(mode, s).luma;
                assert_eq!(s.apply(mode, full.0 as u32), g.0 as u32, "{mode:?} {s:?}");
                assert_eq!(s.apply(mode, full.1 as u32), g.1 as u32, "{mode:?} {s:?}");
            }
        }
    }
}
