//! Bit-exactness against expected decodes. Needs `BRAW_FIXTURES` pointing at a
//! directory with `INDEX.txt` plus `<name>.frame` / `<name>.decoded` pairs made
//! by a tool outside the repository; skipped otherwise.

use std::path::PathBuf;

fn fixtures() -> Option<PathBuf> {
    std::env::var_os("BRAW_FIXTURES").map(PathBuf::from)
}

fn names(dir: &std::path::Path) -> Vec<String> {
    let idx = std::fs::read_to_string(dir.join("INDEX.txt")).expect("INDEX.txt");
    idx.lines()
        .filter(|l| l.contains(" coded "))
        .map(|l| l.split_whitespace().next().unwrap().to_string())
        .collect()
}

#[test]
fn decodes_match_expected() {
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let mut failures = Vec::new();
    for name in names(&dir) {
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let expect = std::fs::read(dir.join(format!("{name}.decoded"))).unwrap();
        let frame = braw_rs::decode_frame(&sample).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (cw, ch) = (frame.width(), frame.height());
        let n = cw * ch + 2 * (cw / 2) * (ch / 2);
        let words: Vec<i16> = expect
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert!(words.len() >= n, "{name}: expected decode too small");
        let mut diff_y = 0usize;
        for (i, &v) in frame.luma.iter().enumerate() {
            if v as i16 != words[i] {
                diff_y += 1;
            }
        }
        let mut diff_c = 0usize;
        for p in 0..2 {
            let base = cw * ch + p * (cw / 2) * (ch / 2);
            for (i, &v) in frame.chroma[p].iter().enumerate() {
                if v != words[base + i] {
                    diff_c += 1;
                }
            }
        }
        let side_ref = &expect[2 * n..];
        let side_cmp = frame.side.len().min(side_ref.len());
        let diff_s = frame.side[..side_cmp]
            .iter()
            .zip(&side_ref[..side_cmp])
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "{name}: {:?} {cw}x{ch} luma diff {diff_y} chroma diff {diff_c} side diff {diff_s}/{side_cmp} incomplete {:?}",
            frame.header.mode, frame.incomplete_tiles
        );
        if diff_y + diff_c + diff_s != 0 {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "mismatching clips: {failures:?}");
}

/// A decode without deblocking, finished by `decoder::deblock`, equals the
/// default decode: once per codec mode at the full scale, and at the half
/// scale of the large layout, the other deblocked scale.
#[test]
fn deferred_deblocking_equals_one_shot() {
    use braw_rs::decoder::{DecodeOptions, deblock, decode_frame_with};
    use braw_rs::{Mode, Scale};
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let off = DecodeOptions { deblock: false };
    let mut seen: Vec<Mode> = Vec::new();
    for name in names(&dir) {
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let frame = braw_rs::decode_frame(&sample).unwrap();
        let mode = frame.header.mode;
        if seen.contains(&mode) {
            continue;
        }
        seen.push(mode);
        eprintln!("{name}: {mode:?}");
        let scales: &[Scale] = if mode == Mode::Large {
            &[Scale::Full, Scale::Half]
        } else {
            &[Scale::Full]
        };
        for &scale in scales {
            let once = braw_rs::decode_frame_scaled(&sample, scale).unwrap();
            assert!(once.deblocked);
            let mut later = decode_frame_with(&sample, scale, &off).unwrap();
            assert!(
                !later.deblocked,
                "{name} {scale:?}: deblocked without being asked"
            );
            let raw = later.luma.clone();
            deblock(&mut later);
            assert!(later.deblocked);
            assert!(
                later.luma == once.luma,
                "{name} {scale:?}: deferred deblocking differs"
            );
            assert!(
                raw != once.luma,
                "{name} {scale:?}: deblocking changed nothing"
            );
            // deblocking twice is a no-op
            deblock(&mut later);
            assert!(later.luma == once.luma);
        }
    }
    // a scale without deblocking comes back finished either way
    let name = names(&dir).into_iter().next().unwrap();
    let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
    let q = decode_frame_with(&sample, Scale::Quarter, &off).unwrap();
    assert!(q.deblocked);
}

/// The plane sizes planned from the header equal the sizes of the decoded
/// planes, at every scale, once per codec mode.
#[test]
fn planned_plane_sizes_match_the_decode() {
    use braw_rs::{Frame, Mode, Scale};
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let mut seen: Vec<Mode> = Vec::new();
    for name in names(&dir) {
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let header = braw_rs::decode_frame_scaled(&sample, Scale::Eighth)
            .unwrap()
            .header;
        if seen.contains(&header.mode) {
            continue;
        }
        seen.push(header.mode);
        for scale in [Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth] {
            let frame = braw_rs::decode_frame_scaled(&sample, scale).unwrap();
            let planned = Frame::plane_sizes(&header, scale);
            assert_eq!(planned, frame.sizes(), "{name} {scale:?}");
            assert_eq!(planned.luma_len(), frame.luma.len());
            assert_eq!(planned.chroma_len(), frame.chroma[0].len());
        }
    }
}
