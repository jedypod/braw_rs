//! Bit-exactness of the reduced decode scales against expected decodes.
//! Needs `BRAW_FIXTURES` with a `scaled/` directory holding `INDEX.txt`
//! (`<name> <offset> <size>` per clip), `<name>.frame` and
//! `<name>_{half,qrtr,eith}.decoded`; skipped otherwise.

use braw_rs::Scale;
use std::path::PathBuf;

fn fixtures() -> Option<PathBuf> {
    std::env::var_os("BRAW_FIXTURES").map(|p| PathBuf::from(p).join("scaled"))
}

#[test]
fn reduced_scales_match_expected() {
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(dir.join("INDEX.txt")).expect("INDEX.txt");
    let only = std::env::var("BRAW_ONLY").ok();
    let mut failures = Vec::new();
    for line in idx.lines() {
        let name = line.split_whitespace().next().unwrap();
        if only.as_deref().is_some_and(|o| !name.contains(o)) {
            continue;
        }
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        for (sc, tag) in [
            (Scale::Half, "half"),
            (Scale::Quarter, "qrtr"),
            (Scale::Eighth, "eith"),
        ] {
            let path = dir.join(format!("{name}_{tag}.decoded"));
            let Ok(expect) = std::fs::read(&path) else {
                continue;
            };
            let frame = match std::panic::catch_unwind(|| braw_rs::decode_frame_scaled(&sample, sc))
            {
                Ok(Ok(f)) => f,
                Ok(Err(e)) => {
                    eprintln!("{name} {tag}: error {e}");
                    failures.push(format!("{name}_{tag}"));
                    continue;
                }
                Err(_) => {
                    eprintln!("{name} {tag}: panicked (unimplemented?)");
                    failures.push(format!("{name}_{tag}"));
                    continue;
                }
            };
            let (lw, lh, cw, ch) = (
                frame.luma_width,
                frame.luma_height,
                frame.chroma_width,
                frame.chroma_height,
            );
            let n = lw * lh + 2 * cw * ch;
            let words: Vec<i16> = expect
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect();
            assert!(words.len() >= n, "{name} {tag}: expected decode too small");
            let diff_y = frame
                .luma
                .iter()
                .zip(&words)
                .filter(|&(&a, &b)| a as i16 != b)
                .count();
            let mut first = None;
            let mut diff_c = 0usize;
            for p in 0..2 {
                let base = lw * lh + p * cw * ch;
                for (i, &v) in frame.chroma[p].iter().enumerate() {
                    if v != words[base + i] {
                        diff_c += 1;
                        if first.is_none() {
                            first = Some((p, i % cw, i / cw, v, words[base + i]));
                        }
                    }
                }
            }
            let fy = frame
                .luma
                .iter()
                .zip(&words)
                .position(|(&a, &b)| a as i16 != b)
                .map(|i| (i % lw, i / lw, frame.luma[i], words[i]));
            eprintln!(
                "{name} {tag}: {:?} {lw}x{lh} chroma {cw}x{ch} luma diff {diff_y} {fy:?} chroma diff {diff_c} {first:?} incomplete {:?}",
                frame.header.mode, frame.incomplete_tiles
            );
            if diff_y + diff_c != 0 {
                failures.push(format!("{name}_{tag}"));
            }
        }
    }
    assert!(failures.is_empty(), "mismatching decodes: {failures:?}");
}
