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

/// Every frame in the directory is in the manifest, and each manifest
/// crop fits inside its frame's coded picture.
#[test]
fn manifest_covers_the_fixture_directory() {
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "frame") {
            let name = path.file_stem().unwrap().to_string_lossy();
            assert!(
                braw_rs::fixtures::find(&name).is_some(),
                "{name} is not in the manifest"
            );
        }
    }
    for f in &braw_rs::fixtures::FIXTURES {
        let sample = f.read(&dir).unwrap();
        let picture = braw_rs::header::split_sample(&sample).unwrap().picture;
        let header = braw_rs::header::parse_header(picture).unwrap();
        let [x, y] = f.crop_origin;
        let [w, h] = f.crop_size;
        assert!(
            x + w <= header.coded_width as f32 && y + h <= header.coded_height as f32,
            "{}: crop {w}x{h}+{x}+{y} outside {}x{}",
            f.name,
            header.coded_width,
            header.coded_height
        );
    }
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

/// The coefficient stage, transformed on the host, equals the one-shot
/// decode on every frame, with and without deblocking.
#[test]
fn coefficients_transform_to_the_decoded_frame() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients, transform, transform_with};
    use braw_rs::{Coefficients, Scale};
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let off = DecodeOptions { deblock: false };
    for name in names(&dir) {
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let c = decode_coefficients(&sample).unwrap();
        let (mbs_x, mbs_y) = (c.header.mbs_x() as usize, c.header.mbs_y() as usize);
        assert_eq!(
            c.blocks.len(),
            mbs_x * mbs_y * Coefficients::per_macroblock(c.header.mode, Scale::Full)
        );
        assert_eq!(c.decoded.len(), mbs_x * mbs_y);
        let once = braw_rs::decode_frame(&sample).unwrap();
        let frame = transform(&c);
        assert!(frame.luma == once.luma, "{name}: luma differs");
        assert!(frame.chroma == once.chroma, "{name}: chroma differs");
        assert_eq!(frame.side, once.side, "{name}");
        assert_eq!(frame.incomplete_tiles, once.incomplete_tiles, "{name}");
        assert_eq!(c.incomplete_tiles, once.incomplete_tiles, "{name}");
        let raw = braw_rs::decode_frame_with(&sample, Scale::Full, &off).unwrap();
        assert!(
            transform_with(&c, &off).luma == raw.luma,
            "{name}: undeblocked luma"
        );
    }
}

/// The coefficient stage of every reduced scale, transformed on the host,
/// equals the one-shot decode at that scale on every frame, with and
/// without deblocking, and holds the planned number of values.
#[test]
fn scaled_coefficients_transform_to_the_scaled_decode() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients_scaled, transform_with};
    use braw_rs::{Coefficients, Scale};
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    for name in names(&dir) {
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        for scale in [Scale::Half, Scale::Quarter, Scale::Eighth] {
            let c = decode_coefficients_scaled(&sample, scale).unwrap();
            let mode = c.header.mode;
            assert_eq!(c.scale, scale.effective(mode), "{name} {scale:?}");
            let mbs = (c.header.mbs_x() * c.header.mbs_y()) as usize;
            assert_eq!(
                c.blocks.len(),
                mbs * Coefficients::per_macroblock(mode, scale),
                "{name} {scale:?}"
            );
            assert_eq!(c.decoded.len(), mbs);
            for deblock in [true, false] {
                let options = DecodeOptions { deblock };
                let once = braw_rs::decode_frame_with(&sample, scale, &options).unwrap();
                let frame = transform_with(&c, &options);
                let what = format!("{name} {scale:?} deblock {deblock}");
                assert_eq!(frame.scale, once.scale, "{what}");
                assert!(frame.luma == once.luma, "{what}: luma differs");
                assert!(frame.chroma == once.chroma, "{what}: chroma differs");
                assert_eq!(frame.side, once.side, "{what}");
                assert_eq!(frame.deblocked, once.deblocked, "{what}");
                assert_eq!(frame.incomplete_tiles, once.incomplete_tiles, "{what}");
                assert_eq!(c.incomplete_tiles, once.incomplete_tiles, "{what}");
            }
        }
    }
}
