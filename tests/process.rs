//! Reconstruction against expected processed output. Needs `BRAW_FIXTURES`
//! with a `process/` directory holding `<name>.P.bin` (processing parameter
//! block), `<name>.run.processed` (interleaved RGB f32, linear) and the
//! matching `<name>.frame`; skipped otherwise.

mod common;

use braw_rs::reconstruct::{ChromaMethod, Desqueeze, reconstruct, reconstruct_desqueezed};
use common::{P, compare, crop, desqueeze_2x, params};
use std::path::PathBuf;

#[test]
fn reconstruction_matches_expected() {
    let Some(dir) = std::env::var_os("BRAW_FIXTURES").map(PathBuf::from) else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(dir.join("process/INDEX.txt")).unwrap();
    let mut failures = Vec::new();
    for line in idx.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let name = f[0];
        let (ow, oh): (usize, usize) = (f[4].parse().unwrap(), f[6].parse().unwrap());
        let p = P(std::fs::read(dir.join(format!("process/{name}.P.bin"))).unwrap());
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let frame = braw_rs::decode_frame(&sample).unwrap();
        let cp = params(&p);
        let crop = crop(&p);
        let rgb = if desqueeze_2x(&p) {
            reconstruct_desqueezed(&frame, &cp, crop, Desqueeze::TwoToOne).unwrap()
        } else {
            reconstruct(&frame, &cp, crop).unwrap()
        };
        if (rgb.width, rgb.height) != (ow, oh) {
            eprintln!(
                "{name}: expected output {ow}x{oh}, reconstructed {}x{}",
                rgb.width, rgb.height
            );
            failures.push(name.to_string());
            continue;
        }
        let expect = std::fs::read(dir.join(format!("process/{name}.run.processed"))).unwrap();
        let (max_err, n_bad) = compare(&p, &rgb, &expect);
        eprintln!(
            "{name}: {:?} {ow}x{oh} desqueeze {} max abs err {max_err:.3e} samples over 1e-3: {n_bad}",
            cp.method,
            desqueeze_2x(&p)
        );
        // the luma-guided method uses an exact reciprocal, which leaves a few
        // chroma codes one step from the expected output; one code is worth
        // more near clip, so the bound follows the brightest test frame
        let tolerance = if cp.method == ChromaMethod::LumaGuided {
            3e-2
        } else {
            1e-4
        };
        if max_err > tolerance || n_bad > 3 * ow * oh / 100 {
            failures.push(name.to_string());
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The known-camera table gives, for each fixture's camera and codec mode
/// developed with the white balance of its parameter block, exactly the
/// reconstruction parameters of that block, shadow targets included.
#[test]
fn camera_table_matches_parameter_blocks() {
    let Some(dir) = std::env::var_os("BRAW_FIXTURES").map(PathBuf::from) else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(dir.join("process/INDEX.txt")).unwrap();
    let mut failures = Vec::new();
    for line in idx.lines() {
        let name = line.split_whitespace().next().unwrap();
        let fixture = braw_rs::fixtures::find(name).expect("fixture entry");
        let p = P(std::fs::read(dir.join(format!("process/{name}.P.bin"))).unwrap());
        let sample = fixture.read(&dir).unwrap();
        let picture = braw_rs::header::split_sample(&sample).unwrap().picture;
        let mode = braw_rs::header::parse_header(picture).unwrap().mode;
        let gains = [0x1c0, 0x1c4, 0x1c8].map(|o| f64::from(p.f(o)));
        let camera = fixture.camera();
        let frame_meta = braw_rs::FrameMetadata::parse(&sample).unwrap();
        let gain = camera.analog_gain(frame_meta.as_ref(), &braw_rs::ClipMetadata::default());
        let table = camera.params(mode, gains, gain);
        if table.as_ref() != Some(&params(&p)) {
            eprintln!("{name} ({}, {mode:?}): {table:?}", fixture.camera_type);
            failures.push(name.to_string());
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The staged form, interpolated planes then conversion, gives the same
/// RGB as the one-shot reconstruction, once per chroma method.
#[test]
fn staged_reconstruction_equals_one_shot() {
    use braw_rs::reconstruct::{convert, interpolate};
    let Some(dir) = std::env::var_os("BRAW_FIXTURES").map(PathBuf::from) else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(dir.join("process/INDEX.txt")).unwrap();
    let mut seen = Vec::new();
    for line in idx.lines() {
        let name = line.split_whitespace().next().unwrap();
        let p = P(std::fs::read(dir.join(format!("process/{name}.P.bin"))).unwrap());
        let cp = params(&p);
        if desqueeze_2x(&p) || seen.contains(&cp.method) {
            continue;
        }
        seen.push(cp.method);
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let frame = braw_rs::decode_frame(&sample).unwrap();
        let crop = crop(&p);
        let planes = interpolate(&frame, &cp).unwrap();
        assert_eq!(
            (planes.width(), planes.height()),
            (frame.width(), frame.height())
        );
        assert_eq!(planes.linear, cp.linear_input());
        let staged = convert(&planes, &cp, crop).unwrap();
        let one_shot = reconstruct(&frame, &cp, crop).unwrap();
        assert!(
            staged.data == one_shot.data,
            "{name}: staged result differs"
        );
    }
}

/// Reused planes and caller buffers give the same RGB as the allocating
/// forms, across frames of different sizes and methods, and the planar
/// output holds the same values as the interleaved one.
#[test]
fn buffer_reuse_and_planar_output_match() {
    use braw_rs::reconstruct::{
        convert_into, convert_planar, convert_planar_into, interpolate_into, reconstruct_into,
    };
    use braw_rs::{Planes, Rgb, RgbPlanes};
    let Some(dir) = std::env::var_os("BRAW_FIXTURES").map(PathBuf::from) else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let idx = std::fs::read_to_string(dir.join("process/INDEX.txt")).unwrap();
    let mut planes = Planes::default();
    let mut out: Vec<f32> = Vec::new();
    let mut planar: [Vec<f32>; 3] = Default::default();
    let mut seen = Vec::new();
    for line in idx.lines() {
        let name = line.split_whitespace().next().unwrap();
        let p = P(std::fs::read(dir.join(format!("process/{name}.P.bin"))).unwrap());
        let cp = params(&p);
        if desqueeze_2x(&p) || seen.contains(&cp.method) {
            continue;
        }
        seen.push(cp.method);
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let frame = braw_rs::decode_frame(&sample).unwrap();
        let crop = crop(&p);
        let expect = reconstruct(&frame, &cp, crop).unwrap();

        // the same planes, reused from the previous frame
        interpolate_into(&frame, &cp, &mut planes).unwrap();
        assert_eq!((planes.width(), planes.height()), Planes::size_for(&frame));
        let n = Rgb::len_for(crop);
        assert!(convert_into(&planes, &cp, crop, &mut vec![0.0; n - 1]).is_err());
        // a buffer larger than needed: the tail is left alone
        out.resize(n.max(out.len()) + 7, -1.0);
        out[n..].fill(-1.0);
        convert_into(&planes, &cp, crop, &mut out).unwrap();
        assert!(out[..n] == expect.data[..], "{name}: reused planes differ");
        assert!(
            out[n..].iter().all(|&v| v == -1.0),
            "{name}: wrote past the crop"
        );
        out[..n].fill(0.0);
        reconstruct_into(&frame, &cp, crop, &mut out).unwrap();
        assert!(
            out[..n] == expect.data[..],
            "{name}: reconstruct_into differs"
        );

        let m = RgbPlanes::len_for(crop);
        for plane in &mut planar {
            plane.resize(m, 0.0);
        }
        let [r, g, b] = &mut planar;
        convert_planar_into(&planes, &cp, crop, [r, g, b]).unwrap();
        let split = expect.to_planar();
        assert!(split.planes == planar, "{name}: planar output differs");
        assert!(convert_planar(&planes, &cp, crop).unwrap() == split);
        let mut short = vec![0.0; m - 1];
        let [r, g, _] = &mut planar;
        assert!(convert_planar_into(&planes, &cp, crop, [r, g, &mut short]).is_err());
    }
}
