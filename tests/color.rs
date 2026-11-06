//! White balance, matrix and output scale against expected parameter blocks
//! (`BRAW_FIXTURES/process/<name>.P.bin` with the matching `<name>.frame`);
//! skipped without fixtures.

use braw_rs::color::{Gamut, Pipeline, Transfer};
use std::path::PathBuf;

/// Fixture (its camera from [`braw_rs::fixtures`]), calibration variant,
/// whether the soft clip applies.
const CLIPS: &[(&str, u8, bool)] = &[
    ("ump46k", 1, true),
    ("pocket4k", 1, true),
    ("pocket6k", 1, true),
    ("eva1_3to1", 1, true),
    ("pyxis6k", 1, true),
    ("cc6k_c116", 1, true),
    ("pyxis12k", 2, false),
    ("ump12k_headlight", 1, true),
    ("ursacine12k_c032", 1, true),
    ("ursacine17k_c077", 1, false),
    ("pocket6k_c049", 1, true),
    ("pocket6kpro", 1, true),
    ("ump46kg2", 1, true),
    ("ump12kolpf", 1, true),
];

fn f(p: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(p[o..o + 4].try_into().unwrap())
}

#[test]
fn pipeline_matches_expected_parameters() {
    let Some(dir) = std::env::var_os("BRAW_FIXTURES").map(PathBuf::from) else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let mut failures = Vec::new();
    for &(name, variant, clip_on) in CLIPS {
        let camera = braw_rs::fixtures::find(name).unwrap().camera_type;
        let p = std::fs::read(dir.join(format!("process/{name}.P.bin"))).unwrap();
        let sample = std::fs::read(dir.join(format!("{name}.frame"))).unwrap();
        let fm = braw_rs::FrameMetadata::parse(&sample)
            .unwrap()
            .expect("frame metadata");
        let kelvin = fm.white_balance_kelvin().unwrap();
        let tint = fm.white_balance_tint().unwrap() as f32;
        let iso = fm.iso().unwrap();
        let cc =
            braw_rs::camera_color::camera_color_variant(camera, variant, 5).expect("calibration");
        let sensor = braw_rs::fixtures::find(name)
            .unwrap()
            .camera()
            .sensor()
            .unwrap();
        let black = sensor.black as f64;
        let pipe = Pipeline::from_calibration(
            cc,
            black,
            kelvin,
            tint,
            iso,
            0.0,
            Gamut::BlackmagicWide,
            Transfer::Linear,
            clip_on,
        );
        let mode = match name {
            "ump12k_headlight" | "ursacine17k_c077" | "pyxis12k" | "ump12kolpf" => {
                braw_rs::Mode::FourColor
            }
            "ursacine12k_c032" => braw_rs::Mode::Large,
            _ => braw_rs::Mode::Classic,
        };
        let method = sensor.method(mode);
        assert_eq!(
            braw_rs::color::soft_clip_enabled(camera, method),
            clip_on,
            "{name}: soft clip rule"
        );
        let mut worst = 0f64;
        for i in 0..3 {
            worst = worst.max((pipe.gains[i] - f(&p, 0x1c0 + 4 * i) as f64).abs());
            for j in 0..3 {
                worst = worst.max((pipe.matrix[j][i] - f(&p, 16 * i + 4 * j) as f64).abs());
            }
        }
        let slope = (f(&p, 0x250 + 4 * 1000) - f(&p, 0x250 + 4 * 80)) as f64 / 1840.0;
        let scale_err = (pipe.scale - slope).abs() / slope;
        let mut soft_err = 0f64;
        assert_eq!(
            pipe.soft_clip.is_some(),
            clip_on,
            "{name}: soft clip presence"
        );
        if let Some(sc) = pipe.soft_clip.as_ref() {
            for i in 0..3 {
                for j in 0..3 {
                    soft_err =
                        soft_err.max((sc.m3[j][i] - f(&p, 0x60 + 16 * i + 4 * j) as f64).abs());
                }
            }
        }
        eprintln!(
            "{name}: K {kelvin} tint {tint} ISO {iso}: gains/matrix err {worst:.2e}, scale err {scale_err:.2e}, soft-clip matrix err {soft_err:.2e}"
        );
        if worst > 1e-4 || scale_err > 1e-4 || soft_err > 1e-4 {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
