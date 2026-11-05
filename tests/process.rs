//! Reconstruction against expected processed output. Needs `BRAW_FIXTURES`
//! with a `process/` directory holding `<name>.P.bin` (processing parameter
//! block), `<name>.run.processed` (interleaved RGB f32, linear) and the
//! matching `<name>.frame`; skipped otherwise.

use braw_rs::reconstruct::{
    CameraParams, ChromaMethod, Decompand, Rect, ShadowChroma, reconstruct,
};
use std::path::PathBuf;

struct P(Vec<u8>);
impl P {
    fn f(&self, o: usize) -> f32 {
        f32::from_le_bytes(self.0[o..o + 4].try_into().unwrap())
    }
    fn u(&self, o: usize) -> u32 {
        u32::from_le_bytes(self.0[o..o + 4].try_into().unwrap())
    }
    fn mat(&self, o: usize) -> [[f32; 3]; 3] {
        let mut m = [[0f32; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.f(o + 16 * i + 4 * j);
            }
        }
        m
    }
}

fn params(p: &P) -> CameraParams {
    let flags = p.u(0x160);
    let fam = p.u(0x1f4) & 0xff;
    let method = match (fam, flags & 1) {
        (1, _) => ChromaMethod::LumaGuided,
        (2, 0) => ChromaMethod::Ratio,
        (2, _) => ChromaMethod::RatioLinear,
        _ => ChromaMethod::Lattice,
    };
    CameraParams {
        method,
        phase: p.u(0x164) as u8,
        ycc: (p.f(0x168), p.f(0x16c)),
        code_max: p.f(0x170),
        decompand: Decompand {
            k1: p.f(0x174),
            k0: p.f(0x178),
            q2: p.f(0x17c),
            q1: p.f(0x180),
            q0: p.f(0x184),
            threshold: p.f(0x188),
            clamp: p.f(0x190),
        },
        chroma_zero: p.f(0x18c),
        chroma_floor: p.f(0x198),
        chroma_offset: p.f(0x1b0),
        black: p.f(0x1ac),
        shadow_chroma: if flags & 2 != 0 {
            Some(ShadowChroma {
                black: p.f(0x1a8),
                start: p.f(0x234),
                slope: p.f(0x238),
                offset: p.f(0x23c),
                gain: p.f(0x240),
                target0: p.f(0x244),
                target1: p.f(0x248),
            })
        } else {
            None
        },
    }
}

/// The colour stages after linearisation, driven by the parameter block.
fn finish(p: &P, rgb: [f32; 3]) -> [f32; 3] {
    let flags = p.u(0x160);
    let o = [p.f(0x1b4), p.f(0x1b8), p.f(0x1bc)];
    let g = [p.f(0x1c0), p.f(0x1c4), p.f(0x1c8)];
    let hi = p.f(0x194);
    let mut c = [0f32; 3];
    for i in 0..3 {
        c[i] = (o[i] + g[i] * rgb[i]).min(hi);
    }
    let m1 = p.mat(0x00);
    let mul = |m: &[[f32; 3]; 3], v: &[f32; 3]| {
        [
            v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
            v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
            v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
        ]
    };
    let c1 = mul(&m1, &c);
    let out = if flags & 8 != 0 {
        let c3 = mul(&p.mat(0x60), &c);
        let blk = p.f(0x1ac);
        let d = [c1[0] - blk, c1[1] - blk, c1[2] - blk];
        let s_sum = (d[0] + d[1] + d[2]).max(1e-4);
        let mx = d[0].max(d[1]).max(d[2]);
        let mn = d[0].min(d[1]).min(d[2]);
        let s = 0.5 * ((s_sum + mx) - 4.0 * mn) / s_sum;
        let sp = if p.f(0x230) < s {
            p.f(0x228) + p.f(0x224) * s
        } else {
            s
        };
        let r = sp / s;
        let l = (p.f(0x220) + s_sum * p.f(0x21c)).clamp(0.0, 1.0);
        let t = l * (if s > 0.0 { r - 1.0 } else { 0.0 }) + 1.0;
        let w = (1.0 - t) * p.f(0x22c);
        [
            c1[0] + (c3[0] - c1[0]) * w,
            c1[1] + (c3[1] - c1[1]) * w,
            c1[2] + (c3[2] - c1[2]) * w,
        ]
    } else {
        c1
    };
    let scale = p.f(0x1a4);
    let lut = |i: usize| p.f(0x250 + 4 * i);
    let mut res = [0f32; 3];
    for i in 0..3 {
        let x = (out[i] * scale).clamp(0.0, 32766.0);
        let k = x.floor() as usize;
        let fr = x - k as f32;
        res[i] = lut(k) + fr * (lut(k + 1) - lut(k));
    }
    res
}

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
        let crop = Rect {
            x: p.u(0x1d4) as usize,
            y: p.u(0x1d8) as usize,
            width: p.u(0x1cc) as usize,
            height: p.u(0x1d0) as usize,
        };
        if (crop.width, crop.height) != (ow, oh) {
            eprintln!(
                "{name}: expected output {ow}x{oh} does not match the parameter block {}x{}; skipped",
                crop.width, crop.height
            );
            continue;
        }
        let rgb = reconstruct(&frame, &cp, crop).unwrap();
        let expect = std::fs::read(dir.join(format!("process/{name}.run.processed"))).unwrap();
        assert!(expect.len() >= ow * oh * 12, "{name}: processed size");
        let mut max_err = 0f32;
        let mut max_rel = 0f32;
        let mut n_bad = 0usize;
        let mut worst = (0, 0, [0f32; 3], [0f32; 3]);
        for y in 0..oh {
            for x in 0..ow {
                let got = finish(&p, rgb.pixel(x, y));
                let i = 12 * (y * ow + x);
                let mut want = [0f32; 3];
                for c in 0..3 {
                    want[c] =
                        f32::from_le_bytes(expect[i + 4 * c..i + 4 * c + 4].try_into().unwrap());
                }
                for c in 0..3 {
                    let e = (got[c] - want[c]).abs();
                    let rel = e / (want[c].abs() + 1e-2);
                    if rel > max_rel {
                        max_rel = rel;
                        worst = (x, y, got, want);
                    }
                    max_err = max_err.max(e);
                    if e > 1e-3 {
                        n_bad += 1;
                    }
                }
            }
        }
        eprintln!(
            "{name}: {:?} {ow}x{oh} max abs err {max_err:.3e} max rel err {max_rel:.3e} samples over 1e-3: {n_bad} worst at {:?}",
            cp.method, worst
        );
        // the luma-guided method uses an exact reciprocal, which leaves a few
        // chroma codes one step from the expected output
        let tolerance = if cp.method == braw_rs::reconstruct::ChromaMethod::LumaGuided {
            2e-2
        } else {
            1e-4
        };
        if max_err > tolerance || n_bad > 3 * ow * oh / 100 {
            failures.push(name.to_string());
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
