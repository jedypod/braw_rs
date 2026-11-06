//! The GPU reconstruction and colour stages against the host, on every
//! fixture frame (`BRAW_FIXTURES/<name>.frame`). Needs the `gpu` feature
//! and a GPU adapter; skipped without either, or without fixtures.
#![cfg(feature = "gpu")]

use braw_rs::color::{Pipeline, Transfer};
use braw_rs::gpu::{GpuDeveloper, Stage};
use braw_rs::reconstruct::{CameraParams, Rect, convert, interpolate};
use braw_rs::{Camera, Frame, FrameMetadata, PipelineSettings, Rgb, RgbPlanes, Scale};
use std::path::PathBuf;

/// Fixture frames and the cameras that recorded them.
const FRAMES: &[(&str, &str)] = &[
    ("ump46k", "Blackmagic URSA Mini Pro 4.6K"),
    ("wedding", "Blackmagic URSA Mini Pro 4.6K"),
    ("pocket4k", "Blackmagic Pocket Cinema Camera 4K"),
    ("pocket6k", "Blackmagic Pocket Cinema Camera 4K"),
    ("hadefilms", "Blackmagic Pocket Cinema Camera 4K"),
    ("eva1_3to1", "EVA1"),
    ("eva1_12to1", "EVA1"),
    ("pyxis6k", "Blackmagic PYXIS 6K"),
    ("pyxis6k_f1234", "Blackmagic PYXIS 6K"),
    ("cc6k_c116", "Blackmagic Cinema Camera 6K"),
    ("cc6k_c013", "Blackmagic Cinema Camera 6K"),
    ("cc6k_c019", "Blackmagic Cinema Camera 6K"),
    ("pyxis12k", "Blackmagic PYXIS 12K"),
    ("ump_a001", "Blackmagic URSA Mini Pro 12K"),
    ("ump12k_headlight", "Blackmagic URSA Mini Pro 12K"),
    ("ump12k_lenkrad", "Blackmagic URSA Mini Pro 12K"),
    ("ump12k_beach", "Blackmagic URSA Mini Pro 12K"),
    ("ursacine12k_c031", "Blackmagic URSA Cine 12K LF"),
    ("ursacine12k_c032", "Blackmagic URSA Cine 12K LF"),
    ("ursacine12k_c066", "Blackmagic URSA Cine 12K LF"),
    ("ursacine17k_c077", "Blackmagic URSA Cine 17K 65"),
    ("ursacine17k_c078", "Blackmagic URSA Cine 17K 65"),
];

/// The largest difference the encoded stage may show, for every transfer
/// function but the linear one (which must be exact). The device's `pow`
/// and `log` are not correctly rounded; on the test frames the largest
/// difference measured is 7.2e-7, a few units in the last place of the
/// encoded values (below 1.5) and far below one 16-bit output code
/// (1.5e-5).
const ENCODED_BOUND: f32 = 1e-6;

fn fixtures() -> Option<PathBuf> {
    std::env::var_os("BRAW_FIXTURES").map(PathBuf::from)
}

/// A device with the adapter's own limits, so that the largest frames fit,
/// or `None` with a message when the machine has no adapter.
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("no GPU adapter, skipping: {e}");
            return None;
        }
    };
    let descriptor = wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    };
    Some(pollster::block_on(adapter.request_device(&descriptor)).expect("device"))
}

struct Fixture {
    name: &'static str,
    sample: Vec<u8>,
    camera: Camera,
}

fn load(dir: &std::path::Path) -> Vec<Fixture> {
    FRAMES
        .iter()
        .map(|&(name, camera)| Fixture {
            name,
            sample: std::fs::read(dir.join(format!("{name}.frame"))).unwrap(),
            camera: Camera::new(camera),
        })
        .collect()
}

impl Fixture {
    fn params(&self, frame: &Frame) -> CameraParams {
        self.camera.params(frame.header.mode).expect("sensor")
    }

    fn pipeline(&self, frame: &Frame) -> Pipeline {
        let settings = FrameMetadata::parse(&self.sample)
            .unwrap()
            .map(|m| PipelineSettings::from_frame_metadata(&m))
            .unwrap_or_default();
        self.camera
            .pipeline(frame.header.mode, &settings)
            .expect("calibration")
    }
}

/// Differences between GPU planes and a host interleaved image: (count,
/// largest |diff|).
fn compare(gpu: &RgbPlanes, host: &[f32]) -> (usize, f32) {
    let n = gpu.width * gpu.height;
    assert_eq!(host.len(), 3 * n);
    let mut differ = 0;
    let mut worst = 0f32;
    for (i, px) in host.chunks_exact(3).enumerate() {
        for (plane, &b) in gpu.planes.iter().zip(px) {
            let a = plane[i];
            if a.to_bits() != b.to_bits() {
                differ += 1;
                worst = worst.max((a - b).abs());
            }
        }
    }
    (differ, worst)
}

/// Every stage of `frame` on the GPU against the host, for the crop
/// `crop`. Returns the failures and the largest encoded difference.
#[allow(clippy::too_many_arguments)]
fn check_frame(
    dev: &mut GpuDeveloper,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    frame: &Frame,
    params: &CameraParams,
    pipeline: &Pipeline,
    crop: Rect,
) -> (Vec<String>, f32) {
    let mut failures = Vec::new();
    let mut run = |stage, pipeline: &Pipeline| {
        dev.develop_frame(device, queue, frame, params, crop, Some(pipeline), stage)
            .unwrap()
            .download(device, queue)
            .unwrap()
    };
    let camera = convert(&interpolate(frame, params).unwrap(), params, crop).unwrap();
    let mut exact = |what: &str, stage: Stage, host: &Rgb| {
        let gpu = run(stage, pipeline);
        let (differ, worst) = compare(&gpu, &host.data);
        if differ != 0 {
            failures.push(format!("{label} {what}: {differ} differ, max {worst:e}"));
        }
        assert_eq!(
            gpu.black,
            if stage == Stage::Camera {
                params.black
            } else {
                pipeline.black as f32
            }
        );
    };
    exact("camera", Stage::Camera, &camera);
    let wb = pipeline.white_balance(&camera);
    drop(camera);
    exact("white balance", Stage::WhiteBalanced, &wb);
    exact("xyz", Stage::Xyz, &pipeline.to_xyz(&wb));
    let gamut = pipeline.to_gamut(&wb);
    drop(wb);
    exact("gamut", Stage::Gamut, &gamut);
    let clipped = pipeline.soft_clip(&gamut);
    drop(gamut);
    exact("soft clip", Stage::SoftClipped, &clipped);
    let mut worst_encoded = 0f32;
    for transfer in [
        Transfer::Linear,
        Transfer::FilmGen5,
        Transfer::Rec709,
        Transfer::Bt1886,
        Transfer::Srgb,
    ] {
        let p = Pipeline {
            transfer,
            ..pipeline.clone()
        };
        let host = p.encode(&clipped);
        let gpu = run(Stage::Encoded, &p);
        let (differ, worst) = compare(&gpu, &host.data);
        let bound = if transfer == Transfer::Linear {
            0.0
        } else {
            ENCODED_BOUND
        };
        eprintln!("{label} encoded {transfer:?}: {differ} differ, max {worst:e}");
        if worst > bound || (transfer == Transfer::Linear && differ != 0) {
            failures.push(format!("{label} encoded {transfer:?}: max {worst:e}"));
        }
        worst_encoded = worst_encoded.max(worst);
    }
    (failures, worst_encoded)
}

/// Every stage of every fixture frame, decoded at the full scale and at
/// half scale (the lattice interpolation of the colour-ratio cameras, and
/// the classic layout's full-size chroma).
#[test]
fn develop_matches_the_host_on_every_fixture() {
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let mut dev = GpuDeveloper::new(&device);
    let mut failures = Vec::new();
    let mut worst = 0f32;
    let only = std::env::var("BRAW_ONLY").ok();
    for f in load(&dir) {
        if only.as_deref().is_some_and(|o| !f.name.contains(o)) {
            continue;
        }
        for scale in [Scale::Full, Scale::Half] {
            let frame = braw_rs::decode_frame_scaled(&f.sample, scale).unwrap();
            let params = f.params(&frame);
            let pipeline = f.pipeline(&frame);
            let label = format!("{} {scale:?} {:?}", f.name, params.method);
            let (fail, w) = check_frame(
                &mut dev,
                &device,
                &queue,
                &label,
                &frame,
                &params,
                &pipeline,
                frame.rect(),
            );
            eprintln!("{label}: {} failures, encoded max {w:e}", fail.len());
            failures.extend(fail);
            worst = worst.max(w);
        }
    }
    eprintln!("largest encoded difference {worst:e}");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Crops at odd offsets, in bands of every height from one row to the
/// whole crop, equal the host's crop, for each interpolation: luma-guided,
/// colour ratio, linear colour ratio, lattice (four-colour and reduced
/// colour-ratio) and the classic layout's reduced scales.
#[test]
fn crops_and_bands_match_the_host() {
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let mut dev = GpuDeveloper::new(&device);
    let cases = [
        ("ump46k", Scale::Full),
        ("ump46k", Scale::Quarter),
        ("pyxis6k", Scale::Full),
        ("pyxis6k", Scale::Eighth),
        ("ump12k_beach", Scale::Full),
        ("pyxis12k", Scale::Full),
        ("ursacine12k_c032", Scale::Quarter),
    ];
    let fixtures = load(&dir);
    let mut failures = Vec::new();
    for (name, scale) in cases {
        let f = fixtures.iter().find(|f| f.name == name).unwrap();
        let frame = braw_rs::decode_frame_scaled(&f.sample, scale).unwrap();
        let params = f.params(&frame);
        let pipeline = f.pipeline(&frame);
        let crop = Rect {
            x: 37,
            y: 21,
            width: frame.width().min(301) - 37,
            height: frame.height().min(203) - 21,
        };
        let host = pipeline.soft_clip(&pipeline.to_gamut(&pipeline.white_balance(
            &convert(&interpolate(&frame, &params).unwrap(), &params, crop).unwrap(),
        )));
        for rows in [1, 2, 3, 15, 16, 17, 64, crop.height] {
            dev.set_band_rows(Some(rows));
            let gpu = dev
                .develop_frame(
                    &device,
                    &queue,
                    &frame,
                    &params,
                    crop,
                    Some(&pipeline),
                    Stage::SoftClipped,
                )
                .unwrap()
                .download(&device, &queue)
                .unwrap();
            assert_eq!((gpu.width, gpu.height), (crop.width, crop.height));
            let (differ, worst) = compare(&gpu, &host.data);
            if differ != 0 {
                failures.push(format!(
                    "{name} {scale:?} {rows}-row bands: {differ} differ, max {worst:e}"
                ));
            }
        }
        dev.set_band_rows(None);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
