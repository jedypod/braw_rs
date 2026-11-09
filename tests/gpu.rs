//! The GPU reconstruction and colour stages against the host, on every
//! fixture frame (`BRAW_FIXTURES/<name>.frame`). Needs the `gpu` feature
//! and a GPU adapter; skipped without either, or without fixtures.
#![cfg(feature = "gpu")]

use braw_rs::color::{Pipeline, Transfer};
use braw_rs::gpu::{GpuDeveloper, Stage};
use braw_rs::reconstruct::{CameraParams, Rect, convert, interpolate};
use braw_rs::{Camera, Frame, FrameMetadata, PipelineSettings, Rgb, RgbPlanes, Scale};
use std::path::PathBuf;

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
    /// The clip's crop origin and size, in coded pixels.
    crop: ([f32; 2], [f32; 2]),
}

fn load(dir: &std::path::Path) -> Vec<Fixture> {
    braw_rs::fixtures::FIXTURES
        .iter()
        .map(|f| Fixture {
            name: f.name,
            sample: f.read(dir).unwrap(),
            camera: f.camera(),
            crop: (f.crop_origin, f.crop_size),
        })
        .collect()
}

impl Fixture {
    fn params(&self, frame: &Frame) -> CameraParams {
        let meta = FrameMetadata::parse(&self.sample).unwrap();
        let gain = self
            .camera
            .analog_gain(meta.as_ref(), &braw_rs::ClipMetadata::default());
        self.camera
            .params(frame.header.mode, self.pipeline(frame).gains, gain)
            .expect("sensor")
    }

    /// The clip's crop at the scale of `frame`, as
    /// `ClipMetadata::crop_rect` gives it.
    fn crop_rect(&self, frame: &Frame) -> Rect {
        let at = |v: f32| frame.scale.apply(frame.header.mode, v as u32) as usize;
        let ([x, y], [w, h]) = self.crop;
        Rect {
            x: at(x),
            y: at(y),
            width: at(w),
            height: at(h),
        }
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

/// The GPU transform and deblocking of every fixture frame's coefficients
/// equal the host decode, with and without deblocking, and a frame
/// developed straight from the GPU planes equals one developed from the
/// host planes.
#[test]
fn transform_matches_the_host_on_every_fixture() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients, transform_with};
    use braw_rs::gpu::GpuDecoder;
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let mut decoder = GpuDecoder::new(&device);
    let mut dev = GpuDeveloper::with_pipelines(decoder.pipelines().clone());
    let only = std::env::var("BRAW_ONLY").ok();
    let mut failures = Vec::new();
    for f in load(&dir) {
        if only.as_deref().is_some_and(|o| !f.name.contains(o)) {
            continue;
        }
        let c = decode_coefficients(&f.sample).unwrap();
        for deblock in [true, false] {
            let options = DecodeOptions { deblock };
            let host = transform_with(&c, &options);
            let frame = decoder
                .decode_coefficients_with(&device, &queue, &c, &options)
                .unwrap();
            let gpu = frame.download(&device, &queue).unwrap();
            let luma = gpu
                .luma
                .iter()
                .zip(&host.luma)
                .filter(|(a, b)| a != b)
                .count();
            let chroma: usize = (0..2)
                .map(|p| {
                    gpu.chroma[p]
                        .iter()
                        .zip(&host.chroma[p])
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum();
            eprintln!(
                "{} deblock {deblock}: luma diff {luma} chroma diff {chroma}",
                f.name
            );
            for (i, (a, b)) in gpu
                .luma
                .iter()
                .zip(&host.luma)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
            {
                eprintln!(
                    "  luma ({}, {}): gpu {a} host {b}",
                    i % host.luma_width,
                    i / host.luma_width
                );
            }
            for p in 0..2 {
                for (i, (a, b)) in gpu.chroma[p]
                    .iter()
                    .zip(&host.chroma[p])
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .take(4)
                {
                    eprintln!(
                        "  chroma{p} ({}, {}): gpu {a} host {b}",
                        i % host.chroma_width,
                        i / host.chroma_width
                    );
                }
            }
            if luma + chroma != 0 || gpu.deblocked != host.deblocked {
                failures.push(format!(
                    "{} deblock {deblock}: luma {luma} chroma {chroma}",
                    f.name
                ));
            }
            if deblock && f.name == "pyxis12k" {
                let params = f.params(&host);
                let pipeline = f.pipeline(&host);
                let crop = host.rect();
                let a = dev
                    .develop(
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
                let b = dev
                    .develop_frame(
                        &device,
                        &queue,
                        &host,
                        &params,
                        crop,
                        Some(&pipeline),
                        Stage::SoftClipped,
                    )
                    .unwrap()
                    .download(&device, &queue)
                    .unwrap();
                assert!(a == b, "developing the GPU planes differs");
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Copy a whole buffer to the host.
fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: src.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    staging.slice(..).get_mapped_range().to_vec()
}

/// A decode and a develop recorded into one encoder, every storage
/// request a region of one shared buffer as an arena would hand them out,
/// equal the host; bindings off the alignment, too small or without the
/// usage a request needs are refused, and a frame too large for the
/// device's limits is an error rather than a failed allocation.
#[test]
fn record_into_regions_of_one_buffer() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients, transform};
    use braw_rs::gpu::{
        DecodeBuffers, DevelopBuffers, FrameShape, GpuError, GpuPipelines, decode_footprint,
        develop_footprint,
    };
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let fixtures = load(&dir);
    let f = fixtures.iter().find(|f| f.name == "pocket6k").unwrap();
    let c = decode_coefficients(&f.sample).unwrap();
    let frame = transform(&c);
    let params = f.params(&frame);
    let pipeline = f.pipeline(&frame);
    let crop = Rect {
        x: 16,
        y: 8,
        width: 512,
        height: 256,
    };
    let host =
        pipeline.soft_clip(&pipeline.to_gamut(&pipeline.white_balance(
            &convert(&interpolate(&frame, &params).unwrap(), &params, crop).unwrap(),
        )));
    let pipelines = GpuPipelines::new(&device);
    let limits = device.limits();
    let align = u64::from(limits.min_storage_buffer_offset_alignment);
    let shape = FrameShape::new(&c.header, Scale::Full);
    let dfp = decode_footprint(&c.header, Scale::Full, &limits);
    let vfp = develop_footprint(&shape, &params, crop, 64, &limits);
    let mut end = 0u64;
    let mut place = |bytes: u64| {
        let at = end.next_multiple_of(align);
        end = at + bytes;
        (at, bytes)
    };
    let d: Vec<_> = dfp.requests()[1..].iter().map(|r| place(r.bytes)).collect();
    let v: Vec<_> = vfp.requests()[1..].iter().map(|r| place(r.bytes)).collect();
    let arena = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("arena"),
        size: end.next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let uniform = |r: braw_rs::gpu::BufferRequest| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(r.label),
            size: r.bytes,
            usage: r.usage,
            mapped_at_creation: false,
        })
    };
    let (dparams, vparams) = (uniform(dfp.params), uniform(vfp.params));
    let region = |(at, bytes): (u64, u64)| wgpu::BufferBinding {
        buffer: &arena,
        offset: at,
        size: wgpu::BufferSize::new(bytes),
    };
    let decode_buffers = DecodeBuffers {
        params: dparams.as_entire_buffer_binding(),
        coefs: region(d[0]),
        decoded: region(d[1]),
        side: region(d[2]),
        luma: region(d[3]),
        chroma0: region(d[4]),
        chroma1: region(d[5]),
    };
    let develop_buffers = DevelopBuffers {
        params: vparams.as_entire_buffer_binding(),
        tables: region(v[0]),
        luma: region(d[3]),
        chroma0: region(d[4]),
        chroma1: region(d[5]),
        ys: region(v[1]),
        red: region(v[2]),
        green: region(v[3]),
        blue: region(v[4]),
    };
    let options = DecodeOptions::default();
    let mut encoder = device.create_command_encoder(&Default::default());
    pipelines
        .record_decode(&device, &mut encoder, &c, &options, &decode_buffers)
        .unwrap();
    let stage = Stage::SoftClipped;
    pipelines
        .record_develop(
            &device,
            &mut encoder,
            &shape,
            &params,
            crop,
            Some(&pipeline),
            stage,
            64,
            &develop_buffers,
        )
        .unwrap();
    queue.submit([encoder.finish()]);
    let all = read_back(&device, &queue, &arena);
    for (k, &(at, bytes)) in v[2..].iter().enumerate() {
        let plane: Vec<u32> = all[at as usize..(at + bytes) as usize]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let want: Vec<u32> = host
            .data
            .iter()
            .skip(k)
            .step_by(3)
            .map(|v| v.to_bits())
            .collect();
        assert!(plane == want, "channel {k} differs from the host");
    }

    let try_develop = |buffers: &DevelopBuffers<'_>| {
        let mut encoder = device.create_command_encoder(&Default::default());
        pipelines.record_develop(
            &device,
            &mut encoder,
            &shape,
            &params,
            crop,
            Some(&pipeline),
            stage,
            64,
            buffers,
        )
    };
    let misaligned = DevelopBuffers {
        ys: wgpu::BufferBinding {
            offset: v[1].0 + 4,
            ..region(v[1])
        },
        ..develop_buffers.clone()
    };
    assert!(matches!(
        try_develop(&misaligned),
        Err(GpuError::Misaligned { .. })
    ));
    let small = DevelopBuffers {
        red: region((v[2].0, v[2].1 - 4)),
        ..develop_buffers.clone()
    };
    assert!(matches!(
        try_develop(&small),
        Err(GpuError::BufferTooSmall { .. })
    ));
    let copy_only = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: v[3].1,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let no_storage = DevelopBuffers {
        green: copy_only.as_entire_buffer_binding(),
        ..develop_buffers.clone()
    };
    assert!(matches!(
        try_develop(&no_storage),
        Err(GpuError::MissingUsage { .. })
    ));
    let outside = Rect {
        x: frame.width() - 8,
        ..crop
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    assert!(matches!(
        pipelines.record_develop(
            &device,
            &mut encoder,
            &shape,
            &params,
            outside,
            None,
            Stage::Camera,
            64,
            &develop_buffers
        ),
        Err(GpuError::Host(_))
    ));
    let mut encoder = device.create_command_encoder(&Default::default());
    assert!(matches!(
        pipelines.record_develop(
            &device,
            &mut encoder,
            &shape,
            &params,
            crop,
            None,
            Stage::Gamut,
            64,
            &develop_buffers
        ),
        Err(GpuError::Host(_))
    ));

    // A device with wgpu's default limits cannot hold a 12K frame's planes.
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (small_device, small_queue) =
        pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let big = fixtures
        .iter()
        .find(|f| f.name == "ursacine12k_c032")
        .unwrap();
    let big_frame = braw_rs::decode_frame(&big.sample).unwrap();
    let mut dev = GpuDeveloper::new(&small_device);
    let result = dev.develop_frame(
        &small_device,
        &small_queue,
        &big_frame,
        &big.params(&big_frame),
        big_frame.rect(),
        None,
        Stage::Camera,
    );
    assert!(
        matches!(result, Err(GpuError::TooLarge { .. })),
        "{result:?}"
    );
}

/// Differences between two decodes' planes: (luma, chroma) samples.
fn plane_differences(a: &Frame, b: &Frame) -> (usize, usize) {
    let luma = a.luma.iter().zip(&b.luma).filter(|(x, y)| x != y).count();
    let chroma = (0..2)
        .map(|p| {
            a.chroma[p]
                .iter()
                .zip(&b.chroma[p])
                .filter(|(x, y)| x != y)
                .count()
        })
        .sum();
    (luma, chroma)
}

/// The GPU decode of `c` (with `options`) against the host's decode of
/// the same sample at the same scale; the failures, if any.
fn check_decode(
    decoder: &mut braw_rs::gpu::GpuDecoder,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    c: &braw_rs::Coefficients,
    host: &Frame,
    options: &braw_rs::DecodeOptions,
) -> (Option<String>, braw_rs::gpu::GpuFrame) {
    let frame = decoder
        .decode_coefficients_with(device, queue, c, options)
        .unwrap();
    let gpu = frame.download(device, queue).unwrap();
    assert_eq!(gpu.sizes(), host.sizes(), "{label}");
    assert_eq!(gpu.scale, host.scale, "{label}");
    let (luma, chroma) = plane_differences(&gpu, host);
    eprintln!("{label}: luma diff {luma} chroma diff {chroma}");
    let same = luma + chroma == 0
        && gpu.side == host.side
        && gpu.deblocked == host.deblocked
        && gpu.incomplete_tiles == host.incomplete_tiles;
    let failure = (!same).then(|| {
        format!(
            "{label}: luma {luma} chroma {chroma}, side {} deblocked {}/{} incomplete {:?}/{:?}",
            gpu.side == host.side,
            gpu.deblocked,
            host.deblocked,
            gpu.incomplete_tiles,
            host.incomplete_tiles
        )
    });
    (failure, frame)
}

/// Every reduced scale of every fixture frame, each scale its layout has:
/// the GPU transforms (and the half-scale deblocking of the large layout,
/// with and without the tile boundaries) equal the host's scaled decode,
/// and the camera RGB developed from the GPU planes over the clip's crop
/// at that scale equals the host's interpolation and conversion.
#[test]
fn scaled_decode_matches_the_host_on_every_fixture() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients_scaled, decode_frame_with};
    use braw_rs::gpu::GpuDecoder;
    use braw_rs::reconstruct::convert_planar;
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let mut decoder = GpuDecoder::new(&device);
    let mut dev = GpuDeveloper::with_pipelines(decoder.pipelines().clone());
    let only = std::env::var("BRAW_ONLY").ok();
    let mut failures = Vec::new();
    let mut checked = 0;
    for f in load(&dir) {
        if only.as_deref().is_some_and(|o| !f.name.contains(o)) {
            continue;
        }
        for scale in [Scale::Half, Scale::Quarter, Scale::Eighth] {
            let c = decode_coefficients_scaled(&f.sample, scale).unwrap();
            let mode = c.header.mode;
            if c.scale != scale {
                // the eighth scale of the banded layouts is their quarter
                assert_eq!(c.scale, Scale::Quarter);
                continue;
            }
            let deblocked = braw_rs::scale::has_deblocking(mode, scale);
            let mut developed = None;
            for deblock in [true, false] {
                if !deblock && !deblocked {
                    continue;
                }
                let options = DecodeOptions { deblock };
                let host = decode_frame_with(&f.sample, scale, &options).unwrap();
                let label = format!("{} {mode:?} {scale:?} deblock {deblock}", f.name);
                let (failure, frame) =
                    check_decode(&mut decoder, &device, &queue, &label, &c, &host, &options);
                failures.extend(failure);
                checked += 1;
                if deblock {
                    developed = Some((host, frame));
                }
            }
            let (host, frame) = developed.expect("decoded with deblocking");
            let params = f.params(&host);
            let crop = f.crop_rect(&host);
            let label = format!("{} {scale:?} {:?} camera RGB", f.name, params.method);
            let gpu = dev.develop(&device, &queue, &frame, &params, crop, None, Stage::Camera);
            let want = interpolate(&host, &params).and_then(|p| convert_planar(&p, &params, crop));
            match (gpu, want) {
                (Ok(gpu), Ok(want)) => {
                    let gpu = gpu.download(&device, &queue).unwrap();
                    assert_eq!((gpu.width, gpu.height), (crop.width, crop.height));
                    let differ: usize = (0..3)
                        .map(|p| {
                            gpu.planes[p]
                                .iter()
                                .zip(&want.planes[p])
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count()
                        })
                        .sum();
                    eprintln!("{label} {}x{}: {differ} differ", crop.width, crop.height);
                    if differ != 0 {
                        failures.push(format!("{label}: {differ} differ"));
                    }
                }
                // a method that does not apply at this scale is refused by both
                (Err(e), Err(_)) => eprintln!("{label}: refused by both: {e}"),
                (gpu, want) => failures.push(format!(
                    "{label}: GPU {:?} host {:?}",
                    gpu.err(),
                    want.err()
                )),
            }
        }
    }
    assert!(checked > 0, "no frame checked");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Samples cut short, so that tiles end early, decode at every reduced
/// scale on the GPU as on the host: the same planes, with zeros after the
/// macroblock that failed, and the same incomplete tiles. One frame per
/// layout.
#[test]
fn cut_samples_decode_at_reduced_scales_as_on_the_host() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients_scaled, decode_frame_with};
    use braw_rs::gpu::GpuDecoder;
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let mut decoder = GpuDecoder::new(&device);
    let fixtures = load(&dir);
    let mut failures = Vec::new();
    let mut modes = Vec::new();
    for name in ["ump46k", "pyxis6k", "pyxis12k", "ursacine17k_c078"] {
        let f = fixtures.iter().find(|f| f.name == name).unwrap();
        let cut = &f.sample[..f.sample.len() * 3 / 5];
        for scale in [Scale::Half, Scale::Quarter, Scale::Eighth] {
            let c = decode_coefficients_scaled(cut, scale).unwrap();
            modes.push(c.header.mode);
            assert!(c.decoded.iter().any(|d| !d), "{name} {scale:?}");
            for deblock in [true, false] {
                let options = DecodeOptions { deblock };
                let host = decode_frame_with(cut, scale, &options).unwrap();
                assert!(
                    !host.incomplete_tiles.is_empty(),
                    "{name} {scale:?}: the cut left every tile complete"
                );
                let label = format!("{name} cut {scale:?} deblock {deblock}");
                let (failure, _) =
                    check_decode(&mut decoder, &device, &queue, &label, &c, &host, &options);
                failures.extend(failure);
            }
        }
    }
    for mode in [
        braw_rs::Mode::Classic,
        braw_rs::Mode::Banded,
        braw_rs::Mode::FourColor,
        braw_rs::Mode::Large,
    ] {
        assert!(modes.contains(&mode), "no {mode:?} frame");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The decode footprint at every scale sizes the coefficients, side codes
/// and planes of that scale's decode, and the GPU refuses a coefficient
/// stage that does not match its header.
#[test]
fn decode_footprints_follow_the_scale() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients_scaled};
    use braw_rs::gpu::{
        FrameShape, GpuDecoder, GpuError, chroma_bytes, decode_footprint, luma_bytes,
    };
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let limits = wgpu::Limits::default();
    let words = |bytes: usize| (bytes.max(4) as u64).next_multiple_of(4);
    let fixtures = load(&dir);
    let mut modes = Vec::new();
    for f in &fixtures {
        let mode = braw_rs::decode_frame_scaled(&f.sample, Scale::Eighth)
            .unwrap()
            .header
            .mode;
        if modes.contains(&mode) {
            continue;
        }
        modes.push(mode);
        let mut previous = u64::MAX;
        for scale in [Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth] {
            let c = decode_coefficients_scaled(&f.sample, scale).unwrap();
            let fp = decode_footprint(&c.header, scale, &limits);
            let shape = FrameShape::new(&c.header, scale);
            let what = format!("{} {mode:?} {scale:?}", f.name);
            assert_eq!(fp.coefs.bytes, words(2 * c.blocks.len()), "{what}");
            assert_eq!(fp.side.bytes, words(c.side.len()), "{what}");
            assert_eq!(fp.luma.bytes, luma_bytes(&shape), "{what}");
            assert_eq!(fp.chroma0.bytes, chroma_bytes(&shape), "{what}");
            assert!(fp.coefs.bytes <= previous, "{what}: more coefficients");
            previous = fp.coefs.bytes;
            if scale == Scale::Full {
                assert_eq!(fp, decode_footprint(&c.header, Scale::Full, &limits));
            }
        }
    }
    let Some((device, queue)) = device() else {
        return;
    };
    let mut decoder = GpuDecoder::new(&device);
    let f = fixtures.iter().find(|f| f.name == "pyxis6k").unwrap();
    let mut c = decode_coefficients_scaled(&f.sample, Scale::Half).unwrap();
    c.scale = Scale::Quarter;
    let result = decoder.decode_coefficients_with(&device, &queue, &c, &DecodeOptions::default());
    assert!(matches!(result, Err(GpuError::Host(_))), "{result:?}");
}

/// Recording packs its uploads on the calling thread by default, with no
/// rayon work: it completes while every thread of the global pool is busy
/// waiting, where packing on the pool would wait with them. So a caller may
/// record under a lock that a job of its pool takes. Parallel packing
/// uploads the same bytes.
#[cfg(feature = "parallel")]
#[test]
fn serial_packing_runs_no_rayon_work() {
    use braw_rs::decoder::{DecodeOptions, decode_coefficients};
    use braw_rs::gpu::{DecodeBuffers, GpuPipelines, Packing, decode_footprint};
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;
    let Some(dir) = fixtures() else {
        eprintln!("BRAW_FIXTURES not set; skipping");
        return;
    };
    let Some((device, queue)) = device() else {
        return;
    };
    let fixtures = load(&dir);
    let f = fixtures.iter().find(|f| f.name == "pocket6k").unwrap();
    let c = decode_coefficients(&f.sample).unwrap();
    let footprint = decode_footprint(&c.header, Scale::Full, &device.limits());
    // The decoded planes of `c`, recorded with `pipelines`.
    let decode = |pipelines: &GpuPipelines| -> Vec<u8> {
        let buffers = footprint.requests().map(|r| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(r.label),
                size: r.bytes.next_multiple_of(4),
                usage: r.usage | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let [params, coefs, decoded, side, luma, chroma0, chroma1] =
            buffers.each_ref().map(|b| b.as_entire_buffer_binding());
        let bindings = DecodeBuffers {
            params,
            coefs,
            decoded,
            side,
            luma,
            chroma0,
            chroma1,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        pipelines
            .record_decode(
                &device,
                &mut encoder,
                &c,
                &DecodeOptions::default(),
                &bindings,
            )
            .unwrap();
        queue.submit([encoder.finish()]);
        buffers[4..]
            .iter()
            .flat_map(|b| read_back(&device, &queue, b))
            .collect()
    };
    let pipelines = GpuPipelines::new(&device);
    assert_eq!(pipelines.packing(), Packing::Serial);
    // Every global pool thread waits until the recording is over.
    let threads = rayon::current_num_threads();
    let started = Arc::new(Barrier::new(threads + 1));
    let (release, released) = mpsc::channel::<()>();
    let released = Arc::new(std::sync::Mutex::new(released));
    for _ in 0..threads {
        let (started, released) = (started.clone(), released.clone());
        rayon::spawn(move || {
            started.wait();
            // Each blocker takes one release; a dropped sender frees all.
            let _ = released.lock().unwrap().recv();
        });
    }
    started.wait();
    let serial = std::thread::scope(|scope| {
        let (done, finished) = mpsc::channel();
        let (decode, pipelines) = (&decode, &pipelines);
        scope.spawn(move || done.send(decode(pipelines)).unwrap());
        let serial = finished.recv_timeout(Duration::from_secs(60));
        drop(release);
        serial.expect("the recording waited for the busy rayon pool")
    });
    let parallel = decode(&pipelines.clone().with_packing(Packing::Parallel));
    assert!(serial == parallel, "serial and parallel packing differ");
}
