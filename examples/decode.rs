//! Decode one frame of a clip to a 16-bit PPM.
//!
//! `decode <clip.braw> [frame] [out.ppm] [--linear|--film|--709] [--planes out.pgm]
//!  [--stage planes|camera|wb|xyz|gamut|clipped] [--scale full|half|quarter|eighth]
//!  [--no-deblock] [--no-desqueeze] [--gpu]`
//!
//! The default output is Blackmagic Film (generation 5) in the Blackmagic
//! Wide Gamut; `--linear` writes scene-linear values scaled so that 1.0 maps
//! to 65535, `--709` writes Rec.709 primaries with the BT.1886 inverse EOTF.
//! `--planes` writes the coded luma plane instead (no colour processing).
//! `--stage` stops early: `planes` writes the luma of the interpolated
//! stage (16-bit PGM of the crop; code values shifted to 16 bits, or linear
//! values as they are, see `braw_rs::Planes`); the others write that stage
//! of the colour pipeline scene-linear: camera RGB, white-balanced camera
//! RGB, CIE XYZ (D65), the output gamut before or after the saturation soft
//! clip. `--no-deblock` skips the in-loop deblocking filter.
//! `--scale` decodes a reduced picture. Clips recorded through a 2x
//! anamorphic lens are desqueezed vertically (`--no-desqueeze` keeps the
//! coded aspect). `--gpu` (with the `gpu` feature) transforms full-scale
//! frames and runs reconstruction and colour on the first GPU adapter; it
//! does not desqueeze.

use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: decode <clip.braw> [frame] [out.ppm] [--linear|--film|--709] [--planes out.pgm] [--stage planes|camera|wb|xyz|gamut|clipped] [--scale full|half|quarter|eighth] [--no-deblock] [--no-desqueeze] [--gpu]"
        );
        std::process::exit(2);
    }
    let mut clip = braw_rs::Clip::open(&args[1]).expect("open clip");
    let frame_index: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let out = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "frame.ppm".to_string());
    let mut transfer = braw_rs::color::Transfer::FilmGen5;
    let mut gamut = braw_rs::color::Gamut::BlackmagicWide;
    let mut planes: Option<String> = None;
    let mut stage: Option<String> = None;
    let mut scale = braw_rs::Scale::Full;
    let mut desqueeze = true;
    let mut deblock = true;
    let mut gpu = false;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--linear" => transfer = braw_rs::color::Transfer::Linear,
            "--film" => transfer = braw_rs::color::Transfer::FilmGen5,
            "--709" => {
                transfer = braw_rs::color::Transfer::Bt1886;
                gamut = braw_rs::color::Gamut::Rec709;
            }
            "--planes" => {
                planes = args.get(i + 1).cloned();
                i += 1;
            }
            "--stage" => {
                stage = args.get(i + 1).cloned();
                i += 1;
            }
            "--no-desqueeze" => desqueeze = false,
            "--no-deblock" => deblock = false,
            "--gpu" => gpu = true,
            "--scale" => {
                scale = match args.get(i + 1).map(String::as_str) {
                    Some("full") => braw_rs::Scale::Full,
                    Some("half") => braw_rs::Scale::Half,
                    Some("quarter") => braw_rs::Scale::Quarter,
                    Some("eighth") => braw_rs::Scale::Eighth,
                    other => {
                        eprintln!("unknown scale {other:?}");
                        std::process::exit(2);
                    }
                };
                i += 1;
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let meta = clip.metadata().clone();
    eprintln!(
        "{} frames, {:?}, {:.3} fps, crop {:?} at {:?}",
        clip.frame_count(),
        meta.camera_type(),
        clip.frame_rate(),
        meta.crop_size(),
        meta.crop_origin()
    );
    let sample = clip.read_frame(frame_index).expect("read frame");
    let frame_meta = braw_rs::FrameMetadata::parse(&sample).expect("frame metadata");
    let t = std::time::Instant::now();
    let options = braw_rs::DecodeOptions { deblock };
    let frame = braw_rs::decode_frame_with(&sample, scale, &options).expect("decode");
    eprintln!(
        "decoded {}x{} ({:?}, {:?} scale) in {:?}",
        frame.width(),
        frame.height(),
        frame.header.mode,
        frame.scale,
        t.elapsed()
    );
    if let Some(path) = planes {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).expect("create"));
        write!(f, "P5\n{} {}\n65535\n", frame.width(), frame.height()).unwrap();
        let mut buf = Vec::with_capacity(frame.luma.len() * 2);
        for &v in &frame.luma {
            buf.extend_from_slice(&(v << 4).to_be_bytes());
        }
        f.write_all(&buf).unwrap();
        eprintln!("wrote luma plane to {path}");
        return;
    }
    let camera = braw_rs::Camera::from_metadata(&meta);
    let mode = frame.header.mode;
    let params = camera.params(mode).unwrap_or_else(|| {
        panic!(
            "no reconstruction parameters known for camera {:?}",
            camera.camera_type()
        )
    });
    let rect = meta.crop_rect(mode, frame.scale).unwrap_or(frame.rect());
    if stage.as_deref() == Some("planes") {
        let t = std::time::Instant::now();
        let planes = braw_rs::reconstruct::interpolate(&frame, &params).unwrap_or_else(|e| {
            eprintln!("cannot interpolate this frame: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "interpolated {}x{} ({}) in {:?}",
            planes.width(),
            planes.height(),
            if planes.linear {
                "linear"
            } else {
                "code values"
            },
            t.elapsed()
        );
        let mut f = std::io::BufWriter::new(std::fs::File::create(&out).expect("create"));
        write!(f, "P5\n{} {}\n65535\n", rect.width, rect.height).unwrap();
        let mut buf = Vec::with_capacity(rect.width * rect.height * 2);
        let gain = if planes.linear { 1.0 } else { 16.0 };
        for y in rect.y..rect.y + rect.height {
            for x in rect.x..rect.x + rect.width {
                let v = (planes.luma.at(x, y) * gain).round().clamp(0.0, 65535.0) as u16;
                buf.extend_from_slice(&v.to_be_bytes());
            }
        }
        f.write_all(&buf).unwrap();
        eprintln!("wrote interpolated luma to {out}");
        return;
    }
    if gpu {
        let squeeze = meta
            .anamorphic()
            .and_then(braw_rs::Desqueeze::from_metadata);
        if squeeze.is_some() && desqueeze {
            eprintln!("the GPU path does not desqueeze; add --no-desqueeze");
            std::process::exit(2);
        }
        let settings = braw_rs::PipelineSettings {
            generation: meta.viewing_bmdgen().unwrap_or(5) as u8,
            gamut,
            transfer,
            ..frame_meta
                .as_ref()
                .map(braw_rs::PipelineSettings::from_frame_metadata)
                .unwrap_or_default()
        };
        let pipeline = camera.pipeline(mode, &settings).unwrap_or_else(|| {
            panic!(
                "no colour calibration known for camera {:?}",
                camera.camera_type()
            )
        });
        let image = gpu_path::develop(
            &sample,
            &frame,
            &options,
            &params,
            rect,
            pipeline,
            stage.as_deref(),
        );
        write_ppm(&out, &image);
        return;
    }
    let t = std::time::Instant::now();
    let squeeze = meta
        .anamorphic()
        .and_then(braw_rs::Desqueeze::from_metadata);
    if let (Some(name), None) = (meta.anamorphic(), squeeze) {
        eprintln!("anamorphic squeeze {name:?} is not supported; keeping the coded aspect");
    }
    let rgb = match squeeze.filter(|_| desqueeze) {
        Some(d) => braw_rs::reconstruct_desqueezed(&frame, &params, rect, d),
        None => braw_rs::reconstruct_rgb(&frame, &params, rect),
    }
    .unwrap_or_else(|e| {
        eprintln!("cannot reconstruct this frame: {e}");
        std::process::exit(1);
    });
    eprintln!(
        "reconstructed {}x{} in {:?}",
        rgb.width,
        rgb.height,
        t.elapsed()
    );
    let settings = braw_rs::PipelineSettings {
        generation: meta.viewing_bmdgen().unwrap_or(5) as u8,
        gamut,
        transfer,
        ..frame_meta
            .as_ref()
            .map(braw_rs::PipelineSettings::from_frame_metadata)
            .unwrap_or_default()
    };
    let mut pipeline = camera.pipeline(mode, &settings).unwrap_or_else(|| {
        panic!(
            "no colour calibration known for camera {:?}",
            camera.camera_type()
        )
    });
    let t = std::time::Instant::now();
    let image = match stage.as_deref() {
        None => pipeline.apply(&rgb),
        Some(name) => {
            pipeline.transfer = braw_rs::color::Transfer::Linear;
            let wb = pipeline.white_balance(&rgb);
            let linear = match name {
                "camera" => rgb,
                "wb" => wb,
                "xyz" => pipeline.to_xyz(&wb),
                "gamut" => pipeline.to_gamut(&wb),
                "clipped" => pipeline.soft_clip(&pipeline.to_gamut(&wb)),
                other => {
                    eprintln!("unknown stage {other}");
                    std::process::exit(2);
                }
            };
            pipeline.encode(&linear)
        }
    };
    eprintln!("colour processed in {:?}", t.elapsed());
    write_ppm(&out, &image);
}

/// Write encoded RGB as a 16-bit PPM.
fn write_ppm(out: &str, image: &braw_rs::color::Image) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("create"));
    write!(f, "P6\n{} {}\n65535\n", image.width, image.height).unwrap();
    let mut buf = Vec::with_capacity(image.data.len() * 2);
    for &v in &image.data {
        let q = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        buf.extend_from_slice(&q.to_be_bytes());
    }
    f.write_all(&buf).unwrap();
    eprintln!("wrote {out}");
}

#[cfg(not(feature = "gpu"))]
mod gpu_path {
    pub fn develop(
        _: &[u8],
        _: &braw_rs::Frame,
        _: &braw_rs::DecodeOptions,
        _: &braw_rs::CameraParams,
        _: braw_rs::reconstruct::Rect,
        _: braw_rs::color::Pipeline,
        _: Option<&str>,
    ) -> braw_rs::color::Image {
        eprintln!("--gpu needs the gpu feature");
        std::process::exit(2);
    }
}

#[cfg(feature = "gpu")]
mod gpu_path {
    use braw_rs::gpu::{GpuDecoder, GpuDeveloper, Stage};

    /// The image on the first GPU adapter: transformed there at the full
    /// scale, uploaded from the host decode otherwise.
    pub fn develop(
        sample: &[u8],
        frame: &braw_rs::Frame,
        options: &braw_rs::DecodeOptions,
        params: &braw_rs::CameraParams,
        rect: braw_rs::reconstruct::Rect,
        mut pipeline: braw_rs::color::Pipeline,
        stage: Option<&str>,
    ) -> braw_rs::color::Image {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("no GPU adapter");
        let descriptor = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&descriptor)).expect("device");
        eprintln!("GPU: {}", adapter.get_info().name);
        let stage = match stage {
            None => Stage::Encoded,
            Some(name) => {
                pipeline.transfer = braw_rs::color::Transfer::Linear;
                match name {
                    "camera" => Stage::Camera,
                    "wb" => Stage::WhiteBalanced,
                    "xyz" => Stage::Xyz,
                    "gamut" => Stage::Gamut,
                    "clipped" => Stage::SoftClipped,
                    other => {
                        eprintln!("unknown stage {other}");
                        std::process::exit(2);
                    }
                }
            }
        };
        let mut decoder = GpuDecoder::new(&device);
        let mut developer = GpuDeveloper::with_pipelines(decoder.pipelines().clone());
        let t = std::time::Instant::now();
        let rgb = if frame.scale == braw_rs::Scale::Full {
            let c = braw_rs::decoder::decode_coefficients(sample).expect("decode");
            let gpu_frame = decoder
                .decode_coefficients_with(&device, &queue, &c, options)
                .expect("GPU transform");
            developer.develop(
                &device,
                &queue,
                &gpu_frame,
                params,
                rect,
                Some(&pipeline),
                stage,
            )
        } else {
            developer.develop_frame(&device, &queue, frame, params, rect, Some(&pipeline), stage)
        }
        .unwrap_or_else(|e| {
            eprintln!("cannot process this frame on the GPU: {e}");
            std::process::exit(1);
        });
        let planes = rgb.download(&device, &queue).expect("download");
        eprintln!("GPU decode and develop with download in {:?}", t.elapsed());
        let n = planes.width * planes.height;
        let mut data = Vec::with_capacity(3 * n);
        for i in 0..n {
            data.extend(planes.planes.iter().map(|p| p[i]));
        }
        if stage == Stage::Encoded {
            return braw_rs::color::Image {
                width: planes.width,
                height: planes.height,
                data,
            };
        }
        // The linear stages are written scene-linear, as on the host.
        pipeline.encode(&braw_rs::Rgb {
            width: planes.width,
            height: planes.height,
            data,
            black: planes.black,
        })
    }
}
