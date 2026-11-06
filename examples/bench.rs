//! Time the decoder, reconstruction and colour processing on frame
//! samples, stage by stage, to compare machines and builds and to see
//! where a frame's time goes.
//!
//! Usage: `bench [--runs N] [--camera TYPE] FRAME...`
//!
//! Each file is one frame sample (a QuickTime sample of the video track).
//! `--camera` names the `camera_type` of the files after it, which
//! reconstruction and colour need; without it only the decode is timed.
//! For every file the tool prints the median and fastest time over `N`
//! runs (default 10, after one warm-up) of:
//!
//! - `decode`: [`decode_frame`], the whole decode, in wall time;
//! - `noise`, `entropy`, `transform`, `tile deblock`: the stages of the
//!   tile decode, in CPU time summed over all threads (with one thread,
//!   `RAYON_NUM_THREADS=1`, they add up to the decode's wall time);
//! - `frame deblock`: the tile-boundary deblocking, which runs on one
//!   thread after the tiles;
//! - `interpolate`: [`interpolate_into`] into reused planes;
//! - `convert`: [`convert_into`] of the crop into a reused buffer;
//! - `colour`: [`Pipeline::apply_into`] with the frame's white balance
//!   and ISO into a reused buffer.
//!
//! With `--gpu` (and the `gpu` feature) it also times, waiting for the GPU
//! after each run:
//!
//! - `coefficients`: [`braw_rs::decoder::decode_coefficients`], the host's
//!   part of a GPU decode (entropy decoding and noise);
//! - `gpu transform`: the coefficients' upload, transforms and deblocking
//!   ([`braw_rs::gpu::GpuDecoder::decode_coefficients`]);
//! - `gpu develop`: reconstruction and every colour stage of the GPU
//!   planes into GPU planes ([`braw_rs::gpu::GpuDeveloper::develop`]);
//! - `gpu develop up`: the same from a host frame, its planes uploaded
//!   ([`braw_rs::gpu::GpuDeveloper::develop_frame`]);
//! - `gpu download`: copying the three output planes to the host.
//!
//! Build with `--release --features bench` (and `gpu`). Times depend
//! heavily on other load on the machine: compare runs taken side by side.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use braw_rs::color::{Image, Pipeline};
use braw_rs::profile::{self, Stage};
use braw_rs::reconstruct::{convert_into, interpolate_into};
use braw_rs::{Camera, Frame, FrameMetadata, PipelineSettings, Planes, Rgb, decode_frame};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut runs = 10usize;
    let mut camera: Option<Camera> = None;
    let mut gpu = false;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => runs = args.next().ok_or("--runs needs a number")?.parse()?,
            "--camera" => camera = Some(Camera::new(&args.next().ok_or("--camera needs a name")?)),
            "--gpu" => gpu = true,
            _ => files.push((arg, camera.clone())),
        }
    }
    if files.is_empty() || runs == 0 {
        return Err("usage: bench [--runs N] [--gpu] [--camera TYPE] FRAME...".into());
    }
    // rayon's default, unless RAYON_NUM_THREADS says otherwise
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|t| t.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);
    println!("{threads} threads, {runs} runs, median / fastest in ms");
    #[cfg(feature = "gpu")]
    let device = if gpu { gpu::device() } else { None };
    #[cfg(not(feature = "gpu"))]
    if gpu {
        return Err("--gpu needs the gpu feature".into());
    }
    for (file, camera) in &files {
        let sample = std::fs::read(file)?;
        let frame = decode_frame(&sample)?;
        let name = std::path::Path::new(file)
            .file_name()
            .map_or(file.as_str(), |n| n.to_str().unwrap_or(file));
        println!(
            "\n{name}: {}x{} {:?}",
            frame.width(),
            frame.height(),
            frame.header.mode
        );
        bench_decode(&sample, runs)?;
        if let Some(camera) = camera {
            bench_develop(&sample, &frame, camera, runs)?;
            #[cfg(feature = "gpu")]
            if let Some((device, queue)) = &device {
                gpu::bench(device, queue, &sample, &frame, camera, runs)?;
            }
        }
    }
    Ok(())
}

fn report(what: &str, times: Vec<f64>) {
    let (median, fastest) = stats(times);
    println!("  {what:<14} {median:8.1} {fastest:8.1}");
}

fn bench_decode(sample: &[u8], runs: usize) -> braw_rs::Result<()> {
    // The decode, with the stage counters read after every run.
    let mut stages: Vec<[Duration; 5]> = Vec::new();
    decode_frame(sample)?;
    profile::take();
    let mut wall = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        decode_frame(sample)?;
        wall.push(ms(start.elapsed()));
        stages.push(profile::take());
    }
    report("decode", wall);
    for (i, stage) in Stage::ALL.iter().enumerate() {
        let what = match stage {
            Stage::Noise => "noise",
            Stage::Entropy => "entropy",
            Stage::Transform => "transform",
            Stage::TileDeblock => "tile deblock",
            Stage::FrameDeblock => "frame deblock",
        };
        report(what, stages.iter().map(|s| ms(s[i])).collect());
    }
    Ok(())
}

/// The analog gain a frame was recorded at.
fn frame_gain(sample: &[u8], camera: &Camera) -> Result<f32, Box<dyn std::error::Error>> {
    let meta = FrameMetadata::parse(sample)?;
    Ok(camera.analog_gain(meta.as_ref(), &braw_rs::ClipMetadata::default()))
}

/// The colour pipeline of a frame, with its recorded white balance and ISO.
fn pipeline_for(
    sample: &[u8],
    frame: &Frame,
    camera: &Camera,
) -> Result<Pipeline, Box<dyn std::error::Error>> {
    let settings = FrameMetadata::parse(sample)?
        .map(|m| PipelineSettings::from_frame_metadata(&m))
        .unwrap_or_default();
    Ok(camera
        .pipeline(frame.header.mode, &settings)
        .ok_or("camera without a colour calibration")?)
}

fn bench_develop(
    sample: &[u8],
    frame: &Frame,
    camera: &Camera,
    runs: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mode = frame.header.mode;
    let pipeline = pipeline_for(sample, frame, camera)?;
    let params = camera
        .params(mode, pipeline.gains, frame_gain(sample, camera)?)
        .ok_or("camera without sensor parameters")?;
    let crop = frame.rect();
    let mut planes = Planes::default();
    report(
        "interpolate",
        time(runs, || interpolate_into(frame, &params, &mut planes))?,
    );
    let mut data = vec![0f32; Rgb::len_for(crop)];
    report(
        "convert",
        time(runs, || convert_into(&planes, &params, crop, &mut data))?,
    );
    let rgb = Rgb {
        width: crop.width,
        height: crop.height,
        data,
        black: params.black,
    };
    let mut out = vec![0f32; Image::len_for(crop.width, crop.height)];
    report(
        "colour",
        time(runs, || pipeline.apply_into(&rgb, &mut out))?,
    );
    Ok(())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Run `f` once to warm up, then `runs` times, returning milliseconds.
fn time(runs: usize, mut f: impl FnMut() -> braw_rs::Result<()>) -> braw_rs::Result<Vec<f64>> {
    f()?;
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            f()?;
            Ok(ms(start.elapsed()))
        })
        .collect()
}

/// Median and minimum.
fn stats(mut times: Vec<f64>) -> (f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0])
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::{Camera, Frame, Instant, frame_gain, ms, pipeline_for, report};
    use braw_rs::gpu::{GpuDecoder, GpuDeveloper, Stage};

    /// A device with the adapter's limits, or `None` with a message.
    pub fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("no GPU adapter: {e}");
                return None;
            }
        };
        println!("GPU: {}", adapter.get_info().name);
        let descriptor = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        };
        pollster::block_on(adapter.request_device(&descriptor)).ok()
    }

    /// Run `f` once to warm up, then `runs` times, waiting for the GPU
    /// after each, returning milliseconds.
    fn time<T>(
        device: &wgpu::Device,
        runs: usize,
        mut f: impl FnMut() -> Result<T, Box<dyn std::error::Error>>,
    ) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        f()?;
        device.poll(wgpu::PollType::wait_indefinitely())?;
        (0..runs)
            .map(|_| {
                let start = Instant::now();
                f()?;
                device.poll(wgpu::PollType::wait_indefinitely())?;
                Ok(ms(start.elapsed()))
            })
            .collect()
    }

    pub fn bench(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample: &[u8],
        frame: &Frame,
        camera: &Camera,
        runs: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let pipeline = pipeline_for(sample, frame, camera)?;
        let params = camera
            .params(
                frame.header.mode,
                pipeline.gains,
                frame_gain(sample, camera)?,
            )
            .ok_or("camera without sensor parameters")?;
        let crop = frame.rect();
        let mut decoder = GpuDecoder::new(device);
        let mut developer = GpuDeveloper::with_pipelines(decoder.pipelines().clone());
        let c = braw_rs::decoder::decode_coefficients(sample)?;
        report(
            "coefficients",
            time(device, runs, || {
                Ok(braw_rs::decoder::decode_coefficients(sample)?)
            })?,
        );
        report(
            "gpu transform",
            time(device, runs, || {
                Ok(decoder.decode_coefficients(device, queue, &c)?)
            })?,
        );
        let gpu_frame = decoder.decode_coefficients(device, queue, &c)?;
        let p = Some(&pipeline);
        report(
            "gpu develop",
            time(device, runs, || {
                Ok(developer.develop(
                    device,
                    queue,
                    &gpu_frame,
                    &params,
                    crop,
                    p,
                    Stage::Encoded,
                )?)
            })?,
        );
        report(
            "gpu develop up",
            time(device, runs, || {
                Ok(developer.develop_frame(
                    device,
                    queue,
                    frame,
                    &params,
                    crop,
                    p,
                    Stage::Encoded,
                )?)
            })?,
        );
        let rgb = developer.develop(device, queue, &gpu_frame, &params, crop, p, Stage::Encoded)?;
        let n = crop.width * crop.height;
        let mut planes = [vec![0f32; n], vec![0f32; n], vec![0f32; n]];
        report(
            "gpu download",
            time(device, runs, || {
                let [r, g, b] = &mut planes;
                Ok(rgb.download_into(device, queue, [r, g, b])?)
            })?,
        );
        Ok(())
    }
}
