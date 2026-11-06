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
//! Build with `--release --features bench`. Times depend heavily on other
//! load on the machine: compare runs taken side by side.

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
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => runs = args.next().ok_or("--runs needs a number")?.parse()?,
            "--camera" => camera = Some(Camera::new(&args.next().ok_or("--camera needs a name")?)),
            _ => files.push((arg, camera.clone())),
        }
    }
    if files.is_empty() || runs == 0 {
        return Err("usage: bench [--runs N] [--camera TYPE] FRAME...".into());
    }
    // rayon's default, unless RAYON_NUM_THREADS says otherwise
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|t| t.parse::<usize>().ok())
        .filter(|&t| t > 0)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);
    println!("{threads} threads, {runs} runs, median / fastest in ms");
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

fn bench_develop(
    sample: &[u8],
    frame: &Frame,
    camera: &Camera,
    runs: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mode = frame.header.mode;
    let params = camera
        .params(mode)
        .ok_or("camera without sensor parameters")?;
    let settings = FrameMetadata::parse(sample)?
        .map(|m| PipelineSettings::from_frame_metadata(&m))
        .unwrap_or_default();
    let pipeline: Pipeline = camera
        .pipeline(mode, &settings)
        .ok_or("camera without a colour calibration")?;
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
