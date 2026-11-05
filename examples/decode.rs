//! Decode one frame of a clip to a 16-bit PPM.
//!
//! `decode <clip.braw> [frame] [out.ppm] [--linear|--film|--709] [--planes out.pgm]
//!  [--stage camera|wb|xyz|gamut|clipped] [--scale full|half|quarter|eighth]`
//!
//! The default output is Blackmagic Film (generation 5) in the Blackmagic
//! Wide Gamut; `--linear` writes scene-linear values scaled so that 1.0 maps
//! to 65535, `--709` writes Rec.709 primaries with the BT.1886 inverse EOTF.
//! `--planes` writes the coded luma plane instead (no colour processing).
//! `--stage` stops the colour pipeline early and writes that stage
//! scene-linear: camera RGB, white-balanced camera RGB, CIE XYZ (D65), the
//! output gamut before or after the saturation soft clip.
//! `--scale` decodes a reduced picture. Clips recorded through a 2x
//! anamorphic lens are desqueezed vertically (`--no-desqueeze` keeps the
//! coded aspect).

use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: decode <clip.braw> [frame] [out.ppm] [--linear|--film|--709] [--planes out.pgm] [--stage camera|wb|xyz|gamut|clipped] [--scale full|half|quarter|eighth]"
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
    let frame = braw_rs::decode_frame_scaled(&sample, scale).expect("decode");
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
    let camera = meta.camera_type().unwrap_or_default().to_string();
    let params = braw_rs::camera::params(&camera, frame.header.mode)
        .unwrap_or_else(|| panic!("no reconstruction parameters known for camera {camera:?}"));
    let mode = frame.header.mode;
    let at = |v: f32| frame.scale.apply(mode, v as u32) as usize;
    let (ox, oy) = meta
        .crop_origin()
        .map(|p| (at(p[0]), at(p[1])))
        .unwrap_or((0, 0));
    let (ow, oh) = meta
        .crop_size()
        .map(|p| (at(p[0]), at(p[1])))
        .unwrap_or((frame.width() - 2 * ox, frame.height() - 2 * oy));
    let t = std::time::Instant::now();
    let rect = braw_rs::reconstruct::Rect {
        x: ox,
        y: oy,
        width: ow,
        height: oh,
    };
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
    let kelvin = frame_meta
        .as_ref()
        .and_then(|m| m.white_balance_kelvin())
        .unwrap_or(5600);
    let tint = frame_meta
        .as_ref()
        .and_then(|m| m.white_balance_tint())
        .unwrap_or(0);
    let iso = frame_meta.as_ref().and_then(|m| m.iso()).unwrap_or(800);
    let generation = meta.viewing_bmdgen().unwrap_or(5) as u8;
    let mut pipeline = braw_rs::color::Pipeline::for_camera(
        &camera,
        generation,
        kelvin,
        tint as f32,
        iso,
        0.0,
        gamut,
        transfer,
    )
    .unwrap_or_else(|| panic!("no colour calibration known for camera {camera:?}"));
    if !braw_rs::color::soft_clip_enabled(&camera, params.method) {
        pipeline = pipeline.without_soft_clip();
    }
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
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).expect("create"));
    write!(f, "P6\n{} {}\n65535\n", image.width, image.height).unwrap();
    let mut buf = Vec::with_capacity(image.data.len() * 2);
    for &v in &image.data {
        let q = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        buf.extend_from_slice(&q.to_be_bytes());
    }
    f.write_all(&buf).unwrap();
    eprintln!("wrote {out}");
}
