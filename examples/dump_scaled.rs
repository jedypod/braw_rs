//! Decode one frame sample at a scale and write the planes as little-endian
//! 16-bit words: luma, then the two chroma planes.
//!
//! `dump_scaled <sample.frame> <full|half|quarter|eighth> <out.bin>`

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: dump_scaled <sample.frame> <full|half|quarter|eighth> <out.bin>");
        std::process::exit(2);
    }
    let sample = std::fs::read(&args[1]).expect("read sample");
    let scale = match args[2].as_str() {
        "full" => braw_rs::Scale::Full,
        "half" => braw_rs::Scale::Half,
        "quarter" => braw_rs::Scale::Quarter,
        "eighth" => braw_rs::Scale::Eighth,
        other => {
            eprintln!("unknown scale {other}");
            std::process::exit(2);
        }
    };
    let frame = braw_rs::decode_frame_scaled(&sample, scale).expect("decode");
    eprintln!(
        "{:?} {:?} luma {}x{} chroma {}x{} incomplete {:?}",
        frame.header.mode,
        frame.scale,
        frame.luma_width,
        frame.luma_height,
        frame.chroma_width,
        frame.chroma_height,
        frame.incomplete_tiles
    );
    eprintln!(
        "tiles {:?} x {} rows of {}",
        frame.header.tile_widths, frame.header.tile_rows, frame.header.tile_height
    );
    let mut out = Vec::with_capacity(2 * (frame.luma.len() + 2 * frame.chroma[0].len()));
    for &v in &frame.luma {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for p in &frame.chroma {
        for &v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&args[3], out).expect("write");
}
