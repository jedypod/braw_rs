//! Container test against a real clip, named by the `BRAW_SAMPLE` environment
//! variable. Skipped when the variable is not set.

use braw_rs::{Clip, FrameMetadata};

#[test]
fn real_clip() {
    let Some(path) = std::env::var_os("BRAW_SAMPLE") else {
        eprintln!("BRAW_SAMPLE not set; skipping");
        return;
    };
    let mut clip = Clip::open(&path).expect("open clip");
    let m = clip.metadata();
    println!("file:         {}", path.to_string_lossy());
    println!("fourcc:       {}", String::from_utf8_lossy(&clip.fourcc()));
    println!("frames:       {}", clip.frame_count());
    println!("frame rate:   {}", clip.frame_rate());
    println!("camera_type:  {:?}", m.camera_type());
    println!("crop_origin:  {:?}", m.crop_origin());
    println!("crop_size:    {:?}", m.crop_size());
    println!("bmdgen:       {:?}", m.viewing_bmdgen());
    println!("tone curve:   {:?}", m.tone_curve());
    println!(
        "3D LUT:       {:?}",
        m.post_3dlut().map(|l| (l.size, l.title, l.data.len()))
    );
    assert!(clip.frame_count() > 0);

    let fm = clip
        .frame_metadata(0)
        .expect("read frame metadata")
        .expect("bmdf atom");
    println!(
        "frame 0:      wkel {:?} wtin {:?} iso {:?} expo {:?} shutter {:?} aperture {:?} \
         focal {:?} focus {:?} nd {:?}",
        fm.white_balance_kelvin(),
        fm.white_balance_tint(),
        fm.iso(),
        fm.exposure(),
        fm.shutter(),
        fm.aperture(),
        fm.focal_length(),
        fm.focus_distance(),
        fm.nd_filter(),
    );

    let sample = clip.read_frame(0).expect("read frame 0");
    assert_eq!(FrameMetadata::parse(&sample).unwrap().as_ref(), Some(&fm));
    let bmdf_len = u32::from_be_bytes([sample[0], sample[1], sample[2], sample[3]]) as usize;
    assert_eq!(&sample[bmdf_len..bmdf_len + 4], b"braw");

    let last = clip.frame_count() - 1;
    assert!(clip.frame_metadata(last).unwrap().is_some());
}
