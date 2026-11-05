//! Compare a decode against an expected decode: `diff <name.frame> <name.decoded>`.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let sample = std::fs::read(&a[1]).unwrap();
    let expect = std::fs::read(&a[2]).unwrap();
    let f = braw_rs::decode_frame(&sample).unwrap();
    let (cw, ch) = (f.width(), f.height());
    let w: Vec<i16> = expect
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    let (mbw, mbh) = (f.header.mb_width() as usize, f.header.mb_height() as usize);
    let mut hist = std::collections::BTreeMap::new();
    let mut mag = std::collections::BTreeMap::new();
    let mut shown = 0;
    for y in 0..ch {
        for x in 0..cw {
            let v = f.luma[y * cw + x] as i32;
            let r = w[y * cw + x] as i32;
            if v != r {
                *hist.entry((y % mbh, x % mbw)).or_insert(0) += 1;
                *mag.entry((v - r).clamp(-20, 20)).or_insert(0) += 1;
                if shown < 10 {
                    println!("luma ({x},{y}) mine {v} ref {r}");
                    shown += 1;
                }
            }
        }
    }
    println!("luma diff positions in MB: {hist:?}");
    println!("luma diff magnitudes: {mag:?}");
    let (hw, hh) = (cw / 2, ch / 2);
    for p in 0..2 {
        let mut hist = std::collections::BTreeMap::new();
        let mut mag = std::collections::BTreeMap::new();
        let mut shown = 0;
        for y in 0..hh {
            for x in 0..hw {
                let v = f.chroma[p][y * hw + x] as i32;
                let r = w[cw * ch + p * hw * hh + y * hw + x] as i32;
                if v != r {
                    *hist.entry((y % (mbh / 2), x % (mbw / 2))).or_insert(0) += 1;
                    *mag.entry((v - r).clamp(-20, 20)).or_insert(0) += 1;
                    if shown < 6 {
                        println!("chroma{p} ({x},{y}) mine {v} ref {r}");
                        shown += 1;
                    }
                }
            }
        }
        println!("chroma{p} diff positions in block: {hist:?}");
        println!("chroma{p} diff magnitudes: {mag:?}");
    }
}
