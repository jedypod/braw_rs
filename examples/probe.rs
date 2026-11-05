//! Print coded values around a pixel: `probe <frame> <x> <y>`.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = braw_rs::decode_frame(&std::fs::read(&a[1]).unwrap()).unwrap();
    let (x, y): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let w = f.width();
    for r in y.saturating_sub(2)..y + 3 {
        let row: Vec<u16> = (x.saturating_sub(2)..x + 3)
            .map(|c| f.luma[r * w + c])
            .collect();
        println!("Y row {r}: {row:?}");
    }
    for p in 0..2 {
        for r in y / 2 - 1..y / 2 + 2 {
            let row: Vec<i16> = (x / 2 - 1..x / 2 + 2)
                .map(|c| f.chroma[p][r * (w / 2) + c])
                .collect();
            println!("C{p} row {r}: {row:?}");
        }
    }
}
