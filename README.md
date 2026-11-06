# braw_rs

Pure-Rust decoder for Blackmagic RAW (`.braw`) clips. One frame sample in,
the sensor's coded planes out; from there, full-resolution linear camera
RGB and, with the colour module, display-ready pixels.

The format is described in `docs/format.md`. The coded planes are
decoded bit for bit across every bitstream version and block layout that
has been seen in the wild.

```rust
let mut clip = braw_rs::Clip::open("clip.braw")?;
let sample = clip.read_frame(0)?;
let frame = braw_rs::decode_frame(&sample)?;      // 12-bit luma + two chroma planes
let meta = clip.metadata();
let camera = meta.camera_type().unwrap_or_default();
let params = braw_rs::camera::params(camera, frame.header.mode).unwrap();
let rgb = braw_rs::reconstruct_rgb(&frame, &params, crop)?;   // linear camera RGB, f32
```

Frames can also be decoded at a reduced size straight from the
coefficients, without decoding the full picture first:

```rust
let half = braw_rs::decode_frame_scaled(&sample, braw_rs::Scale::Half)?;
```

`Scale::Half`, `Quarter` and `Eighth` shrink the picture by 2, 4 and 8, or
by 3/2, 3 and 6 in the large-block layout. The banded and four-colour
layouts stop at the quarter scale, so `Eighth` returns the quarter-scale
planes there. `Scale::apply` converts crop rectangles to the decoded size,
and `reconstruct_rgb` turns reduced frames into RGB like full-size ones.

Clips shot through a 2x anamorphic lens (`ClipMetadata::anamorphic()`
returns `"2x"`) are desqueezed by `reconstruct_desqueezed`, which halves
the number of rows:

```rust
let rgb = match meta.anamorphic().and_then(braw_rs::Desqueeze::from_metadata) {
    Some(d) => braw_rs::reconstruct_desqueezed(&frame, &params, crop, d)?,
    None => braw_rs::reconstruct_rgb(&frame, &params, crop)?,
};
```

`color::Pipeline::apply` takes that RGB to display in one pass. To work
with the image between steps, run the stages one at a time; each returns
a full image:

```rust
let pipeline = braw_rs::color::Pipeline::for_camera(
    camera, 5, kelvin, tint, iso, 0.0, Gamut::Rec709, Transfer::Bt1886,
).unwrap();
let wb = pipeline.white_balance(&rgb);          // white-balanced camera RGB
let xyz = pipeline.to_xyz(&wb);                 // CIE XYZ, D65 white
let gamut = pipeline.to_gamut(&wb);             // linear Rec.709
let clipped = pipeline.soft_clip(&gamut);       // saturation soft clip
let out = pipeline.encode(&clipped);            // exposure + BT.1886
```

Intermediate images keep the 16-bit scale and black offset of the
reconstructed RGB; `encode` with `Transfer::Linear` turns any of them
into scene-linear values. The same stages are free functions in
`braw_rs::color` (`white_balance`, `transform`, `soft_clip`, `encode`)
taking explicit gains, matrices (`camera_to_xyz`, `camera_to_gamut`) and
scales. The staged result equals the one-pass result up to `f32`
rounding of the intermediate images.

`examples/decode.rs` turns a frame into a 16-bit PPM in Blackmagic Film,
scene-linear or Rec.709, or, with `--stage camera|wb|xyz|gamut|clipped`,
writes that stage of the colour pipeline scene-linear. `--scale` picks a
reduced decode size; anamorphic clips are desqueezed unless
`--no-desqueeze` is given.

## What is decoded

- Container: QuickTime demux of the `brxq`/`brvn` video track, clip
  metadata (camera, crop, viewing settings, tone curve, embedded 3D LUT)
  and per-frame metadata (white balance, ISO, exposure, lens).
- Coded picture: all five bitstream versions and the four block layouts:
  the classic single-stream layout (URSA Mini Pro 4.6K, Pocket 4K/6K,
  external recorders), the banded multi-stream layout (PYXIS 6K, Cinema
  Camera 6K), the large-block layout (URSA Cine 12K/17K, URSA Mini Pro 12K
  at full resolution) and the four-colour layout (12K sensors at scaled
  resolutions). Entropy decoding, dequantisation, coefficient noise, the
  inverse transforms and deblocking are verified bit-exact on 24 test
  frames covering all four layouts.
- Reduced scales: half, quarter and eighth decodes of every layout are
  verified bit-exact on 24 test decodes of 8 frames covering all four
  layouts, and their reconstruction agrees with the expected reduced-scale
  RGB to about 3e-6.
- Anamorphic desqueeze (2x) for the colour-ratio cameras, at full and
  reduced scales, in code values and in linear light; agrees with the
  expected output to about 2e-6.
- Reconstruction: the three chroma reconstruction methods (luma-guided,
  colour ratio, four-colour lattice), colour-difference to RGB and the
  companding curve, giving linear sensor RGB. Agrees with the expected
  test output to about 1e-7 for the ratio and lattice methods; the
  luma-guided method uses an exact reciprocal, which leaves about 0.2% of
  chroma samples one code away from the expected output.
- Colour: white balance (two-illuminant camera model), camera-to-XYZ
  and camera-to-gamut matrices for the cameras in
  `src/camera_color.rs`, the Blackmagic Wide Gamut, Rec.709, Rec.2020,
  P3-D65 and XYZ gamuts, generation-5 saturation soft clip, and the Blackmagic Film (generation 5), linear,
  Rec.709 and BT.1886 transfer functions.

Cameras with built-in sensor parameters: URSA Mini Pro 4.6K, Pocket Cinema
Camera 4K (and clips written by firmware that reports that name), PYXIS 6K,
Cinema Camera 6K, PYXIS 12K, URSA Mini Pro 12K, URSA Cine 12K LF, URSA Cine
17K 65, and Panasonic EVA1 clips recorded by an external recorder. Other
cameras decode to coded planes; reconstruction needs a
`CameraParams` from the caller.

## Status and limits

- Tiles decode, and reconstruction and colour processing run, in
  parallel on rayon (feature `parallel`, on by default). In release mode
  on a 32-thread desktop CPU a 4.6K frame decodes in about 65 ms,
  reconstructs in 85 ms and colour-processes in 35 ms; a 6K frame takes
  about 130, 180 and 125 ms. A 12K frame (12288x8040) reconstructs in
  about 760 ms.
- Anamorphic clips are returned at the coded aspect; no desqueeze is
  applied.
- Reconstruction at reduced scales is approximate. Banded, four-colour
  and large-block frames go through the full-scale interpolation at the
  smaller size. The result is close to the expected reduced-scale RGB
  but not equal to it. The mean error is around 1e-3 of the linear
  output, with larger local errors. Classic-layout frames keep full-size chroma at
  reduced scales and are not reconstructed. `reconstruct_rgb` returns an
  error for them.
- Highlight recovery, the generation-4 colour science, the parametric
  tone curve, the "Video"/"Extended Video" transfer functions and
  third-party log curves are not implemented.
- The four-colour sensors' shadow chroma stage uses constants verified
  in the recording modes tested; other modes may use others.
- Stream versions 3 and 4 banded clips with fewer than four streams and
  the post-filter variant selected by header flag bit 1 have not been seen
  and are untested.

## Testing

`cargo test` runs unit tests and synthetic container tests. The
bit-exactness and reconstruction tests read fixtures (frame samples with
their expected decoded planes and processed output) from the directory named by
`BRAW_FIXTURES`; they are made by tooling outside the repository and the
tests are skipped without them. `BRAW_SAMPLE` points the container test
at a real clip.

## License

MIT.
