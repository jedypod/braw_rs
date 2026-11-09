# braw_rs

Pure-Rust decoder for Blackmagic RAW (`.braw`) clips. One frame sample in,
the sensor's coded planes out; from there, full-resolution linear camera
RGB and, with the colour module, display-ready pixels.

The format is described in `docs/format.md`. The coded planes are
decoded bit for bit across every bitstream version and block layout that
has been seen in the wild.

```rust
let mut clip = braw_rs::Clip::open("clip.braw")?;
let camera = braw_rs::Camera::from_clip(&clip);  // looked up once
let sample = clip.read_frame(0)?;
let frame = braw_rs::decode_frame(&sample)?;      // 12-bit luma + two chroma planes
let mode = frame.header.mode;
let meta = braw_rs::FrameMetadata::parse(&sample)?;
let settings = meta
    .as_ref()
    .map(braw_rs::PipelineSettings::from_frame_metadata)
    .unwrap_or_default();
let pipeline = camera.pipeline(mode, &settings).unwrap(); // as-shot colour
let gain = camera.analog_gain(meta.as_ref(), clip.metadata());
let params = camera.params(mode, pipeline.gains, gain).unwrap();
let crop = clip.metadata().crop_rect(mode, frame.scale).unwrap_or(frame.rect());
let rgb = braw_rs::reconstruct_rgb(&frame, &params, crop)?;   // linear camera RGB, f32
```

Every state of the image is a value you can stop at:

| Stage | Type | Produced by |
| --- | --- | --- |
| Frame sample | `Vec<u8>` | `Clip::read_frame`, `container::read_sample` |
| Dequantised coefficients | `Coefficients` | `decode_coefficients`, `decode_coefficients_scaled`, turned into a `Frame` by `decoder::transform` |
| Coded planes before the tile-boundary deblocking | `Frame` | `decode_frame_with` with `DecodeOptions { deblock: false }` |
| Coded planes | `Frame` | `decode_frame`, `decode_frame_scaled`, `decoder::deblock` |
| Interpolated luma and colour differences | `Planes` | `reconstruct::interpolate` |
| Linear camera RGB | `Rgb`, `RgbPlanes` | `reconstruct::convert`, `reconstruct_rgb`, `convert_planar` |
| White-balanced camera RGB | `Rgb` | `Pipeline::white_balance` |
| CIE XYZ or output gamut | `Rgb` | `Pipeline::to_xyz`, `Pipeline::to_gamut` |
| Soft-clipped gamut | `Rgb` | `Pipeline::soft_clip` |
| Encoded output | `Image` | `Pipeline::encode`, `Pipeline::apply` |

The reconstruction and colour stages have `_into` forms
(`interpolate_into`, `convert_into`, `reconstruct_into`,
`convert_planar_into`, `Pipeline::apply_into`, `white_balance_into` and
so on) that write into caller buffers, so one set of buffers serves a
whole clip. A buffer may be larger than needed; one that is too small is
an `InvalidArgument` error. `Frame::plane_sizes`, `Planes::size_for`,
`Rgb::len_for` and `Image::len_for` give the sizes before the first
decode. To read frames on several threads, take the sample locations
from the `Clip` and give each thread its own `File` (`Clip::path`) to
read them with `container::read_sample`.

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
let settings = braw_rs::PipelineSettings {
    gamut: Gamut::Rec709,
    transfer: Transfer::Bt1886,
    ..braw_rs::PipelineSettings::from_frame_metadata(&frame_meta)   // white balance, ISO
};
let pipeline = camera.pipeline(mode, &settings).unwrap();     // soft clip per camera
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
scales. The gains and matrices are derived in `f64`; the per-pixel work
runs in `f32`, one rounded operation at a time in a fixed order
(`Pipeline::to_f32`, `PipelineF32`), so the staged result equals the
one-pass result exactly.

`examples/decode.rs` turns a frame into a 16-bit PPM in Blackmagic Film,
scene-linear or Rec.709, or, with `--stage camera|wb|xyz|gamut|clipped`,
writes that stage of the colour pipeline scene-linear; `--stage planes`
writes the interpolated luma instead. `--scale` picks a reduced decode
size, `--no-deblock` skips the deblocking filter, and anamorphic clips
are desqueezed unless `--no-desqueeze` is given; `--gpu` runs the frame
on the GPU. `examples/bench.rs` (feature `bench`, and `gpu` for
`--gpu`) times every stage of the decode, reconstruction and colour
processing of frame samples.

## GPU decoding

The `gpu` feature (off by default) runs the inverse transforms,
deblocking, reconstruction and colour pipeline on a GPU through
[wgpu](https://wgpu.rs), with a device the application provides; the
crate enables no wgpu backend itself. Results stay in GPU buffers for
the application to use in place:

```rust
let mut decoder = braw_rs::gpu::GpuDecoder::new(&device);
let mut developer = braw_rs::gpu::GpuDeveloper::with_pipelines(decoder.pipelines().clone());
let frame = decoder.decode(&device, &queue, &sample)?;      // GpuFrame: planes on the GPU
// or decoder.decode_scaled(&device, &queue, &sample, braw_rs::Scale::Quarter)?
let rgb = developer.develop(&device, &queue, &frame, &params, crop, Some(&pipeline),
                            braw_rs::gpu::Stage::Encoded)?;  // GpuRgb: three f32 planes
let planes = rgb.download(&device, &queue)?;                 // RgbPlanes, when needed
```

Every decode scale runs on the GPU: `decode_scaled` (or
`decode_coefficients_scaled` and `record_decode`) transforms a reduced
frame there, and `develop` reconstructs it at its scale, with the crop
`ClipMetadata::crop_rect(mode, scale)` gives. `develop_frame` takes a
host `Frame` instead (any decode scale), and
`Stage` stops at camera RGB, white balance, gamut, XYZ or the soft
clip. Underneath the convenience types, `decode_footprint` and
`develop_footprint` list every buffer a frame needs at its scale
(`BufferRequest`: size and usage, known from the header before
decoding), and
`GpuPipelines::record_decode` and `record_develop` record into the
application's encoder with the application's buffers, which may be
regions of one arena; bindings that are too small, misaligned or lack a
usage are refused with a `GpuError`. Reconstruction runs in row bands
(`set_band_rows`, `default_band_rows`) so that the lattice method's
scratch fits the device's limits. Recording packs its uploads on the
calling thread, with no rayon work, so it may run under the
application's own locks; `GpuPipelines::with_packing(Packing::Parallel)`
packs on the caller's rayon pool instead, faster for large frames but
only safe where no job of that pool takes such a lock (a thread waiting
in a rayon join runs other jobs). The convenience types pack in
parallel.

Entropy decoding stays on the host. A tile is one serial stream: its
symbols are interleaved over the streams block by block and the DC
prediction chains through every macroblock of the tile, so a frame
offers only 100 to 256 independent lanes of work, each 1000 to 2000
macroblocks long. The host decodes the coefficients (with their noise)
and the GPU starts from them; a reduced scale decodes only the
coefficients its shorter transforms read, a quarter of the full set or
less below the half scale.

Parity with the host, checked on every fixture frame by `tests/gpu.rs`:

| Stage | Parity |
| --- | --- |
| Transform and deblocking (`GpuFrame`), every scale | bit-exact, with and without the boundary deblocking |
| Camera RGB, every scale and chroma method | bit-exact |
| White balance, gamut, XYZ, soft clip | bit-exact |
| Encoded, linear transfer | bit-exact |
| Encoded, curved transfers | within 1e-6 (largest measured 7.2e-7) |

The shaders repeat the host's arithmetic operation for operation:
every product rounded on its own (an XOR with a zero read from a
storage buffer keeps the compiler from fusing or simplifying across
operations), divisions corrected to the correctly rounded quotient and
the host's clamp semantics. The transfer functions use the GPU's `pow`
and `log`, which are not correctly rounded; that is the only stage with
a tolerance. Every per-pixel pass is single precision on the host too,
the lattice interpolation included, with the weights and matrices
derived in double precision; that is what makes the staged and one-pass
colour results equal.

Not on the GPU: entropy decoding and the anamorphic desqueeze.

Times on an RTX 3060 and a 32-thread desktop CPU (`examples/bench.rs
--gpu`, fastest of 7 runs, on a machine shared with other work), in
ms. GPU times include the uploads and wait for the GPU; "GPU develop"
reads the planes the GPU decode left on the device.

| Frame | Host decode | GPU decode (host coefficients + GPU transform) | Host interpolate + convert + colour | GPU develop | GPU develop from a host frame | Download of three f32 planes |
| --- | --- | --- | --- | --- | --- | --- |
| 4.6K classic | 29 | 24 + 12 | 36 + 20 + 32 | 10 | 15 | 91 |
| 6K banded | 83 | 41 + 25 | 91 + 34 + 74 | 21 | 32 | 177 |
| 12K four-colour | 129 | 50 + 28 | 114 + 39 + 59 | 20 | 35 | 221 |
| 12K large | 698 | 277 + 140 | 835 + 203 + 535 | 114 | 230 | 1026 |
| 17K large | 554 | 194 + 119 | 575 + 216 + 337 | 140 | 274 | 1059 |

At the reduced scales (17K large frame and 12K four-colour frame; host
coefficients + GPU transform, against the host decode, in ms):

| Frame | Scale | Host decode | GPU decode |
| --- | --- | --- | --- |
| 17K large | half (2/3) | 236 | 41 + 50 |
| 17K large | quarter (1/3) | 40 | 22 + 28 |
| 17K large | eighth (1/6) | 17 | 11 + 11 |
| 12K four-colour | half | 24 | 14 + 24 |
| 12K four-colour | quarter | 9 | 7 + 9 |

The half scale of the large layout, which keeps the deblocking filter,
is where the GPU saves most. Below it the host's reduced transforms are
cheap and the host decode is as fast or faster; the GPU route then
serves to keep the planes on the device for the reconstruction.

Reading the planes back is the slowest step, which is why the API
keeps them on the GPU. The coefficient upload is two bytes per coded
sample (300 MB for a 12K large frame), the same as uploading the
decoded planes; a sparse upload would shrink it.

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
  inverse transforms and deblocking are verified bit-exact on 28 test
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

Cameras with built-in sensor parameters (`src/camera.rs`, 86 records
including calibration variants): every Blackmagic camera that records
Blackmagic RAW (URSA Mini Pro 4.6K/4.6K G2/12K/12K OLPF, URSA Broadcast
and Broadcast G2, URSA Cine 12K LF/17K 65/Immersive and their 100G
models, PYXIS 6K/12K, Cinema Camera 6K, Pocket Cinema Camera 4K/6K/6K
G2/6K Pro, Studio and Micro Studio cameras) and the cameras whose raw
output Blackmagic recorders write as Blackmagic RAW: Canon EOS C300 Mark
II, Fujifilm GFX100/GFX100 II/GFX100S/GFX100S II/X-H2/X-H2s/X-S20/X-T5/
X-T50/X-M5, Leica SL2-S/SL3-S, Nikon Z6/Z6 II/Z7/Z7 II, Panasonic EVA1,
BGH1, BS1H, G9II, GH5S, GH6, GH7, S1, S1H, S1II, S1IIE, S1RII, S5, S5D,
S5II, S5IIX, UB10 and UB50, SIGMA fp and fp L, and Z CAM E2, E2-M4,
E2-F6 and E2-S6. Clips are matched by their `camera_type`, calibration
variant and analog gain. Other cameras decode to coded planes;
reconstruction needs a `CameraParams` from the caller.

## Status and limits

- Tiles decode, and reconstruction and colour processing run, in
  parallel on rayon (feature `parallel`, on by default), or on a GPU
  (feature `gpu`, see "GPU decoding"). In release mode
  on a 32-thread desktop CPU a 4.6K frame decodes in about 65 ms,
  reconstructs in 85 ms and colour-processes in 35 ms; a 6K frame takes
  about 130, 180 and 125 ms. A 12K frame (12288x8040) reconstructs in
  about 760 ms.
- Only the 2x anamorphic squeeze is desqueezed, and only for the
  colour-ratio cameras: `reconstruct_desqueezed` returns an error for the
  luma-guided and four-colour methods, and other squeeze factors keep the
  coded aspect. The desqueeze filters the interpolated planes before the
  conversion to RGB, so it is part of `reconstruct_desqueezed` and there
  is no desqueeze of an existing `Rgb`.
- Highlight recovery, the generation-4 colour science, the parametric
  tone curve, the "Video"/"Extended Video" transfer functions and
  third-party log curves are not implemented.
- The four-colour sensors' shadow chroma stage uses constants verified
  in the recording modes tested; other modes may use others.
- Stream versions 3 and 4 banded clips with fewer than four streams and
  the post-filter variant selected by header flag bit 1 have not been seen
  and are untested.

## Testing

`cargo test` runs unit tests and synthetic container tests;
`cargo test --features gpu` adds the GPU tests, which skip when the
machine has no GPU adapter. The
bit-exactness and reconstruction tests read fixtures (frame samples with
their expected decoded planes and processed output) from the directory named by
`BRAW_FIXTURES`; they are made by tooling outside the repository and the
tests are skipped without them. A sample carries no clip metadata, so
`braw_rs::fixtures::FIXTURES` lists, for every fixture frame, what its
source clip recorded (camera type, crop, colour generation, anamorphic
squeeze, frame rate); applications that wrap the frames in a container of
their own for tests read the same list. `BRAW_SAMPLE` points the container
test at a real clip.

## License

MIT.
