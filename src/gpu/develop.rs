//! Reconstruction and the colour stages on the GPU: [`crate::reconstruct`]
//! and [`crate::color::Pipeline`], operation for operation.

use super::{
    BufferRequest, GpuError, GpuPipelines, Part, Slot, Staging, Upload, bind, binding_entry,
    check_limits, f32_constant, read_buffers_with, record_uploads,
};
use crate::color::{self, Pipeline};
use crate::decoder::{Frame, PlaneSizes};
use crate::error::Error;
use crate::header::{FrameHeader, Mode};
use crate::reconstruct::{self, CameraParams, Path, Rect, RgbPlanes};
use crate::scale::Scale;

/// Invocations per side of a workgroup.
const GROUP_SIDE: u32 = 16;
/// 32-bit words of the parameter block of one band.
const PARAMS_WORDS: usize = 100;
/// Words of one entry of a lattice axis table: the first neighbour and
/// two f64 weights.
const AXIS_WORDS: usize = 5;

/// Rows of the luma plane a band of output rows reads beyond each of its
/// edges (inside the picture). The luma-guided and colour-ratio
/// interpolations read one row either side; the lattice interpolation
/// reads the chroma sample rows around a row and the luma rows of their
/// cells, up to two rows above and three below. The colour-difference
/// planes are read over half as many rows, rounded up.
pub const DEVELOP_INPUT_HALO: usize = 3;

/// How far down the colour pipeline [`GpuDeveloper::develop_frame`] goes,
/// mirroring the host's stages.
///
/// | Stage | Host equivalent |
/// | --- | --- |
/// | `Camera` | [`reconstruct::interpolate`] then [`reconstruct::convert_planar`] |
/// | `WhiteBalanced` | [`Pipeline::white_balance`] of that |
/// | `Gamut` | [`Pipeline::to_gamut`] of the white-balanced image |
/// | `Xyz` | [`Pipeline::to_xyz`] of the white-balanced image |
/// | `SoftClipped` | [`Pipeline::soft_clip`] of the gamut image |
/// | `Encoded` | [`Pipeline::encode`] of the soft-clipped image, which is [`Pipeline::apply`] |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    /// Linear camera RGB, 16-bit scale, black at [`CameraParams::black`].
    /// Needs no colour pipeline.
    #[default]
    Camera,
    /// White-balanced camera RGB.
    WhiteBalanced,
    /// Linear output gamut.
    Gamut,
    /// CIE XYZ, D65 white.
    Xyz,
    /// The output gamut after the saturation soft clip (unchanged when the
    /// pipeline has none).
    SoftClipped,
    /// Exposure and transfer function. The transfer functions use the
    /// device's `pow` and `log`, which GPUs do not round correctly, so
    /// this stage alone may differ from the host, by a few units in the
    /// last place of `f32`: at most 7.2e-7 in absolute value on the test
    /// frames (the tests allow 1e-6), far below one 16-bit output code.
    /// With [`color::Transfer::Linear`] it equals the host bit for bit.
    Encoded,
}

impl Stage {
    fn index(self) -> u32 {
        match self {
            Stage::Camera => 0,
            Stage::WhiteBalanced => 1,
            Stage::Gamut => 2,
            Stage::Xyz => 3,
            Stage::SoftClipped => 4,
            Stage::Encoded => 5,
        }
    }
}

/// What the GPU needs to know about a frame's coded planes: the codec
/// mode, the decode scale and the plane sizes. Known from the header
/// before decoding ([`FrameShape::new`]) or taken from a decoded frame
/// ([`FrameShape::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameShape {
    /// Codec mode.
    pub mode: Mode,
    /// The scale the planes are decoded at (after [`Scale::effective`]).
    pub scale: Scale,
    /// Plane sizes.
    pub sizes: PlaneSizes,
}

impl FrameShape {
    /// The shape of a picture with header `header` decoded at `scale`.
    pub fn new(header: &FrameHeader, scale: Scale) -> FrameShape {
        FrameShape {
            mode: header.mode,
            scale: scale.effective(header.mode),
            sizes: Frame::plane_sizes(header, scale),
        }
    }

    /// The shape of a decoded frame.
    pub fn of(frame: &Frame) -> FrameShape {
        FrameShape {
            mode: frame.header.mode,
            scale: frame.scale,
            sizes: frame.sizes(),
        }
    }

    #[cfg(test)]
    fn rect(&self) -> Rect {
        Rect {
            x: 0,
            y: 0,
            width: self.sizes.luma.0,
            height: self.sizes.luma.1,
        }
    }
}

/// Bytes of a frame's luma plane on the GPU: the codes two per 32-bit
/// word, the even sample in the low half, row-major.
pub fn luma_bytes(shape: &FrameShape) -> u64 {
    (shape.sizes.luma_len() as u64).div_ceil(2).max(1) * 4
}

/// Bytes of each of a frame's colour-difference planes on the GPU: the
/// signed differences two per 32-bit word, like the luma.
pub fn chroma_bytes(shape: &FrameShape) -> u64 {
    (shape.sizes.chroma_len() as u64).div_ceil(2).max(1) * 4
}

/// Bytes of each output plane for a crop: `width * height` `f32`.
pub fn rgb_plane_bytes(crop: Rect) -> u64 {
    (crop.width * crop.height * 4).max(4) as u64
}

/// Three `f32` planes made on the GPU.
#[derive(Debug)]
pub struct GpuRgb {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The R, G and B planes, `width * height` values each, row-major,
    /// with `STORAGE | COPY_SRC` usage.
    pub planes: [wgpu::Buffer; 3],
    /// Black level of the values: [`CameraParams::black`] at
    /// [`Stage::Camera`], the pipeline's black for the later linear
    /// stages, 0 for [`Stage::Encoded`].
    pub black: f32,
}

impl GpuRgb {
    /// Copy the planes to the host. Waits for the GPU.
    pub fn download(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<RgbPlanes, GpuError> {
        let n = self.width * self.height;
        let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; n]);
        let [r, g, b] = &mut planes;
        self.download_into(device, queue, [r, g, b])?;
        Ok(RgbPlanes {
            width: self.width,
            height: self.height,
            planes,
            black: self.black,
        })
    }

    /// Copy the planes into caller-owned slices of at least
    /// `width * height` values each ([`RgbPlanes::len_for`]), for reusing
    /// them from frame to frame; the first that many of each are written.
    /// Waits for the GPU. A slice that is too small is an error, as for
    /// the host's `_into` forms.
    pub fn download_into(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: [&mut [f32]; 3],
    ) -> Result<(), GpuError> {
        let n = self.width * self.height;
        if out.iter().any(|plane| plane.len() < n) {
            return Err(Error::InvalidArgument("output buffer too small").into());
        }
        let [r, g, b] = &self.planes;
        let mut out = out;
        read_buffers_with(device, queue, &[r, g, b], (n * 4) as u64, |i, bytes| {
            copy_floats(bytes, &mut out[i][..n]);
        })
    }
}

/// Little-endian `f32` values from `bytes` into `out`, in parallel with the
/// `parallel` feature: reading mapped memory is slow on one thread.
fn copy_floats(bytes: &[u8], out: &mut [f32]) {
    const CHUNK: usize = 1 << 16;
    let copy = |(dst, src): (&mut [f32], &[u8])| {
        for (d, s) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(CHUNK)
            .zip(bytes.par_chunks(4 * CHUNK))
            .for_each(copy);
    }
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(CHUNK)
        .zip(bytes.chunks(4 * CHUNK))
        .for_each(copy);
}

/// The reconstruction's part of [`GpuPipelines`].
#[derive(Debug, Clone)]
pub(super) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    lattice_weights: wgpu::ComputePipeline,
    direct: wgpu::ComputePipeline,
    guided: wgpu::ComputePipeline,
    ratio: wgpu::ComputePipeline,
    lattice: wgpu::ComputePipeline,
}

/// The develop shader with its constants filled in.
fn shader_source() -> String {
    use color::{
        FILM5_A, FILM5_B, FILM5_C, FILM5_CUT, FILM5_D, FILM5_E, REC709_CUT, REC709_GAIN,
        REC709_OFFSET, REC709_POWER, REC709_SLOPE, SRGB_CUT, SRGB_GAIN, SRGB_OFFSET, SRGB_SLOPE,
    };
    let mut source = String::new();
    for (name, v) in [
        ("C_SUM_FLOOR", color::SOFT_CLIP_SUM_FLOOR),
        ("C_FILM_A", FILM5_A),
        ("C_FILM_B", FILM5_B),
        ("C_FILM_C", FILM5_C),
        ("C_FILM_D", FILM5_D),
        ("C_FILM_E", FILM5_E),
        ("C_FILM_CUT", FILM5_CUT),
        ("C_709_CUT", REC709_CUT),
        ("C_709_SLOPE", REC709_SLOPE),
        ("C_709_GAIN", REC709_GAIN),
        ("C_709_POWER", REC709_POWER),
        ("C_709_OFFSET", REC709_OFFSET),
        ("C_INV_GAMMA", color::INV_GAMMA),
        ("C_SRGB_CUT", SRGB_CUT),
        ("C_SRGB_SLOPE", SRGB_SLOPE),
        ("C_SRGB_GAIN", SRGB_GAIN),
        ("C_SRGB_OFFSET", SRGB_OFFSET),
    ] {
        source += &format!("const {name}: f32 = {};\n", f32_constant(v));
    }
    source += include_str!("arith.wgsl");
    source += include_str!("f64.wgsl");
    source += include_str!("develop.wgsl");
    source
}

impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                // The parameters: one block per band.
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: false };
        // The parameters are a uniform, read by every invocation. Every
        // storage binding is read-write, even those the shaders only read:
        // wgpu tracks usage per buffer within a dispatch, and a buffer
        // bound once read-only and once read-write conflicts, so this lets
        // a caller sub-allocate every storage request from one buffer.
        let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform)];
        entries.extend((1..=8).map(|b| buffer(b, storage)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("braw develop"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("braw develop"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("braw develop"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Pipelines {
            lattice_weights: pipeline("lattice_weights"),
            direct: pipeline("develop_direct"),
            guided: pipeline("develop_guided"),
            ratio: pipeline("develop_ratio"),
            lattice: pipeline("develop_lattice"),
            layout,
        }
    }
}

/// Reconstructs frames and runs the colour stages on one wgpu device.
///
/// The input is a frame's coded planes; [`GpuDeveloper::develop_frame`]
/// uploads them from a host [`Frame`]. The output is three `f32` planes
/// (R, G, B) of a crop, each `width * height` values, row-major and
/// tightly packed, with the values of the host's stage (see [`Stage`]).
///
/// Holds scratch buffers reused across frames; use one per thread, all
/// sharing one [`GpuPipelines`].
pub struct GpuDeveloper {
    pipelines: GpuPipelines,
    band_rows: Option<usize>,
    params: Slot,
    tables: Slot,
    luma: Slot,
    chroma0: Slot,
    chroma1: Slot,
    ys: Slot,
    staging: Staging,
}

impl GpuDeveloper {
    /// A developer with its own pipelines, compiled for `device`. Prefer
    /// [`GpuDeveloper::with_pipelines`] when several share the device.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_pipelines(GpuPipelines::new(device))
    }

    /// A developer using shared pipelines (pass a clone to share them).
    /// Scratch buffers are allocated when the first frame is processed.
    pub fn with_pipelines(pipelines: GpuPipelines) -> Self {
        let upload = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        GpuDeveloper {
            pipelines,
            band_rows: None,
            params: Slot::new(
                "braw develop params",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            tables: Slot::new("braw lattice tables", upload),
            luma: Slot::new("braw luma", upload),
            chroma0: Slot::new("braw chroma 0", upload),
            chroma1: Slot::new("braw chroma 1", upload),
            ys: Slot::new("braw lattice weights", wgpu::BufferUsages::STORAGE),
            staging: Staging::new(),
        }
    }

    /// The pipelines this developer runs.
    pub fn pipelines(&self) -> &GpuPipelines {
        &self.pipelines
    }

    /// Free the scratch buffers, which otherwise keep the size of the
    /// largest frame processed so far. The next frame allocates them
    /// again. Work already submitted is unaffected.
    pub fn release(&mut self) {
        for slot in [
            &mut self.params,
            &mut self.tables,
            &mut self.luma,
            &mut self.chroma0,
            &mut self.chroma1,
            &mut self.ys,
        ] {
            slot.buffer = None;
        }
        self.staging.buffer = None;
    }

    /// Process in bands of `rows` rows of the crop, or with `None` (the
    /// default) in bands of [`default_band_rows`] for the device. Smaller
    /// bands need less scratch; any band height gives the same values.
    pub fn set_band_rows(&mut self, rows: Option<usize>) {
        self.band_rows = rows;
    }

    /// Reconstruct the rectangle `crop` of a frame decoded on the GPU
    /// ([`super::GpuDecoder`]) and run the colour stages up to `stage`,
    /// into three new planes, without the planes leaving the GPU. The work
    /// is submitted to `queue` after the decode.
    #[allow(clippy::too_many_arguments)]
    pub fn develop(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &super::GpuFrame,
        params: &CameraParams,
        crop: Rect,
        pipeline: Option<&Pipeline>,
        stage: Stage,
    ) -> Result<GpuRgb, GpuError> {
        let planes = new_planes(device, crop)?;
        let shape = frame.shape;
        let limits = device.limits();
        let band_rows = self
            .band_rows
            .unwrap_or_else(|| default_band_rows(&shape, params, crop, &limits));
        let f = develop_footprint(&shape, params, crop, band_rows, &limits);
        check_scratch(device, &shape, &f)?;
        let [c0, c1] = &frame.chroma;
        let buffers = DevelopBuffers {
            params: self
                .params
                .get(device, f.params.bytes)
                .as_entire_buffer_binding(),
            tables: self
                .tables
                .get(device, f.tables.bytes)
                .as_entire_buffer_binding(),
            luma: frame.luma.as_entire_buffer_binding(),
            chroma0: c0.as_entire_buffer_binding(),
            chroma1: c1.as_entire_buffer_binding(),
            ys: self.ys.get(device, f.ys.bytes).as_entire_buffer_binding(),
            red: planes[0].as_entire_buffer_binding(),
            green: planes[1].as_entire_buffer_binding(),
            blue: planes[2].as_entire_buffer_binding(),
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("braw develop"),
        });
        let black = self.pipelines.record_develop(
            device,
            &mut encoder,
            &shape,
            params,
            crop,
            pipeline,
            stage,
            band_rows,
            &buffers,
        )?;
        queue.submit([encoder.finish()]);
        Ok(GpuRgb {
            width: crop.width,
            height: crop.height,
            planes,
            black,
        })
    }

    /// Upload a host [`Frame`]'s planes, reconstruct the rectangle `crop`
    /// with the parameters `params` and run the colour stages of
    /// `pipeline` up to `stage`, into three new planes. `pipeline` may be
    /// `None` for [`Stage::Camera`]. The work is submitted to `queue`.
    #[allow(clippy::too_many_arguments)]
    pub fn develop_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &Frame,
        params: &CameraParams,
        crop: Rect,
        pipeline: Option<&Pipeline>,
        stage: Stage,
    ) -> Result<GpuRgb, GpuError> {
        let planes = new_planes(device, crop)?;
        let [r, g, b] = &planes;
        let black = self.develop_frame_into(
            device,
            queue,
            frame,
            params,
            crop,
            pipeline,
            stage,
            [r, g, b],
        )?;
        Ok(GpuRgb {
            width: crop.width,
            height: crop.height,
            planes,
            black,
        })
    }

    /// [`GpuDeveloper::develop_frame`] into the planes `out`, buffers with
    /// `STORAGE` usage of at least [`rgb_plane_bytes`] each. Returns the
    /// black level of the values (see [`GpuRgb::black`]). The work is
    /// submitted to `queue`; later submissions on it see the result.
    #[allow(clippy::too_many_arguments)]
    pub fn develop_frame_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &Frame,
        params: &CameraParams,
        crop: Rect,
        pipeline: Option<&Pipeline>,
        stage: Stage,
        out: [&wgpu::Buffer; 3],
    ) -> Result<f32, GpuError> {
        let shape = FrameShape::of(frame);
        let limits = device.limits();
        let band_rows = self
            .band_rows
            .unwrap_or_else(|| default_band_rows(&shape, params, crop, &limits));
        let f = develop_footprint(&shape, params, crop, band_rows, &limits);
        check_scratch(device, &shape, &f)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("braw develop"),
        });
        let luma = self.luma.get(device, luma_bytes(&shape));
        let chroma0 = self.chroma0.get(device, chroma_bytes(&shape));
        let chroma1 = self.chroma1.get(device, chroma_bytes(&shape));
        let (lb, c0b, c1b) = (
            luma.as_entire_buffer_binding(),
            chroma0.as_entire_buffer_binding(),
            chroma1.as_entire_buffer_binding(),
        );
        self.staging.record(
            device,
            &mut encoder,
            &[
                Upload::new(&lb, &[Part::U16(&frame.luma)]),
                Upload::new(&c0b, &[Part::I16(&frame.chroma[0])]),
                Upload::new(&c1b, &[Part::I16(&frame.chroma[1])]),
            ],
        )?;
        let buffers = DevelopBuffers {
            params: self
                .params
                .get(device, f.params.bytes)
                .as_entire_buffer_binding(),
            tables: self
                .tables
                .get(device, f.tables.bytes)
                .as_entire_buffer_binding(),
            luma: lb,
            chroma0: c0b,
            chroma1: c1b,
            ys: self.ys.get(device, f.ys.bytes).as_entire_buffer_binding(),
            red: out[0].as_entire_buffer_binding(),
            green: out[1].as_entire_buffer_binding(),
            blue: out[2].as_entire_buffer_binding(),
        };
        let black = self.pipelines.record_develop(
            device,
            &mut encoder,
            &shape,
            params,
            crop,
            pipeline,
            stage,
            band_rows,
            &buffers,
        )?;
        queue.submit([encoder.finish()]);
        Ok(black)
    }
}

/// Three output planes for `crop`, or [`GpuError::TooLarge`] when they
/// exceed the device's limits.
fn new_planes(device: &wgpu::Device, crop: Rect) -> Result<[wgpu::Buffer; 3], GpuError> {
    let request = BufferRequest {
        label: "braw output plane",
        bytes: rgb_plane_bytes(crop),
        usage: wgpu::BufferUsages::STORAGE,
    };
    check_limits(device, &[request])?;
    Ok(["braw red", "braw green", "braw blue"].map(|label| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: request.bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }))
}

/// Fail before allocating scratch when a request or the frame's planes
/// exceed the device's limits.
fn check_scratch(
    device: &wgpu::Device,
    shape: &FrameShape,
    f: &DevelopFootprint,
) -> Result<(), GpuError> {
    let planes = [
        BufferRequest {
            label: "braw luma",
            bytes: luma_bytes(shape),
            usage: wgpu::BufferUsages::STORAGE,
        },
        BufferRequest {
            label: "braw chroma",
            bytes: chroma_bytes(shape),
            usage: wgpu::BufferUsages::STORAGE,
        },
    ];
    check_limits(device, &planes)?;
    check_limits(device, &f.requests()[1..])
}

/// The buffers [`GpuPipelines::record_develop`] needs for one frame
/// besides its planes ([`luma_bytes`], [`chroma_bytes`]), in the order of
/// [`DevelopBuffers`].
///
/// Storage bindings must start at multiples of the device's
/// `min_storage_buffer_offset_alignment`; the work binds exactly `bytes`
/// of each. The storage requests may all be regions of one buffer; the
/// parameters need a buffer of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevelopFootprint {
    /// The constants, one uniform block per band. Uploaded. Its binding
    /// starts at a multiple of `min_uniform_buffer_offset_alignment`, and
    /// as wgpu tracks usage per buffer it must not share a buffer with the
    /// storage bindings.
    pub params: BufferRequest,
    /// The lattice interpolation's axis tables, then a word of 0 the
    /// shader needs whatever the method. Uploaded.
    pub tables: BufferRequest,
    /// The lattice interpolation's luma weights for the half-size rows of
    /// one band, in double precision (a word for methods without it):
    /// written and read by each band, dead after the last.
    pub ys: BufferRequest,
    /// The output R plane, [`rgb_plane_bytes`].
    pub red: BufferRequest,
    /// The output G plane.
    pub green: BufferRequest,
    /// The output B plane.
    pub blue: BufferRequest,
}

impl DevelopFootprint {
    /// The requests in [`DevelopBuffers`] order, without the frame's
    /// planes.
    pub fn requests(&self) -> [BufferRequest; 6] {
        [
            self.params,
            self.tables,
            self.ys,
            self.red,
            self.green,
            self.blue,
        ]
    }

    /// Total bytes of all requests.
    pub fn bytes(&self) -> u64 {
        self.requests().iter().map(|r| r.bytes).sum()
    }
}

/// The lattice interpolation of a frame: per plane, the sample centres and
/// the axis tables.
struct Lattice {
    centres: [(f64, f64); 2],
    rows: [Vec<(isize, f64, f64)>; 2],
    cols: [Vec<(isize, f64, f64)>; 2],
}

impl Lattice {
    fn new(shape: &FrameShape, params: &CameraParams) -> Lattice {
        let centres = reconstruct::centres(shape.mode, shape.scale, params);
        let (w, h) = shape.sizes.luma;
        Lattice {
            centres,
            rows: centres.map(|(cy, _)| reconstruct::axis(h, cy)),
            cols: centres.map(|(_, cx)| reconstruct::axis(w, cx)),
        }
    }

    /// The half-size rows of the luma weights the output rows `y0..y1`
    /// read, over both planes: (first, count).
    fn ys_rows(&self, y0: usize, y1: usize, chroma_h: usize) -> (usize, usize) {
        let clampi = |k: isize| k.clamp(0, chroma_h as isize - 1) as usize;
        let first = self.rows.iter().map(|r| clampi(r[y0].0)).min().unwrap_or(0);
        let end = self
            .rows
            .iter()
            .map(|r| clampi(r[y1 - 1].0 + 1) + 1)
            .max()
            .unwrap_or(0);
        (first, end - first)
    }

    /// The axis tables, plane by plane: rows, then columns.
    fn tables(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for p in 0..2 {
            for &(k, w0, w1) in self.rows[p].iter().chain(&self.cols[p]) {
                let (a, b) = (w0.to_bits(), w1.to_bits());
                out.extend([
                    k as i32 as u32,
                    a as u32,
                    (a >> 32) as u32,
                    b as u32,
                    (b >> 32) as u32,
                ]);
            }
        }
        out
    }

    /// The weights of the four luma samples of a cell at the chroma sample
    /// centre, per plane, as the host forms them.
    fn ys_weights(&self) -> [[f64; 4]; 2] {
        self.centres.map(|(cy, cx)| {
            [
                (1.0 - cy) * (1.0 - cx),
                (1.0 - cy) * cx,
                cy * (1.0 - cx),
                cy * cx,
            ]
        })
    }
}

/// How the crop is cut into bands.
struct Bands {
    /// Rows per band (the last may have fewer).
    rows: usize,
    count: usize,
    /// Bytes between bands' parameter blocks.
    stride: u64,
}

impl Bands {
    fn new(crop: Rect, band_rows: usize, limits: &wgpu::Limits) -> Self {
        let height = crop.height.max(1);
        let rows = band_rows.clamp(1, height);
        Bands {
            rows,
            count: height.div_ceil(rows),
            stride: ((PARAMS_WORDS * 4) as u64)
                .next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment)),
        }
    }

    /// Frame rows of band `i`: (first, count).
    fn band(&self, i: usize, crop: Rect) -> (usize, usize) {
        let y0 = i * self.rows;
        (crop.y + y0, self.rows.min(crop.height - y0))
    }
}

/// Largest number of half-size rows of lattice weights any band reads.
fn max_ys_rows(lattice: &Lattice, shape: &FrameShape, crop: Rect, bands: &Bands) -> usize {
    (0..bands.count)
        .map(|i| {
            let (y0, rows) = bands.band(i, crop);
            lattice.ys_rows(y0, y0 + rows, shape.sizes.chroma.1).1
        })
        .max()
        .unwrap_or(0)
}

/// Whether the crop lies inside the frame and is not empty.
fn crop_fits(shape: &FrameShape, crop: Rect) -> bool {
    let (w, h) = shape.sizes.luma;
    crop.width > 0 && crop.height > 0 && crop.x + crop.width <= w && crop.y + crop.height <= h
}

/// What processing the rectangle `crop` of a frame of shape `shape` with
/// the parameters `params`, in bands of `band_rows` rows, needs from the
/// device besides the frame's planes. `limits` gives the uniform offset
/// alignment, which spaces the bands' parameter blocks.
pub fn develop_footprint(
    shape: &FrameShape,
    params: &CameraParams,
    crop: Rect,
    band_rows: usize,
    limits: &wgpu::Limits,
) -> DevelopFootprint {
    use wgpu::BufferUsages as U;
    let bands = Bands::new(crop, band_rows, limits);
    let lattice = matches!(
        reconstruct::path(shape.sizes, shape.scale, params),
        Ok(Path::Lattice { .. })
    ) && crop_fits(shape, crop);
    let (tables, ys) = if lattice {
        let l = Lattice::new(shape, params);
        let (w, h) = shape.sizes.luma;
        let rows = max_ys_rows(&l, shape, crop, &bands);
        (
            (2 * (w + h) * AXIS_WORDS * 4) as u64,
            (2 * rows * shape.sizes.chroma.0 * 8) as u64,
        )
    } else {
        (0, 4)
    };
    let request = |label, bytes: u64, usage| BufferRequest {
        label,
        bytes: bytes.max(4),
        usage,
    };
    let plane = rgb_plane_bytes(crop);
    DevelopFootprint {
        params: request(
            "braw develop params",
            bands.count as u64 * bands.stride,
            U::UNIFORM | U::COPY_DST,
        ),
        // and a word of 0 the shader reads as an opaque zero
        tables: request("braw lattice tables", tables + 4, U::STORAGE | U::COPY_DST),
        ys: request("braw lattice weights", ys, U::STORAGE),
        red: request("braw red", plane, U::STORAGE),
        green: request("braw green", plane, U::STORAGE),
        blue: request("braw blue", plane, U::STORAGE),
    }
}

/// The band height used unless told otherwise: the whole crop when the
/// lattice weights of the whole crop fit the device's storage binding and
/// buffer limits (always, for the methods without them), otherwise the
/// tallest band whose weights fit, rounded down to a multiple of 16 rows.
pub fn default_band_rows(
    shape: &FrameShape,
    params: &CameraParams,
    crop: Rect,
    limits: &wgpu::Limits,
) -> usize {
    let height = crop.height.max(1);
    let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    let fits = |rows| {
        develop_footprint(shape, params, crop, rows, limits)
            .ys
            .bytes
            <= limit
    };
    if fits(height) {
        return height;
    }
    // Two half-size rows of both planes per pair of output rows, and a
    // few rows of halo.
    let row = (2 * shape.sizes.chroma.0 * 8) as u64;
    let rows = (2 * (limit / row.max(1)) as usize).saturating_sub(6);
    let mut rows = if rows >= 16 {
        rows / 16 * 16
    } else {
        rows.max(1)
    };
    while rows > 1 && !fits(rows) {
        rows = if rows > 16 { rows - 16 } else { rows - 1 };
    }
    rows
}

/// Caller-provided buffers for [`GpuPipelines::record_develop`]: the
/// frame's planes and one binding per [`DevelopFootprint`] request.
#[derive(Debug, Clone)]
pub struct DevelopBuffers<'a> {
    /// See [`DevelopFootprint::params`].
    pub params: wgpu::BufferBinding<'a>,
    /// See [`DevelopFootprint::tables`].
    pub tables: wgpu::BufferBinding<'a>,
    /// The luma plane ([`luma_bytes`]). Only read.
    pub luma: wgpu::BufferBinding<'a>,
    /// The first colour-difference plane ([`chroma_bytes`]). Only read.
    pub chroma0: wgpu::BufferBinding<'a>,
    /// The second colour-difference plane. Only read.
    pub chroma1: wgpu::BufferBinding<'a>,
    /// See [`DevelopFootprint::ys`].
    pub ys: wgpu::BufferBinding<'a>,
    /// See [`DevelopFootprint::red`].
    pub red: wgpu::BufferBinding<'a>,
    /// See [`DevelopFootprint::green`].
    pub green: wgpu::BufferBinding<'a>,
    /// See [`DevelopFootprint::blue`].
    pub blue: wgpu::BufferBinding<'a>,
}

impl GpuPipelines {
    /// Record the reconstruction of the rectangle `crop` of a frame of
    /// shape `shape` with the parameters `params`, and the colour stages
    /// of `pipeline` up to `stage`, into `encoder`, reading and writing
    /// only `buffers` (see [`develop_footprint`]). Nothing is submitted;
    /// the planes hold the result once the submission completes. Returns
    /// the black level of the values (see [`GpuRgb::black`]).
    ///
    /// The values are the host's ([`Stage`]): every stage up to
    /// [`Stage::SoftClipped`] bit for bit. The frame's planes may come
    /// from an upload or a pass recorded earlier in the same encoder; the
    /// parameters and tables are uploaded by copies recorded into
    /// `encoder`, so they land in recording order and frames recorded one
    /// after another into one submission may share every buffer but their
    /// outputs.
    ///
    /// The work runs in bands of `band_rows` rows of the crop, all recorded
    /// here, one after another through the same scratch; the footprint
    /// must be for the same band height. Any band height gives the same
    /// values. Use [`default_band_rows`] for the device's limits.
    ///
    /// Errors: [`GpuError::Host`] for a crop outside the frame, a chroma
    /// method that does not apply to it (as [`reconstruct::interpolate`]
    /// reports), or a stage after [`Stage::Camera`] without a pipeline;
    /// the buffer errors when a binding does not fit its request.
    #[allow(clippy::too_many_arguments)]
    pub fn record_develop(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        shape: &FrameShape,
        params: &CameraParams,
        crop: Rect,
        pipeline: Option<&Pipeline>,
        stage: Stage,
        band_rows: usize,
        buffers: &DevelopBuffers<'_>,
    ) -> Result<f32, GpuError> {
        if !crop_fits(shape, crop) {
            return Err(Error::InvalidArgument("crop outside the coded picture").into());
        }
        let path = reconstruct::path(shape.sizes, shape.scale, params)?;
        let colour = match (stage, pipeline) {
            (Stage::Camera, _) => None,
            (_, Some(p)) => Some(p.to_f32()),
            (_, None) => {
                return Err(
                    Error::InvalidArgument("a colour stage without a colour pipeline").into(),
                );
            }
        };
        let limits = device.limits();
        let footprint = develop_footprint(shape, params, crop, band_rows, &limits);
        let bands = Bands::new(crop, band_rows, &limits);
        let upload = wgpu::BufferUsages::STORAGE;
        let luma = BufferRequest {
            label: "braw luma",
            bytes: luma_bytes(shape),
            usage: upload,
        };
        let chroma = BufferRequest {
            label: "braw chroma",
            bytes: chroma_bytes(shape),
            usage: upload,
        };
        check_limits(device, &footprint.requests()[1..])?;
        check_limits(device, &[luma, chroma])?;
        let b =
            |binding, request| bind(binding, request, limits.min_storage_buffer_offset_alignment);
        let mut params_b = bind(
            &buffers.params,
            &footprint.params,
            limits.min_uniform_buffer_offset_alignment,
        )?;
        let tables_b = b(&buffers.tables, &footprint.tables)?;
        let luma_b = b(&buffers.luma, &luma)?;
        let chroma0_b = b(&buffers.chroma0, &chroma)?;
        let chroma1_b = b(&buffers.chroma1, &chroma)?;
        let ys_b = b(&buffers.ys, &footprint.ys)?;
        let red_b = b(&buffers.red, &footprint.red)?;
        let green_b = b(&buffers.green, &footprint.green)?;
        let blue_b = b(&buffers.blue, &footprint.blue)?;

        let lattice = matches!(path, Path::Lattice { .. }).then(|| Lattice::new(shape, params));
        let constants = Constants::new(shape, params, path, crop, colour.as_ref(), stage, &lattice);
        let mut blocks = vec![0u8; footprint.params.bytes as usize];
        let mut dispatches = Vec::with_capacity(bands.count);
        for band in 0..bands.count {
            let (y0, rows) = bands.band(band, crop);
            let (ys0, ys_rows) = lattice
                .as_ref()
                .map_or((0, 0), |l| l.ys_rows(y0, y0 + rows, shape.sizes.chroma.1));
            let block = constants.block([y0, rows, ys0, ys_rows]);
            let at = band * bands.stride as usize;
            blocks[at..at + block.len()].copy_from_slice(&block);
            dispatches.push((rows as u32, ys_rows as u32));
        }
        let tables: Vec<u8> = lattice
            .as_ref()
            .map(|l| l.tables().iter().flat_map(|w| w.to_le_bytes()).collect())
            .unwrap_or_default();
        record_uploads(
            device,
            encoder,
            &[
                Upload::new(&params_b, &[Part::Bytes(&blocks)]),
                // Zero-filled to the request: the opaque zero at the end.
                Upload {
                    size: footprint.tables.bytes,
                    ..Upload::new(&tables_b, &[Part::Bytes(&tables)])
                },
            ],
        );
        // Each band binds its own block through a dynamic offset.
        params_b.size = wgpu::BufferSize::new((PARAMS_WORDS * 4) as u64);
        let p = &self.develop;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("braw develop frame"),
            layout: &p.layout,
            entries: &[
                binding_entry(0, params_b),
                binding_entry(1, luma_b),
                binding_entry(2, chroma0_b),
                binding_entry(3, chroma1_b),
                binding_entry(4, tables_b),
                binding_entry(5, ys_b),
                binding_entry(6, red_b),
                binding_entry(7, green_b),
                binding_entry(8, blue_b),
            ],
        });
        let main = match path {
            Path::Direct => &p.direct,
            Path::Guided => &p.guided,
            Path::Ratio | Path::RatioLinear => &p.ratio,
            Path::Lattice { .. } => &p.lattice,
        };
        let columns = (crop.width as u32).div_ceil(GROUP_SIDE);
        let half_columns = (shape.sizes.chroma.0 as u32).div_ceil(GROUP_SIDE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("braw develop"),
            timestamp_writes: None,
        });
        // wgpu orders dispatches that share read-write storage, so each
        // band's weights pass waits for the previous band's main pass.
        for (band, (rows, ys_rows)) in dispatches.into_iter().enumerate() {
            let offset = (band as u64 * bands.stride) as u32;
            pass.set_bind_group(0, &bind_group, &[offset]);
            if lattice.is_some() {
                pass.set_pipeline(&p.lattice_weights);
                pass.dispatch_workgroups(half_columns, ys_rows.div_ceil(GROUP_SIDE), 2);
            }
            pass.set_pipeline(main);
            pass.dispatch_workgroups(columns, rows.div_ceil(GROUP_SIDE), 1);
        }
        Ok(match (stage, colour) {
            (Stage::Camera, _) => params.black,
            (Stage::Encoded, _) => 0.0,
            (_, Some(c)) => c.black,
            (_, None) => unreachable!("checked above"),
        })
    }
}

/// The words of the parameter block that are the same for every band.
struct Constants {
    words: Vec<u32>,
}

impl Constants {
    fn new(
        shape: &FrameShape,
        p: &CameraParams,
        path: Path,
        crop: Rect,
        colour: Option<&color::PipelineF32>,
        stage: Stage,
        lattice: &Option<Lattice>,
    ) -> Constants {
        let f = |v: f32| v.to_bits();
        let ((w, h), (cw, ch)) = (shape.sizes.luma, shape.sizes.chroma);
        let (s0, s1) = reconstruct::phase_sites(p.phase);
        let d = &p.decompand;
        let linear = p.linear_input();
        let weight_kind = match path {
            Path::Ratio => 0,
            Path::RatioLinear => 2,
            Path::Lattice { linear } => {
                if linear {
                    2
                } else {
                    1
                }
            }
            _ => 0,
        };
        let sc = p.shadow_chroma.unwrap_or(reconstruct::ShadowChroma {
            black: 0.0,
            start: 0.0,
            slope: 0.0,
            offset: 0.0,
            gain: 0.0,
            target0: 0.0,
            target1: 0.0,
        });
        let mut words = vec![
            w as u32,
            h as u32,
            cw as u32,
            ch as u32,
            crop.x as u32,
            crop.y as u32,
            crop.width as u32,
            crop.height as u32,
            // the band, filled in per band
            0,
            0,
            0,
            0,
            s0.0 as u32,
            s0.1 as u32,
            s1.0 as u32,
            s1.1 as u32,
            p.chroma_floor as i32 as u32,
            p.chroma_offset as i32 as u32,
            p.chroma_floor as i32 as u32,
            0,
            f(p.ycc.0),
            f(p.ycc.1),
            f(p.code_max),
            f(p.chroma_zero),
            f(d.k1),
            f(d.k0),
            f(d.q2),
            f(d.q1),
            f(d.q0),
            f(d.threshold),
            f(d.clamp),
            f(p.chroma_floor),
            f(p.chroma_offset),
            u32::from(linear),
            u32::from(p.shadow_chroma.is_some()),
            weight_kind,
            f(sc.black),
            f(sc.start),
            f(sc.slope),
            f(sc.offset),
            f(sc.gain),
            f(sc.target0),
            f(sc.target1),
            0,
        ];
        let ys_weights = lattice.as_ref().map_or([[0.0; 4]; 2], |l| l.ys_weights());
        for v in ys_weights.iter().flatten() {
            let b = v.to_bits();
            words.extend([b as u32, (b >> 32) as u32]);
        }
        let c = colour.copied().unwrap_or(color::PipelineF32 {
            gains: [1.0; 3],
            black: 0.0,
            white_clamp: 0.0,
            matrix: [[0.0; 3]; 3],
            xyz: [[0.0; 3]; 3],
            soft_clip: None,
            scale: 1.0,
            transfer: color::Transfer::Linear,
        });
        let clip = c.soft_clip.unwrap_or(color::SoftClipF32 {
            desaturate: [[0.0; 3]; 3],
            threshold: 0.0,
            knee_a: 0.0,
            knee_b: 0.0,
            shadow_scale: 0.0,
            gain: 0.0,
        });
        let transfer = match c.transfer {
            color::Transfer::Linear => 0,
            color::Transfer::FilmGen5 => 1,
            color::Transfer::Rec709 => 2,
            color::Transfer::Bt1886 => 3,
            color::Transfer::Srgb => 4,
        };
        words.extend([
            stage.index(),
            transfer,
            u32::from(c.soft_clip.is_some()),
            f(c.black),
            f(c.gains[0]),
            f(c.gains[1]),
            f(c.gains[2]),
            f(c.white_clamp),
            f(c.scale),
            f(clip.threshold),
            f(clip.knee_a),
            f(clip.knee_b),
            f(clip.shadow_scale),
            f(clip.gain),
            0,
            0,
        ]);
        let matrix = if stage == Stage::Xyz { c.xyz } else { c.matrix };
        for m in [matrix, clip.desaturate] {
            for row in m {
                words.extend(row.map(f));
                words.push(0);
            }
        }
        debug_assert_eq!(words.len(), PARAMS_WORDS);
        Constants { words }
    }

    /// The block of one band: its first frame row and row count, and the
    /// first half-size row and count of its lattice weights.
    fn block(&self, band: [usize; 4]) -> Vec<u8> {
        let mut words = self.words.clone();
        for (w, v) in words[8..12].iter_mut().zip(band) {
            *w = v as u32;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(w: usize, h: usize, mode: Mode) -> FrameShape {
        FrameShape {
            mode,
            scale: Scale::Full,
            sizes: PlaneSizes {
                luma: (w, h),
                chroma: (w / 2, h / 2),
            },
        }
    }

    fn lattice_params() -> CameraParams {
        crate::camera::params("Blackmagic URSA Cine 12K LF", Mode::FourColor).unwrap()
    }

    #[test]
    fn bands_size_the_lattice_scratch() {
        let s = shape(320, 96, Mode::FourColor);
        let p = lattice_params();
        let limits = wgpu::Limits::default();
        let stride = 400u64.next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment));
        let crop = s.rect();
        for (rows, bands) in [(1usize, 96u64), (16, 6), (40, 3), (96, 1)] {
            let f = develop_footprint(&s, &p, crop, rows, &limits);
            assert_eq!(f.params.bytes, bands * stride, "{rows}");
            assert_eq!(f.red.bytes, 320 * 96 * 4);
            assert_eq!(f.tables.bytes, (2 * (320 + 96) * 5 * 4 + 4) as u64);
            // half the band's rows and a halo, both planes, 8 bytes each
            let ys_rows = f.ys.bytes / (2 * 160 * 8);
            assert!(
                ys_rows as usize >= rows / 2 && ys_rows as usize <= rows / 2 + 3,
                "{rows}: {ys_rows}"
            );
        }
        // the methods without the lattice need no scratch
        let guided = crate::camera::params("Blackmagic URSA Mini Pro 4.6K", Mode::Classic).unwrap();
        let f = develop_footprint(&shape(320, 96, Mode::Classic), &guided, crop, 16, &limits);
        assert_eq!((f.tables.bytes, f.ys.bytes), (4, 4));
    }

    #[test]
    fn default_band_fits_the_binding_limit() {
        let s = shape(4000, 2048, Mode::FourColor);
        let p = lattice_params();
        let crop = s.rect();
        let limits = |bytes: u32| wgpu::Limits {
            max_storage_buffer_binding_size: bytes,
            ..wgpu::Limits::default()
        };
        assert_eq!(default_band_rows(&s, &p, crop, &limits(1 << 30)), 2048);
        for limit in [1 << 20, 3 << 20, 100_000, 64_000] {
            let rows = default_band_rows(&s, &p, crop, &limits(limit));
            let ys = develop_footprint(&s, &p, crop, rows, &limits(limit))
                .ys
                .bytes;
            assert!(ys <= u64::from(limit), "{limit}: {rows} rows need {ys}");
            assert!((1..2048).contains(&rows));
        }
    }
}
