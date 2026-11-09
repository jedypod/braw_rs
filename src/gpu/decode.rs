//! The inverse transforms and deblocking on the GPU: [`crate::decoder::transform`],
//! operation for operation, from a host [`Coefficients`] stage at any
//! decode scale.

use super::{
    BufferRequest, FrameShape, GpuError, GpuPipelines, Part, Slot, Staging, Upload, bind,
    binding_entry, check_limits, chroma_bytes, f32_constant, luma_bytes, read_buffers_with,
    record_uploads,
};
use crate::decoder::{Coefficients, DecodeOptions, Frame};
use crate::error::Error;
use crate::header::{FrameHeader, Mode};
use crate::scale::{Scale, has_deblocking, mb_geometry};
use crate::tile::{Reduced, Scales};

/// Records uploads into an encoder.
type Uploader<'a> =
    dyn FnMut(&wgpu::Device, &mut wgpu::CommandEncoder, &[Upload<'_>]) -> Result<(), GpuError> + 'a;

/// Invocations per workgroup of both passes.
const GROUP: u32 = 64;
/// 32-bit words of one parameter block.
const PARAMS_WORDS: usize = 100;
/// Deblocking steps, one parameter block each (the transform uses the
/// first).
const STEPS: usize = 6;
/// Largest number of tile columns the parameter block holds.
const MAX_TILE_COLS: usize = 31;

/// The transform's part of [`GpuPipelines`].
#[derive(Debug, Clone)]
pub(super) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    transform: wgpu::ComputePipeline,
    deblock: wgpu::ComputePipeline,
}

/// Constant tables of the transform shader, from the host's tables and
/// transform constants.
fn tables() -> String {
    use crate::idct::{
        C4_0, C4_1, C4_3, E8_0, E8_4, E8_12, E8_20, E8_28, EIGHTH_ROUND, H2_1, H2_3, H2_5, H2_7,
        H4_0, H4_1, H4_2,
    };
    let list = |v: &[f32]| {
        v.iter()
            .map(|&x| f32_constant(x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut source = String::new();
    for (name, v) in [
        ("PRESCALE_LUMA", &crate::tables::PRESCALE_LUMA_V1[..]),
        ("PRESCALE_CHROMA", &crate::tables::PRESCALE_CHROMA_V1[..]),
        ("H4_1", &H4_1[..]),
        ("H4_2", &H4_2[..]),
    ] {
        source += &format!("const {name} = array<f32, {}>({});\n", v.len(), list(v));
    }
    for (name, v) in [
        ("H4_0", H4_0),
        ("H2_1", H2_1),
        ("H2_3", H2_3),
        ("H2_5", H2_5),
        ("H2_7", H2_7),
        ("C4_0", C4_0),
        ("C4_1", C4_1),
        ("C4_3", C4_3),
        ("E8_0", E8_0),
        ("E8_4", E8_4),
        ("E8_12", E8_12),
        ("E8_20", E8_20),
        ("E8_28", E8_28),
        ("EIGHTH_ROUND", EIGHTH_ROUND),
    ] {
        source += &format!("const {name}: f32 = {};\n", f32_constant(v));
    }
    source
}

impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        // As for the reconstruction: a uniform parameter block, every
        // storage binding read-write so that they may share one buffer.
        let storage = wgpu::BufferBindingType::Storage { read_only: false };
        let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform)];
        entries.extend((1..=6).map(|b| buffer(b, storage)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("braw transform"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("braw transform"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let source = tables() + include_str!("arith.wgsl") + include_str!("decode.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("braw transform"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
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
            transform: pipeline("transform"),
            deblock: pipeline("deblock"),
            layout,
        }
    }
}

/// A frame's coded planes on the GPU, made by [`GpuDecoder`], the input of
/// [`super::GpuDeveloper::develop`].
#[derive(Debug)]
pub struct GpuFrame {
    /// The parsed header.
    pub header: FrameHeader,
    /// Mode, scale and plane sizes.
    pub shape: FrameShape,
    /// Luma codes, two per word ([`luma_bytes`]), with `STORAGE |
    /// COPY_DST | COPY_SRC` usage.
    pub luma: wgpu::Buffer,
    /// The two colour-difference planes, two values per word
    /// ([`chroma_bytes`]), like the luma.
    pub chroma: [wgpu::Buffer; 2],
    /// Deblocking side codes, as in [`Frame::side`].
    pub side: Vec<u8>,
    /// Tiles whose streams ended early, as in [`Frame::incomplete_tiles`].
    pub incomplete_tiles: Vec<(u32, u32)>,
    /// Whether the luma is deblocked, as in [`Frame::deblocked`].
    pub deblocked: bool,
}

impl GpuFrame {
    /// Copy the planes to the host: the [`Frame`] the host decode gives.
    /// Waits for the GPU.
    pub fn download(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Frame, GpuError> {
        let ((lw, lh), (cw, ch)) = (self.shape.sizes.luma, self.shape.sizes.chroma);
        let mut luma = vec![0u16; lw * lh];
        let mut chroma = [vec![0i16; cw * ch], vec![0i16; cw * ch]];
        read_buffers_with(
            device,
            queue,
            &[&self.luma],
            luma_bytes(&self.shape),
            |_, b| {
                for (v, s) in luma.iter_mut().zip(b.chunks_exact(2)) {
                    *v = u16::from_le_bytes([s[0], s[1]]);
                }
            },
        )?;
        let [c0, c1] = &self.chroma;
        read_buffers_with(
            device,
            queue,
            &[c0, c1],
            chroma_bytes(&self.shape),
            |i, b| {
                for (v, s) in chroma[i].iter_mut().zip(b.chunks_exact(2)) {
                    *v = i16::from_le_bytes([s[0], s[1]]);
                }
            },
        )?;
        Ok(Frame {
            header: self.header.clone(),
            scale: self.shape.scale,
            luma,
            luma_width: lw,
            luma_height: lh,
            chroma,
            chroma_width: cw,
            chroma_height: ch,
            side: self.side.clone(),
            incomplete_tiles: self.incomplete_tiles.clone(),
            deblocked: self.deblocked,
        })
    }
}

/// The buffers [`GpuPipelines::record_decode`] needs for one frame, in the
/// order of [`DecodeBuffers`].
///
/// Storage bindings must start at multiples of the device's
/// `min_storage_buffer_offset_alignment`; the passes bind exactly `bytes`
/// of each. The storage requests may all be regions of one buffer; the
/// parameters need a buffer of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeFootprint {
    /// The constants, one uniform block per deblocking step. Uploaded;
    /// starts at a multiple of `min_uniform_buffer_offset_alignment`.
    pub params: BufferRequest,
    /// The coefficients, two per word: at the full scale 2 bytes per coded
    /// sample, 1.5 samples per pixel; at the reduced scales only the
    /// coefficients their transforms read
    /// ([`Coefficients::per_macroblock`]). Uploaded; dead after the
    /// transform pass.
    pub coefs: BufferRequest,
    /// One bit per macroblock: decoded, then a word of 0 the shader
    /// needs. Uploaded.
    pub decoded: BufferRequest,
    /// The side codes. Uploaded; a single word, unused, at the scales
    /// that are not deblocked.
    pub side: BufferRequest,
    /// The output luma plane ([`luma_bytes`]), cleared (hence `COPY_DST`)
    /// and written.
    pub luma: BufferRequest,
    /// The first output colour-difference plane ([`chroma_bytes`]).
    pub chroma0: BufferRequest,
    /// The second output colour-difference plane.
    pub chroma1: BufferRequest,
}

impl DecodeFootprint {
    /// The requests in [`DecodeBuffers`] order.
    pub fn requests(&self) -> [BufferRequest; 7] {
        [
            self.params,
            self.coefs,
            self.decoded,
            self.side,
            self.luma,
            self.chroma0,
            self.chroma1,
        ]
    }

    /// Total bytes of all requests.
    pub fn bytes(&self) -> u64 {
        self.requests().iter().map(|r| r.bytes).sum()
    }
}

/// What transforming a picture with header `header` decoded at `scale`
/// needs from the device; `limits` gives the uniform offset alignment,
/// which spaces the steps' parameter blocks. Known from the header alone
/// ([`crate::header::parse_header`]), before the picture is decoded.
pub fn decode_footprint(
    header: &FrameHeader,
    scale: Scale,
    limits: &wgpu::Limits,
) -> DecodeFootprint {
    use wgpu::BufferUsages as U;
    let shape = FrameShape::new(header, scale);
    let mbs = (header.mbs_x() * header.mbs_y()) as u64;
    let n = Coefficients::per_macroblock(header.mode, scale) as u64;
    let side_bytes = if has_deblocking(header.mode, scale) {
        header.side_bytes() as u64
    } else {
        0
    };
    let upload = U::STORAGE | U::COPY_DST;
    let request = |label, bytes: u64, usage| BufferRequest {
        label,
        bytes: bytes.max(4).next_multiple_of(4),
        usage,
    };
    let stride = params_stride(limits);
    DecodeFootprint {
        params: request(
            "braw transform params",
            STEPS as u64 * stride,
            U::UNIFORM | U::COPY_DST,
        ),
        coefs: request("braw coefficients", mbs * n * 2, upload),
        decoded: request(
            "braw decoded macroblocks",
            (mbs.div_ceil(32) + 1) * 4,
            upload,
        ),
        side: request("braw side codes", mbs * side_bytes, upload),
        luma: request("braw luma", luma_bytes(&shape), upload),
        chroma0: request("braw chroma 0", chroma_bytes(&shape), upload),
        chroma1: request("braw chroma 1", chroma_bytes(&shape), upload),
    }
}

fn params_stride(limits: &wgpu::Limits) -> u64 {
    ((PARAMS_WORDS * 4) as u64)
        .next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment))
}

/// Caller-provided buffers for [`GpuPipelines::record_decode`], one per
/// [`DecodeFootprint`] request.
#[derive(Debug, Clone)]
pub struct DecodeBuffers<'a> {
    /// See [`DecodeFootprint::params`].
    pub params: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::coefs`].
    pub coefs: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::decoded`].
    pub decoded: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::side`].
    pub side: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::luma`].
    pub luma: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::chroma0`].
    pub chroma0: wgpu::BufferBinding<'a>,
    /// See [`DecodeFootprint::chroma1`].
    pub chroma1: wgpu::BufferBinding<'a>,
}

/// The parameter blocks of a picture decoded at `scale` (after
/// [`Scale::effective`]), one per deblocking step.
fn params_blocks(h: &FrameHeader, scale: Scale, stride: u64) -> Result<Vec<u8>, GpuError> {
    if h.tile_cols as usize > MAX_TILE_COLS {
        return Err(Error::InvalidArgument("too many tile columns for the GPU transform").into());
    }
    let mode = match h.mode {
        Mode::Classic => 0,
        Mode::Banded => 1,
        Mode::FourColor => 2,
        Mode::Large => 3,
    };
    let shape = FrameShape::new(h, scale);
    let weights = if h.side_codes {
        h.deblock_weights
    } else {
        crate::deblock::FIXED_WEIGHTS
    };
    // The transform scales: the full transform's, or the reduced
    // transform's of the banded, four-colour and large layouts (the
    // classic layout's reduced transforms have theirs built in).
    let scales = match (scale, h.mode) {
        (Scale::Full, _) | (_, Mode::Classic) => Scales::for_mode(h.mode),
        _ => {
            let r = Reduced::new(h.mode, scale);
            let pad = |v: &[f32]| {
                let mut o = [0f32; 12];
                o[..v.len()].copy_from_slice(v);
                o
            };
            let mut chroma_v = [0f32; 6];
            chroma_v[..r.sd.len()].copy_from_slice(&r.sd);
            Scales {
                luma_h: pad(&r.sa),
                luma_v: pad(&r.sb),
                chroma_h: pad(&r.sc),
                chroma_v,
            }
        }
    };
    let index = match scale {
        Scale::Full => 0,
        Scale::Half => 1,
        Scale::Quarter => 2,
        Scale::Eighth => 3,
    };
    let g = mb_geometry(h.mode, scale);
    let mut words = vec![
        mode,
        h.mbs_x(),
        h.mbs_y(),
        Coefficients::per_macroblock(h.mode, scale) as u32,
        shape.sizes.luma.0 as u32,
        shape.sizes.chroma.0 as u32,
        u32::from(h.tile_cols),
        u32::from(h.tile_rows),
        h.tile_height / h.mb_height(),
        0,
        blocks_per_mb(h.mode, scale) as u32,
        index,
    ];
    words.extend(
        weights
            .iter()
            .flat_map(|&(a, b)| [u32::from(a), u32::from(b)]),
    );
    let mut col_mb = vec![0u32; 32];
    let mut at = 0;
    for (c, &w) in h.tile_widths.iter().enumerate() {
        col_mb[c] = at;
        at += w / h.mb_width();
    }
    col_mb[h.tile_widths.len()] = at;
    words.extend(col_mb);
    let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    words.extend(f(&scales.luma_h));
    words.extend(f(&scales.luma_v));
    words.extend(f(&scales.chroma_h));
    words.extend(f(&scales.chroma_v));
    words.extend([0, 0]);
    words.extend([g.luma.0, g.luma.1, g.chroma.0, g.chroma.1].map(|v| v as u32));
    debug_assert_eq!(words.len(), PARAMS_WORDS);
    let mut blocks = vec![0u8; STEPS * stride as usize];
    for step in 0..STEPS {
        words[9] = step as u32;
        let at = step * stride as usize;
        for (i, w) in words.iter().enumerate() {
            blocks[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    Ok(blocks)
}

/// Invocations of the transform pass per macroblock: one per luma block
/// and one per chroma block, except that the classic layout transforms
/// both chroma planes in one at the full and half scales, and both luma
/// blocks, a sample each, in one at the eighth scale (each invocation
/// writes whole words of two samples).
fn blocks_per_mb(mode: Mode, scale: Scale) -> u64 {
    match (mode, scale) {
        (Mode::Classic, Scale::Quarter) => 4,
        (Mode::Classic, _) => 3,
        _ => 4,
    }
}

/// Workgroup counts covering `n` invocations within the per-dimension
/// limit.
fn groups(n: u64, max_per_dimension: u32) -> (u32, u32) {
    let total = n.div_ceil(u64::from(GROUP)).max(1);
    let x = total.min(u64::from(max_per_dimension));
    (x as u32, total.div_ceil(x) as u32)
}

impl GpuPipelines {
    /// Record the inverse transforms of the coefficient stage `c`, at the
    /// scale it was decoded for ([`Coefficients::scale`]), and, when
    /// `options` ask for it (the default) and the scale is deblocked, its
    /// deblocking into `encoder`, reading and writing only `buffers` (see
    /// [`decode_footprint`] at the same scale). Nothing is submitted; the
    /// planes in `buffers` hold the frame's coded planes, bit for bit the
    /// host's [`crate::decoder::transform_with`], once the submission
    /// completes. The output planes are cleared first, so macroblocks that
    /// were not decoded hold zeros.
    ///
    /// The coefficients, flags, side codes and parameters are uploaded by
    /// copies recorded into `encoder`, so frames recorded one after another
    /// into one submission may share every buffer but their planes. They
    /// are packed as [`GpuPipelines::packing`] says: by default on this
    /// thread alone, with no rayon work.
    pub fn record_decode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        c: &Coefficients,
        options: &DecodeOptions,
        buffers: &DecodeBuffers<'_>,
    ) -> Result<(), GpuError> {
        self.record_decode_with(
            device,
            encoder,
            c,
            options,
            buffers,
            &mut |device, encoder, uploads| {
                record_uploads(device, encoder, uploads, self.packing);
                Ok(())
            },
        )
    }

    /// [`GpuPipelines::record_decode`] with the uploads recorded by
    /// `upload`.
    fn record_decode_with(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        c: &Coefficients,
        options: &DecodeOptions,
        buffers: &DecodeBuffers<'_>,
        upload: &mut Uploader<'_>,
    ) -> Result<(), GpuError> {
        let h = &c.header;
        let scale = c.scale.effective(h.mode);
        let limits = device.limits();
        let footprint = decode_footprint(h, scale, &limits);
        let mbs = (h.mbs_x() * h.mbs_y()) as usize;
        let deblocked = has_deblocking(h.mode, scale);
        let side_bytes = if deblocked { h.side_bytes() } else { 0 };
        if c.scale != scale
            || c.blocks.len() != mbs * Coefficients::per_macroblock(h.mode, scale)
            || c.decoded.len() != mbs
            || c.side.len() != mbs * side_bytes
        {
            return Err(Error::InvalidArgument("coefficients do not match their header").into());
        }
        let stride = params_stride(&limits);
        let blocks = params_blocks(h, scale, stride)?;
        check_limits(device, &footprint.requests()[1..])?;
        let b =
            |binding, request| bind(binding, request, limits.min_storage_buffer_offset_alignment);
        let mut params_b = bind(
            &buffers.params,
            &footprint.params,
            limits.min_uniform_buffer_offset_alignment,
        )?;
        let coefs_b = b(&buffers.coefs, &footprint.coefs)?;
        let decoded_b = b(&buffers.decoded, &footprint.decoded)?;
        let side_b = b(&buffers.side, &footprint.side)?;
        let luma_b = b(&buffers.luma, &footprint.luma)?;
        let chroma0_b = b(&buffers.chroma0, &footprint.chroma0)?;
        let chroma1_b = b(&buffers.chroma1, &footprint.chroma1)?;

        let mut flags = vec![0u32; mbs.div_ceil(32) + 1];
        for (i, _) in c.decoded.iter().enumerate().filter(|(_, d)| **d) {
            flags[i / 32] |= 1 << (i % 32);
        }
        let flags: Vec<u8> = flags.iter().flat_map(|w| w.to_le_bytes()).collect();
        upload(
            device,
            encoder,
            &[
                Upload::new(&params_b, &[Part::Bytes(&blocks)]),
                Upload::new(&coefs_b, &[Part::I16(&c.blocks)]),
                Upload::new(&decoded_b, &[Part::Bytes(&flags)]),
                Upload::new(&side_b, &[Part::Bytes(&c.side)]),
            ],
        )?;
        for out in [&luma_b, &chroma0_b, &chroma1_b] {
            encoder.clear_buffer(out.buffer, out.offset, out.size.map(|s| s.get()));
        }
        params_b.size = wgpu::BufferSize::new((PARAMS_WORDS * 4) as u64);
        let p = &self.decode;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("braw transform frame"),
            layout: &p.layout,
            entries: &[
                binding_entry(0, params_b),
                binding_entry(1, coefs_b),
                binding_entry(2, decoded_b),
                binding_entry(3, side_b),
                binding_entry(4, luma_b),
                binding_entry(5, chroma0_b),
                binding_entry(6, chroma1_b),
            ],
        });
        let max = limits.max_compute_workgroups_per_dimension;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("braw transform"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind_group, &[0]);
        pass.set_pipeline(&p.transform);
        let (x, y) = groups(mbs as u64 * blocks_per_mb(h.mode, scale), max);
        pass.dispatch_workgroups(x, y, 1);
        // The edges inside the tiles are filtered as part of decoding the
        // tiles, as on the host; the option defers only the tile
        // boundaries. wgpu orders dispatches that share read-write
        // storage: each step sees the previous one's samples. The reduced
        // scales but the half scale of the large layout have no
        // deblocking.
        pass.set_pipeline(&p.deblock);
        let (x, y) = groups(mbs as u64, max);
        let steps = match (deblocked, options.deblock) {
            (false, _) => 0,
            (true, true) => STEPS,
            (true, false) => 2,
        };
        for step in 0..steps {
            pass.set_bind_group(0, &bind_group, &[(step as u64 * stride) as u32]);
            pass.dispatch_workgroups(x, y, 1);
        }
        Ok(())
    }
}

/// Transforms and deblocks frames on one wgpu device, at any decode
/// scale, from the host's coefficient stage
/// ([`crate::decoder::decode_coefficients_scaled`]): entropy decoding
/// stays on the host, where a tile is one serial stream.
///
/// Holds scratch buffers reused across frames; use one per thread, all
/// sharing one [`GpuPipelines`].
pub struct GpuDecoder {
    pipelines: GpuPipelines,
    params: Slot,
    coefs: Slot,
    decoded: Slot,
    side: Slot,
    staging: Staging,
}

impl GpuDecoder {
    /// A decoder with its own pipelines, compiled for `device`, packing
    /// uploads in parallel ([`super::Packing::Parallel`]). Prefer
    /// [`GpuDecoder::with_pipelines`] when it shares the device with a
    /// [`super::GpuDeveloper`].
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_pipelines(GpuPipelines::new(device).with_packing(super::Packing::Parallel))
    }

    /// A decoder using shared pipelines (pass a clone to share them), and
    /// their [`GpuPipelines::packing`].
    pub fn with_pipelines(pipelines: GpuPipelines) -> Self {
        let upload = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        GpuDecoder {
            pipelines,
            params: Slot::new(
                "braw transform params",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            coefs: Slot::new("braw coefficients", upload),
            decoded: Slot::new("braw decoded macroblocks", upload),
            side: Slot::new("braw side codes", upload),
            staging: Staging::new(),
        }
    }

    /// The pipelines this decoder runs.
    pub fn pipelines(&self) -> &GpuPipelines {
        &self.pipelines
    }

    /// Free the scratch buffers, which otherwise keep the size of the
    /// largest frame so far. Work already submitted is unaffected.
    pub fn release(&mut self) {
        for slot in [
            &mut self.params,
            &mut self.coefs,
            &mut self.decoded,
            &mut self.side,
        ] {
            slot.buffer = None;
        }
        self.staging.buffer = None;
    }

    /// Decode a frame sample at the full scale: entropy decoding on the
    /// host ([`crate::decoder::decode_coefficients`]), the transforms and
    /// deblocking on the GPU, into new planes. The work is submitted to
    /// `queue`.
    pub fn decode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample: &[u8],
    ) -> Result<GpuFrame, GpuError> {
        self.decode_scaled(device, queue, sample, Scale::Full)
    }

    /// Decode a frame sample at `scale`, like
    /// [`crate::decoder::decode_frame_scaled`]: entropy decoding of the
    /// coefficients that scale needs on the host
    /// ([`crate::decoder::decode_coefficients_scaled`]), the reduced
    /// transforms (and deblocking, at the scales that have it) on the GPU,
    /// into new planes. The work is submitted to `queue`.
    pub fn decode_scaled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample: &[u8],
        scale: Scale,
    ) -> Result<GpuFrame, GpuError> {
        let c = crate::decoder::decode_coefficients_scaled(sample, scale)?;
        self.decode_coefficients(device, queue, &c)
    }

    /// Transform and deblock a coefficient stage, at its scale, into new
    /// planes.
    pub fn decode_coefficients(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        c: &Coefficients,
    ) -> Result<GpuFrame, GpuError> {
        self.decode_coefficients_with(device, queue, c, &DecodeOptions::default())
    }

    /// [`GpuDecoder::decode_coefficients`] with explicit options: with
    /// [`DecodeOptions::deblock`] off the tile-boundary deblocking passes
    /// are skipped.
    pub fn decode_coefficients_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        c: &Coefficients,
        options: &DecodeOptions,
    ) -> Result<GpuFrame, GpuError> {
        let h = &c.header;
        let f = decode_footprint(h, c.scale, &device.limits());
        check_limits(device, &f.requests()[1..])?;
        let plane = |r: BufferRequest| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(r.label),
                size: r.bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let (luma, chroma0, chroma1) = (plane(f.luma), plane(f.chroma0), plane(f.chroma1));
        let buffers = DecodeBuffers {
            params: self
                .params
                .get(device, f.params.bytes)
                .as_entire_buffer_binding(),
            coefs: self
                .coefs
                .get(device, f.coefs.bytes)
                .as_entire_buffer_binding(),
            decoded: self
                .decoded
                .get(device, f.decoded.bytes)
                .as_entire_buffer_binding(),
            side: self
                .side
                .get(device, f.side.bytes)
                .as_entire_buffer_binding(),
            luma: luma.as_entire_buffer_binding(),
            chroma0: chroma0.as_entire_buffer_binding(),
            chroma1: chroma1.as_entire_buffer_binding(),
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("braw transform"),
        });
        let staging = &mut self.staging;
        let packing = self.pipelines.packing;
        self.pipelines.record_decode_with(
            device,
            &mut encoder,
            c,
            options,
            &buffers,
            &mut |device, encoder, uploads| staging.record(device, encoder, uploads, packing),
        )?;
        queue.submit([encoder.finish()]);
        Ok(GpuFrame {
            header: h.clone(),
            shape: FrameShape::new(h, c.scale),
            luma,
            chroma: [chroma0, chroma1],
            side: c.side.clone(),
            incomplete_tiles: c.incomplete_tiles.clone(),
            deblocked: options.deblock || !has_deblocking(h.mode, c.scale),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_counts_respect_the_dimension_limit() {
        assert_eq!(groups(0, 65535), (1, 1));
        assert_eq!(groups(64, 65535), (1, 1));
        assert_eq!(groups(65, 65535), (2, 1));
        assert_eq!(groups(64 * 70000, 65535), (65535, 2));
    }
}
