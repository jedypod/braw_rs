//! The inverse transforms and deblocking on the GPU: [`crate::decoder::transform`],
//! operation for operation, from a host [`Coefficients`] stage.

use super::{
    BufferRequest, FrameShape, GpuError, GpuPipelines, Part, Slot, Staging, Upload, bind,
    binding_entry, check_limits, chroma_bytes, f32_constant, luma_bytes, read_buffers_with,
    record_uploads,
};
use crate::decoder::{Coefficients, DecodeOptions, Frame};
use crate::error::Error;
use crate::header::{FrameHeader, Mode};
use crate::scale::Scale;
use crate::tile::Scales;

/// Records uploads into an encoder.
type Uploader<'a> =
    dyn FnMut(&wgpu::Device, &mut wgpu::CommandEncoder, &[Upload<'_>]) -> Result<(), GpuError> + 'a;

/// Invocations per workgroup of both passes.
const GROUP: u32 = 64;
/// 32-bit words of one parameter block.
const PARAMS_WORDS: usize = 96;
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

/// Constant tables of the transform shader, from the host's tables.
fn tables() -> String {
    let list = |v: &[f32]| {
        v.iter()
            .map(|&x| f32_constant(x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "const PRESCALE_LUMA = array<f32, 64>({});\nconst PRESCALE_CHROMA = array<f32, 8>({});\n",
        list(&crate::tables::PRESCALE_LUMA_V1),
        list(&crate::tables::PRESCALE_CHROMA_V1)
    )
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
    /// The coefficients, two per word: 2 bytes per coded sample, 1.5
    /// samples per pixel. Uploaded; dead after the transform pass.
    pub coefs: BufferRequest,
    /// One bit per macroblock: decoded, then a word of 0 the shader
    /// needs. Uploaded.
    pub decoded: BufferRequest,
    /// The side codes. Uploaded.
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

/// What transforming a full-scale picture with header `header` needs from
/// the device; `limits` gives the uniform offset alignment, which spaces
/// the steps' parameter blocks. Known from the header alone
/// ([`crate::header::parse_header`]), before the picture is decoded.
pub fn decode_footprint(header: &FrameHeader, limits: &wgpu::Limits) -> DecodeFootprint {
    use wgpu::BufferUsages as U;
    let shape = FrameShape::new(header, Scale::Full);
    let mbs = (header.mbs_x() * header.mbs_y()) as u64;
    let n = Coefficients::per_macroblock(header.mode, Scale::Full) as u64;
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
        side: request("braw side codes", mbs * header.side_bytes() as u64, upload),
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

/// The parameter blocks of a picture, one per deblocking step.
fn params_blocks(h: &FrameHeader, stride: u64) -> Result<Vec<u8>, GpuError> {
    if h.tile_cols as usize > MAX_TILE_COLS {
        return Err(Error::InvalidArgument("too many tile columns for the GPU transform").into());
    }
    let mode = match h.mode {
        Mode::Classic => 0,
        Mode::Banded => 1,
        Mode::FourColor => 2,
        Mode::Large => 3,
    };
    let shape = FrameShape::new(h, Scale::Full);
    let weights = if h.side_codes {
        h.deblock_weights
    } else {
        crate::deblock::FIXED_WEIGHTS
    };
    let scales = Scales::for_mode(h.mode);
    let mut words = vec![
        mode,
        h.mbs_x(),
        h.mbs_y(),
        Coefficients::per_macroblock(h.mode, Scale::Full) as u32,
        shape.sizes.luma.0 as u32,
        shape.sizes.chroma.0 as u32,
        u32::from(h.tile_cols),
        u32::from(h.tile_rows),
        h.tile_height / h.mb_height(),
        0,
        if h.mode == Mode::Classic { 3 } else { 4 },
        0,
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

/// Workgroup counts covering `n` invocations within the per-dimension
/// limit.
fn groups(n: u64, max_per_dimension: u32) -> (u32, u32) {
    let total = n.div_ceil(u64::from(GROUP)).max(1);
    let x = total.min(u64::from(max_per_dimension));
    (x as u32, total.div_ceil(x) as u32)
}

impl GpuPipelines {
    /// Record the inverse transforms of the coefficient stage `c` and, when
    /// `options` ask for it (the default), its deblocking into `encoder`,
    /// reading and writing only `buffers` (see [`decode_footprint`]).
    /// Nothing is submitted; the planes in `buffers` hold the frame's
    /// coded planes, bit for bit the host's [`crate::decoder::transform_with`],
    /// once the submission completes. The output planes are cleared first,
    /// so macroblocks that were not decoded hold zeros.
    ///
    /// The coefficients, flags, side codes and parameters are uploaded by
    /// copies recorded into `encoder`, so frames recorded one after another
    /// into one submission may share every buffer but their planes.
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
                record_uploads(device, encoder, uploads);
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
        let limits = device.limits();
        let footprint = decode_footprint(h, &limits);
        let mbs = (h.mbs_x() * h.mbs_y()) as usize;
        if c.scale != Scale::Full {
            return Err(
                Error::InvalidArgument("the GPU transforms full-scale coefficients only").into(),
            );
        }
        if c.blocks.len() != mbs * Coefficients::per_macroblock(h.mode, Scale::Full)
            || c.decoded.len() != mbs
            || c.side.len() != mbs * h.side_bytes()
        {
            return Err(Error::InvalidArgument("coefficients do not match their header").into());
        }
        let stride = params_stride(&limits);
        let blocks = params_blocks(h, stride)?;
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
        let blocks_per_mb = if h.mode == Mode::Classic { 3 } else { 4 };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("braw transform"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind_group, &[0]);
        pass.set_pipeline(&p.transform);
        let (x, y) = groups(mbs as u64 * blocks_per_mb, max);
        pass.dispatch_workgroups(x, y, 1);
        // The edges inside the tiles are filtered as part of decoding the
        // tiles, as on the host; the option defers only the tile
        // boundaries. wgpu orders dispatches that share read-write
        // storage: each step sees the previous one's samples.
        pass.set_pipeline(&p.deblock);
        let (x, y) = groups(mbs as u64, max);
        let steps = if options.deblock { STEPS } else { 2 };
        {
            for step in 0..steps {
                pass.set_bind_group(0, &bind_group, &[(step as u64 * stride) as u32]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        Ok(())
    }
}

/// Transforms and deblocks frames on one wgpu device, from the host's
/// coefficient stage ([`crate::decoder::decode_coefficients`]): entropy
/// decoding stays on the host, where a tile is one serial stream.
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
    /// A decoder with its own pipelines, compiled for `device`. Prefer
    /// [`GpuDecoder::with_pipelines`] when it shares the device with a
    /// [`super::GpuDeveloper`].
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_pipelines(GpuPipelines::new(device))
    }

    /// A decoder using shared pipelines (pass a clone to share them).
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
        let c = crate::decoder::decode_coefficients(sample)?;
        self.decode_coefficients(device, queue, &c)
    }

    /// Transform and deblock a coefficient stage into new planes.
    pub fn decode_coefficients(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        c: &Coefficients,
    ) -> Result<GpuFrame, GpuError> {
        self.decode_coefficients_with(device, queue, c, &DecodeOptions::default())
    }

    /// [`GpuDecoder::decode_coefficients`] with explicit options: with
    /// [`DecodeOptions::deblock`] off the deblocking passes are skipped.
    pub fn decode_coefficients_with(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        c: &Coefficients,
        options: &DecodeOptions,
    ) -> Result<GpuFrame, GpuError> {
        let h = &c.header;
        let f = decode_footprint(h, &device.limits());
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
        self.pipelines.record_decode_with(
            device,
            &mut encoder,
            c,
            options,
            &buffers,
            &mut |device, encoder, uploads| staging.record(device, encoder, uploads),
        )?;
        queue.submit([encoder.finish()]);
        Ok(GpuFrame {
            header: h.clone(),
            shape: FrameShape::new(h, Scale::Full),
            luma,
            chroma: [chroma0, chroma1],
            side: c.side.clone(),
            incomplete_tiles: c.incomplete_tiles.clone(),
            deblocked: options.deblock,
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
