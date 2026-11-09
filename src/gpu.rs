//! Reconstruction and colour processing on a GPU through wgpu (feature
//! `gpu`).
//!
//! The caller owns the device: build a [`GpuDeveloper`] from it once, then
//! turn decoded frames into linear camera RGB, or any later stage of the
//! colour pipeline, in three `f32` planes that stay on the GPU
//! ([`GpuRgb`]) until downloaded. The arithmetic is the host's, operation
//! for operation: [`crate::reconstruct::interpolate`] and
//! [`crate::reconstruct::convert`] for the camera RGB, the stages of
//! [`crate::color::Pipeline`] for the rest. Every stage up to the soft clip
//! equals the host bit for bit; the encoded stage runs the transfer
//! function on the device's `pow` and `log`, which are not correctly
//! rounded, and may differ from the host in the last few bits (see
//! [`Stage::Encoded`]).
//!
//! Frames are transformed and deblocked on the GPU at every decode scale
//! ([`GpuDecoder`], [`GpuPipelines::record_decode`]), bit for bit the
//! host's [`crate::decoder::decode_frame_scaled`]. Entropy decoding stays
//! on the host ([`crate::decoder::decode_coefficients_scaled`]): a tile is
//! one serial stream of macroblocks whose DC prediction chains through the
//! whole tile, so a frame offers only a hundred or two independent lanes
//! of work.
//!
//! # Working with your own GPU memory
//!
//! [`GpuDeveloper`] is a convenience that owns its scratch and submits its
//! own work. Underneath, one [`GpuPipelines`] per device (cheap to clone,
//! so shared freely) records into an encoder of yours with buffers of
//! yours:
//!
//! 1. Plan: [`decode_footprint`] and [`develop_footprint`] list every
//!    buffer a frame needs at its scale as [`BufferRequest`]s, from the
//!    header and the plane sizes, which [`crate::Frame::plane_sizes`]
//!    gives from the header before decoding.
//! 2. Allocate, or hand out regions of larger blocks: storage bindings
//!    start at multiples of `min_storage_buffer_offset_alignment` and are
//!    bound at exactly the requested size. All storage bindings are
//!    read-write, so they may share one buffer; the parameter block is a
//!    uniform and needs a buffer of its own.
//! 3. Record: [`GpuPipelines::record_develop`] into an encoder and submit
//!    when you choose. Uploads are copies recorded into the encoder, so
//!    they land in recording order: several frames recorded into one
//!    submission may reuse the same scratch buffers.
//!
//! The work runs in row bands of the crop; only the lattice interpolation
//! keeps per-band scratch ([`develop_footprint`]'s `ys`), which
//! [`default_band_rows`] sizes to the device's limits.
//!
//! Recording packs the host data it uploads (coefficients, planes) on the
//! calling thread alone by default, so it may be called under any lock of
//! yours; [`GpuPipelines::with_packing`] packs in parallel instead, on the
//! rayon pool the call runs in (see [`Packing`] for when that is safe).

use std::fmt;

mod decode;
mod develop;

pub use decode::{DecodeBuffers, DecodeFootprint, GpuDecoder, GpuFrame, decode_footprint};
pub use develop::{
    DEVELOP_INPUT_HALO, DevelopBuffers, DevelopFootprint, FrameShape, GpuDeveloper, GpuRgb, Stage,
    chroma_bytes, default_band_rows, develop_footprint, luma_bytes, rgb_plane_bytes,
};

use crate::error::Error;

/// Why a frame could not be processed on the GPU.
#[derive(Debug)]
pub enum GpuError {
    /// The host rejected the frame or the arguments (an invalid crop, a
    /// chroma method that does not apply to the frame, a stage that needs
    /// a colour pipeline without one), with the error the host functions
    /// return for them.
    Host(Error),
    /// A buffer the frame needs exceeds a limit of the device.
    TooLarge {
        /// Which buffer.
        what: &'static str,
        /// Bytes it needs.
        bytes: u64,
        /// The device's limit.
        limit: u64,
    },
    /// A buffer binding is smaller than the request it serves.
    BufferTooSmall {
        /// Which buffer.
        what: &'static str,
        /// Bytes available in the binding.
        size: u64,
        /// Bytes the frame needs.
        needed: u64,
    },
    /// A buffer lacks a usage its request needs.
    MissingUsage {
        /// Which buffer.
        what: &'static str,
        /// The usages the request needs.
        needs: wgpu::BufferUsages,
    },
    /// A binding's offset is not a multiple of the device's alignment for
    /// its kind of binding.
    Misaligned {
        /// Which buffer.
        what: &'static str,
        /// The binding's offset.
        offset: u64,
        /// The alignment the device requires.
        alignment: u64,
    },
    /// Waiting for the GPU failed.
    Poll(wgpu::PollError),
    /// Mapping a buffer for reading failed.
    Map(wgpu::BufferAsyncError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Host(e) => e.fmt(f),
            GpuError::TooLarge { what, bytes, limit } => {
                write!(f, "{what} needs {bytes} bytes, the device allows {limit}")
            }
            GpuError::BufferTooSmall { what, size, needed } => {
                write!(
                    f,
                    "{what} binding of {size} bytes, the frame needs {needed}"
                )
            }
            GpuError::MissingUsage { what, needs } => {
                write!(f, "{what} buffer lacks usage {needs:?}")
            }
            GpuError::Misaligned {
                what,
                offset,
                alignment,
            } => write!(
                f,
                "{what} binding at offset {offset}, not a multiple of {alignment}"
            ),
            GpuError::Poll(e) => write!(f, "waiting for the GPU: {e}"),
            GpuError::Map(e) => write!(f, "reading back from the GPU: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<Error> for GpuError {
    fn from(e: Error) -> Self {
        GpuError::Host(e)
    }
}

/// The compiled compute pipelines for one device.
///
/// Compiling them is the expensive part of setting up GPU work; compile
/// one set per device and share it between every [`GpuDeveloper`] on it.
/// They hold no per-frame state. Cloning is cheap: wgpu's pipeline and
/// layout handles are shared, so a clone uses the compiled pipelines
/// rather than compiling again.
#[derive(Debug, Clone)]
pub struct GpuPipelines {
    decode: decode::Pipelines,
    develop: develop::Pipelines,
    packing: Packing,
}

impl GpuPipelines {
    /// Compile the pipelines for `device`, packing uploads serially
    /// ([`Packing::Serial`]).
    pub fn new(device: &wgpu::Device) -> Self {
        GpuPipelines {
            decode: decode::Pipelines::new(device),
            develop: develop::Pipelines::new(device),
            packing: Packing::Serial,
        }
    }

    /// These pipelines, packing the uploads of what they record by
    /// `packing`. Cheap: the compiled pipelines are shared.
    pub fn with_packing(mut self, packing: Packing) -> Self {
        self.packing = packing;
        self
    }

    /// How recordings with these pipelines pack their uploads.
    pub fn packing(&self) -> Packing {
        self.packing
    }
}

/// How a recording packs the host data it uploads (coefficients, planes)
/// into its staging buffer: what [`GpuPipelines::record_decode`],
/// [`GpuPipelines::record_develop`] and the convenience types do on the
/// calling thread besides recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Packing {
    /// On the calling thread alone. The recording runs no rayon work, so
    /// it may be called while holding any lock.
    #[default]
    Serial,
    /// In parallel on the rayon pool the call runs in (the global pool
    /// outside one), with the `parallel` feature; serially without it.
    /// Faster for large frames: a 12K luma plane is 200 MB.
    ///
    /// A thread waiting in a rayon join runs other jobs of its pool
    /// meanwhile, and so may a worker helping with the packing. If such a
    /// job takes a lock the caller holds across the recording, it waits
    /// forever: on the caller's own thread, or on a worker the caller
    /// waits for. Record this way only where no job of that pool can take
    /// such a lock, for instance from a pool of its own entered from a
    /// plain thread.
    Parallel,
}

/// One buffer a GPU operation needs, as its footprint lists it: allocate a
/// buffer (or a region of one) of at least `bytes` with at least `usage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferRequest {
    /// What the buffer is for, usable as a debug label.
    pub label: &'static str,
    /// Bytes the operation reads or writes.
    pub bytes: u64,
    /// Usages the buffer must have.
    pub usage: wgpu::BufferUsages,
}

/// A growable GPU buffer.
struct Slot {
    buffer: Option<wgpu::Buffer>,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl Slot {
    fn new(label: &'static str, usage: wgpu::BufferUsages) -> Self {
        Slot {
            buffer: None,
            label,
            usage,
        }
    }

    /// A buffer of at least `size` bytes, reallocated with headroom when
    /// the current one is too small.
    fn get(&mut self, device: &wgpu::Device, size: u64) -> &wgpu::Buffer {
        if self.buffer.as_ref().is_none_or(|b| b.size() < size) {
            let headroom = (size + size / 4)
                .min(device.limits().max_buffer_size)
                .max(size);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: headroom.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
                usage: self.usage,
                mapped_at_creation: false,
            }));
        }
        self.buffer.as_ref().expect("allocated above")
    }
}

/// Check `binding` against `request` and return it narrowed to exactly
/// the requested bytes.
fn bind<'a>(
    binding: &wgpu::BufferBinding<'a>,
    request: &BufferRequest,
    alignment: u32,
) -> Result<wgpu::BufferBinding<'a>, GpuError> {
    let what = request.label;
    if !binding.buffer.usage().contains(request.usage) {
        return Err(GpuError::MissingUsage {
            what,
            needs: request.usage,
        });
    }
    let alignment = u64::from(alignment);
    if binding.offset % alignment != 0 {
        return Err(GpuError::Misaligned {
            what,
            offset: binding.offset,
            alignment,
        });
    }
    let rest = binding.buffer.size().saturating_sub(binding.offset);
    let size = binding.size.map_or(rest, |s| s.get().min(rest));
    if size < request.bytes {
        return Err(GpuError::BufferTooSmall {
            what,
            size,
            needed: request.bytes,
        });
    }
    Ok(wgpu::BufferBinding {
        buffer: binding.buffer,
        offset: binding.offset,
        size: wgpu::BufferSize::new(request.bytes),
    })
}

/// Fail when any request exceeds the device's storage binding limits.
fn check_limits(device: &wgpu::Device, requests: &[BufferRequest]) -> Result<(), GpuError> {
    let limits = device.limits();
    let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    for r in requests {
        if r.bytes > limit {
            return Err(GpuError::TooLarge {
                what: r.label,
                bytes: r.bytes,
                limit,
            });
        }
    }
    Ok(())
}

fn binding_entry(binding: u32, buffer: wgpu::BufferBinding<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(buffer),
    }
}

/// Data to upload, little-endian.
enum Part<'a> {
    Bytes(&'a [u8]),
    U16(&'a [u16]),
    I16(&'a [i16]),
}

impl Part<'_> {
    fn len(&self) -> usize {
        match self {
            Part::Bytes(b) => b.len(),
            Part::U16(v) => 2 * v.len(),
            Part::I16(v) => 2 * v.len(),
        }
    }

    /// Write the bytes to the start of `dst`, which holds at least
    /// [`Part::len`] bytes.
    fn write(&self, dst: &mut [u8], packing: Packing) {
        match self {
            Part::Bytes(b) => dst[..b.len()].copy_from_slice(b),
            Part::U16(v) => write_halves(dst, v, |x| x.to_le_bytes(), packing),
            Part::I16(v) => write_halves(dst, v, |x| x.to_le_bytes(), packing),
        }
    }
}

/// 16-bit values into `dst` as little-endian bytes, in parallel with
/// [`Packing::Parallel`] and the `parallel` feature: a 12K luma plane is
/// 200 MB. On little-endian machines each chunk is one block copy, which
/// matters when `dst` is write-combined staging memory.
fn write_halves<T: Copy + Sync + bytemuck::Pod>(
    dst: &mut [u8],
    v: &[T],
    le: impl Fn(T) -> [u8; 2] + Sync,
    packing: Packing,
) {
    const CHUNK: usize = 1 << 16;
    let copy = |(d, s): (&mut [u8], &[T])| {
        if cfg!(target_endian = "little") {
            d.copy_from_slice(bytemuck::cast_slice(s));
        } else {
            for (d, &s) in d.chunks_exact_mut(2).zip(s) {
                d.copy_from_slice(&le(s));
            }
        }
    };
    let dst = &mut dst[..2 * v.len()];
    #[cfg(feature = "parallel")]
    if packing == Packing::Parallel {
        use rayon::prelude::*;
        dst.par_chunks_mut(2 * CHUNK)
            .zip(v.par_chunks(CHUNK))
            .for_each(copy);
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = packing;
    dst.chunks_mut(2 * CHUNK)
        .zip(v.chunks(CHUNK))
        .for_each(copy);
}

/// Bytes to copy into a buffer region: `parts` one after another, then
/// zeros up to `size`.
struct Upload<'a> {
    buffer: &'a wgpu::Buffer,
    offset: u64,
    parts: &'a [Part<'a>],
    /// A multiple of 4, at least the parts' total length.
    size: u64,
}

impl<'a> Upload<'a> {
    /// `parts` into the start of `binding`, rounded up to whole words.
    fn new(binding: &wgpu::BufferBinding<'a>, parts: &'a [Part<'a>]) -> Self {
        let len: usize = parts.iter().map(Part::len).sum();
        Upload {
            buffer: binding.buffer,
            offset: binding.offset,
            parts,
            size: (len as u64).next_multiple_of(4),
        }
    }
}

/// Write `uploads` into one new staging buffer and record their copies
/// into `encoder`, so that they land in recording order, between the
/// commands recorded before and after, unlike `queue.write_buffer`, which
/// lands before the whole next submission. wgpu keeps the staging buffer
/// alive until the submission has run.
fn record_uploads(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    uploads: &[Upload<'_>],
    packing: Packing,
) {
    let total: u64 = uploads.iter().map(|u| u.size).sum();
    if total == 0 {
        return;
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("braw upload"),
        size: total,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        // A buffer mapped at creation starts zeroed, which pads each upload.
        let mut view = staging.slice(..).get_mapped_range_mut();
        let mut at = 0usize;
        for upload in uploads {
            let mut pos = at;
            for part in upload.parts {
                part.write(&mut view[pos..], packing);
                pos += part.len();
            }
            at += upload.size as usize;
        }
    }
    staging.unmap();
    let mut at = 0;
    for upload in uploads {
        if upload.size > 0 {
            encoder.copy_buffer_to_buffer(&staging, at, upload.buffer, upload.offset, upload.size);
        }
        at += upload.size;
    }
}

/// A staging buffer reused from frame to frame by the convenience types,
/// which would otherwise allocate a new mapped buffer, hundreds of
/// megabytes for a 12K frame, for every upload.
struct Staging {
    buffer: Option<wgpu::Buffer>,
}

impl Staging {
    fn new() -> Self {
        Staging { buffer: None }
    }

    /// Write `uploads` into the staging buffer and record their copies
    /// into `encoder`, like [`record_uploads`]. Waits until the GPU has
    /// finished the copies of the previous use of the buffer.
    fn record(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &[Upload<'_>],
        packing: Packing,
    ) -> Result<(), GpuError> {
        let total: u64 = uploads.iter().map(|u| u.size).sum();
        if total == 0 {
            return Ok(());
        }
        let reuse = self.buffer.as_ref().is_some_and(|b| b.size() >= total);
        if reuse {
            let buffer = self.buffer.as_ref().expect("checked above");
            let (tx, rx) = std::sync::mpsc::channel();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |r| drop(tx.send(r)));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(GpuError::Poll)?;
            rx.recv()
                .map_err(|_| GpuError::Map(wgpu::BufferAsyncError))?
                .map_err(GpuError::Map)?;
        } else {
            let size = (total + total / 4)
                .min(device.limits().max_buffer_size)
                .max(total)
                .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("braw staging"),
                size,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            }));
        }
        let buffer = self.buffer.as_ref().expect("allocated above");
        {
            let mut view = buffer.slice(..total).get_mapped_range_mut();
            let mut at = 0usize;
            for upload in uploads {
                let mut pos = at;
                for part in upload.parts {
                    part.write(&mut view[pos..], packing);
                    pos += part.len();
                }
                view[pos..at + upload.size as usize].fill(0);
                at += upload.size as usize;
            }
        }
        buffer.unmap();
        let mut at = 0;
        for upload in uploads {
            if upload.size > 0 {
                encoder.copy_buffer_to_buffer(
                    buffer,
                    at,
                    upload.buffer,
                    upload.offset,
                    upload.size,
                );
            }
            at += upload.size;
        }
        Ok(())
    }
}

/// Copy the first `size` bytes of each of `srcs` to the host, with one
/// submission and one wait, handing each buffer's mapped bytes to `f`
/// with its index.
fn read_buffers_with<const N: usize>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    srcs: &[&wgpu::Buffer; N],
    size: u64,
    mut f: impl FnMut(usize, &[u8]),
) -> Result<(), GpuError> {
    let staging = srcs.map(|_| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("braw readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("braw readback"),
    });
    for (src, dst) in srcs.iter().zip(&staging) {
        encoder.copy_buffer_to_buffer(src, 0, dst, 0, size);
    }
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    for buffer in &staging {
        let tx = tx.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
    }
    drop(tx);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(GpuError::Poll)?;
    // wgpu runs the callbacks before a waiting poll returns; a dropped
    // sender means a mapping never completed.
    for _ in 0..N {
        rx.recv()
            .map_err(|_| GpuError::Map(wgpu::BufferAsyncError))?
            .map_err(GpuError::Map)?;
    }
    for (i, buffer) in staging.iter().enumerate() {
        f(i, &buffer.slice(..).get_mapped_range());
        buffer.unmap();
    }
    Ok(())
}

/// Copy the first `size` bytes of `src` to the host.
#[cfg(test)]
fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>, GpuError> {
    let mut out = Vec::new();
    read_buffers_with(device, queue, &[src], size, |_, bytes| out = bytes.to_vec())?;
    Ok(out)
}

/// An `f32` value as a WGSL literal: the shortest decimal that parses back
/// to the same value, with the `f` suffix, so that it is parsed straight
/// to `f32` rather than through a wider type.
fn f32_constant(v: f32) -> String {
    format!("{v:?}f")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device, or `None` with a message when the machine has no adapter.
    pub(crate) fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("no GPU adapter, skipping: {e}");
                return None;
            }
        };
        Some(pollster::block_on(adapter.request_device(&Default::default())).expect("device"))
    }

    /// Run a test kernel `body` (WGSL, after the arithmetic helpers) over
    /// `n` invocations reading `input` words and writing
    /// `out_words` words per invocation. The kernel defines
    /// `opaque_zero()`.
    fn run_kernel(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        body: &str,
        input: &[u32],
        n: u32,
        out_words: u32,
    ) -> Vec<u32> {
        let source = format!("{}\n{body}", include_str!("gpu/arith.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bytes: Vec<u8> = input.iter().flat_map(|w| w.to_le_bytes()).collect();
        let inp = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&inp, 0, &bytes);
        let size = u64::from(n * out_words * 4);
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding_entry(0, inp.as_entire_buffer_binding()),
                binding_entry(1, out.as_entire_buffer_binding()),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
        }
        queue.submit([encoder.finish()]);
        read_buffer(device, queue, &out, size)
            .unwrap()
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }

    /// A small xorshift generator for test operands.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// The corrected division gives the host's quotient on operands of
    /// every magnitude ratio, both signs and exact quotients.
    #[test]
    fn division_is_correctly_rounded() {
        let Some((device, queue)) = device() else {
            return;
        };
        let mut rng = Rng(7_046_029_254_386_353_131);
        let n = 1 << 18;
        let mut input = vec![0u32];
        let mut pairs = Vec::new();
        for i in 0..n {
            let r = rng.next();
            let mut a = f32::from_bits(
                (r as u32 & ((1 << 23) - 1)) | ((100 + (r >> 32) % 56) as u32) << 23,
            );
            let b = f32::from_bits(
                ((r >> 23) as u32 & ((1 << 23) - 1)) | ((100 + (r >> 40) % 56) as u32) << 23,
            );
            match i % 5 {
                0 => a = b * ((r >> 50) % 1000) as f32,
                1 => a = -a,
                2 => a = (r >> 44) as f32 % 4096.0,
                _ => {}
            }
            input.extend([a.to_bits(), b.to_bits()]);
            pairs.push((a, b));
        }
        let body = r"
@group(0) @binding(0) var<storage, read_write> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
fn opaque_zero() -> u32 { return inp[0]; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if 2u * i + 2u >= arrayLength(&inp) { return; }
    let a = bitcast<f32>(inp[2u * i + 1u]);
    let b = bitcast<f32>(inp[2u * i + 2u]);
    outp[i] = bitcast<u32>(quot(a, b));
}
";
        let out = run_kernel(&device, &queue, body, &input, n, 1);
        let bad: Vec<String> = pairs
            .iter()
            .zip(&out)
            .filter(|&(&(a, b), &q)| q != (a / b).to_bits())
            .map(|(&(a, b), &q)| format!("{a:e} / {b:e}: {:e} != {:e}", f32::from_bits(q), a / b))
            .collect();
        assert!(
            bad.is_empty(),
            "{} wrong: {:?}",
            bad.len(),
            &bad[..bad.len().min(10)]
        );
    }

    #[test]
    fn gpu_types_can_be_shared_between_threads() {
        fn check<T: Send + Sync>() {}
        check::<GpuPipelines>();
        check::<GpuDecoder>();
        check::<GpuDeveloper>();
    }
}
