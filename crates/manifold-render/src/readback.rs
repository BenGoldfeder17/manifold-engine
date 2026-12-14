//! Reading the G-buffer of the last rendered frame back to the CPU (tests and tools).

use crate::{READBACK_FAILED, Renderer};
use manifold_assets::GpuMeshInst;

/// One decoded G-buffer sample (layout: `GbufferOut` in `gbuffer.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GBufferSample {
    /// Hit position in the hit cell's chart.
    pub pos: [f32; 3],
    /// Distance along the (portal-unfolded) primary ray.
    pub t: f32,
    /// Cell that was hit.
    pub cell: u32,
    /// Portals the primary ray crossed before the hit.
    pub portal_steps: u32,
    /// Surface id (`SURF_*` in `march.wgsl`; [`GBufferSample::SURF_MESH`] for a mesh).
    pub surf: u32,
    pub index: u32,
    pub part: u32,
    pub extra: u32,
    /// The hit cell's chart is mirrored relative to the camera's.
    pub mirrored: bool,
    /// Unit normal in the hit cell's chart.
    pub normal: [f32; 3],
    /// Motion vector `prev_uv - cur_uv` (UV units; `16` when the point was behind the previous
    /// camera, `-16` on a view model, which the resolve pass hands on as zero motion).
    pub motion: [f32; 2],
}

impl GBufferSample {
    pub const SURF_MISS: u32 = 0;
    pub const SURF_WALL: u32 = 4;
    pub const SURF_FLOOR: u32 = 2;
    pub const SURF_MESH: u32 = 11;

    /// For a mesh hit: the instance (an index into [`GBufferReadback::instances`]) and the
    /// triangle, counted from the instance's first triangle (`instances[i].meta[3]`).
    pub fn mesh_hit(&self) -> Option<(u32, u32)> {
        (self.surf == Self::SURF_MESH)
            .then_some((self.index | ((self.extra & 0xFF) << 8), self.part | (((self.extra >> 8) & 0x7FF) << 8)))
    }
}

/// The G-buffer of one rendered frame (see [`Renderer::read_gbuffer`]).
#[derive(Clone, Debug)]
pub struct GBufferReadback {
    pub width: u32,
    pub height: u32,
    /// Row-major samples, `width * height`.
    pub samples: Vec<GBufferSample>,
    /// The frame's mesh instances in the order they were uploaded (sorted by cell, view models
    /// first in each cell): [`GBufferSample::mesh_hit`] indexes this list.
    pub instances: Vec<GpuMeshInst>,
}

impl GBufferReadback {
    pub fn at(&self, x: u32, y: u32) -> &GBufferSample {
        &self.samples[(y * self.width + x) as usize]
    }
}

impl Renderer {
    /// Copy the G-buffer of the last frame drawn by [`Renderer::render_frame`] (or
    /// [`Renderer::render_to_rgba8`]) back to the CPU, at render resolution. `None` before the
    /// first frame. Blocks until the GPU is done.
    pub fn read_gbuffer(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<GBufferReadback> {
        let targets = self.targets.as_ref()?;
        let (w, h) = targets.render_size;
        let pos = read_texture(device, queue, &targets.g_pos_t, w, h, 16);
        let ids = read_texture(device, queue, &targets.g_ids, w, h, 8);
        let nm = read_texture(device, queue, &targets.g_norm_mot, w, h, 8);
        let f32_at = |b: &[u8], o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let f16_at = |b: &[u8], o: usize| f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
        let samples = (0..(w * h) as usize)
            .map(|i| {
                let (x, y) = (u32_at(&ids, i * 8), u32_at(&ids, i * 8 + 4));
                let o = i * 8;
                GBufferSample {
                    pos: [f32_at(&pos, i * 16), f32_at(&pos, i * 16 + 4), f32_at(&pos, i * 16 + 8)],
                    t: f32_at(&pos, i * 16 + 12),
                    cell: x & 0xFFFF,
                    portal_steps: (x >> 16) & 0x3F,
                    part: (x >> 24) & 0xFF,
                    surf: y & 0xF,
                    index: (y >> 4) & 0xFF,
                    mirrored: (y >> 12) & 1 != 0,
                    extra: y >> 13,
                    normal: decode_oct_normal(f16_at(&nm, o), f16_at(&nm, o + 2)),
                    motion: [f16_at(&nm, o + 4), f16_at(&nm, o + 6)],
                }
            })
            .collect();
        Some(GBufferReadback { width: w, height: h, samples, instances: self.mesh_insts_sorted.clone() })
    }

    /// Copy what the resolve pass of the last frame handed to the upscaler (colour, depth and
    /// motion vectors) back to the CPU, at render resolution. `None` before the first frame.
    /// Blocks until the GPU is done.
    pub fn read_resolved(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<ResolvedReadback> {
        let targets = self.targets.as_ref()?;
        let (w, h) = targets.render_size;
        let hdr = read_texture(device, queue, &targets.resolved_hdr, w, h, 8);
        let depth = read_texture(device, queue, &targets.dlss_depth, w, h, 4);
        let mv = read_texture(device, queue, &targets.dlss_motion, w, h, 4);
        let f16_at = |b: &[u8], o: usize| f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
        let n = (w * h) as usize;
        Some(ResolvedReadback {
            width: w,
            height: h,
            color: (0..n).map(|i| [f16_at(&hdr, i * 8), f16_at(&hdr, i * 8 + 2), f16_at(&hdr, i * 8 + 4)]).collect(),
            depth: (0..n).map(|i| f32::from_le_bytes(depth[i * 4..i * 4 + 4].try_into().unwrap())).collect(),
            motion: (0..n).map(|i| [f16_at(&mv, i * 4), f16_at(&mv, i * 4 + 2)]).collect(),
        })
    }
}

/// The resolve pass's output for one frame (see [`Renderer::read_resolved`]); row-major,
/// `width * height` each.
#[derive(Clone, Debug)]
pub struct ResolvedReadback {
    pub width: u32,
    pub height: u32,
    /// Linear HDR colour before upscaling and post-processing.
    pub color: Vec<[f32; 3]>,
    /// Depth for the upscaler's closest-depth velocity dilation (0 = nearest, 1 = miss or sky).
    pub depth: Vec<f32>,
    /// Motion vector `prev_uv - cur_uv` handed to the upscaler.
    pub motion: Vec<[f32; 2]>,
}

/// Tightly packed copy of a 2D texture (`px_bytes` per texel).
pub(crate) fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
    px_bytes: u32,
) -> Vec<u8> {
    let row = (w * px_bytes).div_ceil(256) * 256;
    let stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("manifold-gbuffer-readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-gbuffer-readback") });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll G-buffer readback");
    let mapped = stage.slice(..).get_mapped_range().expect(READBACK_FAILED);
    let mut out = Vec::with_capacity((w * h * px_bytes) as usize);
    for y in 0..h {
        let o = (y * row) as usize;
        out.extend_from_slice(&mapped[o..o + (w * px_bytes) as usize]);
    }
    drop(mapped);
    stage.unmap();
    out
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let man = (h & 0x3FF) as f32;
    sign * match exp {
        0 => man * (2.0f32).powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * (2.0f32).powi(exp - 15),
    }
}

/// Inverse of `encode_oct_normal` in `gbuffer.wgsl`.
fn decode_oct_normal(px: f32, py: f32) -> [f32; 3] {
    let nz = 1.0 - px.abs() - py.abs();
    let (mut x, mut y) = (px, py);
    if nz < 0.0 {
        x = (1.0 - py.abs()) * if px >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - px.abs()) * if py >= 0.0 { 1.0 } else { -1.0 };
    }
    let l = (x * x + y * y + nz * nz).sqrt().max(1.0e-12);
    [x / l, y / l, nz / l]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_and_octahedral_normals_decode() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x4C00), 16.0);
        assert!((f16_to_f32(0x2E66) - 0.1).abs() < 1e-4);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        let n = decode_oct_normal(0.0, 0.0);
        assert_eq!(n, [0.0, 0.0, 1.0]);
        // A downward normal folds into the outer triangles.
        let n = decode_oct_normal(1.0, 0.0);
        assert!((n[0] - 1.0).abs() < 1e-6);
        let n = decode_oct_normal(0.0, 1.0 - 1e-7);
        assert!(n[1] > 0.99);
    }
}
