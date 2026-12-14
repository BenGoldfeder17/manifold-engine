//! Per-frame physical environment uniform buffer (`EnvUniforms`, filled in R4; sky and post
//! state attached in Stage A).

#![allow(dead_code)] // stage-0 stub: R4 writes real values and exposes EnvUniforms

use crate::{FrameScene, RenderConfig};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct EnvUniforms {
    /// `x` = pre-exposure P of this frame (stylised: 1.0); `y` = EV100; `z` = previous frame's P;
    /// `w` = `x / z` (history scale; 1 after a scene reset).
    pub exposure: [f32; 4],
    /// `xyz` = unit direction to the sun (root frame); `w` = angular radius (radians).
    pub sun_dir_radius: [f32; 4],
    /// `rgb` = sun-disc radiance (cd/m2, not pre-exposed); `w` = illuminance at normal incidence (lux).
    pub sun_radiance: [f32; 4],
    /// L2 spherical harmonics of sky radiance (`rgb`, `w = 0`), cd/m2, root frame, sun disc excluded.
    pub sky_sh: [[f32; 4]; 9],
    /// `rgb` = fog colour / in-scatter albedo (linear); `w` = density per cell.
    pub fog: [f32; 4],
    /// `x` = height falloff per cell; `y` = base height (cells, root z); `z` = HG g; `w` = max opacity.
    pub fog_height: [f32; 4],
    /// `x` = primary range (60); `y` = secondary range (32); `z` = sun reach (96); `w` = near-field reach.
    pub ranges: [f32; 4],
    /// `x` = `PROBE_SCALE`; `y` = hysteresis; `z` = visibility softness; `w` = highest probe above floor (6).
    pub probe: [f32; 4],
    /// `x` = atlas width in cells; `y` = cells with probes; `z` = first slice cell; `w` = bit 0 folded.
    pub probe_grid: [u32; 4],
    /// `x` = sky model (0 gradient, 1 physical, 2 map); `y` = bit 0 physical, bit 1 raw, bit 2 sky on; `zw` reserved.
    pub flags: [u32; 4],
    /// `rgb` = ground albedo below the horizon; `w` = env map decode factor (cd/m2 per stored texel unit).
    pub ground: [f32; 4],
    /// Reserved for stage B.
    pub reserved: [[f32; 4]; 13],
}

const _: () = assert!(std::mem::size_of::<EnvUniforms>() == 512);

pub(crate) struct EnvState {
    buf: wgpu::Buffer,
}

impl EnvState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = std::mem::size_of::<EnvUniforms>() as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-env-uniforms"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zero = EnvUniforms::zeroed();
        queue.write_buffer(&buf, 0, bytemuck::bytes_of(&zero));
        Self { buf }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    pub(crate) fn write_frame(
        &mut self,
        _queue: &wgpu::Queue,
        _scene: &FrameScene<'_>,
        _config: &RenderConfig,
        _physical: bool,
        _reset: bool,
    ) {
    }

    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-env-uniforms", std::mem::size_of::<EnvUniforms>() as u64)]
    }
}
