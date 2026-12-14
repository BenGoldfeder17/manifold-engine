//! Per-frame physical environment uniform buffer (`EnvUniforms`, filled in R4; sky and post
//! state attached in Stage A).

#![allow(dead_code)] // stage-0 stub: R3b1b and R4 read and fill these

use crate::{FrameScene, RenderConfig};

pub(crate) const ENV_UNIFORM_SIZE: u64 = 512;

pub(crate) struct EnvState {
    buf: wgpu::Buffer,
}

impl EnvState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-env-uniforms"),
            size: ENV_UNIFORM_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &[0u8; ENV_UNIFORM_SIZE as usize]);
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
        vec![("manifold-env-uniforms", ENV_UNIFORM_SIZE)]
    }
}
