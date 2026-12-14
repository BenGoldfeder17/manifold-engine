//! Light photometric profile uniform buffer (stage-0 16-byte dummy; filled in stage B).

#![allow(dead_code)] // stage-0 stub: R3b1b binds and stage B fills this

pub(crate) const LIGHT_PROFILES_BYTES: u64 = 16;

pub(crate) struct LightProfiles {
    buf: wgpu::Buffer,
}

impl LightProfiles {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-light-profiles"),
            size: LIGHT_PROFILES_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &[0u8; LIGHT_PROFILES_BYTES as usize]);
        Self { buf }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-light-profiles", self.buf.size())]
    }
}
