//! GPU uniform table of mesh materials (stage-0 64 KiB zeroed dummy; filled by R11b).

#![allow(dead_code)] // stage-0 stub: R3b1b binds and R11b fills this

pub(crate) const MESH_MATERIAL_TABLE_BYTES: u64 = 65_536;

pub(crate) struct MeshMaterialTable {
    buf: wgpu::Buffer,
}

impl MeshMaterialTable {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-mesh-materials"),
            size: MESH_MATERIAL_TABLE_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &vec![0u8; MESH_MATERIAL_TABLE_BYTES as usize]);
        Self { buf }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-mesh-materials", self.buf.size())]
    }
}
