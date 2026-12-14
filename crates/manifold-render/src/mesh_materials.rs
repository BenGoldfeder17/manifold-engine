//! GPU uniform table of mesh materials (1,024 × 64-byte [`GpuMeshMaterial`] records at binding 23).

use bytemuck::Zeroable;
use manifold_assets::{GpuMeshMaterial, MESH_MATERIAL_COUNT};

pub(crate) const MESH_MATERIAL_TABLE_BYTES: u64 = 65_536;
const _: () =
    assert!(MESH_MATERIAL_COUNT * std::mem::size_of::<GpuMeshMaterial>() == MESH_MATERIAL_TABLE_BYTES as usize);

pub(crate) struct MeshMaterialTable {
    buf: wgpu::Buffer,
    last_revision: Option<u64>,
    cpu: Vec<GpuMeshMaterial>,
}

impl MeshMaterialTable {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let cpu = vec![GpuMeshMaterial::zeroed(); MESH_MATERIAL_COUNT];
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-mesh-materials"),
            size: MESH_MATERIAL_TABLE_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(&cpu));
        Self { buf, last_revision: None, cpu }
    }

    pub(crate) fn forget_revision(&mut self) {
        self.last_revision = None;
    }

    /// Write all 65,536 bytes when `revision` differs from the last written one (copying up to
    /// `MESH_MATERIAL_COUNT` entries and zeroing the remainder).
    pub(crate) fn write(&mut self, queue: &wgpu::Queue, entries: &[GpuMeshMaterial], revision: u64) {
        if self.last_revision == Some(revision) {
            return;
        }
        self.cpu.fill(GpuMeshMaterial::zeroed());
        let n = entries.len().min(MESH_MATERIAL_COUNT);
        self.cpu[..n].copy_from_slice(&entries[..n]);
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&self.cpu));
        self.last_revision = Some(revision);
    }

    pub(crate) fn entries(&self) -> &[GpuMeshMaterial] {
        &self.cpu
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
