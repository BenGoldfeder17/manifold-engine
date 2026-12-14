//! Per-cell mesh instance run table texture (stage-0 1x1 dummy; filled by R40).

#![allow(dead_code)] // stage-0 stub: R3b1b binds and R40 fills this

use manifold_assets::GpuMeshInst;

pub(crate) struct CellRuns {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
}

impl CellRuns {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-cell-runs"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 16],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { _tex: tex, view }
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub(crate) fn update(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _insts: &[GpuMeshInst],
        _cell_count: u32,
    ) {
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-cell-runs", crate::memory::texture_bytes(&self._tex))]
    }
}
