//! Diffuse irradiance probe atlas and update hook (stage-0 1x1 dummy; filled by R24a/R24b/R30a).

#![allow(dead_code)] // stage-0 stub: R3b1b binds and R24a/R24b/R30a fill this

use crate::passes::{PassCtx, SharedBindings};
use manifold_assets::AssetRegistry;

pub(crate) struct Probes {
    _tex: wgpu::Texture,
    atlas_view: wgpu::TextureView,
}

impl Probes {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-probe-atlas"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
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
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let atlas_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { _tex: tex, atlas_view }
    }

    pub(crate) fn atlas_view(&self) -> &wgpu::TextureView {
        &self.atlas_view
    }

    pub(crate) fn encode(&mut self, _ctx: &mut PassCtx<'_>, _shared: &SharedBindings<'_>) {}

    pub(crate) fn create_pipelines(&mut self, _device: &wgpu::Device) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-probe-atlas", crate::memory::texture_bytes(&self._tex))]
    }
}

/// Mean albedo/roughness per material slot for probe hit shading (zeroed at stage 0; filled by R24a).
pub(crate) fn material_means(_assets: &AssetRegistry) -> [[f32; 4]; 256] {
    [[0.0; 4]; 256]
}
