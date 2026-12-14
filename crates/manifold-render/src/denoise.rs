//! Spatial-temporal physical denoiser hook (stage-0 stub; filled by R8a-R10b).

#![allow(dead_code)] // stage-0 stub: R8a-R10b fill this

use crate::RenderTargets;
use crate::passes::PassCtx;
use crate::shading::PhysicalTargets;

pub(crate) struct DenoiseViews<'a> {
    pub diffuse: &'a wgpu::TextureView,
    pub specular: &'a wgpu::TextureView,
    pub sun_vis: &'a wgpu::TextureView,
}

pub(crate) struct DenoiseModule {}

impl DenoiseModule {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self {}
    }

    pub(crate) fn encode(&mut self, _ctx: &mut PassCtx<'_>) {}

    pub(crate) fn resolve_inputs<'a>(
        &'a self,
        targets: &'a RenderTargets,
        physical: &'a PhysicalTargets,
    ) -> DenoiseViews<'a> {
        DenoiseViews {
            diffuse: &targets.diff_irrad_view,
            specular: &targets.spec_em_view,
            sun_vis: &physical.sun_term_view,
        }
    }

    pub(crate) fn create_pipelines(&mut self, _device: &wgpu::Device) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        Vec::new()
    }
}
