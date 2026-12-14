//! Spatial-temporal physical denoiser hook (stage-0 stub; filled by R8a-R10b).

#![allow(dead_code)] // stage-0 stub: R8a-R10b fill this

use crate::passes::PassCtx;

pub(crate) struct DenoiseModule {}

impl DenoiseModule {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self {}
    }

    pub(crate) fn encode(&mut self, _ctx: &mut PassCtx<'_>) {}

    pub(crate) fn create_pipelines(&mut self, _device: &wgpu::Device) -> (f64, f64) {
        (0.0, 0.0)
    }

    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        Vec::new()
    }
}
