//! Auto-exposure metering hook (stage-0 stub; filled by R26).

#![allow(dead_code)] // stage-0 stub: R26 fills this

use crate::passes::PassCtx;

pub(crate) struct Exposure {}

impl Exposure {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self {}
    }

    pub(crate) fn encode(&mut self, _ctx: &mut PassCtx<'_>) {}

    pub(crate) fn create_pipelines(&mut self, _device: &wgpu::Device) -> (f64, f64) {
        (0.0, 0.0)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        Vec::new()
    }
}
