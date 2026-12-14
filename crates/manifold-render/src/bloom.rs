//! Bloom pass module: runs the legacy quarter-res bloom pass today (physical mip-chain bloom
//! added by R27).

#![allow(dead_code)] // stage-0 stub: R1b reads memory_entries and R27 adds physical bloom

use crate::clear_att;
use crate::passes::PassCtx;

pub(crate) struct PostInputs<'a> {
    pub layout: &'a wgpu::BindGroupLayout,
    pub uniforms: &'a wgpu::Buffer,
    pub hdr: &'a wgpu::TextureView,
    pub hud: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub env: &'a wgpu::Buffer,
    pub target: &'a wgpu::TextureView,
}

pub(crate) struct Bloom {
    pipe: wgpu::RenderPipeline,
}

impl Bloom {
    pub(crate) fn new_legacy(pipe: wgpu::RenderPipeline) -> Self {
        Self { pipe }
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>, inputs: &PostInputs<'_>) {
        let bloom_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-bloom-bg"),
            layout: inputs.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: inputs.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(inputs.hdr) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(inputs.hdr) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(inputs.hud) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(inputs.sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: inputs.env.as_entire_binding() },
            ],
        });
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-pass-bloom"),
            color_attachments: &[Some(clear_att(inputs.target))],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &bloom_bg, &[]);
        pass.draw(0..3, 0..1);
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
