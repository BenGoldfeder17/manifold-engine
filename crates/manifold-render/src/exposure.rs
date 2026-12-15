//! Physical auto-exposure metering (16x16 tile reduction), temporal adaptation, GPU publish into
//! `EnvUniforms` bytes 0..16, and per-renderer post tracking.

use crate::passes::PassCtx;
use crate::{DebugView, ShadingModel};
use bytemuck::{Pod, Zeroable};
use manifold_core::view::{AutoExposure, EXPOSURE_METER_TILES, ExposureMode, PostEffectsState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ExposureUniforms {
    /// x = min_ev100, y = max_ev100, z = compensation_ev, w = dt (s)
    ev_range: [f32; 4],
    /// x = speed_up, y = speed_down, z = low_cut, w = high_cut
    speed_cut: [f32; 4],
    /// x: bit 0 snap, bit 1 take previous EV from env.exposure.y; yzw = 0
    flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<ExposureUniforms>() == 48);

pub(crate) const NOMINAL_FRAME_SECS: f32 = 1.0 / 60.0;
pub(crate) const MAX_ADAPT_STEP_SECS: f32 = 0.25;

/// Auto-exposure shader source (`env.wgsl` + `exposure_phys.wgsl`).
pub(crate) fn exposure_shader_source() -> String {
    let mut s = String::from(include_str!("env.wgsl"));
    s.push('\n');
    s.push_str(include_str!("exposure_phys.wgsl"));
    s
}

/// This frame's auto-exposure decision (made in `EnvState::write_frame`, read by the hook).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AutoExposureFrame {
    pub params: AutoExposure,
    pub dt: f32,
    pub entered: bool,
    pub seed_ev100: f32,
    pub reset_history: bool,
}

/// Per-renderer post bookkeeping stored in `EnvState` so hooks can inspect the frame's post state
/// and auto-exposure decision through `ctx.env`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PostTracker {
    last_time: Option<f32>,
    auto_last_frame: bool,
    last_cpu_ev100: Option<f32>,
    warned_stylised: bool,
    frame: Option<AutoExposureFrame>,
    post: Option<PostEffectsState>,
}

impl PostTracker {
    /// Called once per frame as the first statement of `EnvState::write_frame`.
    pub fn begin_frame(
        &mut self,
        post: &PostEffectsState,
        physical: bool,
        reset_history: bool,
    ) -> Option<AutoExposureFrame> {
        self.post = Some(*post);
        let dt = match (self.last_time, post.time.is_finite()) {
            (Some(prev), true) if post.time > prev => (post.time - prev).min(MAX_ADAPT_STEP_SECS),
            _ => NOMINAL_FRAME_SECS,
        };
        if post.time.is_finite() {
            self.last_time = Some(post.time);
        }
        if !physical {
            if matches!(post.exposure_mode, ExposureMode::Auto(_)) && !self.warned_stylised {
                self.warned_stylised = true;
                eprintln!(
                    "manifold-render: warning: ExposureMode::Auto needs physical shading; using Fixed (warned once)"
                );
            }
            self.auto_last_frame = false;
            self.frame = None;
            return None;
        }
        if let ExposureMode::Auto(a) = post.exposure_mode {
            let f = AutoExposureFrame {
                params: a.sanitized(),
                dt,
                entered: !self.auto_last_frame,
                seed_ev100: self.last_cpu_ev100.unwrap_or(crate::env::DEFAULT_PHYSICAL_EV100),
                reset_history,
            };
            self.auto_last_frame = true;
            self.frame = Some(f);
            Some(f)
        } else {
            self.auto_last_frame = false;
            self.frame = None;
            None
        }
    }

    /// Records the EV100 of the block `EnvState::write_frame` built for Fixed/Manual physical frames.
    pub fn note_cpu_ev100(&mut self, ev100: f32) {
        if ev100.is_finite() {
            self.last_cpu_ev100 = Some(ev100);
        }
    }

    pub fn frame(&self) -> Option<AutoExposureFrame> {
        self.frame
    }

    #[allow(dead_code)] // read by physical bloom hook
    pub fn post(&self) -> Option<&PostEffectsState> {
        self.post.as_ref()
    }
}

/// Auto-exposure state after the last rendered frame (blocks on a GPU readback).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureReadout {
    /// Display exposure of that frame and pre-exposure of the next: `1 / (1.2 * 2^ev100)`.
    pub exposure: f32,
    pub ev100: f32,
    /// Pre-exposure that frame's light pass used.
    pub pre_exposure: f32,
    /// `exposure / pre_exposure`: the next frame's history scale.
    pub history_scale: f32,
}

struct ExposurePipelines {
    meter_bgl: wgpu::BindGroupLayout,
    adapt_bgl: wgpu::BindGroupLayout,
    meter_pipe: wgpu::RenderPipeline,
    adapt_pipe: wgpu::RenderPipeline,
}

pub(crate) struct Exposure {
    meter: wgpu::Texture,
    meter_view: wgpu::TextureView,
    adapt: wgpu::Texture,
    adapt_views: [wgpu::TextureView; 2],
    uniforms: wgpu::Buffer,
    pipes: Option<ExposurePipelines>,
    cur: usize,
    has_adapted: bool,
    ran_this_frame: AtomicBool,
    published_last_frame: AtomicBool,
}

impl Exposure {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let meter = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-exposure-meter"),
            size: wgpu::Extent3d {
                width: EXPOSURE_METER_TILES,
                height: EXPOSURE_METER_TILES,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let meter_view = meter.create_view(&wgpu::TextureViewDescriptor::default());

        let adapt = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-exposure-adapt"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let def_ev = crate::env::DEFAULT_PHYSICAL_EV100;
        let def_p = crate::env::ev100_to_exposure(def_ev);
        let init_texel = [def_p, def_ev, def_p, 1.0_f32];
        let mut init_bytes = Vec::with_capacity(32);
        init_bytes.extend_from_slice(bytemuck::bytes_of(&init_texel));
        init_bytes.extend_from_slice(bytemuck::bytes_of(&init_texel));
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &adapt,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &init_bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
        );

        let adapt_views = [0u32, 1u32].map(|layer| {
            adapt.create_view(&wgpu::TextureViewDescriptor {
                label: Some("manifold-exposure-adapt-layer"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-exposure-uniforms"),
            size: std::mem::size_of::<ExposureUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zero = ExposureUniforms::zeroed();
        queue.write_buffer(&uniforms, 0, bytemuck::bytes_of(&zero));

        Self {
            meter,
            meter_view,
            adapt,
            adapt_views,
            uniforms,
            pipes: None,
            cur: 0,
            has_adapted: false,
            ran_this_frame: AtomicBool::new(false),
            published_last_frame: AtomicBool::new(false),
        }
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>) {
        if ctx.shading != ShadingModel::Physical || ctx.config.debug_view != DebugView::None || self.pipes.is_none() {
            self.ran_this_frame.store(false, Ordering::Relaxed);
            return;
        }
        let Some(frame) = ctx.env.post_tracker.frame() else {
            self.ran_this_frame.store(false, Ordering::Relaxed);
            return;
        };
        let snap = frame.reset_history || !self.has_adapted;
        self.encode_auto(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            &ctx.targets.resolved_hdr_view,
            ctx.env.buffer(),
            &frame,
            snap,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_auto(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        env: &wgpu::Buffer,
        frame: &AutoExposureFrame,
        snap: bool,
    ) {
        let Some(pipes) = self.pipes.as_ref() else {
            self.ran_this_frame.store(false, Ordering::Relaxed);
            return;
        };
        let p = frame.params;
        let flags_x = u32::from(snap) | (u32::from(frame.entered && !snap) << 1);
        let u = ExposureUniforms {
            ev_range: [p.min_ev100, p.max_ev100, p.compensation_ev, frame.dt],
            speed_cut: [p.speed_up, p.speed_down, p.low_cut, p.high_cut],
            flags: [flags_x, 0, 0, 0],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));

        let meter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-exposure-meter-bg"),
            layout: &pipes.meter_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(source) },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-exposure-meter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.meter_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.meter_pipe);
            pass.set_bind_group(0, &meter_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let prev_idx = self.cur;
        let next_idx = 1 - self.cur;
        let adapt_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-exposure-adapt-bg"),
            layout: &pipes.adapt_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.meter_view) },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.adapt_views[prev_idx]),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-exposure-adapt"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.adapt_views[next_idx],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.adapt_pipe);
            pass.set_bind_group(0, &adapt_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.cur = next_idx;
        self.has_adapted = true;
        self.ran_this_frame.store(true, Ordering::Relaxed);
    }

    pub(crate) fn will_publish(&self) -> bool {
        self.ran_this_frame.load(Ordering::Relaxed)
    }

    pub(crate) fn publish(&self, encoder: &mut wgpu::CommandEncoder, env: &wgpu::Buffer) -> bool {
        let ran = self.ran_this_frame.swap(false, Ordering::Relaxed);
        self.published_last_frame.store(ran, Ordering::Relaxed);
        if !ran {
            return false;
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.adapt,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: self.cur as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: env,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: None, rows_per_image: None },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        true
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        let t_naga = Instant::now();
        let src = exposure_shader_source();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-exposure-phys"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let naga_ms = t_naga.elapsed().as_secs_f64() * 1000.0;

        let t_pipe = Instant::now();
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let meter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure-meter-bgl"),
            entries: &[uniform_entry(0), uniform_entry(1), tex_entry(2)],
        });
        let adapt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure-adapt-bgl"),
            entries: &[uniform_entry(0), uniform_entry(1), tex_entry(3), tex_entry(4)],
        });

        let meter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("exposure-meter-pl"),
            bind_group_layouts: &[Some(&meter_bgl)],
            immediate_size: 0,
        });
        let adapt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("exposure-adapt-pl"),
            bind_group_layouts: &[Some(&adapt_bgl)],
            immediate_size: 0,
        });

        let mk_pipe = |label, layout: &wgpu::PipelineLayout, entry, format| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_exposure"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let meter_pipe =
            mk_pipe("manifold-exposure-meter-pipe", &meter_pl, "fs_exposure_meter", wgpu::TextureFormat::Rg32Float);
        let adapt_pipe =
            mk_pipe("manifold-exposure-adapt-pipe", &adapt_pl, "fs_exposure_adapt", wgpu::TextureFormat::Rgba32Float);
        let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

        self.pipes = Some(ExposurePipelines { meter_bgl, adapt_bgl, meter_pipe, adapt_pipe });
        (naga_ms, pipe_ms)
    }

    fn read_current_texel(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> ExposureReadout {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-exposure-readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-exposure-read") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.adapt,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: self.cur as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..16);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let f = |o: usize| f32::from_le_bytes(data[o..o + 4].try_into().unwrap());
        let out = ExposureReadout { exposure: f(0), ev100: f(4), pre_exposure: f(8), history_scale: f(12) };
        drop(data);
        staging.unmap();
        out
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("manifold-exposure-meter", crate::memory::texture_bytes(&self.meter)),
            ("manifold-exposure-adapt", crate::memory::texture_bytes(&self.adapt)),
            ("manifold-exposure-uniforms", self.uniforms.size()),
        ]
    }
}

impl crate::Renderer {
    /// Auto-exposure readout of the last rendered frame (blocks on a GPU readback).
    /// `None` when the last frame did not run auto exposure (stylised, Fixed, Manual, debug view).
    pub fn read_exposure(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<ExposureReadout> {
        if !self.exposure.published_last_frame.load(Ordering::Relaxed) {
            return None;
        }
        Some(self.exposure.read_current_texel(device, queue))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::ev100_to_exposure;
    use crate::test_support;
    use manifold_core::Rng;
    use manifold_core::view::exposure_meter_tiles;

    const W: u32 = 160;
    const H: u32 = 90;

    fn log_normal_luma(seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let mut out = Vec::with_capacity((W * H) as usize);
        for _ in 0..(W * H) {
            let u = (rng.f32() + rng.f32() + rng.f32() + rng.f32()) - 2.0;
            let stops = u * (1.5 / 0.577_350_26);
            out.push(stops.exp2());
        }
        out
    }

    fn make_source_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        luma: &[f32],
        pre_exp: f32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("r26-unit-src"),
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut bytes = Vec::with_capacity((W * H * 16) as usize);
        for &l in luma {
            let v = l * pre_exp;
            let px = [v, v, v, 1.0_f32];
            bytes.extend_from_slice(bytemuck::bytes_of(&px));
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 16), rows_per_image: Some(H) },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn make_env_buf(device: &wgpu::Device, queue: &wgpu::Queue, ev100: f32, fill: u8) -> wgpu::Buffer {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("r26-unit-env"),
            size: 512,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut raw = vec![fill; 512];
        let p = ev100_to_exposure(ev100);
        let hdr = [p, ev100, p, 1.0_f32];
        raw[0..16].copy_from_slice(bytemuck::bytes_of(&hdr));
        queue.write_buffer(&buf, 0, &raw);
        buf
    }

    fn read_buf_512(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer) -> Vec<u8> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("r26-unit-read-env"),
            size: 512,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r26-read-env") });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, 512);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().unwrap().to_vec();
        staging.unmap();
        bytes
    }

    #[test]
    fn exposure_shader_validates_with_naga() {
        let src = exposure_shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("WGSL parse error:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error:\n{e:?}"));

        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("ExposureParams"))
            .expect("ExposureParams in WGSL");
        assert_eq!(layouter[handle].size as usize, std::mem::size_of::<ExposureUniforms>());
    }

    #[test]
    fn gpu_meter_and_adapt_match_the_core_twin() {
        let Some(ctx) = test_support::gpu_context_or_skip("gpu_meter_and_adapt_match_the_core_twin") else { return };
        let mut exp = Exposure::new(&ctx.device, &ctx.queue);
        exp.create_pipelines(&ctx.device);

        let luma = log_normal_luma(7);
        let p = ev100_to_exposure(9.0);
        let (_tex, view) = make_source_tex(&ctx.device, &ctx.queue, &luma, p);
        let env = make_env_buf(&ctx.device, &ctx.queue, 9.0, 0);
        let frame = AutoExposureFrame {
            params: AutoExposure::default(),
            dt: NOMINAL_FRAME_SECS,
            entered: true,
            seed_ev100: 9.0,
            reset_history: true,
        };
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        exp.encode_auto(&ctx.device, &ctx.queue, &mut enc, &view, &env, &frame, true);
        ctx.queue.submit(Some(enc.finish()));

        let ro = exp.read_current_texel(&ctx.device, &ctx.queue);
        let twin_ev = AutoExposure::default().target_ev100(&exposure_meter_tiles(&luma, W, H)).unwrap();
        assert!((ro.ev100 - twin_ev).abs() <= 0.02, "gpu={} twin={twin_ev}", ro.ev100);
        assert_eq!(ro.pre_exposure.to_bits(), p.to_bits());
        let expected_e = ev100_to_exposure(ro.ev100);
        assert!((ro.exposure - expected_e).abs() / expected_e <= 1.0e-6);
        let expected_w = ro.exposure / ro.pre_exposure;
        assert!((ro.history_scale - expected_w).abs() / expected_w <= 1.0e-6);
    }

    #[test]
    fn gpu_meter_is_independent_of_the_pre_exposure() {
        let Some(ctx) = test_support::gpu_context_or_skip("gpu_meter_is_independent_of_the_pre_exposure") else {
            return;
        };
        let mut exp = Exposure::new(&ctx.device, &ctx.queue);
        exp.create_pipelines(&ctx.device);
        let luma = log_normal_luma(7);
        let run = |exp: &mut Exposure, ev_seed: f32| {
            let p = ev100_to_exposure(ev_seed);
            let (_tex, view) = make_source_tex(&ctx.device, &ctx.queue, &luma, p);
            let env = make_env_buf(&ctx.device, &ctx.queue, ev_seed, 0);
            let frame = AutoExposureFrame {
                params: AutoExposure::default(),
                dt: NOMINAL_FRAME_SECS,
                entered: true,
                seed_ev100: ev_seed,
                reset_history: true,
            };
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            exp.encode_auto(&ctx.device, &ctx.queue, &mut enc, &view, &env, &frame, true);
            ctx.queue.submit(Some(enc.finish()));
            exp.read_current_texel(&ctx.device, &ctx.queue).ev100
        };
        let ev_a = run(&mut exp, 4.0);
        let ev_b = run(&mut exp, 14.0);
        assert!((ev_a - ev_b).abs() <= 0.02, "ev_4={ev_a} ev_14={ev_b}");
    }

    #[test]
    fn gpu_meter_skips_nan_and_clamps_inf() {
        let Some(ctx) = test_support::gpu_context_or_skip("gpu_meter_skips_nan_and_clamps_inf") else { return };
        let mut exp = Exposure::new(&ctx.device, &ctx.queue);
        exp.create_pipelines(&ctx.device);
        let clean = log_normal_luma(7);
        let mut dirty = clean.clone();
        let n = dirty.len();
        for i in 0..20usize {
            dirty[(i * 701) % n] = f32::NAN;
            dirty[(i * 709 + 13) % n] = f32::INFINITY;
        }
        let run = |exp: &mut Exposure, img: &[f32]| {
            let p = ev100_to_exposure(9.0);
            let (_tex, view) = make_source_tex(&ctx.device, &ctx.queue, img, p);
            let env = make_env_buf(&ctx.device, &ctx.queue, 9.0, 0);
            let frame = AutoExposureFrame {
                params: AutoExposure::default(),
                dt: NOMINAL_FRAME_SECS,
                entered: true,
                seed_ev100: 9.0,
                reset_history: true,
            };
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            exp.encode_auto(&ctx.device, &ctx.queue, &mut enc, &view, &env, &frame, true);
            ctx.queue.submit(Some(enc.finish()));
            exp.read_current_texel(&ctx.device, &ctx.queue).ev100
        };
        let ev_clean = run(&mut exp, &clean);
        let ev_dirty = run(&mut exp, &dirty);
        assert!(ev_dirty.is_finite(), "dirty EV not finite: {ev_dirty}");
        assert!((ev_dirty - ev_clean).abs() <= 0.05, "clean={ev_clean} dirty={ev_dirty}");
    }

    #[test]
    fn gpu_adapt_steps_like_the_twin() {
        let Some(ctx) = test_support::gpu_context_or_skip("gpu_adapt_steps_like_the_twin") else { return };
        let mut exp = Exposure::new(&ctx.device, &ctx.queue);
        exp.create_pipelines(&ctx.device);
        let ae = AutoExposure::default();
        let a = log_normal_luma(7);
        let b: Vec<f32> = a.iter().map(|&v| v * 16.0).collect();
        let p = ev100_to_exposure(9.0);
        let (_ta, va) = make_source_tex(&ctx.device, &ctx.queue, &a, p);
        let (_tb, vb) = make_source_tex(&ctx.device, &ctx.queue, &b, p);
        let env9 = make_env_buf(&ctx.device, &ctx.queue, 9.0, 0);

        // Frame 1: snap on image A.
        let f1 = AutoExposureFrame {
            params: ae,
            dt: NOMINAL_FRAME_SECS,
            entered: true,
            seed_ev100: 9.0,
            reset_history: true,
        };
        let mut enc1 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        exp.encode_auto(&ctx.device, &ctx.queue, &mut enc1, &va, &env9, &f1, true);
        ctx.queue.submit(Some(enc1.finish()));
        let ev1 = exp.read_current_texel(&ctx.device, &ctx.queue).ev100;

        // Frame 2: image A * 16, dt = 1/60, no snap.
        let f2 = AutoExposureFrame {
            params: ae,
            dt: NOMINAL_FRAME_SECS,
            entered: false,
            seed_ev100: 9.0,
            reset_history: false,
        };
        let mut enc2 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        exp.encode_auto(&ctx.device, &ctx.queue, &mut enc2, &vb, &env9, &f2, false);
        ctx.queue.submit(Some(enc2.finish()));
        let ev2 = exp.read_current_texel(&ctx.device, &ctx.queue).ev100;
        let target2 = ae.target_ev100(&exposure_meter_tiles(&b, W, H)).unwrap();
        let expect2 = ae.adapt(ev1, target2, NOMINAL_FRAME_SECS);
        assert!((ev2 - expect2).abs() <= 0.01, "ev2={ev2} expect2={expect2}");

        // Frame 3: entered (flag bit 1) taking prev EV from env.exposure.y = 2.0.
        let env2 = make_env_buf(&ctx.device, &ctx.queue, 2.0, 0);
        let (_tb2, vb2) = make_source_tex(&ctx.device, &ctx.queue, &b, ev100_to_exposure(2.0));
        let f3 = AutoExposureFrame { params: ae, dt: 0.1, entered: true, seed_ev100: 2.0, reset_history: false };
        let mut enc3 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        exp.encode_auto(&ctx.device, &ctx.queue, &mut enc3, &vb2, &env2, &f3, false);
        ctx.queue.submit(Some(enc3.finish()));
        let ev3 = exp.read_current_texel(&ctx.device, &ctx.queue).ev100;
        let expect3 = ae.adapt(2.0, target2, 0.1);
        assert!((ev3 - expect3).abs() <= 0.01, "ev3={ev3} expect3={expect3}");
    }

    #[test]
    fn publish_writes_exactly_bytes_0_to_15() {
        let Some(ctx) = test_support::gpu_context_or_skip("publish_writes_exactly_bytes_0_to_15") else { return };
        let mut exp = Exposure::new(&ctx.device, &ctx.queue);
        exp.create_pipelines(&ctx.device);

        // Publish before any encode_auto returns false and writes nothing.
        let env = make_env_buf(&ctx.device, &ctx.queue, 9.0, 0xAB);
        let before = read_buf_512(&ctx.device, &ctx.queue, &env);
        let mut enc0 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(!exp.publish(&mut enc0, &env));
        ctx.queue.submit(Some(enc0.finish()));
        assert_eq!(read_buf_512(&ctx.device, &ctx.queue, &env), before);

        // Encode auto then publish: bytes 0..16 match texel, bytes 16..512 stay 0xAB.
        let luma = log_normal_luma(7);
        let p = ev100_to_exposure(9.0);
        let (_tex, view) = make_source_tex(&ctx.device, &ctx.queue, &luma, p);
        let frame = AutoExposureFrame {
            params: AutoExposure::default(),
            dt: NOMINAL_FRAME_SECS,
            entered: true,
            seed_ev100: 9.0,
            reset_history: true,
        };
        let mut enc1 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        exp.encode_auto(&ctx.device, &ctx.queue, &mut enc1, &view, &env, &frame, true);
        assert!(exp.will_publish());
        assert!(exp.publish(&mut enc1, &env));
        assert!(!exp.will_publish());
        ctx.queue.submit(Some(enc1.finish()));

        let ro = exp.read_current_texel(&ctx.device, &ctx.queue);
        let after = read_buf_512(&ctx.device, &ctx.queue, &env);
        let expected_hdr = [ro.exposure, ro.ev100, ro.pre_exposure, ro.history_scale];
        assert_eq!(&after[0..16], bytemuck::bytes_of(&expected_hdr));
        assert!(after[16..512].iter().all(|&b| b == 0xAB), "publish touched bytes outside 0..16");

        // Second publish without encode_auto returns false and leaves CPU-written bytes 0..16 intact.
        let cpu_override = [0.25_f32, 3.0, 0.25, 1.0];
        ctx.queue.write_buffer(&env, 0, bytemuck::bytes_of(&cpu_override));
        let mut enc2 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(!exp.publish(&mut enc2, &env));
        ctx.queue.submit(Some(enc2.finish()));
        let after2 = read_buf_512(&ctx.device, &ctx.queue, &env);
        assert_eq!(&after2[0..16], bytemuck::bytes_of(&cpu_override));
    }
}
