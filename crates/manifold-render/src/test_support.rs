//! Helpers shared by GPU tests (not part of the engine's API; frozen after stage 0).

use crate::{
    BackendPreference, EnvUniforms, FrameScene, GpuContext, RenderConfig, Renderer, ShadingModel,
    create_headless_context, physical_mode_support, readback,
};
use manifold_core::view::{ExposureMode, PostEffectsState};

/// [`create_headless_context`] with [`BackendPreference::Auto`]; on error prints
/// `"skipping {name}: {error}"` to stderr and returns `None`.
pub fn gpu_context_or_skip(name: &str) -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => Some(ctx),
        Err(error) => {
            eprintln!("skipping {name}: {error}");
            None
        }
    }
}

/// [`gpu_context_or_skip`], then [`physical_mode_support`]; on error prints
/// `"skipping {name}: {err}"` to stderr and returns `None`.
pub fn physical_context_or_skip(name: &str) -> Option<GpuContext> {
    let ctx = gpu_context_or_skip(name)?;
    if let Err(err) = physical_mode_support(&ctx.adapter) {
        eprintln!("skipping {name}: {err}");
        return None;
    }
    Some(ctx)
}

/// Create a headless RGBA8 [`Renderer`] for `config`, preparing physical pipelines when
/// `config.shading == ShadingModel::Physical`.
pub fn renderer_for(ctx: &GpuContext, config: RenderConfig) -> Renderer {
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, config);
    if config.shading == ShadingModel::Physical {
        r.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)
            .unwrap_or_else(|e| panic!("prepare_physical failed: {e}"));
    }
    r
}

/// Render `frames.max(1)` frames with [`Renderer::render_to_rgba8`]; `scene(true)` for the first
/// frame, `scene(false)` after. Returns the last frame's RGBA8 bytes.
pub fn render_frames<'a>(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    frames: u32,
    scene: impl Fn(bool) -> FrameScene<'a>,
) -> Vec<u8> {
    let n = frames.max(1);
    let mut rgba = Vec::new();
    for i in 0..n {
        let s = scene(i == 0);
        rgba = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &s).0;
    }
    rgba
}

/// Raw bytes of the resolved HDR target (`Rgba16Float`, 8 bytes per texel, tightly packed rows)
/// and its traced size `(w, h)`; `None` before the first frame.
pub(crate) fn read_resolved_raw(
    renderer: &Renderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Option<(Vec<u8>, u32, u32)> {
    let targets = renderer.targets.as_ref()?;
    let (w, h) = targets.render_size;
    let raw = readback::read_texture(device, queue, &targets.resolved_hdr, w, h, 8);
    Some((raw, w, h))
}

/// The resolved HDR target of the last frame as linear RGBA `f32` (pre-tone-map, traced size,
/// row-major); empty before the first frame.
pub fn read_resolved_linear(ctx: &GpuContext, renderer: &Renderer) -> Vec<[f32; 4]> {
    let Some((raw, _, _)) = read_resolved_raw(renderer, &ctx.device, &ctx.queue) else {
        return Vec::new();
    };
    decode_rgba16f(&raw)
}

fn decode_rgba16f(raw: &[u8]) -> Vec<[f32; 4]> {
    let f16_at = |b: &[u8], o: usize| readback::f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
    raw.as_chunks::<8>().0.iter().map(|px| [f16_at(px, 0), f16_at(px, 2), f16_at(px, 4), f16_at(px, 6)]).collect()
}

fn decode_rgba8_unorm(raw: &[u8]) -> Vec<[f32; 4]> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|px| {
            [
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
                px[3] as f32 / 255.0,
            ]
        })
        .collect()
}

/// The light pass's raw targets of the last frame, traced size, row-major, as `f32` RGBA
/// (`albedo_rough` as unorm `/ 255`). `aux` and `sun_term` are `None` in stylised mode.
pub struct LightTargets {
    pub width: u32,
    pub height: u32,
    pub diff: Vec<[f32; 4]>,
    pub spec: Vec<[f32; 4]>,
    pub albedo_rough: Vec<[f32; 4]>,
    pub aux: Option<Vec<[f32; 4]>>,
    pub sun_term: Option<Vec<[f32; 4]>>,
}

/// Read back the light pass's raw targets of the last rendered frame (empty before the first frame).
pub fn read_light_targets(ctx: &GpuContext, renderer: &Renderer) -> LightTargets {
    let Some(targets) = renderer.targets.as_ref() else {
        return LightTargets {
            width: 0,
            height: 0,
            diff: Vec::new(),
            spec: Vec::new(),
            albedo_rough: Vec::new(),
            aux: None,
            sun_term: None,
        };
    };
    let (w, h) = targets.render_size;
    let diff = decode_rgba16f(&readback::read_texture(&ctx.device, &ctx.queue, &targets.diff_irrad, w, h, 8));
    let spec = decode_rgba16f(&readback::read_texture(&ctx.device, &ctx.queue, &targets.spec_em, w, h, 8));
    let albedo_rough =
        decode_rgba8_unorm(&readback::read_texture(&ctx.device, &ctx.queue, &targets.albedo_rough, w, h, 4));
    let (aux, sun_term) = match &targets.physical {
        Some(pt) => (
            Some(decode_rgba16f(&readback::read_texture(&ctx.device, &ctx.queue, &pt.aux, w, h, 8))),
            Some(decode_rgba16f(&readback::read_texture(&ctx.device, &ctx.queue, &pt.sun_term, w, h, 8))),
        ),
        None => (None, None),
    };
    LightTargets { width: w, height: h, diff, spec, albedo_rough, aux, sun_term }
}

/// Mean of `0.2126 r + 0.7152 g + 0.0722 b` over `px` (`0.0` for an empty slice; non-finite
/// values count as `0.0`).
pub fn mean_luminance(px: &[[f32; 4]]) -> f32 {
    if px.is_empty() {
        return 0.0;
    }
    let sum: f64 = px
        .iter()
        .map(|&[r, g, b, _]| {
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if l.is_finite() { f64::from(l) } else { 0.0 }
        })
        .sum();
    (sum / px.len() as f64) as f32
}

/// `|a - b| / max(|b|, 1e-6)`.
pub fn rel_error(a: f32, b: f32) -> f32 {
    (a - b).abs() / b.abs().max(1.0e-6)
}

/// [`PostEffectsState`] configured for [`ExposureMode::Manual`] at `ev100`.
pub fn manual_exposure(ev100: f32) -> PostEffectsState {
    PostEffectsState { exposure_mode: ExposureMode::Manual { ev100 }, ..PostEffectsState::default() }
}

/// EV100 that places the mean Rec.709 luminance of finite texels in `resolved_linear` (rendered at
/// [`crate::EV100_UNITY`], so texels are cd/m2) at middle grey (`log2(8 * max(m, 1e-6))`).
pub fn metered_ev100(resolved_linear: &[[f32; 4]]) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for &[r, g, b, _] in resolved_linear {
        if r.is_finite() && g.is_finite() && b.is_finite() {
            sum += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
            count += 1;
        }
    }
    let m = if count > 0 { (sum / count as f64) as f32 } else { 0.0 };
    (8.0 * m.max(1.0e-6)).log2()
}

/// Read back the renderer's `EnvUniforms` GPU buffer (512 bytes).
#[doc(hidden)]
pub fn read_env_uniforms(ctx: &GpuContext, renderer: &Renderer) -> EnvUniforms {
    let size = std::mem::size_of::<EnvUniforms>() as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("manifold-readback-env"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder =
        ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-readback-env-enc") });
    encoder.copy_buffer_to_buffer(renderer.env.buffer(), 0, &staging, 0, size);
    ctx.queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().expect("map channel").expect("map env buffer");
    let view = slice.get_mapped_range().expect("mapped env buffer range");
    let out: EnvUniforms = bytemuck::pod_read_unaligned(&view);
    drop(view);
    staging.unmap();
    out
}
