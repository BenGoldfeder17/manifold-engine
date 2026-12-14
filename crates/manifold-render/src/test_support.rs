//! Helpers shared by GPU tests (not part of the engine's API; frozen after stage 0).

use crate::{
    BackendPreference, FrameScene, GpuContext, RenderConfig, Renderer, ShadingModel, create_headless_context,
    physical_mode_support, readback,
};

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
    let f16_at = |b: &[u8], o: usize| readback::f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
    raw.as_chunks::<8>().0.iter().map(|px| [f16_at(px, 0), f16_at(px, 2), f16_at(px, 4), f16_at(px, 6)]).collect()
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
