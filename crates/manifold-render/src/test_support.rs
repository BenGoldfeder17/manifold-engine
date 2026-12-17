//! Helpers shared by GPU tests (not part of the engine's API; frozen after stage 0).

use crate::{
    BackendPreference, EnvUniforms, FrameScene, GpuContext, RenderConfig, Renderer, ShadingModel,
    create_headless_context, physical_mode_support, readback,
};
use manifold_core::view::{ExposureMode, PostEffectsState};

/// Environment variable that turns every "no usable GPU" skip into a failure: with
/// `MANIFOLD_REQUIRE_GPU=1` a GPU test that cannot get an adapter or a device fails with the reason
/// instead of passing without running. Set it on a machine that has a GPU, so an adapter that drops
/// (for example after a driver fault) cannot make the rest of a run pass silently. Without it
/// (CI runners have no GPU) such tests skip, as before.
pub const REQUIRE_GPU_ENV: &str = "MANIFOLD_REQUIRE_GPU";

/// `true` when `value` (the content of [`REQUIRE_GPU_ENV`]) asks for GPU tests to fail rather than
/// skip: exactly `1`, ignoring surrounding white space.
pub fn require_gpu_from_value(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// [`require_gpu_from_value`] on the process environment.
pub fn require_gpu() -> bool {
    require_gpu_from_value(std::env::var(REQUIRE_GPU_ENV).ok().as_deref())
}

/// What a GPU test does when it cannot get a GPU: `Ok(())` to skip, `Err(message)` to fail with
/// `message`. `require_gpu` is the content of [`REQUIRE_GPU_ENV`]. A pure function, so the decision
/// is testable without a GPU.
pub fn gpu_unavailable_decision(name: &str, error: &str, require_gpu: Option<&str>) -> Result<(), String> {
    if require_gpu_from_value(require_gpu) {
        Err(format!("{name}: no usable GPU and {REQUIRE_GPU_ENV}=1 forbids skipping: {error}"))
    } else {
        Ok(())
    }
}

/// Call when a GPU test finds no usable GPU (no adapter, a software-only machine, a device request
/// that failed): prints `"skipping {name}: {error}"` to stderr and returns so the test can
/// `return`, or panics with the reason when [`REQUIRE_GPU_ENV`] is `1`.
pub fn gpu_unavailable(name: &str, error: &dyn std::fmt::Display) {
    let error = error.to_string();
    if let Err(message) = gpu_unavailable_decision(name, &error, std::env::var(REQUIRE_GPU_ENV).ok().as_deref()) {
        panic!("{message}");
    }
    eprintln!("skipping {name}: {error}");
}

/// Call when the GPU works but lacks something the test needs (a timestamp-query feature, a
/// texture-array layer count, a downlevel capability): prints `"skipping {name}: {reason}"` to
/// stderr so the log shows the test did not run, and returns. Unlike [`gpu_unavailable`] this
/// never fails: a missing capability is a property of the device, not a lost one.
pub fn skip_unsupported(name: &str, reason: &str) {
    eprintln!("skipping {name}: {reason}");
}

/// The text a `manifold` subcommand prints when [`create_headless_context`] fails (the CLI
/// reports the error unchanged): the adapter request failed or only a software adapter exists
/// (`"no usable GPU adapter for backend ..."`), or the device request failed (`"failed to request
/// GPU device ..."`). Any other stderr, a `wgpu error:` panic or a shader compile error included,
/// is not a missing GPU.
pub const NO_GPU_MESSAGES: [&str; 2] = ["no usable GPU adapter for backend", "failed to request GPU device"];

/// `true` when `stderr` of a failed `manifold` run says there is no usable GPU
/// ([`NO_GPU_MESSAGES`]).
pub fn cli_stderr_means_no_gpu(stderr: &str) -> bool {
    NO_GPU_MESSAGES.iter().any(|m| stderr.contains(m))
}

/// `true` when `stderr` of a failed `manifold` run says the adapter cannot run physical shading
/// (the downlevel capability `FRAGMENT_WRITABLE_STORAGE` is missing).
pub fn cli_stderr_means_no_physical(stderr: &str) -> bool {
    stderr.contains("FRAGMENT_WRITABLE_STORAGE")
}

/// For a failed `manifold` run in a test: returns `true` (after printing `skipping ...`) when the
/// failure is a missing GPU or missing physical-shading support, so the test should clean up and
/// return; returns `false` for any other failure, which the test must report. With
/// [`REQUIRE_GPU_ENV`]=1 a missing GPU panics instead of returning `true`.
pub fn cli_failure_is_skip(name: &str, stderr: &str) -> bool {
    if cli_stderr_means_no_gpu(stderr) {
        gpu_unavailable(name, &stderr);
        return true;
    }
    if cli_stderr_means_no_physical(stderr) {
        skip_unsupported(name, stderr);
        return true;
    }
    false
}

/// [`create_headless_context`] with [`BackendPreference::Auto`]; on error prints
/// `"skipping {name}: {error}"` to stderr and returns `None`, or panics when
/// [`REQUIRE_GPU_ENV`] is `1`.
pub fn gpu_context_or_skip(name: &str) -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => Some(ctx),
        Err(error) => {
            gpu_unavailable(name, &error);
            None
        }
    }
}

/// [`gpu_context_or_skip`], then [`physical_mode_support`]; on error prints
/// `"skipping {name}: {err}"` to stderr and returns `None` (physical shading missing on a working
/// GPU is a device property and does not fail under [`REQUIRE_GPU_ENV`]).
pub fn physical_context_or_skip(name: &str) -> Option<GpuContext> {
    let ctx = gpu_context_or_skip(name)?;
    if let Err(err) = physical_mode_support(&ctx.adapter) {
        skip_unsupported(name, &err);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_gpu_is_on_only_for_exactly_one() {
        assert!(!require_gpu_from_value(None));
        assert!(!require_gpu_from_value(Some("")));
        assert!(!require_gpu_from_value(Some("0")));
        assert!(!require_gpu_from_value(Some("true")));
        assert!(!require_gpu_from_value(Some("11")));
        assert!(require_gpu_from_value(Some("1")));
        assert!(require_gpu_from_value(Some(" 1 ")));
    }

    #[test]
    fn a_missing_gpu_skips_unless_the_variable_is_one() {
        let error = "no usable GPU adapter for backend Auto: no GPU adapter found: NotFound";
        assert_eq!(gpu_unavailable_decision("t", error, None), Ok(()));
        assert_eq!(gpu_unavailable_decision("t", error, Some("0")), Ok(()));
        let Err(message) = gpu_unavailable_decision("my_test", error, Some("1")) else {
            panic!("MANIFOLD_REQUIRE_GPU=1 must turn the skip into a failure");
        };
        assert!(
            message.contains("my_test") && message.contains(error) && message.contains(REQUIRE_GPU_ENV),
            "{message}"
        );
    }

    #[test]
    fn the_cli_no_gpu_match_is_exact() {
        // What `create_headless_context` returns, as the CLI prints it.
        assert!(cli_stderr_means_no_gpu("ERROR: no usable GPU adapter for backend Auto: no GPU adapter found: x"));
        assert!(cli_stderr_means_no_gpu("ERROR: failed to request GPU device 'NVIDIA': device lost"));
        // Failures that merely mention the GPU are real failures.
        assert!(!cli_stderr_means_no_gpu("wgpu error: Validation Error\n  Caused by: gpu pipeline"));
        assert!(!cli_stderr_means_no_gpu(
            "error X3511: unable to unroll loop, loop does not appear to terminate (gpu)"
        ));
        assert!(!cli_stderr_means_no_gpu("the adapter lost the device during rendering"));
        assert!(!cli_stderr_means_no_gpu("look-hashes failed: software shading mismatch"));
        assert!(cli_stderr_means_no_physical(
            "physical shading needs the downlevel capability FRAGMENT_WRITABLE_STORAGE"
        ));
        assert!(!cli_stderr_means_no_physical("no usable GPU adapter for backend Auto"));
    }

    #[test]
    fn the_cli_match_follows_the_messages_in_device_rs() {
        let source = include_str!("device.rs");
        for message in NO_GPU_MESSAGES {
            assert!(source.contains(message), "device.rs no longer says '{message}': update NO_GPU_MESSAGES");
        }
    }

    #[test]
    fn other_cli_failures_are_not_skips() {
        assert!(!cli_failure_is_skip("t", "wgpu error: Validation Error"));
        assert!(cli_failure_is_skip("t", "physical shading needs FRAGMENT_WRITABLE_STORAGE"));
    }
}
