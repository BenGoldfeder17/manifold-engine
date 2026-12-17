//! The traced-resolution cap (issue 72): `cap_render_size` limits the height and keeps the
//! aspect, `RenderConfig::max_render_height` caps what the renderer traces before TSR upscales
//! it to the output, and the cap does not act on the debug views or the `Bilinear` upscaler
//! (they render at the output size). The GPU test skips without a hardware GPU.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, QualityPreset, RenderConfig, Renderer, UpscaleMode,
    cap_render_size, create_headless_context,
};

#[test]
fn cap_keeps_the_aspect() {
    assert_eq!(cap_render_size((2560, 1440), 1080), (1920, 1080));
    assert_eq!(cap_render_size((3840, 2160), 720), (1280, 720));
    assert_eq!(cap_render_size((853, 480), 360), (640, 360));
    assert_eq!(cap_render_size((320, 180), 90), (160, 90));
}

#[test]
fn zero_or_a_higher_cap_leaves_the_size_alone() {
    assert_eq!(cap_render_size((2560, 1440), 0), (2560, 1440));
    assert_eq!(cap_render_size((2560, 1440), 1440), (2560, 1440));
    assert_eq!(cap_render_size((2560, 1440), 5000), (2560, 1440));
    assert_eq!(cap_render_size((1, 1), 0), (1, 1));
}

#[test]
fn cap_is_never_larger_than_the_input_and_never_zero() {
    let sizes = [
        (1, 1),
        (1, 4000),
        (4000, 1),
        (7, 3),
        (853, 480),
        (1920, 1080),
        (3840, 2160),
        (2560, 1080),
    ];
    for size in sizes {
        for cap in [0, 1, 2, 3, 90, 359, 360, 720, 1079, 1080, 4321, u32::MAX] {
            let (w, h) = cap_render_size(size, cap);
            assert!(w >= 1 && h >= 1, "{size:?} cap {cap} -> {w}x{h}");
            assert!(w <= size.0 && h <= size.1, "{size:?} cap {cap} -> {w}x{h} grew");
            if cap > 0 {
                assert!(h <= cap, "{size:?} cap {cap} -> {w}x{h} over the cap");
            }
        }
    }
    // Sizes of 0 count as 1.
    assert_eq!(cap_render_size((0, 0), 0), (1, 1));
    assert_eq!(cap_render_size((0, 0), 10), (1, 1));
}

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Render one frame with `cfg` and return the renderer's traced size before and after it.
fn traced(ctx: &GpuContext, w: &World, cfg: RenderConfig) -> ((u32, u32), (u32, u32), bool) {
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(w, &LightBake::flat(w.len(), 0.5)));
    let before = r.render_size();
    let scene = FrameScene { world: Some(w), sky: w.meta.sky, reset_history: true, ..FrameScene::default() };
    let (rgba, ow, oh) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    assert_eq!((ow, oh), cfg.output_size, "the output keeps the window's size");
    assert_eq!(rgba.len(), (ow * oh * 4) as usize);
    (before, r.render_size(), r.render_cap_applies())
}

#[test]
fn renderer_traces_at_most_the_capped_height() {
    let Some(ctx) = gpu() else { return };
    let w = world();
    let base = RenderConfig {
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (320, 180),
        ..RenderConfig::default()
    };

    // No cap: the preset's size (native here).
    let (before, after, applies) = traced(&ctx, &w, base);
    assert!(applies);
    assert_eq!(before, (320, 180), "before the first frame: the size the frame will use");
    assert_eq!(after, (320, 180));

    // Capped: the traced height is the cap, the width keeps the aspect, the output is unchanged.
    let capped = RenderConfig { max_render_height: 90, ..base };
    let (before, after, applies) = traced(&ctx, &w, capped);
    assert!(applies);
    assert_eq!(before, (160, 90));
    assert_eq!(after, (160, 90));

    // A cap above the preset's height changes nothing.
    let loose = RenderConfig { max_render_height: 1000, ..base };
    assert_eq!(traced(&ctx, &w, loose).1, (320, 180));

    // Debug views and `Bilinear` render at the output size: the cap does not apply.
    let debug = RenderConfig { debug_view: DebugView::Normal, ..capped };
    let (_, after, applies) = traced(&ctx, &w, debug);
    assert!(!applies);
    assert_eq!(after, (320, 180));
    let bilinear = RenderConfig { upscale_mode: UpscaleMode::Bilinear, ..capped };
    let (_, after, applies) = traced(&ctx, &w, bilinear);
    assert!(!applies);
    assert_eq!(after, (320, 180));
}
