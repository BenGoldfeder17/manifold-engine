//! GPU check that presenting into a hardware sRGB target gives the same pixels as the
//! manual sRGB encode used for `Rgba8Unorm` targets. Skips when no hardware GPU is available.

use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_core::builder::WorldBuilder;
use manifold_render::{
    BackendPreference, FrameScene, RenderConfig, Renderer, UpscaleMode, create_headless_context,
};

fn render(format: wgpu::TextureFormat) -> Option<Vec<u8>> {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return None;
        }
    };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(4, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 2);
    let meta = LevelMeta {
        spawn: Pose::new(room.at(0, 1), 0.3, 0.5, 0.0),
        ..LevelMeta::default()
    };
    let world = b.finish(meta);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));

    let cfg = RenderConfig {
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (160, 90),
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, format, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    let camera = Camera {
        cell: room.at(0, 1),
        pos: [0.3, 0.5, EYE],
        yaw: 0.2,
        pitch: -0.15,
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    Some(r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0)
}

#[test]
fn srgb_surface_matches_manual_srgb_encode() {
    let Some(unorm) = render(wgpu::TextureFormat::Rgba8Unorm) else {
        return;
    };
    let Some(srgb) = render(wgpu::TextureFormat::Rgba8UnormSrgb) else {
        return;
    };
    assert_eq!(unorm.len(), srgb.len());
    let mut max_diff = 0u8;
    for (a, b) in unorm.iter().zip(&srgb) {
        max_diff = max_diff.max(a.abs_diff(*b));
    }
    // Only 8-bit rounding may differ between the two paths.
    assert!(max_diff <= 2, "sRGB surface differs from manual encode by up to {max_diff}/255");
}
