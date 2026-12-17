//! Issue 67: a `UiController`'s overlay revisions and dirty rectangles, passed to a `Renderer` the
//! way the window does (`FrameScene::hud_overlay_revision`, `FrameScene::hud_overlay_dirty`), give
//! the same frames as uploading the whole overlay every frame: through fast changes, slow changes,
//! the pause menu, a resize, a frame without the overlay and unchanged frames. Skips when no
//! hardware GPU is available.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_render::{BackendPreference, FrameScene, RenderConfig, Renderer, UpscaleMode, create_headless_context};
use manifold_ui::{UiAnchor, UiController, UiCustomElement, UiMinimapCell, UiMinimapSnapshot, UiRenderContext};

/// Frame `i`'s context: heading, health, FPS, hitmarker, radar and a custom label change every
/// frame (partial redraws); a message is shown for frames 6-8 (full redraws when it appears and
/// goes).
fn ctx(i: usize) -> UiRenderContext {
    let f = i as f32;
    UiRenderContext {
        title: "CONTRACT".into(),
        player_yaw: f * 0.4,
        health: 100.0 - 3.0 * f,
        fps: 30.0 + f,
        hitmarker_alpha: if i.is_multiple_of(2) { 1.0 } else { 0.0 },
        minimap: Some(UiMinimapSnapshot {
            cells: vec![UiMinimapCell { dx: f * 0.1, dy: 0.0, is_exit: false, is_open_sky: false }],
            dots: vec![],
            player_yaw: f * 0.4,
            mirrored: false,
        }),
        message: if (6..9).contains(&i) { Some("SLOW CHANGE".into()) } else { None },
        custom: vec![UiCustomElement::Label {
            anchor: UiAnchor::Center,
            offset: [f * 3.0, 0.0],
            text: format!("T {i}"),
            color: [255, 255, 0],
            scale: 1.0,
        }],
        ..UiRenderContext::default()
    }
}

#[test]
fn partial_upload_matches_full_upload() {
    let gpu = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 2);
    let world = b.finish(LevelMeta { spawn: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    let make_renderer = |size: (u32, u32)| {
        let cfg = RenderConfig { upscale_mode: UpscaleMode::Bilinear, output_size: size, ..RenderConfig::default() };
        let mut r = Renderer::new(&gpu.device, &gpu.queue, &gpu.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&gpu.device, &gpu.queue, &cells);
        r
    };
    let mut size = (320u32, 240u32);
    // `partial` gets the revision and rectangles as the window passes them; `full` gets the same
    // overlay with no revision, so it uploads all of it every frame.
    let mut partial = make_renderer(size);
    let mut full = make_renderer(size);
    let camera = Camera { cell: room.at(1, 1), pos: [0.5, 0.5, EYE], ..Camera::default() };
    let mut ui = UiController::new();
    const FRAMES: usize = 26;
    for i in 0..FRAMES {
        if i == 12 {
            ui.open_pause();
        }
        if i == 15 {
            ui.close_menu();
        }
        if i == 18 {
            size = (400, 300);
            partial.config.output_size = size;
            full.config.output_size = size;
        }
        // Frame 21 shows no overlay (the window does that with a debug view on), so the renderers
        // draw their built-in fallback HUD. Frames 21 and 22 repeat frame 20's context: the
        // overlay's revision does not change, yet frame 22 must upload it again. Frames 24 and 25
        // repeat frame 23's context: no new revision, nothing to upload.
        let show_ui = i != 21;
        let c = ctx(match i {
            21 | 22 => 20,
            24 | 25 => 23,
            _ => i,
        });
        let _ = ui.render_rgba_cached(&c, size.0, size.1);
        let overlay = ui.cached_overlay().expect("overlay after render_rgba_cached").to_vec();
        let base =
            FrameScene { world: Some(&world), camera, fog_density: 0.0, reset_history: true, ..FrameScene::default() };
        let scene_partial = if show_ui {
            FrameScene {
                hud_overlay_rgba: Some(&overlay),
                hud_overlay_revision: Some(ui.overlay_revision()),
                hud_overlay_dirty: ui.overlay_dirty_rects(),
                ..base
            }
        } else {
            base
        };
        let image_partial = partial.render_to_rgba8(&gpu.device, &gpu.queue, &scene_partial).0;
        let base =
            FrameScene { world: Some(&world), camera, fog_density: 0.0, reset_history: true, ..FrameScene::default() };
        let scene_full = if show_ui { FrameScene { hud_overlay_rgba: Some(&overlay), ..base } } else { base };
        let image_full = full.render_to_rgba8(&gpu.device, &gpu.queue, &scene_full).0;
        assert_eq!(image_partial.len(), image_full.len(), "frame {i}: image sizes differ");
        let n = image_partial.chunks(4).zip(image_full.chunks(4)).filter(|(p, q)| p != q).count();
        assert_eq!(n, 0, "frame {i}: {n} pixels differ between partial and full upload");
    }
    let (full_uploads, partial_uploads, skipped) = partial.hud_overlay_uploads();
    eprintln!("uploads: full {full_uploads}, partial {partial_uploads}, skipped {skipped}");
    assert_eq!(full_uploads + partial_uploads + skipped, FRAMES as u64);
    assert_eq!(skipped, 2, "the two repeated frames upload nothing");
    assert!(partial_uploads >= 10, "fast changes upload only their rectangles ({partial_uploads} partial)");
    assert_eq!(full.hud_overlay_uploads(), (FRAMES as u64, 0, 0), "no revision: every frame is a full upload");
}
