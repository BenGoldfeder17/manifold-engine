//! Issue 67: the renderer uploads a UI overlay only when its revision changed, and only the
//! changed rectangles when it holds the revision before (`FrameScene::hud_overlay_revision`,
//! `FrameScene::hud_overlay_dirty`). Skips when no hardware GPU is available.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, FrameScene, GpuContext, RenderConfig, Renderer, UpscaleMode, create_headless_context,
};

const W: u32 = 64;
const H: u32 = 48;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

struct Rig {
    gpu: GpuContext,
    renderer: Renderer,
    world: World,
    camera: Camera,
}

fn rig() -> Option<Rig> {
    let gpu = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return None;
        }
    };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 2);
    let meta = LevelMeta {
        spawn: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    };
    let world = b.finish(meta);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    let cfg = RenderConfig {
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue, &gpu.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    renderer.upload_cells(&gpu.device, &gpu.queue, &cells);
    let camera = Camera {
        cell: room.at(1, 1),
        pos: [0.5, 0.5, EYE],
        ..Camera::default()
    };
    Some(Rig { gpu, renderer, world, camera })
}

impl Rig {
    fn frame(&mut self, overlay: &[u8], revision: Option<u64>, dirty: Option<&[[u32; 4]]>) -> Vec<u8> {
        let scene = FrameScene {
            world: Some(&self.world),
            camera: self.camera,
            fog_density: 0.0,
            reset_history: true,
            hud_overlay_rgba: Some(overlay),
            hud_overlay_revision: revision,
            hud_overlay_dirty: dirty,
            ..FrameScene::default()
        };
        self.renderer.render_to_rgba8(&self.gpu.device, &self.gpu.queue, &scene).0
    }
}

fn filled(col: [u8; 4]) -> Vec<u8> {
    col.repeat((W * H) as usize)
}

fn paint(buf: &mut [u8], [x, y, w, h]: [u32; 4], col: [u8; 4]) {
    for py in y..(y + h).min(H) {
        for px in x..(x + w).min(W) {
            let k = ((py * W + px) * 4) as usize;
            buf[k..k + 4].copy_from_slice(&col);
        }
    }
}

/// The opaque overlay replaces the scene, so the presented pixel is the overlay's colour.
fn assert_px(img: &[u8], x: u32, y: u32, want: [u8; 4], what: &str) {
    let k = ((y * W + x) * 4) as usize;
    let got = &img[k..k + 3];
    let close = got.iter().zip(&want).all(|(a, b)| a.abs_diff(*b) <= 2);
    assert!(close, "{what}: pixel ({x}, {y}) is {got:?}, expected {:?}", &want[..3]);
}

#[test]
fn overlay_upload_is_skipped_or_partial() {
    let Some(mut rig) = rig() else { return };
    let red = filled(RED);
    let img = rig.frame(&red, Some(1), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (1, 0, 0));
    assert_px(&img, 40, 30, RED, "first upload");

    // Same revision: nothing is uploaded, even though the buffer now says otherwise.
    let blue = filled(BLUE);
    let img = rig.frame(&blue, Some(1), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (1, 0, 1));
    assert_px(&img, 40, 30, RED, "skipped upload keeps the texture");

    // Next revision with one changed rectangle: only that rectangle is uploaded, so the blue
    // outside it never reaches the texture.
    let rect = [8, 8, 16, 12];
    let mut next = filled(BLUE);
    paint(&mut next, rect, GREEN);
    let img = rig.frame(&next, Some(2), Some(&[rect]));
    assert_eq!(rig.renderer.hud_overlay_uploads(), (1, 1, 1));
    assert_px(&img, 16, 14, GREEN, "inside the rectangle");
    assert_px(&img, 40, 30, RED, "outside the rectangle");

    // A revision that skips one, or no revision at all, is a full upload.
    let img = rig.frame(&blue, Some(4), Some(&[rect]));
    assert_eq!(rig.renderer.hud_overlay_uploads(), (2, 1, 1));
    assert_px(&img, 40, 30, BLUE, "revision gap");
    let img = rig.frame(&red, None, None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (3, 1, 1));
    assert_px(&img, 16, 14, RED, "no revision");
    // After an overlay without a revision, the same revision number cannot be trusted.
    let img = rig.frame(&blue, Some(4), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (4, 1, 1));
    assert_px(&img, 16, 14, BLUE, "revision after a frame without one");
}

#[test]
fn bad_rect_or_length_falls_back_without_panic() {
    let Some(mut rig) = rig() else { return };
    let red = filled(RED);
    let _ = rig.frame(&red, Some(1), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (1, 0, 0));

    // A rectangle reaching past the target is clamped; one wholly outside or empty uploads
    // nothing and does not panic.
    let rect = [W - 8, H - 6, 100, 100];
    let mut next = red.clone();
    paint(&mut next, rect, GREEN);
    let bad = [[u32::MAX, 3, 10, 10], [5, 5, 0, 4], [W, H, 1, 1], rect];
    let img = rig.frame(&next, Some(2), Some(&bad));
    assert_eq!(rig.renderer.hud_overlay_uploads(), (1, 1, 0));
    assert_px(&img, W - 4, H - 3, GREEN, "clamped rectangle");
    assert_px(&img, 10, 10, RED, "outside");

    // An overlay of the wrong length takes the built-in path (no HUD state: cleared), which
    // forgets the revision, so the right overlay with the same revision is uploaded in full.
    let short = vec![255u8; red.len() - 4];
    let _ = rig.frame(&short, Some(3), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (2, 1, 0));
    let blue = filled(BLUE);
    let img = rig.frame(&blue, Some(3), None);
    assert_eq!(rig.renderer.hud_overlay_uploads(), (3, 1, 0));
    assert_px(&img, 10, 10, BLUE, "full upload after the fallback");
}
