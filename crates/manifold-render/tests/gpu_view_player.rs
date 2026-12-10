//! GPU check of `FrameScene::view_player` (split-screen, issue 23): a player's body sprite right
//! in front of that player's own camera is skipped in its own view and drawn in everyone else's.
//! Skips when no hardware GPU is available.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, SpriteInst, sprite_kind};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 96;
const H: u32 = 64;

/// A player body sprite owned by `owner`, standing on the floor at `x` in `cell`, with the
/// small near-skip distance bodies get in a split-screen session (so only the owner rule can
/// hide it).
fn body_sprite(cell: u32, x: f32, owner: u8) -> SpriteInst {
    SpriteInst {
        cell,
        pos: [x, 0.5, 0.0],
        half_width: 0.20,
        height: 0.90,
        kind: sprite_kind::PLAYER_BODY,
        frame: 0,
        owner,
        yaw: 0.0,
        glow: 0.0,
        alpha: 1.0,
        near_skip: 0.05,
        ..SpriteInst::default()
    }
}

fn scene<'a>(world: &'a World, camera: Camera, sprites: &'a [SpriteInst], view_player: u8) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        sprites,
        fog_density: 0.0,
        reset_history: true,
        view_player,
        ..FrameScene::default()
    }
}

/// Render the room as seen by `view_player`, with or without player 1's body in front of the
/// camera, as a distance debug image. `None` without a GPU.
fn render(with_body: bool, view_player: u8) -> Option<Vec<u8>> {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return None;
        }
    };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 1, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 2);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(room.at(0, 0), 0.3, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.35));
    let cfg = RenderConfig {
        upscale_mode: UpscaleMode::Bilinear,
        debug_view: DebugView::Distance,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    // Player 1's eye; its own body stands 0.3 cells ahead (inside the near-skip distance).
    let camera = Camera {
        cell: room.at(0, 0),
        pos: [0.3, 0.5, EYE * 0.6],
        yaw: 0.0,
        pitch: -0.1,
        ..Camera::default()
    };
    let sprites = if with_body { vec![body_sprite(room.at(0, 0), 0.6, 1)] } else { Vec::new() };
    let s = scene(&world, camera, &sprites, view_player);
    Some(r.render_to_rgba8(&ctx.device, &ctx.queue, &s).0)
}

/// Share of pixels in the middle third of the image that differ by more than 8 in any channel.
fn centre_changed(a: &[u8], b: &[u8]) -> f32 {
    let (mut changed, mut total) = (0, 0);
    for y in H / 3..2 * H / 3 {
        for x in W / 3..2 * W / 3 {
            let i = ((y * W + x) * 4) as usize;
            total += 1;
            if (0..3).any(|c| a[i + c].abs_diff(b[i + c]) > 8) {
                changed += 1;
            }
        }
    }
    changed as f32 / total as f32
}

#[test]
fn a_players_own_body_is_skipped_in_its_view_and_drawn_in_the_others() {
    let Some(empty) = render(false, 1) else { return };
    let Some(own_view) = render(true, 1) else { return };
    let Some(other_view) = render(true, 0) else { return };
    let own = centre_changed(&own_view, &empty);
    let other = centre_changed(&other_view, &empty);
    eprintln!("centre changed: own view {own}, other view {other}");
    assert_eq!(own, 0.0, "player 1's body must be skipped in view 1 ({own} of the centre changed)");
    assert!(other > 0.3, "player 1's body must be drawn in view 0 (only {other} of the centre changed)");
}
