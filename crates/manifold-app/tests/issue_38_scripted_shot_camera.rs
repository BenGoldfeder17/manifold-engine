//! A game's own camera (issue #38) is what the headless shot draws: the game sets a camera in
//! `on_tick` that looks at a white wall behind the player, who faces a black one.
//! Needs a hardware GPU; skips when there is none.

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::{AssetRegistry, load_rgba_256};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{DebugView, UpscaleMode, create_headless_context};

/// A game that hands the session its camera every tick (`None`: the player's eye).
struct CameraGame {
    session: GameSession,
    camera: Option<Camera>,
}

impl ManifoldGame for CameraGame {
    fn title(&self) -> &str {
        "game camera"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        self.session.set_camera_override(0, self.camera);
    }
}

/// A 6 x 3 room with black marble walls, except the west end (column 0), which is white. The
/// player stands in column 4 facing east; returns the session and the cell in column 3 of the
/// middle row.
fn session() -> (GameSession, u32) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 3, 0.0, 1.4, mat::CONCRETE, mat::MARBLE_BLACK, mat::CEIL_TILE, false, 1);
    for y in 0..3 {
        b.cell_mut(r.at(0, y)).wall_mat = mat::MARBLE_WHITE;
    }
    let world =
        b.finish(LevelMeta { spawn: Pose::new(r.at(4, 1), 0.5, 0.5, 0.0), fog_density: 0.0, ..LevelMeta::default() });
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), r.at(3, 1))
}

/// Mean colour of the 9x9 patch centred on `(x, y)` of a 256x256 image.
fn patch(rgba: &[u8], x: usize, y: usize) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for py in y - 4..=y + 4 {
        for px in x - 4..=x + 4 {
            let i = (py * 256 + px) * 4;
            for k in 0..3 {
                sum[k] += rgba[i + k] as f32;
            }
        }
    }
    sum.map(|s| s / 81.0)
}

fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

#[test]
fn scripted_shot_uses_the_game_camera() {
    let mut opts = AppOptions { initial_size: (320, 180), ..AppOptions::default() };
    if let Err(e) = create_headless_context(opts.backend) {
        manifold_render::test_support::gpu_unavailable("GPU test", &e);
        return;
    }
    opts.render_config.upscale_mode = UpscaleMode::Bilinear;
    opts.render_config.debug_view = DebugView::Albedo;
    let dir = std::env::temp_dir().join(format!("manifold-issue-38-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Shoot 3 frames of `game` (standing still) and read the patch right of the centre.
    let shoot = |game: &mut CameraGame, name: &str| -> [f32; 3] {
        let path = dir.join(name);
        run_scripted_shot(game, &opts, 3, |_, _| PlayerInput::default(), &path).expect("scripted shot");
        let rgba = load_rgba_256(&path).expect("read shot");
        patch(&rgba, 256 * 5 / 8, 128)
    };

    // The player's eye: the black east wall.
    let (s, mid) = session();
    let mut eye_game = CameraGame { session: s, camera: None };
    let eye = shoot(&mut eye_game, "eye.png");

    // The white west wall as the player's eye sees it from column 3, facing west: the colour a
    // camera there must show.
    let (mut s, _) = session();
    s.player.pose = Pose::new(mid, 0.5, 0.5, std::f32::consts::PI);
    let wanted_camera = s.player.camera(&s.world);
    let mut wall_game = CameraGame { session: s, camera: None };
    let wall = shoot(&mut wall_game, "wall.png");
    assert!(luma(wall) > luma(eye) + 60.0, "white wall {wall:?} vs black wall {eye:?}: the test scene is wrong");

    // The game's camera at that spot, with the player still in column 4 facing east.
    let (s, _) = session();
    let mut game = CameraGame { session: s, camera: Some(wanted_camera) };
    let shot = shoot(&mut game, "game_camera.png");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(game.session.player.pose.yaw, 0.0, "the player itself did not turn");
    assert!(
        (0..3).all(|k| (shot[k] - wall[k]).abs() < 12.0),
        "game camera shows {shot:?}; the wall it looks at is {wall:?} (the player's eye shows {eye:?})"
    );
}
