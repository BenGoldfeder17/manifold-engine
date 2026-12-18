//! Issue #121: past the world's edge of an open-sky area a raised camera sees the physical sky's
//! flat ground below the horizon. A game can now paint distant scenery there: the session's
//! horizon backdrop (`GameSession::set_backdrop`) reaches the renderer of a `run_game` /
//! scripted-shot view, and setting or clearing it while the game runs takes effect.
//! Needs a hardware GPU with physical shading; skips otherwise.

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::{AssetRegistry, load_rgba_256};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, ExposureMode, PostProfile};
use manifold_core::world::{Backdrop, LevelMeta, Pose, SkySettings};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{ShadingModel, UpscaleMode, create_headless_context, physical_mode_support};

/// A game with a fixed raised camera that sets the session's backdrop to `plan[tick]` on the
/// ticks the plan names.
struct BackdropGame {
    session: GameSession,
    camera: Camera,
    tick: u32,
    plan: Vec<(u32, Option<Backdrop>)>,
}

impl ManifoldGame for BackdropGame {
    fn title(&self) -> &str {
        "backdrop"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        for (at, backdrop) in &self.plan {
            if *at == self.tick {
                self.session.set_backdrop(backdrop.clone());
            }
        }
        self.session.set_camera_override(0, Some(self.camera));
        self.tick += 1;
    }
}

/// A 12 x 12 open-sky field, open at the world's edge, and a camera 6 cells up at its centre
/// looking east and 10 degrees down: every ray leaves through the edge, most below the horizon.
fn game(plan: Vec<(u32, Option<Backdrop>)>) -> BackdropGame {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(12, 12, 0.0, 10.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    assert_eq!(b.open_boundary(&p), 144);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(p.at(1, 1), 0.5, 0.5, 0.0),
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: p.at(6, 6),
        pos: [0.5, 0.5, 6.0],
        yaw: 0.0,
        pitch: -10.0_f32.to_radians(),
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let mut session = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    // A fixed sunlit exposure: physical frames otherwise use auto exposure (issue 118), which
    // would still carry the darker backdrop's exposure a few frames after it is cleared, so the
    // cleared shot could not be compared with the plain one.
    session.post.exposure_mode = ExposureMode::Manual { ev100: 15.0 };
    BackdropGame { session, camera, tick: 0, plan }
}

/// Green hills from 0.3 rad below the horizon to 0.1 rad above it, all the way round.
fn hills() -> Backdrop {
    Backdrop::new(8, 4, [30, 200, 30, 255].repeat(32), -0.3, 0.1).unwrap().with_intensity(3000.0)
}

/// Mean colour of the 17x17 patch at the centre of a 256x256 image: 10 degrees below the horizon.
fn centre(rgba: &[u8]) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for y in 120..137 {
        for x in 120..137 {
            for k in 0..3 {
                sum[k] += rgba[(y * 256 + x) * 4 + k] as f32;
            }
        }
    }
    sum.map(|s| s / 289.0)
}

fn green(c: [f32; 3]) -> bool {
    c[1] > 1.3 * c[0] && c[1] > 1.3 * c[2] && c[1] > 40.0
}

#[test]
fn session_backdrop_is_drawn_past_the_worlds_edge() {
    let _gpu = crate::gpu_lock();
    let mut opts = AppOptions { initial_size: (320, 180), ..AppOptions::default() };
    match create_headless_context(opts.backend) {
        Ok(ctx) => {
            if let Err(e) = physical_mode_support(&ctx.adapter) {
                manifold_render::test_support::skip_unsupported("GPU test", &e);
                return;
            }
        }
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    }
    opts.render_config.upscale_mode = UpscaleMode::Bilinear;
    opts.render_config.shading = ShadingModel::Physical;
    let dir = std::env::temp_dir().join(format!("manifold-issue-121-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shoot = |plan: Vec<(u32, Option<Backdrop>)>, name: &str| -> [f32; 3] {
        let path = dir.join(name);
        let mut g = game(plan);
        run_scripted_shot(&mut g, &opts, 10, |_, _| PlayerInput::default(), &path).expect("scripted shot");
        centre(&load_rgba_256(&path).expect("read shot"))
    };

    // No backdrop: the sky model's flat grey ground below the horizon.
    let plain = shoot(Vec::new(), "plain.png");
    // Set before the first frame.
    let hills_shot = shoot(vec![(0, Some(hills()))], "hills.png");
    // Set while running, and cleared again while running.
    let late = shoot(vec![(4, Some(hills()))], "late.png");
    let cleared = shoot(vec![(0, Some(hills())), (4, None)], "cleared.png");
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("below the horizon: plain {plain:?}, backdrop {hills_shot:?}, set late {late:?}, cleared {cleared:?}");

    assert!(!green(plain), "without a backdrop the ground past the edge should not be green: {plain:?}");
    assert!(green(hills_shot), "the session's backdrop is not drawn: {hills_shot:?} (plain {plain:?})");
    assert!(green(late), "a backdrop set while running is not drawn: {late:?}");
    assert!(
        (0..3).all(|k| (cleared[k] - plain[k]).abs() < 10.0),
        "clearing the backdrop did not restore the plain sky: {cleared:?} vs {plain:?}"
    );
}
