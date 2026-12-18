//! Issue 119: a game can ask which shading model is in use before its first step
//! (`GameSession::shading`, `FrameStats::shading`), and the value follows the session through
//! level changes.

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{FrameStats, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{RenderConfig, ShadingModel, create_headless_context, physical_mode_support};

fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Records the shading model it is told about at every hook, and swaps its world on frame 2.
struct Probe {
    session: GameSession,
    frame: u32,
    in_before_step: Vec<ShadingModel>,
    in_adjust: Vec<(ShadingModel, ShadingModel)>,
}

impl Probe {
    fn new() -> Self {
        let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        Self { session, frame: 0, in_before_step: Vec::new(), in_adjust: Vec::new() }
    }
}

impl ManifoldGame for Probe {
    fn title(&self) -> &str {
        "issue 119"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step(&mut self, _input: &mut PlayerInput, _dt: f32) {
        self.in_before_step.push(self.session.shading);
        if self.frame == 2 {
            self.session.replace_world(world(), PostProfile::CleanModern);
        }
        self.frame += 1;
    }
    fn adjust_render_config(&mut self, config: &mut RenderConfig, stats: &FrameStats) {
        self.in_adjust.push((config.shading, stats.shading));
    }
}

fn shot(game: &mut Probe, opts: &AppOptions, name: &str) {
    let dir = std::env::temp_dir().join(format!("manifold-issue119-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    run_scripted_shot(game, opts, 5, |_, _| PlayerInput::default(), &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn a_new_session_is_stylised_and_replace_world_keeps_what_was_set() {
    let _gpu = crate::gpu_lock();
    let mut s = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert_eq!(s.shading, ShadingModel::Stylised);
    assert!(s.physical_post_defaults);
    assert_eq!(FrameStats::default().shading, ShadingModel::Stylised);
    s.shading = ShadingModel::Physical;
    s.physical_post_defaults = false;
    s.replace_world(world(), PostProfile::HighContrastSciFi);
    assert_eq!(s.shading, ShadingModel::Physical);
    assert!(!s.physical_post_defaults);
}

#[test]
fn the_game_knows_the_active_model_from_its_first_step() {
    let _gpu = crate::gpu_lock();
    let stylised = AppOptions::from_args(&args(&["--size", "160x90"]));
    let ctx = match create_headless_context(stylised.backend) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let physical_ok = physical_mode_support(&ctx.adapter).is_ok();
    drop(ctx);

    let mut g = Probe::new();
    shot(&mut g, &stylised, "stylised");
    assert_eq!(g.in_before_step, vec![ShadingModel::Stylised; 5]);
    assert!(g.in_adjust.iter().all(|&m| m == (ShadingModel::Stylised, ShadingModel::Stylised)));

    if !physical_ok {
        eprintln!("skipping the physical half: this adapter cannot run physical shading");
        return;
    }
    // The requested model is known in `main` before the game exists.
    let physical = AppOptions::from_args(&args(&["--shading", "physical", "--quality", "off", "--size", "160x90"]));
    assert_eq!(physical.render_config.shading, ShadingModel::Physical);
    let mut g = Probe::new();
    shot(&mut g, &physical, "physical");
    // Physical from the very first `before_step`, and still after the world was replaced.
    assert_eq!(g.in_before_step, vec![ShadingModel::Physical; 5]);
    assert_eq!(g.in_adjust.len(), 5);
    assert!(g.in_adjust.iter().all(|&m| m == (ShadingModel::Physical, ShadingModel::Physical)));
    assert_eq!(g.session.shading, ShadingModel::Physical);
}
