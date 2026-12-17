//! Issue 118 follow-up: `--shading physical` writes the physical sharpening default (0.15) into
//! the config; a game that switches models by assigning `config.shading` in
//! `adjust_render_config` must then get each model's own default, not 0.15 on stylised frames.

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{FrameStats, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{
    PHYSICAL_RCAS_SHARPNESS, RenderConfig, STYLISED_RCAS_SHARPNESS, ShadingModel, create_headless_context,
    physical_mode_support,
};

fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Switches to stylised on frame 2 and back to physical on frame 4, by assignment, optionally
/// with its own sharpness; records the sharpness it is handed on every frame.
struct Switcher {
    session: GameSession,
    frame: u32,
    own_sharpness: Option<f32>,
    seen: Vec<(ShadingModel, f32)>,
}

impl Switcher {
    fn new(own_sharpness: Option<f32>) -> Self {
        let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        Self { session, frame: 0, own_sharpness, seen: Vec::new() }
    }
}

impl ManifoldGame for Switcher {
    fn title(&self) -> &str {
        "issue 118 sharpening"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn adjust_render_config(&mut self, config: &mut RenderConfig, _stats: &FrameStats) {
        self.seen.push((config.shading, config.rcas_sharpness));
        match self.frame {
            2 => {
                config.shading = ShadingModel::Stylised;
                if let Some(s) = self.own_sharpness {
                    config.rcas_sharpness = s;
                }
            }
            4 => config.shading = ShadingModel::Physical,
            _ => {}
        }
        self.frame += 1;
    }
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn shot(game: &mut Switcher, opts: &AppOptions, name: &str) {
    let dir = std::env::temp_dir().join(format!("manifold-issue118-sharp-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    run_scripted_shot(game, opts, 6, |_, _| PlayerInput::default(), &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn switching_models_in_the_hook_moves_the_sharpening_default() {
    let _gpu = crate::gpu_lock();
    let opts = AppOptions::from_args(&args(&["--shading", "physical", "--quality", "off", "--size", "160x90"]));
    let ctx = match create_headless_context(opts.backend) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    if let Err(e) = physical_mode_support(&ctx.adapter) {
        eprintln!("skipping physical test: {e}");
        return;
    }
    drop(ctx);
    assert_eq!(opts.render_config.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);

    let (p, s) = (ShadingModel::Physical, ShadingModel::Stylised);
    let mut g = Switcher::new(None);
    shot(&mut g, &opts, "default");
    // Frames 3 and 4 are stylised with the stylised default; frame 5 is physical again.
    assert_eq!(
        g.seen,
        vec![
            (p, PHYSICAL_RCAS_SHARPNESS),
            (p, PHYSICAL_RCAS_SHARPNESS),
            (p, PHYSICAL_RCAS_SHARPNESS),
            (s, STYLISED_RCAS_SHARPNESS),
            (s, STYLISED_RCAS_SHARPNESS),
            (p, PHYSICAL_RCAS_SHARPNESS),
        ]
    );

    // A game that sets its own sharpness with the switch keeps it on both models.
    let mut g = Switcher::new(Some(0.3));
    shot(&mut g, &opts, "own");
    assert_eq!(&g.seen[3..], &[(s, 0.3), (s, 0.3), (p, 0.3)]);
}
