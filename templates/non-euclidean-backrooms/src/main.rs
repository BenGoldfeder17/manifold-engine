//! Starter Template 2: Non-Euclidean Backrooms Multi-Tape Game (`non-euclidean-backrooms`).
//!
//! Evolved from `five-right-turns` onto Manifold Engine's `LevelManager` + `AudioCenter`:
//! - Registers procedural Non-Euclidean Tapes (`Tape 01`..`Tape 08`) + the declarative Möbius
//!   Threshold blueprint inside `LevelManager`, paired with `track_liminal_tape_drone`,
//!   `ambient_fluorescent_hum`, and adaptive `track_chase_tension_percussion` during Stalker pursuit!
//! - Hotkeys: `F5` Save Checkpoint | `F9` Restore Checkpoint | `F6`/`F7` Next/Prev Tape | `M` Mute Music
//!
//! Run interactively:
//!   `cargo run -p non-euclidean-backrooms`
//! Render a headless verification screenshot (LLM workflow):
//!   `cargo run -p non-euclidean-backrooms -- --headless-shot out/backrooms_starter.png`

#![forbid(unsafe_code)]

use manifold_app::{AppOptions, run_game};
use manifold_assets::{AssetRegistry, starter_non_euclidean_blueprint};
use manifold_audio::AudioEngine;
use manifold_core::view::PostProfile;
use manifold_core::world::GeometryMode;
use manifold_gameplay::{
    GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, ManifoldGame,
};
use manifold_procgen::LevelArchetype;
use std::path::Path;

struct LiminalBackroomsGame {
    manager: LevelManager,
}

impl LiminalBackroomsGame {
    fn new(base_seed: u64, assets_dir: Option<&Path>) -> Self {
        let assets = match assets_dir {
            Some(dir) => AssetRegistry::load_from_dir(dir),
            None => AssetRegistry::builtin_starter(),
        };

        let mut levels = Vec::with_capacity(9);
        for tier in 1..=8u32 {
            let id = format!("tape_{tier:02}");
            let next = if tier < 8 {
                Some(format!("tape_{:02}", tier + 1))
            } else {
                Some("mobius_threshold".into())
            };
            levels.push(LevelDescriptor {
                id,
                title: format!("Liminal Backrooms — Tape {tier:02} (Non-Euclidean)"),
                description: format!(
                    "Procedural Non-Euclidean Backrooms depth tier {tier} (cones, Möbius loops, hyperbolic halls)"
                ),
                geometry_mode: GeometryMode::NonEuclidean,
                music_track: Some("track_liminal_tape_drone".into()),
                ambience_track: Some("ambient_fluorescent_hum".into()),
                next_level: next,
                source: LevelSource::Procedural {
                    archetype: LevelArchetype::LiminalBackrooms,
                    depth_tier: tier,
                    seed: base_seed.wrapping_add(tier as u64 * 131),
                    post_profile: PostProfile::RetroCamcorder,
                },
            });
        }
        levels.push(LevelDescriptor {
            id: "mobius_threshold".into(),
            title: "Liminal Non-Euclidean Threshold".into(),
            description: "Hand-authored Möbius mirror loop & TARDIS brick pocket sanctum".into(),
            geometry_mode: GeometryMode::NonEuclidean,
            music_track: Some("track_liminal_tape_drone".into()),
            ambience_track: Some("ambient_fluorescent_hum".into()),
            next_level: Some("tape_01".into()),
            source: LevelSource::InlineBlueprint(Box::new(starter_non_euclidean_blueprint())),
        });

        let mut manager = LevelManager::from_descriptors(
            "Liminal Backrooms Tape Archive",
            assets,
            levels,
            Some("tape_01"),
            true,
        )
        .expect("Backrooms tape playlist must compile");
        manager.session_mut().player.flashlight_on = true;
        manager
            .session_mut()
            .show_message("TAPE 01 - SPACE IS NON-EUCLIDEAN [F FLASHLIGHT]", 3.5);
        Self { manager }
    }
}

impl ManifoldGame for LiminalBackroomsGame {
    fn title(&self) -> &str {
        &self.manager.current_level().title
    }

    fn session(&self) -> &GameSession {
        self.manager.session()
    }

    fn session_mut(&mut self) -> &mut GameSession {
        self.manager.session_mut()
    }

    fn on_tick(&mut self, events: &[GameEvent], dt: f32) {
        self.manager.process_events(events, dt);
    }

    fn on_level_loaded(&mut self) {
        // Every tape (and every checkpoint restore) starts with the flashlight on.
        self.manager.session_mut().player.flashlight_on = true;
    }

    fn world_generation(&self) -> u64 {
        self.manager.world_generation()
    }

    fn sync_audio(&mut self, audio: &AudioEngine) {
        self.manager.flush_audio_engine(audio);
    }

    fn level_manager(&self) -> Option<&LevelManager> {
        Some(&self.manager)
    }

    fn level_manager_mut(&mut self) -> Option<&mut LevelManager> {
        Some(&mut self.manager)
    }
}

fn main() {
    let mut opts = AppOptions::from_env_args();
    opts.assets_dir = opts.resolved_assets_dir();
    let game = LiminalBackroomsGame::new(2026, opts.assets_dir.as_deref());
    if let Err(e) = run_game(game, opts) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
