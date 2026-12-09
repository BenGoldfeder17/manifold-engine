//! Starter Template 1: Multi-Level 3D Euclidean Campaign (`euclidean-starter`).
//!
//! Driven by `LevelManager` + `AudioCenter`:
//! - Automatically loads `assets/levels/level_playlist.toml` (Research Facility -> Sci-Fi Reactor ->
//!   Arcane Sanctum -> Marble Museum -> Industrial Warehouse -> Backrooms Threshold) with per-level
//!   crossfading soundtracks & ambient beds!
//! - Hotkeys: `F5` Save Checkpoint | `F9` Restore Checkpoint | `F6`/`F7` Next/Prev Level | `F8` Hot-Reload | `M` Mute Music
//!
//! Run interactively:
//!   `cargo run -p euclidean-starter`
//! Render a headless verification screenshot (LLM workflow):
//!   `cargo run -p euclidean-starter -- --headless-shot out/euclidean_starter.png`

#![forbid(unsafe_code)]

use manifold_app::{AppOptions, run_game};
use manifold_audio::AudioEngine;
use manifold_gameplay::{GameEvent, GameSession, LevelManager, ManifoldGame};
use std::path::Path;

struct EuclideanCampaignGame {
    manager: LevelManager,
    beacons_calibrated: u32,
}

impl EuclideanCampaignGame {
    fn new() -> Self {
        let assets_dir = Path::new("assets");
        let mut manager = if assets_dir.is_dir() {
            LevelManager::load_from_dir(assets_dir)
                .unwrap_or_else(|_| LevelManager::builtin_starter())
        } else {
            LevelManager::builtin_starter()
        };
        manager.session_mut().hud.objective_text =
            "INTERACT [E] WITH 3D ARTIFACTS OR REACH EXIT [F6/F7 SWITCH LEVEL]".into();
        Self {
            manager,
            beacons_calibrated: 0,
        }
    }
}

impl ManifoldGame for EuclideanCampaignGame {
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
        for ev in events {
            if let GameEvent::ActorInteracted { actor_id, .. } = ev {
                self.beacons_calibrated += 1;
                self.manager.session_mut().hud.objective_text = format!(
                    "ACTIVATED {} ({} TOTAL) - PROCEED TO EXIT",
                    actor_id, self.beacons_calibrated
                );
            }
        }
        self.manager.process_events(events, dt);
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
    let opts = AppOptions::from_env_args();
    let game = EuclideanCampaignGame::new();
    if let Err(e) = run_game(game, opts) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
