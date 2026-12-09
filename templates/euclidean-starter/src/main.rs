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
use manifold_gameplay::{
    GameEvent, GameSession, LevelManager, ManifoldGame, UiAnchor, UiCustomElement,
};
use std::path::Path;

struct EuclideanCampaignGame {
    manager: LevelManager,
    beacons_calibrated: u32,
}

impl EuclideanCampaignGame {
    fn new(assets_dir: Option<&Path>) -> Self {
        let manager = match assets_dir {
            Some(dir) => LevelManager::load_from_dir(dir).unwrap_or_else(|e| {
                eprintln!(
                    "euclidean-starter: could not load the campaign from '{}': {e}; using the built-in campaign",
                    dir.display()
                );
                LevelManager::builtin_starter()
            }),
            None => LevelManager::builtin_starter(),
        };
        let mut game = Self {
            manager,
            beacons_calibrated: 0,
        };
        game.on_level_loaded();
        game
    }

    /// Game-owned HUD: a counter of activated artifacts across the whole campaign.
    fn refresh_hud(&mut self) {
        self.manager.session_mut().hud_custom = vec![UiCustomElement::Counter {
            anchor: UiAnchor::CenterRight,
            offset: [0.0, 0.0],
            label: "ARTIFACTS".into(),
            value: self.beacons_calibrated.to_string(),
            color: [74, 212, 255],
        }];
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
                self.refresh_hud();
            }
        }
        self.manager.process_events(events, dt);
    }

    fn on_level_loaded(&mut self) {
        // Every level load builds a new session, so the game's HUD is put back here.
        self.manager.session_mut().hud.objective_text =
            "INTERACT [E] WITH 3D ARTIFACTS OR REACH EXIT [F6/F7 SWITCH LEVEL]".into();
        self.refresh_hud();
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
    let game = EuclideanCampaignGame::new(opts.assets_dir.as_deref());
    if let Err(e) = run_game(game, opts) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
