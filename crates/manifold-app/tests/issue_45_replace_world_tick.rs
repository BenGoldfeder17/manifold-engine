//! A game that swaps its world with `GameSession::replace_world` and keeps the default
//! `ManifoldGame::world_generation` gets `on_level_loaded` from `tick_game`, without a GPU, and
//! hears the audio it queued in the tick of the swap.

use manifold_app::tick_game;
use manifold_assets::AssetRegistry;
use manifold_audio::AudioEngine;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Logs its hooks and replaces the world on one tick; `world_generation` is the default.
struct Swapper {
    session: GameSession,
    log: Vec<String>,
    ticks: u32,
    /// Replace the world from `on_tick` on this tick (1-based).
    replace_on_tick: u32,
    /// In that tick, before the swap, fire the `level_complete` stinger and set `mood` to 0.7.
    stinger_on_swap: bool,
}

impl ManifoldGame for Swapper {
    fn title(&self) -> &str {
        "swapper"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        self.ticks += 1;
        self.log.push(format!("on_tick {}", self.ticks));
        if self.ticks == self.replace_on_tick {
            if self.stinger_on_swap {
                self.session.fire_stinger("level_complete");
                self.session.set_audio_param("mood", 0.7);
            }
            self.session.replace_world(room_world(4, 3), PostProfile::CleanModern);
        }
    }
    fn on_level_loaded(&mut self) {
        self.log.push("on_level_loaded".into());
    }
}

#[test]
fn standard_game_gets_on_level_loaded_after_replace_world() {
    let session = GameSession::new(room_world(3, 1), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut game = Swapper { session, log: Vec::new(), ticks: 0, replace_on_tick: 3, stinger_on_swap: false };
    assert_eq!(game.world_generation(), 1);
    for _ in 0..5 {
        tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0);
    }
    assert_eq!(
        game.log,
        [
            "on_tick 1",
            "on_tick 2",
            "on_tick 3",
            "on_level_loaded",
            "on_tick 4",
            "on_tick 5"
        ]
    );
    assert_eq!(game.world_generation(), 2, "the default world_generation follows the session");
    assert_eq!(game.session.world.len(), 12, "the game plays in the new world");
}

/// A score over the built-in (synthesized) clips, so it works with `AudioEngine::silent()`.
const SCORE: &str = r#"
[parameters.mood]
[parameters.intensity]

[states.play]
track = "track_arcane_cathedral_choir"
[states.done]
track = "track_chase_tension_percussion"

[stingers.level_complete]
clip = "track_victory_horizon_theme"

[[bindings]]
event = "player_fired"
set_param = "intensity"
value = 0.9

[score]
initial_state = "play"
"#;

#[test]
fn the_swap_tick_keeps_its_stinger() {
    let session = GameSession::new(room_world(3, 1), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut game = Swapper { session, log: Vec::new(), ticks: 0, replace_on_tick: 3, stinger_on_swap: true };
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(SCORE, "t").unwrap()).unwrap();
    game.sync_audio(&audio);
    // Ticks 1 and 2 queue no sound (no input, no emitters); tick 3 fires the stinger, sets
    // `mood` and swaps the world.
    for _ in 0..3 {
        tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0);
    }
    assert_eq!(game.log, ["on_tick 1", "on_tick 2", "on_tick 3", "on_level_loaded"]);
    let voices = audio.with_center(|ac| ac.inspect().active_voices).unwrap();
    // As the window does after `tick_game_players`.
    game.sync_audio(&audio);
    let st = audio.with_center(|ac| ac.inspect()).unwrap();
    assert_eq!(st.active_voices, voices + 1, "the stinger plays");
    let mood = audio.with_center(|ac| ac.param("mood")).unwrap();
    assert!(mood.is_some_and(|v| (v - 0.7).abs() < 1e-6), "mood {mood:?}");
    assert!(st.warnings.is_empty(), "{:?}", st.warnings);
}
