//! A game that swaps its world with `GameSession::replace_world` and keeps the default
//! `ManifoldGame::world_generation` gets `on_level_loaded` from `tick_game`, without a GPU.

use manifold_app::tick_game;
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

/// Logs its hooks and replaces the world on one tick; `world_generation` is the default.
struct Swapper {
    session: GameSession,
    log: Vec<String>,
    ticks: u32,
    /// Replace the world from `on_tick` on this tick (1-based).
    replace_on_tick: u32,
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
    let mut game = Swapper { session, log: Vec::new(), ticks: 0, replace_on_tick: 3 };
    assert_eq!(game.world_generation(), 1);
    for _ in 0..5 {
        tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0);
    }
    assert_eq!(
        game.log,
        ["on_tick 1", "on_tick 2", "on_tick 3", "on_level_loaded", "on_tick 4", "on_tick 5"]
    );
    assert_eq!(game.world_generation(), 2, "the default world_generation follows the session");
    assert_eq!(game.session.world.len(), 12, "the game plays in the new world");
}
