//! A game raises the score's `threat` parameter through `GameSession::extra_threat` (#50): the
//! value `tick_game` returns (which the app hands to the Audio Center) carries it.

use manifold_app::tick_game;
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{GameSession, ManifoldGame, PlayerInput};

/// A game with its own pursuer: it sets `extra_threat` from its own logic before each step.
struct OwnEnemyGame {
    session: GameSession,
    threat: f32,
}

impl OwnEnemyGame {
    fn new() -> Self {
        let mut b = WorldBuilder::new();
        let r = b.euclidean_room(4, 1, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        Self {
            session: GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern),
            threat: 0.0,
        }
    }
}

impl ManifoldGame for OwnEnemyGame {
    fn title(&self) -> &str {
        "own enemy"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn before_step(&mut self, _input: &mut PlayerInput, _dt: f32) {
        self.session.extra_threat = self.threat;
    }
}

#[test]
fn app_tick_passes_extra_threat() {
    let mut game = OwnEnemyGame::new();
    assert_eq!(tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0).threat_level, 0.0);

    game.threat = 0.6;
    assert_eq!(tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0).threat_level, 0.6);

    // The game lowers it itself.
    game.threat = 0.2;
    assert_eq!(tick_game(&mut game, PlayerInput::default(), 1.0 / 60.0).threat_level, 0.2);
}
