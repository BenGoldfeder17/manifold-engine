//! Local multiplayer review fixes in the app: a game that replaces its session without a
//! `LevelManager` sees its guests again in `on_level_loaded`.

use manifold_app::{ensure_local_players, tick_game_players};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn session() -> GameSession {
    GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// A game without a level manager that starts a fresh session (one player) when told to, and
/// records how many players `on_level_loaded` finds.
struct SwapGame {
    session: GameSession,
    generation: u64,
    swap_next_tick: bool,
    players_on_load: Vec<usize>,
}

impl ManifoldGame for SwapGame {
    fn title(&self) -> &str {
        "swap"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        if std::mem::take(&mut self.swap_next_tick) {
            self.session = session();
            self.generation += 1;
        }
    }
    fn world_generation(&self) -> u64 {
        self.generation
    }
    fn on_level_loaded(&mut self) {
        self.players_on_load.push(self.session.player_count());
    }
}

#[test]
fn a_game_that_replaces_its_session_sees_its_guests_in_on_level_loaded() {
    let mut game = SwapGame {
        session: session(),
        generation: 0,
        swap_next_tick: false,
        players_on_load: Vec::new(),
    };
    ensure_local_players(&mut game, 3);
    tick_game_players(&mut game, &[PlayerInput::default(); 3], DT);
    assert!(game.players_on_load.is_empty());

    game.swap_next_tick = true;
    tick_game_players(&mut game, &[PlayerInput::default(); 3], DT);
    assert_eq!(game.players_on_load, vec![3], "the new session already has the guests");
    assert_eq!(game.session.player_count(), 3);

    // One player: nothing is added.
    let mut solo = SwapGame {
        session: session(),
        generation: 0,
        swap_next_tick: true,
        players_on_load: Vec::new(),
    };
    tick_game_players(&mut solo, &[PlayerInput::default()], DT);
    assert_eq!(solo.players_on_load, vec![1]);
}
