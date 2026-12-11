//! Players' views at start-up and across level changes (issue #38): `--third-person` /
//! `--first-person` set `AppOptions::start_view`, `apply_start_view` puts every unlocked local
//! player in that view (fully out), and `tick_game_players` gives each player its previous view
//! back when the game replaces its session inside `before_step` or `on_tick`, before
//! `on_level_loaded`. No GPU.

use manifold_app::{AppOptions, apply_start_view, is_known_app_flag, tick_game_players};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame, PlayerInput, StandardGame, ThirdPersonRig, ViewMode};

const DT: f32 = 1.0 / 60.0;

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

/// A walled `n` x `n` room, the spawn in the middle facing east (open on every side).
fn room_world(n: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(n, n, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(n / 2, n / 2), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn session(n: u32) -> GameSession {
    GameSession::new(room_world(n), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn add_guests(s: &mut GameSession, n: usize) {
    while s.player_count() < n + 1 {
        let spawn = s.default_guest_spawn(s.player_count());
        s.add_guest(spawn).unwrap();
    }
}

#[test]
fn flags_parse_and_the_last_one_wins() {
    assert_eq!(AppOptions::default().start_view, None);
    assert_eq!(AppOptions::from_args(&args(&[])).start_view, None);
    let o = AppOptions::from_args(&args(&["--third-person"]));
    assert_eq!(o.start_view, Some(ViewMode::ThirdPerson));
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    let o = AppOptions::from_args(&args(&["--third-person", "--first-person"]));
    assert_eq!(o.start_view, Some(ViewMode::FirstPerson));
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    let o = AppOptions::from_args(&args(&["--first-person", "--players", "2", "--third-person"]));
    assert_eq!(o.start_view, Some(ViewMode::ThirdPerson));
    assert_eq!(o.local_players, 2, "the flag takes no value");
    assert!(is_known_app_flag("--third-person"));
    assert!(is_known_app_flag("--first-person"));
}

#[test]
fn start_view_skips_locked_players() {
    let mut s = session(9);
    add_guests(&mut s, 1);
    s.player_mut(1).view.locked = true;
    let mut game = StandardGame::new("start view", s);
    apply_start_view(&mut game, ViewMode::ThirdPerson);
    let s = game.session();
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    assert_eq!(s.view_mode(1), ViewMode::FirstPerson, "a locked player is left alone");
    // Fully out on the first frame (open room): the boom is the rig's distance.
    let fc = s.player(0).third_person_camera(&s.world).expect("third-person camera");
    assert!((fc.boom - ThirdPersonRig::default().distance).abs() < 1.0e-4, "boom {}", fc.boom);

    // Back to first person with the other flag.
    apply_start_view(&mut game, ViewMode::FirstPerson);
    assert_eq!(game.session().view_mode(0), ViewMode::FirstPerson);
}

/// Replaces its world on one tick, from `on_tick` or from `before_step_players`.
struct Swapper {
    session: GameSession,
    ticks: u32,
    replace_on_tick: u32,
    /// Replace in `before_step_players` instead of `on_tick`.
    in_before_step: bool,
    /// `on_level_loaded` puts every player in first person.
    reset_on_load: bool,
    loaded: u32,
}

impl Swapper {
    fn new(guests: usize) -> Self {
        let mut s = session(9);
        add_guests(&mut s, guests);
        Self { session: s, ticks: 0, replace_on_tick: 3, in_before_step: false, reset_on_load: false, loaded: 0 }
    }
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
    fn before_step_players(&mut self, _inputs: &mut [PlayerInput], _dt: f32) {
        if self.in_before_step && self.ticks + 1 == self.replace_on_tick {
            self.session.replace_world(room_world(8), PostProfile::CleanModern);
        }
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        self.ticks += 1;
        if !self.in_before_step && self.ticks == self.replace_on_tick {
            self.session.replace_world(room_world(8), PostProfile::CleanModern);
        }
    }
    fn on_level_loaded(&mut self) {
        self.loaded += 1;
        if self.reset_on_load {
            for i in 0..self.session.player_count() {
                self.session.set_view_mode(i, ViewMode::FirstPerson);
            }
        }
    }
}

fn tick(game: &mut Swapper, inputs: &[PlayerInput]) {
    tick_game_players(game, inputs, DT);
}

/// Guest 1 in third person with a 2.0-cell rig before the swap.
fn set_guest_view(game: &mut Swapper) {
    let s = game.session_mut();
    assert!(s.set_view_mode(1, ViewMode::ThirdPerson));
    s.player_mut(1).view.third_person.distance = 2.0;
}

#[test]
fn a_players_choice_survives_replace_world() {
    // Case 1: replaced in `on_tick`; guest 1's view comes back, players 0 and 2 stay first.
    let mut game = Swapper::new(2);
    tick(&mut game, &[]);
    set_guest_view(&mut game);
    tick(&mut game, &[]);
    let gen_before = game.world_generation();
    tick(&mut game, &[]);
    assert_eq!(game.world_generation(), gen_before + 1, "the world was replaced on tick 3");
    assert_eq!(game.loaded, 1);
    let s = game.session();
    assert_eq!(s.world.len(), 64, "the new world");
    assert_eq!(s.player_count(), 3);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
    assert_eq!(s.player(1).view.third_person.distance, 2.0);
    assert_eq!(s.view_mode(2), ViewMode::FirstPerson);
    // Fully out in the new level: the boom is the restored rig's distance.
    let fc = s.player(1).third_person_camera(&s.world).expect("third-person camera");
    assert!((fc.boom - 2.0).abs() < 1.0e-4, "boom {}", fc.boom);

    // Case 2: player 0 presses the toggle on the tick of the replacement itself.
    let mut game = Swapper::new(1);
    tick(&mut game, &[]);
    tick(&mut game, &[]);
    let toggle = PlayerInput { toggle_view: true, ..PlayerInput::default() };
    tick(&mut game, &[toggle]);
    assert_eq!(game.loaded, 1);
    assert_eq!(game.session().view_mode(0), ViewMode::ThirdPerson, "the toggle of the swap's tick is kept");
    assert_eq!(game.session().view_mode(1), ViewMode::FirstPerson);

    // Case 3: the game's `on_level_loaded` has the last word.
    let mut game = Swapper::new(2);
    game.reset_on_load = true;
    tick(&mut game, &[]);
    set_guest_view(&mut game);
    tick(&mut game, &[]);
    tick(&mut game, &[]);
    assert_eq!(game.loaded, 1);
    for i in 0..3 {
        assert_eq!(game.session().view_mode(i), ViewMode::FirstPerson, "player {i}");
    }

    // Case 4: replaced in `before_step_players`; the new session is stepped once before the
    // view comes back, and the camera still starts fully out.
    let mut game = Swapper::new(2);
    game.in_before_step = true;
    tick(&mut game, &[]);
    set_guest_view(&mut game);
    tick(&mut game, &[]);
    tick(&mut game, &[]);
    assert_eq!(game.loaded, 1);
    let s = game.session();
    assert_eq!(s.world.len(), 64);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
    assert_eq!(s.player(1).view.third_person.distance, 2.0);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    let fc = s.player(1).third_person_camera(&s.world).expect("third-person camera");
    assert!((fc.boom - 2.0).abs() < 1.0e-4, "boom {}", fc.boom);
}
