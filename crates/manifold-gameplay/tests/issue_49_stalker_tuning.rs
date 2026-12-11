//! A stalker's speeds, hearing range, catch margin and threat range come from its
//! `StalkerTuning` (`ActorSpawnDef::stalker`, copied to `Actor::stalker`), and a change made at
//! run time takes effect on the next step (issue #49).

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{
    ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose, StalkerTuning, World,
};
use manifold_gameplay::{AiBehaviorState, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// A session on `world` with the player at `player` and a stalker with `tuning` at `stalker`.
/// Returns the stalker's index.
fn session(mut world: World, player: Pose, stalker: Pose, tuning: StalkerTuning) -> (GameSession, usize) {
    world.meta.spawn = player;
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut def = ActorSpawnDef::new("stalker", "stalker_ai", stalker);
    def.stalker = tuning;
    let i = s.spawn_actor_from_def(&def);
    (s, i)
}

fn tuning(edit: impl FnOnce(&mut StalkerTuning)) -> StalkerTuning {
    let mut t = StalkerTuning::default();
    edit(&mut t);
    t
}

/// An open 12x1 room running east; the player stands in its cell 9 facing west, in sight.
fn corridor() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(12, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    (b.finish(LevelMeta::default()), r)
}

/// Distance along the corridor (cells) of a pose in it.
fn along(r: &Patch, pose: Pose) -> f32 {
    let ix = (0..12).find(|&ix| r.at(ix, 0) == pose.cell).expect("the stalker left the corridor");
    ix as f32 + pose.x
}

/// Steps `secs` with the player still; returns how far east the stalker moved.
fn walk(s: &mut GameSession, i: usize, r: &Patch, secs: f32) -> f32 {
    let start = along(r, s.actors[i].pose);
    let still = PlayerInput::default();
    for _ in 0..(secs / DT).round() as usize {
        s.step(&still, DT);
        assert_eq!(s.actors[i].ai_state, AiBehaviorState::Chase, "the stalker must see the player");
    }
    along(r, s.actors[i].pose) - start
}

fn chase_session(chase_speed: f32) -> (GameSession, usize, Patch) {
    let (world, r) = corridor();
    let player = Pose::new(r.at(9, 0), 0.5, 0.5, std::f32::consts::PI);
    let stalker = Pose::new(r.at(0, 0), 0.5, 0.5, 0.0);
    let (s, i) = session(world, player, stalker, tuning(|t| t.chase_speed = chase_speed));
    (s, i, r)
}

#[test]
fn default_tuning_matches_old_constants() {
    let t = StalkerTuning::default();
    assert_eq!(t.chase_speed, 2.15);
    assert_eq!(t.investigate_speed, 1.35);
    assert_eq!(t.patrol_speed, 0.85);
    assert_eq!(t.hearing_cells, 12);
    assert_eq!(t.hearing_noise, 0.4);
    assert_eq!(t.catch_margin, 0.06);
    assert_eq!(t.threat_cells, 10);
    assert!(t.is_default());
    assert!(!tuning(|t| t.threat_cells = 3).is_default());
    // The spawn def's default carries the default tuning, and the actor copies the def's.
    assert_eq!(ActorSpawnDef::default().stalker, t);
}

#[test]
fn chase_speed_is_used() {
    let (mut slow, i, r) = chase_session(2.15);
    let d_slow = walk(&mut slow, i, &r, 1.0);
    let (mut fast, j, r) = chase_session(4.3);
    let d_fast = walk(&mut fast, j, &r, 1.0);
    assert_eq!(fast.actors[j].stalker.chase_speed, 4.3, "Actor::stalker is copied from the def");
    let ratio = d_fast / d_slow;
    assert!(
        (1.8..=2.2).contains(&ratio),
        "default chase covered {d_slow:.3} cells in 1 s, chase_speed 4.3 covered {d_fast:.3} (ratio {ratio:.3})"
    );
    assert!((d_slow - 2.15).abs() < 0.2, "default chase covered {d_slow:.3} cells in 1 s");
}

/// An L-shaped corridor: A (5x1, running east) then, from A's east end northwards, B (1x4). The
/// stalker stands at A's west end, the player at B's north end facing the dead-end wall: 8 walk
/// cells apart and out of sight around the corner.
fn bent_session(hearing_cells: u32) -> (GameSession, usize) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(5, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let n = b.euclidean_room(1, 4, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link(a.at(4, 0), 1, n.at(0, 0), 3, EdgeKind::Open);
    let world = b.finish(LevelMeta::default());
    let player = Pose::new(n.at(0, 3), 0.5, 0.5, std::f32::consts::FRAC_PI_2);
    let stalker = Pose::new(a.at(0, 0), 0.5, 0.5, 0.0);
    session(world, player, stalker, tuning(|t| t.hearing_cells = hearing_cells))
}

/// One step with the player sprinting forward (into the wall in front, so it stays put but is
/// loud: noise 1.0 while grounded and pressing a direction). Returns the stalker's state.
fn sprint_step(s: &mut GameSession, i: usize) -> AiBehaviorState {
    let sprint = PlayerInput {
        move_forward: 1.0,
        sprint: true,
        ..PlayerInput::default()
    };
    s.step(&sprint, DT);
    s.actors[i].ai_state
}

#[test]
fn hearing_range_is_used() {
    let (mut near, i) = bent_session(12);
    assert_eq!(sprint_step(&mut near, i), AiBehaviorState::Investigate, "8 walk cells is within 12");

    let (mut far, j) = bent_session(4);
    for frame in 0..30 {
        assert_eq!(
            sprint_step(&mut far, j),
            AiBehaviorState::Patrol,
            "8 walk cells is beyond hearing_cells 4 (frame {frame})"
        );
    }
}

/// The player and a stalker 0.6 cells apart in one open cell, in sight of each other.
fn catch_session(catch_margin: f32) -> GameSession {
    let mut b = WorldBuilder::new();
    let c: CellId = b
        .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        .at(0, 0);
    let world = b.finish(LevelMeta::default());
    let player = Pose::new(c, 0.8, 0.5, std::f32::consts::PI);
    let stalker = Pose::new(c, 0.2, 0.5, 0.0);
    session(world, player, stalker, tuning(|t| t.catch_margin = catch_margin)).0
}

#[test]
fn catch_margin_is_used() {
    let still = PlayerInput::default();
    let mut default = catch_session(0.06);
    default.step(&still, DT);
    assert_eq!(default.status, GameStatus::Playing, "0.6 cells is beyond the default catch reach");

    let mut wide = catch_session(0.5);
    wide.step(&still, DT);
    assert_eq!(wide.status, GameStatus::GameOver, "catch_margin 0.5 reaches 0.6 cells");

    // A negative or NaN margin acts as 0 and does not panic.
    for bad in [-5.0, f32::NAN] {
        let mut s = catch_session(bad);
        s.step(&still, DT);
        assert_eq!(s.status, GameStatus::Playing);
    }
}

#[test]
fn runtime_edit_takes_effect() {
    let (mut s, i, r) = chase_session(2.15);
    let before = walk(&mut s, i, &r, 0.5);
    s.actors[i].stalker.chase_speed = 4.3;
    let after = walk(&mut s, i, &r, 0.5);
    let ratio = after / before;
    assert!(
        (1.8..=2.2).contains(&ratio),
        "0.5 s at 2.15 covered {before:.3} cells, 0.5 s after the edit to 4.3 covered {after:.3} (ratio {ratio:.3})"
    );
}

#[test]
fn bad_speeds_do_not_move_the_stalker_backwards() {
    for bad in [-3.0, f32::NAN, f32::INFINITY] {
        let (mut s, i, r) = chase_session(bad);
        let d = walk(&mut s, i, &r, 0.5);
        assert!(d.abs() < 1.0e-4, "chase_speed {bad} moved the stalker {d} cells");
    }
}

#[test]
fn threat_cells_is_used() {
    let still = PlayerInput::default();
    // The stalker 9 cells away in sight: chasing raises threat to at least 0.85 whatever the
    // range, so put it out of sight around the corner (8 walk cells) instead.
    let threat = |threat_cells: u32| {
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(5, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let n = b.euclidean_room(1, 4, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        b.link(a.at(4, 0), 1, n.at(0, 0), 3, EdgeKind::Open);
        let world = b.finish(LevelMeta::default());
        let player = Pose::new(n.at(0, 3), 0.5, 0.5, std::f32::consts::FRAC_PI_2);
        let stalker = Pose::new(a.at(0, 0), 0.5, 0.5, 0.0);
        let (mut s, _) = session(world, player, stalker, tuning(|t| t.threat_cells = threat_cells));
        s.step(&still, DT);
        s.post.threat
    };
    let default = threat(10);
    assert!(
        (default - 0.2).abs() < 0.05,
        "8 walk cells of 10 gives threat 0.2, got {default}"
    );
    assert!(threat(20) > 0.5, "8 of 20 gives 0.6");
    assert_eq!(threat(0), 0.0, "threat_cells 0 raises no threat");
}
