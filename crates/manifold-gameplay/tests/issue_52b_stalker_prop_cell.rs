//! A stalker heading for a goal that gets stuck for 1 s at a door of its cell (a prop in the cell
//! between it and the door) gives that door up and takes the next best one: `Actor::blocked_doors`
//! (issue #52, follow-up to the goal-edge exception that lets a stalker enter a prop cell).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{mat, prop};
use manifold_core::march::clear_line;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{ActorSpawnDef, CellId, LevelMeta, Pose, StalkerTuning, World};
use manifold_gameplay::{AiBehaviorState, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// An open 3x3 room; the middle cell C holds a server rack (x 0.32..0.68, y 0.28..0.72).
/// Returns the world and the cells N (north-middle), C and S (south-middle).
fn rack_room() -> (World, CellId, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (n, c, s_cell) = (r.at(1, 2), r.at(1, 1), r.at(1, 0));
    b.cell_mut(c).prop = prop::SERVER_RACK;
    b.cell_mut(c).prop_seed = 0;
    (b.finish(LevelMeta::default()), n, c, s_cell)
}

/// Steps up to `secs` with the player standing still; stops at the first frame not `Playing`.
fn run(s: &mut GameSession, secs: f32) {
    for _ in 0..(secs / DT) as usize {
        s.step(&PlayerInput::default(), DT);
        if s.status != GameStatus::Playing {
            break;
        }
    }
}

/// The player stands in C west of the rack; a stalker in N sees them and follows them into C.
/// As soon as the stalker is in C, the player is put in S (standing for the player walking out
/// round the rack). The stalker's next door is C's south door, straight behind the rack; the way
/// round (through the west or east cells) is free. Returns the status, state and pose 10 s later.
fn follow_into_rack_cell(tuning: StalkerTuning) -> (GameStatus, AiBehaviorState, Pose) {
    let (mut world, n, c, s_cell) = rack_room();
    world.meta.spawn = Pose::new(c, 0.1, 0.5, std::f32::consts::PI);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut def = ActorSpawnDef::new(
        "hunter",
        "stalker_ai",
        Pose::new(n, 0.5, 0.5, -std::f32::consts::FRAC_PI_2),
    );
    def.stalker = tuning;
    let i = s.spawn_actor_from_def(&def);
    for _ in 0..(5.0 / DT) as usize {
        s.step(&PlayerInput::default(), DT);
        assert_eq!(s.status, GameStatus::Playing, "caught before the setup finished");
        if s.actors[i].pose.cell == c {
            break;
        }
    }
    assert_eq!(s.actors[i].pose.cell, c, "the stalker followed the player into C");
    s.player.pose = Pose::new(s_cell, 0.5, 0.5, std::f32::consts::FRAC_PI_2);
    run(&mut s, 10.0);
    (s.status, s.actors[i].ai_state, s.actors[i].pose)
}

/// A session on the rack room with the player standing still in S, hidden by the rack, and a
/// stalker standing in C north of the rack investigating S. Returns the session, the stalker's
/// index and the cells C and S.
fn investigate_scene() -> (GameSession, usize, CellId, CellId) {
    let (mut world, _n, c, s_cell) = rack_room();
    assert!(
        !clear_line(&world, s_cell, [0.5, 0.5, 0.7], [0.5, 1.92, 0.7]),
        "the rack hides the player"
    );
    world.meta.spawn = Pose::new(s_cell, 0.5, 0.5, std::f32::consts::FRAC_PI_2);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let def = ActorSpawnDef::new(
        "hunter",
        "stalker_ai",
        Pose::new(c, 0.5, 0.92, -std::f32::consts::FRAC_PI_2),
    );
    let i = s.spawn_actor_from_def(&def);
    s.actors[i].ai_state = AiBehaviorState::Investigate;
    s.actors[i].ai_target_cell = Some(s_cell);
    (s, i, c, s_cell)
}

#[test]
fn stalker_that_followed_the_player_into_a_prop_cell_leaves_it_again() {
    let (status, state, pose) = follow_into_rack_cell(StalkerTuning::default());
    assert_eq!(status, GameStatus::GameOver, "state {state:?}, pose {pose:?}");
}

#[test]
fn omniscient_stalker_that_followed_the_player_into_a_prop_cell_leaves_it_again() {
    let t = StalkerTuning { omniscient: true, ..StalkerTuning::default() };
    let (status, state, pose) = follow_into_rack_cell(t);
    assert_eq!(status, GameStatus::GameOver, "state {state:?}, pose {pose:?}");
}

#[test]
fn blocked_door_is_masked_and_cleared_on_leaving() {
    let (mut s, i, c, _s_cell) = investigate_scene();
    let mut frames = 0;
    while s.actors[i].blocked_doors == 0 {
        assert!(frames < (5.0 / DT) as usize, "no door was masked within 5 s");
        s.step(&PlayerInput::default(), DT);
        assert_eq!(s.status, GameStatus::Playing);
        frames += 1;
    }
    assert_eq!(s.actors[i].blocked_doors, 1 << 3, "C's south door, behind the rack, is masked");
    assert_eq!(s.actors[i].pose.cell, c);
    // About 1 s of pressing into the rack's north face before the door is given up.
    assert!(frames >= (1.0 / DT) as usize - 1, "masked after {frames} frames");

    let mut more = 0;
    while s.actors[i].pose.cell == c {
        assert!(more < (5.0 / DT) as usize, "the stalker never left C; pose {:?}", s.actors[i].pose);
        s.step(&PlayerInput::default(), DT);
        assert_eq!(s.status, GameStatus::Playing);
        // While it is in C the south door stays given up.
        if s.actors[i].pose.cell == c {
            assert_eq!(s.actors[i].blocked_doors, 1 << 3);
        }
        more += 1;
    }
    assert_eq!(s.actors[i].blocked_doors, 0, "cleared in the new cell {}", s.actors[i].pose.cell);
}

/// A 3x1 corridor without props, the player standing still at the east end, a stalker two cells
/// away at the west end. Returns the session and the stalker's index.
fn corridor_chase() -> (GameSession, usize, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (w, e) = (r.at(0, 0), r.at(2, 0));
    let mut world = b.finish(LevelMeta::default());
    world.meta.spawn = Pose::new(e, 0.5, 0.5, std::f32::consts::PI);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let def = ActorSpawnDef::new("hunter", "stalker_ai", Pose::new(w, 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    (s, i, w, e)
}

#[test]
fn empty_mask_keeps_the_old_choice() {
    let frames = (3.0 / DT) as usize;
    let (mut free, i, w, e) = corridor_chase();
    let (mut forced, j, _, _) = corridor_chase();
    let mut cells_free = Vec::new();
    let mut cells_forced = Vec::new();
    let mut chased = false;
    for _ in 0..frames {
        free.step(&PlayerInput::default(), DT);
        assert_eq!(free.actors[i].blocked_doors, 0, "a door was masked on an open route");
        chased |= free.actors[i].ai_state == AiBehaviorState::Chase;
        cells_free.push(free.actors[i].pose.cell);

        forced.actors[j].blocked_doors = 0;
        forced.step(&PlayerInput::default(), DT);
        cells_forced.push(forced.actors[j].pose.cell);
    }
    assert!(chased, "the stalker chased the player");
    assert_eq!(cells_free[0], w);
    assert!(cells_free.contains(&e), "the stalker walked the corridor to the player's cell");
    assert_eq!(cells_free, cells_forced);
    assert_eq!(free.actors[i].pose, forced.actors[j].pose);
    assert_eq!(free.status, forced.status);
}

#[test]
fn all_doors_masked_resets() {
    // A 3x1 corridor W-M-E; the player stands in a separate closed room, out of sight and
    // earshot. The stalker in M investigates W: the field's best door is M's west door (edge 2).
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (w, m) = (r.at(0, 0), r.at(1, 0));
    let p = b
        .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        .at(0, 0);
    let mut world = b.finish(LevelMeta::default());
    world.meta.spawn = Pose::new(p, 0.5, 0.5, 0.0);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let def = ActorSpawnDef::new("hunter", "stalker_ai", Pose::new(m, 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    s.actors[i].ai_state = AiBehaviorState::Investigate;
    s.actors[i].ai_target_cell = Some(w);
    s.actors[i].blocked_doors = 0b1111;

    let x0 = s.actors[i].pose.x;
    s.step(&PlayerInput::default(), DT);
    assert_eq!(s.actors[i].blocked_doors, 0, "every way on was masked: the mask is cleared");
    assert_eq!(s.actors[i].ai_state, AiBehaviorState::Investigate);
    assert_eq!(s.actors[i].pose.cell, m);
    assert!(s.actors[i].pose.x < x0 - 1.0e-4, "it moved west, toward W; pose {:?}", s.actors[i].pose);
    assert!((s.actors[i].pose.y - 0.5).abs() < 1.0e-3, "straight at the west door");
}

#[test]
fn investigating_stalker_inside_a_prop_cell_reaches_a_cell_behind_the_prop() {
    let (mut s, i, _c, _s_cell) = investigate_scene();
    run(&mut s, 10.0);
    assert_eq!(
        s.status,
        GameStatus::GameOver,
        "state {:?}, pose {:?}",
        s.actors[i].ai_state,
        s.actors[i].pose
    );
}
