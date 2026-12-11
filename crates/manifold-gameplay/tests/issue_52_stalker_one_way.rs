//! The stalker picks its next door with the same test as the distance field it descends: a door
//! it can walk through (`pass_walk && can_walk`), so never the arrival side of a one-way portal
//! and never a vent (issue #52).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// One open-sky 1x1 room (walled on all four sides until linked).
fn room(b: &mut WorldBuilder) -> CellId {
    b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        .at(0, 0)
}

/// A session on `world` with the player standing at the centre of `player_cell` facing west, and
/// a stalker spawned (with its body) at the centre of `stalker_cell`. Returns the stalker's index.
fn session(mut world: World, player_cell: CellId, stalker_cell: CellId) -> (GameSession, usize) {
    world.meta.spawn = Pose::new(player_cell, 0.5, 0.5, std::f32::consts::PI);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let def = ActorSpawnDef::new("stalker", "stalker_ai", Pose::new(stalker_cell, 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    (s, i)
}

/// Steps `secs` seconds with the player standing still; returns the stalker's cell after each frame.
fn stalker_cells(s: &mut GameSession, i: usize, secs: f32) -> Vec<CellId> {
    let still = PlayerInput::default();
    let frames = (secs / DT).round() as usize;
    (0..frames)
        .map(|_| {
            s.step(&still, DT);
            s.actors[i].pose.cell
        })
        .collect()
}

#[test]
fn stalker_does_not_push_into_the_arrival_side_of_a_one_way_door() {
    let mut b = WorldBuilder::new();
    let (a, bb, c, d) = (room(&mut b), room(&mut b), room(&mut b), room(&mut b));
    // A's east edge leads one way into B's west edge, which is still unlinked here, so B's
    // west edge becomes the `no_return` arrival side: B's straight way back to A is shut.
    b.link_one_way(a, 0, bb, 2, EdgeKind::Open, false, 0.0);
    assert!(b.edge(bb, 2).no_return);
    // The long way round: B north -> C, C west -> D, D south -> A.
    b.link(bb, 1, c, 3, EdgeKind::Open);
    b.link(c, 2, d, 0, EdgeKind::Open);
    b.link(d, 3, a, 1, EdgeKind::Open);
    let world = b.finish(LevelMeta::default());

    let (mut s, i) = session(world, a, bb);
    let cells = stalker_cells(&mut s, i, 6.0);
    assert_eq!(s.player.pose.cell, a, "the player stays in A");
    assert!(
        cells.contains(&c),
        "the stalker never left B through its north door (it pressed against the one-way \
         arrival side instead); last pose {:?}",
        s.actors[i].pose
    );
}

#[test]
fn stalker_does_not_take_a_vent() {
    // A corridor S, L1, L2, L3, P, and a vent from S's west edge straight into P's east edge.
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(5, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (sc, l3, pc) = (r.at(0, 0), r.at(3, 0), r.at(4, 0));
    b.link(sc, 2, pc, 0, EdgeKind::Vent);
    let world = b.finish(LevelMeta::default());

    let (mut s, i) = session(world, pc, sc);
    let cells = stalker_cells(&mut s, i, 8.0);
    let mut prev = sc;
    for (frame, &cell) in cells.iter().enumerate() {
        assert!(
            !((prev == sc && cell == pc) || (prev == pc && cell == sc)),
            "the stalker passed the vent at frame {frame}"
        );
        prev = cell;
    }
    assert!(
        cells.contains(&l3),
        "the stalker did not walk the corridor to L3 within 8 s; cells visited: {:?}",
        cells.iter().collect::<std::collections::BTreeSet<_>>()
    );
}

#[test]
fn stalker_still_walks_ordinary_doors() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta::default());

    let (mut s, i) = session(world, r.at(2, 0), r.at(0, 0));
    let cells = stalker_cells(&mut s, i, 5.0);
    assert!(
        cells.contains(&r.at(2, 0)),
        "the stalker did not reach the player's cell within 5 s; last pose {:?}",
        s.actors[i].pose
    );
}

/// A 3x1 open room; cell 2 holds a server rack (x 0.32..0.68, y 0.28..0.72), which fails
/// `can_walk`'s prop-entry test for the door from cell 1. The player stands in cell 2 at
/// (0.1, 0.5), in plain view west of the rack; a stalker in cell 1 sees them. The stalker walks
/// through that door (only `try_move` decides whether the prop lets it in) and catches them.
#[test]
fn stalker_steps_into_a_prop_cell_to_reach_a_seen_player() {
    use manifold_core::consts::prop;
    use manifold_core::view::GameStatus;
    use manifold_core::validate::can_walk;
    use manifold_gameplay::AiBehaviorState;

    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (c1, c2) = (r.at(1, 0), r.at(2, 0));
    b.cell_mut(c2).prop = prop::SERVER_RACK;
    b.cell_mut(c2).prop_seed = 0;
    let mut world = b.finish(LevelMeta::default());
    assert!(!can_walk(&world, c1, 0), "can_walk refuses the edge into the rack cell");
    world.meta.spawn = Pose::new(c2, 0.1, 0.5, std::f32::consts::PI);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let def = ActorSpawnDef::new("hunter", "stalker_ai", Pose::new(c1, 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    let mut chased = false;
    for _ in 0..(6.0 / DT) as usize {
        s.step(&PlayerInput::default(), DT);
        chased |= s.actors[i].ai_state == AiBehaviorState::Chase;
        if s.status != GameStatus::Playing {
            break;
        }
    }
    assert!(chased, "the stalker sees the player");
    assert_eq!(
        s.status,
        GameStatus::GameOver,
        "the stalker never caught the seen player; last pose {:?}",
        s.actors[i].pose
    );
}

/// An open 3x3 room; the middle cell C holds a server rack (x 0.32..0.68, y 0.28..0.72). The
/// stalker is in the north-middle cell N, the player stands still in the south-middle cell S,
/// hidden by the rack. The shortest walk N-C-S runs straight through the rack; the way round
/// (east or west side) is free. Returns the status, the stalker's state and pose after at most 10 s.
fn rack_room(
    tuning: manifold_core::world::StalkerTuning,
    investigate: bool,
) -> (manifold_core::view::GameStatus, manifold_gameplay::AiBehaviorState, Pose) {
    use manifold_core::consts::prop;
    use manifold_core::march::clear_line;
    use manifold_core::validate::can_walk;
    use manifold_core::view::GameStatus;
    use manifold_gameplay::AiBehaviorState;

    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (n, c, s_cell) = (r.at(1, 2), r.at(1, 1), r.at(1, 0));
    b.cell_mut(c).prop = prop::SERVER_RACK;
    b.cell_mut(c).prop_seed = 0;
    let mut world = b.finish(LevelMeta::default());
    assert!(!can_walk(&world, n, 3), "can_walk refuses N -> C");
    assert!(
        !clear_line(&world, s_cell, [0.5, 0.5, 0.7], [0.5, 2.5, 0.7]),
        "the rack hides the player"
    );
    world.meta.spawn = Pose::new(s_cell, 0.5, 0.5, std::f32::consts::FRAC_PI_2);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut def = ActorSpawnDef::new(
        "hunter",
        "stalker_ai",
        Pose::new(n, 0.5, 0.5, -std::f32::consts::FRAC_PI_2),
    );
    def.stalker = tuning;
    let i = s.spawn_actor_from_def(&def);
    if investigate {
        s.actors[i].ai_state = AiBehaviorState::Investigate;
        s.actors[i].ai_target_cell = Some(s_cell);
    }
    for _ in 0..(10.0 / DT) as usize {
        s.step(&PlayerInput::default(), DT);
        if s.status != GameStatus::Playing {
            break;
        }
    }
    (s.status, s.actors[i].ai_state, s.actors[i].pose)
}

/// A prop cell is entered only when it is the goal: on the way through, the route goes round it.
#[test]
fn investigating_stalker_goes_round_a_rack_on_its_route() {
    let (status, state, pose) =
        rack_room(manifold_core::world::StalkerTuning::default(), true);
    assert_eq!(
        status,
        manifold_core::view::GameStatus::GameOver,
        "state {state:?}, pose {pose:?}"
    );
}

#[test]
fn omniscient_stalker_goes_round_a_rack_on_its_route() {
    let t = manifold_core::world::StalkerTuning {
        omniscient: true,
        ..manifold_core::world::StalkerTuning::default()
    };
    let (status, state, pose) = rack_room(t, false);
    assert_eq!(
        status,
        manifold_core::view::GameStatus::GameOver,
        "state {state:?}, pose {pose:?}"
    );
}
