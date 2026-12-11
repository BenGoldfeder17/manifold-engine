//! The player and split-screen guests stop at the arrival side of a one-way portal
//! (`Edge::no_return`): they walk from `from` into `to` but not back, and slide along the
//! doorway as along a wall.

use std::f32::consts::{FRAC_PI_4, PI};

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn run(s: &mut GameSession, input: &PlayerInput, secs: f32) {
    for _ in 0..(secs / DT).round() as usize {
        s.step(input, DT);
    }
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn forward() -> PlayerInput {
    PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    }
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

fn meta(spawn: CellId) -> LevelMeta {
    LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(spawn, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    }
}

/// Rooms A and B (3x1 each, floor 0), not connected; the player stands in A's middle cell
/// facing east.
fn two_rooms() -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 1);
    let world = b.finish(meta(a.at(1, 0)));
    (world, a, bp)
}

/// Walk east from A into B, then turn round (yaw PI) and walk west for 3 s; asserts the player
/// stays in B, pressed against the arrival edge.
fn walk_in_and_try_back(s: &mut GameSession, a: &Patch, bp: &Patch) {
    run(s, &forward(), 2.5);
    assert!(
        bp.contains(s.player.pose.cell),
        "the player walks through into B, is in cell {}",
        s.player.pose.cell
    );
    s.player.pose.yaw = PI;
    run(s, &forward(), 3.0);
    let p = s.player.pose;
    assert!(
        !a.contains(p.cell),
        "the player walked back through the arrival side into A (cell {}, x = {})",
        p.cell,
        p.x
    );
    assert_eq!(p.cell, bp.at(0, 0), "the player stays in B's first cell: {p:?}");
    assert!(p.x < 0.1, "the player walked up to the arrival edge, not stopped short: {p:?}");
}

#[test]
fn player_cannot_walk_back_through_a_runtime_one_way_portal() {
    let (world, a, bp) = two_rooms();
    let mut s = session(world);
    run(&mut s, &idle(), 0.5);
    s.open_one_way_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    assert!(s.world.cell(bp.at(0, 0)).edges[2].no_return);
    walk_in_and_try_back(&mut s, &a, &bp);
}

#[test]
fn player_cannot_walk_back_through_a_built_one_way_link() {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 1);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let mut s = session(b.finish(meta(a.at(1, 0))));
    run(&mut s, &idle(), 0.5);
    walk_in_and_try_back(&mut s, &a, &bp);
}

#[test]
fn guest_cannot_walk_back() {
    // Player 0 waits in a separate 1x1 room C; the guest does the walk.
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 1);
    let c = room(&mut b, 1, 1).at(0, 0);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let mut s = session(b.finish(meta(c)));
    let g = s.add_guest(Pose::new(a.at(1, 0), 0.5, 0.5, 0.0)).unwrap();
    let walk = [idle(), forward()];
    for _ in 0..(2.5 / DT).round() as usize {
        s.step_players(&walk, DT);
    }
    assert!(
        bp.contains(s.player(g).pose.cell),
        "the guest walks through into B, is in cell {}",
        s.player(g).pose.cell
    );
    s.player_mut(g).pose.yaw = PI;
    for _ in 0..(3.0 / DT).round() as usize {
        s.step_players(&walk, DT);
    }
    let p = s.player(g).pose;
    assert_eq!(p.cell, bp.at(0, 0), "the guest stays in B's first cell: {p:?}");
    assert!(p.x < 0.1, "the guest walked up to the arrival edge: {p:?}");
    assert_eq!(s.player.pose.cell, c, "player 0 stayed in C");
}

#[test]
fn player_slides_along_the_arrival_side() {
    // B is 3x3; the one-way portal arrives on the west edge of B's middle row, open over the
    // whole edge (a door's jambs would stop the slide). The player stands in that cell and walks
    // north-west, at 45 degrees into the arrival edge.
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 3);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 1), 2, EdgeKind::Open, false, 0.0);
    let mut s = session(b.finish(meta(bp.at(0, 1))));
    run(&mut s, &idle(), 0.5);
    assert_eq!(s.player.pose.cell, bp.at(0, 1));
    // Start low in the cell, so the player meets the edge well below the row above (whose west
    // edge is a plain wall).
    s.player.pose.x = 0.3;
    s.player.pose.y = 0.15;
    s.player.pose.yaw = PI - FRAC_PI_4;
    let mut touched_at: Option<f32> = None;
    for _ in 0..(1.0 / DT).round() as usize {
        s.step(&forward(), DT);
        let p = s.player.pose;
        assert!(
            p.cell == bp.at(0, 1) || p.cell == bp.at(0, 2),
            "the player stays in B's west column, is in cell {} at {p:?}",
            p.cell
        );
        if touched_at.is_none() && p.cell == bp.at(0, 1) && p.x < 0.1 {
            touched_at = Some(p.y);
        }
    }
    let y_touch = touched_at.expect("the player reached the arrival edge");
    let p = s.player.pose;
    // Position along the edge, in B's middle row's chart (one row up adds 1).
    let along = if p.cell == bp.at(0, 2) { p.y + 1.0 } else { p.y };
    assert!(
        along > y_touch + 0.2,
        "the player slid along the edge from y = {y_touch} to {along}: {p:?}"
    );
}

#[test]
fn walking_forward_through_still_works() {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 1);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let mut s = session(b.finish(meta(a.at(1, 0))));
    run(&mut s, &idle(), 0.5);
    run(&mut s, &forward(), 1.5);
    let p = s.player.pose;
    assert!(bp.contains(p.cell), "the player walks from A into B, is in cell {} at {p:?}", p.cell);
    assert!(p.yaw.sin().abs() < 1e-4 && p.yaw.cos() > 0.0, "yaw carried unchanged (east): {p:?}");
    assert!(!p.mirror);
}

#[test]
fn a_two_way_opening_made_one_way_and_closed_again_is_walkable() {
    // A and B already linked both ways by a door; the one-way portal on that pair keeps the link
    // and only marks B's side as the arrival side.
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 1);
    let bp = room(&mut b, 3, 1);
    b.link(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door);
    let mut s = session(b.finish(meta(a.at(1, 0))));
    run(&mut s, &idle(), 0.5);
    let h = s
        .open_one_way_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    walk_in_and_try_back(&mut s, &a, &bp);

    s.close_portal(h).unwrap();
    assert!(!s.world.cell(bp.at(0, 0)).edges[2].no_return, "no no_return left over");
    run(&mut s, &forward(), 2.0);
    assert!(
        a.contains(s.player.pose.cell),
        "after close_portal the player walks back through the two-way door, is in cell {}",
        s.player.pose.cell
    );
}
