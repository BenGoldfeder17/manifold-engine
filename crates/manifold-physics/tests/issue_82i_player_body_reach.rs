//! The player-vs-body tests look for every body as far as its footprint reaches: a sphere or
//! cylinder whose radius plus the player's is above one cell is met from three steps away like a
//! long box, an ordinary crate or a small circle is still looked for within two steps only, and
//! `player_body_fully_seen` / `MAX_PLAYER_BODY_REACH` say which bodies the eight-step cap cuts
//! (#82).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{BODY_R, mat};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_physics::{
    CharacterPhysics, ColliderShape, MAX_PLAYER_BODY_REACH, MAX_PLAYER_BODY_STEPS, PhysicsWorld,
    RigidBody, player_body_fully_seen,
};

const H: f32 = 0.92;

fn unit_room(b: &mut WorldBuilder) -> u32 {
    b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0)
}

/// Three right turns that do not lead back: A north -> P, P east -> Q, Q south -> R. From A, R
/// (three steps) lands on K, A's real east neighbour. Returns (world, A, R).
fn three_turns() -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let a = unit_room(&mut b);
    let k = unit_room(&mut b);
    let p = unit_room(&mut b);
    let q = unit_room(&mut b);
    let r = unit_room(&mut b);
    b.link(a, 0, k, 2, EdgeKind::Open);
    b.link(a, 1, p, 3, EdgeKind::Open);
    b.link(p, 0, q, 2, EdgeKind::Open);
    b.link(q, 3, r, 1, EdgeKind::Open);
    let world = b.finish(LevelMeta { spawn: Pose::new(a, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (world, a, r)
}

/// One separation from a standing start (feet at 0, at rest).
fn separate(pw: &PhysicsWorld, world: &World, pose: Pose) -> Pose {
    let mut phys = CharacterPhysics::default();
    pw.separate_player_from_bodies(world, pose, &mut phys, BODY_R, H)
}

/// A 1.6 m crate (half 0.4 x 0.4 cells, reach 0.75 cells with BODY_R) stands in R itself: it is
/// another place and must not block the player in A, although R unfolds onto K beside it.
#[test]
fn ordinary_crate_three_steps_away_is_not_a_phantom() {
    let (world, a, r) = three_turns();
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        None,
        Pose::new(r, 0.2, 0.5, 0.0),
        0.0,
        ColliderShape::Box { half_extents: [0.4, 0.4, 0.4] },
    ));
    let player = Pose::new(a, 0.85, 0.5, 0.0);
    assert_eq!(separate(&pw, &world, player), player, "pushed by a 1.6 m crate in R, three steps away");
}

/// A boss hitbox of radius 1.0 cell (reach 1.18 with BODY_R) in cell (2, 1) of an open room
/// overlaps a player in cell (0, 0), three steps away, 1.02 cells from its centre.
#[test]
fn large_circle_three_steps_away_blocks() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(patch.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        Some("boss".into()),
        Pose::new(patch.at(2, 1), 0.01, 0.01, 0.0),
        0.0,
        ColliderShape::Cylinder { radius: 1.0, height: 1.2 },
    ));
    let player = Pose::new(patch.at(0, 0), 0.99, 0.99, 0.0);
    let out = separate(&pw, &world, player);
    assert_eq!(out.cell, player.cell);
    // Pushed away from the hitbox (towards -x, -y) by about 1.18 - 1.02 = 0.16.
    assert!(out.x < player.x - 0.1, "not pushed by an overlapping hitbox three steps away: {out:?}");
    assert!(out.y < player.y, "{out:?}");
}

/// An actor cylinder of the largest automatic radius (0.34, reach 0.52) in R is still looked for
/// within two steps only, so it is no phantom either.
#[test]
fn small_circles_keep_two_steps() {
    let (world, a, r) = three_turns();
    let shape = ColliderShape::Cylinder { radius: 0.34, height: 1.0 };
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(0, None, Pose::new(r, 0.2, 0.5, 0.0), 0.0, shape));
    let player = Pose::new(a, 0.85, 0.5, 0.0);
    assert_eq!(separate(&pw, &world, player), player, "pushed by a cylinder in R, three steps away");
    assert!(player_body_fully_seen(&shape, BODY_R));
}

/// `player_body_fully_seen` agrees with the step bound and the cap.
#[test]
fn max_reach_matches_the_steps() {
    let square = |reach: f32| {
        let h = (reach - BODY_R) / std::f32::consts::SQRT_2;
        ColliderShape::Box { half_extents: [h, h, 0.5] }
    };
    for i in 50..=600 {
        let r = i as f32 * 0.01;
        let steps = (2.0 * r.ceil()).min((r * std::f32::consts::SQRT_2).floor() + 2.0);
        let expected = steps <= MAX_PLAYER_BODY_STEPS as f32;
        assert_eq!(player_body_fully_seen(&square(r), BODY_R), expected, "reach {r}");
    }
    assert!(player_body_fully_seen(&square(MAX_PLAYER_BODY_REACH - 1e-3), BODY_R));
    assert!(!player_body_fully_seen(&square(MAX_PLAYER_BODY_REACH + 1e-3), BODY_R));
    // Circles use their radius; bad sizes are never fully seen.
    let circle = |radius: f32| ColliderShape::Sphere { radius };
    assert!(player_body_fully_seen(&circle(MAX_PLAYER_BODY_REACH - BODY_R - 1e-3), BODY_R));
    assert!(!player_body_fully_seen(&circle(MAX_PLAYER_BODY_REACH - BODY_R + 1e-3), BODY_R));
    assert!(!player_body_fully_seen(&circle(f32::NAN), BODY_R));
    assert!(!player_body_fully_seen(&circle(f32::INFINITY), BODY_R));
    assert!(!player_body_fully_seen(
        &ColliderShape::Box { half_extents: [f32::INFINITY, 0.1, 0.1] },
        BODY_R
    ));
}
