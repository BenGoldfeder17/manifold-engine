//! Pins down the collision between the player and physics bodies (issue 28, collision half):
//! the player cannot walk through a static body or a kinematic hitbox, is not blocked above the
//! body's top, and can stand on it.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_physics::{
    CharacterMoveCmd, CharacterPhysics, ColliderShape, PhysicsWorld, RigidBody,
    step_character_physics_ex,
};

const DT: f32 = 1.0 / 60.0;
const R: f32 = 0.18;
const H: f32 = 0.92;

/// One open-sky cell, 1 cell wide: bodies and the player share its chart.
fn room() -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta::default())
}

fn cylinder(radius: f32, height: f32) -> ColliderShape {
    ColliderShape::Cylinder { radius, height }
}

/// Walk east from `x0` for `secs` with the physics world's separation applied every frame, like
/// `GameSession::step` does; returns the final pose and character state.
fn walk_east(pw: &mut PhysicsWorld, world: &World, x0: f32, z0: f32, secs: f32) -> (Pose, CharacterPhysics) {
    let mut pose = Pose::new(0, x0, 0.5, 0.0);
    let mut phys = CharacterPhysics {
        z: z0,
        grounded: z0 == 0.0,
        ..CharacterPhysics::default()
    };
    let cmd = CharacterMoveCmd {
        wish_vel_xy: [2.0, 0.0],
        radius: R,
        ..CharacterMoveCmd::default()
    };
    for _ in 0..(secs / DT) as usize {
        let (env, _) = pw.sample_player_environment(world, pose, phys.z, R, H, DT);
        pose = step_character_physics_ex(world, pose, &mut phys, &cmd, &env, DT).pose;
        pose = pw.separate_player_from_bodies(world, pose, &mut phys, R, H);
    }
    (pose, phys)
}

#[test]
fn the_player_cannot_walk_through_a_static_body() {
    let world = room();
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        Some("pillar".into()),
        Pose::new(0, 0.7, 0.5, 0.0),
        0.0,
        cylinder(0.1, 1.2),
    ));
    let (pose, _) = walk_east(&mut pw, &world, 0.3, 0.0, 3.0);
    assert!(
        pose.x <= 0.7 - 0.1 - R + 0.01,
        "stopped in front of the body, ended at x={}",
        pose.x
    );
    // Control: without the body the player walks on past x = 1.
    let (free, _) = walk_east(&mut PhysicsWorld::new(), &world, 0.3, 0.0, 3.0);
    assert!(free.x > 0.7, "control walked to x={}", free.x);
}

#[test]
fn a_kinematic_hitbox_moving_into_the_player_pushes_them_out() {
    let world = room();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(RigidBody::static_hitbox(
        0,
        Some("npc:walker".into()),
        Pose::new(0, 0.9, 0.5, 0.0),
        0.0,
        cylinder(0.2, 0.95),
    ));
    let mut phys = CharacterPhysics::default();
    let mut pose = Pose::new(0, 0.5, 0.5, 0.0);
    // The session moves an NPC's hitbox by writing its pose; walk it westwards through the player.
    for i in 0..80 {
        pw.body_mut(id).unwrap().pose.x = 0.9 - i as f32 * 0.003;
        pose = pw.separate_player_from_bodies(&world, pose, &mut phys, R, H);
        let d = (pose.x - pw.body(id).unwrap().pose.x).abs();
        assert!(d >= R + 0.2 - 0.01, "frame {i}: overlap, distance {d}");
    }
    assert!(pose.x < 0.5, "the player was pushed west, x={}", pose.x);
}

#[test]
fn the_player_is_not_blocked_above_the_top_of_a_body() {
    let world = room();
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        Some("pillar".into()),
        Pose::new(0, 0.6, 0.5, 0.0),
        0.0,
        cylinder(0.12, 0.6),
    ));
    // Feet above the top (0.6): not pushed even when the cylinders overlap in plan.
    let mut phys = CharacterPhysics {
        z: 0.7,
        grounded: false,
        ..CharacterPhysics::default()
    };
    let pose = Pose::new(0, 0.6, 0.5, 0.0);
    assert_eq!(pw.separate_player_from_bodies(&world, pose, &mut phys, R, H), pose);
}

#[test]
fn the_player_can_land_and_stand_on_a_body() {
    let world = room();
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        Some("pillar".into()),
        Pose::new(0, 0.6, 0.5, 0.0),
        0.0,
        cylinder(0.12, 0.6),
    ));
    let mut pose = Pose::new(0, 0.6, 0.5, 0.0);
    let mut phys = CharacterPhysics {
        z: 1.2,
        grounded: false,
        ..CharacterPhysics::default()
    };
    let cmd = CharacterMoveCmd {
        radius: R,
        ..CharacterMoveCmd::default()
    };
    for _ in 0..120 {
        let (env, _) = pw.sample_player_environment(&world, pose, phys.z, R, H, DT);
        pose = step_character_physics_ex(&world, pose, &mut phys, &cmd, &env, DT).pose;
        pose = pw.separate_player_from_bodies(&world, pose, &mut phys, R, H);
    }
    assert!(phys.grounded, "standing on the body");
    assert!((phys.z - 0.6).abs() < 0.02, "feet on the top (0.6), z={}", phys.z);
    assert!((pose.x - 0.6).abs() < 0.01, "not pushed off sideways, x={}", pose.x);
}
