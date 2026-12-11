//! Rigid bodies stop at the arrival side of a one-way portal (`Edge::no_return`) like at a wall,
//! and cross the departure side; shots keep crossing the arrival side, like rays.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{
    ColliderShape, DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, PhysicsWorld, Projectile, RigidBody,
};

const DT: f32 = 1.0 / 60.0;

fn room(b: &mut WorldBuilder, w: u32) -> Patch {
    b.euclidean_room(w, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// Rooms A and B (3x1 each) with a one-way portal from A's east end into B's west end, and a
/// separate 1x1 room C where the player probe stands, out of every body's way.
fn world() -> (World, Patch, Patch, CellId) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3);
    let bp = room(&mut b, 3);
    let c = room(&mut b, 1).at(0, 0);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(c, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    assert!(world.cell(bp.at(0, 0)).edges[2].no_return);
    (world, a, bp, c)
}

fn ball(cell: CellId, x: f32, vx: f32) -> RigidBody {
    let mut body = RigidBody::dynamic_prop(
        0,
        None,
        Pose::new(cell, x, 0.5, 0.0),
        0.0,
        ColliderShape::Sphere { radius: 0.15 },
        2.0,
        0.3,
    );
    // No rolling friction or damping, so the roll is decided by walls and portals alone.
    body.friction = 0.0;
    body.linear_damping = 0.0;
    body.vel = [vx, 0.0, 0.0];
    body
}

/// Step the physics world for `secs` with the player probe in room C; calls `each` after every
/// frame.
fn run(pw: &mut PhysicsWorld, world: &World, c: CellId, secs: f32, mut each: impl FnMut(&PhysicsWorld)) {
    for _ in 0..(secs / DT).round() as usize {
        pw.step(world, Pose::new(c, 0.5, 0.5, 0.0), 0.0, [0.0; 3], 0.18, 0.92, DT);
        each(pw);
    }
}

#[test]
fn rolling_body_stops_at_the_arrival_side() {
    let (world, _a, bp, c) = world();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(ball(bp.at(0, 0), 0.5, -2.0));
    let mut min_x = f32::MAX;
    run(&mut pw, &world, c, 1.0, |pw| {
        let b = pw.bodies.iter().find(|b| b.id == id).unwrap();
        assert!(
            bp.contains(b.pose.cell),
            "the body rolled back through the arrival side into cell {} at x = {}",
            b.pose.cell,
            b.pose.x
        );
        if b.pose.cell == bp.at(0, 0) {
            min_x = min_x.min(b.pose.x);
        }
    });
    let b = pw.bodies.iter().find(|b| b.id == id).unwrap();
    assert!(min_x < 0.1, "the body reached the doorway, closest x = {min_x}");
    assert!(
        b.vel[0] >= 0.0,
        "its velocity across the edge turned round or stopped: {:?}",
        b.vel
    );
}

#[test]
fn body_crosses_the_departure_side() {
    let (world, a, bp, c) = world();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(ball(a.at(2, 0), 0.5, 2.0));
    run(&mut pw, &world, c, 1.0, |_| {});
    let b = pw.bodies.iter().find(|b| b.id == id).unwrap();
    assert!(
        bp.contains(b.pose.cell),
        "the body rolls from A into B, ended in cell {} at x = {}",
        b.pose.cell,
        b.pose.x
    );
}

#[test]
fn shot_crosses_the_arrival_side() {
    let (world, a, bp, c) = world();
    let mut pw = PhysicsWorld::new();
    pw.spawn_projectile(Projectile {
        id: 0,
        owner_id: "turret".into(),
        pose: Pose::new(bp.at(1, 0), 0.5, 0.5, std::f32::consts::PI),
        z: 1.0,
        vel: [-6.0, 0.0, 0.0],
        radius: 0.05,
        gravity_scale: 0.0,
        damage: 10.0,
        bounces_left: 0,
        restitution: 0.2,
        explosion_radius: 0.0,
        explosion_force: 0.0,
        explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
        explosion_splash_damage: DEFAULT_SPLASH_DAMAGE,
        lifetime: 3.0,
        color: [1.0, 0.2, 0.1],
        tag: "test_bolt".into(),
    });
    // 0.35 s at 6 cells/s: 2.1 cells west, from the middle of B's second cell into A's middle.
    run(&mut pw, &world, c, 0.35, |_| {});
    assert_eq!(pw.projectiles.len(), 1, "the shot is still flying");
    let p = &pw.projectiles[0];
    assert!(
        a.contains(p.pose.cell),
        "the shot crosses the arrival side into A, is in cell {} at x = {}",
        p.pose.cell,
        p.pose.x
    );
}
