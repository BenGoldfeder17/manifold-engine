//! `PhysicsWorld::separate_npc_from_bodies`: bodies with `RigidBody::blocks_npcs` stop NPCs (a
//! box by its turned footprint, spheres and cylinders by a circle), opt-in per body.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, WALL_T, mat};
use manifold_core::motion::Body as MotionBody;
use manifold_core::topo::Xf;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_physics::{BodyId, ColliderShape, NpcSeparation, PhysicsWorld, RigidBody};

/// The NPC's hitbox radius and height, and the body it walks with.
const R: f32 = 0.2;
const H: f32 = 0.95;
const WALK: MotionBody = MotionBody { radius: BODY_R * 0.85, height: BODY_H };
const TOL: f32 = 1e-4;

/// A 5x5 open-sky room: a pose in cell `(cx, cy)` lies at `(cx + x, cy + y)` in one frame.
fn open_room() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(5, 5, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(patch.at(2, 2), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (world, patch)
}

fn global(patch: &Patch, pose: Pose) -> [f32; 2] {
    let (cx, cy) = patch.xy(pose.cell);
    [cx as f32 + pose.x, cy as f32 + pose.y]
}

/// A static body in the middle of the centre cell (global 2.5, 2.5) that stops NPCs.
fn wall(patch: &Patch, shape: ColliderShape, yaw: f32) -> RigidBody {
    let mut b = RigidBody::static_hitbox(0, Some("wall".into()), Pose::new(patch.at(2, 2), 0.5, 0.5, yaw), 0.0, shape);
    b.blocks_npcs = true;
    b
}

fn slab() -> ColliderShape {
    ColliderShape::Box { half_extents: [0.1, 0.4, 0.6] }
}

fn separate(pw: &PhysicsWorld, world: &World, pose: Pose, z: f32, own: Option<BodyId>) -> NpcSeparation {
    pw.separate_npc_from_bodies(world, pose, z, R, H, WALK, own)
}

#[test]
fn bodies_do_not_stop_npcs_unless_asked_to() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let body = RigidBody::static_hitbox(0, None, Pose::new(patch.at(2, 2), 0.5, 0.5, 0.0), 0.0, slab());
    assert!(!body.blocks_npcs, "the default keeps NPCs walking through bodies");
    let id = pw.add_body(body);
    assert!(!pw.any_body_blocks_npcs());
    let inside = Pose::new(patch.at(2, 2), 0.45, 0.5, 0.3);
    assert_eq!(
        separate(&pw, &world, inside, 0.0, None),
        NpcSeparation { pose: inside, blocked_by: None, xf: Xf::IDENTITY }
    );

    assert!(pw.set_body_blocks_npcs(id, true));
    assert!(!pw.set_body_blocks_npcs(id + 100, true), "no such body");
    assert!(pw.any_body_blocks_npcs());
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, Some(id));
    assert!(pw.set_body_blocks_npcs(id, false));
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, None);
}

#[test]
fn a_box_pushes_an_npc_out_of_its_footprint() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(wall(&patch, slab(), 0.0));

    // Overlapping the west face (x 2.4) by 0.1: pushed straight west until it touches.
    let out = separate(&pw, &world, Pose::new(patch.at(2, 2), 0.3, 0.6, 0.7), 0.0, None);
    assert_eq!(out.blocked_by, Some(id));
    let g = global(&patch, out.pose);
    assert!((g[0] - (2.4 - R)).abs() < TOL, "x {}", g[0]);
    assert!((g[1] - 2.6).abs() < TOL, "it keeps its place along the face: y {}", g[1]);
    assert_eq!(out.pose.yaw, 0.7, "the heading is kept");
    assert_eq!(out.xf, Xf::IDENTITY);

    // Just touching, or clear of it: not blocked, not moved.
    let clear = Pose::new(patch.at(2, 2), 0.19, 0.6, 0.0);
    assert_eq!(
        separate(&pw, &world, clear, 0.0, None),
        NpcSeparation { pose: clear, blocked_by: None, xf: Xf::IDENTITY }
    );
    // Past the box's end (its half width is 0.4, so it ends at y 2.9): free.
    let past = Pose::new(patch.at(2, 3), 0.45, 0.15, 0.0);
    assert_eq!(separate(&pw, &world, past, 0.0, None).blocked_by, None);

    // Turned a quarter, the box's long side lies east-west: the same spot is inside it no more,
    // and a spot north of its centre is pushed north.
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(wall(&patch, slab(), std::f32::consts::FRAC_PI_2));
    assert_eq!(separate(&pw, &world, Pose::new(patch.at(2, 2), 0.3, 0.85, 0.0), 0.0, None).blocked_by, None);
    let out = separate(&pw, &world, Pose::new(patch.at(2, 2), 0.3, 0.7, 0.0), 0.0, None);
    assert_eq!(out.blocked_by, Some(id));
    let g = global(&patch, out.pose);
    assert!((g[1] - (2.6 + R)).abs() < TOL && (g[0] - 2.3).abs() < TOL, "{g:?}");
}

#[test]
fn a_cylinder_pushes_an_npc_out_of_its_circle() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(wall(&patch, ColliderShape::Cylinder { radius: 0.35, height: 1.0 }, 0.0));
    let out = separate(&pw, &world, Pose::new(patch.at(2, 2), 0.5, 0.1, 0.0), 0.0, None);
    assert_eq!(out.blocked_by, Some(id));
    let g = global(&patch, out.pose);
    assert!((g[0] - 2.5).abs() < TOL && (g[1] - (2.5 - 0.35 - R)).abs() < TOL, "{g:?}");
    assert!(g[1] < 2.0, "pushed into the cell to the south");
    assert_eq!(out.pose.cell, patch.at(2, 1));
}

#[test]
fn a_body_in_the_next_cell_is_seen() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    // The slab's west face is at x 2.4; an NPC in the cell west of it, 0.05 from the shared
    // edge, cannot reach it. A wider slab (west face at x 2.1) does.
    pw.add_body(wall(&patch, slab(), 0.0));
    let npc = Pose::new(patch.at(1, 2), 0.95, 0.5, 0.0);
    assert_eq!(separate(&pw, &world, npc, 0.0, None).blocked_by, None);
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(wall(&patch, ColliderShape::Box { half_extents: [0.4, 0.4, 0.6] }, 0.0));
    let out = separate(&pw, &world, npc, 0.0, None);
    assert_eq!(out.blocked_by, Some(id));
    assert!((global(&patch, out.pose)[0] - (2.1 - R)).abs() < TOL);
}

#[test]
fn height_decides_who_passes() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    // A low wall, 0.2 high: the player would step onto it, an NPC on the floor is stopped.
    let id = pw.add_body(wall(&patch, ColliderShape::Box { half_extents: [0.1, 0.4, 0.1] }, 0.0));
    let inside = Pose::new(patch.at(2, 2), 0.45, 0.5, 0.0);
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, Some(id));
    // A hovering NPC with its feet at or above the top flies over it.
    assert_eq!(separate(&pw, &world, inside, 0.2, None).blocked_by, None);
    assert_eq!(separate(&pw, &world, inside, 0.19, None).blocked_by, Some(id));
    // A body hanging above the NPC's head does not stop it.
    let mut high = wall(&patch, slab(), 0.0);
    high.z = H + 0.01;
    let mut pw = PhysicsWorld::new();
    pw.add_body(high);
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, None);
}

#[test]
fn own_hitbox_debris_and_the_carried_body_never_block() {
    let (world, patch) = open_room();
    let inside = Pose::new(patch.at(2, 2), 0.45, 0.5, 0.0);

    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(wall(&patch, slab(), 0.0));
    assert_eq!(separate(&pw, &world, inside, 0.0, Some(id)).blocked_by, None, "its own hitbox");
    assert_eq!(separate(&pw, &world, inside, 0.0, Some(id + 1)).blocked_by, Some(id));

    pw.carried_body = Some(id);
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, None, "the carried body");

    let mut pw = PhysicsWorld::new();
    let mut shard = RigidBody::debris_shard(0, Pose::new(patch.at(2, 2), 0.5, 0.5, 0.0), 0.0, [0.0; 3], 0.2, 5.0);
    shard.blocks_npcs = true;
    pw.add_body(shard);
    assert!(!pw.any_body_blocks_npcs());
    assert_eq!(separate(&pw, &world, inside, 0.0, None).blocked_by, None, "debris");
}

#[test]
fn the_deepest_body_is_reported_and_walls_hold_the_push() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let shallow = pw.add_body(wall(&patch, ColliderShape::Cylinder { radius: 0.1, height: 1.0 }, 0.0));
    let mut deep = wall(&patch, ColliderShape::Cylinder { radius: 0.1, height: 1.0 }, 0.0);
    deep.pose.x = 0.2;
    let deep = pw.add_body(deep);
    // 0.05 from `deep`, 0.25 from `shallow`: both overlap (reach 0.3), `deep` more.
    let out = separate(&pw, &world, Pose::new(patch.at(2, 2), 0.25, 0.5, 0.0), 0.0, None);
    assert_eq!(out.blocked_by, Some(deep));
    assert_ne!(out.blocked_by, Some(shallow));

    // A slab right in front of the room's west wall, the NPC between them: the push toward the
    // wall stops at the wall, as walking into it would.
    let mut pw = PhysicsWorld::new();
    let mut b = RigidBody::static_hitbox(0, None, Pose::new(patch.at(0, 2), 0.5, 0.5, 0.0), 0.0, slab());
    b.blocks_npcs = true;
    let id = pw.add_body(b);
    let out = separate(&pw, &world, Pose::new(patch.at(0, 2), 0.3, 0.5, 0.0), 0.0, None);
    assert_eq!(out.blocked_by, Some(id));
    assert_eq!(out.pose.cell, patch.at(0, 2));
    assert!(out.pose.x >= WALL_T + WALK.radius - TOL, "not pushed into the wall: x {}", out.pose.x);
}
