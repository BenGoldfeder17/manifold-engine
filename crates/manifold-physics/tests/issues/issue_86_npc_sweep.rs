//! `PhysicsWorld::sweep_npc_against_bodies`: an NPC's long step is retraced in pieces, so a thin
//! body that stops NPCs is not jumped over; `PhysicsWorld::npc_blockers` gathers the blocking
//! bodies once for many NPCs.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, mat};
use manifold_core::motion::Body as MotionBody;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_physics::{BodyId, ColliderShape, NpcSeparation, PhysicsWorld, RigidBody};
use std::f32::consts::{PI, TAU};

const R: f32 = 0.2;
const H: f32 = 0.95;
const WALK: MotionBody = MotionBody { radius: BODY_R * 0.85, height: BODY_H };
const TOL: f32 = 1e-3;

/// A 7x3 open room: a pose in cell `(cx, cy)` lies at `(cx + x, cy + y)` in one frame.
fn open_room() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(7, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(patch.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (world, patch)
}

fn global(patch: &Patch, pose: Pose) -> [f32; 2] {
    let (cx, cy) = patch.xy(pose.cell);
    [cx as f32 + pose.x, cy as f32 + pose.y]
}

fn at(patch: &Patch, x: f32, y: f32) -> Pose {
    let (cx, cy) = (x.floor(), y.floor());
    Pose::new(patch.at(cx as u32, cy as u32), x - cx, y - cy, 0.0)
}

/// A static blocking body at global `(x, y)`.
fn blocker(patch: &Patch, x: f32, y: f32, shape: ColliderShape) -> RigidBody {
    let mut b = RigidBody::static_hitbox(0, None, at(patch, x, y), 0.0, shape);
    b.blocks_npcs = true;
    b
}

/// A wall across the room at x 3.5, `2 * half` thick.
fn thin_wall(patch: &Patch, half: f32) -> RigidBody {
    blocker(patch, 3.5, 1.5, ColliderShape::Box { half_extents: [half, 1.5, 0.6] })
}

fn sweep(pw: &PhysicsWorld, world: &World, from: Pose, to: Pose, own: Option<BodyId>) -> NpcSeparation {
    pw.sweep_npc_against_bodies(world, &pw.npc_blockers(), from, to, 0.0, R, H, WALK, own)
}

#[test]
fn a_long_step_does_not_jump_a_thin_wall() {
    let (world, patch) = open_room();
    for half in [0.15f32, 0.05, 0.005] {
        let mut pw = PhysicsWorld::new();
        let id = pw.add_body(thin_wall(&patch, half));
        // Resting against the east face, then one 0.4 or 0.9 cell step west: at the end of
        // either the centre is beyond the wall's middle, where a test of that place alone
        // pushes the NPC out of the far side.
        let rest = 3.5 + half + R;
        for len in [0.4f32, 0.9] {
            let from = at(&patch, rest, 1.5);
            let to = at(&patch, rest - len, 1.5);
            let alone = pw.separate_npc_from_bodies(&world, to, 0.0, R, H, WALK, None);
            assert!(global(&patch, alone.pose)[0] < 3.5, "the premise: the end place alone is on the far side");

            let out = sweep(&pw, &world, from, to, None);
            assert_eq!(out.blocked_by, Some(id), "half {half}, step {len}");
            let g = global(&patch, out.pose);
            assert!((g[0] - rest).abs() < TOL, "held at the face it came from: x {} (half {half}, step {len})", g[0]);
            assert!((g[1] - 1.5).abs() < TOL);
        }
        // From a cell away, across a cell border, at an angle: stopped at the face, and the part
        // of the step along the wall is kept.
        let from = at(&patch, 4.3, 1.2);
        let to = at(&patch, 3.1, 1.8);
        let out = sweep(&pw, &world, from, to, None);
        assert_eq!(out.blocked_by, Some(id));
        let g = global(&patch, out.pose);
        assert!((g[0] - rest).abs() < TOL, "x {} (half {half})", g[0]);
        assert!((g[1] - 1.8).abs() < 0.02, "it slid along the wall: y {}", g[1]);
        assert_eq!(out.pose.cell, patch.at(3, 1));
    }
}

/// Two 1x1 open-sky rooms A and C, A's east edge glued to `c_edge` of C.
fn two_rooms(c_edge: u8, flip: bool) -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
    let c = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
    b.link_ex(a, 0, c, c_edge, EdgeKind::Open, flip, 0.0);
    (b.finish(LevelMeta { spawn: Pose::new(a, 0.5, 0.5, 0.0), ..LevelMeta::default() }), a, c)
}

fn same_angle(a: f32, b: f32) -> bool {
    ((a - b + PI).rem_euclid(TAU) - PI).abs() < 1e-3
}

#[test]
fn a_long_step_through_a_turned_or_mirrored_portal_is_retraced() {
    let half = 0.05;
    // Rotated: A east to C south, (u, v) of C is (1 + v, 1 - u) in A; the wall runs along C's x,
    // so it stands across A's corridor at A x 1.5. Mirrored: A east to C west, flipped, (u, v)
    // of C is (1 + u, 1 - v) in A; the wall runs along C's y.
    let cases = [
        ("rotated", 3u8, false, [0.5f32, half], [0.5f32, 0.6f32], [0.5f32, 0.5 - half - R], 0.5f32),
        ("mirrored", 2, true, [half, 0.5], [0.6, 0.6], [0.5 - half - R, 0.6], 0.4),
    ];
    for (name, c_edge, flip, half_xy, to_xy, held_xy, from_y) in cases {
        let (world, a, c) = two_rooms(c_edge, flip);
        let mut pw = PhysicsWorld::new();
        let shape = ColliderShape::Box { half_extents: [half_xy[0], half_xy[1], 0.6] };
        let mut wall = RigidBody::static_hitbox(0, None, Pose::new(c, 0.5, 0.5, 0.0), 0.0, shape);
        wall.blocks_npcs = true;
        let id = pw.add_body(wall);

        // Walking east in A: 0.85 cells, ending in C past the wall's middle.
        let from = Pose::new(a, 0.75, from_y, 0.0);
        let mut to = Pose::new(c, to_xy[0], to_xy[1], if flip { -0.3 } else { 1.2 });
        to.mirror = flip;
        let alone = pw.separate_npc_from_bodies(&world, to, 0.0, R, H, WALK, None);
        assert_eq!(alone.pose.cell, c);
        assert!(
            (alone.pose.x - held_xy[0]).abs() + (alone.pose.y - held_xy[1]).abs() > 0.3,
            "{name}: the premise: the end place alone is pushed out of the far side ({:?})",
            alone.pose
        );

        let out = sweep(&pw, &world, from, to, None);
        assert_eq!(out.blocked_by, Some(id), "{name}");
        assert_eq!(out.pose.cell, c, "{name}");
        assert!(
            (out.pose.x - held_xy[0]).abs() < TOL && (out.pose.y - held_xy[1]).abs() < TOL,
            "{name}: held at the near face {held_xy:?}, got {:?}",
            out.pose
        );
        // Same chart as `to`: heading and handedness carried unchanged.
        assert!(same_angle(out.pose.yaw, to.yaw), "{name}: yaw {} for {}", out.pose.yaw, to.yaw);
        assert_eq!(out.pose.mirror, to.mirror, "{name}");
        assert!(same_angle(out.xf.yaw(0.7), 0.7) && !out.xf.mirror, "{name}: {:?}", out.xf);
    }
}

#[test]
fn a_step_round_a_loop_of_cells_is_retraced_the_short_way() {
    // Two cells in a ring: (1, 0)'s east edge is glued to (0, 0)'s west edge, so (0, 0) lies
    // both west and east of (1, 0). The NPC walks 0.6 west from (1, 0) into (0, 0), where a thin
    // wall stands at x 0.8: going round the other way would be 1.4 cells east.
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (west, east) = (patch.at(0, 0), patch.at(1, 0));
    b.link(east, 0, west, 2, EdgeKind::Open);
    let world = b.finish(LevelMeta { spawn: Pose::new(west, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut pw = PhysicsWorld::new();
    let shape = ColliderShape::Box { half_extents: [0.02, 0.5, 0.6] };
    let mut wall = RigidBody::static_hitbox(0, None, Pose::new(west, 0.8, 0.5, 0.0), 0.0, shape);
    wall.blocks_npcs = true;
    let id = pw.add_body(wall);

    let from = Pose::new(east, 0.3, 0.5, PI);
    let to = Pose::new(west, 0.7, 0.5, PI);
    assert!(pw.separate_npc_from_bodies(&world, to, 0.0, R, H, WALK, None).pose.x < 0.6, "the premise");
    let out = sweep(&pw, &world, from, to, None);
    assert_eq!(out.blocked_by, Some(id));
    // Held at the wall's east face, 0.82 + R, which is x 0.02 of the east cell (round the
    // other way it would stop at x 0.58 of the west cell, west of the wall).
    assert_eq!(out.pose.cell, east, "{:?}", out.pose);
    assert!((out.pose.x - (0.82 + R - 1.0)).abs() < TOL, "{:?}", out.pose);
}

#[test]
fn a_long_step_does_not_jump_a_post() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(blocker(&patch, 3.5, 1.5, ColliderShape::Cylinder { radius: 0.05, height: 1.0 }));
    // Straight at the post from the east, ending west of its centre.
    let out = sweep(&pw, &world, at(&patch, 3.8, 1.5), at(&patch, 3.3, 1.5), None);
    assert_eq!(out.blocked_by, Some(id));
    let g = global(&patch, out.pose);
    assert!(g[0] >= 3.5 + 0.05 + R - TOL, "it stays east of the post: x {}", g[0]);
}

#[test]
fn a_step_that_meets_nothing_is_left_alone() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    pw.add_body(thin_wall(&patch, 0.05));
    // Long steps beside and away from the wall end exactly where they were taken to.
    for (from, to) in [
        (at(&patch, 5.9, 1.5), at(&patch, 5.0, 1.2)),
        (at(&patch, 3.8, 0.4), at(&patch, 4.6, 2.3)),
        (at(&patch, 2.0, 1.5), at(&patch, 2.9, 1.5)),
    ] {
        let out = sweep(&pw, &world, from, to, None);
        assert_eq!(out.pose, to);
        assert_eq!(out.blocked_by, None);
    }
    // A short step is resolved at its end, like `separate_npc_from_bodies`.
    let from = at(&patch, 3.8, 1.5);
    let to = at(&patch, 3.72, 1.5);
    assert_eq!(sweep(&pw, &world, from, to, None), pw.separate_npc_from_bodies(&world, to, 0.0, R, H, WALK, None));
    // A jump across the room is not a walk: only its end is looked at.
    let far = at(&patch, 0.5, 1.5);
    assert_eq!(sweep(&pw, &world, at(&patch, 6.5, 1.5), far, None).pose, far);

    // Without a blocking body, and for an NPC's own hitbox, nothing happens either.
    let mut none = PhysicsWorld::new();
    let plain = none.add_body(RigidBody::static_hitbox(
        0,
        None,
        at(&patch, 3.5, 1.5),
        0.0,
        ColliderShape::Box { half_extents: [0.05, 1.5, 0.6] },
    ));
    assert!(none.npc_blockers().is_empty());
    let to = at(&patch, 3.3, 1.5);
    assert_eq!(sweep(&none, &world, at(&patch, 3.8, 1.5), to, None).pose, to);
    assert!(none.set_body_blocks_npcs(plain, true));
    assert_eq!(none.npc_blockers().len(), 1);
    assert_eq!(sweep(&none, &world, at(&patch, 3.8, 1.5), to, Some(plain)).pose, to);
    assert_eq!(sweep(&none, &world, at(&patch, 3.8, 1.5), to, None).blocked_by, Some(plain));
}

#[test]
fn gathered_blockers_give_the_same_answer_among_many_bodies() {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    // Bodies that do not stop NPCs in every cell, debris that asks to, and two that do.
    for cx in 0..7 {
        for cy in 0..3 {
            let shape = ColliderShape::Box { half_extents: [0.3, 0.3, 0.5] };
            pw.add_body(RigidBody::static_hitbox(0, None, at(&patch, cx as f32 + 0.5, cy as f32 + 0.5), 0.0, shape));
        }
    }
    let mut debris = blocker(&patch, 1.5, 1.5, ColliderShape::Box { half_extents: [0.3, 0.3, 0.5] });
    debris.is_debris = true;
    pw.add_body(debris);
    let post = pw.add_body(blocker(&patch, 5.5, 0.5, ColliderShape::Cylinder { radius: 0.2, height: 1.0 }));
    let wall = pw.add_body(thin_wall(&patch, 0.05));
    let blockers = pw.npc_blockers();
    assert_eq!(blockers.len(), 2, "only the bodies that stop NPCs are gathered");

    let mut hits = [0usize; 2];
    for ix in 0..70 {
        for iy in 0..30 {
            let pose = at(&patch, ix as f32 * 0.1 + 0.05, iy as f32 * 0.1 + 0.05);
            let fresh = pw.separate_npc_from_bodies(&world, pose, 0.0, R, H, WALK, None);
            let gathered = pw.separate_npc_from_blockers(&world, &blockers, pose, 0.0, R, H, WALK, None);
            assert_eq!(fresh, gathered);
            match gathered.blocked_by {
                Some(id) if id == post => hits[0] += 1,
                Some(id) if id == wall => hits[1] += 1,
                Some(other) => panic!("blocked by body {other}, which does not stop NPCs"),
                None => {}
            }
        }
    }
    assert!(hits[0] > 0 && hits[1] > 0, "both blocking bodies were met: {hits:?}");

    // A stale list never reports a body that stopped blocking or was removed.
    let inside = at(&patch, 3.6, 1.5);
    assert!(pw.set_body_blocks_npcs(wall, false));
    assert_eq!(pw.separate_npc_from_blockers(&world, &blockers, inside, 0.0, R, H, WALK, None).blocked_by, None);
    assert!(pw.set_body_blocks_npcs(wall, true));
    pw.remove_body(wall);
    assert_eq!(pw.separate_npc_from_blockers(&world, &blockers, inside, 0.0, R, H, WALK, None).blocked_by, None);
}
