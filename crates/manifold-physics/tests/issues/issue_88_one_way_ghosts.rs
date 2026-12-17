//! Issue #88: the body queries look round the query cell through portals, and a one-way link
//! can fold another room onto the query cell's own square. Rooms A, B and D: B's west door and
//! D's east door are joined both ways, and A's east door leads one way into B's west side, so
//! walking back out of B lands in D, not in A. Unfolded from A, D lies two steps out exactly on
//! A's square. A body standing in D is not in A and must not be met there by rays, overlap
//! queries, push-outs, the nav obstacle test, the player or NPCs; from B, one step from D, it is.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{BODY_H, BODY_R, mat};
use manifold_core::motion::Body as MotionBody;
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{CharacterPhysics, ColliderShape, OverlapQuery, PhysicsWorld, RigidBody};

const POST: ColliderShape = ColliderShape::Cylinder { radius: 0.2, height: 1.0 };
/// A box whose half diagonal is over a cell, so the queries flood three steps round A.
const LONG: ColliderShape = ColliderShape::Box { half_extents: [1.2, 0.1, 0.5] };

struct Scene {
    world: World,
    a: CellId,
    b: CellId,
    d: CellId,
}

fn scene() -> Scene {
    let mut b = WorldBuilder::new();
    let room =
        |b: &mut WorldBuilder| b.euclidean_room(1, 1, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
    let (a, bb, d) = (room(&mut b), room(&mut b), room(&mut b));
    b.link(bb, 2, d, 0, EdgeKind::Open);
    b.link_one_way(a, 0, bb, 2, EdgeKind::Open, false, 0.0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(a, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    assert_eq!(world.cell(a).edges[0].to, bb, "A's east door leads to B");
    assert_eq!(world.cell(bb).edges[2].to, d, "B's west door leads to D, not back to A");
    Scene { world, a, b: bb, d }
}

fn physics(s: &Scene, shape: ColliderShape) -> PhysicsWorld {
    let mut pw = PhysicsWorld::new();
    let mut body = RigidBody::static_hitbox(0, None, Pose::new(s.d, 0.5, 0.5, 0.0), 0.0, shape);
    body.blocks_npcs = true;
    pw.add_body(body);
    pw
}

#[test]
fn rays_in_a_do_not_hit_the_body_standing_in_d() {
    let s = scene();
    for shape in [POST, LONG] {
        let pw = physics(&s, shape);
        let index = pw.body_index();
        let hit = pw.cast_ray(&s.world, s.a, [0.1, 0.5, 0.3], [1.0, 0.0, 0.0], 0.8, None);
        assert!(hit.as_ref().and_then(|h| h.body_id).is_none(), "{shape:?}: ray in A hit the body in D: {hit:?}");
        let hit = pw.cast_ray_with(&index, &s.world, s.a, [0.1, 0.5, 0.3], [1.0, 0.0, 0.0], 0.8, None);
        assert!(hit.as_ref().and_then(|h| h.body_id).is_none(), "{shape:?}: indexed ray hit the body in D: {hit:?}");
        let hit = pw.cast_ray_with_body_chart(&index, &s.world, s.a, [0.5, 0.1, 0.3], [0.0, 1.0, 0.0], 0.8, None);
        assert!(hit.as_ref().and_then(|(h, _)| h.body_id).is_none(), "{shape:?}: ray across A hit the body in D");
    }
}

#[test]
fn the_body_in_d_is_still_hit_from_b_and_from_d() {
    let s = scene();
    let pw = physics(&s, POST);
    // From B westward the ray crosses B's west door into D and meets the post at D's middle.
    let hit = pw.cast_ray(&s.world, s.b, [0.5, 0.5, 0.3], [-1.0, 0.0, 0.0], 2.0, None).expect("a hit");
    assert_eq!(hit.body_id, Some(pw.bodies[0].id), "{hit:?}");
    assert_eq!(hit.cell, s.d);
    assert!((hit.dist - 0.8).abs() < 1e-3, "{hit:?}");
    // A circle in B reaching over the doorway meets it, one step out.
    let found = pw.overlap_circle(&s.world, s.b, [0.1, 0.5], 0.45, &OverlapQuery::default(), |_| true);
    assert_eq!(found.len(), 1);
    let found = pw.overlap_circle(&s.world, s.d, [0.5, 0.5], 0.1, &OverlapQuery::default(), |_| true);
    assert_eq!(found.len(), 1);
}

#[test]
fn overlap_queries_in_a_do_not_report_the_body_standing_in_d() {
    let s = scene();
    for shape in [POST, LONG] {
        let pw = physics(&s, shape);
        let q = OverlapQuery::default();
        for steps in [None, Some(2), Some(3)] {
            let q = steps.map_or(q, |n| q.with_max_steps(n));
            let found = pw.overlap_circle(&s.world, s.a, [0.5, 0.5], 0.1, &q, |_| true);
            assert!(found.is_empty(), "{shape:?} {steps:?}: circle in A reported {found:?}");
            let found = pw.overlap_box(&s.world, s.a, [0.5, 0.5], 0.3, [0.1, 0.1], &q, |_| true);
            assert!(found.is_empty(), "{shape:?} {steps:?}: box in A reported {found:?}");
            assert!(!pw.any_overlap_circle(&s.world, s.a, [0.5, 0.5], 0.1, &q, |_| true), "{shape:?} {steps:?}");
            assert_eq!(pw.push_out_circle(&s.world, s.a, [0.5, 0.5], 0.1, &q, |_| true), [0.0, 0.0]);
        }
        let index = pw.body_index();
        let blocked = pw.nav_blocker(&s.world, &index, 0.1, None, |_| true);
        assert!(!blocked(s.a, [0.5, 0.5]), "{shape:?}: the nav test in A is blocked by the body in D");
        assert!(blocked(s.d, [0.5, 0.5]), "{shape:?}: the body blocks its own cell");
    }
}

#[test]
fn the_player_and_npcs_in_a_are_not_pushed_by_the_body_standing_in_d() {
    let s = scene();
    for shape in [POST, LONG] {
        let pw = physics(&s, shape);
        let pose = Pose::new(s.a, 0.5, 0.45, 0.0);
        let mut phys = CharacterPhysics::default();
        let out = pw.separate_player_from_bodies(&s.world, pose, &mut phys, BODY_R, BODY_H);
        assert_eq!((out.cell, out.x, out.y), (pose.cell, pose.x, pose.y), "{shape:?}: the player was pushed");
        let walk = MotionBody { radius: BODY_R * 0.85, height: BODY_H };
        let sep = pw.separate_npc_from_bodies(&s.world, pose, 0.0, BODY_R, BODY_H, walk, None);
        assert_eq!(sep.blocked_by, None, "{shape:?}: an NPC in A was blocked by the body in D");
        // In D itself both are pushed out.
        let in_d = Pose::new(s.d, 0.5, 0.45, 0.0);
        let out = pw.separate_player_from_bodies(&s.world, in_d, &mut CharacterPhysics::default(), BODY_R, BODY_H);
        assert!(out.y < 0.45, "{shape:?}: the player in D is pushed out: {out:?}");
        assert!(pw.separate_npc_from_bodies(&s.world, in_d, 0.0, BODY_R, BODY_H, walk, None).blocked_by.is_some());
    }
}

/// The documented limit: a post in D that pokes 0.2 through D's door into B, just behind A's
/// one-way door. D is folded onto A and left out whole, so from A only rays meet it (the walk
/// looks again from B); overlap queries, the player and NPCs meet it once they are in B.
#[test]
fn a_body_poking_through_the_folded_door_is_met_by_rays_from_a_and_by_everything_from_b() {
    let s = scene();
    let mut pw = PhysicsWorld::new();
    let post = ColliderShape::Cylinder { radius: 0.3, height: 1.0 };
    let mut body = RigidBody::static_hitbox(0, None, Pose::new(s.d, 0.9, 0.5, 0.0), 0.0, post);
    body.blocks_npcs = true;
    let id = pw.add_body(body);
    let hit = pw.cast_ray(&s.world, s.a, [0.5, 0.5, 0.3], [1.0, 0.0, 0.0], 2.0, None).expect("a hit");
    assert_eq!((hit.body_id, hit.cell), (Some(id), s.b), "{hit:?}");
    assert!((hit.dist - 0.5).abs() < 1e-3, "met at B's west edge: {hit:?}");

    let q = OverlapQuery::default();
    assert!(pw.overlap_circle(&s.world, s.a, [0.97, 0.5], 0.15, &q, |_| true).is_empty(), "the limit");
    assert_eq!(pw.overlap_circle(&s.world, s.b, [0.1, 0.5], 0.15, &q, |_| true).len(), 1);
    let in_b = Pose::new(s.b, 0.1, 0.5, 0.0);
    let out = pw.separate_player_from_bodies(&s.world, in_b, &mut CharacterPhysics::default(), BODY_R, BODY_H);
    assert!(out.x > 0.1, "the player in B is pushed out of the post: {out:?}");
    let walk = MotionBody { radius: BODY_R * 0.85, height: BODY_H };
    assert_eq!(pw.separate_npc_from_bodies(&s.world, in_b, 0.0, BODY_R, BODY_H, walk, None).blocked_by, Some(id));
}
