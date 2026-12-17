//! Issue #85: the body-vs-body solver visited every pair of bodies four times a step, static
//! pairs included, so a forest of static colliders cost milliseconds per frame. The solver now
//! looks only at bodies in the same cell or one see-through edge apart, and at nothing when no
//! body is dynamic. Results are unchanged (the unit tests in `src/broadphase.rs` compare the two
//! solvers frame by frame); these tests cover the public behaviour around a large static scene.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{ColliderShape, PhysicsEvent, PhysicsWorld, RigidBody};

const DT: f32 = 1.0 / 60.0;

/// An open-sky field of `side` x `side` cells.
fn field(side: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(side, side, 0.0, 6.0, mat::GRASS_TURF, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, p)
}

/// One static tree trunk in the middle of each of the first `count` cells of `p`.
fn forest(p: &Patch, side: u32, count: usize) -> PhysicsWorld {
    let mut pw = PhysicsWorld::new();
    for k in 0..count as u32 {
        let cell = p.at(k % side, k / side);
        pw.add_body(RigidBody::static_hitbox(
            0,
            None,
            Pose::new(cell, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder { radius: 0.12, height: 1.6 },
        ));
    }
    pw
}

fn crate_at(cell: u32, x: f32, y: f32, vel: [f32; 3]) -> RigidBody {
    let mut b = RigidBody::dynamic_prop(
        0,
        None,
        Pose::new(cell, x, y, 0.0),
        0.0,
        ColliderShape::Box { half_extents: [0.1, 0.1, 0.1] },
        4.0,
        0.3,
    );
    b.vel = vel;
    b
}

fn step(pw: &mut PhysicsWorld, world: &World, player_cell: u32) -> Vec<PhysicsEvent> {
    pw.step(world, Pose::new(player_cell, 0.5, 0.5, 0.0), 0.0, [0.0; 3], 0.18, 0.92, DT)
}

#[test]
fn a_crate_still_hits_one_trunk_among_thousands() {
    let side = 50;
    let (world, p) = field(side);
    let mut pw = forest(&p, side, (side * side) as usize);
    // Slides east along the row's middle line into the trunk of the next cell.
    let mut sliding = crate_at(p.at(20, 20), 0.8, 0.5, [3.0, 0.0, 0.0]);
    sliding.friction = 0.0;
    sliding.linear_damping = 0.0;
    let id = pw.add_body(sliding);
    let mut hit_trunk = false;
    for _ in 0..90 {
        for e in step(&mut pw, &world, p.at(0, 49)) {
            if let PhysicsEvent::BodyImpact { body_a, body_b: Some(body_b), .. } = e {
                hit_trunk |= body_a == id || body_b == id;
            }
        }
    }
    let b = pw.body(id).unwrap();
    assert!(hit_trunk, "the crate never reported an impact with a trunk");
    assert!(
        b.pose.cell == p.at(20, 20) || (b.pose.cell == p.at(21, 20) && b.pose.x < 0.3),
        "the crate bounced off the trunk of the next cell instead of passing through it: {:?}",
        b.pose
    );
    // The trunks did not move.
    assert!(pw.bodies.iter().filter(|b| b.inv_mass() == 0.0).all(|b| b.pose.x == 0.5 && b.pose.y == 0.5));
}

#[test]
fn a_body_meets_a_static_body_across_a_cell_edge_and_a_one_way_link() {
    // Two 2x1 rooms; A's east end leads one way into B's west end, and B's west end is already
    // linked elsewhere (to room C), so B has no edge back to A: the link is asymmetric.
    let mut b = WorldBuilder::new();
    let room = |b: &mut WorldBuilder| b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (a, bp, c) = (room(&mut b), room(&mut b), room(&mut b));
    b.link(bp.at(0, 0), 2, c.at(1, 0), 0, EdgeKind::Open);
    b.link_one_way(a.at(1, 0), 0, bp.at(0, 0), 2, EdgeKind::Open, false, 0.0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(c.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    assert_eq!(world.cell(a.at(1, 0)).edges[0].to, bp.at(0, 0));
    assert_ne!(world.cell(bp.at(0, 0)).edges[2].to, a.at(1, 0), "B does not lead back to A");

    // Both orders in the body list: the static post first and last.
    for post_first in [true, false] {
        let mut pw = PhysicsWorld::new();
        let post = RigidBody::static_hitbox(
            0,
            None,
            Pose::new(bp.at(0, 0), 0.1, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder { radius: 0.15, height: 1.0 },
        );
        let ball = crate_at(a.at(1, 0), 0.9, 0.5, [0.0; 3]);
        let id = if post_first {
            pw.add_body(post);
            pw.add_body(ball)
        } else {
            let id = pw.add_body(ball);
            pw.add_body(post);
            id
        };
        let before = pw.body(id).unwrap().pose.x;
        step(&mut pw, &world, c.at(0, 0));
        let after = pw.body(id).unwrap().pose.x;
        // The pair is solved only in the order the old solver solved it: with the body in A's
        // cell second (`b`), because A's cell is the one with an edge to the other.
        if post_first {
            assert!(after < before - 0.01, "the crate was pushed back out of the post: {before} -> {after}");
        } else {
            assert_eq!(after, before, "this order was never solved across a one-way link");
        }
    }
}

#[test]
fn body_lookup_by_id_survives_removals_and_reordering() {
    let (world, p) = field(4);
    let mut pw = forest(&p, 4, 16);
    let ids: Vec<u32> = pw.bodies.iter().map(|b| b.id).collect();
    for &id in &ids {
        assert_eq!(pw.body(id).map(|b| b.id), Some(id));
    }
    for &gone in &[ids[0], ids[7], ids[15]] {
        pw.remove_body(gone);
        assert!(pw.body(gone).is_none());
        assert!(pw.body_mut(gone).is_none());
    }
    // `bodies` is public: a game may reorder it, and ids are then no longer ascending.
    pw.bodies.reverse();
    pw.bodies.swap(2, 9);
    for &id in &ids {
        let want = pw.bodies.iter().find(|b| b.id == id).map(|b| (b.id, b.pose.cell));
        assert_eq!(pw.body(id).map(|b| (b.id, b.pose.cell)), want, "id {id}");
        assert_eq!(pw.body_mut(id).map(|b| (b.id, b.pose.cell)), want, "id {id}");
    }
    assert!(pw.body(0).is_none());
    assert!(pw.body(u32::MAX).is_none());
    let _ = step(&mut pw, &world, p.at(0, 0));
}

/// Measurement for the issue, not a pass/fail test:
/// `cargo test --release -p manifold-physics --test issues issue_85_broadphase -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement; run by hand in release"]
fn measure_forest_step_time() {
    let side = 52;
    let (world, p) = field(side);
    for dynamic in [0usize, 5, 40] {
        let mut pw = forest(&p, side, 2571);
        for k in 0..dynamic as u32 {
            pw.add_body(crate_at(p.at(3 + 7 * (k % 6), 5 + 6 * (k / 6)), 0.2, 0.2, [0.4, 0.3, 0.0]));
        }
        for _ in 0..20 {
            step(&mut pw, &world, p.at(0, 51));
        }
        let frames = 200;
        let t = std::time::Instant::now();
        for _ in 0..frames {
            std::hint::black_box(step(&mut pw, &world, p.at(0, 51)));
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / frames as f64;
        println!("2571 static + {dynamic} dynamic bodies: {us:.1} us per PhysicsWorld::step");
    }
}
