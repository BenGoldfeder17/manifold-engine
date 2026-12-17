//! Issue #88 (review): `OverlapQuery::with_z_range` with an infinite bound returned nothing (a
//! half-open band such as "everything reaching above z" could not be asked for), and a circle
//! of a huge finite radius missed every body because its squared reach overflowed. An infinite
//! bound is now an open band, only a NaN bound matches nothing, and any finite radius works.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::world::{CellId, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{BodyId, ColliderShape, OverlapQuery, PhysicsWorld, RigidBody};

fn field(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let meta = LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(p.base, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    };
    (b.finish(meta), p)
}

fn post(cell: CellId, x: f32, y: f32, z: f32, height: f32) -> RigidBody {
    let shape = ColliderShape::Cylinder { radius: 0.1, height };
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, 0.0), z, shape)
}

fn crate_box(cell: CellId, x: f32, y: f32, z: f32) -> RigidBody {
    let shape = ColliderShape::Box { half_extents: [0.15, 0.1, 0.2] };
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, 0.4), z, shape)
}

fn all(_: &RigidBody) -> bool {
    true
}

/// Six bodies in and around the middle of a 3x3 field, at three heights: the ids of those on
/// the floor (reaching from 0 to at most 1), and of those hanging from 2.0 to 2.5.
fn scene() -> (World, CellId, PhysicsWorld, Vec<BodyId>, Vec<BodyId>) {
    let (world, p) = field(3, 3);
    let mid = p.at(1, 1);
    let mut pw = PhysicsWorld::new();
    let low = vec![
        pw.add_body(post(mid, 0.3, 0.5, 0.0, 1.0)),
        pw.add_body(crate_box(mid, 0.7, 0.6, 0.0)),
        pw.add_body(post(p.at(0, 1), 0.8, 0.5, 0.0, 0.6)),
        pw.add_body(crate_box(p.at(2, 2), 0.2, 0.2, 0.0)),
    ];
    let high = vec![
        pw.add_body(post(mid, 0.5, 0.2, 2.0, 0.5)),
        pw.add_body(crate_box(p.at(1, 2), 0.5, 0.3, 2.0)),
    ];
    (world, mid, pw, low, high)
}

fn ids(hits: &[manifold_physics::BodyOverlap]) -> Vec<BodyId> {
    hits.iter().map(|h| h.body_id).collect()
}

#[test]
fn an_infinite_height_bound_is_an_open_band() {
    let (world, mid, pw, low, high) = scene();
    let q = OverlapQuery::default();
    let every = ids(&pw.overlap_circle(&world, mid, [0.5, 0.5], 1.5, &q, all));
    assert_eq!(every.len(), 6, "{every:?}");

    let band = |lo: f32, hi: f32| ids(&pw.overlap_circle(&world, mid, [0.5, 0.5], 1.5, &q.with_z_range(lo, hi), all));
    assert_eq!(band(f32::NEG_INFINITY, f32::INFINITY), every, "the whole height is no filter");
    assert_eq!(band(1.5, f32::INFINITY), high, "everything reaching above 1.5");
    assert_eq!(band(f32::NEG_INFINITY, 1.5), low, "everything reaching below 1.5");
    assert_eq!(band(0.0, 1.5), low, "the same, bounded");
    // A band wholly above or below everything, and NaN bounds, find nothing.
    assert!(band(f32::INFINITY, f32::INFINITY).is_empty());
    assert!(band(f32::NEG_INFINITY, f32::NEG_INFINITY).is_empty());
    assert!(band(f32::NAN, f32::INFINITY).is_empty());
    assert!(band(f32::NEG_INFINITY, f32::NAN).is_empty());

    // The other queries read the band the same way.
    let open = q.with_z_range(1.5, f32::INFINITY);
    assert_eq!(ids(&pw.overlap_box(&world, mid, [0.5, 0.5], 0.0, [1.5, 1.5], &open, all)), high);
    assert!(pw.any_overlap_circle(&world, mid, [0.5, 0.2], 0.05, &open, all));
    assert!(!pw.any_overlap_circle(&world, mid, [0.3, 0.5], 0.05, &open, all), "the floor post is below the band");
    let push = pw.push_out_circle(&world, mid, [0.5, 0.25], 0.1, &open, all);
    assert!(push[1] > 0.0 && push[0].abs() < 1e-6, "pushed north, off the hanging post: {push:?}");
}

#[test]
fn a_huge_finite_radius_finds_every_body_in_reach() {
    let (world, mid, pw, low, high) = scene();
    let q = OverlapQuery::default();
    let mut every: Vec<BodyId> = low.iter().chain(&high).copied().collect();
    every.sort_unstable();
    assert_eq!(ids(&pw.overlap_circle(&world, mid, [0.5, 0.5], 50.0, &q, all)), every);
    for radius in [1.0e30, f32::MAX, -1.0e30] {
        let hits = pw.overlap_circle(&world, mid, [0.5, 0.5], radius, &q, all);
        assert_eq!(ids(&hits), every, "radius {radius}");
        for h in &hits {
            assert!(h.depth.is_finite() && h.depth > 0.0, "radius {radius}: {h:?}");
            assert!(h.normal[0].is_finite() && h.normal[1].is_finite(), "radius {radius}: {h:?}");
        }
        assert!(pw.any_overlap_circle(&world, mid, [0.5, 0.5], radius, &q, all));
    }
    for half in [50.0, 1.0e30] {
        let hits = pw.overlap_box(&world, mid, [0.5, 0.5], 0.3, [half, half], &q, all);
        assert_eq!(ids(&hits), every, "half size {half}");
    }
}
