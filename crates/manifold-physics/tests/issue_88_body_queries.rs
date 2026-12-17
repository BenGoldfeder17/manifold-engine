//! Issue #88: game code had no way to ask the physics world which bodies a shape overlaps, so a
//! game with its own agents (zombies, arrows, placement checks) kept a second spatial index in
//! step with the bodies by hand. `PhysicsWorld` now answers circle and box overlap queries,
//! push-out and indexed ray casts over its bodies, through portals.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::rng::Rng;
use manifold_core::topo::xf_of;
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{
    BodyIndex, BodyOverlap, ColliderShape, OverlapQuery, PhysicsWorld, RigidBody, box_box_contact_xy,
    circle_box_contact_xy,
};

const EPS: f32 = 1e-5;

fn finish(b: WorldBuilder, spawn: CellId, mode: GeometryMode) -> World {
    b.finish(LevelMeta { geometry_mode: mode, spawn: Pose::new(spawn, 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn field(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    (finish(b, p.base, GeometryMode::Euclidean), p)
}

fn post(cell: CellId, x: f32, y: f32, radius: f32) -> RigidBody {
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, 0.0), 0.0, ColliderShape::Cylinder { radius, height: 1.0 })
}

fn slab(cell: CellId, x: f32, y: f32, yaw: f32, half: [f32; 2]) -> RigidBody {
    let shape = ColliderShape::Box { half_extents: [half[0], half[1], 0.5] };
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, yaw), 0.0, shape)
}

fn all(_: &RigidBody) -> bool {
    true
}

fn close(a: [f32; 2], b: [f32; 2]) -> bool {
    (a[0] - b[0]).abs() < EPS && (a[1] - b[1]).abs() < EPS
}

#[test]
fn circle_against_a_cylinder_and_a_turned_box_in_the_same_cell() {
    let (world, p) = field(3, 3);
    let cell = p.at(1, 1);
    let mut pw = PhysicsWorld::new();
    let cyl = pw.add_body(post(cell, 0.3, 0.5, 0.1));
    // A thin slab turned 45 degrees through (0.7, 0.5).
    let turned = pw.add_body(slab(cell, 0.7, 0.5, std::f32::consts::FRAC_PI_4, [0.3, 0.02]));
    let q = OverlapQuery::default();

    // Touching the cylinder from the east: centres 0.15 apart, radii 0.1 + 0.1.
    let hits = pw.overlap_circle(&world, cell, [0.45, 0.5], 0.1, &q, all);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!((hits[0].body_id, hits[0].index), (cyl, 0));
    assert!(close(hits[0].normal, [1.0, 0.0]), "{:?}", hits[0].normal);
    assert!((hits[0].depth - 0.05).abs() < EPS);
    assert_eq!(hits[0].to_query, manifold_core::topo::Xf::IDENTITY);

    // A point on the slab's long axis, 0.2 along it: inside the slab. A disc of the box's
    // larger half size (0.3) would also reach (0.7, 0.75), but the turned footprint does not.
    let on_axis = [0.7 + 0.2 * 0.5f32.sqrt(), 0.5 + 0.2 * 0.5f32.sqrt()];
    let hits = pw.overlap_circle(&world, cell, on_axis, 0.05, &q, all);
    assert_eq!(hits.iter().map(|h| h.body_id).collect::<Vec<_>>(), [turned]);
    assert!((hits[0].depth - 0.07).abs() < 1e-4, "least way out is across the slab: {}", hits[0].depth);
    assert!(pw.overlap_circle(&world, cell, [0.7, 0.75], 0.05, &q, all).is_empty());

    // Both at once come back in body order, whatever cell order they were found in.
    let both = pw.overlap_circle(&world, cell, [0.5, 0.5], 0.3, &q, all);
    assert_eq!(both.iter().map(|h| h.body_id).collect::<Vec<_>>(), [cyl, turned]);
    assert!(pw.any_overlap_circle(&world, cell, [0.5, 0.5], 0.3, &q, all));
    assert!(!pw.any_overlap_circle(&world, cell, [0.5, 0.1], 0.1, &q, all));
}

/// Two rooms joined east-of-A to an edge of B in the given way; returns the two end cells.
fn linked(to_edge: u8, flip: bool, dz: f32) -> (World, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(2, 1, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let bp = b.euclidean_room(1, 1, dz, dz + 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link_ex(a.at(1, 0), 0, bp.at(0, 0), to_edge, EdgeKind::Open, flip, dz);
    (finish(b, a.base, GeometryMode::NonEuclidean), a.at(1, 0), bp.at(0, 0))
}

#[test]
fn a_body_one_cell_over_is_met_across_plain_turned_mirror_and_lifted_links() {
    // (edge of B the link arrives at, mirror, lift)
    let links = [
        (2u8, false, 0.0f32),
        (3, false, 0.0),
        (1, false, 0.0),
        (2, true, 0.0),
        (3, true, 0.0),
        (2, false, 0.75),
    ];
    for (to_edge, flip, dz) in links {
        let (world, qa, bc) = linked(to_edge, flip, dz);
        let edge = world.cell(qa).edges[0];
        assert_eq!(edge.to, bc);
        // Query chart -> body chart, the way a walking body is carried over the edge.
        let over = xf_of(0, &edge);
        for (k, yaw) in [0.0f32, 0.6, 2.2].into_iter().enumerate() {
            // The body sits just inside B, where the query circle at A's east edge reaches it.
            let centre_q = [0.95, 0.4 + 0.1 * k as f32];
            let at_b = over.point([1.12, 0.5]);
            let mut pw = PhysicsWorld::new();
            let mut cylinder = post(bc, at_b[0], at_b[1], 0.15);
            cylinder.z = dz;
            let c = pw.add_body(cylinder);
            let mut turned = slab(bc, at_b[0], at_b[1], yaw, [0.2, 0.1]);
            turned.z = dz;
            let s = pw.add_body(turned);
            let hits = pw.overlap_circle(&world, qa, centre_q, 0.15, &OverlapQuery::default(), all);
            assert_eq!(hits.iter().map(|h| h.body_id).collect::<Vec<_>>(), [c, s], "link {to_edge} {flip} {dz}");
            let centre_b = over.point(centre_q);
            let back = over.inverse();

            // The cylinder, worked out in the query chart by hand: it is at (1.12, 0.5) there.
            let d = [centre_q[0] - 1.12, centre_q[1] - 0.5];
            let dist = d[0].hypot(d[1]);
            assert!(close(hits[0].normal, [d[0] / dist, d[1] / dist]), "link {to_edge} {flip}: {:?}", hits[0].normal);
            assert!((hits[0].depth - (0.3 - dist)).abs() < EPS);

            // The box, worked out in the body's own chart and carried back.
            let (n_b, depth_b) = circle_box_contact_xy(centre_b, 0.15, at_b, yaw, [0.2, 0.1]).expect("overlaps");
            assert!(close(hits[1].normal, back.dir(n_b)), "link {to_edge} {flip} yaw {yaw}: {:?}", hits[1].normal);
            assert!((hits[1].depth - depth_b).abs() < EPS);

            // `to_query` places the body in the query chart, lift included.
            assert!(close(hits[1].to_query.point(at_b), [1.12, 0.5]));
            assert!((hits[1].to_query.dz + dz).abs() < EPS);
            // Heights are compared in the query chart: the lifted body's feet are at 0 there.
            let low = OverlapQuery::default().with_z_range(0.2, 0.8);
            assert_eq!(pw.overlap_circle(&world, qa, centre_q, 0.15, &low, all).len(), 2);
            let above = OverlapQuery::default().with_z_range(1.2, 2.0);
            assert!(pw.overlap_circle(&world, qa, centre_q, 0.15, &above, all).is_empty());

            // A box query meets the same two bodies from the other side of the link.
            let boxed = pw.overlap_box(&world, qa, centre_q, 0.3, [0.15, 0.1], &OverlapQuery::default(), all);
            assert_eq!(boxed.iter().map(|h| h.body_id).collect::<Vec<_>>(), [c, s]);
        }
    }
}

#[test]
fn z_range_filter_and_debris() {
    let (world, p) = field(2, 2);
    let cell = p.at(0, 0);
    let mut pw = PhysicsWorld::new();
    let mut shelf = post(cell, 0.5, 0.5, 0.2);
    shelf.z = 1.5; // spans 1.5..2.5
    shelf.tag = "shelf".into();
    let shelf = pw.add_body(shelf);
    let floor_post = pw.add_body(post(cell, 0.5, 0.5, 0.2)); // spans 0..1
    let shards = pw.spawn_shatter_debris(cell, [0.5, 0.5, 0.2], 3, 1.0, 7);
    let ids = |hits: Vec<BodyOverlap>| hits.iter().map(|h| h.body_id).collect::<Vec<_>>();
    let at = [0.5, 0.6];

    assert_eq!(ids(pw.overlap_circle(&world, cell, at, 0.1, &OverlapQuery::new(), all)), [shelf, floor_post]);
    let standing = OverlapQuery::new().with_z_range(0.0, 0.9);
    assert_eq!(ids(pw.overlap_circle(&world, cell, at, 0.1, &standing, all)), [floor_post]);
    // Ranges that only touch a body's top or bottom do not overlap it.
    let between = OverlapQuery::new().with_z_range(1.0, 1.5);
    assert!(pw.overlap_circle(&world, cell, at, 0.1, &between, all).is_empty());
    assert_eq!(ids(pw.overlap_circle(&world, cell, at, 0.1, &OverlapQuery::new(), |b| b.tag == "shelf")), [shelf]);

    let with_debris = OverlapQuery::new().with_debris(true);
    let found = ids(pw.overlap_circle(&world, cell, [0.5, 0.5], 0.3, &with_debris, all));
    assert_eq!(found.len(), 2 + shards.len());
    assert!(shards.iter().all(|s| found.contains(s)));
}

/// Whether two box footprints share a point, by sampling box `a` densely.
fn boxes_share_a_point(
    ca: [f32; 2],
    yaw_a: f32,
    ha: [f32; 2],
    cb: [f32; 2],
    yaw_b: f32,
    hb: [f32; 2],
    shrink: f32,
) -> bool {
    let (sa, coa) = yaw_a.sin_cos();
    let (sb, cob) = yaw_b.sin_cos();
    let n = 60;
    for i in 0..=n {
        for j in 0..=n {
            let u = (i as f32 / n as f32 * 2.0 - 1.0) * ha[0];
            let v = (j as f32 / n as f32 * 2.0 - 1.0) * ha[1];
            let p = [ca[0] + u * coa - v * sa, ca[1] + u * sa + v * coa];
            let d = [p[0] - cb[0], p[1] - cb[1]];
            let local = [d[0] * cob + d[1] * sb, -d[0] * sb + d[1] * cob];
            if local[0].abs() <= hb[0] - shrink && local[1].abs() <= hb[1] - shrink {
                return true;
            }
        }
    }
    false
}

#[test]
fn box_box_contact_agrees_with_a_sampled_reference() {
    // Known numbers: unit squares offset by 0.6 along x overlap by 0.4, pushed apart along +x.
    let (n, depth) = box_box_contact_xy([0.0, 0.0], 0.0, [0.5, 0.5], [0.6, 0.1], 0.0, [0.5, 0.5]).unwrap();
    assert!(close(n, [1.0, 0.0]) && (depth - 0.4).abs() < EPS, "{n:?} {depth}");
    let (n, _) = box_box_contact_xy([0.0, 0.0], 0.0, [0.5, 0.5], [-0.1, -0.7], 0.0, [0.5, 0.5]).unwrap();
    assert!(close(n, [0.0, -1.0]));
    // Touching edges, and a diamond off the square's corner: at (0.9, 0.9) its face is 0.07
    // short of the corner although the two bounding squares overlap.
    assert!(box_box_contact_xy([0.0, 0.0], 0.0, [0.5, 0.5], [1.0, 0.0], 0.0, [0.5, 0.5]).is_none());
    let quarter = std::f32::consts::FRAC_PI_4;
    assert!(box_box_contact_xy([0.0, 0.0], 0.0, [0.5, 0.5], [0.9, 0.9], quarter, [0.5, 0.5]).is_none());
    let (n, depth) = box_box_contact_xy([0.0, 0.0], 0.0, [0.5, 0.5], [0.8, 0.8], quarter, [0.5, 0.5]).unwrap();
    let diag = 0.5f32.sqrt();
    assert!(close(n, [diag, diag]) && (depth - (0.5 + diag - 0.8 * 2.0 * diag)).abs() < EPS, "{n:?} {depth}");
    assert!(box_box_contact_xy([f32::NAN, 0.0], 0.0, [0.5, 0.5], [0.0, 0.0], 0.0, [0.5, 0.5]).is_none());
    assert!(box_box_contact_xy([0.0, 0.0], 0.0, [0.5, f32::INFINITY], [0.0, 0.0], 0.0, [0.5, 0.5]).is_none());

    let mut rng = Rng::new(88);
    let (mut overlapping, mut apart) = (0, 0);
    for _ in 0..600 {
        let ha = [rng.range_f32(0.05, 0.6), rng.range_f32(0.05, 0.6)];
        let hb = [rng.range_f32(0.05, 0.6), rng.range_f32(0.05, 0.6)];
        let (yaw_a, yaw_b) = (rng.range_f32(-4.0, 4.0), rng.range_f32(-4.0, 4.0));
        let cb = [rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0)];
        let ca = [0.1, -0.2];
        match box_box_contact_xy(ca, yaw_a, ha, cb, yaw_b, hb) {
            Some((n, depth)) => {
                overlapping += 1;
                assert!((n[0].hypot(n[1]) - 1.0).abs() < EPS && depth > 0.0);
                // Clearly overlapping boxes share a sampled point (sampling misses slivers).
                if depth > 0.05 {
                    assert!(
                        boxes_share_a_point(ca, yaw_a, ha, cb, yaw_b, hb, 0.0),
                        "{ca:?} {yaw_a} {ha:?} {cb:?} {yaw_b} {hb:?}"
                    );
                }
                // Moving `b` out along the normal by the depth separates them.
                let moved = [cb[0] + n[0] * (depth + 1e-3), cb[1] + n[1] * (depth + 1e-3)];
                assert!(box_box_contact_xy(ca, yaw_a, ha, moved, yaw_b, hb).is_none());
                assert!(!boxes_share_a_point(ca, yaw_a, ha, moved, yaw_b, hb, 2e-3));
            }
            None => {
                apart += 1;
                assert!(
                    !boxes_share_a_point(ca, yaw_a, ha, cb, yaw_b, hb, 1e-4),
                    "{ca:?} {yaw_a} {ha:?} {cb:?} {yaw_b} {hb:?}"
                );
            }
        }
    }
    assert!(overlapping > 100 && apart > 100, "{overlapping} overlapping, {apart} apart");
}

#[test]
fn overlap_box_reports_boxes_and_circles_with_the_way_out() {
    let (world, p) = field(3, 3);
    let cell = p.at(1, 1);
    let mut pw = PhysicsWorld::new();
    let wall = pw.add_body(slab(cell, 0.5, 0.8, 0.0, [0.4, 0.05]));
    let barrel = pw.add_body(post(cell, 0.2, 0.3, 0.1));
    let q = OverlapQuery::default();

    // A placement footprint just south of the wall piece, dipping 0.03 into it.
    let hits = pw.overlap_box(&world, cell, [0.5, 0.63], 0.0, [0.2, 0.15], &q, all);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].body_id, wall);
    assert!(close(hits[0].normal, [0.0, -1.0]) && (hits[0].depth - 0.03).abs() < EPS, "{:?}", hits[0]);
    // Turned a quarter, the same footprint is narrower north-south and clears it.
    assert!(pw.overlap_box(&world, cell, [0.5, 0.58], std::f32::consts::FRAC_PI_2, [0.15, 0.2], &q, all).is_empty());

    // Against the barrel: the normal points from the barrel to the query box.
    let hits = pw.overlap_box(&world, cell, [0.4, 0.3], 0.0, [0.15, 0.1], &q, all);
    assert_eq!(hits.iter().map(|h| h.body_id).collect::<Vec<_>>(), [barrel]);
    assert!(close(hits[0].normal, [1.0, 0.0]) && (hits[0].depth - 0.05).abs() < EPS, "{:?}", hits[0]);
    // A box reaching into the next cell meets a body there.
    let east = pw.add_body(post(p.at(2, 1), 0.1, 0.5, 0.1));
    let hits = pw.overlap_box(&world, cell, [0.85, 0.5], 0.0, [0.2, 0.05], &q, all);
    assert_eq!(hits.iter().map(|h| h.body_id).collect::<Vec<_>>(), [east]);
}

#[test]
fn push_out_circle_clears_the_agent() {
    let (world, p) = field(3, 3);
    let cell = p.at(1, 1);
    let mut pw = PhysicsWorld::new();
    pw.add_body(post(cell, 0.5, 0.5, 0.15));
    pw.add_body(slab(p.at(2, 1), 0.05, 0.5, 0.0, [0.05, 0.4]));
    let q = OverlapQuery::default().with_z_range(0.0, 0.9);
    let index = pw.body_index();
    assert_eq!(index.len(), 2);

    // An agent squeezed between the post and the slab over the cell edge is pushed by both.
    // The post overlaps by 0.02 (pushing east), the slab at x = 1.0..1.1 by 0.03 (pushing west).
    let agent = [0.83, 0.5];
    let push = pw.push_out_circle_with(&index, &world, cell, agent, 0.2, &q, all);
    assert!((push[0] - (0.02 - 0.03)).abs() < EPS && push[1].abs() < EPS, "{push:?}");
    // Against the post alone the push clears it exactly.
    let agent = [0.5, 0.25];
    let push = pw.push_out_circle(&world, cell, agent, 0.2, &q, all);
    assert!(close(push, [0.0, -0.1]), "{push:?}");
    let moved = [agent[0] + push[0], agent[1] + push[1] - 1e-4];
    assert_eq!(pw.push_out_circle(&world, cell, moved, 0.2, &q, all), [0.0, 0.0]);
    assert!(!pw.any_overlap_circle(&world, cell, moved, 0.2, &q, all));
}

#[test]
fn a_far_reaching_body_is_found_from_further_and_max_steps_caps_it() {
    let (world, p) = field(9, 3);
    let mut pw = PhysicsWorld::new();
    // A fence 5 cells long centred four cells east of the query cell, and a small post there.
    let fence = pw.add_body(slab(p.at(5, 1), 0.5, 0.5, 0.0, [2.5, 0.05]));
    let far_post = pw.add_body(post(p.at(5, 1), 0.5, 0.2, 0.1));
    let q = OverlapQuery::default();
    // The fence's west end is at x = 3.0 in patch coordinates: 0.1 inside this circle.
    let hits = pw.overlap_circle(&world, p.at(2, 1), [0.9, 0.5], 0.2, &q, all);
    assert_eq!(hits.iter().map(|h| h.body_id).collect::<Vec<_>>(), [fence]);
    assert!(close(hits[0].normal, [-1.0, 0.0]) && (hits[0].depth - 0.1).abs() < 1e-4, "{:?}", hits[0]);
    // Capped at two steps the fence's cell is out of range.
    assert!(pw.overlap_circle(&world, p.at(2, 1), [0.9, 0.5], 0.2, &q.with_max_steps(2), all).is_empty());
    // A large circle reaches the small post three cells away.
    let wide = pw.overlap_circle(&world, p.at(2, 1), [0.5, 0.5], 3.2, &q, all);
    assert_eq!(wide.iter().map(|h| h.body_id).collect::<Vec<_>>(), [fence, far_post]);
    assert!(pw.overlap_circle(&world, p.at(2, 1), [0.5, 0.5], 2.5, &q, |b| b.id == far_post).is_empty());
}

#[test]
fn indexed_ray_casts_match_cast_ray() {
    let side = 24;
    let (world, p) = field(side, side);
    let mut rng = Rng::new(0x88);
    let mut pw = PhysicsWorld::new();
    for k in 0..500u32 {
        let cell = p.at(rng.below(side as usize) as u32, rng.below(side as usize) as u32);
        let pose = Pose::new(cell, rng.range_f32(0.1, 0.9), rng.range_f32(0.1, 0.9), rng.range_f32(0.0, 6.0));
        let mut body = if k % 3 == 0 {
            slab(cell, pose.x, pose.y, pose.yaw, [rng.range_f32(0.05, 0.3), rng.range_f32(0.05, 0.3)])
        } else {
            post(cell, pose.x, pose.y, rng.range_f32(0.05, 0.3))
        };
        body.actor_id = (k % 7 == 0).then(|| "shooter".to_string());
        pw.add_body(body);
    }
    pw.spawn_shatter_debris(p.at(3, 3), [0.5, 0.5, 0.3], 8, 1.0, 1);
    let index = pw.body_index();
    assert_eq!(index.len(), pw.bodies.len());
    let (mut body_hits, mut world_hits) = (0, 0);
    for k in 0..400 {
        let cell = p.at(rng.below(side as usize) as u32, rng.below(side as usize) as u32);
        let origin = [rng.range_f32(0.05, 0.95), rng.range_f32(0.05, 0.95), rng.range_f32(0.1, 1.5)];
        let ang = rng.range_f32(0.0, std::f32::consts::TAU);
        let dir = [ang.cos(), ang.sin(), rng.range_f32(-0.2, 0.2)];
        let max_dist = rng.range_f32(0.5, 30.0);
        let ignore = (k % 4 == 0).then_some("shooter");
        let plain = pw.cast_ray(&world, cell, origin, dir, max_dist, ignore);
        let indexed = pw.cast_ray_with(&index, &world, cell, origin, dir, max_dist, ignore);
        assert_eq!(plain, indexed, "ray {k}");
        match plain {
            Some(h) if h.body_id.is_some() => body_hits += 1,
            Some(_) => world_hits += 1,
            None => {}
        }
    }
    assert!(body_hits > 100 && world_hits > 20, "{body_hits} body hits, {world_hits} world hits");
}

#[test]
fn projectiles_still_hit_bodies() {
    // The step casts its projectile rays through an index it builds itself.
    use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, PhysicsEvent, Projectile};
    let (world, p) = field(6, 1);
    let mut pw = PhysicsWorld::new();
    let target = pw.add_body(post(p.at(4, 0), 0.5, 0.5, 0.2));
    pw.spawn_projectile(Projectile {
        id: 0,
        owner_id: "player".into(),
        pose: Pose::new(p.at(1, 0), 0.5, 0.5, 0.0),
        z: 0.5,
        vel: [12.0, 0.0, 0.0],
        radius: 0.05,
        gravity_scale: 0.0,
        damage: 10.0,
        bounces_left: 0,
        restitution: 0.5,
        explosion_radius: 0.0,
        explosion_force: 0.0,
        explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
        explosion_splash_damage: DEFAULT_SPLASH_DAMAGE,
        lifetime: 5.0,
        color: [1.0; 3],
        tag: "bolt".into(),
    });
    let mut hit = None;
    for _ in 0..60 {
        for e in pw.step(&world, Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0) {
            if let PhysicsEvent::ProjectileHitBody { body_id, cell, .. } = e {
                hit = Some((body_id, cell));
            }
        }
    }
    assert_eq!(hit, Some((target, p.at(4, 0))));
}

#[test]
fn a_stale_index_misses_a_body_that_changed_cell_until_rebuilt() {
    let (world, p) = field(4, 1);
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(post(p.at(0, 0), 0.5, 0.5, 0.2));
    let index = pw.body_index();
    let q = OverlapQuery::default();
    assert_eq!(index.in_cell(p.at(0, 0)).collect::<Vec<_>>(), [0]);
    assert_eq!(pw.overlap_circle_with(&index, &world, p.at(0, 0), [0.5, 0.5], 0.1, &q, all).len(), 1);

    // Moved inside its cell: the old index still finds it, at its new place.
    pw.body_mut(id).unwrap().pose.x = 0.2;
    assert!(pw.overlap_circle_with(&index, &world, p.at(0, 0), [0.5, 0.5], 0.05, &q, all).is_empty());
    assert_eq!(pw.overlap_circle_with(&index, &world, p.at(0, 0), [0.2, 0.5], 0.05, &q, all).len(), 1);

    // Moved to another cell: the old index lists it under the old cell, so it is found neither
    // at the old place (with a wrong chart) nor at the new one, and rays pass it.
    pw.body_mut(id).unwrap().pose = Pose::new(p.at(3, 0), 0.5, 0.5, 0.0);
    assert!(pw.overlap_circle_with(&index, &world, p.at(0, 0), [0.5, 0.5], 0.4, &q, all).is_empty());
    assert!(pw.overlap_circle_with(&index, &world, p.at(3, 0), [0.5, 0.5], 0.1, &q, all).is_empty());
    let ray = |pw: &PhysicsWorld, index: &BodyIndex| {
        pw.cast_ray_with(index, &world, p.at(0, 0), [0.5, 0.5, 0.5], [1.0, 0.0, 0.0], 10.0, None)
    };
    assert_eq!(ray(&pw, &index).and_then(|h| h.body_id), None);
    // Rebuilt, it is found again; the plain forms always are up to date.
    let fresh = pw.body_index();
    assert_eq!(pw.overlap_circle_with(&fresh, &world, p.at(3, 0), [0.5, 0.5], 0.1, &q, all).len(), 1);
    assert_eq!(pw.overlap_circle(&world, p.at(3, 0), [0.5, 0.5], 0.1, &q, all).len(), 1);
    assert_eq!(ray(&pw, &fresh).and_then(|h| h.body_id), Some(id));

    // An index of a longer list than the world now holds is not a panic either.
    pw.remove_body(id);
    assert!(pw.overlap_circle_with(&fresh, &world, p.at(3, 0), [0.5, 0.5], 0.1, &q, all).is_empty());
    assert!(ray(&pw, &fresh).is_none_or(|h| h.body_id.is_none()));
}

#[test]
fn bad_input_is_empty_never_a_panic() {
    let (world, p) = field(2, 2);
    let cell = p.at(0, 0);
    let mut pw = PhysicsWorld::new();
    pw.add_body(post(cell, 0.5, 0.5, 0.2));
    pw.add_body(slab(cell, 0.5, 0.5, 0.0, [0.2, 0.2]));
    let mut broken = post(cell, f32::NAN, 0.5, 0.2);
    broken.shape = ColliderShape::Cylinder { radius: f32::NAN, height: f32::INFINITY };
    pw.add_body(broken);
    pw.add_body(slab(cell, 0.5, 0.5, f32::NAN, [f32::INFINITY, 0.2]));
    let q = OverlapQuery::default();
    let outside = world.len() as CellId + 3;

    assert_eq!(pw.overlap_circle(&world, cell, [0.5, 0.5], 0.1, &q, all).len(), 2, "the two sound bodies");
    assert_eq!(pw.overlap_box(&world, cell, [0.5, 0.5], 0.3, [0.1, 0.1], &q, all).len(), 2);
    assert!(pw.overlap_circle(&world, outside, [0.5, 0.5], 0.1, &q, all).is_empty());
    assert!(pw.overlap_box(&world, outside, [0.5, 0.5], 0.0, [0.1, 0.1], &q, all).is_empty());
    assert!(!pw.any_overlap_circle(&world, outside, [0.5, 0.5], 0.1, &q, all));
    assert_eq!(pw.push_out_circle(&world, outside, [0.5, 0.5], 0.1, &q, all), [0.0, 0.0]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(pw.overlap_circle(&world, cell, [bad, 0.5], 0.1, &q, all).is_empty());
        assert!(pw.overlap_circle(&world, cell, [0.5, 0.5], bad, &q, all).is_empty());
        assert!(pw.overlap_box(&world, cell, [0.5, 0.5], bad, [0.1, 0.1], &q, all).is_empty());
        assert!(pw.overlap_box(&world, cell, [0.5, 0.5], 0.0, [0.1, bad], &q, all).is_empty());
        // A NaN height bound matches nothing; an infinite one is an open band
        // (issue_88_query_bounds.rs).
        if bad.is_nan() {
            assert!(pw.overlap_circle(&world, cell, [0.5, 0.5], 0.1, &q.with_z_range(bad, 1.0), all).is_empty());
            assert!(pw.overlap_circle(&world, cell, [0.5, 0.5], 0.1, &q.with_z_range(0.0, bad), all).is_empty());
        }
        assert_eq!(pw.push_out_circle(&world, cell, [0.5, bad], 0.1, &q, all), [0.0, 0.0]);
    }
    // No bodies, and an empty world.
    let none = PhysicsWorld::new();
    assert!(none.body_index().is_empty());
    assert!(none.overlap_circle(&world, cell, [0.5, 0.5], 0.5, &q, all).is_empty());
    let empty = World::default();
    assert!(pw.overlap_circle(&empty, 0, [0.5, 0.5], 0.5, &q, all).is_empty());
}
