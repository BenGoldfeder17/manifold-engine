//! Issue #88, ray side: `PhysicsWorld::cast_ray` and `cast_ray_with` (and projectiles, which walk
//! the same way) tested every body as an axis-aligned square of its larger half size, and only
//! inside the cell its centre was in, so an arrow beside a thin plank wall hit it up to 0.4 cells
//! off its face. A ray now meets a `Box` as its footprint turned with the body, a `Cylinder` as a
//! circle and a `Sphere` as a ball, and in each cell it walks it finds the bodies of the cells
//! around whose extent reaches into that cell, through portals.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::rng::Rng;
use manifold_core::topo::xf_of;
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{
    BodyId, ColliderShape, DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, PhysicsEvent, PhysicsRayHit, PhysicsWorld,
    Projectile, RigidBody,
};

const EPS: f32 = 1e-4;

fn finish(b: WorldBuilder, spawn: CellId, mode: GeometryMode) -> World {
    b.finish(LevelMeta { geometry_mode: mode, spawn: Pose::new(spawn, 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn field(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    (finish(b, p.base, GeometryMode::Euclidean), p)
}

/// A box 1.0 tall standing on the floor, `half` along and across `yaw`.
fn plank(cell: CellId, x: f32, y: f32, yaw: f32, half: [f32; 2]) -> RigidBody {
    let shape = ColliderShape::Box { half_extents: [half[0], half[1], 0.5] };
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, yaw), 0.0, shape)
}

fn post(cell: CellId, x: f32, y: f32, radius: f32) -> RigidBody {
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, 0.0), 0.0, ColliderShape::Cylinder { radius, height: 1.0 })
}

fn ball(cell: CellId, x: f32, y: f32, radius: f32) -> RigidBody {
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, 0.0), 0.0, ColliderShape::Sphere { radius })
}

/// `cast_ray`, checked against `cast_ray_with` over a fresh index.
fn cast(pw: &PhysicsWorld, world: &World, cell: CellId, origin: [f32; 3], dir: [f32; 3]) -> Option<PhysicsRayHit> {
    let plain = pw.cast_ray(world, cell, origin, dir, 12.0, None);
    let indexed = pw.cast_ray_with(&pw.body_index(), world, cell, origin, dir, 12.0, None);
    assert_eq!(plain, indexed, "cast_ray and cast_ray_with agree");
    plain
}

fn close3(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() < EPS)
}

/// The body hit: its id, the distance and the normal.
#[track_caller]
fn hits_body(hit: Option<PhysicsRayHit>, id: BodyId, dist: f32, normal: [f32; 3]) -> PhysicsRayHit {
    let hit = hit.expect("the ray hits something");
    assert_eq!(hit.body_id, Some(id), "{hit:?}");
    assert!((hit.dist - dist).abs() < EPS, "distance {} instead of {dist}", hit.dist);
    assert!(close3(hit.normal, normal), "normal {:?} instead of {normal:?}", hit.normal);
    hit
}

#[track_caller]
fn misses_bodies(hit: Option<PhysicsRayHit>) {
    assert!(hit.as_ref().is_none_or(|h| h.body_id.is_none()), "{hit:?}");
}

#[test]
fn a_thin_plank_is_hit_only_at_its_faces() {
    let (world, p) = field(5, 5);
    let mut pw = PhysicsWorld::new();
    // A plank wall 1.0 long and 0.1 thick across the middle of cell (2, 2).
    let wall = pw.add_body(plank(p.at(2, 2), 0.5, 0.5, 0.0, [0.5, 0.05]));

    // Arrows along it from the cell to the west: on its centre line they meet its end at the
    // cell edge; beside it they pass (the old square of half size 0.5 caught all of them).
    for off in [0.0f32, 0.03] {
        hits_body(cast(&pw, &world, p.at(1, 2), [0.5, 0.5 + off, 0.5], [1.0, 0.0, 0.0]), wall, 0.5, [-1.0, 0.0, 0.0]);
    }
    for off in [0.2f32, 0.3, 0.45, -0.3] {
        misses_bodies(cast(&pw, &world, p.at(1, 2), [0.5, 0.5 + off, 0.5], [1.0, 0.0, 0.0]));
    }

    // Straight at it from either side: the hit is on the face, 0.05 from the centre line.
    let south =
        hits_body(cast(&pw, &world, p.at(2, 1), [0.5, 0.5, 0.5], [0.0, 1.0, 0.0]), wall, 0.95, [0.0, -1.0, 0.0]);
    assert_eq!(south.cell, p.at(2, 2));
    assert!(close3(south.pos, [0.5, 0.45, 0.5]), "{:?}", south.pos);
    hits_body(cast(&pw, &world, p.at(2, 3), [0.9, 0.5, 0.5], [0.0, -1.0, 0.0]), wall, 0.95, [0.0, 1.0, 0.0]);

    // Over it, and down onto its top.
    misses_bodies(cast(&pw, &world, p.at(2, 1), [0.5, 0.5, 1.2], [0.0, 1.0, 0.0]));
    hits_body(cast(&pw, &world, p.at(2, 2), [0.5, 0.48, 3.0], [0.0, 0.0, -1.0]), wall, 2.0, [0.0, 0.0, 1.0]);
    misses_bodies(cast(&pw, &world, p.at(2, 2), [0.5, 0.6, 3.0], [0.0, 0.0, -1.0]));
}

#[test]
fn a_turned_box_is_hit_as_its_turned_footprint() {
    let (world, p) = field(5, 5);
    let mut pw = PhysicsWorld::new();
    // A slab 0.6 long and 0.1 thick, turned 45 degrees, in the middle of cell (2, 2).
    let slab = pw.add_body(plank(p.at(2, 2), 0.5, 0.5, std::f32::consts::FRAC_PI_4, [0.3, 0.05]));
    let d = 0.05 * std::f32::consts::SQRT_2;
    let diag = std::f32::consts::FRAC_1_SQRT_2;

    // Through its centre from the west it enters by the long face that looks north-west.
    let west = cast(&pw, &world, p.at(1, 2), [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]);
    let west = hits_body(west, slab, 1.0 - d, [-diag, diag, 0.0]);
    assert!(close3(west.pos, [0.5 - d, 0.5, 0.5]), "{:?}", west.pos);
    // And from the east by the face that looks south-east.
    hits_body(cast(&pw, &world, p.at(3, 2), [0.5, 0.5, 0.5], [-1.0, 0.0, 0.0]), slab, 1.0 - d, [diag, -diag, 0.0]);
    // 0.25 to the side it passes beyond the slab's end; a square of its larger half size (0.3)
    // would have stopped it.
    misses_bodies(cast(&pw, &world, p.at(1, 2), [0.5, 0.75, 0.5], [1.0, 0.0, 0.0]));
    misses_bodies(cast(&pw, &world, p.at(1, 2), [0.5, 0.25, 0.5], [1.0, 0.0, 0.0]));
    // Along its long axis it meets the end face.
    let along = cast(&pw, &world, p.at(2, 2), [0.1, 0.1, 0.5], [1.0, 1.0, 0.0]);
    let end = (0.4 * std::f32::consts::SQRT_2) - 0.3;
    hits_body(along, slab, end, [-diag, -diag, 0.0]);
}

#[test]
fn cylinders_are_circles_and_spheres_are_balls() {
    let (world, p) = field(5, 5);
    let mut pw = PhysicsWorld::new();
    let column = pw.add_body(post(p.at(2, 2), 0.5, 0.5, 0.2));

    // 0.15 off the centre line the ray meets the round side, not the square round it.
    let chord = (0.2f32 * 0.2 - 0.15 * 0.15).sqrt();
    let side = cast(&pw, &world, p.at(1, 2), [0.5, 0.65, 0.5], [1.0, 0.0, 0.0]);
    hits_body(side, column, 1.0 - chord, [-chord / 0.2, 0.75, 0.0]);
    // A diagonal ray through (0.68, 0.68), inside the square but 0.25 from the axis, passes.
    let from = [
        0.68 - 0.3 * std::f32::consts::FRAC_1_SQRT_2,
        0.68 + 0.3 * std::f32::consts::FRAC_1_SQRT_2,
        0.5,
    ];
    misses_bodies(cast(&pw, &world, p.at(2, 2), from, [1.0, -1.0, 0.0]));
    // Down onto the top.
    hits_body(cast(&pw, &world, p.at(2, 2), [0.5, 0.6, 3.0], [0.0, 0.0, -1.0]), column, 2.0, [0.0, 0.0, 1.0]);

    // A ball of radius 0.2 resting on the floor (its centre 0.2 up).
    let mut pw = PhysicsWorld::new();
    let orb = pw.add_body(ball(p.at(2, 2), 0.5, 0.5, 0.2));
    hits_body(cast(&pw, &world, p.at(1, 2), [0.5, 0.5, 0.2], [1.0, 0.0, 0.0]), orb, 0.8, [-1.0, 0.0, 0.0]);
    hits_body(
        cast(&pw, &world, p.at(1, 2), [0.5, 0.5, 0.35], [1.0, 0.0, 0.0]),
        orb,
        1.0 - chord,
        [-chord / 0.2, 0.0, 0.75],
    );
    // Beside and above its centre at once: inside the old cube, outside the ball.
    misses_bodies(cast(&pw, &world, p.at(1, 2), [0.5, 0.65, 0.35], [1.0, 0.0, 0.0]));
}

#[test]
fn a_body_reaching_over_a_cell_edge_is_hit_from_the_next_cell() {
    let (world, p) = field(5, 5);
    let mut pw = PhysicsWorld::new();
    // Centred in (2, 2), the plank reaches 0.2 into (3, 2); the ray never enters (2, 2).
    let beam = pw.add_body(plank(p.at(2, 2), 0.9, 0.5, 0.0, [0.3, 0.05]));
    let hit = hits_body(cast(&pw, &world, p.at(3, 2), [0.1, 0.9, 0.5], [0.0, -1.0, 0.0]), beam, 0.35, [0.0, 1.0, 0.0]);
    assert_eq!(hit.cell, p.at(3, 2));
    assert!(close3(hit.pos, [0.1, 0.55, 0.5]), "{:?}", hit.pos);

    // A post centred in (2, 3) reaching 0.1 into (2, 4).
    let stump = pw.add_body(post(p.at(2, 3), 0.5, 0.95, 0.15));
    let chord = (0.15f32 * 0.15 - 0.1 * 0.1).sqrt();
    let hit = cast(&pw, &world, p.at(2, 4), [0.1, 0.05, 0.5], [1.0, 0.0, 0.0]);
    hits_body(hit, stump, 0.4 - chord, [-chord / 0.15, 0.1 / 0.15, 0.0]);
}

/// Two rooms joined east-of-A to an edge of B in the given way; returns the two end cells.
fn linked(to_edge: u8, flip: bool, dz: f32) -> (World, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(2, 1, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let bp = b.euclidean_room(1, 1, dz, dz + 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link_ex(a.at(1, 0), 0, bp.at(0, 0), to_edge, EdgeKind::Open, flip, dz);
    (finish(b, a.base, GeometryMode::NonEuclidean), a.at(1, 0), bp.at(0, 0))
}

const LINKS: [(u8, bool, f32); 6] = [
    (2, false, 0.0),
    (3, false, 0.0),
    (1, false, 0.0),
    (2, true, 0.0),
    (3, true, 0.0),
    (2, false, 0.75),
];

#[test]
fn a_body_across_a_turned_mirrored_or_lifted_link_is_hit_where_it_reaches_over() {
    for (to_edge, flip, dz) in LINKS {
        let (world, qa, bc) = linked(to_edge, flip, dz);
        // A's chart -> B's chart, the way a walking body is carried over the edge.
        let over = xf_of(0, &world.cell(qa).edges[0]);
        let at_b = over.point([1.1, 0.5]);
        let link = format!("link to edge {to_edge}, mirror {flip}, lift {dz}");

        // A box in B that, seen from A, is axis-aligned at (1.1, 0.5): it reaches 0.1 into A.
        let mut pw = PhysicsWorld::new();
        let mut board = plank(bc, at_b[0], at_b[1], over.yaw(0.0), [0.2, 0.05]);
        board.z = dz;
        let board = pw.add_body(board);
        let hit = cast(&pw, &world, qa, [0.95, 0.1, 0.5], [0.0, 1.0, 0.0]);
        let hit = hits_body(hit, board, 0.35, [0.0, -1.0, 0.0]);
        assert_eq!(hit.cell, qa, "{link}");
        assert!(close3(hit.pos, [0.95, 0.45, 0.5]), "{link}: {:?}", hit.pos);
        // Above it in A's heights (its top is at 1.0 there) the ray passes.
        misses_bodies(cast(&pw, &world, qa, [0.95, 0.1, 1.1], [0.0, 1.0, 0.0]));

        // A cylinder there instead.
        let mut pw = PhysicsWorld::new();
        let mut drum = post(bc, at_b[0], at_b[1], 0.15);
        drum.z = dz;
        let drum = pw.add_body(drum);
        let chord = (0.15f32 * 0.15 - 0.13 * 0.13).sqrt();
        let hit = cast(&pw, &world, qa, [0.97, 0.1, 0.5], [0.0, 1.0, 0.0]);
        hits_body(hit, drum, 0.4 - chord, [-0.13 / 0.15, -chord / 0.15, 0.0]);
    }
}

fn bolt(cell: CellId, x: f32, y: f32, vel: [f32; 3]) -> Projectile {
    Projectile {
        id: 0,
        owner_id: "player".into(),
        pose: Pose::new(cell, x, y, 0.0),
        z: 0.5,
        vel,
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
        tag: "arrow".into(),
    }
}

/// Step until the projectile hits a body: the body and the cell of the hit.
fn first_body_hit(pw: &mut PhysicsWorld, world: &World, player_cell: CellId) -> Option<(BodyId, CellId)> {
    for _ in 0..40 {
        for e in pw.step(world, Pose::new(player_cell, 0.5, 0.5, 0.0), 0.0, [0.0; 3], 0.18, 0.92, 1.0 / 60.0) {
            if let PhysicsEvent::ProjectileHitBody { body_id, cell, .. } = e {
                return Some((body_id, cell));
            }
        }
    }
    None
}

#[test]
fn arrows_pass_beside_a_plank_and_push_a_body_across_a_link_the_way_they_fly() {
    // An arrow flying beside a thin plank passes it; one flying at it stops on it.
    let (world, p) = field(6, 3);
    for (off, hits) in [(0.3f32, false), (0.0, true)] {
        let mut pw = PhysicsWorld::new();
        let wall = pw.add_body(plank(p.at(3, 1), 0.5, 0.5, 0.0, [0.5, 0.05]));
        pw.spawn_projectile(bolt(p.at(1, 1), 0.5, 0.5 + off, [12.0, 0.0, 0.0]));
        // (The end face is on the cell edge, so the hit may be told in either cell.)
        let hit = first_body_hit(&mut pw, &world, p.at(0, 0)).map(|(id, _)| id);
        assert_eq!(hit, hits.then_some(wall), "arrow {off} beside the plank");
    }

    // A crate in B reaching over a turned link into A, struck from A: the push follows the
    // arrow's flight, carried into the crate's own chart.
    let (world, qa, bc) = linked(3, false, 0.0);
    let over = xf_of(0, &world.cell(qa).edges[0]);
    let at_b = over.point([1.1, 0.5]);
    let mut pw = PhysicsWorld::new();
    let shape = ColliderShape::Box { half_extents: [0.2, 0.05, 0.4] };
    let crate_id = pw.add_body(RigidBody::dynamic_prop(
        0,
        None,
        Pose::new(bc, at_b[0], at_b[1], over.yaw(0.0)),
        0.0,
        shape,
        2.0,
        0.2,
    ));
    pw.spawn_projectile(bolt(qa, 0.95, 0.1, [0.0, 12.0, 0.0]));
    assert_eq!(first_body_hit(&mut pw, &world, qa - 1), Some((crate_id, qa)));
    let vel = pw.body(crate_id).unwrap().vel;
    let flight = over.dir([0.0, 1.0]);
    let len = vel[0].hypot(vel[1]);
    assert!(len > 0.0 && (vel[0] * flight[0] + vel[1] * flight[1]) / len > 0.99, "{vel:?} against {flight:?}");
}

/// Where a ray (global coordinates, unit `d`) first meets a body standing at global `c`: the
/// textbook tests, written out here apart from the engine's.
fn reference_hit(o: [f64; 3], d: [f64; 3], c: [f64; 2], yaw: f64, z: f64, shape: ColliderShape) -> Option<f64> {
    let quad = |p: [f64; 3], d: [f64; 3], r: f64, dims: usize| -> Option<(f64, f64)> {
        let a: f64 = (0..dims).map(|i| d[i] * d[i]).sum();
        let b: f64 = (0..dims).map(|i| p[i] * d[i]).sum();
        let cc: f64 = (0..dims).map(|i| p[i] * p[i]).sum::<f64>() - r * r;
        if a < 1e-12 {
            return (cc <= 0.0).then_some((f64::NEG_INFINITY, f64::INFINITY));
        }
        let disc = b * b - a * cc;
        (disc >= 0.0).then(|| ((-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a))
    };
    let span = |o: f64, d: f64, lo: f64, hi: f64| -> Option<(f64, f64)> {
        if d.abs() < 1e-12 {
            return (o >= lo && o <= hi).then_some((f64::NEG_INFINITY, f64::INFINITY));
        }
        let (t1, t2) = ((lo - o) / d, (hi - o) / d);
        Some((t1.min(t2), t1.max(t2)))
    };
    let p = [o[0] - c[0], o[1] - c[1], o[2]];
    let (near, far) = match shape {
        ColliderShape::Box { half_extents: h } => {
            let (s, co) = yaw.sin_cos();
            let lp = [p[0] * co + p[1] * s, -p[0] * s + p[1] * co];
            let ld = [d[0] * co + d[1] * s, -d[0] * s + d[1] * co];
            let x = span(lp[0], ld[0], -h[0] as f64, h[0] as f64)?;
            let y = span(lp[1], ld[1], -h[1] as f64, h[1] as f64)?;
            let zs = span(p[2], d[2], z, z + 2.0 * h[2] as f64)?;
            (x.0.max(y.0).max(zs.0), x.1.min(y.1).min(zs.1))
        }
        ColliderShape::Cylinder { radius, height } => {
            let side = quad(p, d, radius as f64, 2)?;
            let zs = span(p[2], d[2], z, z + height as f64)?;
            (side.0.max(zs.0), side.1.min(zs.1))
        }
        ColliderShape::Sphere { radius } => quad([p[0], p[1], p[2] - z - radius as f64], d, radius as f64, 3)?,
    };
    (near <= far && far >= 0.0).then_some(near.max(0.0))
}

#[test]
fn rays_agree_with_a_reference_over_bodies_straddling_cells() {
    let side = 8u32;
    let (world, p) = field(side, side);
    let mut rng = Rng::new(0x88b);
    let mut pw = PhysicsWorld::new();
    // (id, global centre, yaw, z, shape) of every body, for the reference.
    let mut bodies = Vec::new();
    for k in 0..90 {
        let (i, j) = (rng.below(side as usize) as u32, rng.below(side as usize) as u32);
        let (x, y, yaw) = (rng.range_f32(0.0, 1.0), rng.range_f32(0.0, 1.0), rng.range_f32(-3.2, 3.2));
        let z = rng.range_f32(0.0, 0.5);
        let shape = match k % 3 {
            0 => ColliderShape::Box {
                half_extents: [rng.range_f32(0.02, 0.45), rng.range_f32(0.02, 0.45), rng.range_f32(0.1, 0.6)],
            },
            1 => ColliderShape::Cylinder { radius: rng.range_f32(0.05, 0.45), height: rng.range_f32(0.2, 1.2) },
            _ => ColliderShape::Sphere { radius: rng.range_f32(0.05, 0.45) },
        };
        let id = pw.add_body(RigidBody::static_hitbox(0, None, Pose::new(p.at(i, j), x, y, yaw), z, shape));
        bodies.push((id, [(i as f32 + x) as f64, (j as f32 + y) as f64], yaw as f64, z as f64, shape));
    }
    let walls_only = PhysicsWorld::new();
    let index = pw.body_index();
    let (mut body_hits, mut from_next_cell, mut checked) = (0, 0, 0);
    for k in 0..600 {
        let (i, j) = (rng.below(side as usize) as u32, rng.below(side as usize) as u32);
        let cell = p.at(i, j);
        let origin = [rng.range_f32(0.02, 0.98), rng.range_f32(0.02, 0.98), rng.range_f32(0.05, 1.2)];
        let ang = rng.range_f32(0.0, std::f32::consts::TAU);
        let dir = [ang.cos(), ang.sin(), rng.range_f32(-0.3, 0.3)];
        let max_dist = rng.range_f32(1.0, 6.0);
        let hit = pw.cast_ray(&world, cell, origin, dir, max_dist, None);
        assert_eq!(hit, pw.cast_ray_with(&index, &world, cell, origin, dir, max_dist, None), "ray {k}");

        // The reference: the nearest body before the walls (or the end of the ray).
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let d = [(dir[0] / len) as f64, (dir[1] / len) as f64, (dir[2] / len) as f64];
        let o = [(i as f32 + origin[0]) as f64, (j as f32 + origin[1]) as f64, origin[2] as f64];
        let wall = walls_only.cast_ray(&world, cell, origin, dir, max_dist, None).map_or(max_dist, |h| h.dist) as f64;
        let mut found: Vec<(f64, BodyId)> = bodies
            .iter()
            .filter_map(|&(id, c, yaw, z, shape)| reference_hit(o, d, c, yaw, z, shape).map(|t| (t, id)))
            .filter(|&(t, _)| t < wall)
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Skip near ties (two bodies, or a body and a wall, within a hair) and rays that start
        // inside a body.
        let tie = found.len() > 1 && found[1].0 - found[0].0 < 2e-3;
        if tie || found.first().is_some_and(|&(t, _)| wall - t < 2e-3 || t < 1e-6) {
            continue;
        }
        checked += 1;
        match found.first() {
            Some(&(t, id)) => {
                let h = hit.as_ref().unwrap_or_else(|| panic!("ray {k}: no hit, the reference hits {id} at {t}"));
                assert_eq!(h.body_id, Some(id), "ray {k}: {h:?}, the reference hits {id} at {t}");
                assert!((h.dist as f64 - t).abs() < 1e-3, "ray {k}: {} against {t}", h.dist);
                body_hits += 1;
                if pw.body(id).unwrap().pose.cell != h.cell {
                    from_next_cell += 1;
                }
            }
            None => assert!(hit.as_ref().is_none_or(|h| h.body_id.is_none()), "ray {k}: {hit:?}"),
        }
    }
    assert!(checked > 500 && body_hits > 150, "{checked} rays checked, {body_hits} body hits");
    assert!(from_next_cell > 10, "{from_next_cell} hits on a body centred in another cell");
}
