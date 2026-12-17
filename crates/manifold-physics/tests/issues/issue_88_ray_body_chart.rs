//! Issue #88 follow-up: a ray can strike a body in a cell next to the one its centre is in (over a
//! cell edge, or across a turned, mirrored or lifted link), where `PhysicsRayHit::dir` is in the
//! hit cell's chart and not the body's. `PhysicsWorld::cast_ray_with_body_chart` gives the map
//! from the body's chart into the hit cell's, so a game can push the body along the ray.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::topo::{Xf, xf_of};
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_physics::{ColliderShape, PhysicsRayHit, PhysicsWorld, RigidBody};

const EPS: f32 = 1e-4;

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < EPS)
}

fn plank(cell: CellId, x: f32, y: f32, yaw: f32, z: f32) -> RigidBody {
    let shape = ColliderShape::Box { half_extents: [0.2, 0.05, 0.5] };
    RigidBody::static_hitbox(0, None, Pose::new(cell, x, y, yaw), z, shape)
}

/// `cast_ray_with_body_chart`, checked to give the same hit as `cast_ray_with` and `cast_ray`.
fn cast(
    pw: &PhysicsWorld,
    world: &World,
    cell: CellId,
    origin: [f32; 3],
    dir: [f32; 3],
) -> Option<(PhysicsRayHit, Xf)> {
    let index = pw.body_index();
    let out = pw.cast_ray_with_body_chart(&index, world, cell, origin, dir, 12.0, None);
    let hit = out.as_ref().map(|(h, _)| h.clone());
    assert_eq!(hit, pw.cast_ray_with(&index, world, cell, origin, dir, 12.0, None));
    assert_eq!(hit, pw.cast_ray(world, cell, origin, dir, 12.0, None));
    out
}

#[test]
fn the_map_is_the_identity_in_the_bodys_own_cell_and_for_walls() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 3, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(p.base, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });

    // No bodies: the wall, with the identity.
    let pw = PhysicsWorld::new();
    let (hit, to_hit) = cast(&pw, &world, p.at(0, 1), [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]).expect("the east wall");
    assert_eq!(hit.body_id, None);
    assert_eq!(to_hit, Xf::IDENTITY);

    // A plank in the middle of (2, 1), struck there after the ray crossed two cell edges.
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(plank(p.at(2, 1), 0.5, 0.5, std::f32::consts::FRAC_PI_2, 0.0));
    let (hit, to_hit) = cast(&pw, &world, p.at(0, 1), [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]).expect("the plank");
    assert_eq!((hit.body_id, hit.cell), (Some(id), p.at(2, 1)));
    assert_eq!(to_hit, Xf::IDENTITY);

    // The same plank lying along x at (0.9, 0.5) reaches 0.1 into (3, 1); struck from there
    // (going south) the map is the shift between the two cells.
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(plank(p.at(2, 1), 0.9, 0.5, 0.0, 0.0));
    let (hit, to_hit) = cast(&pw, &world, p.at(3, 1), [0.05, 0.9, 0.5], [0.0, -1.0, 0.0]).expect("the plank");
    assert_eq!((hit.body_id, hit.cell), (Some(id), p.at(3, 1)));
    assert!(close(&to_hit.point([0.9, 0.5]), &[-0.1, 0.5]), "{to_hit:?}");
    assert!(close(&to_hit.inverse().dir3(hit.dir), &[0.0, -1.0, 0.0]), "{to_hit:?}");
}

#[test]
fn a_body_struck_across_a_link_comes_with_the_map_into_the_hit_cell() {
    for (to_edge, flip, dz) in [
        (2u8, false, 0.0f32),
        (3, false, 0.0),
        (1, false, 0.0),
        (2, true, 0.0),
        (3, true, 0.0),
        (2, false, 0.75),
    ] {
        // Room A (2 x 1) whose east edge leads onto an edge of room B (1 x 1).
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(2, 1, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let bp = b.euclidean_room(1, 1, dz, dz + 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let (qa, bc) = (a.at(1, 0), bp.at(0, 0));
        b.link_ex(qa, 0, bc, to_edge, EdgeKind::Open, flip, dz);
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::NonEuclidean,
            spawn: Pose::new(a.base, 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let link = format!("link to edge {to_edge}, mirror {flip}, lift {dz}");
        // A's chart -> B's chart, the way a walking body is carried over the edge.
        let over = xf_of(0, &world.cell(qa).edges[0]);

        // A plank in B that, seen from A, lies along x at (1.1, 0.5): it reaches 0.1 into A.
        // Struck from A going north, without the ray crossing the link.
        let at_b = over.point([1.1, 0.5]);
        let mut pw = PhysicsWorld::new();
        let id = pw.add_body(plank(bc, at_b[0], at_b[1], over.yaw(0.0), dz));
        let (hit, to_hit) = cast(&pw, &world, qa, [0.95, 0.1, 0.5], [0.0, 1.0, 0.0]).expect("the plank");
        assert_eq!((hit.body_id, hit.cell), (Some(id), qa), "{link}");
        assert!(close(&hit.dir, &[0.0, 1.0, 0.0]), "{link}: {:?}", hit.dir);
        // The body's centre, in B's chart, lands where A sees it, at A's heights.
        assert!(close(&to_hit.point3([at_b[0], at_b[1], dz]), &[1.1, 0.5, 0.0]), "{link}: {to_hit:?}");
        assert_eq!(to_hit.mirror, flip, "{link}");
        // The ray's direction in the body's own chart is A's north carried over the link.
        let push = to_hit.inverse().dir3(hit.dir);
        assert!(close(&push, &over.dir3([0.0, 1.0, 0.0])), "{link}: {push:?}");

        // A ray that crosses the link and strikes a body centred in B meets it in B's chart:
        // the identity, and `dir` is already the ray's direction there.
        let at_b = over.point([1.5, 0.5]);
        let mut pw = PhysicsWorld::new();
        let id = pw.add_body(plank(bc, at_b[0], at_b[1], over.yaw(std::f32::consts::FRAC_PI_2), dz));
        let (hit, to_hit) = cast(&pw, &world, qa, [0.2, 0.5, 0.5], [1.0, 0.0, 0.0]).expect("the plank");
        assert_eq!((hit.body_id, hit.cell), (Some(id), bc), "{link}");
        assert_eq!(to_hit, Xf::IDENTITY, "{link}");
        assert!(close(&hit.dir, &over.dir3([1.0, 0.0, 0.0])), "{link}: {:?}", hit.dir);
    }
}
