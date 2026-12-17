//! Issue #87: `PhysicsWorld::nav_blocker` makes the physics bodies obstacles of
//! `manifold_core::nav::find_path`, so a game's own agents path round crates, trees and wall
//! pieces without a second obstacle index.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, STEP_MAX, mat};
use manifold_core::world::{GeometryMode, LevelMeta, Pose, World};
use manifold_core::{Body, NavOptions, NavPath, NavPoint, find_path};
use manifold_physics::{ColliderShape, OverlapQuery, PhysicsWorld, RigidBody};

const AGENT: Body = Body { radius: BODY_R, height: BODY_H };

fn field(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(p.base, 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, spawn, ..LevelMeta::default() }), p)
}

/// The path's legs in patch coordinates (the field is one flat patch).
fn polyline(p: &Patch, path: &NavPath) -> Vec<[f32; 2]> {
    path.points
        .iter()
        .map(|pt| {
            let (x, y) = p.xy(pt.cell);
            [x as f32 + pt.pos[0], y as f32 + pt.pos[1]]
        })
        .collect()
}

#[test]
fn a_path_goes_round_bodies_and_ignores_filtered_and_out_of_band_ones() {
    let (world, p) = field(7, 5);
    let mut pw = PhysicsWorld::new();
    // A wall piece across the middle row, 1.6 cells long, turned to run north-south, with its
    // centre on a cell edge; and a barrel beside its south end.
    let shape = ColliderShape::Box { half_extents: [0.8, 0.1, 0.6] };
    let mut wall =
        RigidBody::static_hitbox(0, None, Pose::new(p.at(3, 2), 0.5, 0.0, std::f32::consts::FRAC_PI_2), 0.0, shape);
    wall.tag = "wall".into();
    let wall = pw.add_body(wall);
    let barrel = ColliderShape::Cylinder { radius: 0.2, height: 0.8 };
    pw.add_body(RigidBody::static_hitbox(0, Some("barrel".into()), Pose::new(p.at(3, 0), 0.5, 0.9, 0.0), 0.0, barrel));
    let index = pw.body_index();
    let (start, goal) = (NavPoint::new(p.at(1, 1), [0.5, 0.9]), NavPoint::new(p.at(5, 1), [0.5, 0.9]));
    let band = Some((STEP_MAX, AGENT.height));

    let blocked = pw.nav_blocker(&world, &index, AGENT.radius, band, |_| true);
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), &blocked).expect("a way round");
    assert!(!path.partial && path.length > 4.3, "a detour round the wall: {}", path.length);
    // Walking the path never overlaps a body.
    let line = polyline(&p, &path);
    for leg in line.windows(2) {
        for k in 0..=60 {
            let t = k as f32 / 60.0;
            let g = [leg[0][0] + (leg[1][0] - leg[0][0]) * t, leg[0][1] + (leg[1][1] - leg[0][1]) * t];
            let (cx, cy) = ((g[0].floor() as u32).min(6), (g[1].floor() as u32).min(4));
            let at = [g[0] - cx as f32, g[1] - cy as f32];
            let hit = pw.overlap_circle_with(
                &index,
                &world,
                p.at(cx, cy),
                at,
                AGENT.radius - 0.01,
                &OverlapQuery::default(),
                |_| true,
            );
            assert!(hit.is_empty(), "the path overlaps body {:?} at {g:?}", hit[0].body_id);
        }
    }
    // The same closure answers single spots.
    assert!(blocked(p.at(3, 1), [0.5, 0.9]) && blocked(p.at(3, 2), [0.4, 0.3]) && !blocked(p.at(1, 1), [0.5, 0.5]));
    assert!(!blocked(world.len() as u32 + 2, [0.5, 0.5]) && !blocked(p.at(1, 1), [f32::NAN, 0.5]));
    drop(blocked);

    // Without the wall (filtered out) the way is straight.
    let no_wall = pw.nav_blocker(&world, &index, AGENT.radius, band, |b| b.tag != "wall");
    let straight = find_path(&world, start, goal, AGENT, &NavOptions::default(), no_wall).unwrap();
    assert!((straight.length - 4.0).abs() < 1e-3 && straight.points.len() == 2);
    // Filtering by actor works the same way.
    let no_barrel = pw.nav_blocker(&world, &index, AGENT.radius, band, |b| b.actor_id.as_deref() != Some("barrel"));
    assert!(!no_barrel(p.at(3, 0), [0.5, 0.9]) && no_barrel(p.at(3, 1), [0.5, 0.9]));
    drop(no_barrel);

    // Lifted overhead (a lintel) or sunk to step height, the wall no longer blocks the band.
    for z in [1.2, STEP_MAX - 1.2 - 0.01] {
        pw.body_mut(wall).unwrap().z = z;
        let blocked = pw.nav_blocker(&world, &index, AGENT.radius, band, |b| b.tag == "wall");
        let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), blocked).unwrap();
        assert!((path.length - 4.0).abs() < 1e-3, "z = {z}: {}", path.length);
        // Without a band, bodies at any height count.
        let any_height = pw.nav_blocker(&world, &index, AGENT.radius, None, |b| b.tag == "wall");
        assert!(any_height(p.at(3, 1), [0.5, 0.9]));
    }
}

#[test]
fn a_goal_on_a_body_is_approached_with_a_partial_path() {
    let (world, p) = field(5, 3);
    let mut pw = PhysicsWorld::new();
    let tree = ColliderShape::Cylinder { radius: 0.3, height: 2.0 };
    pw.add_body(RigidBody::static_hitbox(0, None, Pose::new(p.at(3, 1), 0.5, 0.5, 0.0), 0.0, tree));
    let index = pw.body_index();
    let blocked = pw.nav_blocker(&world, &index, AGENT.radius, None, |_| true);
    let (start, goal) = (NavPoint::new(p.at(0, 1), [0.5, 0.5]), NavPoint::new(p.at(3, 1), [0.5, 0.5]));
    assert!(find_path(&world, start, goal, AGENT, &NavOptions::default(), &blocked).is_none());
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default().with_partial(true), &blocked).unwrap();
    assert!(path.partial);
    let end = *polyline(&p, &path).last().unwrap();
    let off = (end[0] - 3.5).hypot(end[1] - 1.5);
    assert!((0.3 + BODY_R..0.3 + BODY_R + 0.3).contains(&off), "stops beside the tree: {off}");
}

/// A small agent and a thin wall body lying between two rows of grid nodes, closer to neither
/// than the agent's radius: no leg of the path crosses it.
#[test]
fn a_small_agent_is_not_routed_through_a_thin_wall_body() {
    let (world, p) = field(3, 3);
    let small = Body { radius: 0.05, height: BODY_H };
    let mut pw = PhysicsWorld::new();
    // 0.05 cells thick at x = 1.4 of the field (between the nodes at 1.3 and 1.5), 2 cells
    // long from the south side.
    let wall = ColliderShape::Box { half_extents: [0.025, 1.0, 0.6] };
    let mut body = RigidBody::static_hitbox(0, None, Pose::new(p.at(1, 1), 0.4, 0.0, 0.0), 0.0, wall);
    body.blocks_npcs = true;
    pw.add_body(body);
    let index = pw.body_index();
    let blocked = pw.nav_blocker(&world, &index, small.radius, Some((0.0, small.height)), |b| b.blocks_npcs);
    let (start, goal) = (NavPoint::new(p.at(0, 0), [0.5, 0.5]), NavPoint::new(p.at(2, 0), [0.5, 0.5]));
    let path = find_path(&world, start, goal, small, &NavOptions::default(), &blocked).expect("round the wall's end");
    assert!(!path.partial && path.length > 3.5, "round the north end: {}", path.length);
    let line = polyline(&p, &path);
    for leg in line.windows(2) {
        for k in 0..=200 {
            let t = k as f32 / 200.0;
            let g = [leg[0][0] + (leg[1][0] - leg[0][0]) * t, leg[0][1] + (leg[1][1] - leg[0][1]) * t];
            let (cx, cy) = ((g[0].floor() as u32).min(2), (g[1].floor() as u32).min(2));
            let at = [g[0] - cx as f32, g[1] - cy as f32];
            let hit = pw.overlap_circle_with(
                &index,
                &world,
                p.at(cx, cy),
                at,
                small.radius,
                &OverlapQuery::default(),
                |_| true,
            );
            assert!(hit.is_empty(), "the path crosses the wall at {g:?}: {line:?}");
        }
    }
}

/// Measurement, not a pass/fail test:
/// `cargo test --release -p manifold-physics --test issues issue_87_nav_blocker -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement; run by hand in release"]
fn measure_find_path_in_a_forest() {
    let side = 52;
    let (world, p) = field(side, side);
    let mut pw = PhysicsWorld::new();
    for k in 0..2571u32 {
        // A trunk in every cell, off-centre so that straight lines are blocked now and then.
        let (x, y) = (0.3 + 0.4 * ((k * 7 % 10) as f32 / 10.0), 0.3 + 0.4 * ((k * 3 % 10) as f32 / 10.0));
        let trunk = ColliderShape::Cylinder { radius: 0.12, height: 1.6 };
        pw.add_body(RigidBody::static_hitbox(0, None, Pose::new(k, x, y, 0.0), 0.0, trunk));
    }
    let start = NavPoint::new(p.at(10, 10), [0.05, 0.05]);
    for (gx, gy) in [(12u32, 11u32), (18, 16), (24, 13)] {
        let goal = NavPoint::new(p.at(gx, gy), [0.95, 0.05]);
        let runs = 50;
        let t = std::time::Instant::now();
        let mut found = None;
        for _ in 0..runs {
            let index = pw.body_index();
            let blocked = pw.nav_blocker(&world, &index, AGENT.radius, Some((STEP_MAX, AGENT.height)), |_| true);
            found = find_path(&world, start, goal, AGENT, &NavOptions::default(), blocked);
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / runs as f64;
        let path = found.expect("a path between the trunks");
        println!(
            "{} cells away: {us:.0} us per plan (index included), {} waypoints, {:.1} cells long",
            gx - 10 + gy - 10,
            path.points.len(),
            path.length
        );
    }
}
