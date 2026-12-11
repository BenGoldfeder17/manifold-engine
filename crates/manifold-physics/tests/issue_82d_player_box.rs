//! The player collides with, pushes and stands on a box body's real footprint (a rectangle turned
//! with the body and mapped through portals), not a disc of its larger half size; bodies two
//! portal steps away count, and a long box further; spheres and cylinders keep the circle tests
//! and the two-step reach, wherever a long box is.

use std::f32::consts::FRAC_PI_2;

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_R, mat};
use manifold_core::motion::{Body as MotionBody, try_move};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_physics::{
    CharacterMoveCmd, CharacterPhysics, ColliderShape, PhysicsWorld, PlayerProbe, RigidBody,
    circle_box_contact_xy, step_character_physics_ex,
};

const DT: f32 = 1.0 / 60.0;
const R: f32 = 0.25;
const H: f32 = 0.92;
const TOL: f32 = 1e-4;

/// A 5x5 open-sky room: interior edges are open links with no transform, so a pose in cell
/// `(cx, cy)` lies at `(cx + x, cy + y)` in one shared frame.
fn open_room() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(5, 5, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(patch.at(2, 2), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, patch)
}

/// A pose's position in the room's shared frame.
fn global(patch: &Patch, pose: Pose) -> [f32; 2] {
    let (cx, cy) = patch.xy(pose.cell);
    [cx as f32 + pose.x, cy as f32 + pose.y]
}

/// The box's centre: (0.5, 0.5) of the centre cell.
const BOX_C: [f32; 2] = [2.5, 2.5];

fn boxed(half: [f32; 3]) -> ColliderShape {
    ColliderShape::Box { half_extents: half }
}

fn static_box(patch: &Patch, half: [f32; 3], yaw: f32) -> PhysicsWorld {
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        Some("hedge".into()),
        Pose::new(patch.at(2, 2), 0.5, 0.5, yaw),
        0.0,
        boxed(half),
    ));
    pw
}

/// One separation from a standing start (feet at 0, at rest).
fn separate(pw: &PhysicsWorld, world: &World, pose: Pose, radius: f32) -> Pose {
    let mut phys = CharacterPhysics::default();
    pw.separate_player_from_bodies(world, pose, &mut phys, radius, H)
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn contact_fn_cases() {
    // Outside, beside the long face: normal straight out, depth = radius - gap.
    let (n, d) = circle_box_contact_xy([0.0, 0.3], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 0.0, 1e-6) && close(n[1], 1.0, 1e-6), "n={n:?}");
    assert!(close(d, 0.05, 1e-6), "d={d}");
    // Outside, too far: no contact (a disc of the larger half size would touch).
    assert_eq!(circle_box_contact_xy([0.0, 0.6], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]), None);
    // Outside a corner: normal along the diagonal.
    let (n, d) = circle_box_contact_xy([1.0, 0.2], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]).unwrap();
    let s = std::f32::consts::FRAC_1_SQRT_2;
    assert!(close(n[0], s, 1e-5) && close(n[1], s, 1e-5), "n={n:?}");
    assert!(close(d, 0.25 - 0.1 * 2f32.sqrt(), 1e-5), "d={d}");
    // Inside: leaves along the face of least penetration (the near long face).
    let (n, d) = circle_box_contact_xy([0.5, -0.06], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 0.0, 1e-6) && close(n[1], -1.0, 1e-6), "n={n:?}");
    assert!(close(d, 0.04 + 0.25, 1e-5), "d={d}");
    // Inside near the end: the short face is nearer.
    let (n, d) = circle_box_contact_xy([0.85, 0.0], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 1.0, 1e-6) && close(n[1], 0.0, 1e-6), "n={n:?}");
    assert!(close(d, 0.05 + 0.25, 1e-5), "d={d}");
    // Exactly at the centre of a square: + axis.
    let (n, _) = circle_box_contact_xy([0.0, 0.0], 0.25, [0.0, 0.0], 0.0, [0.2, 0.2]).unwrap();
    assert_eq!(n, [1.0, 0.0]);
    // On an edge: depth is the radius, normal out of that face.
    let (n, d) = circle_box_contact_xy([0.3, 0.1], 0.25, [0.0, 0.0], 0.0, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 0.0, 1e-6) && close(n[1], 1.0, 1e-6), "n={n:?}");
    assert!(close(d, 0.25, 1e-6), "d={d}");
    // Turned 90 degrees about an off-origin centre: the axes swap.
    let (n, d) = circle_box_contact_xy([1.3, 1.0], 0.25, [1.0, 1.0], FRAC_PI_2, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 1.0, 1e-5) && close(n[1], 0.0, 1e-5), "n={n:?}");
    assert!(close(d, 0.05, 1e-5), "d={d}");
    let (n, d) = circle_box_contact_xy([1.0, 2.0], 0.25, [1.0, 1.0], FRAC_PI_2, [0.9, 0.1]).unwrap();
    assert!(close(n[0], 0.0, 1e-5) && close(n[1], 1.0, 1e-5), "n={n:?}");
    assert!(close(d, 0.15, 1e-5), "d={d}");
    // Turned 45 degrees: a point on the rotated long axis, beyond the end.
    let (s45, c45) = std::f32::consts::FRAC_PI_4.sin_cos();
    let (n, d) =
        circle_box_contact_xy([c45, s45], 0.25, [0.0, 0.0], std::f32::consts::FRAC_PI_4, [0.9, 0.1]).unwrap();
    assert!(close(n[0], c45, 1e-5) && close(n[1], s45, 1e-5), "n={n:?}");
    assert!(close(d, 0.15, 1e-5), "d={d}");
    // Negative half sizes are taken as their absolute value.
    assert_eq!(
        circle_box_contact_xy([0.0, 0.3], 0.25, [0.0, 0.0], 0.0, [-0.2, 0.1]),
        circle_box_contact_xy([0.0, 0.3], 0.25, [0.0, 0.0], 0.0, [0.2, 0.1])
    );
    assert!(circle_box_contact_xy([0.0, 0.3], 0.25, [0.0, 0.0], 0.0, [-0.2, 0.1]).is_some());
    // Non-finite input: no contact, no panic.
    assert_eq!(circle_box_contact_xy([f32::NAN, 0.0], 0.25, [0.0, 0.0], 0.0, [0.2, 0.1]), None);
    assert_eq!(circle_box_contact_xy([0.0, 0.0], f32::NAN, [0.0, 0.0], 0.0, [0.2, 0.1]), None);
    assert_eq!(circle_box_contact_xy([0.0, 0.0], 0.25, [0.0, f32::INFINITY], 0.0, [0.2, 0.1]), None);
    assert_eq!(circle_box_contact_xy([0.0, 0.0], 0.25, [0.0, 0.0], f32::NAN, [0.2, 0.1]), None);
    assert_eq!(circle_box_contact_xy([0.0, 0.0], 0.25, [0.0, 0.0], 0.0, [f32::NAN, 0.1]), None);
}

#[test]
fn long_box_blocks_only_its_footprint() {
    let (world, patch) = open_room();
    let pw = static_box(&patch, [0.9, 0.1, 0.5], 0.0);

    // 0.6 across: outside the footprint (0.1 + 0.25 = 0.35); the old disc (1.15) pushed.
    let pose = Pose::new(patch.at(2, 3), 0.5, 0.1, 0.0);
    assert_eq!(separate(&pw, &world, pose, R), pose, "not moved at 0.6 across");

    // 0.3 across: pushed out to the long face.
    let pose = Pose::new(patch.at(2, 2), 0.5, 0.8, 0.0);
    let g = global(&patch, separate(&pw, &world, pose, R));
    assert!(g[1] - BOX_C[1] >= 0.35 - TOL, "0.3 across pushed to {}", g[1] - BOX_C[1]);
    assert!(close(g[0], BOX_C[0], TOL), "pushed straight out, x={}", g[0]);

    // 1.0 along: pushed out to the end face.
    let pose = Pose::new(patch.at(3, 2), 0.5, 0.5, 0.0);
    let g = global(&patch, separate(&pw, &world, pose, R));
    assert!(g[0] - BOX_C[0] >= 1.15 - TOL, "1.0 along pushed to {}", g[0] - BOX_C[0]);
    assert!(close(g[1], BOX_C[1], TOL), "pushed straight out, y={}", g[1]);
}

#[test]
fn turned_box() {
    let (world, patch) = open_room();
    let pw = static_box(&patch, [0.9, 0.1, 0.5], FRAC_PI_2);

    // 0.6 east is now across the box: not moved.
    let pose = Pose::new(patch.at(3, 2), 0.1, 0.5, 0.0);
    assert_eq!(separate(&pw, &world, pose, R), pose, "not moved at 0.6 across");

    // 0.3 east: pushed out to the long face.
    let pose = Pose::new(patch.at(2, 2), 0.8, 0.5, 0.0);
    let g = global(&patch, separate(&pw, &world, pose, R));
    assert!(g[0] - BOX_C[0] >= 0.35 - TOL, "0.3 across pushed to {}", g[0] - BOX_C[0]);
    assert!(close(g[1], BOX_C[1], TOL), "y={}", g[1]);

    // 1.0 north is now along the box: pushed out to the end face.
    let pose = Pose::new(patch.at(2, 3), 0.5, 0.5, 0.0);
    let g = global(&patch, separate(&pw, &world, pose, R));
    assert!(g[1] - BOX_C[1] >= 1.15 - TOL, "1.0 along pushed to {}", g[1] - BOX_C[1]);
    assert!(close(g[0], BOX_C[0], TOL), "x={}", g[0]);
}

/// Two 1x1 open-sky rooms A and C, A's east edge glued to `c_edge` of C.
fn two_rooms(c_edge: u8, flip: bool) -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let c = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link_ex(a.at(0, 0), 0, c.at(0, 0), c_edge, EdgeKind::Open, flip, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, a.at(0, 0), c.at(0, 0))
}

fn one_box(cell: u32, x: f32, y: f32, yaw: f32) -> PhysicsWorld {
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        None,
        Pose::new(cell, x, y, yaw),
        0.0,
        boxed([0.3, 0.1, 0.5]),
    ));
    pw
}

/// One gluing of `box_through_a_portal_and_a_mirror`: the box at `c_pt` in C, and the same box
/// worked out by hand in A (`a_pt`, `a_yaw`).
struct GluingCase {
    name: &'static str,
    c_edge: u8,
    flip: bool,
    c_pt: [f32; 2],
    a_pt: [f32; 2],
    a_yaw: f32,
}

#[test]
fn box_through_a_portal_and_a_mirror() {
    let yaw = 30f32.to_radians();
    let radius = 0.3;
    let cases = [
        // Rotated: A east to C south; (u, v) of C is (1 + v, 1 - u) in A, a yaw t is t - 90.
        GluingCase {
            name: "rotated",
            c_edge: 3,
            flip: false,
            c_pt: [0.5, 0.25],
            a_pt: [1.25, 0.5],
            a_yaw: yaw - FRAC_PI_2,
        },
        // Mirrored: A east to C west, flipped; (u, v) is (1 + u, 1 - v), a yaw t is -t.
        GluingCase {
            name: "mirrored",
            c_edge: 2,
            flip: true,
            c_pt: [0.25, 0.4],
            a_pt: [1.25, 0.6],
            a_yaw: -yaw,
        },
    ];
    for GluingCase { name, c_edge, flip, c_pt, a_pt, a_yaw } in cases {
        let (world, a, c) = two_rooms(c_edge, flip);
        let player = Pose::new(a, 0.85, 0.5, 0.0);

        let through = separate(&one_box(c, c_pt[0], c_pt[1], yaw), &world, player, radius);
        let expected = separate(&one_box(a, a_pt[0], a_pt[1], a_yaw), &world, player, radius);
        let unmapped = separate(&one_box(a, a_pt[0], a_pt[1], yaw), &world, player, radius);

        assert_ne!(expected, player, "{name}: the footprint overlaps the player");
        assert_eq!(through.cell, expected.cell, "{name}");
        assert!(
            close(through.x, expected.x, TOL) && close(through.y, expected.y, TOL),
            "{name}: through the portal {through:?}, expected {expected:?}"
        );
        let diff = (unmapped.x - expected.x).hypot(unmapped.y - expected.y);
        assert!(diff > 1e-3, "{name}: an unmapped yaw would give the same push ({diff})");
    }
}

#[test]
fn box_two_cells_away_still_blocks() {
    let (world, patch) = open_room();
    // Half length 1.4: the box reaches from x 1.1 to 3.9, its centre two cells west of (4, 2).
    let pw = static_box(&patch, [1.4, 0.1, 0.5], 0.0);
    let pose = Pose::new(patch.at(4, 2), 0.05, 0.5, 0.0);
    let out = separate(&pw, &world, pose, R);
    let g = global(&patch, out);
    assert!(g[0] - BOX_C[0] >= 1.65 - TOL, "pushed east out of the end, at {}", g[0] - BOX_C[0]);
}

#[test]
fn support_from_a_box_two_cells_away() {
    let (world, patch) = open_room();
    // Box x 1.1..3.9 (centre 2.5), top 0.7; the player stands at x 4.05 in cell (4, 2).
    let pw = static_box(&patch, [1.4, 0.1, 0.35], 0.0);
    let pose = Pose::new(patch.at(4, 2), 0.05, 0.5, 0.0);
    assert_eq!(pw.player_support_z(&world, pose, 0.65, R, 0.24), Some(0.7));
}

/// A 7x7 open-sky room (same frame rule as `open_room`).
fn open_room_7() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(7, 7, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(patch.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, patch)
}

/// A 10.4 m hedge: half length 2.6 around (3.5, 3.5) of the 7x7 room, so its east end (x 6.1)
/// lies in cells three steps east of its own.
const HEDGE_C: [f32; 2] = [3.5, 3.5];

fn hedge(patch: &Patch, half: [f32; 3]) -> RigidBody {
    RigidBody::static_hitbox(
        0,
        Some("hedge".into()),
        Pose::new(patch.at(3, 3), 0.5, 0.5, 0.0),
        0.0,
        boxed(half),
    )
}

#[test]
fn long_box_end_blocks_three_cells_away() {
    let (world, patch) = open_room_7();
    let mut pw = PhysicsWorld::new();
    pw.add_body(hedge(&patch, [2.6, 0.1, 0.5]));
    let end = HEDGE_C[0] + 2.6 + R;

    // Standing at x 6.05, inside the footprint: pushed east out of the end face.
    let out = separate(&pw, &world, Pose::new(patch.at(6, 3), 0.05, 0.5, 0.0), R);
    let g = global(&patch, out);
    assert!(g[0] >= end - TOL, "standing in the end: pushed to x {}", g[0]);
    assert!(close(g[1], HEDGE_C[1], TOL), "pushed straight out, y={}", g[1]);

    // Walking west along the hedge's axis into its end: stopped at the end face, never popped
    // sideways.
    let mut pose = Pose::new(patch.at(6, 3), 0.7, 0.5, std::f32::consts::PI);
    let mut phys = CharacterPhysics {
        grounded: true,
        ..CharacterPhysics::default()
    };
    let cmd = CharacterMoveCmd {
        wish_vel_xy: [-2.0, 0.0],
        radius: R,
        ..CharacterMoveCmd::default()
    };
    for frame in 0..240 {
        let (env, _) = pw.sample_player_environment(&world, pose, phys.z, R, H, DT);
        pose = step_character_physics_ex(&world, pose, &mut phys, &cmd, &env, DT).pose;
        pose = pw.separate_player_from_bodies(&world, pose, &mut phys, R, H);
        let g = global(&patch, pose);
        assert!(g[0] >= end - TOL, "frame {frame}: walked into the end, x {}", g[0]);
        assert!(close(g[1], HEDGE_C[1], TOL), "frame {frame}: popped sideways, y {}", g[1]);
    }
}

#[test]
fn support_and_push_from_a_long_box_three_cells_away() {
    let (world, patch) = open_room_7();
    // Top 0.7; the player stands over its end at x 6.05.
    let mut pw = PhysicsWorld::new();
    pw.add_body(hedge(&patch, [2.6, 0.1, 0.35]));
    let pose = Pose::new(patch.at(6, 3), 0.05, 0.5, 0.0);
    assert_eq!(pw.player_support_z(&world, pose, 0.65, R, 0.24), Some(0.7));

    // A dynamic plank of the same size is pushed west by a player touching its east end.
    let plank = |player: Option<Pose>| {
        let mut pw = PhysicsWorld::new();
        let id = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(patch.at(3, 3), 0.5, 0.5, 0.0),
            0.0,
            boxed([2.6, 0.1, 0.3]),
            20.0,
            0.1,
        ));
        for _ in 0..30 {
            let probes: Vec<PlayerProbe> = player
                .map(|pose| PlayerProbe {
                    pose,
                    z: 0.0,
                    vel: [0.0; 3],
                    radius: R,
                    height: H,
                    targetable: true,
                })
                .into_iter()
                .collect();
            pw.step_players(&world, &probes, DT);
        }
        global(&patch, pw.body(id).unwrap().pose)
    };
    let control = plank(None);
    let pushed = plank(Some(pose));
    assert!(pushed[0] < control[0] - 0.01, "pushed west: {pushed:?} vs {control:?}");
}

#[test]
fn huge_and_bad_box_sizes_do_not_panic() {
    let (world, patch) = open_room_7();
    let pose = Pose::new(patch.at(6, 3), 0.05, 0.5, 0.0);
    for half in [
        [1e30, 0.1, 0.5],
        [f32::INFINITY, 0.1, 0.5],
        [f32::NAN, 0.1, 0.5],
        [-2.6, -0.1, 0.5],
        [0.0, 0.0, 0.5],
    ] {
        let mut pw = PhysicsWorld::new();
        pw.add_body(hedge(&patch, half));
        let out = separate(&pw, &world, pose, R);
        assert!(out.x.is_finite() && out.y.is_finite(), "{half:?}: {out:?}");
        let _ = pw.player_support_z(&world, pose, 0.65, R, 0.24);
    }
}

#[test]
fn no_support_beside_a_long_box() {
    let (world, patch) = open_room();
    let pw = static_box(&patch, [0.9, 0.1, 0.35], 0.0);
    // 0.5 across, feet just below the top (0.7).
    let beside = Pose::new(patch.at(2, 3), 0.5, 0.0, 0.0);
    assert_eq!(pw.player_support_z(&world, beside, 0.65, R, 0.24), None);
    // Directly above the box, near one end.
    let above = Pose::new(patch.at(3, 2), 0.2, 0.5, 0.0);
    assert_eq!(pw.player_support_z(&world, above, 0.65, R, 0.24), Some(0.7));
}

/// Walk east at `y` (in the box cell's row) from 1.3 west of the box centre to 1.3 east of it;
/// returns the highest `phys.z` seen.
fn walk_past_low_box(y: f32) -> f32 {
    let (world, patch) = open_room();
    let mut pw = static_box(&patch, [0.6, 0.1, 0.1], 0.0);
    let mut pose = Pose::new(patch.at(1, 2), 0.2, y, 0.0);
    let mut phys = CharacterPhysics {
        z: 0.0,
        grounded: true,
        ..CharacterPhysics::default()
    };
    let cmd = CharacterMoveCmd {
        wish_vel_xy: [2.0, 0.0],
        radius: R,
        ..CharacterMoveCmd::default()
    };
    let mut max_z = phys.z;
    let mut frames = 0;
    while global(&patch, pose)[0] < BOX_C[0] + 1.3 {
        let (env, _) = pw.sample_player_environment(&world, pose, phys.z, R, H, DT);
        pose = step_character_physics_ex(&world, pose, &mut phys, &cmd, &env, DT).pose;
        pose = pw.separate_player_from_bodies(&world, pose, &mut phys, R, H);
        max_z = max_z.max(phys.z);
        frames += 1;
        assert!(frames < 600, "the walk got stuck at {pose:?}");
    }
    max_z
}

#[test]
fn beside_a_low_box_is_not_lifted() {
    // 0.3 across the long side: outside the footprint (0.1 + 0.65 * 0.25); the old disc lifted.
    let max_z = walk_past_low_box(0.8);
    assert!(max_z < 1e-4, "lifted onto air beside the box: z={max_z}");
    // Along the long axis, over the box: stepped up onto its top.
    let max_z = walk_past_low_box(0.5);
    assert!(close(max_z, 0.2, 1e-3), "stepped onto the box: z={max_z}");
}

/// Crate position (x, y in the centre cell) after `steps` steps, with or without a player standing at
/// `player`.
fn crate_after(player: Option<Pose>, steps: usize) -> [f32; 2] {
    let (world, patch) = open_room();
    let mut pw = PhysicsWorld::new();
    let id = pw.add_body(RigidBody::dynamic_prop(
        0,
        None,
        Pose::new(patch.at(2, 2), 0.5, 0.5, 0.0),
        0.0,
        boxed([0.6, 0.1, 0.3]),
        20.0,
        0.1,
    ));
    for _ in 0..steps {
        let probes: Vec<PlayerProbe> = player
            .map(|pose| PlayerProbe {
                pose,
                z: 0.0,
                vel: [0.0; 3],
                radius: R,
                height: H,
                targetable: true,
            })
            .into_iter()
            .collect();
        pw.step_players(&world, &probes, DT);
    }
    let b = pw.body(id).unwrap();
    global(&patch, b.pose)
}

#[test]
fn push_moves_a_box_crate_only_on_contact() {
    let (_, patch) = open_room();
    let control = crate_after(None, 30);
    // 0.6 across: outside the footprint (the old disc reached 0.85).
    let beside = crate_after(Some(Pose::new(patch.at(2, 3), 0.5, 0.1, 0.0)), 30);
    assert!(
        close(beside[0], control[0], 1e-6) && close(beside[1], control[1], 1e-6),
        "moved without contact: {beside:?} vs {control:?}"
    );
    // 0.3 across: touching the long face, the crate is pushed away (south).
    let touching = crate_after(Some(Pose::new(patch.at(2, 2), 0.5, 0.8, 0.0)), 30);
    let moved = (touching[0] - control[0]).hypot(touching[1] - control[1]);
    assert!(moved > 0.01, "pushed by {moved}");
    assert!(touching[1] < control[1], "pushed away from the player: {touching:?}");
}

#[test]
fn cylinders_are_unchanged() {
    let (world, patch) = open_room();
    let cell = patch.at(2, 2);
    let (cr, ch) = (0.2, 1.0);
    let mut pw = PhysicsWorld::new();
    pw.add_body(RigidBody::static_hitbox(
        0,
        None,
        Pose::new(cell, 0.5, 0.5, 0.7),
        0.0,
        ColliderShape::Cylinder { radius: cr, height: ch },
    ));
    let pose = Pose::new(cell, 0.75, 0.6, 0.3);
    let v0 = [-1.0f32, -0.3, 0.0];
    let mut phys = CharacterPhysics {
        vel: v0,
        ..CharacterPhysics::default()
    };
    let out = pw.separate_player_from_bodies(&world, pose, &mut phys, R, H);

    // The old circle rule, written out.
    let dx = pose.x - 0.5;
    let dy = pose.y - 0.5;
    let min_d = R + cr;
    let dist = (dx * dx + dy * dy).sqrt();
    let n = [dx / dist, dy / dist];
    let pen = min_d - dist;
    let push = [n[0] * pen, n[1] * pen];
    let mv = try_move(&world, cell, [pose.x, pose.y], push, MotionBody { radius: R, height: H });
    assert_eq!(out.cell, mv.cell);
    assert_eq!(out.x.to_bits(), mv.p[0].to_bits(), "x {} vs {}", out.x, mv.p[0]);
    assert_eq!(out.y.to_bits(), mv.p[1].to_bits(), "y {} vs {}", out.y, mv.p[1]);
    let mut v = v0;
    let vn = v[0] * n[0] + v[1] * n[1];
    assert!(vn < 0.0);
    v[0] -= n[0] * vn;
    v[1] -= n[1] * vn;
    assert_eq!(phys.vel[0].to_bits(), v[0].to_bits());
    assert_eq!(phys.vel[1].to_bits(), v[1].to_bits());
}

/// A 1x1 open-sky room.
fn unit_room(b: &mut WorldBuilder) -> u32 {
    b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0)
}

/// Five 1x1 rooms glued into a "four right turns" loop: A east -> K, K north -> L, L west -> M,
/// M south -> N. Unfolded from A, N lands exactly on A (four steps), but N is another place.
/// A separate 5x1 room, connected to nothing, holds a 6 m hedge. Returns (world, A, N, hedge).
fn four_turn_loop() -> (World, u32, u32, RigidBody) {
    let mut b = WorldBuilder::new();
    let a = unit_room(&mut b);
    let k = unit_room(&mut b);
    let l = unit_room(&mut b);
    let m = unit_room(&mut b);
    let n = unit_room(&mut b);
    let far = b.euclidean_room(5, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link(a, 0, k, 2, EdgeKind::Open);
    b.link(k, 1, l, 3, EdgeKind::Open);
    b.link(l, 2, m, 0, EdgeKind::Open);
    b.link(m, 3, n, 1, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let hedge = RigidBody::static_hitbox(
        2,
        Some("hedge".into()),
        Pose::new(far.at(2, 0), 0.5, 0.5, 0.0),
        0.0,
        boxed([1.5, 0.1, 0.5]),
    );
    (world, a, n, hedge)
}

#[test]
fn a_long_box_elsewhere_does_not_bring_bodies_through_a_loop() {
    let (world, a, n, hedge) = four_turn_loop();
    let npc = RigidBody::static_hitbox(
        0,
        Some("npc".into()),
        Pose::new(n, 0.5, 0.5, 0.0),
        0.0,
        ColliderShape::Cylinder { radius: 0.2, height: 1.8 },
    );
    let crate_n = RigidBody::static_hitbox(
        1,
        None,
        Pose::new(n, 0.5, 0.5, 0.0),
        0.0,
        boxed([0.3, 0.3, 0.35]),
    );
    let player = Pose::new(a, 0.6, 0.5, 0.0);
    for with_hedge in [false, true] {
        let mut pw = PhysicsWorld::new();
        pw.add_body(npc.clone());
        if with_hedge {
            pw.add_body(hedge.clone());
        }
        let out = separate(&pw, &world, player, BODY_R);
        assert_eq!(out, player, "hedge={with_hedge}: pushed by a body in N");

        let mut pw = PhysicsWorld::new();
        pw.add_body(crate_n.clone());
        if with_hedge {
            pw.add_body(hedge.clone());
        }
        let support = pw.player_support_z(&world, player, 0.65, BODY_R, 0.24);
        assert_eq!(support, None, "hedge={with_hedge}: held up by a crate in N");
    }

    // A dynamic crate in N is not pushed by the player in A either.
    let crate_after = |player: Option<Pose>| {
        let mut pw = PhysicsWorld::new();
        pw.add_body(hedge.clone());
        let id = pw.add_body(RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(n, 0.5, 0.5, 0.0),
            0.0,
            boxed([0.3, 0.3, 0.3]),
            20.0,
            0.1,
        ));
        for _ in 0..30 {
            let probes: Vec<PlayerProbe> = player
                .map(|pose| PlayerProbe {
                    pose,
                    z: 0.0,
                    vel: [0.0; 3],
                    radius: BODY_R,
                    height: H,
                    targetable: true,
                })
                .into_iter()
                .collect();
            pw.step_players(&world, &probes, DT);
        }
        let p = pw.body(id).unwrap().pose;
        (p.cell, p.x, p.y)
    };
    assert_eq!(crate_after(Some(player)), crate_after(None), "crate in N pushed from A");
}

/// Three right turns that do not lead back: A north -> P, P east -> Q, Q south -> R. Unfolded
/// from A, R (three steps) lands where K, A's real east neighbour, is. A 1.6 m crate (half 0.4 x
/// 0.4 cells) sits in a separate room connected to nothing.
#[test]
fn an_ordinary_crate_elsewhere_does_not_widen_the_search() {
    let mut b = WorldBuilder::new();
    let a = unit_room(&mut b);
    let k = unit_room(&mut b);
    let p = unit_room(&mut b);
    let q = unit_room(&mut b);
    let r = unit_room(&mut b);
    let far = unit_room(&mut b);
    b.link(a, 0, k, 2, EdgeKind::Open);
    b.link(a, 1, p, 3, EdgeKind::Open);
    b.link(p, 0, q, 2, EdgeKind::Open);
    b.link(q, 3, r, 1, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    // An NPC-sized hitbox in R near its west side: in A's chart it is at x 1.2, inside K.
    let npc = RigidBody::static_hitbox(
        0,
        Some("npc".into()),
        Pose::new(r, 0.2, 0.5, 0.0),
        0.0,
        ColliderShape::Cylinder { radius: 0.2, height: 1.8 },
    );
    let crate_far = RigidBody::static_hitbox(
        1,
        None,
        Pose::new(far, 0.5, 0.5, 0.0),
        0.0,
        boxed([0.4, 0.4, 0.4]),
    );
    let player = Pose::new(a, 0.85, 0.5, 0.0);
    for with_crate in [false, true] {
        let mut pw = PhysicsWorld::new();
        pw.add_body(npc.clone());
        if with_crate {
            pw.add_body(crate_far.clone());
        }
        let out = separate(&pw, &world, player, BODY_R);
        assert_eq!(out, player, "crate={with_crate}: pushed by a body in R");
    }
}
