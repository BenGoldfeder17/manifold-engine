//! `manifold_core::follow`: the portal-aware follow camera. `walk_segment` walks a straight segment
//! through the cell graph and stops a clearance short of the first surface; `follow_camera` walks
//! from an anchor to a pivot above and beside it, then back from the pivot against the view, so
//! the camera follows portals, rotated and mirrored charts and height seams, and stays in front of
//! walls, closed doors, floors and ceilings.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{EYE, WALL_T, mat};
use manifold_core::follow::{
    CAMERA_CLEARANCE, FollowCamera, FollowOffsets, MAX_FOLLOW_LEG, follow_camera, walk_segment,
};
use manifold_core::solid::solid_at;
use manifold_core::topo::{Xf, edge_xf};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Plane, World};

const FOV: f32 = 1.1;
const RIG: FollowOffsets = FollowOffsets {
    distance: 1.4,
    height: 0.2,
    shoulder: 0.3,
};

fn room(b: &mut WorldBuilder, w: u32, h: u32, ceil: f32) -> Patch {
    b.euclidean_room(w, h, 0.0, ceil, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0)
}

fn one_room(w: u32, h: u32, ceil: f32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, w, h, ceil);
    (b.finish(LevelMeta::default()), r)
}

/// How A's west edge of `A.at(0, 1)` is glued to room B.
#[derive(Clone, Copy, Debug)]
enum Seam {
    /// `link(A.at(0,1), 2, B.at(1,2), 1, Open)`: a quarter turn.
    Rotated,
    /// `link_ex(A.at(0,1), 2, B.at(2,1), 0, Open, true, 0.0)`.
    Mirrored,
    /// `link(A.at(0,1), 2, B.at(2,1), 0, Wall)`: linked, but a whole wall slab.
    ClosedDoor,
    /// `link(A.at(0,1), 2, B.at(2,1), 0, Door)`.
    Door,
    /// B's floor at `dz` and ceiling at `2.0 + dz`, `link_ex(.., Open, false, dz)`.
    Height(f32),
    /// B's floor at 0, glued with `dz` (negative: the leg enters B below its floor).
    Riser(f32),
}

/// Two 3x3 rooms A and B (ceilings 2.0 above their floors) joined by `seam`.
fn two_rooms(seam: Seam) -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 3, 2.0);
    let bp = match seam {
        Seam::Height(dz) => b.euclidean_room(
            3,
            3,
            dz,
            2.0 + dz,
            mat::CONCRETE,
            mat::BRICK,
            mat::CEIL_TILE,
            false,
            0,
        ),
        _ => room(&mut b, 3, 3, 2.0),
    };
    let (west, open) = (a.at(0, 1), EdgeKind::Open);
    match seam {
        Seam::Rotated => b.link(west, 2, bp.at(1, 2), 1, open),
        Seam::Mirrored => b.link_ex(west, 2, bp.at(2, 1), 0, open, true, 0.0),
        Seam::ClosedDoor => b.link(west, 2, bp.at(2, 1), 0, EdgeKind::Wall),
        Seam::Door => b.link(west, 2, bp.at(2, 1), 0, EdgeKind::Door),
        Seam::Height(dz) | Seam::Riser(dz) => b.link_ex(west, 2, bp.at(2, 1), 0, open, false, dz),
    }
    (b.finish(LevelMeta::default()), a, bp)
}

fn near(a: f32, b: f32, tol: f32, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tolerance {tol})");
}

fn near3(a: [f32; 3], b: [f32; 3], tol: f32, what: &str) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() <= tol, "{what}: {a:?} vs {b:?} (tolerance {tol})");
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// Angle difference folded into `-PI..PI`.
fn angle_diff(a: f32, b: f32) -> f32 {
    (a - b + PI).rem_euclid(TAU) - PI
}

fn place(world: &World, cell: CellId, anchor: [f32; 3], yaw: f32, pitch: f32, mirror: bool, o: FollowOffsets) -> FollowCamera {
    follow_camera(world, cell, anchor, yaw, pitch, mirror, o, FOV)
        .unwrap_or_else(|| panic!("no camera for cell {cell} anchor {anchor:?} yaw {yaw} pitch {pitch}"))
}

/// The camera's centre ray runs back through the pivot: a clearance-free walk from the camera along
/// its forward for `boom` cells is not blocked and ends at the pivot.
fn assert_centre_ray(world: &World, fc: &FollowCamera, what: &str) {
    let fwd = fc.camera.basis().0;
    let r = walk_segment(world, fc.camera.cell, fc.camera.pos, fwd, fc.boom, 0.0)
        .unwrap_or_else(|| panic!("{what}: centre ray walk refused"));
    assert!(!r.blocked, "{what}: centre ray blocked at {} of {} ({r:?})", r.reach, fc.boom);
    assert_eq!(r.cell, fc.pivot_cell, "{what}: centre ray ends in another cell ({r:?}, {fc:?})");
    near3(r.pos, fc.pivot_pos, 1.0e-3, &format!("{what}: centre ray end vs pivot"));
}

/// Where the anchor appears across the screen: its offset from the camera (anchor carried into the
/// camera's chart) along the camera's screen right.
fn anchor_screen_x(fc: &FollowCamera, anchor: [f32; 3]) -> f32 {
    let a = fc.xf.point3(anchor);
    let v = [a[0] - fc.camera.pos[0], a[1] - fc.camera.pos[1], a[2] - fc.camera.pos[2]];
    dot(v, fc.camera.basis().1)
}

#[test]
fn open_room_offsets_are_exact() {
    let (w, r) = one_room(5, 5, 2.0);
    let anchor = [0.5, 0.5, EYE];
    let fc = place(&w, r.at(2, 2), anchor, 0.0, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, r.at(1, 2));
    near3(fc.camera.pos, [0.1, 0.2, 1.02], 1.0e-4, "camera east-facing");
    near(fc.camera.yaw, 0.0, 1.0e-6, "camera yaw");
    assert_eq!(fc.camera.pitch, 0.0);
    assert_eq!(fc.camera.roll, 0.0);
    assert_eq!(fc.camera.fov_y, FOV);
    assert!(!fc.camera.mirror);
    assert_eq!(fc.boom, 1.4, "nothing behind: the full distance");
    near3(fc.pivot_offset, [0.0, -0.3, 0.2], 1.0e-5, "pivot offset");
    assert_eq!(fc.pivot_cell, r.at(2, 2));
    near3(fc.pivot_pos, [0.5, 0.2, 1.02], 1.0e-5, "pivot");
    near3(fc.pivot_dir, [1.0, 0.0, 0.0], 1.0e-6, "pivot dir");
    assert!(fc.xf.is_pure_translation() && fc.xf.dz == 0.0, "{:?}", fc.xf);
    near(fc.xf.t[0], 1.0, 1.0e-6, "one cell west: +1 in x");
    assert_centre_ray(&w, &fc, "east-facing");

    let fc = place(&w, r.at(2, 2), anchor, FRAC_PI_2, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, r.at(2, 1));
    near3(fc.camera.pos, [0.8, 0.1, 1.02], 1.0e-4, "camera north-facing");
    near(fc.camera.yaw, FRAC_PI_2, 1.0e-6, "camera yaw north");
    assert_eq!(fc.boom, 1.4);
    assert_centre_ray(&w, &fc, "north-facing");
}

#[test]
fn unblocked_walks_return_the_full_length() {
    // Across the 5x5 room: from the centre cell east, 2.3 cells, two crossings, rising a little.
    let (w, r) = one_room(5, 5, 2.0);
    let dir = [3.0, 0.3, 0.15]; // not unit: walk_segment normalises it
    let len = 2.3;
    let s = walk_segment(&w, r.at(2, 2), [0.5, 0.5, EYE], dir, len, CAMERA_CLEARANCE).expect("walk");
    assert!(!s.blocked, "{s:?}");
    assert_eq!(s.reach, len, "an unblocked walk reports exactly len");
    assert_eq!(s.cell, r.at(4, 2));
    let n = norm(dir);
    let u = [dir[0] / n, dir[1] / n, dir[2] / n];
    near3(s.dir, u, 1.0e-6, "walk dir");
    near3(
        s.pos,
        [0.5 + u[0] * len - 2.0, 0.5 + u[1] * len, EYE + u[2] * len],
        1.0e-4,
        "walk end",
    );
    assert!(s.xf.is_pure_translation() && s.xf.dz == 0.0);
    near(s.xf.t[0], -2.0, 1.0e-6, "two cells east: -2 in x");

    // Exactly `len` for every length and heading, not the sum of the steps between crossings
    // (which differs from `len` in the last bits for some of them).
    for k in 0..40 {
        let len = 0.05 + k as f32 * 0.0537;
        for j in 0..16 {
            let a = j as f32 * TAU / 16.0 + 0.1;
            let dir = [a.cos(), a.sin(), 0.02 * (j as f32 - 8.0)];
            let s = walk_segment(&w, r.at(2, 2), [0.47, 0.53, EYE], dir, len, CAMERA_CLEARANCE)
                .expect("walk");
            assert!(!s.blocked, "len {len} heading {a}: {s:?}");
            assert_eq!(s.reach, len, "len {len} heading {a}: an unblocked walk reports exactly len");
        }
    }

    // Across the rotated portal of two rooms: A.at(1,1) west into A.at(0,1), through the portal
    // into B.at(1,2) heading south.
    let (w, a, bp) = two_rooms(Seam::Rotated);
    let dir = [-1.0, 0.05, 0.0];
    let len = 2.0;
    let s = walk_segment(&w, a.at(1, 1), [0.5, 0.5, EYE], dir, len, CAMERA_CLEARANCE).expect("walk");
    assert!(!s.blocked, "{s:?}");
    assert_eq!(s.reach, len, "an unblocked walk through a portal reports exactly len");
    assert_eq!(s.cell, bp.at(1, 2));
    let xf = edge_xf(2, 0, false, 0.0).then(&edge_xf(2, 1, false, 0.0));
    let n = norm(dir);
    let u = [dir[0] / n, dir[1] / n, dir[2] / n];
    for i in 0..2 {
        for j in 0..2 {
            near(s.xf.m[i][j], xf.m[i][j], 1.0e-6, "walk xf");
        }
        near(s.xf.t[i], xf.t[i], 1.0e-5, "walk xf t");
    }
    near3(s.dir, xf.dir3(u), 1.0e-6, "walk dir carried");
    near3(
        s.pos,
        xf.point3([0.5 + u[0] * len, 0.5 + u[1] * len, EYE]),
        1.0e-4,
        "walk end carried",
    );
    assert!(s.dir[1] < -0.99, "heading south in B: {:?}", s.dir);
}

#[test]
fn wall_close_behind_pulls_the_camera_in() {
    let (w, r) = one_room(5, 5, 2.0);
    let anchor = [0.35, 0.5, EYE];
    let fc = place(&w, r.at(0, 2), anchor, 0.0, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, r.at(0, 2));
    near(fc.boom, 0.35 - WALL_T - CAMERA_CLEARANCE, 1.0e-3, "boom against the wall");
    near(fc.camera.pos[0], WALL_T + CAMERA_CLEARANCE, 1.0e-3, "camera x");
    assert_centre_ray(&w, &fc, "wall behind");

    // Turned: the clearance is along the wall's normal, not along the ray.
    for yaw in [0.5f32, -0.5] {
        let fc = place(&w, r.at(0, 2), anchor, yaw, 0.0, false, RIG);
        assert_eq!(r.xy(fc.camera.cell).0, 0, "yaw {yaw}: camera in the west column");
        assert!(fc.boom < RIG.distance, "yaw {yaw}: the wall pulls the camera in ({})", fc.boom);
        let gap = fc.camera.pos[0] - WALL_T;
        assert!(
            gap >= CAMERA_CLEARANCE - 1.0e-4,
            "yaw {yaw}: camera {gap} from the wall surface, wanted at least {CAMERA_CLEARANCE}"
        );
        near(gap, CAMERA_CLEARANCE, 2.0e-3, "turned: the wall stops the camera");
        assert_centre_ray(&w, &fc, "turned, wall behind");
    }
}

#[test]
fn closed_door_behind_blocks_like_a_wall() {
    let (w, a, bp) = two_rooms(Seam::ClosedDoor);
    assert!(w.cell(a.at(0, 1)).edges[2].linked(), "the closed door is a linked edge");
    let anchor = [0.5, 0.5, EYE];
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, a.at(0, 1));
    near(fc.boom, 0.5 - WALL_T - CAMERA_CLEARANCE, 1.0e-3, "boom against the closed door");
    for yaw in [-0.6f32, -0.2, 0.0, 0.3, 0.6] {
        for pitch in [-0.8f32, 0.0, 0.7] {
            for o in [RIG, FollowOffsets { distance: 3.0, height: 0.4, shoulder: -0.4 }] {
                let fc = place(&w, a.at(0, 1), anchor, yaw, pitch, false, o);
                assert!(!bp.contains(fc.camera.cell), "yaw {yaw} pitch {pitch}: camera behind the closed door");
            }
        }
    }
}

#[test]
fn door_behind_the_player() {
    let (w, a, bp) = two_rooms(Seam::Door);
    let anchor = [0.3, 0.5, EYE];

    // Shoulder 0.3: the pivot (y = 0.2) is beside the opening (0.26..0.74): the boom meets the jamb.
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, false, RIG);
    near(fc.pivot_pos[1], 0.2, 1.0e-5, "pivot y");
    assert_eq!(fc.camera.cell, a.at(0, 1));
    near(fc.boom, 0.3 - WALL_T - CAMERA_CLEARANCE, 1.0e-3, "boom against the jamb");
    near(fc.boom, 0.16, 1.0e-3, "boom against the jamb");

    // Shoulder 0.15: the pivot (y = 0.35, z = 1.02 under the 1.05 lintel) is inside the opening:
    // the camera goes through the door into B, one cell west of B.at(2, 1).
    let o = FollowOffsets { shoulder: 0.15, ..RIG };
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, false, o);
    near(fc.pivot_pos[1], 0.35, 1.0e-5, "pivot y");
    assert_eq!(fc.camera.cell, bp.at(1, 1));
    near(fc.boom, 1.4, 1.0e-4, "boom through the door");
    near3(fc.camera.pos, [0.9, 0.35, 1.02], 1.0e-4, "camera in B");
    assert_centre_ray(&w, &fc, "through the door");
}

#[test]
fn portal_behind_carries_position_and_direction() {
    let (w, a, bp) = two_rooms(Seam::Rotated);
    let anchor = [0.5, 0.5, EYE];
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, false, RIG);
    assert!(bp.contains(fc.camera.cell), "camera across the portal: {fc:?}");
    assert_eq!(fc.camera.cell, bp.at(1, 2));
    let x = edge_xf(2, 1, false, 0.0);
    near(angle_diff(fc.camera.yaw, x.yaw(0.0)), 0.0, 1.0e-4, "yaw carried by the portal");
    // The camera faces back through the portal (north in B) from 0.9 cells inside it.
    near3(fc.camera.pos, x.point3([0.5 - 1.4, 0.2, 1.02]), 1.0e-4, "camera position carried");
    assert!(!fc.camera.mirror);
    near(fc.boom, 1.4, 1.0e-4, "nothing behind: full distance");
    assert_centre_ray(&w, &fc, "rotated portal");
    let sx = anchor_screen_x(&fc, anchor);
    assert!(sx < -0.25, "the anchor is left of the screen centre: {sx}");
}

#[test]
fn mirrored_seam_behind_flips_the_camera() {
    let (w, a, bp) = two_rooms(Seam::Mirrored);
    let anchor = [0.5, 0.5, EYE];
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, false, RIG);
    assert!(bp.contains(fc.camera.cell), "camera across the seam: {fc:?}");
    assert!(fc.camera.mirror, "one mirrored seam crossed");
    assert!(fc.xf.mirror);
    assert_centre_ray(&w, &fc, "mirrored seam");
    let sx = anchor_screen_x(&fc, anchor);
    assert!(sx < -0.25, "the anchor is left of the screen centre: {sx}");

    // An anchor already in a mirrored state: the crossing un-mirrors the camera, and the pivot is
    // still on the screen's right.
    let fc = place(&w, a.at(0, 1), anchor, 0.0, 0.0, true, RIG);
    assert!(bp.contains(fc.camera.cell), "camera across the seam: {fc:?}");
    assert!(!fc.camera.mirror, "mirror ^ mirror");
    near(fc.pivot_pos[1], 0.8, 1.0e-5, "mirrored right is +y here");
    assert_centre_ray(&w, &fc, "mirrored anchor, mirrored seam");
    let sx = anchor_screen_x(&fc, anchor);
    assert!(sx < -0.25, "the anchor is left of the screen centre: {sx}");

    // In the anchor's own chart (no crossing), a mirrored anchor still sees itself on the left.
    let (w1, r) = one_room(5, 5, 2.0);
    let fc = place(&w1, r.at(2, 2), anchor, 0.7, 0.0, true, RIG);
    assert!(fc.camera.mirror);
    let sx = anchor_screen_x(&fc, anchor);
    assert!(sx < -0.25, "the anchor is left of the screen centre: {sx}");
}

#[test]
fn height_seam_is_carried() {
    let dz = 0.3;
    let (w, a, bp) = two_rooms(Seam::Height(dz));
    let fc = place(&w, a.at(0, 1), [0.5, 0.5, EYE], 0.0, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, bp.at(2, 1));
    near(fc.camera.pos[2], 1.02 + dz, 1.0e-4, "camera z carried across the height seam");
    near(fc.xf.dz, dz, 1.0e-6, "xf dz");
    near(fc.boom, 1.4, 1.0e-4, "nothing behind");
    assert_centre_ray(&w, &fc, "height seam");

    // A riser: B's floor is 1.2 above where the leg would enter it; the camera stays in A.
    let (w, a, _) = two_rooms(Seam::Riser(-1.2));
    let fc = place(&w, a.at(0, 1), [0.5, 0.5, EYE], 0.0, 0.0, false, RIG);
    assert_eq!(fc.camera.cell, a.at(0, 1), "the riser keeps the camera in A");
    near(fc.camera.pos[0], CAMERA_CLEARANCE, 1.0e-3, "short of the edge by the clearance");
    near(fc.boom, 0.5 - CAMERA_CLEARANCE, 1.0e-3, "boom against the riser");
    near(fc.camera.pos[2], 1.02, 1.0e-4, "camera z");
}

#[test]
fn low_ceiling_lowers_the_pivot() {
    let (w, r) = one_room(5, 5, 1.0);
    let fc = place(&w, r.at(2, 2), [0.5, 0.5, EYE], 0.0, 0.0, false, RIG);
    let z = fc.pivot_pos[2];
    assert!(z > EYE && z <= 1.0 - CAMERA_CLEARANCE + 1.0e-4, "pivot z {z}");
    near(z, 1.0 - CAMERA_CLEARANCE, 1.0e-4, "clearance along the ceiling's normal");
    near(fc.camera.pos[2], z, 1.0e-5, "camera at the pivot's height (pitch 0)");
    assert!(norm(fc.pivot_offset) < 0.3, "the pivot leg was shortened: {:?}", fc.pivot_offset);
    near(fc.boom, 1.4, 1.0e-4, "the boom itself is free");
}

#[test]
fn looking_up_keeps_the_camera_above_the_floor() {
    let (w, r) = one_room(5, 5, 2.0);
    let fc = place(&w, r.at(2, 2), [0.5, 0.5, EYE], 0.0, 1.1, false, RIG);
    assert!(fc.camera.pos[2] >= CAMERA_CLEARANCE - 1.0e-3, "camera z {}", fc.camera.pos[2]);
    assert!(fc.boom < RIG.distance, "the floor pulls the camera in: {}", fc.boom);
    assert_centre_ray(&w, &fc, "looking up");

    let fc = place(&w, r.at(2, 2), [0.5, 0.5, EYE], 0.0, -1.2, false, RIG);
    assert!(fc.camera.pos[2] <= 2.0 - CAMERA_CLEARANCE + 1.0e-3, "camera z {}", fc.camera.pos[2]);
    assert!(fc.boom < RIG.distance, "the ceiling pulls the camera in: {}", fc.boom);
    assert_centre_ray(&w, &fc, "looking down");
}

struct Mixed {
    world: World,
    /// Eye-height anchors at least BODY_R (0.18) from every wall slab, pillar and prop.
    anchors: Vec<(CellId, [f32; 3])>,
    /// Room behind the closed door.
    closed: Patch,
    /// Room behind the rotated portal.
    rotated: Patch,
    /// Room behind the mirrored seam.
    mirrored: Patch,
    /// The two cells on either side of the `Window` edge.
    window: (CellId, CellId),
}

/// An L-shaped area (P1: 4x2, P2: 2x3 on P1's west half) with a pillar at an inner vertex, a
/// `Window` edge, a cell with a 1.0 ceiling, a rotated portal to room R, a mirrored seam to room M
/// and a closed door to room C (reachable only through that door).
fn mixed_world() -> Mixed {
    let mut b = WorldBuilder::new();
    let p1 = room(&mut b, 4, 2, 2.0);
    let p2 = room(&mut b, 2, 3, 2.0);
    let rr = room(&mut b, 2, 2, 2.0);
    let mm = room(&mut b, 2, 2, 2.0);
    let cc = room(&mut b, 2, 2, 2.0);
    b.link(p1.at(0, 1), 1, p2.at(0, 0), 3, EdgeKind::Open);
    b.link(p1.at(1, 1), 1, p2.at(1, 0), 3, EdgeKind::Open);
    b.pillar(p1.at(1, 0), 1);
    b.set_kind(p1.at(2, 0), 1, EdgeKind::Window);
    b.cell_mut(p1.at(3, 0)).ceil = Plane::flat(1.0);
    b.link(p1.at(3, 1), 0, rr.at(0, 0), 3, EdgeKind::Open);
    b.link_ex(p2.at(1, 2), 0, mm.at(0, 1), 2, EdgeKind::Open, true, 0.0);
    b.link(p2.at(0, 2), 2, cc.at(1, 0), 0, EdgeKind::Wall);
    let anchors = vec![
        (p1.at(0, 0), [0.43, 0.37, EYE]),
        (p1.at(2, 0), [0.61, 0.66, EYE]),
        (p1.at(3, 0), [0.52, 0.41, EYE]),
        (p1.at(3, 1), [0.67, 0.55, EYE]),
        (p2.at(0, 2), [0.31, 0.58, EYE]),
    ];
    Mixed {
        world: b.finish(LevelMeta::default()),
        anchors,
        closed: cc,
        rotated: rr,
        mirrored: mm,
        window: (p1.at(2, 0), p1.at(2, 1)),
    }
}

#[test]
fn never_inside_geometry_never_through_a_wall() {
    let m = mixed_world();
    let (w, closed) = (&m.world, m.closed);
    let rigs = [RIG, FollowOffsets { distance: 3.0, height: 0.4, shoulder: -0.4 }];
    let (mut placed, mut pulled_in) = (0, 0);
    let (mut in_rotated, mut in_mirrored, mut through_window) = (0, 0, 0);
    for &(cell, anchor) in &m.anchors {
        for k in 0..24 {
            let yaw = k as f32 * TAU / 24.0;
            for pitch in [-1.2f32, -0.4, 0.0, 0.5, 1.1] {
                for o in rigs {
                    let what = format!("anchor {cell} {anchor:?} yaw {yaw:.3} pitch {pitch} rig {o:?}");
                    let fc = place(w, cell, anchor, yaw, pitch, false, o);
                    let cam = fc.camera;
                    let (x, y, z) = (cam.pos[0], cam.pos[1], cam.pos[2]);
                    assert!((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y), "{what}: {cam:?}");
                    let c = w.cell(cam.cell);
                    let (fz, cz) = (c.floor.at(x, y), c.ceil.at(x, y));
                    assert!(fz < z && z < cz, "{what}: camera z {z} outside {fz}..{cz} ({cam:?})");
                    assert!(solid_at(c, [x, y], z, z).is_none(), "{what}: camera inside a box ({cam:?})");
                    assert!(!closed.contains(cam.cell), "{what}: camera behind the closed door");
                    assert!(fc.boom <= o.distance && fc.boom >= 0.0, "{what}: boom {}", fc.boom);
                    // The pivot leg, walked again without clearance, is clear.
                    let pl = norm(fc.pivot_offset);
                    if pl > 1.0e-5 {
                        let r = walk_segment(w, cell, anchor, fc.pivot_offset, pl, 0.0).expect("re-walk");
                        assert!(!r.blocked, "{what}: pivot leg blocked ({r:?})");
                        assert_eq!(r.cell, fc.pivot_cell, "{what}: pivot leg ends elsewhere");
                        near3(r.pos, fc.pivot_pos, 1.0e-3, &format!("{what}: pivot leg"));
                    }
                    assert_centre_ray(w, &fc, &what);
                    placed += 1;
                    if fc.boom < o.distance {
                        pulled_in += 1;
                    }
                    if m.rotated.contains(cam.cell) {
                        in_rotated += 1;
                    }
                    if m.mirrored.contains(cam.cell) {
                        in_mirrored += 1;
                        assert!(cam.mirror, "{what}: camera across the mirrored seam is mirrored");
                    } else {
                        assert!(!cam.mirror, "{what}: no mirrored seam crossed");
                    }
                    if (fc.pivot_cell, cam.cell) == m.window {
                        through_window += 1;
                    }
                }
            }
        }
    }
    assert_eq!(placed, 5 * 24 * 5 * 2);
    // The world is small: many placements must have met a surface.
    assert!(pulled_in > placed / 4, "only {pulled_in} of {placed} cameras were pulled in");
    // The sweep really goes through the rotated portal, the mirrored seam and the window.
    assert!(in_rotated > 0 && in_mirrored > 0 && through_window > 0, "{in_rotated} {in_mirrored} {through_window}");
}

#[test]
fn bad_input_is_none_not_a_panic() {
    let (w, r) = one_room(3, 3, 2.0);
    let c = r.at(1, 1);
    let a = [0.5, 0.5, EYE];
    let n = w.len() as CellId;
    assert!(follow_camera(&w, n, a, 0.0, 0.0, false, RIG, FOV).is_none());
    assert!(follow_camera(&w, CellId::MAX, a, 0.0, 0.0, false, RIG, FOV).is_none());
    assert!(follow_camera(&w, c, a, f32::NAN, 0.0, false, RIG, FOV).is_none());
    assert!(follow_camera(&w, c, a, 0.0, f32::NAN, false, RIG, FOV).is_none());
    assert!(follow_camera(&w, c, [f32::NAN, 0.5, EYE], 0.0, 0.0, false, RIG, FOV).is_none());
    assert!(follow_camera(&w, c, [0.5, 0.5, f32::INFINITY], 0.0, 0.0, false, RIG, FOV).is_none());
    let inf = FollowOffsets { distance: f32::INFINITY, ..RIG };
    assert!(follow_camera(&w, c, a, 0.0, 0.0, false, inf, FOV).is_none());
    let nan = FollowOffsets { height: f32::NAN, ..RIG };
    assert!(follow_camera(&w, c, a, 0.0, 0.0, false, nan, FOV).is_none());
    let nan = FollowOffsets { shoulder: f32::NAN, ..RIG };
    assert!(follow_camera(&w, c, a, 0.0, 0.0, false, nan, FOV).is_none());
    assert!(follow_camera(&w, c, a, 0.0, 0.0, false, RIG, f32::NAN).is_none());

    assert!(walk_segment(&w, n, a, [1.0, 0.0, 0.0], 1.0, 0.1).is_none());
    assert!(walk_segment(&w, c, [0.5, f32::NAN, EYE], [1.0, 0.0, 0.0], 1.0, 0.1).is_none());
    assert!(walk_segment(&w, c, a, [0.0, 0.0, 0.0], 1.0, 0.1).is_none());
    assert!(walk_segment(&w, c, a, [1.0e-7, 0.0, 0.0], 1.0, 0.1).is_none());
    assert!(walk_segment(&w, c, a, [f32::NAN, 0.0, 0.0], 1.0, 0.1).is_none());
    assert!(walk_segment(&w, c, a, [1.0, 0.0, 0.0], f32::INFINITY, 0.1).is_none());
    assert!(walk_segment(&w, c, a, [1.0, 0.0, 0.0], 1.0, f32::NAN).is_none());

    // Out-of-range but finite values are clamped, not refused.
    let s = walk_segment(&w, c, a, [1.0, 0.0, 0.0], 1.0e9, 5.0).expect("clamped");
    assert!(s.reach <= MAX_FOLLOW_LEG && s.blocked, "{s:?}");
    let s = walk_segment(&w, c, a, [1.0, 0.0, 0.0], -3.0, -1.0).expect("clamped");
    assert_eq!(s.reach, 0.0);
    assert_eq!((s.cell, s.pos), (c, a));
    let far = FollowOffsets { distance: 1.0e9, height: 1.0e9, shoulder: -1.0e9 };
    let fc = follow_camera(&w, c, a, 0.3, 9.0, false, far, 50.0).expect("clamped");
    assert!(fc.boom <= MAX_FOLLOW_LEG);
    assert_eq!(fc.camera.pitch, 1.5);
    assert_eq!(fc.camera.fov_y, 3.0);
    let fc = follow_camera(&w, c, a, 0.3, -9.0, false, RIG, 0.0).expect("clamped");
    assert_eq!(fc.camera.pitch, -1.5);
    assert_eq!(fc.camera.fov_y, 0.05);

    // Zero offsets: the camera is the anchor, looking along yaw and pitch.
    let zero = FollowOffsets { distance: 0.0, height: 0.0, shoulder: 0.0 };
    let fc = follow_camera(&w, c, a, 0.7, -0.3, false, zero, FOV).expect("placed");
    assert_eq!(fc.camera.cell, c);
    assert_eq!(fc.camera.pos, a);
    near(fc.camera.yaw, 0.7, 1.0e-6, "yaw");
    assert_eq!(fc.camera.pitch, -0.3);
    assert!(!fc.camera.mirror);
    assert_eq!(fc.boom, 0.0);
    assert_eq!(fc.pivot_offset, [0.0; 3]);
    assert_eq!((fc.pivot_cell, fc.pivot_pos), (c, a));
    assert_eq!(fc.xf, Xf::IDENTITY);
}
