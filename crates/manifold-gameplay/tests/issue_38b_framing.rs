//! Framing in tight spaces (issue #38): with a wall less than about one cell behind the player the
//! built-in third-person camera lowers its pivot (never raises it), so the frame's lower edge
//! reaches the middle of the body while the top of the head stays in frame; the shoulder, the look
//! and open-space placements are unchanged. Geometry only, no GPU.

use std::f32::consts::FRAC_PI_2;

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::follow::{FollowCamera, follow_camera};
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, OWN_BODY_HIDE_DIST, PlayerInput, ViewMode};

const DT: f32 = 1.0 / 60.0;
/// The standing body sprite: 0.90 tall, its top 0.08 above the eye (0.82), half-width 0.20.
const BODY_H: f32 = 0.9;
const HEAD_TOP: f32 = 0.08;
const HALF_WIDTH: f32 = 0.2;
const EYE: f32 = 0.82;

fn world(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 1.6, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let spawn = Pose::new(r.at(3, 0), 0.5, 0.5, FRAC_PI_2);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), r)
}

/// An 8 x 1 corridor: facing north, the south wall is behind the player.
fn corridor() -> (World, Patch) {
    world(8, 1)
}

/// An 8 x 4 hall.
fn hall() -> (World, Patch) {
    world(8, 4)
}

/// A session with player 0 at `(x, y)` of `cell` facing north at look pitch `pitch`, in third
/// person, snapped fully out, after one idle step.
fn third_person_at(w: World, cell: u32, x: f32, y: f32, pitch: f32) -> GameSession {
    let mut s = GameSession::new(w, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let pose = Pose::new(cell, x, y, FRAC_PI_2);
    s.player.pose = pose;
    s.player.phys.z = s.world.cell(cell).floor.at(x, y);
    s.player.phys.vel = [0.0; 3];
    s.player.phys.grounded = true;
    s.player.pitch = pitch;
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    s.player.snap_view();
    s.step_players(&[PlayerInput::default()], DT);
    assert_eq!(s.player.pose, pose, "the player did not move");
    assert_eq!(s.player.pitch, pitch, "the pitch is kept");
    assert_eq!(s.player.eye_z_current, EYE, "standing");
    s
}

fn tpc(s: &GameSession) -> FollowCamera {
    s.player.third_person_camera(&s.world).expect("a third-person camera")
}

/// The framing rule, written out from the design: the rig's pivot height `full` lowered (never
/// raised) until the frame's lower edge reaches the middle of the body, but not below the height
/// that keeps the top of the body plus 0.02 inside the upper edge.
fn framed_height(full: f32, boom: f32, pitch: f32, fov_y: f32, eye_height: f32) -> f32 {
    let half = 0.5 * fov_y;
    let k = boom * half.sin();
    let reach = |c: f32| if c > 1.0e-4 { k / c } else { f32::INFINITY };
    let below = reach((pitch - half).cos());
    let above = reach((pitch + half).cos());
    let middle = 0.5 * (HEAD_TOP - eye_height);
    full.min((middle + below).max(HEAD_TOP + 0.02 - above))
}

/// The pivot height the default rig (0.2) should get at `fc`'s boom and look pitch `pitch`.
fn expected_height(fc: &FollowCamera, pitch: f32) -> f32 {
    framed_height(0.2, fc.boom, pitch, fc.camera.fov_y, EYE)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

#[derive(Debug)]
struct Framing {
    /// Length of the body's centre line (of its 0.90) inside the vertical field of view.
    share: f32,
    /// The body's top (eye + 0.08) is inside the vertical field.
    top_in: bool,
    /// The centre ray's lateral distance from the body's line, minus the sprite's half-width.
    gap: f32,
    /// The sprite's inner edge (the body's line moved 0.2 toward the centre ray), at the eye's
    /// height, is inside a 16:9 horizontal field.
    inner_in: bool,
    /// Eye to camera.
    eye_cam: f32,
}

/// How player 0's body stands in the frame of `fc`, in the camera's own frame (yaw and pitch of
/// the look). One chart only (the camera may be in a neighbour cell of the same room).
fn framing(s: &GameSession, fc: &FollowCamera) -> Framing {
    let p = &s.player;
    assert!(fc.xf.is_pure_translation(), "one chart: {fc:?}");
    let c = fc.xf.inverse().point3(fc.camera.pos);
    let eye = p.eye_pos();
    let (sy, cy) = p.pose.yaw.sin_cos();
    let (sp, cp) = p.pitch.sin_cos();
    let f = [cy * cp, sy * cp, sp];
    let u = [-cy * sp, -sy * sp, cp];
    let r = [sy, -cy, 0.0];
    let tv = (fc.camera.fov_y * 0.5).tan();
    let th = tv * 16.0 / 9.0;
    let rel = |q: [f32; 3]| [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
    let in_v = |d: [f32; 3]| {
        let x = dot(d, f);
        x > 0.0 && (dot(d, u) / x).abs() <= tv
    };
    let feet = p.phys.z;
    let n = 90;
    let vis = (0..=n).filter(|&i| in_v(rel([p.pose.x, p.pose.y, feet + BODY_H * i as f32 / n as f32]))).count();
    let top = rel([eye[0], eye[1], eye[2] + HEAD_TOP]);
    let at_eye = rel(eye);
    let lat = dot(at_eye, r);
    let inner = lat - lat.signum() * HALF_WIDTH.min(lat.abs());
    let x = dot(at_eye, f);
    Framing {
        share: BODY_H * vis as f32 / (n + 1) as f32,
        top_in: in_v(top),
        gap: lat.abs() - HALF_WIDTH,
        inner_in: x > 0.0 && (inner / x).abs() <= th,
        eye_cam: norm(at_eye),
    }
}

#[test]
fn the_body_is_in_frame_in_a_one_cell_corridor() {
    // A wall 0.3, 0.5 (the stock facility spawn's distance) and 0.74 behind the player.
    for (y, boom, share) in [(0.3, 0.16, 0.17), (0.5, 0.36, 0.42), (0.74, 0.60, 0.44)] {
        let (w, r) = corridor();
        let s = third_person_at(w, r.at(3, 0), 0.5, y, 0.0);
        let fc = tpc(&s);
        let m = framing(&s, &fc);
        let what = format!("wall {y} behind: {fc:?}, {m:?}");
        assert!((fc.boom - boom).abs() <= 0.005, "boom {}: {what}", fc.boom);
        let h = expected_height(&fc, 0.0);
        assert!((fc.pivot_offset[2] - h).abs() <= 1.0e-4, "pivot height {} vs {h}: {what}", fc.pivot_offset[2]);
        assert!(m.share >= share, "share of the body in frame {} < {share}: {what}", m.share);
        assert!(m.top_in, "the top of the body is in frame: {what}");
        assert!(m.inner_in, "the sprite's inner edge is in the horizontal field: {what}");
        assert!(m.gap >= 0.1 - 1.0e-4, "the crosshair stays clear of the body: {what}");
        assert!(m.eye_cam >= OWN_BODY_HIDE_DIST, "eye to camera: {what}");
        assert!(s.own_body_visible(0), "the own body is drawn: {what}");
    }
}

#[test]
fn the_rig_height_is_kept_in_open_space() {
    // 1.04 in front of the wall behind: boom 0.90, the pivot only a little lower.
    let (w, r) = hall();
    let s = third_person_at(w, r.at(3, 1), 0.5, 0.04, 0.0);
    let fc = tpc(&s);
    let m = framing(&s, &fc);
    assert!((fc.boom - 0.90).abs() <= 0.005, "{fc:?}");
    let h = expected_height(&fc, 0.0);
    assert!((h - 0.192).abs() <= 0.005, "the rule gives {h}");
    assert!((fc.pivot_offset[2] - h).abs() <= 1.0e-4, "pivot height {} vs {h}", fc.pivot_offset[2]);
    assert!(m.share >= 0.44, "{m:?}");

    // Open space: the follow camera with the full rig, as without the framing rule.
    let (w, r) = hall();
    let s = third_person_at(w, r.at(3, 2), 0.5, 0.5, 0.0);
    let fc = tpc(&s);
    assert_eq!(fc.boom, 1.4);
    let p = &s.player;
    let rig = p.view.third_person.sanitized();
    let fov = p.camera(&s.world).fov_y;
    let want =
        follow_camera(&s.world, p.pose.cell, p.eye_pos(), p.pose.yaw, p.pitch, p.pose.mirror, rig.offsets(), fov)
            .expect("placed")
            .camera;
    let got = s.view_camera(0);
    assert_eq!(got.cell, want.cell);
    assert_eq!(got.mirror, want.mirror);
    for i in 0..3 {
        assert!((got.pos[i] - want.pos[i]).abs() <= 1.0e-5, "pos {got:?} vs {want:?}");
    }
    assert!((got.yaw - want.yaw).abs() <= 1.0e-5 && (got.pitch - want.pitch).abs() <= 1.0e-5, "{got:?} vs {want:?}");
    assert!((fc.pivot_offset[2] - 0.2).abs() <= 1.0e-6, "the rig's height: {fc:?}");
}

#[test]
fn framing_follows_the_pitch() {
    for pitch in [-0.5, 0.9] {
        let (w, r) = corridor();
        let s = third_person_at(w, r.at(3, 0), 0.5, 0.5, pitch);
        let fc = tpc(&s);
        let m = framing(&s, &fc);
        let what = format!("pitch {pitch}: {fc:?}, {m:?}");
        let h = expected_height(&fc, pitch);
        assert!((fc.pivot_offset[2] - h).abs() <= 1.0e-4, "pivot height {} vs {h}: {what}", fc.pivot_offset[2]);
        assert!(h < 0.2, "lowered: {what}");
        assert!(m.top_in, "the top of the body is in frame: {what}");
        assert!(m.share >= 0.42, "share of the body in frame {}: {what}", m.share);
    }
    // Looking down past about 58 degrees the frame's lower edge never reaches the body's line:
    // nothing is lowered. (The ceiling 0.58 above the pivot shortens the boom at full shoulder
    // here, so the shoulder pull-in takes a smaller pivot fraction; the height is the rig's at that
    // fraction, the same share of the shoulder offset.)
    let (w, r) = corridor();
    let s = third_person_at(w, r.at(3, 0), 0.5, 0.5, -1.1);
    let fc = tpc(&s);
    let fraction = fc.pivot_offset[0].hypot(fc.pivot_offset[1]) / 0.3;
    assert!(fraction > 0.0 && fraction <= 1.0 + 1.0e-5, "{fc:?}");
    assert!((fc.pivot_offset[2] - 0.2 * fraction).abs() <= 1.0e-5, "the rig's height at fraction {fraction}: {fc:?}");
    assert!(framed_height(0.2 * fraction, fc.boom, -1.1, fc.camera.fov_y, EYE) >= 0.2 * fraction, "the rule keeps it");
}

/// Height above the eye where the frame's upper edge crosses the vertical through the eye, for
/// player 0 and camera `fc` (one chart).
fn upper_edge_at_the_body(s: &GameSession, fc: &FollowCamera) -> f32 {
    let p = &s.player;
    let c = fc.xf.inverse().point3(fc.camera.pos);
    let eye = p.eye_pos();
    let (sy, cy) = p.pose.yaw.sin_cos();
    let (sp, cp) = p.pitch.sin_cos();
    let f = [cy * cp, sy * cp, sp];
    let u = [-cy * sp, -sy * sp, cp];
    let tv = (fc.camera.fov_y * 0.5).tan();
    let d = [eye[0] - c[0], eye[1] - c[1], eye[2] - c[2]];
    (tv * dot(d, f) - dot(d, u)) / (u[2] - tv * f[2])
}

#[test]
fn a_mesh_avatar_is_framed_as_the_body_sprite() {
    // The rule frames the body sprite (top 0.08 above the eye) whatever the player's avatar: with a
    // wall half a cell behind, the frame's upper edge meets the body's centre line 0.10 above the
    // eye, the top of a mesh avatar of the documented size (0.92 tall, PlayerAvatar::mesh), so the
    // near side of such a mesh's head is above the frame.
    let (w, r) = corridor();
    let plain = third_person_at(w, r.at(3, 0), 0.5, 0.5, 0.0);
    let (w, r) = corridor();
    let mut s = third_person_at(w, r.at(3, 0), 0.5, 0.5, 0.0);
    assert!(s.set_player_avatar(0, Some(manifold_gameplay::PlayerAvatar::new("figure"))));
    let fc = tpc(&s);
    assert_eq!(fc, tpc(&plain), "the avatar does not change the camera");
    assert!((fc.boom - 0.36).abs() <= 0.005, "{fc:?}");
    let top = upper_edge_at_the_body(&s, &fc);
    let mesh_top = 0.92 - EYE;
    assert!((top - (HEAD_TOP + 0.02)).abs() <= 1.0e-3, "the head rule decides: upper edge {top}");
    assert!((top - mesh_top).abs() <= 1.0e-3, "a 0.92-tall mesh reaches the upper edge: {top}");
    // 0.1 nearer the camera than the centre line, at the mesh's top: outside the frame.
    let p = &s.player;
    let c = fc.xf.inverse().point3(fc.camera.pos);
    let e = p.eye_pos();
    let back = [-(p.pose.yaw.cos()), -(p.pose.yaw.sin())];
    let near = [e[0] + 0.1 * back[0] - c[0], e[1] + 0.1 * back[1] - c[1], e[2] + mesh_top - c[2]];
    let (x, y) = (near[0] * p.pose.yaw.cos() + near[1] * p.pose.yaw.sin(), near[2]);
    assert!(y / x > (fc.camera.fov_y * 0.5).tan(), "the near side of the head is cut: {}", y / x);
}
