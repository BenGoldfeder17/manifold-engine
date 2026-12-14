//! The built-in third-person view, per local player (issue #38): `set_view_mode` puts a player's
//! view on `manifold_core::follow::follow_camera` from its eye, pulled in by walls and portals at
//! once and eased back out, with the shoulder pulled in behind a door; the player's own body is
//! seen whole and up close in that view, view models are hidden, the pitch keeps to the rig's
//! limits, and the view is a player setting that checkpoints, level loads and new guests keep.

// `PlayerView` is built with `..PlayerView::default()`, so these tests keep compiling when it
// gains fields.
#![allow(clippy::needless_update)]

use std::f32::consts::FRAC_PI_2;

use manifold_assets::{AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::follow::{FollowCamera, follow_camera, walk_segment};
use manifold_core::topo::xf_of;
use manifold_core::view::{Camera, NO_OWNER, PostProfile, SpriteInst, sprite_kind};
use manifold_core::world::{ActorSpawnDef, CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{
    Actor, GameEvent, GameSession, LevelDescriptor, LevelManager, OWN_BODY_HIDE_DIST, PlayerInput, PlayerView,
    ThirdPersonRig, ViewMode, ViewModelMount, WeaponDef, WeaponRecoil,
};

const DT: f32 = 1.0 / 60.0;

fn room(b: &mut WorldBuilder, w: u32, h: u32, ceil: f32) -> Patch {
    b.euclidean_room(w, h, 0.0, ceil, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0)
}

fn one_room(w: u32, h: u32, ceil: f32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, w, h, ceil);
    let spawn = Pose::new(r.at(w / 2, h / 2), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), r)
}

/// How A's west edge of `A.at(0, 1)` is glued to room B (38a's test worlds).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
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
}

/// Two 3x3 rooms A and B (ceilings 2.0 above their floors) joined by `seam`.
fn two_rooms(seam: Seam) -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 3, 2.0);
    let bp = match seam {
        Seam::Height(dz) => b.euclidean_room(3, 3, dz, 2.0 + dz, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0),
        _ => room(&mut b, 3, 3, 2.0),
    };
    let (west, open) = (a.at(0, 1), EdgeKind::Open);
    match seam {
        Seam::Rotated => b.link(west, 2, bp.at(1, 2), 1, open),
        Seam::Mirrored => b.link_ex(west, 2, bp.at(2, 1), 0, open, true, 0.0),
        Seam::ClosedDoor => b.link(west, 2, bp.at(2, 1), 0, EdgeKind::Wall),
        Seam::Door => b.link(west, 2, bp.at(2, 1), 0, EdgeKind::Door),
        Seam::Height(dz) => b.link_ex(west, 2, bp.at(2, 1), 0, open, false, dz),
    }
    let spawn = Pose::new(a.at(1, 1), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), a, bp)
}

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// Stand player `i` at `pose`, feet on the floor, at rest.
fn place(s: &mut GameSession, i: usize, pose: Pose) {
    let z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    let p = s.player_mut(i);
    p.pose = pose;
    p.phys.z = z;
    p.phys.vel = [0.0; 3];
    p.phys.grounded = true;
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn forward() -> PlayerInput {
    PlayerInput { move_forward: 1.0, ..PlayerInput::default() }
}

fn near(a: f32, b: f32, tol: f32, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tolerance {tol})");
}

fn near3(a: [f32; 3], b: [f32; 3], tol: f32, what: &str) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() <= tol, "{what}: {a:?} vs {b:?} (tolerance {tol})");
    }
}

fn norm(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Same camera within 1e-5 (cell and mirror exactly).
fn same_camera(a: Camera, b: Camera, what: &str) {
    assert_eq!(a.cell, b.cell, "{what}: cell ({a:?} vs {b:?})");
    assert_eq!(a.mirror, b.mirror, "{what}: mirror");
    near3(a.pos, b.pos, 1.0e-5, &format!("{what}: pos"));
    near(a.yaw, b.yaw, 1.0e-5, &format!("{what}: yaw"));
    near(a.pitch, b.pitch, 1.0e-5, &format!("{what}: pitch"));
    near(a.fov_y, b.fov_y, 1.0e-6, &format!("{what}: fov"));
}

/// Where `follow_camera` puts player `i`'s camera this frame with the full rig (the geometry's
/// allowance: no ease, no shoulder pull-in).
fn full_rig(s: &GameSession, i: usize) -> FollowCamera {
    let p = s.player(i);
    let rig = p.view.third_person.sanitized();
    let fov = rig.fov_y.unwrap_or(p.camera(&s.world).fov_y);
    follow_camera(&s.world, p.pose.cell, p.eye_pos(), p.pose.yaw, p.pitch, p.pose.mirror, rig.offsets(), fov)
        .expect("the player is in the world")
}

fn tpc(s: &GameSession, i: usize) -> FollowCamera {
    s.player(i).third_person_camera(&s.world).expect("a third-person camera")
}

/// 38a's invariant: the camera's centre ray runs back through the pivot (a clearance-free walk
/// from the camera along its forward for `boom` cells is not blocked and ends at the pivot).
fn assert_centre_ray(world: &World, fc: &FollowCamera, what: &str) {
    let fwd = fc.camera.basis().0;
    let r = walk_segment(world, fc.camera.cell, fc.camera.pos, fwd, fc.boom, 0.0)
        .unwrap_or_else(|| panic!("{what}: centre ray walk refused"));
    assert!(!r.blocked, "{what}: centre ray blocked at {} of {} ({r:?})", r.reach, fc.boom);
    assert_eq!(r.cell, fc.pivot_cell, "{what}: centre ray ends in another cell ({r:?}, {fc:?})");
    near3(r.pos, fc.pivot_pos, 1.0e-3, &format!("{what}: centre ray end vs pivot"));
}

fn bodies(s: &GameSession, view: usize) -> Vec<SpriteInst> {
    s.build_visual_entities_for_view(view).1.into_iter().filter(|sp| sp.kind == sprite_kind::PLAYER_BODY).collect()
}

/// Third person, snapped out, one idle step.
fn third_person_now(s: &mut GameSession, i: usize) {
    assert!(s.set_view_mode(i, ViewMode::ThirdPerson));
    s.player_mut(i).snap_view();
    let inputs = vec![idle(); s.player_count()];
    s.step_players(&inputs, DT);
}

#[test]
fn first_person_is_bit_identical() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    for f in 0..60 {
        let input = PlayerInput {
            move_forward: 1.0,
            move_right: 0.3,
            look_yaw_delta: 0.04,
            look_pitch_delta: 0.02 * ((f % 7) as f32 - 3.0),
            ..PlayerInput::default()
        };
        s.step(&input, DT);
        assert_eq!(s.view_camera(0), s.player.camera(&s.world), "frame {f}");
    }
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    assert!(!s.third_person_active(0));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "{b:?}");
    assert_eq!(b[0].owner, 0);
    assert_eq!(b[0].near_skip, 0.65);
    assert_eq!(b[0].cell, s.player.pose.cell);
    assert_eq!(b[0].pos, [s.player.pose.x, s.player.pose.y, s.player.phys.z]);
}

#[test]
fn third_person_view_is_the_follow_camera() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.3));
    third_person_now(&mut s, 0);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    assert!(s.third_person_active(0));
    let p = &s.player;
    assert_eq!(p.eye_pos(), [p.pose.x, p.pose.y, p.phys.z + p.eye_z_current]);
    let rig = p.view.third_person;
    assert_eq!(rig, ThirdPersonRig::default());
    let want = follow_camera(
        &s.world,
        p.pose.cell,
        p.eye_pos(),
        p.pose.yaw,
        p.pitch,
        p.pose.mirror,
        rig.offsets(),
        p.camera(&s.world).fov_y,
    )
    .expect("placed")
    .camera;
    same_camera(s.view_camera(0), want, "view_camera(0)");
    assert_eq!(tpc(&s, 0).camera, s.view_camera(0));
    assert_eq!(tpc(&s, 0).boom, 1.4, "an open room: the full distance");
    // Behind the player: the boom, the shoulder and the height, about 1.45 cells from the eye.
    let c = s.view_camera(0);
    assert_ne!(c.cell, s.player.pose.cell, "1.4 cells behind is another cell");
}

#[test]
fn walking_through_a_portal_keeps_the_camera_behind() {
    let (w, a, bp) = two_rooms(Seam::Rotated);
    let mut s = session(w);
    // In B, facing B.at(1,2)'s north edge, which is the portal into A.at(0,1).
    place(&mut s, 0, Pose::new(bp.at(1, 1), 0.5, 0.5, FRAC_PI_2));
    third_person_now(&mut s, 0);
    let (mut in_a, mut behind) = (0, 0);
    for f in 0..400 {
        s.step(&forward(), DT);
        let fc = tpc(&s, 0);
        assert!((fc.camera.cell as usize) < s.world.len(), "frame {f}: {fc:?}");
        assert_centre_ray(&s.world, &fc, &format!("frame {f}"));
        let cell = s.player.pose.cell;
        if a.contains(cell) && cell != a.at(0, 1) {
            break;
        }
        if cell == a.at(0, 1) {
            in_a += 1;
            assert!(bp.contains(fc.camera.cell), "frame {f}: player {:?} in A, camera not in B: {fc:?}", s.player.pose);
            behind += 1;
        }
    }
    assert!(in_a > 10, "the walk went through the portal into A.at(0,1) ({in_a} frames)");
    assert_eq!(behind, in_a);
    assert_eq!(s.player.pose.cell, a.at(1, 1), "the walk ended one cell into A");
}

#[test]
fn a_wall_snaps_the_camera_in_at_once_and_it_eases_out() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    let open = Pose::new(r.at(2, 2), 0.5, 0.5, 0.0);
    place(&mut s, 0, open);
    third_person_now(&mut s, 0);
    for _ in 0..3 {
        s.step(&idle(), DT);
    }
    assert_eq!(tpc(&s, 0).boom, 1.4);

    // 0.3 from the west wall, facing away from it: the same frame is already pulled in.
    place(&mut s, 0, Pose::new(r.at(0, 2), 0.3, 0.5, 0.0));
    let allow = full_rig(&s, 0).boom;
    assert!(allow < 0.2, "the wall allows {allow}");
    let fc = tpc(&s, 0);
    assert!(fc.boom <= allow + 1.0e-6, "same frame: boom {} vs allowance {allow}", fc.boom);
    assert_centre_ray(&s.world, &fc, "teleported against the wall");
    s.step(&idle(), DT);
    let allow = full_rig(&s, 0).boom;
    near(tpc(&s, 0).boom, allow, 1.0e-5, "after one step the eased boom is the allowance");

    // Back in the open: the boom grows back over several frames, never past the allowance.
    place(&mut s, 0, open);
    let mut booms = Vec::new();
    for f in 0..60 {
        s.step(&idle(), DT);
        let fc = tpc(&s, 0);
        let allow = full_rig(&s, 0).boom;
        assert!(fc.boom <= allow + 1.0e-6, "frame {f}: boom {} past the allowance {allow}", fc.boom);
        assert_centre_ray(&s.world, &fc, &format!("easing out, frame {f}"));
        booms.push(fc.boom);
    }
    assert!(booms[0] < 0.5, "frame 1 eases, it does not jump out: {}", booms[0]);
    assert!(booms[0] < booms[9] && booms[9] < 1.4 - 0.05, "frame 1 {} < frame 10 {} < 1.4", booms[0], booms[9]);
    assert!(booms.windows(2).all(|w| w[0] <= w[1]), "the boom only grows: {booms:?}");
    assert!(booms[59] > 1.39, "eased out: {}", booms[59]);
}

#[test]
fn a_door_behind_moves_the_shoulder_in() {
    let (w, a, bp) = two_rooms(Seam::Door);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(a.at(0, 1), 0.3, 0.5, 0.0));
    // With the full shoulder the camera would rest against the wall beside the door.
    assert!(full_rig(&s, 0).boom < 0.2, "{:?}", full_rig(&s, 0));
    third_person_now(&mut s, 0);
    let fc = tpc(&s, 0);
    assert!(bp.contains(fc.camera.cell), "the camera is in B, through the doorway: {fc:?}");
    assert!(fc.boom >= 0.8 * 1.4, "boom {}", fc.boom);
    let side = fc.pivot_offset[0].hypot(fc.pivot_offset[1]);
    assert!(side <= 0.24, "the pivot is inside the opening: {side}");
    assert_centre_ray(&s.world, &fc, "through the door");

    // Walk 1.5 cells east, then wait: the shoulder eases back out to the full 0.3.
    let unfolded_x = |s: &GameSession| s.player.pose.x + a.xy(s.player.pose.cell).0 as f32;
    let mut frames = 0;
    while unfolded_x(&s) < 1.8 {
        assert!(a.contains(s.player.pose.cell));
        s.step(&forward(), DT);
        assert_centre_ray(&s.world, &tpc(&s, 0), &format!("walking, frame {frames}"));
        frames += 1;
        assert!(frames < 300, "the walk got stuck at {:?}", s.player.pose);
    }
    for f in 0..60 {
        s.step(&idle(), DT);
        assert_centre_ray(&s.world, &tpc(&s, 0), &format!("idle, frame {f}"));
    }
    let fc = tpc(&s, 0);
    let side = fc.pivot_offset[0].hypot(fc.pivot_offset[1]);
    near(side, 0.3, 1.0e-3, "the full shoulder again");
    assert!(a.contains(fc.camera.cell), "the camera is in A: {fc:?}");
    let cam_x = fc.camera.pos[0] + a.xy(fc.camera.cell).0 as f32;
    assert!(cam_x < unfolded_x(&s) - 1.0, "the camera is behind the player: {cam_x} vs {}", unfolded_x(&s));
}

#[test]
fn entering_third_person_eases_out_from_the_head() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    for _ in 0..5 {
        s.step(&idle(), DT);
    }
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    let eye = s.player.eye_pos();
    let fc = tpc(&s, 0);
    near3(fc.camera.pos, eye, 1.0e-5, "the frame it is switched on, the camera is at the eye");
    s.step(&idle(), DT);
    let fc = tpc(&s, 0);
    let (yaw, pitch) = (s.player.pose.yaw, s.player.pitch);
    let f = [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()];
    let from_eye = [0, 1, 2].map(|k| fc.pivot_offset[k] - f[k] * fc.boom);
    assert!(fc.boom > 0.0 && norm(from_eye) <= 0.25, "after one step: {} from the eye ({fc:?})", norm(from_eye));
    for _ in 0..59 {
        s.step(&idle(), DT);
    }
    assert!(tpc(&s, 0).boom > 0.95 * 1.4, "after 60 steps: {}", tpc(&s, 0).boom);

    // A controller already in third person on its first step starts fully out.
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.player.view.mode = ViewMode::ThirdPerson;
    near(tpc(&s, 0).boom, 1.4, 1.0e-6, "before the first step");
    s.step(&idle(), DT);
    near(tpc(&s, 0).boom, 1.4, 1.0e-6, "after the first step");
}

#[test]
fn pitch_is_limited_in_third_person() {
    let (w, r) = one_room(5, 5, 2.0);
    let down = PlayerInput { look_pitch_delta: 0.3, ..PlayerInput::default() };
    let up = PlayerInput { look_pitch_delta: -0.3, ..PlayerInput::default() };

    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    for _ in 0..20 {
        s.step(&down, DT);
    }
    assert_eq!(s.player.pitch, -1.45, "first person");
    assert_eq!(s.player.pitch_limits(), (-1.45, 1.45));
    third_person_now(&mut s, 0);
    assert_eq!(s.player.pitch_limits(), (-1.2, 1.1));
    assert_eq!(s.player.pitch, -1.2, "switching to third person brings the pitch into its range");
    for _ in 0..20 {
        s.step(&down, DT);
    }
    assert_eq!(s.player.pitch, -1.2, "third person");

    // Recoil at the upper limit: the view stays there.
    for _ in 0..20 {
        s.step(&up, DT);
    }
    assert_eq!(s.player.pitch, 1.1);
    let def = WeaponDef {
        id: "kick".into(),
        recoil: WeaponRecoil { pitch_kick_deg: 3.0, recovery_deg_per_sec: 20.0, ..WeaponRecoil::default() },
        ..WeaponDef::default()
    };
    let i = s.give_weapon(def);
    assert!(s.equip_weapon(i));
    let out = s.step(&PlayerInput { fire: true, ..PlayerInput::default() }, DT);
    assert!(out.events.iter().any(|e| matches!(e, GameEvent::PlayerFired)), "the weapon fired: {:?}", out.events);
    near(s.player.pitch, 1.1, 1.0e-4, "the frame of the shot");
    for f in 0..60 {
        s.step(&idle(), DT);
        near(s.player.pitch, 1.1, 1.0e-4, &format!("idle frame {f} after the shot"));
    }
}

#[test]
fn modes_are_per_player_in_split_screen() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    let g = s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    assert_eq!(g, 1);
    assert!(!s.set_view_mode(5, ViewMode::ThirdPerson), "no player 5");
    assert_eq!(s.view_mode(5), ViewMode::FirstPerson);
    third_person_now(&mut s, 1);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
    assert!(!s.third_person_active(0) && s.third_person_active(1) && !s.third_person_active(2));
    assert_eq!(s.view_camera(0), s.player(0).camera(&s.world));
    same_camera(s.view_camera(1), full_rig(&s, 1).camera, "player 1's view");
    assert_ne!(s.view_camera(1), s.player(1).camera(&s.world));
}

/// A gun with a box on its left side (the in-test gun mesh of `tests/view_model.rs`).
fn gun_assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.3, 0.3, 0.3, 1.0], 0.4, 0.0);
    pb.add_box([0.1, 0.04, 0.02], [0.3, 0.1, 0.06], [0.1, 0.6, 0.9, 1.0], 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let gun = MeshAsset::finish_full(
        "test_gun",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.06,
    );
    reg.add_mesh(gun, false).unwrap();
    reg
}

fn view_models(frame: &MeshGpuFrame) -> usize {
    frame.instances.iter().filter(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0).count()
}

#[test]
fn view_models_are_hidden_in_third_person() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = GameSession::new(w, gun_assets(), PostProfile::CleanModern);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    let mut def = ActorSpawnDef::new("gun", "static_prop", Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    def.mesh_asset = Some("test_gun".into());
    let mut gun = Actor::from_spawn_def(&def);
    gun.view_model = Some(ViewModelMount::default());
    s.spawn_actor(gun);
    assert_eq!(view_models(&s.build_visual_entities_for_view(0).0), 1, "first person: the view model is drawn");
    third_person_now(&mut s, 0);
    assert_eq!(view_models(&s.build_visual_entities_for_view(0).0), 0, "third person: no view model");
    let cam = Camera { cell: r.at(1, 2), pos: [0.5, 0.5, 0.8], fov_y: 1.1, ..Camera::default() };
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.view_camera(0), cam);
    assert_eq!(view_models(&s.build_visual_entities_for_view(0).0), 1, "a game camera holds the view model again");
}

#[test]
fn the_own_body_is_whole_and_seen_up_close() {
    let (w, r) = one_room(3, 3, 2.0);
    let mut s = session(w);
    let c = r.at(1, 1);

    // First person, beside the south edge: today's sprite, no copy.
    place(&mut s, 0, Pose::new(c, 0.5, 0.12, 0.0));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "{b:?}");
    assert_eq!((b[0].owner, b[0].near_skip), (0, 0.65));
    let first_person = b[0];

    // Third person in the middle of the cell: one sprite, seen from 0.25 cells on, no copy.
    third_person_now(&mut s, 0);
    place(&mut s, 0, Pose::new(c, 0.5, 0.5, 0.0));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "{b:?}");
    assert_eq!((b[0].owner, b[0].near_skip), (NO_OWNER, OWN_BODY_HIDE_DIST));
    assert_eq!(OWN_BODY_HIDE_DIST, 0.25);

    // Beside the south edge: one copy in the cell south, every other field the same.
    place(&mut s, 0, Pose::new(c, 0.5, 0.12, 0.0));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 2, "{b:?}");
    let (own, copy) = (b[0], b[1]);
    assert_eq!(SpriteInst { owner: 0, near_skip: 0.65, ..own }, first_person, "only owner and near_skip differ");
    assert_eq!(own.cell, c);
    assert_eq!(copy.cell, r.at(1, 0));
    near3(copy.pos, [0.5, 1.12, own.pos[2]], 1.0e-5, "copy position in the south cell's chart");
    assert_eq!(SpriteInst { cell: own.cell, pos: own.pos, yaw: own.yaw, ..copy }, own, "every other field equal");
    near(copy.yaw, own.yaw, 1.0e-5, "copy yaw");

    // Near the south-east corner: three copies, east, south and the corner, no cell twice.
    place(&mut s, 0, Pose::new(c, 0.9, 0.1, 0.0));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 4, "{b:?}");
    let mut cells: Vec<CellId> = b[1..].iter().map(|sp| sp.cell).collect();
    cells.sort_unstable();
    let mut want = vec![r.at(2, 1), r.at(1, 0), r.at(2, 0)];
    want.sort_unstable();
    assert_eq!(cells, want);
    let corner = b.iter().find(|sp| sp.cell == r.at(2, 0)).unwrap();
    near3(corner.pos, [-0.1, 1.1, b[0].pos[2]], 1.0e-5, "corner copy");

    // Across a rotated portal: the copy is carried by the portal's transform.
    let (w, a, bp) = two_rooms(Seam::Rotated);
    let mut s = session(w);
    third_person_now(&mut s, 0);
    place(&mut s, 0, Pose::new(a.at(0, 1), 0.1, 0.5, 0.4));
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 2, "{b:?}");
    let edge = s.world.cell(a.at(0, 1)).edges[2];
    let xf = xf_of(2, &edge);
    assert_eq!(b[1].cell, bp.at(1, 2));
    near3(b[1].pos, xf.point3(b[0].pos), 1.0e-5, "copy across the portal");
    near(b[1].yaw, xf.yaw(b[0].yaw), 1.0e-5, "copy yaw across the portal");

    // Split screen: only player 1's own view changes player 1's sprite.
    let (w, r) = one_room(3, 3, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(1, 1), 0.5, 0.7, 0.0));
    s.add_guest(Pose::new(r.at(1, 1), 0.5, 0.12, 0.0)).expect("guest");
    place(&mut s, 1, Pose::new(r.at(1, 1), 0.5, 0.12, 0.0));
    third_person_now(&mut s, 1);
    place(&mut s, 1, Pose::new(r.at(1, 1), 0.5, 0.12, 0.0));
    let v0 = bodies(&s, 0);
    assert_eq!(v0.len(), 2, "{v0:?}");
    assert_eq!((v0[0].owner, v0[0].near_skip), (0, 0.05));
    assert_eq!((v0[1].owner, v0[1].near_skip, v0[1].cell), (1, 0.05, r.at(1, 1)));
    let v1 = bodies(&s, 1);
    assert_eq!(v1.len(), 3, "{v1:?}");
    assert_eq!(SpriteInst { owner: 0, ..v1[0] }, v0[0], "player 0's sprite in view 1 is today's");
    assert_eq!(v1[0].owner, 0);
    assert_eq!((v1[1].owner, v1[1].near_skip, v1[1].cell), (NO_OWNER, OWN_BODY_HIDE_DIST, r.at(1, 1)));
    assert_eq!((v1[2].owner, v1[2].near_skip, v1[2].cell), (NO_OWNER, OWN_BODY_HIDE_DIST, r.at(1, 0)));
}

#[test]
fn the_view_survives_checkpoints_level_loads_and_new_guests() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.step(&idle(), DT);
    let state = s.capture_state();
    let view = PlayerView {
        mode: ViewMode::ThirdPerson,
        third_person: ThirdPersonRig { distance: 2.0, ..ThirdPersonRig::default() },
        ..PlayerView::default()
    };
    s.player.view = view;
    s.step(&idle(), DT);
    s.step(&idle(), DT);
    let eased = tpc(&s, 0);
    assert!(eased.boom > 0.0 && eased.boom < 1.0, "easing out: {}", eased.boom);
    s.restore_state(&state);
    assert_eq!(s.player.view, view, "the checkpoint keeps the live view");
    assert_eq!(tpc(&s, 0), eased, "and its ease");

    // A new guest copies player 0's view.
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    assert_eq!(s.player(1).view, view);

    // LevelManager level loads carry every player's view; the new session starts fully out.
    let level = |id: &str| LevelDescriptor::from_world(id, id, w.clone(), PostProfile::CleanModern);
    let mut m = LevelManager::from_descriptors(
        "38b",
        AssetRegistry::builtin_starter(),
        vec![level("a"), level("b")],
        None,
        false,
    )
    .expect("manager");
    let guest_view = PlayerView {
        mode: ViewMode::ThirdPerson,
        third_person: ThirdPersonRig { shoulder: -0.3, ..ThirdPersonRig::default() },
        ..PlayerView::default()
    };
    {
        let s = m.session_mut();
        let spawn = s.default_guest_spawn(1);
        s.add_guest(spawn).expect("guest");
        s.player_mut(0).view = view;
        s.player_mut(1).view = guest_view;
    }
    assert!(m.load_next_level().expect("load"));
    let s = m.session_mut();
    assert_eq!(s.player_count(), 2);
    assert_eq!(s.player(0).view, view);
    assert_eq!(s.player(1).view, guest_view);
    s.step_players(&[idle(), idle()], DT);
    near(tpc(s, 0).boom, full_rig(s, 0).boom, 1.0e-5, "the new session's player 0 starts fully out");
    assert!(tpc(s, 0).boom > 1.9, "{}", tpc(s, 0).boom);
}

#[test]
fn a_game_override_wins() {
    let (w, r) = one_room(3, 3, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(1, 1), 0.5, 0.12, 0.0));
    third_person_now(&mut s, 0);
    place(&mut s, 0, Pose::new(r.at(1, 1), 0.5, 0.12, 0.0));
    assert_eq!(bodies(&s, 0).len(), 2, "third person: the body and its copy");
    let cam = Camera { cell: r.at(0, 1), pos: [0.5, 0.5, 0.8], yaw: 0.2, fov_y: 1.2, ..Camera::default() };
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.view_camera(0), cam);
    assert!(!s.third_person_active(0));
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson, "the mode itself is kept");
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "today's sprite, no copy: {b:?}");
    assert_eq!((b[0].owner, b[0].near_skip), (0, 0.65));
    s.set_camera_override(0, None);
    assert!(s.third_person_active(0));
    same_camera(s.view_camera(0), tpc(&s, 0).camera, "back to the built-in view");
}

#[test]
fn bad_rig_values_warn_once() {
    let bad = ThirdPersonRig { distance: f32::NAN, pitch_min: 2.0, ..ThirdPersonRig::default() };
    let err = bad.check().expect_err("bad values");
    assert!(err.contains("distance") && err.contains("pitch_min"), "{err}");
    assert!(!err.contains("height") && !err.contains("shoulder"), "{err}");
    let fixed = bad.sanitized();
    assert_eq!(fixed.distance, 1.4, "a non-finite value takes its default");
    assert_eq!((fixed.pitch_min, fixed.pitch_max), (1.1, 1.45), "clamped, then put in order");
    assert!(fixed.check().is_ok());
    assert!(ThirdPersonRig::default().check().is_ok());
    let wild = ThirdPersonRig {
        distance: 9.0,
        height: -3.0,
        shoulder: f32::INFINITY,
        pitch_min: 0.5,
        pitch_max: -0.5,
        return_rate: -1.0,
        fov_y: Some(5.0),
    };
    let err = wild.check().expect_err("bad values");
    for name in ["distance", "height", "shoulder", "pitch_min", "return_rate", "fov_y"] {
        assert!(err.contains(name), "{name} missing from: {err}");
    }
    let w2 = wild.sanitized();
    assert_eq!(
        (w2.distance, w2.height, w2.shoulder, w2.pitch_min, w2.pitch_max, w2.return_rate, w2.fov_y),
        (8.0, -1.0, 0.3, -0.5, 0.5, 0.0, Some(3.0))
    );

    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.player.view = PlayerView { mode: ViewMode::ThirdPerson, third_person: bad, ..PlayerView::default() };
    s.player.snap_view();
    s.step(&idle(), DT);
    // The corrected pitch range is 1.1..=1.45 (looking up), so the floor pulls the camera in;
    // what matters is that it is placed as with the default distance.
    let fc = tpc(&s, 0);
    let p = &s.player;
    assert_eq!(p.pitch, 1.1);
    let want = follow_camera(
        &s.world,
        p.pose.cell,
        p.eye_pos(),
        p.pose.yaw,
        p.pitch,
        p.pose.mirror,
        ThirdPersonRig::default().offsets(),
        p.camera(&s.world).fov_y,
    )
    .unwrap();
    near(fc.boom, want.boom, 1.0e-5, "placed with the default distance");
    same_camera(fc.camera, want.camera, "default distance");
    let down = PlayerInput { look_pitch_delta: 0.5, ..PlayerInput::default() };
    let up = PlayerInput { look_pitch_delta: -0.5, ..PlayerInput::default() };
    for input in [down, up] {
        for _ in 0..5 {
            s.step(&input, DT);
            assert!((1.1 - 1.0e-6..=1.45 + 1.0e-6).contains(&s.player.pitch), "pitch {}", s.player.pitch);
        }
    }
    let warnings: Vec<&String> = s.setup_warnings.iter().filter(|w| w.contains("third-person rig")).collect();
    assert_eq!(warnings.len(), 1, "{:?}", s.setup_warnings);
    assert!(
        warnings[0].contains("player 0") && warnings[0].contains("distance") && warnings[0].contains("pitch_min"),
        "{}",
        warnings[0]
    );
}

/// A game that changes a bad value every frame (a zoom lerped past the range) gets one warning
/// per player and field, not one per value.
#[test]
fn a_changing_bad_rig_value_is_reported_once() {
    let rig_warnings = |s: &GameSession| {
        s.setup_warnings.iter().filter(|w| w.contains("third-person rig")).cloned().collect::<Vec<_>>()
    };
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    for i in 0..10 {
        s.player.view.third_person.distance = 9.0 + i as f32 * 0.1;
        s.step(&idle(), DT);
    }
    let w1 = rig_warnings(&s);
    assert_eq!(w1.len(), 1, "{w1:?}");
    assert!(w1[0].contains("player 0") && w1[0].contains("distance 9 is outside"), "{}", w1[0]);

    // Another field going bad is reported once, naming every bad field.
    for i in 0..10 {
        s.player.view.third_person.height = 3.0 + i as f32 * 0.1;
        s.step(&idle(), DT);
    }
    let w2 = rig_warnings(&s);
    assert_eq!(w2.len(), 2, "{w2:?}");
    assert!(w2[1].contains("height 3 is outside") && w2[1].contains("distance 9.9 is outside"), "{}", w2[1]);

    // A new guest copies player 0's rig: its own warning, once.
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    for i in 0..10 {
        for p in 0..2 {
            s.player_mut(p).view.third_person.distance = 10.0 + i as f32 * 0.1;
        }
        s.step_players(&[idle(), idle()], DT);
    }
    let w3 = rig_warnings(&s);
    assert_eq!(w3.len(), 3, "{w3:?}");
    assert!(w3[2].contains("player 1"), "{}", w3[2]);
}

#[test]
fn replace_world_starts_in_first_person() {
    let (w, r) = one_room(5, 5, 2.0);
    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    third_person_now(&mut s, 0);
    s.replace_world(w, PostProfile::CleanModern);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson, "replace_world builds fresh players");
    assert_eq!(s.player.view, PlayerView::default());
    assert_eq!(s.view_camera(0), s.player.camera(&s.world));
}
