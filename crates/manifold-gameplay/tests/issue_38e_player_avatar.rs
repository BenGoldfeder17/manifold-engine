//! A mesh avatar for each local player (issue #38): `set_player_avatar` draws a mesh at the
//! player's feet and heading instead of the `PLAYER_BODY` sprite, in other players' views always
//! and in the player's own view when its camera stands at least `OWN_BODY_HIDE_DIST` from the
//! eye; its animation clip follows the movement state; bad values and unknown names are reported
//! once. The avatar is a figure made of boxes in this file (no starter content).

#![allow(clippy::needless_update)]

use std::f32::consts::{FRAC_PI_2, PI};

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, INST_FLAG_MIRRORED, INST_FLAG_PORTAL_DUP,
    MeshAsset, MeshGpuFrame, MeshNode, PartBuilder,
};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::topo::xf_of;
use manifold_core::view::{Camera, NO_OWNER, PostProfile, SpriteInst, sprite_kind};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::{
    AvatarClips, AvatarState, GameSession, LevelDescriptor, LevelManager, OWN_BODY_HIDE_DIST, PlayerAvatar,
    PlayerInput, ThirdPersonRig, ViewMode,
};

const DT: f32 = 1.0 / 60.0;

fn room(b: &mut WorldBuilder, w: u32, h: u32, ceil: f32) -> Patch {
    b.euclidean_room(w, h, 0.0, ceil, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0)
}

fn one_room(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, w, h, 2.0);
    let spawn = Pose::new(r.at(w / 2, h / 2), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), r)
}

/// Two 3x3 rooms A and B, A's west edge of `A.at(0, 1)` glued to B (38a's test worlds):
/// `mirrored` = `link_ex(.., B.at(2,1), 0, Open, true, 0.0)`, else a quarter turn into `B.at(1,2)`.
fn two_rooms(mirrored: bool) -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 3, 2.0);
    let bp = room(&mut b, 3, 3, 2.0);
    if mirrored {
        b.link_ex(a.at(0, 1), 2, bp.at(2, 1), 0, EdgeKind::Open, true, 0.0);
    } else {
        b.link(a.at(0, 1), 2, bp.at(1, 2), 1, EdgeKind::Open);
    }
    let spawn = Pose::new(a.at(1, 1), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), a, bp)
}

/// A figure about 0.9 cells tall: legs, torso and head on node 1. With `nose`, a nose box on its
/// front, local +y. The clips hold node 1 still in slightly different places, so each clip poses
/// it differently; `extra_clip` adds one more.
fn figure(id: &str, nose: bool, extra_clip: Option<&str>) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    let grey = [0.6, 0.6, 0.6, 1.0];
    pb.add_box([-0.08, -0.12, 0.0], [0.08, 0.12, 0.45], grey, 0.6, 0.0);
    pb.add_box([-0.1, -0.18, 0.45], [0.1, 0.18, 0.75], [0.2, 0.4, 0.8, 1.0], 0.6, 0.0);
    pb.add_box([-0.08, -0.08, 0.75], [0.08, 0.08, 0.9], [0.9, 0.7, 0.6, 1.0], 0.6, 0.0);
    if nose {
        pb.add_box([-0.02, 0.08, 0.8], [0.02, 0.16, 0.84], [0.9, 0.1, 0.1, 1.0], 0.6, 0.0);
    }
    let id_q = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id_q, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id_q, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    // "Idle" is not clip 0, so a fallback to it is not the clip-0 default.
    let mut clips = vec![
        hold("Armature|Walk", [0.02, 0.0, 0.0]),
        hold("Run", [0.04, 0.0, 0.0]),
        hold("Jump", [0.0, 0.0, 0.03]),
        hold("Idle", [0.0, 0.0, 0.0]),
    ];
    if let Some(name) = extra_clip {
        clips.push(hold(name, [0.0, 0.0, -0.02]));
    }
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], clips, vec![], 0.9)
}

fn assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(figure("figure", false, None), false).unwrap();
    reg.add_mesh(figure("figure_nose", true, Some("Death")), false).unwrap();
    reg
}

fn session(world: World) -> GameSession {
    GameSession::new(world, assets(), PostProfile::CleanModern)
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

fn step_all(s: &mut GameSession, input: PlayerInput, frames: usize) {
    for _ in 0..frames {
        let inputs = vec![input; s.player_count()];
        s.step_players(&inputs, DT);
    }
}

/// Third person, snapped out, one idle step.
fn third_person_now(s: &mut GameSession, i: usize) {
    assert!(s.set_view_mode(i, ViewMode::ThirdPerson));
    s.player_mut(i).snap_view();
    step_all(s, idle(), 1);
}

fn bodies(s: &GameSession, view: usize) -> Vec<SpriteInst> {
    s.build_visual_entities_for_view(view).1.into_iter().filter(|sp| sp.kind == sprite_kind::PLAYER_BODY).collect()
}

fn frame(s: &GameSession, view: usize) -> MeshGpuFrame {
    s.build_visual_entities_for_view(view).0
}

/// The avatar's primary instance (not a portal copy) in view `view`'s frame.
fn primary(s: &GameSession, view: usize) -> Option<manifold_assets::GpuMeshInst> {
    frame(s, view).instances.into_iter().find(|i| i.meta[2] & INST_FLAG_PORTAL_DUP == 0)
}

/// Name of the clip `avatar_clip(i)` plays.
fn clip(s: &GameSession, i: usize) -> String {
    let (c, _) = s.avatar_clip(i).expect("a drawable avatar");
    let mesh = &s.player(i).avatar.as_ref().unwrap().mesh;
    s.assets.mesh(mesh).unwrap().clip_name(c).unwrap().to_string()
}

fn avatar_warnings(s: &GameSession) -> Vec<&String> {
    s.setup_warnings.iter().filter(|w| w.contains("avatar")).collect()
}

fn norm(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[test]
fn avatar_replaces_the_body_sprite() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, -FRAC_PI_2)).expect("guest");
    step_all(&mut s, idle(), 1);
    let guest_sprites = |s: &GameSession, view: usize| -> Vec<SpriteInst> {
        bodies(s, view).into_iter().filter(|b| b.owner == 1).collect()
    };
    let before = [guest_sprites(&s, 0), guest_sprites(&s, 1)];
    assert!(s.set_player_avatar(0, Some(PlayerAvatar::new("figure"))));
    assert!(!s.set_player_avatar(2, Some(PlayerAvatar::new("figure"))), "no player 2");

    assert!(!bodies(&s, 1).iter().any(|b| b.owner == 0), "view 1 draws player 0's mesh, not its sprite");
    assert!(!frame(&s, 1).instances.is_empty(), "view 1 has the mesh");
    // First person: view 0 keeps today's sprite of player 0 (seen through portal loops).
    let own: Vec<SpriteInst> = bodies(&s, 0).into_iter().filter(|b| b.owner == 0).collect();
    assert_eq!(own.len(), 1, "{own:?}");
    assert_eq!(own[0].near_skip, 0.05);
    assert_eq!(own[0].pos, [s.player.pose.x, s.player.pose.y, s.player.phys.z]);
    assert_eq!([guest_sprites(&s, 0), guest_sprites(&s, 1)], before, "player 1's sprite unchanged");

    third_person_now(&mut s, 0);
    let before = [guest_sprites(&s, 0), guest_sprites(&s, 1)];
    let b0 = bodies(&s, 0);
    assert!(!b0.iter().any(|b| b.owner == 0 || b.owner == NO_OWNER), "third person: player 0 is its mesh: {b0:?}");
    assert!(s.own_body_visible(0));
    assert_eq!(guest_sprites(&s, 0).len(), 1);
    // Without the avatar the same frame has the third-person own-body sprite, and player 1's
    // sprites are the same either way.
    s.set_player_avatar(0, None);
    assert!(bodies(&s, 0).iter().any(|b| b.owner == NO_OWNER), "the body sprite is back");
    assert_eq!([guest_sprites(&s, 0), guest_sprites(&s, 1)], before, "player 1's sprite unchanged");
}

#[test]
fn own_avatar_only_in_third_person() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(4, 2), 0.5, 0.5, PI)).expect("guest");
    step_all(&mut s, idle(), 1);
    assert!(frame(&s, 0).instances.is_empty(), "no mesh before the avatar");
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    assert!(frame(&s, 0).instances.is_empty(), "first person: not in the own view");
    assert!(!s.own_body_visible(0));
    assert!(!frame(&s, 1).instances.is_empty(), "first person: in the guest's view");

    third_person_now(&mut s, 0);
    assert!(s.own_body_visible(0));
    assert!(!frame(&s, 0).instances.is_empty(), "third person: in the own view");

    // A rig without shoulder and height and a wall right behind: the camera is at the head.
    s.player.view.third_person = ThirdPersonRig { shoulder: 0.0, height: 0.0, ..ThirdPersonRig::default() };
    place(&mut s, 0, Pose::new(r.at(0, 2), 0.3, 0.5, 0.0));
    s.player.snap_view();
    let cam = s.view_camera(0);
    let d = norm([0, 1, 2].map(|k| cam.pos[k] - s.player.eye_pos()[k]));
    assert_eq!(cam.cell, s.player.pose.cell);
    eprintln!("wall 0.3 behind: the camera is {d} from the eye");
    assert!(d < OWN_BODY_HIDE_DIST, "the camera is {d} from the eye");
    assert!(!s.own_body_visible(0));
    assert!(frame(&s, 0).instances.is_empty(), "camera at the body: no mesh in the own view");
    assert!(!bodies(&s, 0).iter().any(|b| b.owner == 0 || b.owner == NO_OWNER), "and no sprite");
    assert!(!frame(&s, 1).instances.is_empty(), "still in the guest's view");

    place(&mut s, 0, Pose::new(r.at(0, 2), 0.5, 0.5, 0.0));
    s.player.snap_view();
    let cam = s.view_camera(0);
    let d = norm([0, 1, 2].map(|k| cam.pos[k] - s.player.eye_pos()[k]));
    eprintln!("wall 0.5 behind: the camera is {d} from the eye");
    assert!(d >= OWN_BODY_HIDE_DIST, "the camera is {d} from the eye");
    assert!(s.own_body_visible(0));
    assert!(!frame(&s, 0).instances.is_empty(), "the wall 0.5 behind: the mesh is drawn");
}

#[test]
fn clips_follow_the_movement_state() {
    let (w, r) = one_room(9, 9);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(1, 4), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(1, 7), 0.5, 0.5, 0.0)).expect("guest");
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    s.set_player_avatar(1, Some(PlayerAvatar::new("figure")));
    let input0 = |s: &mut GameSession, input: PlayerInput, frames: usize| {
        for _ in 0..frames {
            s.step_players(&[input, idle()], DT);
        }
    };
    input0(&mut s, idle(), 5);
    assert_eq!(s.player(0).avatar_state(), AvatarState::Idle);
    assert_eq!(clip(&s, 0), "Idle");

    input0(&mut s, forward(), 20);
    assert_eq!(s.player(0).avatar_state(), AvatarState::Walk);
    assert_eq!(clip(&s, 0), "Armature|Walk");

    input0(&mut s, PlayerInput { sprint: true, ..forward() }, 30);
    assert_eq!(s.player(0).avatar_state(), AvatarState::Run);
    assert_eq!(clip(&s, 0), "Run");

    input0(&mut s, idle(), 60);
    assert_eq!(clip(&s, 0), "Idle");
    input0(&mut s, PlayerInput { jump: true, ..idle() }, 1);
    input0(&mut s, idle(), 2);
    assert!(!s.player(0).phys.grounded, "airborne");
    assert_eq!(s.player(0).avatar_state(), AvatarState::Air);
    assert_eq!(clip(&s, 0), "Jump");
    input0(&mut s, idle(), 90);
    assert!(s.player(0).phys.grounded, "landed");

    let crouch = PlayerInput { crouch: true, ..idle() };
    input0(&mut s, crouch, 10);
    assert_eq!(s.player(0).avatar_state(), AvatarState::Crouch);
    assert_eq!(clip(&s, 0), "Idle", "no crouch clip: idle");
    input0(&mut s, PlayerInput { crouch: true, ..forward() }, 20);
    let v = s.player(0).phys.vel;
    assert!(v[0].hypot(v[1]) > 0.5, "crouch-walking at {v:?}");
    assert_eq!(s.player(0).avatar_state(), AvatarState::Crouch, "crouch-walking is crouch, not walk");
    assert_eq!(clip(&s, 0), "Idle");

    s.player_mut(1).down = true;
    input0(&mut s, idle(), 2);
    assert_eq!(s.player(1).avatar_state(), AvatarState::Down);
    assert_eq!(clip(&s, 1), "Idle", "no down clip: idle (drawn standing)");
    s.set_player_avatar(1, Some(PlayerAvatar::new("figure_nose")));
    assert_eq!(clip(&s, 1), "Death", "a 'Death' clip plays for a down player");
    assert!(avatar_warnings(&s).is_empty(), "fallbacks are not reported: {:?}", s.setup_warnings);

    // A game that sets both speeds to 0: a player at rest is idle.
    input0(&mut s, idle(), 30);
    s.player_mut(0).walk_speed = 0.0;
    s.player_mut(0).sprint_speed = 0.0;
    input0(&mut s, idle(), 30);
    assert_eq!(s.player(0).avatar_state(), AvatarState::Idle);
}

#[test]
fn time_restarts_when_the_state_changes() {
    let (w, r) = one_room(9, 9);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(1, 4), 0.5, 0.5, 0.0));
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    step_all(&mut s, idle(), 3);
    step_all(&mut s, forward(), 30);
    assert_eq!(s.player.avatar_state(), AvatarState::Walk);
    let t = s.player.avatar_anim_time();
    assert!((0.4..=0.5).contains(&t), "walked about 0.5 s: {t}");
    assert_eq!(s.avatar_clip(0).unwrap().1, t);
    let sprint = PlayerInput { sprint: true, ..forward() };
    let mut frames = 0;
    while s.player.avatar_state() != AvatarState::Run {
        step_all(&mut s, sprint, 1);
        frames += 1;
        assert!(frames < 120, "never ran");
    }
    assert!(s.player.avatar_anim_time() < 0.5 * DT, "the run clip starts at 0: {}", s.player.avatar_anim_time());
    step_all(&mut s, sprint, 6);
    assert!((s.player.avatar_anim_time() - 6.0 * DT).abs() < 1.0e-4, "and plays at real time");
}

#[test]
fn named_clips_win_and_unknown_names_are_reported_once() {
    let (w, r) = one_room(9, 9);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(1, 4), 0.5, 0.5, 0.0));
    let av = PlayerAvatar {
        clips: AvatarClips { walk: Some("Run".into()), idle: Some("Wave".into()), ..AvatarClips::default() },
        ..PlayerAvatar::new("figure")
    };
    s.set_player_avatar(0, Some(av));
    step_all(&mut s, idle(), 10);
    let warnings = avatar_warnings(&s);
    assert_eq!(warnings.len(), 1, "{:?}", s.setup_warnings);
    assert!(
        warnings[0].contains("'Wave'") && warnings[0].contains("using the automatic choice for 'idle'"),
        "{}",
        warnings[0]
    );
    assert!(warnings[0].contains("player 0 avatar") && warnings[0].contains("'figure'"), "{}", warnings[0]);
    assert_eq!(clip(&s, 0), "Idle", "the automatic choice");
    step_all(&mut s, forward(), 20);
    assert_eq!(s.player.avatar_state(), AvatarState::Walk);
    assert_eq!(clip(&s, 0), "Run", "the named walk clip");
    assert_eq!(avatar_warnings(&s).len(), 1, "once");
}

#[test]
fn unknown_mesh_keeps_the_sprite_and_warns_once() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    let no_avatar = (bodies(&s, 0), bodies(&s, 1));
    s.set_player_avatar(0, Some(PlayerAvatar::new("no_such_mesh")));
    assert_eq!(s.avatar_clip(0), None);
    assert_eq!((bodies(&s, 0), bodies(&s, 1)), no_avatar, "the sprites as without an avatar");
    assert!(frame(&s, 1).instances.is_empty());
    step_all(&mut s, idle(), 10);
    let warnings = avatar_warnings(&s);
    assert_eq!(warnings.len(), 1, "{:?}", s.setup_warnings);
    assert!(warnings[0].contains("'no_such_mesh'") && warnings[0].contains("not in the registry"), "{}", warnings[0]);
    assert!(bodies(&s, 1).iter().any(|b| b.owner == 0), "the sprite is drawn");
}

#[test]
fn bad_values_are_reported_and_replaced() {
    let bad = PlayerAvatar { scale: f32::NAN, z_offset: f32::INFINITY, yaw_offset: 0.3, ..PlayerAvatar::new("figure") };
    let err = bad.check().expect_err("bad values");
    assert!(err.contains("scale") && err.contains("z_offset") && !err.contains("yaw_offset"), "{err}");
    let fixed = bad.sanitized();
    assert_eq!((fixed.scale, fixed.z_offset, fixed.yaw_offset), (1.0, 0.0, 0.3));
    assert!(fixed.check().is_ok());
    assert!(PlayerAvatar { scale: 0.0, ..PlayerAvatar::new("m") }.check().is_err(), "scale 0");
    assert!(PlayerAvatar { scale: -1.0, ..PlayerAvatar::new("m") }.sanitized().scale == 1.0);
    let d = PlayerAvatar::default();
    assert_eq!((d.mesh.as_str(), d.scale, d.z_offset, d.yaw_offset, d.casts_shadow), ("", 1.0, 0.0, 0.0, true));
    assert_eq!(d.clips, AvatarClips::default());

    let row_scale = |s: &GameSession| {
        let i = primary(s, 1).expect("the avatar in view 1");
        1.0 / norm([i.c2l_row0[0], i.c2l_row0[1], i.c2l_row0[2]])
    };
    let (w, r) = one_room(5, 5);
    // Set directly in the field: no frame sees the bad scale, the next step reports and fixes it.
    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    s.player.avatar = Some(bad.clone());
    assert!((row_scale(&s) - 1.0).abs() < 1.0e-4, "drawn at scale 1: {}", row_scale(&s));
    step_all(&mut s, idle(), 3);
    let warnings = avatar_warnings(&s);
    assert_eq!(warnings.len(), 1, "{:?}", s.setup_warnings);
    assert!(warnings[0].contains("player 0") && warnings[0].contains("scale"), "{}", warnings[0]);
    assert_eq!(s.player.avatar, Some(fixed.clone()), "stored sanitized");

    // Through set_player_avatar: reported at once, stored sanitized.
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    assert!(s.set_player_avatar(0, Some(bad)));
    assert_eq!(s.player.avatar, Some(fixed));
    assert_eq!(avatar_warnings(&s).len(), 1, "{:?}", s.setup_warnings);
    assert!((row_scale(&s) - 1.0).abs() < 1.0e-4);
    step_all(&mut s, idle(), 3);
    assert_eq!(avatar_warnings(&s).len(), 1, "once: {:?}", s.setup_warnings);
}

/// A game that writes a different bad value every frame gets one warning per player and field,
/// not one per value.
#[test]
fn a_changing_bad_avatar_value_is_reported_once() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    // Written into the field: fixed at each step.
    for i in 0..10 {
        s.player.avatar = Some(PlayerAvatar { scale: -0.1 - i as f32 * 0.1, ..PlayerAvatar::new("figure") });
        step_all(&mut s, idle(), 1);
        assert_eq!(s.player.avatar.as_ref().map(|a| a.scale), Some(1.0), "stored sanitized");
    }
    let warnings = avatar_warnings(&s);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("player 0 avatar: scale -0.1 is not above 0"), "{}", warnings[0]);
    // Through set_player_avatar.
    for i in 0..5 {
        assert!(s.set_player_avatar(0, Some(PlayerAvatar { scale: -2.0 - i as f32, ..PlayerAvatar::new("figure") })));
    }
    assert_eq!(avatar_warnings(&s).len(), 1, "{:?}", s.setup_warnings);
    // Another field going bad is reported once.
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(s.set_player_avatar(0, Some(PlayerAvatar { z_offset: v, ..PlayerAvatar::new("figure") })));
    }
    let warnings = avatar_warnings(&s);
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings[1].contains("player 0 avatar: z_offset is NaN"), "{}", warnings[1]);
}

/// Unit image of the mesh's local +y in the instance's chart (from the cell-to-local rows).
fn mesh_y_axis(i: &manifold_assets::GpuMeshInst) -> [f32; 2] {
    let r = i.c2l_row1;
    let n = r[0].hypot(r[1]);
    [r[0] / n, r[1] / n]
}

#[test]
fn mirrored_chart_draws_a_mirror_image() {
    let (w, a, bp) = two_rooms(true);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(a.at(0, 1), 0.6, 0.5, PI));
    s.add_guest(Pose::new(a.at(2, 1), 0.5, 0.5, PI)).expect("guest");
    // The figure faces local +y: a quarter turn back puts its front on the heading.
    let av = PlayerAvatar { yaw_offset: -FRAC_PI_2, ..PlayerAvatar::new("figure_nose") };
    s.set_player_avatar(0, Some(av));
    let facing = |s: &GameSession| {
        let i = primary(s, 1).expect("the avatar in view 1");
        let y = mesh_y_axis(&i);
        let yaw = s.player.pose.yaw;
        (i.meta[2] & INST_FLAG_MIRRORED != 0, y[0] * yaw.cos() + y[1] * yaw.sin(), i.cell)
    };
    let (mirrored, dot, cell) = facing(&s);
    assert!(!mirrored);
    assert!(dot > 0.99, "faces the heading before the seam: {dot}");
    assert_eq!(cell, a.at(0, 1));
    let mut frames = 0;
    while !s.player.pose.mirror || frames < 10 {
        let inputs = [forward(), idle()];
        s.step_players(&inputs, DT);
        frames += 1;
        assert!(frames < 200, "never crossed the seam: {:?}", s.player.pose);
    }
    assert!(bp.contains(s.player.pose.cell));
    let (mirrored, dot, cell) = facing(&s);
    assert_eq!(cell, s.player.pose.cell);
    assert!(mirrored, "a mirror image after the seam");
    assert!(dot > 0.99, "faces the heading after the seam: {dot}");
}

#[test]
fn the_avatar_is_drawn_with_the_camera_behind_a_portal() {
    let (w, a, bp) = two_rooms(false);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(a.at(0, 1), 0.4, 0.5, 0.0));
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    third_person_now(&mut s, 0);
    assert!(bp.contains(s.view_camera(0).cell), "the camera is behind the portal: {:?}", s.view_camera(0));
    assert!(s.own_body_visible(0));
    let i = primary(&s, 0).expect("the avatar in view 0");
    assert_eq!(i.cell, a.at(0, 1));
}

#[test]
fn an_override_close_to_the_eye_hides_the_avatar() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    step_all(&mut s, idle(), 1);
    let eye = s.player.eye_pos();
    let cam = Camera { cell: r.at(2, 2), pos: [eye[0] - 0.1, eye[1], eye[2]], fov_y: 1.1, ..Camera::default() };
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.view_camera(0), cam);
    assert!(!s.own_body_visible(0));
    assert!(frame(&s, 0).instances.is_empty());
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "today's sprite: {b:?}");
    assert_eq!((b[0].owner, b[0].near_skip), (0, 0.65));
    // In third person too: the game camera decides.
    s.set_view_mode(0, ViewMode::ThirdPerson);
    assert!(!s.own_body_visible(0));
    assert_eq!(bodies(&s, 0).len(), 1);

    let far = Camera { cell: r.at(4, 2), pos: [0.5, 0.5, 0.8], yaw: PI, fov_y: 1.1, ..Camera::default() };
    s.set_camera_override(0, Some(far));
    assert!(s.own_body_visible(0));
    assert!(primary(&s, 0).is_some(), "the avatar is drawn");
    assert!(bodies(&s, 0).is_empty(), "and no sprite");

    // Across a portal, 0.1 from the eye in the eye's unfolded frame.
    let (w, a, _bp) = two_rooms(false);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(a.at(0, 1), 0.05, 0.5, 0.0));
    s.set_player_avatar(0, Some(PlayerAvatar::new("figure")));
    let eye = s.player.eye_pos();
    let edge = s.world.cell(a.at(0, 1)).edges[2];
    let x = xf_of(2, &edge);
    let pos = x.point3([eye[0] - 0.1, eye[1], eye[2]]);
    let cam = Camera { cell: edge.to, pos, yaw: x.yaw(0.0), fov_y: 1.1, ..Camera::default() };
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.view_camera(0).cell, edge.to);
    assert!(!s.own_body_visible(0), "0.1 from the eye across the portal");
    assert!(frame(&s, 0).instances.is_empty());
    assert_eq!(bodies(&s, 0).len(), 1);
}

#[test]
fn the_avatar_survives_checkpoints_level_loads_and_new_guests() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w.clone());
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    step_all(&mut s, idle(), 1);
    let state = s.capture_state();
    let av = PlayerAvatar { scale: 1.1, ..PlayerAvatar::new("figure") };
    s.set_player_avatar(0, Some(av.clone()));
    step_all(&mut s, idle(), 5);
    let t = s.player.avatar_anim_time();
    assert!(t > 0.0);
    s.restore_state(&state);
    assert_eq!(s.player.avatar, Some(av.clone()), "the checkpoint keeps the live avatar");
    assert_eq!(s.player.avatar_anim_time(), t, "and its clip time");

    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    assert_eq!(s.player(1).avatar, Some(av.clone()), "a new guest copies player 0's");

    let level = |id: &str| LevelDescriptor::from_world(id, id, w.clone(), PostProfile::CleanModern);
    let mut m =
        LevelManager::from_descriptors("38e", assets(), vec![level("a"), level("b")], None, false).expect("manager");
    let guest_av = PlayerAvatar::new("figure_nose");
    {
        let s = m.session_mut();
        let spawn = s.default_guest_spawn(1);
        s.add_guest(spawn).expect("guest");
        s.set_player_avatar(0, Some(av.clone()));
        s.set_player_avatar(1, Some(guest_av.clone()));
    }
    assert!(m.load_next_level().expect("load"));
    let s = m.session_mut();
    assert_eq!(s.player_count(), 2);
    assert_eq!(s.player(0).avatar, Some(av));
    assert_eq!(s.player(1).avatar, Some(guest_av));

    // replace_world makes fresh players: the game sets the avatar again.
    let (w2, _) = one_room(5, 5);
    s.replace_world(w2, PostProfile::CleanModern);
    assert_eq!(s.player(0).avatar, None);
}

#[test]
fn no_avatar_changes_nothing() {
    let (w, r) = one_room(5, 5);
    let mut s = session(w);
    place(&mut s, 0, Pose::new(r.at(2, 2), 0.5, 0.5, 0.0));
    step_all(&mut s, idle(), 1);
    assert_eq!(s.player.avatar, None);
    let b = bodies(&s, 0);
    assert_eq!(b.len(), 1, "{b:?}");
    assert_eq!((b[0].owner, b[0].near_skip, b[0].half_width, b[0].height), (0, 0.65, 0.20, 0.90));
    assert_eq!(b[0].pos, [s.player.pose.x, s.player.pose.y, s.player.phys.z]);
    assert!(frame(&s, 0).instances.is_empty());

    s.add_guest(Pose::new(r.at(2, 3), 0.5, 0.5, 0.0)).expect("guest");
    step_all(&mut s, PlayerInput { crouch: true, ..idle() }, 20);
    for view in 0..2 {
        let b = bodies(&s, view);
        assert_eq!(b.len(), 2, "view {view}: {b:?}");
        for (i, sp) in b.iter().enumerate() {
            let p = s.player(i);
            assert_eq!(sp.kind, sprite_kind::PLAYER_BODY);
            assert_eq!((sp.owner, sp.near_skip, sp.half_width, sp.height), (i as u8, 0.05, 0.20, 0.50), "view {view}");
            assert_eq!((sp.cell, sp.pos), (p.pose.cell, [p.pose.x, p.pose.y, p.phys.z]));
        }
    }
    step_all(&mut s, idle(), 20);
    third_person_now(&mut s, 1);
    let b = bodies(&s, 1);
    assert_eq!((b[0].owner, b[0].near_skip, b[0].height), (0, 0.05, 0.90));
    assert_eq!((b[1].owner, b[1].near_skip, b[1].height), (NO_OWNER, OWN_BODY_HIDE_DIST, 0.90));
    assert!(frame(&s, 0).instances.is_empty() && frame(&s, 1).instances.is_empty());
}
