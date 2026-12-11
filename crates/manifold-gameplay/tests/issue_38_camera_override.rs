//! A game supplies its own camera per view (issue #38): `view_camera` returns it, positional
//! sound is heard from view 0's camera, view models are held at it, the player-body billboards
//! can be turned off, and guests' overrides move down with them when a guest leaves.

use manifold_assets::{AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, PostProfile, sprite_kind};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{Actor, AudioCommand, AudioEmitterDef, GameSession, ViewModelMount};

/// A 6 x 3 room; returns the world and the cell at `(x, y)` of the room.
fn room() -> (World, impl Fn(u32, u32) -> u32) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let at = move |x, y| r.at(x, y);
    let world = b.finish(LevelMeta { spawn: Pose::new(at(4, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (world, at)
}

/// A gun with a box on its left side (the in-test gun mesh of `tests/view_model.rs`).
fn assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.3, 0.3, 0.3, 1.0], 0.4, 0.0);
    pb.add_box([0.1, 0.04, 0.02], [0.3, 0.1, 0.06], [0.1, 0.6, 0.9, 1.0], 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let gun = MeshAsset::finish_full("test_gun", "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 0.06);
    reg.add_mesh(gun, false).unwrap();
    reg
}

fn session(world: World) -> GameSession {
    GameSession::new(world, assets(), PostProfile::CleanModern)
}

fn view_models(frame: &MeshGpuFrame) -> Vec<manifold_assets::GpuMeshInst> {
    frame.instances.iter().copied().filter(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0).collect()
}

/// Cell-chart point the instance's local origin maps to (inverting its cell-to-local rows).
fn origin_of(inst: &manifold_assets::GpuMeshInst) -> [f32; 3] {
    let rows = [inst.c2l_row0, inst.c2l_row1, inst.c2l_row2];
    // rows = axes / scale with orthogonal axes, so p = -sum_k t_k * row_k / |row_k|^2.
    let mut p = [0.0f32; 3];
    for r in rows {
        let n2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for k in 0..3 {
            p[k] -= r[3] * r[k] / n2;
        }
    }
    p
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
}

/// A camera in cell `cell` of the room, at eye height, looking along `yaw`.
fn camera_at(cell: u32, x: f32, y: f32, yaw: f32, fov_y: f32) -> Camera {
    Camera { cell, pos: [x, y, 0.8], yaw, pitch: -0.1, roll: 0.0, mirror: false, fov_y }
}

#[test]
fn view_camera_returns_the_override() {
    let (world, at) = room();
    let mut s = session(world);
    let eye = s.view_camera(0);
    assert_eq!(eye, s.player.camera(&s.world));
    // Three cells behind the player (who faces east), wider than the eye's 64-degree limit.
    let cam = camera_at(at(1, 1), 0.5, 0.5, 0.0, 1.6);
    s.set_camera_override(0, Some(cam));
    assert_eq!(s.view_camera(0), cam);
    assert_eq!(s.camera_override(0), Some(cam));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    s.set_camera_override(0, None);
    assert_eq!(s.view_camera(0), eye, "None goes back to the player's eye");
    assert_eq!(s.camera_override(0), None);

    // Bad cameras are ignored with one warning each, and leave the view as it was.
    let bad = [
        Camera { pos: [f32::NAN, 0.5, 0.8], ..cam },
        Camera { yaw: f32::INFINITY, ..cam },
        Camera { pitch: f32::NAN, ..cam },
        Camera { roll: f32::NAN, ..cam },
        Camera { fov_y: f32::NAN, ..cam },
        Camera { cell: 10_000, ..cam },
    ];
    for (k, c) in bad.into_iter().enumerate() {
        s.set_camera_override(0, Some(c));
        assert_eq!(s.view_camera(0), eye, "bad camera {k} was used");
        assert_eq!(s.setup_warnings.len(), k + 1, "bad camera {k}: {:?}", s.setup_warnings);
    }
    // A view that does not exist is refused too.
    s.set_camera_override(1, Some(cam));
    assert_eq!(s.setup_warnings.len(), bad.len() + 1);
    assert_eq!(s.camera_override(1), None);

    // fov_y is clamped to 0.05..3.0 rad.
    s.set_camera_override(0, Some(Camera { fov_y: 5.0, ..cam }));
    assert_eq!(s.view_camera(0).fov_y, 3.0);
    s.set_camera_override(0, Some(Camera { fov_y: 0.0, ..cam }));
    assert_eq!(s.view_camera(0).fov_y, 0.05);

    // A stored camera whose cell is no longer in the world falls back to the eye.
    let last = s.world.len() as u32 - 1;
    s.set_camera_override(0, Some(Camera { cell: last, ..cam }));
    assert_eq!(s.view_camera(0).cell, last);
    s.world.cells.truncate(last as usize);
    assert_eq!(s.view_camera(0), eye);
    assert_eq!(s.listener_pose(), s.player.pose);
}

#[test]
fn sounds_are_heard_from_the_camera() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 1, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.2, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = session(world);
    let cam = camera_at(r.at(5, 0), 0.8, 0.5, std::f32::consts::PI, 1.2);
    s.set_camera_override(0, Some(cam));
    let lp = s.listener_pose();
    assert_eq!((lp.cell, lp.x, lp.y, lp.yaw, lp.mirror), (cam.cell, cam.pos[0], cam.pos[1], cam.yaw, cam.mirror));

    assert!(s.play_sfx_at(cam.cell, cam.pos, "knock", 1.0));
    let q = s.queued_positional_sfx.last().expect("queued");
    assert!(q.distance < 0.1, "heard {} cells away: from the player, not the camera", q.distance);

    assert!(s.play_sound_event_at(cam.cell, cam.pos, "knock", 1.0));
    match s.audio.commands.last() {
        Some(AudioCommand::Sound { distance, .. }) => assert!(*distance < 0.1, "palette sound heard {distance} cells away"),
        other => panic!("no sound queued: {other:?}"),
    }

    s.add_audio_emitter(AudioEmitterDef {
        id: "radio".into(),
        cell: cam.cell,
        pos: cam.pos,
        sound: "radio_loop".into(),
        gain: 1.0,
        radius: 2.0,
        ..AudioEmitterDef::default()
    });
    let frames = s.audio_emitter_frames(false, &|_| true);
    assert!((frames[0].gain - 1.0).abs() < 0.01, "emitter at the camera heard at gain {}", frames[0].gain);

    // Without the override the same spot is five cells from the player.
    s.set_camera_override(0, None);
    assert!(s.play_sfx_at(cam.cell, cam.pos, "knock", 1.0));
    assert!(s.queued_positional_sfx.last().unwrap().distance > 4.0);
}

#[test]
fn view_model_follows_the_override() {
    let toml = r#"
name = "held"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 4
depth = 2
[[actors]]
id = "gun"
archetype = "prop"
room = "r"
x = 1.5
y = 0.5
mesh_asset = "test_gun"
"#;
    let mut world = LevelBlueprint::from_toml_str(toml).unwrap().compile().unwrap();
    let def = world.meta.actors.remove(0);
    let cam_cell = world.cell(world.meta.spawn.cell).edges[0].to;
    let mut s = session(world);
    let mut a = Actor::from_spawn_def(&def);
    a.view_model = Some(ViewModelMount::default());
    s.spawn_actor(a);

    let cam = Camera { cell: cam_cell, pos: [0.3, 0.6, 1.1], yaw: 2.4, pitch: -0.3, roll: 0.0, mirror: false, fov_y: 1.4 };
    s.set_camera_override(0, Some(cam));
    let frame = s.build_visual_entities().0;
    let vm = view_models(&frame);
    assert_eq!(vm.len(), 1);
    assert_eq!(vm[0].cell, cam.cell);
    let (f, r, u) = cam.basis();
    let m = ViewModelMount::default();
    let want = [0, 1, 2].map(|k| cam.pos[k] + f[k] * m.forward + r[k] * m.right + u[k] * m.up);
    assert!(close(origin_of(&vm[0]), want), "{:?} vs {want:?}", origin_of(&vm[0]));
}

#[test]
fn body_sprites_can_be_turned_off() {
    let (world, _) = room();
    let mut s = session(world);
    s.add_guest(s.default_guest_spawn(1)).unwrap();
    let bodies = |s: &GameSession, view| {
        s.build_visual_entities_for_view(view).1.iter().filter(|sp| sp.kind == sprite_kind::PLAYER_BODY).count()
    };
    assert!(s.player_body_sprites, "on by default");
    assert_eq!(bodies(&s, 0), 2);
    s.player_body_sprites = false;
    assert_eq!(bodies(&s, 0), 0);
    assert_eq!(bodies(&s, 1), 0);
}

#[test]
fn split_screen_overrides_are_per_view_and_shift_on_remove_guest() {
    let (world, at) = room();
    let mut s = session(world);
    for i in 1..3 {
        s.add_guest(s.default_guest_spawn(i)).unwrap();
    }
    assert_eq!(s.player_count(), 3);
    let cam = camera_at(at(0, 2), 0.5, 0.5, -0.7, 1.0);
    s.set_camera_override(2, Some(cam));
    assert_eq!(s.view_camera(2), cam);
    assert_eq!(s.view_camera(1), s.player(1).camera(&s.world));
    assert_eq!(s.view_camera(0), s.player.camera(&s.world));
    assert_eq!(s.listener_pose(), s.player.pose, "only view 0's camera is the listener");

    s.remove_guest(1).unwrap();
    assert_eq!(s.camera_override(1), Some(cam));
    assert_eq!(s.view_camera(1), cam);
    assert_eq!(s.camera_override(2), None);
    assert_eq!(s.view_camera(0), s.player.camera(&s.world));
}
