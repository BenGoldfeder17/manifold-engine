//! View-model actors (issue #22) and tilted actors (issue #21) at the gameplay level: the engine
//! places a view model at the player's camera every frame (right cell after moving, mirrored
//! with a mirrored camera), it has no body and no interaction, and actor pitch/roll reach the
//! mesh instances.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_MIRRORED, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{ActorPhysicsDef, ActorSpawnDef, LevelMeta, Pose, World};
use manifold_gameplay::{Actor, GameSession, MeshTilt, PlayerInput, ViewModelMount};

fn world_with(actors: Vec<ActorSpawnDef>) -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { actors, ..LevelMeta::default() })
}

fn actor_def(id: &str, pose: Pose, mesh: &str, tag: Option<&str>) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some(mesh.into()),
        audio_asset: None,
        tag: tag.map(str::to_string),
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

/// A gun with a box on its left side, so a mirror image differs from the original.
fn assets() -> AssetRegistry {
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

fn session(world: World) -> GameSession {
    GameSession::new(world, assets(), PostProfile::CleanModern)
}

fn held_gun(session: &mut GameSession) {
    let mut a = Actor::from_spawn_def(&actor_def("gun", Pose::new(0, 0.5, 0.5, 0.0), "test_gun", Some("pickup")));
    a.view_model = Some(ViewModelMount::default());
    session.spawn_actor(a);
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

#[test]
fn view_model_follows_the_camera_into_the_current_cell_without_lag() {
    let mut s = session(world_with(vec![]));
    held_gun(&mut s);
    for (cell, x, y, yaw, pitch) in [(0u32, 0.5, 0.5, 0.3, 0.0), (4, 0.2, 0.9, 2.0, -0.4), (8, 0.95, 0.1, -1.0, 0.6)] {
        s.player.pose = Pose::new(cell, x, y, yaw);
        s.player.pitch = pitch;
        let frame = s.build_visual_entities().0;
        let vm = view_models(&frame);
        assert_eq!(vm.len(), 1, "exactly one view-model instance, never copied across portals");
        let cam = s.player.camera(&s.world);
        assert_eq!(vm[0].cell, cam.cell);
        let (f, r, u) = cam.basis();
        let m = ViewModelMount::default();
        let want = [0, 1, 2].map(|k| cam.pos[k] + f[k] * m.forward + r[k] * m.right + u[k] * m.up);
        assert!(close(origin_of(&vm[0]), want), "{:?} vs {want:?}", origin_of(&vm[0]));
        // The model's forward axis is the view direction (pitch included).
        let fwd = [vm[0].c2l_row0[0], vm[0].c2l_row0[1], vm[0].c2l_row0[2]];
        assert!(close(fwd, f), "{fwd:?} vs {f:?}");
    }
}

#[test]
fn view_model_in_a_mirrored_chart_looks_the_same_on_screen() {
    let world = world_with(vec![]);
    let mut s = session(world.clone());
    held_gun(&mut s);
    // Pixels (of a 160x90 view) showing the gun, with the triangle each one shows.
    let mut shot = |mirror: bool| {
        s.player.pose = Pose { mirror, ..Pose::new(4, 0.5, 0.5, 1.2) };
        s.player.pitch = -0.2;
        let frame = s.build_visual_entities().0;
        let vm = view_models(&frame);
        assert_eq!(vm[0].meta[2] & INST_FLAG_MIRRORED != 0, mirror);
        let cam: Camera = s.player.camera(&s.world);
        let mut px = Vec::new();
        for py in 0..90 {
            for x in 0..160 {
                let nx = ((x as f32 + 0.5) / 160.0) * 2.0 - 1.0;
                let ny = 1.0 - ((py as f32 + 0.5) / 90.0) * 2.0;
                let h = manifold_render::trace_primary_with_meshes::<&[u8]>(
                    &world,
                    &frame,
                    &[],
                    cam.cell,
                    cam.pos,
                    cam.ray(nx, ny, 16.0 / 9.0),
                    60.0,
                );
                if let Some(m) = h.mesh.filter(|_| h.view_model) {
                    px.push((x, py, m.tri_idx - frame.instances[m.inst_idx as usize].meta[3]));
                }
            }
        }
        px
    };
    let plain = shot(false);
    let mirrored = shot(true);
    assert!(plain.len() > 200, "gun covers {} px", plain.len());
    // Same pixels showing the same triangles (allowing a handful of edge pixels for rounding).
    let differ =
        plain.iter().filter(|p| !mirrored.contains(p)).count() + mirrored.iter().filter(|p| !plain.contains(p)).count();
    assert!(differ * 100 <= plain.len(), "{differ} of {} pixels differ with a mirrored camera", plain.len());
}

#[test]
fn view_model_has_no_body_no_interaction_and_no_behaviour() {
    let pose = Pose::new(4, 0.5, 0.5, 0.0);
    let mut s = session(world_with(vec![actor_def("held", pose, "test_gun", Some("pickup"))]));
    let i = s.actors.iter().position(|a| a.id == "held").unwrap();
    assert!(s.actors[i].body_id.is_some(), "a spawned actor starts with a body");
    assert!(s.actor_is_interactable(&s.actors[i]));
    s.actors[i].view_model = Some(ViewModelMount::default());
    assert!(!s.actor_is_interactable(&s.actors[i]), "a view model is never interactable");
    s.player.pose = pose;
    s.step(&PlayerInput { interact: true, ..PlayerInput::default() }, 1.0 / 60.0);
    assert!(s.actors[i].body_id.is_none(), "the view model's body is removed");
    assert!(!s.physics.bodies.iter().any(|b| b.actor_id.as_deref() == Some("held")), "no body left to push or shoot");
    assert!(!s.collected_items.contains("held"), "standing on it and pressing interact does nothing");
    assert!(s.actors[i].alive);
    // It keeps animating while held.
    let t0 = s.actors[i].anim_time;
    s.step(&PlayerInput::default(), 1.0 / 60.0);
    assert!(s.actors[i].anim_time > t0);
    // A mount for a player that does not exist is not drawn.
    s.actors[i].view_model = Some(ViewModelMount { player: 1, ..ViewModelMount::default() });
    assert!(view_models(&s.build_visual_entities().0).is_empty());
}

#[test]
fn actor_pitch_and_roll_reach_the_mesh_instance() {
    let tilted =
        ActorSpawnDef { pitch: 0.4, roll: -0.3, ..actor_def("crate", Pose::new(4, 0.5, 0.5, 0.0), "test_gun", None) };
    let upright = actor_def("crate", Pose::new(4, 0.5, 0.5, 0.0), "test_gun", None);
    let frame_of = |def: ActorSpawnDef| session(world_with(vec![def])).build_visual_entities().0;
    let (a, b) = (frame_of(tilted.clone()), frame_of(upright));
    let s = session(world_with(vec![tilted]));
    assert_eq!(s.actors[0].tilt, MeshTilt::new(0.4, -0.3));
    let axes = manifold_assets::mesh_axes(0.0, MeshTilt::new(0.4, -0.3), false);
    // The instance's forward row is the tilted forward axis; the upright one stays level.
    let fwd = |f: &MeshGpuFrame| {
        let r = f.instances[0].c2l_row0;
        let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        [r[0] / l, r[1] / l, r[2] / l]
    };
    assert!(close(fwd(&a), axes[0]));
    assert_eq!(fwd(&b)[2], 0.0);
}

#[test]
fn blueprint_actors_take_pitch_and_roll_in_degrees() {
    let toml = r#"
name = "tilt"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 2
depth = 2
[[actors]]
id = "fallen"
archetype = "prop"
room = "r"
x = 1.5
y = 1.5
yaw_deg = 90.0
pitch_deg = 30.0
roll_deg = -90.0
mesh_asset = "cargo_crate"
[[actors]]
id = "upright"
archetype = "prop"
room = "r"
x = 0.5
y = 1.5
mesh_asset = "cargo_crate"
"#;
    let bp = LevelBlueprint::from_toml_str(toml).unwrap();
    let world = bp.compile().unwrap();
    let a = &world.meta.actors;
    assert!((a[0].pitch - 30f32.to_radians()).abs() < 1e-6 && (a[0].roll + 90f32.to_radians()).abs() < 1e-6);
    assert_eq!((a[1].pitch, a[1].roll), (0.0, 0.0));
    // Untilted actors serialize exactly as before (no new keys), tilted ones round-trip.
    let out = bp.to_toml_string().unwrap();
    assert_eq!(out.matches("pitch_deg").count(), 1);
    assert_eq!(out.matches("roll_deg").count(), 1);
    assert_eq!(LevelBlueprint::from_toml_str(&out).unwrap(), bp);
    // Still strict about misspellings.
    assert!(LevelBlueprint::from_toml_str(&toml.replace("pitch_deg", "pitch_degs")).is_err());
}
