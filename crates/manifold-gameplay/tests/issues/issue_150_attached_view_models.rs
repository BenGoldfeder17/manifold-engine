//! Issue #150: a view model can hold an attached mesh (an arm on a tool). The attached actor is
//! placed in the parent's model frame every frame, so it follows the parent's mount as one rigid
//! piece at any camera pitch and roll and in mirrored charts, and is a view model in every other
//! respect (no body, no interaction, only in the holder's view).

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_VIEWMODEL, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder, mesh_axes,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{ActorSpawnDef, LevelMeta, Pose};
use manifold_gameplay::{Actor, GameSession, PlayerInput, ViewModelAttach, ViewModelMount};

const DT: f32 = 1.0 / 60.0;

fn camera(yaw: f32, pitch: f32, roll: f32, mirror: bool) -> Camera {
    Camera { cell: 3, pos: [0.4, 0.6, 0.8], yaw, pitch, roll, mirror, ..Camera::default() }
}

/// Chart position and axes `[forward, left, up]` of the mesh a mount holds.
fn placed(mount: &ViewModelMount, cam: &Camera) -> ([f32; 3], [[f32; 3]; 3]) {
    let (pose, z, tilt) = mount.place(cam);
    ([pose.x, pose.y, z], mesh_axes(pose.yaw, tilt, pose.mirror))
}

#[test]
fn attached_with_nothing_is_the_parent() {
    let plain = ViewModelMount::default();
    assert_eq!(plain.attached([0.0; 3], 0.0, 0.0, 0.0), plain);
    let turned = ViewModelMount { yaw: 0.4, pitch: -0.3, roll: 0.25, player: 1, ..ViewModelMount::default() };
    let same = turned.attached([0.0; 3], 0.0, 0.0, 0.0);
    assert_eq!((same.forward, same.right, same.up, same.player), (turned.forward, turned.right, turned.up, 1));
    for (a, b) in [(same.yaw, turned.yaw), (same.pitch, turned.pitch), (same.roll, turned.roll)] {
        assert!((a - b).abs() < 1.0e-5, "{same:?} vs {turned:?}");
    }
}

#[test]
fn an_attached_mesh_stays_rigid_on_its_parent() {
    let attachments = [
        ([0.2f32, 0.0, 0.0], 0.0f32, 0.0f32, 0.0f32),
        ([-0.15, 0.05, -0.08], 0.6, -0.4, 0.3),
        ([0.0, -0.1, 0.12], -1.2, 0.2, -0.9),
    ];
    // A tool swung through yaw, pitch and roll (also close to pointing straight up).
    let mut parents = Vec::new();
    for step in 0..12 {
        let t = step as f32 * 0.37;
        parents.push(ViewModelMount {
            forward: 0.3 + 0.05 * t.sin(),
            right: 0.12,
            up: -0.12 + 0.03 * t.cos(),
            yaw: 0.9 * t.sin(),
            pitch: 1.4 * (t * 0.7).sin(),
            roll: 1.1 * (t * 1.3).cos(),
            player: 0,
        });
    }
    let cameras = [
        camera(0.3, 0.0, 0.0, false),
        camera(-2.1, 0.9, 0.0, false),
        camera(1.2, -1.1, 0.4, false),
        camera(0.7, 0.5, -0.3, true),
        camera(-0.4, -0.2, 0.0, true),
    ];
    for cam in &cameras {
        for parent in &parents {
            let (p_pos, p_axes) = placed(parent, cam);
            for &(offset, yaw, pitch, roll) in &attachments {
                let child = parent.attached(offset, yaw, pitch, roll);
                assert_eq!(child.player, parent.player);
                let (c_pos, c_axes) = placed(&child, cam);
                // Where a rigid attachment must be: the offset and the relative axes carried by
                // the parent mesh's own placed axes.
                let carry =
                    |v: [f32; 3]| [0, 1, 2].map(|k| p_axes[0][k] * v[0] + p_axes[1][k] * v[1] + p_axes[2][k] * v[2]);
                let o = carry(offset);
                let rel = mesh_axes(yaw, manifold_gameplay::MeshTilt::new(pitch, roll), false);
                for k in 0..3 {
                    assert!(
                        (c_pos[k] - (p_pos[k] + o[k])).abs() < 1.0e-4,
                        "position {c_pos:?} vs {p_pos:?} + {o:?} (parent {parent:?}, camera {cam:?})"
                    );
                }
                for i in 0..3 {
                    let want = carry(rel[i]);
                    for k in 0..3 {
                        assert!(
                            (c_axes[i][k] - want[k]).abs() < 2.0e-4,
                            "axis {i}: {:?} vs {want:?} (parent {parent:?}, camera {cam:?})",
                            c_axes[i]
                        );
                    }
                }
            }
        }
    }
}

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    for (id, len) in [("test_tool", 0.5f32), ("test_arm", 0.3)] {
        let mut pb = PartBuilder::new(0);
        pb.add_box([0.0, -0.03, -0.03], [len, 0.03, 0.03], [0.5, 0.4, 0.3, 1.0], 0.6, 0.0);
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
        let mesh = MeshAsset::finish_full(
            id,
            "test",
            "test",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![pb.finish()],
            vec![],
            vec![],
            0.06,
        );
        reg.add_mesh(mesh, false).unwrap();
    }
    reg
}

fn session() -> GameSession {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    GameSession::new(world, registry(), PostProfile::CleanModern)
}

fn actor(id: &str, mesh: &str) -> Actor {
    let def = ActorSpawnDef {
        mesh_asset: Some(mesh.into()),
        tag: Some("pickup".into()),
        ..ActorSpawnDef::new(id, "static_prop", Pose::new(0, 0.5, 0.5, 0.0))
    };
    Actor::from_spawn_def(&def)
}

fn view_model_count(frame: &MeshGpuFrame) -> usize {
    frame.instances.iter().filter(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0).count()
}

#[test]
fn an_arm_follows_the_tool_it_is_attached_to() {
    let mut s = session();
    let mount = ViewModelMount { yaw: 0.2, pitch: 0.1, ..ViewModelMount::default() };
    s.spawn_actor(Actor { view_model: Some(mount), ..actor("axe", "test_tool") });
    let attach = ViewModelAttach { yaw: 2.6, pitch: -0.5, ..ViewModelAttach::new("axe", [0.05, 0.0, -0.02]) };
    let arm = Actor { view_model_parent: Some(attach.clone()), ..actor("arm", "test_arm") };
    assert!(arm.is_view_model() && arm.view_model.is_none());
    // An arm spawned from a def has a body like any actor until the next step removes it.
    let idx = s.spawn_actor_from_def(&ActorSpawnDef {
        mesh_asset: Some("test_arm".into()),
        tag: Some("pickup".into()),
        ..ActorSpawnDef::new("arm", "static_prop", Pose::new(s.world.meta.spawn.cell, 0.8, 0.5, 0.0))
    });
    s.actors[idx].view_model_parent = Some(attach.clone());
    s.step(&PlayerInput::default(), DT);
    assert!(s.actors[idx].body_id.is_none(), "an attached view model has no physics body");
    assert!(!s.actor_is_interactable(&s.actors[idx]), "and cannot be interacted with");
    assert!(s.setup_warnings.iter().all(|w| !w.contains("view-model parent")), "{:?}", s.setup_warnings);

    // Drawn as a second view model, where the composed mount puts it.
    let want = mount.attached(attach.offset, attach.yaw, attach.pitch, attach.roll);
    assert_eq!(s.view_model_mount(&s.actors[idx]), Some(want));
    let (frame, _) = s.build_visual_entities();
    assert_eq!(view_model_count(&frame), 2, "tool and arm");

    // Swing the tool: the arm's mount follows without the game touching the arm.
    let swung = ViewModelMount { pitch: -0.9, roll: 0.4, forward: 0.35, ..mount };
    s.actors[0].view_model = Some(swung);
    assert_eq!(
        s.view_model_mount(&s.actors[idx]),
        Some(swung.attached(attach.offset, attach.yaw, attach.pitch, attach.roll))
    );
    assert_eq!(view_model_count(&s.build_visual_entities().0), 2);

    // Only the holder's view draws them.
    s.add_guest(Pose::new(s.world.meta.spawn.cell, 0.2, 0.2, 0.0)).expect("a guest");
    assert_eq!(view_model_count(&s.build_visual_entities_for_view(0).0), 2);
    assert_eq!(view_model_count(&s.build_visual_entities_for_view(1).0), 0);
    // Handing the tool to the guest hands the arm over with it.
    s.actors[0].view_model = Some(ViewModelMount { player: 1, ..swung });
    assert_eq!(view_model_count(&s.build_visual_entities_for_view(0).0), 0);
    assert_eq!(view_model_count(&s.build_visual_entities_for_view(1).0), 2);
    // Removing the guest removes what it held, the arm included.
    assert!(s.remove_guest(1).is_some());
    assert!(s.actors.is_empty(), "{:?}", s.actors.iter().map(|a| &a.id).collect::<Vec<_>>());
}

#[test]
fn an_arm_without_a_usable_parent_is_not_drawn_and_is_reported_once() {
    let mut s = session();
    s.spawn_actor(Actor { view_model: Some(ViewModelMount::default()), ..actor("axe", "test_tool") });
    s.spawn_actor(Actor {
        view_model_parent: Some(ViewModelAttach::new("axe", [0.1, 0.0, 0.0])),
        ..actor("arm", "test_arm")
    });
    // One level deep: a mesh attached to the attached arm is not followed.
    s.spawn_actor(Actor {
        view_model_parent: Some(ViewModelAttach::new("arm", [0.1, 0.0, 0.0])),
        ..actor("glove", "test_arm")
    });
    s.spawn_actor(Actor {
        view_model_parent: Some(ViewModelAttach::new("nobody", [0.0; 3])),
        ..actor("lost", "test_arm")
    });
    s.step(&PlayerInput::default(), DT);
    assert_eq!(view_model_count(&s.build_visual_entities().0), 2, "the tool and its arm");
    let warned = |s: &GameSession, what: &str| s.setup_warnings.iter().filter(|w| w.contains(what)).count();
    assert_eq!(warned(&s, "actor 'glove': view-model parent 'arm' is itself attached"), 1, "{:?}", s.setup_warnings);
    assert_eq!(warned(&s, "actor 'lost': view-model parent 'nobody' is not in the session"), 1);
    assert_eq!(warned(&s, "actor 'arm'"), 0);

    // The tool breaks: its arm is no longer drawn, and that is reported once, not every step.
    s.actors[0].alive = false;
    for _ in 0..3 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(s.view_model_mount(&s.actors[1]), None);
    assert_eq!(view_model_count(&s.build_visual_entities().0), 0);
    assert_eq!(warned(&s, "actor 'arm': view-model parent 'axe' is not alive"), 1, "{:?}", s.setup_warnings);
    // None of them ever shows up as world geometry either.
    assert!(s.build_visual_entities().0.instances.is_empty());
}

#[test]
fn a_live_parent_wins_over_a_dead_one_with_the_same_id() {
    // A tool that broke and was respawned under its old id: the dead copy stays in the list
    // ahead of the live one. The arm follows the live tool and nothing is reported.
    let mut s = session();
    let mount = ViewModelMount { yaw: 0.3, ..ViewModelMount::default() };
    s.spawn_actor(Actor { view_model: Some(mount), alive: false, ..actor("axe", "test_tool") });
    let live = ViewModelMount { pitch: -0.4, ..mount };
    s.spawn_actor(Actor { view_model: Some(live), ..actor("axe", "test_tool") });
    let attach = ViewModelAttach::new("axe", [0.1, 0.0, -0.02]);
    s.spawn_actor(Actor { view_model_parent: Some(attach.clone()), ..actor("arm", "test_arm") });
    for _ in 0..2 {
        s.step(&PlayerInput::default(), DT);
    }
    let arm = s.actors.iter().find(|a| a.id == "arm").expect("the arm");
    assert_eq!(s.view_model_mount(arm), Some(live.attached(attach.offset, 0.0, 0.0, 0.0)));
    assert_eq!(view_model_count(&s.build_visual_entities().0), 2, "the live tool and its arm");
    assert!(s.setup_warnings.iter().all(|w| !w.contains("view-model parent")), "{:?}", s.setup_warnings);
}
