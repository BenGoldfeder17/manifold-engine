//! An actor that becomes a view model loses its body before anything can hit it: a projectile
//! arriving on the step the game sets `view_model` does not hit it.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorPhysicsDef, ActorSpawnDef, LevelMeta, Pose, World};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput, ViewModelMount};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, Projectile};

fn world_with(actors: Vec<ActorSpawnDef>) -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { actors, ..LevelMeta::default() })
}

fn assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.04, 0.0], [0.6, 0.04, 0.08], [0.3, 0.3, 0.3, 1.0], 0.4, 0.0);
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

/// A destructible pickup lying in cell 4 with a bolt about to hit it.
fn pickup_about_to_be_shot() -> (GameSession, usize) {
    let def = ActorSpawnDef {
        id: "pickup".into(),
        archetype: "prop".into(),
        pose: Pose::new(4, 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some("test_gun".into()),
        audio_asset: None,
        tag: Some("pickup".into()),
        physics: ActorPhysicsDef { health: 5.0, destructible: true, ..ActorPhysicsDef::default() },
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    };
    let mut s = GameSession::new(world_with(vec![def]), assets(), PostProfile::CleanModern);
    let i = s.actors.iter().position(|a| a.id == "pickup").unwrap();
    let body = s.physics.body(s.actors[i].body_id.expect("the pickup has a body")).unwrap();
    let (bx, by, bz) = (body.pose.x, body.pose.y, body.z);
    s.physics.spawn_projectile(Projectile {
        id: 0,
        owner_id: "turret".into(),
        pose: Pose::new(4, bx - 0.2, by, 0.0),
        z: bz + 0.03,
        vel: [8.0, 0.0, 0.0],
        radius: 0.05,
        gravity_scale: 0.0,
        damage: 100.0,
        bounces_left: 0,
        restitution: 0.2,
        explosion_radius: 0.0,
        explosion_force: 0.0,
        explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
        explosion_splash_damage: manifold_physics::DEFAULT_SPLASH_DAMAGE,
        lifetime: 3.0,
        color: [1.0, 0.2, 0.1],
        tag: "test_bolt".into(),
    });
    (s, i)
}

fn run(s: &mut GameSession, steps: usize) -> Vec<GameEvent> {
    let mut ev = Vec::new();
    for _ in 0..steps {
        ev.extend(s.step(&PlayerInput::default(), 1.0 / 60.0).events);
    }
    ev
}

#[test]
fn an_actor_turned_into_a_view_model_is_not_shot_on_that_step() {
    // Control: left on the floor, the pickup is destroyed by the bolt within a few steps.
    let (mut s, i) = pickup_about_to_be_shot();
    let ev = run(&mut s, 4);
    assert!(
        ev.contains(&GameEvent::ActorDestroyed { actor_id: "pickup".into() }),
        "control: the bolt must hit, events {ev:?}"
    );
    assert!(!s.actors[i].alive);

    // Picked up (made a view model) right before the step the bolt arrives in: never hit.
    let (mut s, i) = pickup_about_to_be_shot();
    s.actors[i].view_model = Some(ViewModelMount::default());
    let ev = run(&mut s, 4);
    assert!(!ev.iter().any(|e| matches!(e, GameEvent::ActorDestroyed { .. })), "a held view model was shot: {ev:?}");
    assert!(s.actors[i].alive && s.actors[i].health == 5.0, "health {}", s.actors[i].health);
    assert!(s.actors[i].body_id.is_none());
    assert!(!s.physics.bodies.iter().any(|b| b.actor_id.as_deref() == Some("pickup")));
}
