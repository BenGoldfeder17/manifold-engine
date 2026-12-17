//! Issue #85: a session with thousands of static colliders (a forest of trunks) spent
//! milliseconds per frame in the body solver and in per-actor body lookups. This is the
//! measurement for it, not a pass/fail test:
//! `cargo test --release -p manifold-gameplay --test issues issue_85_static_body_step_time -- --ignored --nocapture`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorPhysicsDef, ActorSpawnDef, GeometryMode, LevelMeta, Pose};
use manifold_gameplay::{GameSession, PlayerInput};
use manifold_physics::{ColliderShape, RigidBody};

const SIDE: u32 = 52;
const TRUNKS: u32 = 2571;

fn session() -> GameSession {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(SIDE, SIDE, 0.0, 6.0, mat::GRASS_TURF, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(p.at(SIDE - 1, SIDE - 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn per_frame_us(s: &mut GameSession) -> f64 {
    let input = PlayerInput::default();
    for _ in 0..10 {
        s.step(&input, 1.0 / 60.0);
    }
    let frames = 100;
    let t = std::time::Instant::now();
    for _ in 0..frames {
        std::hint::black_box(s.step(&input, 1.0 / 60.0));
    }
    t.elapsed().as_secs_f64() * 1e6 / frames as f64
}

#[test]
#[ignore = "timing measurement; run by hand in release"]
fn measure_session_step_with_a_forest_of_static_bodies() {
    let mut empty = session();
    println!("no bodies: {:.1} us per GameSession::step", per_frame_us(&mut empty));

    let mut plain = session();
    for k in 0..TRUNKS {
        let shape = ColliderShape::Cylinder { radius: 0.12, height: 1.6 };
        plain.physics.add_body(RigidBody::static_hitbox(0, None, Pose::new(k, 0.5, 0.5, 0.0), 0.0, shape));
    }
    println!("{TRUNKS} static bodies: {:.1} us per GameSession::step", per_frame_us(&mut plain));

    let mut owned = session();
    for k in 0..TRUNKS {
        let mut def = ActorSpawnDef::new(format!("trunk{k}"), "prop", Pose::new(k, 0.5, 0.5, 0.0));
        def.physics =
            ActorPhysicsDef { radius: 0.12, height: 1.6, pushable: Some(false), ..ActorPhysicsDef::default() };
        owned.spawn_actor_from_def(&def);
    }
    let with_body = owned.actors.iter().filter(|a| a.body_id.is_some()).count();
    assert_eq!(with_body, TRUNKS as usize, "every actor got a collider");
    assert!(owned.physics.bodies.iter().all(|b| b.inv_mass() == 0.0));
    println!("{TRUNKS} actors with static bodies: {:.1} us per GameSession::step", per_frame_us(&mut owned));
}
