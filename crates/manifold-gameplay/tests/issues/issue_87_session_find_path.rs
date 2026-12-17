//! Issue #87: `GameSession::find_path` paths a game's own agent through the session's world and
//! round its physics bodies (actor colliders, crates, bodies the game added).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{BODY_H, BODY_R, mat};
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorPhysicsDef, ActorSpawnDef, EdgeKind, GeometryMode, LevelMeta, Pose};
use manifold_core::{Body, NavOptions};
use manifold_gameplay::GameSession;
use manifold_physics::{ColliderShape, RigidBody};

const AGENT: Body = Body { radius: BODY_R, height: BODY_H };

#[test]
fn a_session_path_goes_through_the_door_and_round_actors_and_bodies() {
    // Two 3x3 rooms joined by a door in the middle of their shared wall.
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let bp = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.link(a.at(2, 1), 0, bp.at(0, 1), 2, EdgeKind::Door);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let (from, to) = (Pose::new(a.at(0, 1), 0.5, 0.5, 0.0), Pose::new(bp.at(2, 1), 0.5, 0.5, 0.0));

    // Nothing in the way: straight through the door, along the middle row.
    let clear = s.find_path(from, to, AGENT, &NavOptions::default(), None).expect("a path through the door");
    assert!(!clear.partial && (clear.length - 5.0).abs() < 1e-3, "{}", clear.length);

    // An actor with a static collider in front of the door, and a body the game added beyond it.
    let mut guard = ActorSpawnDef::new("guard", "prop", Pose::new(a.at(1, 1), 0.5, 0.5, 0.0));
    guard.physics = ActorPhysicsDef { radius: 0.3, height: 1.2, pushable: Some(false), ..ActorPhysicsDef::default() };
    let guard_at = s.spawn_actor_from_def(&guard);
    assert!(s.actors[guard_at].body_id.is_some());
    let crate_shape = ColliderShape::Box { half_extents: [0.25, 0.25, 0.4] };
    s.physics.add_body(RigidBody::static_hitbox(0, None, Pose::new(bp.at(1, 1), 0.5, 0.5, 0.3), 0.0, crate_shape));

    let round = s.find_path(from, to, AGENT, &NavOptions::default(), None).expect("a path round both");
    assert!(!round.partial && round.length > clear.length + 0.1, "{} vs {}", round.length, clear.length);
    assert_eq!(round.points.first().map(|p| (p.cell, p.pos)), Some((from.cell, [0.5, 0.5])));
    assert_eq!(round.points.last().map(|p| (p.cell, p.pos)), Some((to.cell, [0.5, 0.5])));
    // No waypoint is inside the guard's or the crate's reach.
    for pt in &round.points {
        for (cell, r) in [(a.at(1, 1), 0.3), (bp.at(1, 1), 0.25)] {
            let d = (pt.pos[0] - 0.5).hypot(pt.pos[1] - 0.5);
            assert!(pt.cell != cell || d >= r + BODY_R - 1e-3, "waypoint {pt:?} is inside a body");
        }
    }
    // Ignoring the guard's own body (as the guard itself would) leaves only the crate.
    let as_guard = s.find_path(from, to, AGENT, &NavOptions::default(), Some("guard")).unwrap();
    assert!(as_guard.length < round.length - 1e-3 && as_guard.length > clear.length);
    // A pickup-like body (`blocks_player = false`) is walked through.
    for b in &mut s.physics.bodies {
        b.blocks_player = false;
    }
    let through = s.find_path(from, to, AGENT, &NavOptions::default(), None).unwrap();
    assert!((through.length - clear.length).abs() < 1e-3);
    // A body that stops only NPCs (`blocks_npcs`) is still gone round: here the crate alone.
    let crate_id = s.physics.bodies.iter().find(|b| b.actor_id.is_none()).map(|b| b.id).unwrap();
    assert!(s.physics.set_body_blocks_npcs(crate_id, true));
    let npc_wall = s.find_path(from, to, AGENT, &NavOptions::default(), None).unwrap();
    assert!((npc_wall.length - as_guard.length).abs() < 1e-3, "{} vs {}", npc_wall.length, as_guard.length);
    assert!(s.physics.set_body_blocks_npcs(crate_id, false));
    // The same query twice gives the same path, and bad input gives none.
    assert_eq!(s.find_path(from, to, AGENT, &NavOptions::default(), None).unwrap(), through);
    assert!(s.find_path(Pose::new(9999, 0.5, 0.5, 0.0), to, AGENT, &NavOptions::default(), None).is_none());
    assert!(s.find_path(Pose::new(from.cell, f32::NAN, 0.5, 0.0), to, AGENT, &NavOptions::default(), None).is_none());
}
