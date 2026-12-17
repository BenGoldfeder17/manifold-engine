//! `GameSession::find_path` and the NPC body test must agree about low bodies that stop NPCs.
//! `PhysicsWorld::separate_npc_from_blockers` stops an NPC at every `blocks_npcs` body that is
//! not wholly below its feet or above its head, but `find_path` only counted bodies reaching
//! above step height, so it routed an agent straight through a 0.16-tall NPC barricade that the
//! agent, moved against the NPC blockers, could then never pass.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{STEP_MAX, mat};
use manifold_core::view::PostProfile;
use manifold_core::world::{GeometryMode, LevelMeta, Pose};
use manifold_core::{Body, NavOptions};
use manifold_gameplay::GameSession;
use manifold_physics::{BodyId, ColliderShape, RigidBody};

const AGENT: Body = Body { radius: 0.18, height: 0.9 };

/// A corridor one cell wide and eight long, with a session over it.
fn corridor() -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let hall = b.euclidean_room(8, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(hall.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), hall)
}

/// A barricade across the whole corridor in cell (4, 0): 0.2 thick, `height` tall, its foot at
/// `z`.
fn barricade(s: &mut GameSession, hall: &Patch, z: f32, height: f32, blocks_player: bool, blocks_npcs: bool) -> BodyId {
    let shape = ColliderShape::Box { half_extents: [0.1, 0.5, height / 2.0] };
    let mut body = RigidBody::static_hitbox(0, None, Pose::new(hall.at(4, 0), 0.5, 0.5, 0.0), z, shape);
    body.blocks_player = blocks_player;
    body.blocks_npcs = blocks_npcs;
    s.physics.add_body(body)
}

/// Which body stops an NPC of the agent's size standing 0.02 into the barricade's west face.
fn npc_stopped_by(s: &GameSession, hall: &Patch) -> Option<BodyId> {
    let at = Pose::new(hall.at(4, 0), 0.5 - 0.1 - AGENT.radius + 0.02, 0.5, 0.0);
    s.physics.separate_npc_from_bodies(&s.world, at, 0.0, AGENT.radius, AGENT.height, AGENT, None).blocked_by
}

#[test]
fn a_low_npc_only_barricade_blocks_the_path_as_it_blocks_npcs() {
    let (mut s, hall) = corridor();
    let (from, to) = (Pose::new(hall.at(1, 0), 0.5, 0.5, 0.0), Pose::new(hall.at(7, 0), 0.5, 0.5, 0.0));
    let partial = NavOptions::default().with_partial(true);
    let open = s.find_path(from, to, AGENT, &NavOptions::default(), None).expect("an empty corridor");
    assert!(!open.partial && (open.length - 6.0).abs() < 1e-3, "{}", open.length);

    // Lower than a step, stopping NPCs only.
    const { assert!(0.16 < STEP_MAX) };
    let wall = barricade(&mut s, &hall, 0.0, 0.16, false, true);
    assert_eq!(npc_stopped_by(&s, &hall), Some(wall), "the NPC test stops at the low barricade");
    assert_eq!(s.find_path(from, to, AGENT, &NavOptions::default(), None), None, "no way past it");
    let short = s.find_path(from, to, AGENT, &partial, None).expect("a partial path");
    assert!(short.partial, "{short:?}");
    // The partial path ends in front of the barricade, not beyond it.
    let end = short.points.last().unwrap();
    assert!(end.cell != hall.at(5, 0) && end.cell != hall.at(6, 0) && end.cell != hall.at(7, 0), "{end:?}");
    // The agent's own body is still left out by `ignore_actor`.
    s.physics.body_mut(wall).unwrap().actor_id = Some("barricade".into());
    let as_itself = s.find_path(from, to, AGENT, &NavOptions::default(), Some("barricade")).unwrap();
    assert!(!as_itself.partial && (as_itself.length - 6.0).abs() < 1e-3);
    s.physics.remove_body(wall);

    // A tall one is gone round in the same way (here: there is no way round).
    let tall = barricade(&mut s, &hall, 0.0, 0.8, false, true);
    assert_eq!(npc_stopped_by(&s, &hall), Some(tall));
    assert!(s.find_path(from, to, AGENT, &partial, None).unwrap().partial);
    s.physics.remove_body(tall);

    // A low body that stops only the player is stepped over, as before: the agent walks like
    // the player, and NPCs walk through it.
    let step = barricade(&mut s, &hall, 0.0, 0.16, true, false);
    assert_eq!(npc_stopped_by(&s, &hall), None);
    let over = s.find_path(from, to, AGENT, &NavOptions::default(), None).expect("over the low body");
    assert!(!over.partial && (over.length - 6.0).abs() < 1e-3, "{}", over.length);
    // Stopping NPCs as well, the same body blocks the path.
    s.physics.body_mut(step).unwrap().blocks_npcs = true;
    assert_eq!(npc_stopped_by(&s, &hall), Some(step));
    assert_eq!(s.find_path(from, to, AGENT, &NavOptions::default(), None), None);
    s.physics.remove_body(step);

    // An NPC body overhead (above the agent's head) stops neither the NPC nor the path.
    let beam = barricade(&mut s, &hall, 1.0, 0.2, false, true);
    assert_eq!(npc_stopped_by(&s, &hall), None);
    let under = s.find_path(from, to, AGENT, &NavOptions::default(), None).expect("under the beam");
    assert!(!under.partial && (under.length - 6.0).abs() < 1e-3);
    s.physics.remove_body(beam);
}
