//! Actors spawned at runtime get the same physics body as level actors (issue #58).

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::BlueprintActorDef;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, LevelMeta, Pose};
use manifold_gameplay::{Actor, GameEvent, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// An open-sky corridor `w` cells long, the player at the west end of its first cell facing east.
fn corridor(w: u32) -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.3, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    (s, r)
}

/// Position along the corridor, in cells from its west end.
fn along(r: &Patch, w: u32, pose: &Pose) -> f32 {
    let col = (0..w)
        .find(|&c| r.at(c, 0) == pose.cell)
        .expect("pose inside the corridor");
    col as f32 + pose.x
}

fn warnings_about(s: &GameSession, id: &str) -> usize {
    s.setup_warnings
        .iter()
        .filter(|w| w.contains(&format!("actor '{id}'")) && w.contains("without a physics body"))
        .count()
}

/// Walks the player east for 60 frames (1.85 cells); returns the smallest and the last centre distance to
/// the prop placed at `prop_at` (cells along the corridor).
fn walk_towards(s: &mut GameSession, r: &Patch, w: u32, prop_at: f32) -> (f32, f32) {
    let forward = PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    };
    let mut min_d = f32::MAX;
    let mut last = f32::MAX;
    for _ in 0..60 {
        s.step(&forward, DT);
        last = (along(r, w, &s.player.pose) - prop_at).abs();
        min_d = min_d.min(last);
    }
    (min_d, last)
}

#[test]
fn spawned_prop_blocks_the_player() {
    const W: u32 = 4;
    // With a body: the prop, 0.6 cells ahead, stops the player.
    let (mut s, r) = corridor(W);
    let def = ActorSpawnDef::new("rock", "static_prop", Pose::new(r.at(0, 0), 0.9, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    assert_eq!(s.actors[i].id, "rock");
    let (min_d, last) = walk_towards(&mut s, &r, W, 0.9);
    assert!(min_d >= 0.35, "the player passed through the spawned prop: closest {min_d}");
    assert!(
        along(&r, W, &s.player.pose) < 0.9 && last < 0.5,
        "the player stops in front of the prop, not past it: {last}"
    );

    // Without a body (what `spawn_actor` gives): the player walks through it.
    let (mut s, r) = corridor(W);
    s.spawn_actor(Actor::from_spawn_def(&def));
    let (min_d, _) = walk_towards(&mut s, &r, W, 0.9);
    assert!(min_d < 0.2, "the body-less prop should not block: closest {min_d}");
}

#[test]
fn spawned_stalker_has_a_body() {
    let (mut s, r) = corridor(4);
    let def = ActorSpawnDef::new("stalker", "stalker_ai", Pose::new(r.at(3, 0), 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    let body_id = s.actors[i].body_id.expect("a stalker spawned from a def has a body");
    let body = s
        .physics
        .bodies
        .iter()
        .find(|b| b.id == body_id)
        .expect("the body is in the physics world");
    assert_eq!(body.actor_id.as_deref(), Some("stalker"));
    assert_eq!(warnings_about(&s, "stalker"), 0);
}

#[test]
fn spawned_crate_can_be_shot() {
    let (mut s, r) = corridor(4);
    let mut def = ActorSpawnDef::new("crate", "static_prop", Pose::new(r.at(2, 0), 0.5, 0.5, 0.0));
    def.physics.health = 10.0;
    def.physics.destructible = true;
    // A mesh-less collider is 0.65 tall and the default bolt leaves at z 0.76: lift the crate so
    // the bolt's line crosses it (0.2..0.85).
    def.z_offset = 0.2;
    s.spawn_actor_from_def(&def);
    let mut events = s
        .step(
            &PlayerInput {
                fire: true,
                fire_held: true,
                ..PlayerInput::default()
            },
            DT,
        )
        .events;
    for _ in 0..90 {
        events.extend(s.step(&PlayerInput::default(), DT).events);
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, GameEvent::ActorDestroyed { actor_id } if actor_id == "crate")),
        "the spawned crate was not destroyed: {events:?}"
    );
}

#[test]
fn spawn_in_missing_cell_is_reported_not_panicking() {
    let (mut s, _) = corridor(2);
    let def = ActorSpawnDef::new("lost", "stalker_ai", Pose::new(999, 0.5, 0.5, 0.0));
    let i = s.spawn_actor_from_def(&def);
    assert_eq!(s.actors[i].id, "lost");
    assert!(!s.actors[i].alive);
    assert!(s.actors[i].body_id.is_none());
    assert!(
        s.setup_warnings
            .iter()
            .any(|w| w.contains("actor 'lost'") && w.contains("cell 999")),
        "{:?}",
        s.setup_warnings
    );
    s.step(&PlayerInput::default(), DT);
}

#[test]
fn bodyless_stalker_spawn_warns_once() {
    let (mut s, r) = corridor(4);
    let def = ActorSpawnDef::new("ghost", "stalker_ai", Pose::new(r.at(3, 0), 0.5, 0.5, 0.0));
    s.spawn_actor(Actor::from_spawn_def(&def));
    s.spawn_actor(Actor::from_spawn_def(&def));
    assert_eq!(warnings_about(&s, "ghost"), 1, "{:?}", s.setup_warnings);
    // A body-less decoration is a normal use and says nothing.
    let prop = ActorSpawnDef::new("vase", "static_prop", Pose::new(r.at(1, 0), 0.5, 0.5, 0.0));
    s.spawn_actor(Actor::from_spawn_def(&prop));
    assert_eq!(warnings_about(&s, "vase"), 0);
    // So does a turret spawned through the def.
    let turret = ActorSpawnDef::new("gun", "turret", Pose::new(r.at(2, 0), 0.5, 0.5, 0.0));
    s.spawn_actor_from_def(&turret);
    assert_eq!(warnings_about(&s, "gun"), 0);
}

#[test]
fn default_def_round_trips() {
    let pose = Pose::new(3, 0.25, 0.75, 1.0);
    assert_eq!(
        ActorSpawnDef::new("a", "turret", pose),
        ActorSpawnDef {
            id: "a".into(),
            archetype: "turret".into(),
            pose,
            ..ActorSpawnDef::default()
        }
    );
    let d = ActorSpawnDef::default();
    assert_eq!(d.scale, 1.0);
    assert_eq!(d.archetype, "static_prop");
    assert_eq!(d.pose, Pose::new(0, 0.5, 0.5, 0.0));

    let b = BlueprintActorDef::default();
    assert_eq!((b.archetype.as_str(), b.x, b.y, b.scale), ("static_prop", 0.5, 0.5, 1.0));
}
