//! Void rooms and the kill plane (issue 36): a player who walks off a sky island dies through the
//! normal death path and respawns; NPCs, actors and loose bodies that fall are removed.

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::World;
use manifold_gameplay::{
    GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, PlayerInput,
};

const DT: f32 = 1.0 / 60.0;

/// A 3x3 island (floor 0) and a 3x3 abyss east of it (floor -8), open along the whole seam.
fn island_toml(void_table: &str, extra: &str) -> String {
    format!(
        r#"
name = "Sky Island"
[spawn]
room = "island"
x = 1.5
y = 1.5

[[rooms]]
id = "island"
width = 3
depth = 3
floor_z = 0.0
open_sky = true
light_every = 0

[[rooms]]
id = "abyss"
width = 3
depth = 3
floor_z = -8.0
open_sky = true
light_every = 0

[[connections]]
from_room = "island"
from_side = "east"
from_offset = 0
to_room = "abyss"
to_side = "west"
to_offset = 0
length = 3
kind = "open"

{void_table}
{extra}
"#
    )
}

fn blueprint(void_table: &str, extra: &str) -> LevelBlueprint {
    LevelBlueprint::from_toml_str(&island_toml(void_table, extra)).expect("island blueprint")
}

fn world(void_table: &str, extra: &str) -> World {
    blueprint(void_table, extra).compile().expect("island compiles")
}

fn session(w: World) -> GameSession {
    GameSession::new(w, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn walk_east() -> PlayerInput {
    PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    }
}

fn run_until_dead(s: &mut GameSession, input: &PlayerInput, secs: f32) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..(secs / DT) as usize {
        let out = s.step(input, DT);
        all.extend(out.events);
        if s.status != GameStatus::Playing {
            break;
        }
    }
    all
}

const VOID_ROOM: &str = "[void]\nrooms = [\"abyss\"]";

#[test]
fn walking_off_the_island_into_a_void_room_kills_the_player() {
    let mut s = session(world(VOID_ROOM, ""));
    let ev = run_until_dead(&mut s, &walk_east(), 8.0);
    assert_eq!(s.status, GameStatus::GameOver, "must die on the abyss floor");
    assert!(ev.contains(&GameEvent::PlayerCaught {
        by_actor_id: "void".into()
    }));
    assert!(s.player.health <= 0.0 || s.status == GameStatus::GameOver);
}

#[test]
fn without_a_void_room_or_kill_plane_the_same_fall_is_survivable() {
    let mut s = session(world("", ""));
    let ev = run_until_dead(&mut s, &walk_east(), 8.0);
    assert_eq!(s.status, GameStatus::Playing, "control: no void, no death by position");
    assert!(!ev.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. })));
}

#[test]
fn the_kill_plane_kills_before_the_player_reaches_the_floor() {
    let mut s = session(world("[void]\nkill_z = -3.0", ""));
    run_until_dead(&mut s, &walk_east(), 8.0);
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(
        s.player.phys.z > -8.0 + 0.5,
        "died on the plane (z = {}), not on the floor",
        s.player.phys.z
    );
}

#[test]
fn a_player_hugging_the_cliff_down_still_dies() {
    // Walk to the edge, jump and keep pushing into the cliff face while falling.
    let mut s = session(world(VOID_ROOM, ""));
    for _ in 0..(1.2 / DT) as usize {
        s.step(&walk_east(), DT);
    }
    let press = PlayerInput {
        move_forward: -1.0, // back towards the island wall: into the cliff face
        ..PlayerInput::default()
    };
    let mut died = false;
    for _ in 0..(8.0 / DT) as usize {
        s.step(&press, DT);
        if s.status == GameStatus::GameOver {
            died = true;
            break;
        }
    }
    assert!(died, "wall-hugging down the cliff must not save the player");
}

#[test]
fn the_level_manager_respawns_a_player_who_fell() {
    let desc = LevelDescriptor {
        id: "island".into(),
        title: "island".into(),
        description: String::new(),
        geometry_mode: manifold_core::world::GeometryMode::Hybrid,
        music_track: None,
        ambience_track: None,
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(blueprint(VOID_ROOM, ""))),
    };
    let mut mgr = LevelManager::from_descriptors(
        "test",
        AssetRegistry::builtin_starter(),
        vec![desc],
        Some("island"),
        true,
    )
    .expect("level compiles");
    let spawn = mgr.session().player.pose;
    let mut fell = false;
    for _ in 0..(8.0 / DT) as usize {
        let out = mgr.session_mut().step(&walk_east(), DT);
        mgr.process_events(&out.events, DT);
        if mgr.session().status == GameStatus::GameOver {
            fell = true;
            break;
        }
    }
    assert!(fell);
    for _ in 0..40 {
        let out = mgr.session_mut().step(&PlayerInput::default(), 0.1);
        mgr.process_events(&out.events, 0.1);
    }
    assert_eq!(mgr.session().status, GameStatus::Playing, "respawned");
    let p = mgr.session().player.pose;
    assert_eq!((p.cell, p.x, p.y), (spawn.cell, spawn.x, spawn.y), "back at the spawn");
    assert_eq!(mgr.progress.respawns, 1);
}

#[test]
fn an_npc_that_walks_off_the_island_is_removed_with_an_event() {
    let npc = r#"
[[npcs]]
id = "runner"
name = "Runner"
behavior = "flee"
room = "island"
x = 2.6
y = 1.5
mesh_asset = "npc_guard"
sight_range = 8.0
"#;
    // NPCs refuse drops above DROP_MAX, so the void room here is a step down of 0.15: the NPC can
    // walk into it (a bigger drop would be a cliff it never walks off).
    let src = island_toml(VOID_ROOM, npc).replace("floor_z = -8.0", "floor_z = -0.15");
    let w = LevelBlueprint::from_toml_str(&src).unwrap().compile().unwrap();
    let mut s = session(w);
    // The player stands west of the NPC; it flees east, into the void room.
    let mut fell = false;
    for _ in 0..(6.0 / DT) as usize {
        let out = s.step(&PlayerInput::default(), DT);
        if out
            .events
            .contains(&GameEvent::NpcFell { npc_id: "runner".into() })
        {
            fell = true;
            break;
        }
    }
    assert!(fell, "NpcFell for the NPC that walked into the void");
    assert!(!s.npcs[0].alive);
    assert!(s.npcs[0].body_id.is_none());
}

#[test]
fn a_pushed_crate_and_a_loose_body_are_removed_when_they_fall() {
    let crate_actor = r#"
[[actors]]
id = "crate"
archetype = "prop"
room = "island"
x = 2.8
y = 1.5
[actors.physics]
mass = 20.0
"#;
    let mut s = session(world(VOID_ROOM, crate_actor));
    let bid = s.actors[0].body_id.expect("crate has a body");
    s.physics.body_mut(bid).unwrap().vel = [2.5, 0.0, 0.0];
    let loose = {
        let b = s.physics.body(bid).unwrap().clone();
        let mut b = b;
        b.actor_id = None;
        b.vel = [2.5, 0.0, 0.0];
        b
    };
    let loose_id = s.physics.add_body(loose);
    let mut destroyed = false;
    for _ in 0..(8.0 / DT) as usize {
        let out = s.step(&PlayerInput::default(), DT);
        if out
            .events
            .contains(&GameEvent::ActorDestroyed { actor_id: "crate".into() })
        {
            destroyed = true;
        }
    }
    assert!(destroyed, "ActorDestroyed for the crate that fell into the void");
    assert!(!s.actors[0].alive);
    assert!(s.physics.body(bid).is_none());
    assert!(s.physics.body(loose_id).is_none(), "loose body removed too");
}


#[test]
fn standing_on_a_platform_body_inside_a_void_room_is_safe() {
    let mut s = session(world(VOID_ROOM, ""));
    // A static platform in the middle abyss cell (cell 12), feet on the abyss floor, top at z = 0.
    s.physics.add_body(manifold_physics::RigidBody::static_hitbox(
        0,
        Some("platform".into()),
        manifold_core::world::Pose::new(12, 0.5, 0.5, 0.0),
        -8.0,
        manifold_physics::ColliderShape::Cylinder {
            radius: 0.45,
            height: 8.0,
        },
    ));
    // A loose crate resting on the platform must not be removed either.
    let mut crate_body = manifold_physics::RigidBody::dynamic_prop(
        0,
        None,
        manifold_core::world::Pose::new(12, 0.5, 0.5, 0.0),
        0.0,
        manifold_physics::ColliderShape::Box {
            half_extents: [0.1, 0.1, 0.1],
        },
        5.0,
        0.1,
    );
    crate_body.grounded = true;
    let crate_id = s.physics.add_body(crate_body);
    for _ in 0..(2.0 / DT) as usize {
        s.step(&walk_east(), DT);
        assert_eq!(s.status, GameStatus::Playing, "z = {}", s.player.phys.z);
    }
    assert!(s.player.pose.cell != 4 && s.player.phys.z > -1.0, "player is out on the platform");
    assert!(s.physics.body(crate_id).is_some(), "crate on the platform kept");
}
