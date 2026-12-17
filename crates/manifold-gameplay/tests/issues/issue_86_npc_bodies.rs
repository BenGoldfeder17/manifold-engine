//! NPCs are stopped by physics bodies that ask for it (`RigidBody::blocks_npcs`,
//! `[actors.physics] blocks_npcs = true`) and report the body in their way
//! (`GameEvent::NpcBlocked`, `NpcEntity::blocked_by`), so a game can make them break through
//! walls the player built. Without the flag NPCs walk through bodies as before.

use manifold_assets::AssetRegistry;
use manifold_core::LevelBlueprint;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose,
};
use manifold_gameplay::session_audio::game_event_sound_name;
use manifold_gameplay::{BodyId, GameEvent, GameSession, NPC_BLOCKED_EVENT_SECS, PlayerInput};
use manifold_physics::{ColliderShape, RigidBody};

const DT: f32 = 1.0 / 60.0;
/// Corridor length in cells.
const W: u32 = 7;

fn chaser(id: &str, pose: Pose, tuning: NpcTuning) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition: NpcDisposition::Hostile,
        behavior: NpcBehavior::ChaseHostile,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 300.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 12.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning,
    }
}

fn melee() -> NpcTuning {
    NpcTuning { chase_cells: 30, melee_damage: 5.0, ..NpcTuning::default() }
}

/// A 7x1 corridor: the player at its west end, the hostile chasers `npcs` (cell column each)
/// east of the middle.
fn corridor(npcs: &[(&str, u32, NpcTuning)]) -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(W, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let npcs = npcs
        .iter()
        .map(|(id, col, tuning)| chaser(id, Pose::new(r.at(*col, 0), 0.5, 0.5, 3.1), tuning.clone()))
        .collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), npcs, ..LevelMeta::default() });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.health = 10_000.0;
    s.player.max_health = 10_000.0;
    (s, r)
}

/// A wall across the corridor in column 3: 0.3 thick (x 3.35..3.65), `height` high.
fn wall_body(r: &Patch, height: f32) -> RigidBody {
    let shape = ColliderShape::Box { half_extents: [0.15, 0.5, height * 0.5] };
    RigidBody::static_hitbox(0, None, Pose::new(r.at(3, 0), 0.5, 0.5, 0.0), 0.0, shape)
}

fn add_wall(s: &mut GameSession, r: &Patch, blocks_npcs: bool) -> BodyId {
    let mut b = wall_body(r, 1.2);
    b.blocks_npcs = blocks_npcs;
    s.physics.add_body(b)
}

/// Absolute x of a pose in the corridor.
fn x_of(r: &Patch, p: Pose) -> f32 {
    (p.cell - r.at(0, 0)) as f32 + p.x
}

fn run(s: &mut GameSession, frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step(&PlayerInput::default(), DT).events);
    }
    all
}

fn blocked(events: &[GameEvent]) -> Vec<&GameEvent> {
    events.iter().filter(|e| matches!(e, GameEvent::NpcBlocked { .. })).collect()
}

#[test]
fn a_wall_that_blocks_npcs_stops_a_chaser_and_is_reported() {
    let (mut s, r) = corridor(&[("brute", 5, melee())]);
    let wall = add_wall(&mut s, &r, true);
    let stop = 3.65 + s.npcs[0].hitbox_radius;

    let mut events = Vec::new();
    for _ in 0..600 {
        events.extend(s.step(&PlayerInput::default(), DT).events);
        let x = x_of(&r, s.npcs[0].pose);
        assert!(x >= stop - 1e-3, "the brute never gets into or past the wall: x {x}");
    }
    assert!((x_of(&r, s.npcs[0].pose) - stop).abs() < 0.02, "it stands against the wall");
    assert_eq!(s.player.health, 10_000.0, "the player behind the wall is not reached");
    assert_eq!(s.npcs[0].blocked_by, Some(wall));
    assert!(s.npcs[0].blocked_secs > 5.0, "pressed against it for seconds: {}", s.npcs[0].blocked_secs);

    // The events name the NPC and the body, and repeat while it stays blocked.
    let ev = blocked(&events);
    for e in &ev {
        let GameEvent::NpcBlocked { npc_id, body_id, actor_id, cell, pos } = e else { unreachable!() };
        assert_eq!((npc_id.as_str(), *body_id, actor_id), ("brute", wall, &None));
        assert_eq!(*cell, r.at(3, 0));
        assert!((pos[0] - (stop - 3.0)).abs() < 0.03, "where the NPC stands: {pos:?}");
    }
    // About 1.3 s to reach the wall, then one event every half second for the rest of 10 s.
    let expected = (10.0 - 1.4) / NPC_BLOCKED_EVENT_SECS;
    assert!((ev.len() as f32 - expected).abs() <= 2.0, "{} events, about {expected} expected", ev.len());
    assert_eq!(
        game_event_sound_name(ev[0]),
        Some(("npc_blocked", Some("brute".to_string()))),
        "the event can be given a sound"
    );
}

#[test]
fn by_default_bodies_do_not_stop_npcs() {
    let (mut s, r) = corridor(&[("brute", 5, melee())]);
    add_wall(&mut s, &r, false);
    let events = run(&mut s, 600);
    assert!(blocked(&events).is_empty());
    assert_eq!(s.npcs[0].blocked_by, None);
    assert!(x_of(&r, s.npcs[0].pose) < 1.5, "the brute walked through the body, as it always did");
    assert!(s.player.health < 10_000.0, "and reached the player");
}

#[test]
fn breaking_the_wall_lets_the_npc_through() {
    let (mut s, r) = corridor(&[("brute", 5, melee())]);
    let wall = add_wall(&mut s, &r, true);
    run(&mut s, 240);
    assert_eq!(s.npcs[0].blocked_by, Some(wall));

    // The game counts the hits and breaks the wall.
    s.physics.remove_body(wall);
    let events = run(&mut s, 360);
    assert!(blocked(&events).is_empty(), "nothing is in the way any more");
    assert_eq!(s.npcs[0].blocked_by, None);
    assert_eq!(s.npcs[0].blocked_secs, 0.0);
    assert!(s.player.health < 10_000.0, "the brute got through to the player");

    // Switching the flag off does the same as removing the body.
    let (mut s, r) = corridor(&[("brute", 5, melee())]);
    let wall = add_wall(&mut s, &r, true);
    run(&mut s, 240);
    assert!(s.physics.set_body_blocks_npcs(wall, false));
    run(&mut s, 360);
    assert!(s.player.health < 10_000.0);
}

#[test]
fn npc_hitboxes_do_not_block_npcs_unless_asked_to() {
    // Two chasers in a row: the rear one walks through the front one's hitbox, as before.
    let (mut s, r) = corridor(&[("front", 4, NpcTuning { melee_damage: 0.0, ..melee() }), ("rear", 6, melee())]);
    s.npcs[0].move_speed = 0.2;
    let events = run(&mut s, 600);
    assert!(blocked(&events).is_empty());
    assert!(x_of(&r, s.npcs[1].pose) < x_of(&r, s.npcs[0].pose), "the rear chaser passed the slow one");

    // With the flag on the slow one's hitbox, the rear chaser queues behind it; the slow one is
    // never blocked by its own hitbox.
    let (mut s, r) = corridor(&[("front", 4, NpcTuning { melee_damage: 0.0, ..melee() }), ("rear", 6, melee())]);
    s.npcs[0].move_speed = 0.2;
    let front_body = s.npcs[0].body_id.expect("the NPC has a hitbox");
    assert!(s.physics.set_body_blocks_npcs(front_body, true));
    let events = run(&mut s, 600);
    assert!(x_of(&r, s.npcs[1].pose) > x_of(&r, s.npcs[0].pose) + 0.3, "the rear chaser stays behind");
    assert!(x_of(&r, s.npcs[0].pose) < 3.0, "the front one walks on freely");
    let ev = blocked(&events);
    assert!(!ev.is_empty());
    for e in ev {
        let GameEvent::NpcBlocked { npc_id, body_id, actor_id, .. } = e else { unreachable!() };
        assert_eq!((npc_id.as_str(), *body_id), ("rear", front_body));
        assert_eq!(actor_id.as_deref(), Some("npc:front"), "an NPC's hitbox is named after it");
    }
}

#[test]
fn a_hovering_npc_flies_over_a_low_wall_and_a_walker_does_not() {
    let hover = NpcTuning { hover: 0.9, ..melee() };
    let (mut s, r) = corridor(&[("drone", 5, hover)]);
    let mut low = wall_body(&r, 0.5);
    low.blocks_npcs = true;
    s.physics.add_body(low.clone());
    let events = run(&mut s, 600);
    assert!(blocked(&events).is_empty(), "the drone's feet are above the wall's top");
    assert!(x_of(&r, s.npcs[0].pose) < 1.5);

    let (mut s, r) = corridor(&[("brute", 5, melee())]);
    let id = s.physics.add_body(low);
    run(&mut s, 600);
    assert_eq!(s.npcs[0].blocked_by, Some(id), "a walking NPC does not step over it");
    assert!(x_of(&r, s.npcs[0].pose) > 3.65);
}

const GATE_LEVEL: &str = r#"
name = "gate"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 7
depth = 1
[[actors]]
id = "gate"
archetype = "static_prop"
room = "a"
x = 3.5
y = 0.5
[actors.physics]
half_extents = [0.15, 0.5, 0.6]
blocks_npcs = true
[[npcs]]
id = "brute"
name = "Brute"
room = "a"
x = 5.5
y = 0.5
mesh_asset = "npc_guard"
disposition = "hostile"
behavior = "chase_hostile"
"#;

#[test]
fn a_blueprint_actor_can_block_npcs() {
    let bp = LevelBlueprint::from_toml_str(GATE_LEVEL).expect("the blueprint parses");
    let world = bp.compile().expect("the blueprint compiles");
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let gate = s.actors.iter().find(|a| a.id == "gate").and_then(|a| a.body_id).expect("the gate has a body");
    assert!(s.physics.body(gate).unwrap().blocks_npcs);

    let events = run(&mut s, 600);
    let ev = blocked(&events);
    assert!(!ev.is_empty(), "the brute walked into the gate");
    let GameEvent::NpcBlocked { npc_id, body_id, actor_id, .. } = ev[0] else { unreachable!() };
    assert_eq!((npc_id.as_str(), *body_id, actor_id.as_deref()), ("brute", gate, Some("gate")));
    assert_eq!(s.npcs[0].blocked_by, Some(gate));
    assert_eq!(s.player.health, s.player.max_health, "the gate held");

    // The key is written back only when set, and an unset key means bodies do not block.
    let text = toml::to_string(&ActorPhysicsDef::default()).expect("serialises");
    assert!(!text.contains("blocks_npcs"), "{text}");
    let set = ActorPhysicsDef { blocks_npcs: Some(true), ..ActorPhysicsDef::default() };
    let text = toml::to_string(&set).expect("serialises");
    assert!(text.contains("blocks_npcs = true"), "{text}");
    assert_eq!(toml::from_str::<ActorPhysicsDef>(&text).expect("parses back"), set);
    let off = GATE_LEVEL.replace("blocks_npcs = true\n", "");
    let world = LevelBlueprint::from_toml_str(&off).unwrap().compile().unwrap();
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert!(blocked(&run(&mut s, 600)).is_empty());
    assert!(s.player.health < s.player.max_health, "without the key the brute walks through the gate");
}
