//! Fixes from the independent review of local multiplayer (issue 23): conversations of down
//! players, checkpoints with down players, rule actions for the player who triggered them,
//! per-player cooldowns and hit markers, index remapping when a guest leaves, and down players
//! in triggers, pushes and blasts. Single-player behaviour is covered by the weapon trace test
//! and the playtests; these tests need guests.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, DialogueNodeDef, LevelMeta, NpcBehavior, NpcDisposition,
    NpcRole, NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// Open `w x h` room (cells `0..w*h`, row by row), player 0 spawning in cell `(0, 0)` facing east.
fn open_room(w: u32, h: u32, meta: LevelMeta) -> (World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(0, 0), 0.5, 0.5, 0.0);
    let world = b.finish(LevelMeta { spawn, ..meta });
    (world, r)
}

fn npc_def(id: &str, pose: Pose, dialogue: Vec<DialogueNodeDef>) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition: NpcDisposition::Friendly,
        behavior: NpcBehavior::Idle,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 300.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 12.0,
        waypoints: Vec::new(),
        greeting: "Hello.".into(),
        dialogue,
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning::default(),
    }
}

fn actor_def(id: &str, pose: Pose, tag: Option<&str>) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some("cargo_crate".into()),
        audio_asset: None,
        tag: tag.map(Into::into),
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
    }
}

/// Put player `i` at `pose` with its feet on the floor, at rest.
fn place(s: &mut GameSession, i: usize, pose: Pose) {
    let z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    let p = s.player_mut(i);
    p.pose = pose;
    p.phys.z = z;
    p.phys.vel = [0.0; 3];
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn talk() -> PlayerInput {
    PlayerInput {
        interact: true,
        ..PlayerInput::default()
    }
}

/// Put player `i` down (0 HP, one step).
fn knock_down(s: &mut GameSession, i: usize) {
    s.player_mut(i).health = 0.0;
    let inputs = vec![idle(); s.player_count()];
    let ev = s.step_players(&inputs, DT).events;
    assert!(ev.contains(&GameEvent::PlayerDown { player: i }), "{ev:?}");
}

/// A 4 x 3 room: a friendly NPC in cell 0, a medkit pickup in cell 11 (the far corner), player 0
/// next to the medkit and the guest (player 1) next to the NPC.
fn npc_and_medkit() -> GameSession {
    let (world, r) = open_room(4, 3, LevelMeta {
        npcs: vec![npc_def("guide", Pose::new(0, 0.5, 0.5, 0.0), Vec::new())],
        actors: vec![actor_def("medkit", Pose::new(11, 0.6, 0.5, 0.0), Some("pickup"))],
        ..LevelMeta::default()
    });
    assert_eq!(r.at(3, 2), 11);
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.2, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(0, 0), 0.9, 0.5, 0.0)).unwrap();
    s.step_players(&[idle(), idle()], DT);
    s.step_players(&[idle(), talk()], DT);
    assert_eq!(s.dialogue_player, 1);
    assert!(s.has_open_dialogue());
    s
}

// ---- Finding 1: conversations and interaction -------------------------------------------------

#[test]
fn a_guest_going_down_closes_its_conversation_and_player_0_can_interact_again() {
    let mut s = npc_and_medkit();
    knock_down(&mut s, 1);
    assert!(!s.has_open_dialogue(), "the down guest's conversation is closed");
    s.step_players(&[talk(), idle()], DT);
    assert!(s.collected_items.contains("medkit"), "player 0 picks up the medkit");
}

#[test]
fn while_a_guest_talks_player_0_still_picks_things_up_but_does_not_take_over_the_conversation() {
    let mut s = npc_and_medkit();
    s.step_players(&[talk(), idle()], DT);
    assert!(s.collected_items.contains("medkit"), "player 0's interact reaches the pickup");
    assert!(s.has_open_dialogue(), "and leaves the guest's conversation open");
    assert_eq!(s.dialogue_player, 1);

    // Player 0 next to the NPC: its press does not start a conversation of its own while the
    // guest is talking.
    place(&mut s, 0, Pose::new(1, 0.2, 0.5, std::f32::consts::PI));
    let out = s.step_players(&[talk(), idle()], DT);
    assert!(!out.events.iter().any(|e| matches!(e, GameEvent::NpcTalked { .. })), "{:?}", out.events);
    assert_eq!(s.dialogue_player, 1, "the conversation stays the guest's");
}
