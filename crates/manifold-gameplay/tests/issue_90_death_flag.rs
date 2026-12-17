//! `GameSession::death_ends_game = false` leaves death to the game: the status stays `Playing`,
//! the player goes down once (`PlayerDown`, then `PlayerCaught`), nothing attacks it while it is
//! down, and `revive_player` is the respawn. The default keeps Game Over.

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{
    CellId, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_gameplay::{GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, PlayerInput};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// Open `w x h` room, the player spawning in cell `(0, 0)` facing east.
fn open_room(w: u32, h: u32, meta: LevelMeta) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(0, 0), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..meta }), r)
}

fn chaser(id: &str, pose: Pose) -> NpcSpawnDef {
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
        tuning: NpcTuning { chase_cells: 30, melee_damage: 40.0, attack_interval: 0.2, ..NpcTuning::default() },
    }
}

fn bolt(owner: &str, cell: CellId, z: f32, damage: f32) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        z,
        vel: [-6.0, 0.0, 0.0],
        radius: 0.05,
        gravity_scale: 0.0,
        damage,
        bounces_left: 0,
        restitution: 0.2,
        explosion_radius: 0.0,
        explosion_force: 0.0,
        explosion_damage: DEFAULT_EXPLOSION_DAMAGE,
        explosion_splash_damage: DEFAULT_SPLASH_DAMAGE,
        lifetime: 3.0,
        color: [1.0, 0.2, 0.1],
        tag: "test_bolt".into(),
    }
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn forward() -> PlayerInput {
    PlayerInput { move_forward: 1.0, ..PlayerInput::default() }
}

/// Run `frames` frames; every event.
fn run(s: &mut GameSession, inputs: &[PlayerInput], frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step_players(inputs, DT).events);
    }
    all
}

/// The death events (`PlayerDown`, `PlayerCaught`) among `events`, in order.
fn deaths(events: &[GameEvent]) -> Vec<GameEvent> {
    events
        .iter()
        .filter(|e| matches!(e, GameEvent::PlayerDown { .. } | GameEvent::PlayerCaught { .. }))
        .cloned()
        .collect()
}

fn caught(by: &str) -> GameEvent {
    GameEvent::PlayerCaught { by_actor_id: by.into() }
}

#[test]
fn by_default_death_is_still_game_over() {
    let (world, _) = open_room(3, 3, LevelMeta::default());
    let mut s = session(world);
    assert!(s.death_ends_game, "the default keeps today's behaviour");
    s.player.health = 0.0;
    let out = s.step(&idle(), DT);
    assert_eq!(out.events, vec![caught("environment")]);
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(!s.player.down);
}

#[test]
fn with_the_flag_off_the_player_goes_down_once_and_the_game_keeps_playing() {
    let (world, _) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    s.death_ends_game = false;
    s.player.health = 0.0;
    let ev = run(&mut s, &[idle()], 1);
    assert_eq!(ev, vec![GameEvent::PlayerDown { player: 0 }, caught("environment")]);
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.hud.status, GameStatus::Playing, "no Game Over panel");
    assert_eq!(s.post.snow, 0.0, "no Game Over static");
    assert!(s.player.down && s.is_player_down(0));

    // Nothing more is reported, and the world keeps running.
    let t0 = s.elapsed_secs;
    assert_eq!(deaths(&run(&mut s, &[idle()], 60)), vec![]);
    assert!(s.elapsed_secs > t0 + 0.9, "the session still simulates");
    assert_eq!(s.status, GameStatus::Playing);

    // A down player gets no input.
    let before = s.player.pose;
    run(&mut s, &[forward()], 20);
    assert_eq!(s.player.pose, before);

    // The game's respawn: revive, and the player moves again.
    assert!(s.revive_player(0, 50.0));
    assert_eq!(s.player.health, 50.0);
    assert!(!s.player.down);
    run(&mut s, &[forward()], 20);
    assert_ne!(s.player.pose, before);

    // A second death is reported again, once.
    s.player.health = 0.0;
    assert_eq!(deaths(&run(&mut s, &[idle()], 30)), vec![GameEvent::PlayerDown { player: 0 }, caught("environment")]);
    assert_eq!(s.status, GameStatus::Playing);
}

#[test]
fn a_melee_kill_leaves_the_game_playing_and_the_npc_lets_go_of_the_body() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(7, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let npc = chaser("brute", Pose::new(r.at(3, 0), 0.5, 0.5, 0.0));
    let world =
        b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), npcs: vec![npc], ..LevelMeta::default() });
    let mut s = session(world);
    s.death_ends_game = false;

    let ev = run(&mut s, &[idle()], 600);
    assert_eq!(deaths(&ev), vec![GameEvent::PlayerDown { player: 0 }, caught("brute")]);
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.player.health, 0.0);

    // While the player is down the brute neither hits nor follows it.
    let npc_at = s.npcs[0].pose;
    assert_eq!(deaths(&run(&mut s, &[idle()], 120)), vec![]);
    assert_eq!(s.npcs[0].pose.cell, npc_at.cell);
    assert!((s.npcs[0].pose.x - npc_at.x).abs() < 1e-4, "the brute stands still");
    assert_eq!(s.player.health, 0.0);

    // Revived at the far end, the player is hunted again.
    assert!(s.revive_player(0, 100.0));
    s.player.pose = Pose::new(r.at(6, 0), 0.5, 0.5, 0.0);
    let ev = run(&mut s, &[idle()], 900);
    assert_eq!(deaths(&ev), vec![GameEvent::PlayerDown { player: 0 }, caught("brute")]);
    assert_eq!(s.status, GameStatus::Playing);
}

#[test]
fn a_shot_kill_leaves_the_game_playing_and_later_shots_pass_the_body() {
    let (world, r) = open_room(6, 1, LevelMeta::default());
    let mut s = session(world);
    s.death_ends_game = false;
    s.player.health = 10.0;
    let z = s.player.phys.z + 0.6;
    s.physics.spawn_projectile(bolt("npc:sniper", r.at(4, 0), z, 15.0));
    let ev = run(&mut s, &[idle()], 90);
    assert_eq!(deaths(&ev), vec![GameEvent::PlayerDown { player: 0 }, caught("npc:sniper")]);
    assert_eq!(s.status, GameStatus::Playing);

    s.physics.spawn_projectile(bolt("npc:sniper", r.at(4, 0), z, 15.0));
    assert_eq!(deaths(&run(&mut s, &[idle()], 90)), vec![], "a down player is not hit");
    assert_eq!(s.player.health, 0.0);
}

const ISLAND: &str = r#"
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

[void]
rooms = ["abyss"]
"#;

fn island_blueprint() -> LevelBlueprint {
    LevelBlueprint::from_toml_str(ISLAND).expect("island blueprint")
}

#[test]
fn a_fall_into_the_void_is_reported_once_and_keeps_playing() {
    let mut s = session(island_blueprint().compile().unwrap());
    s.death_ends_game = false;
    let ev = run(&mut s, &[forward()], (10.0 / DT) as usize);
    assert_eq!(deaths(&ev), vec![GameEvent::PlayerDown { player: 0 }, caught("void")]);
    assert_eq!(s.status, GameStatus::Playing);
    assert!(s.player.down);

    // The game puts the player back on the island.
    let spawn = s.world.meta.spawn;
    s.player.pose = spawn;
    s.player.phys.z = s.world.cell(spawn.cell).floor.at(spawn.x, spawn.y);
    s.player.phys.vel = [0.0; 3];
    assert!(s.revive_player(0, 100.0));
    assert_eq!(deaths(&run(&mut s, &[idle()], 60)), vec![]);
    assert!(!s.player.down);
}

#[test]
fn with_guests_everybody_down_still_keeps_playing() {
    let (world, r) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    s.death_ends_game = false;
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    s.player_mut(1).health = 0.0;
    assert_eq!(run(&mut s, &[idle(), idle()], 1), vec![GameEvent::PlayerDown { player: 1 }]);
    s.player_mut(0).health = 0.0;
    assert_eq!(run(&mut s, &[idle(), idle()], 3), vec![GameEvent::PlayerDown { player: 0 }, caught("environment")]);
    assert_eq!(s.status, GameStatus::Playing);

    // Removing the last standing guest does not end the game either.
    let (world, r) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    s.death_ends_game = false;
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    s.player_mut(0).health = 0.0;
    run(&mut s, &[idle(), idle()], 1);
    assert!(s.remove_guest(1).is_some());
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.hud.status, GameStatus::Playing);
}

fn island_manager() -> LevelManager {
    let desc = LevelDescriptor {
        id: "island".into(),
        title: "Island".into(),
        description: String::new(),
        geometry_mode: Default::default(),
        music_track: None,
        ambience_track: None,
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(island_blueprint())),
    };
    let mut mgr = LevelManager::from_descriptors("Test", AssetRegistry::builtin_starter(), vec![desc], None, false)
        .expect("manager");
    mgr.respawn_delay_secs = 0.0;
    mgr
}

/// Walk off the island for `secs` seconds, feeding the manager; whether `PlayerCaught` was seen.
fn walk_off(mgr: &mut LevelManager, secs: f32) -> bool {
    let mut caught = false;
    for _ in 0..(secs / DT) as usize {
        let out = mgr.session_mut().step(&forward(), DT);
        caught |= out.events.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. }));
        mgr.process_events(&out.events, DT);
    }
    caught
}

#[test]
fn a_level_manager_respawns_only_while_death_ends_the_game() {
    // Flag off: the manager leaves the death to the game.
    let mut mgr = island_manager();
    mgr.session_mut().death_ends_game = false;
    assert!(walk_off(&mut mgr, 12.0), "the player fell");
    assert_eq!(mgr.session().status, GameStatus::Playing);
    assert!(mgr.session().player.down, "no checkpoint restore behind the game's back");
    assert_eq!(mgr.progress.respawns, 0);

    // Default: the checkpoint is restored as before.
    let mut mgr = island_manager();
    assert!(walk_off(&mut mgr, 12.0));
    assert_eq!(mgr.session().status, GameStatus::Playing);
    assert!(!mgr.session().player.down);
    assert!(mgr.progress.respawns >= 1);
}
