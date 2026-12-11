//! Local multiplayer (issue 23): guests share the session's physics, weapons and rules; threats
//! go for the nearest standing player; damage reaches every player; the game is over only when
//! every player is down; checkpoints carry guests; each view gets its own entities and HUD.

use manifold_assets::{AssetRegistry, INST_FLAG_VIEWMODEL};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, MAX_PLAYERS, PostProfile, sprite_kind};
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, CellId, EdgeKind, LevelMeta, NpcBehavior, NpcDisposition,
    NpcRole, NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_gameplay::{
    Actor, GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, PlayerInput,
    ViewModelMount, ViewVisibility,
};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};
use manifold_ui::UiSettingsSnapshot;

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> manifold_core::builder::Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// Open `w x h` room, player 0 spawning in cell `(0, 0)` facing east.
fn open_room(w: u32, h: u32, meta: LevelMeta) -> (World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, w, h);
    let spawn = Pose::new(r.at(0, 0), 0.5, 0.5, 0.0);
    let world = b.finish(LevelMeta { spawn, ..meta });
    (world, r)
}

fn npc_def(id: &str, pose: Pose, behavior: NpcBehavior, disposition: NpcDisposition) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition,
        behavior,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 300.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 12.0,
        waypoints: Vec::new(),
        greeting: "Hello.".into(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning {
            chase_cells: 30,
            melee_damage: 5.0,
            ..NpcTuning::default()
        },
    }
}

fn crate_actor(id: &str, pose: Pose) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some("cargo_crate".into()),
        audio_asset: None,
        tag: None,
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

fn bolt(owner: &str, cell: CellId, x: f32, y: f32, z: f32, vel: [f32; 3]) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, x, y, 0.0),
        z,
        vel,
        radius: 0.05,
        gravity_scale: 0.0,
        damage: 15.0,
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

fn forward() -> PlayerInput {
    PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    }
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

/// Run `frames` frames with the same inputs; return every event.
fn run(s: &mut GameSession, inputs: &[PlayerInput], frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step_players(inputs, DT).events);
    }
    all
}

/// Put player `i` at `pose` with its feet on the floor.
fn place(s: &mut GameSession, i: usize, pose: Pose) {
    let z = s.world.cell(pose.cell).floor.at(pose.x, pose.y);
    let p = s.player_mut(i);
    p.pose = pose;
    p.phys.z = z;
    p.phys.vel = [0.0; 3];
}

/// Absolute x of a pose in a room `w` cells wide (cells are 1 apart; any row).
fn room_x(r: &manifold_core::builder::Patch, w: u32, p: Pose) -> f32 {
    let col = (p.cell - r.at(0, 0)) % w;
    col as f32 + p.x
}

#[test]
fn guests_are_added_up_to_the_player_limit_and_removed_again() {
    let (world, r) = open_room(4, 4, LevelMeta::default());
    let mut s = session(world);
    assert_eq!(s.player_count(), 1);
    for want in 1..MAX_PLAYERS {
        let spawn = s.default_guest_spawn(want);
        assert_eq!(s.add_guest(spawn), Ok(want));
    }
    assert_eq!(s.player_count(), MAX_PLAYERS);
    assert!(s.add_guest(Pose::new(r.at(1, 1), 0.5, 0.5, 0.0)).is_err(), "no fifth player");
    assert!(s.remove_guest(0).is_none(), "player 0 stays");
    assert!(s.remove_guest(2).is_some());
    assert_eq!(s.player_count(), MAX_PLAYERS - 1);
    assert!(s.add_guest(Pose::new(999, 0.5, 0.5, 0.0)).is_err(), "unknown cell");
    // Guests stand next to player 0, not inside it, and have their own loadout.
    let p0 = s.player(0).pose;
    let g = s.player(1);
    assert!((g.pose.x - p0.x).abs() + (g.pose.y - p0.y).abs() > 0.2 || g.pose.cell != p0.cell);
    assert_eq!(g.weapons.len(), 1);
    assert_eq!(g.health, g.max_health);
}

#[test]
fn two_players_move_independently_with_their_own_inputs() {
    let (world, r) = open_room(6, 3, LevelMeta::default());
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    let start0 = s.player(0).pose;
    let start1 = s.player(1).pose;

    // Only player 0 has input: the guest stands still.
    run(&mut s, &[forward()], 30);
    assert!(room_x(&r, 6, s.player(0).pose) > room_x(&r, 6, start0) + 0.5);
    assert_eq!(s.player(1).pose, start1, "a player without input stands");

    // Player 1 alone, walking and jumping: player 0 stays put this time.
    run(&mut s, &[idle()], 30); // let player 0 come to rest
    let p0 = s.player(0).pose;
    let walk_and_jump = PlayerInput {
        move_forward: 1.0,
        jump: true,
        ..PlayerInput::default()
    };
    let mut ev = run(&mut s, &[idle(), walk_and_jump], 1);
    ev.extend(run(&mut s, &[idle(), forward()], 40));
    let p0_now = s.player(0).pose;
    assert!(p0_now.cell == p0.cell && (p0_now.x - p0.x).abs() < 1e-3, "{p0_now:?} vs {p0:?}");
    assert!(room_x(&r, 6, s.player(1).pose) > room_x(&r, 6, start1) + 0.5);
    assert!(ev.contains(&GameEvent::PlayerJumped), "the guest's jump is reported");

    // Events carry the player that caused them.
    let out = s.step_players(&[idle(), PlayerInput { fire: true, ..idle() }], DT);
    let fired: Vec<Option<usize>> = out
        .events
        .iter()
        .zip(&out.event_players)
        .filter(|(e, _)| matches!(e, GameEvent::PlayerFired))
        .map(|(_, p)| *p)
        .collect();
    assert_eq!(fired, vec![Some(1)]);
    assert_eq!(out.event_players.len(), out.events.len());
    // The guest's bolt is owned by the guest and uses the guest's own magazine.
    assert!(s.physics.projectiles.iter().any(|p| p.owner_id == "player:1"));
    assert_eq!(s.player(1).ammo + 1, s.player(1).max_ammo);
    assert_eq!(s.player(0).ammo, s.player(0).max_ammo);
}

/// A 7x1 corridor with a hostile chaser in the middle cell and both players at the ends.
fn corridor_with_chaser() -> (GameSession, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 7, 1);
    let npc = npc_def(
        "brute",
        Pose::new(r.at(3, 0), 0.5, 0.5, 0.0),
        NpcBehavior::ChaseHostile,
        NpcDisposition::Hostile,
    );
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![npc],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(5, 0), 0.5, 0.5, 0.0)).unwrap();
    s.player_mut(0).health = 10_000.0;
    s.player_mut(1).health = 10_000.0;
    (s, r)
}

#[test]
fn a_hostile_npc_goes_for_the_nearer_player_and_switches_when_the_other_comes_closer() {
    let (mut s, r) = corridor_with_chaser();
    let npc_x = |s: &GameSession| room_x(&r, 7, s.npcs[0].pose);
    let x0 = npc_x(&s);
    run(&mut s, &[idle(), idle()], 120);
    assert!(npc_x(&s) > x0 + 1.0, "goes east to the guest (2 cells) before player 0 (3)");
    run(&mut s, &[idle(), idle()], 240);
    assert!(s.player(1).health < 10_000.0, "the guest is attacked");
    assert_eq!(s.player(0).health, 10_000.0, "player 0 is left alone");

    // Player 0 steps right next to the brute, the guest walks off to the far end.
    let npc_pose = s.npcs[0].pose;
    let west = Pose::new(npc_pose.cell, (npc_pose.x - 0.45).max(0.05), 0.5, 0.0);
    place(&mut s, 0, west);
    place(&mut s, 1, Pose::new(r.at(6, 0), 0.9, 0.5, 0.0));
    let hp0 = s.player(0).health;
    let hp1 = s.player(1).health;
    run(&mut s, &[idle(), idle()], 240);
    assert!(s.player(0).health < hp0, "now player 0 is the nearer one");
    assert_eq!(s.player(1).health, hp1);
}

#[test]
fn a_down_player_is_not_targeted() {
    let (mut s, r) = corridor_with_chaser();
    let x0 = room_x(&r, 7, s.npcs[0].pose);
    s.player_mut(1).health = 0.0;
    let ev = run(&mut s, &[idle(), idle()], 1);
    assert!(ev.contains(&GameEvent::PlayerDown { player: 1 }));
    assert!(s.is_player_down(1));
    run(&mut s, &[idle(), idle()], 120);
    assert!(room_x(&r, 7, s.npcs[0].pose) < x0 - 1.0, "goes west to the standing player");
}

#[test]
fn an_enemy_shot_hits_player_1_not_player_0_and_players_do_not_shoot_each_other() {
    let (world, r) = open_room(6, 3, LevelMeta::default());
    let mut s = session(world);
    // Player 0 north of the line of fire, the guest on it.
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(3, 0), 0.5, 0.5, 0.0)).unwrap();
    let z = s.player(1).phys.z + 0.6;
    s.physics
        .spawn_projectile(bolt("npc:sniper", r.at(0, 0), 0.5, 0.5, z, [6.0, 0.0, 0.0]));
    run(&mut s, &[idle(), idle()], 90);
    assert_eq!(s.player(1).health, s.player(1).max_health - 15.0);
    assert_eq!(s.player(0).health, s.player(0).max_health);

    // A guest's bolt flies through player 0.
    place(&mut s, 0, Pose::new(r.at(3, 0), 0.5, 0.5, 0.0));
    place(&mut s, 1, Pose::new(r.at(0, 2), 0.5, 0.5, 0.0));
    s.physics
        .spawn_projectile(bolt("player:1", r.at(0, 0), 0.5, 0.5, z, [6.0, 0.0, 0.0]));
    run(&mut s, &[idle(), idle()], 90);
    assert_eq!(s.player(0).health, s.player(0).max_health, "no friendly fire");

    // The aiming helper aims at the requested player.
    let shooter = Pose::new(r.at(5, 1), 0.5, 0.5, 0.0);
    let shot = s
        .aim_at_player_index(1, shooter, 0.6, &Default::default())
        .expect("clear line to player 1");
    assert!(shot.vel[0] < 0.0 && shot.vel[1] > 0.0, "aims west-north at the guest");
    assert!(s.aim_at_player_index(7, shooter, 0.6, &Default::default()).is_none());
}

#[test]
fn an_explosion_hurts_both_players_by_distance() {
    let (world, r) = open_room(5, 3, LevelMeta::default());
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(2, 1), 0.2, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(2, 1), 0.95, 0.5, 0.0)).unwrap();
    let c = r.at(2, 1);
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::new());
    s.trigger_explosion(c, [0.0, 0.5, 0.45], 2.0, 10.0, 40.0, &mut ev, &mut dirty, &mut snd);
    let lost0 = s.player(0).max_health - s.player(0).health;
    let lost1 = s.player(1).max_health - s.player(1).health;
    assert!(lost0 > 0.0 && lost1 > 0.0, "both in range: {lost0} {lost1}");
    assert!(lost0 > lost1 + 1.0, "the nearer player loses more: {lost0} vs {lost1}");
    assert!(s.player(1).phys.vel[0] > 0.0, "the guest is blown away from the blast");
}

#[test]
fn one_player_down_is_not_game_over_both_down_is() {
    let (world, r) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    s.player_mut(1).health = 0.0;
    let ev = run(&mut s, &[idle(), idle()], 1);
    assert_eq!(ev, vec![GameEvent::PlayerDown { player: 1 }]);
    assert_eq!(s.status, GameStatus::Playing);

    // A down player gets no input; its camera stays.
    let before = s.player(1).pose;
    run(&mut s, &[idle(), forward()], 20);
    assert_eq!(s.player(1).pose, before);
    let _ = s.view_camera(1);

    // Revived, it moves again.
    assert!(s.revive_player(1, 50.0));
    assert!(!s.revive_player(1, 50.0), "not down any more");
    assert_eq!(s.player(1).health, 50.0);
    run(&mut s, &[idle(), forward()], 20);
    assert_ne!(s.player(1).pose, before);

    // Both down: Game Over, reported once.
    s.player_mut(1).health = 0.0;
    s.player_mut(0).health = 0.0;
    let ev = run(&mut s, &[idle(), idle()], 3);
    assert_eq!(
        ev,
        vec![
            GameEvent::PlayerDown { player: 0 },
            GameEvent::PlayerDown { player: 1 },
            GameEvent::PlayerCaught {
                by_actor_id: "environment".into()
            },
        ]
    );
    assert_eq!(s.status, GameStatus::GameOver);
}

#[test]
fn a_single_player_session_never_reports_player_down() {
    let (world, _) = open_room(3, 3, LevelMeta::default());
    let mut s = session(world);
    s.player.health = 0.0;
    let out = s.step(&idle(), DT);
    assert_eq!(
        out.events,
        vec![GameEvent::PlayerCaught {
            by_actor_id: "environment".into()
        }]
    );
    assert!(!s.player.down);
}

#[test]
fn guests_survive_a_checkpoint_round_trip() {
    let (world, r) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    let saved_pose = Pose::new(r.at(2, 2), 0.3, 0.7, 1.0);
    s.add_guest(saved_pose).unwrap();
    s.player_mut(1).health = 61.0;
    let state = s.capture_state();
    assert_eq!(state.guest_count(), 1);

    place(&mut s, 1, Pose::new(r.at(0, 0), 0.5, 0.5, 0.0));
    s.player_mut(1).health = 0.0;
    run(&mut s, &[idle(), idle()], 2);
    assert!(s.is_player_down(1));
    s.restore_state(&state);
    assert_eq!(s.player_count(), 2);
    assert_eq!(s.player(1).pose, saved_pose);
    assert_eq!(s.player(1).health, 61.0);
    assert!(!s.is_player_down(1));

    // A guest who joined after the snapshot comes back standing next to player 0.
    s.add_guest(Pose::new(r.at(3, 2), 0.5, 0.5, 0.0)).unwrap();
    s.restore_state(&state);
    assert_eq!(s.player_count(), 3);
    assert_eq!(s.player(2).health, s.player(2).max_health);
}

#[test]
fn a_guest_crossing_a_mirrored_portal_keeps_its_own_mirror_state() {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 2, 1);
    let c = room(&mut b, 2, 1);
    // a's east edge glued mirrored to c's west edge.
    b.link_ex(a.at(1, 0), 0, c.at(0, 0), 2, EdgeKind::Open, true, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a.at(0, 0), 0.5, 0.3, 0.0),
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.add_guest(Pose::new(a.at(0, 0), 0.5, 0.7, 0.0)).unwrap();
    let mut mirrored_by = Vec::new();
    for _ in 0..120 {
        let out = s.step_players(&[idle(), forward()], DT);
        for (e, p) in out.events.iter().zip(&out.event_players) {
            if matches!(e, GameEvent::PortalMirrored { .. }) {
                mirrored_by.push(*p);
            }
        }
    }
    let g = s.player(1);
    assert!(g.pose.cell == c.at(0, 0) || g.pose.cell == c.at(1, 0), "crossed");
    assert!(g.pose.mirror, "the guest is mirrored");
    assert!(!s.player(0).pose.mirror, "player 0 is not");
    assert!(s.view_camera(1).mirror && !s.view_camera(0).mirror);
    assert_eq!(mirrored_by, vec![Some(1)]);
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
fn void_kills_a_guest_and_the_last_player_ends_the_game() {
    let mut s = session(island_blueprint().compile().unwrap());
    let spawn = s.default_guest_spawn(1);
    s.add_guest(spawn).unwrap();
    let mut ev = Vec::new();
    for _ in 0..(8.0 / DT) as usize {
        ev.extend(s.step_players(&[idle(), forward()], DT).events);
    }
    assert!(ev.contains(&GameEvent::PlayerDown { player: 1 }));
    assert_eq!(s.status, GameStatus::Playing, "player 0 is still on the island");
    assert!(!ev.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. })));

    let mut ev = Vec::new();
    for _ in 0..(8.0 / DT) as usize {
        ev.extend(s.step_players(&[forward(), idle()], DT).events);
        if s.status != GameStatus::Playing {
            break;
        }
    }
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(ev.contains(&GameEvent::PlayerDown { player: 0 }));
    assert!(ev.contains(&GameEvent::PlayerCaught {
        by_actor_id: "void".into()
    }));
}

#[test]
fn the_level_manager_respawn_restores_every_player_and_level_loads_keep_the_guests() {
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
    let mut mgr = LevelManager::from_descriptors(
        "Test",
        AssetRegistry::builtin_starter(),
        vec![desc],
        None,
        false,
    )
    .expect("manager");
    mgr.respawn_delay_secs = 0.0;
    // The guest joins after the level's entry checkpoint was taken.
    let spawn = mgr.session().default_guest_spawn(1);
    mgr.session_mut().add_guest(spawn).unwrap();
    let mut caught = false;
    for _ in 0..(10.0 / DT) as usize {
        let out = mgr.session_mut().step_players(&[forward(), forward()], DT);
        caught |= out.events.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. }));
        mgr.process_events(&out.events, DT);
        if caught && mgr.session().status == GameStatus::Playing {
            break;
        }
    }
    assert!(caught, "both walked off the island");
    let s = mgr.session();
    assert_eq!(s.status, GameStatus::Playing, "respawned");
    assert_eq!(s.player_count(), 2, "the guest came back");
    for i in 0..2 {
        assert!(!s.is_player_down(i), "player {i} stands again");
        assert!(s.player(i).health > 0.0);
    }

    // Loading a level keeps the local players.
    mgr.load_index(0).unwrap();
    assert_eq!(mgr.session().player_count(), 2);
    mgr.reload_current_level().unwrap();
    assert_eq!(mgr.session().player_count(), 2);
}

#[test]
fn the_conversation_belongs_to_the_player_who_started_it() {
    let (world, r) = open_room(4, 3, LevelMeta {
        npcs: vec![npc_def(
            "guide",
            Pose::new(0, 0.5, 0.5, 0.0),
            NpcBehavior::Idle,
            NpcDisposition::Friendly,
        )],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    // The NPC is in cell (0, 0) (cell 0); player 0 far away, the guest next to it.
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(0, 0), 0.9, 0.5, 0.0)).unwrap();
    s.step_players(&[idle(), idle()], DT);
    assert!(s.nearby_prompt.is_none(), "player 0 is far from the NPC");
    assert!(s.guest_prompts[0].is_some(), "the guest gets the talk prompt");
    let ui1 = s.build_ui_context_for_player(1, Vec::new(), UiSettingsSnapshot::default(), None);
    assert!(ui1.nearby_prompt.is_some());

    let talk = PlayerInput {
        interact: true,
        ..PlayerInput::default()
    };
    let out = s.step_players(&[idle(), talk], DT);
    assert!(out.events.contains(&GameEvent::NpcTalked {
        npc_id: "guide".into()
    }));
    assert_eq!(s.dialogue_player, 1);
    assert!(s.has_open_dialogue());
    let ui0 = s.build_ui_context_for_player(0, Vec::new(), UiSettingsSnapshot::default(), None);
    let ui1 = s.build_ui_context_for_player(1, Vec::new(), UiSettingsSnapshot::default(), None);
    assert!(ui0.dialogue_tree.is_none(), "not in player 0's HUD");
    assert!(ui1.dialogue_tree.is_some(), "in the guest's HUD");

    // Player 0's interact press does not close it; the guest's does.
    s.step_players(&[talk, idle()], DT);
    assert!(s.has_open_dialogue());
    s.step_players(&[idle(), talk], DT);
    assert!(!s.has_open_dialogue());
}

#[test]
fn each_view_gets_its_own_bodies_actors_and_hud() {
    let (world, r) = open_room(4, 3, LevelMeta {
        actors: vec![
            crate_actor("everyone", Pose::new(0, 0.5, 0.5, 0.0)),
            crate_actor("only_p2", Pose::new(1, 0.5, 0.5, 0.0)),
            crate_actor("not_p1", Pose::new(2, 0.5, 0.5, 0.0)),
        ],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(1, 2), 0.5, 0.5, 0.0)).unwrap();
    s.actors[1].view_visibility = ViewVisibility::OnlyIn(1);
    s.actors[2].view_visibility = ViewVisibility::HiddenIn(0);

    let (m0, sp0) = s.build_visual_entities_for_view(0);
    let (m1, sp1) = s.build_visual_entities_for_view(1);
    assert_eq!(m0.instances.len(), 1, "view 0: the shared crate only");
    assert_eq!(m1.instances.len(), 3, "view 1: all three");
    assert_eq!(s.build_visual_entities().0.instances.len(), 1, "the old call is view 0");
    for sprites in [&sp0, &sp1] {
        let mut owners: Vec<u8> = sprites
            .iter()
            .filter(|sp| sp.kind == sprite_kind::PLAYER_BODY)
            .map(|sp| sp.owner)
            .collect();
        owners.sort_unstable();
        assert_eq!(owners, vec![0, 1], "one body per player, owned by its index");
    }

    // Each HUD shows its own player.
    s.player_mut(1).health = 37.0;
    s.step_players(&[idle(), idle()], DT);
    let ui0 = s.build_ui_context_for_player(0, Vec::new(), UiSettingsSnapshot::default(), None);
    let ui1 = s.build_ui_context_for_player(1, Vec::new(), UiSettingsSnapshot::default(), None);
    assert_eq!(ui0.health, s.player(0).health);
    assert_eq!(ui1.health, 37.0);
    assert!(ui1.status_line.contains("HP  37"), "{}", ui1.status_line);
    assert_eq!(s.view_camera(1).cell, r.at(1, 2));
}

/// Cell-chart point a mesh instance's local origin maps to (inverting its cell-to-local rows).
fn instance_origin(inst: &manifold_assets::GpuMeshInst) -> [f32; 3] {
    let mut p = [0.0f32; 3];
    for row in [inst.c2l_row0, inst.c2l_row1, inst.c2l_row2] {
        let n2 = row[0] * row[0] + row[1] * row[1] + row[2] * row[2];
        for k in 0..3 {
            p[k] -= row[3] * row[k] / n2;
        }
    }
    p
}

#[test]
fn a_view_model_is_drawn_only_in_its_players_view_and_held_at_that_players_camera() {
    let (world, r) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(3, 2), 0.4, 0.6, 2.0)).unwrap();
    s.player_mut(1).pitch = -0.3;
    for (id, player) in [("gun_p0", 0), ("gun_p1", 1)] {
        let mut gun = Actor::from_spawn_def(&crate_actor(id, Pose::new(r.at(0, 0), 0.5, 0.5, 0.0)));
        gun.view_model = Some(ViewModelMount { player, ..ViewModelMount::default() });
        s.spawn_actor(gun);
    }
    s.step_players(&[idle(), idle()], DT);

    let view_models = |s: &GameSession, view: usize| -> Vec<manifold_assets::GpuMeshInst> {
        let frame = s.build_visual_entities_for_view(view).0;
        frame.instances.iter().copied().filter(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0).collect()
    };
    for view in 0..2 {
        let vm = view_models(&s, view);
        assert_eq!(vm.len(), 1, "view {view}: only its own player's view model");
        let cam = s.view_camera(view);
        assert_eq!(vm[0].cell, cam.cell, "view {view}: held in its player's camera cell");
        let (want, _, _) = ViewModelMount::default().place(&cam);
        let got = instance_origin(&vm[0]);
        assert!(
            (got[0] - want.x).abs() < 1e-4 && (got[1] - want.y).abs() < 1e-4,
            "view {view}: model at {got:?}, its player's camera puts it at {want:?}"
        );
    }
    assert_ne!(s.view_camera(0).cell, s.view_camera(1).cell, "the two cameras are in different cells");

    // Player 1 leaves: its view model is not drawn anywhere.
    s.remove_guest(1);
    assert_eq!(view_models(&s, 0).len(), 1, "player 0 keeps its own");
    assert_eq!(view_models(&s, 1).len(), 0, "no player 1, no player 1 view model");
}
