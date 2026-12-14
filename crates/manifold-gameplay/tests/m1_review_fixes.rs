//! Fixes from the independent review of local multiplayer (issue 23): conversations of down
//! players, checkpoints with down players, rule actions for the player who triggered them,
//! per-player cooldowns and hit markers, index remapping when a guest leaves, and down players
//! in triggers, pushes and blasts. Single-player behaviour is covered by the weapon trace test
//! and the playtests; these tests need guests.

use std::collections::BTreeSet;

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, DialogueChoiceDef, DialogueNodeDef, EventRuleDef, ForceFieldDef, ForceFieldKind,
    LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, RuleAction, RuleCondition,
    TriggerSpawnDef, World,
};
use manifold_gameplay::{
    Actor, GameEvent, GameSession, LevelDescriptor, LevelManager, LevelSource, PlayerInput, ViewModelMount,
    ViewVisibility,
};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};
use manifold_ui::UiSettingsSnapshot;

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
        ..ActorSpawnDef::default()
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
    PlayerInput { interact: true, ..PlayerInput::default() }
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
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            npcs: vec![npc_def("guide", Pose::new(0, 0.5, 0.5, 0.0), Vec::new())],
            actors: vec![actor_def("medkit", Pose::new(11, 0.6, 0.5, 0.0), Some("pickup"))],
            ..LevelMeta::default()
        },
    );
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

// ---- Finding 2: checkpoints with down players ---------------------------------------------------

const HALL: &str = r#"
name = "Hall"
[spawn]
room = "hall"
x = 0.5
y = 0.5

[[rooms]]
id = "hall"
width = 4
depth = 3
floor_z = 0.0
open_sky = true
light_every = 0
"#;

/// A level manager on a 4 x 3 hall with an immediate automatic respawn.
fn hall_manager() -> LevelManager {
    let desc = LevelDescriptor {
        id: "hall".into(),
        title: "Hall".into(),
        description: String::new(),
        geometry_mode: Default::default(),
        music_track: None,
        ambience_track: None,
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(LevelBlueprint::from_toml_str(HALL).expect("hall blueprint"))),
    };
    let mut mgr = LevelManager::from_descriptors("Test", AssetRegistry::builtin_starter(), vec![desc], None, false)
        .expect("manager");
    mgr.respawn_delay_secs = 0.0;
    mgr
}

/// Step the manager's session with `inputs` and hand the events to the manager.
fn tick(mgr: &mut LevelManager, inputs: &[PlayerInput]) -> Vec<GameEvent> {
    let out = mgr.session_mut().step_players(inputs, DT);
    mgr.process_events(&out.events, DT);
    out.events
}

#[test]
fn a_respawn_stands_up_a_guest_who_was_down_when_the_checkpoint_was_saved() {
    let mut mgr = hall_manager();
    let spawn = mgr.session().default_guest_spawn(1);
    mgr.session_mut().add_guest(spawn).unwrap();
    mgr.session_mut().player_mut(1).health = 0.0;
    tick(&mut mgr, &[idle(), idle()]);
    assert!(mgr.session().is_player_down(1));
    mgr.save_checkpoint(); // F5 while the guest is down (the game is still on)

    // Player 0 dies too: Game Over, then the respawn.
    mgr.session_mut().player_mut(0).health = 0.0;
    let ev = tick(&mut mgr, &[idle(), idle()]);
    assert!(ev.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. })), "{ev:?}");
    tick(&mut mgr, &[idle(), idle()]);
    let s = mgr.session();
    assert_eq!(s.status, GameStatus::Playing, "respawned");
    for i in 0..2 {
        assert!(!s.is_player_down(i), "player {i} stands after the respawn");
        assert!(s.player(i).health > 0.0, "player {i} has health");
    }
    assert_eq!(s.player(1).health, s.player(1).max_health, "saved at 0 HP: back at full health");
}

#[test]
fn a_checkpoint_is_not_saved_while_the_game_is_over() {
    let mut mgr = hall_manager();
    let spawn = mgr.session().player.pose;
    // Player 0 walks to the far corner and dies there; F5 on the Game Over screen.
    place(mgr.session_mut(), 0, Pose::new(11, 0.5, 0.5, 0.0));
    mgr.session_mut().player.health = 0.0;
    mgr.session_mut().step(&idle(), DT);
    assert_eq!(mgr.session().status, GameStatus::GameOver);
    mgr.save_checkpoint();
    assert!(mgr.respawn().unwrap());
    let s = mgr.session();
    assert_eq!(s.player.pose.cell, spawn.cell, "respawned at the level start, not where it died");
    assert!(s.player.health > 0.0);
    mgr.session_mut().step(&idle(), DT);
    assert_eq!(mgr.session().status, GameStatus::Playing, "no Game Over loop");
}

#[test]
fn restoring_an_all_down_snapshot_stands_everyone_up_and_the_game_can_end_again() {
    let (world, _) = open_room(4, 3, LevelMeta::default());
    let mut s = session(world);
    let spawn = s.default_guest_spawn(1);
    s.add_guest(spawn).unwrap();
    s.player_mut(1).health = 42.0;
    knock_down(&mut s, 0);
    let one_down = s.capture_state();
    knock_down(&mut s, 1);
    assert_eq!(s.status, GameStatus::GameOver);
    let all_down = s.capture_state();

    s.restore_state(&all_down);
    assert_eq!(s.status, GameStatus::Playing);
    for i in 0..2 {
        assert!(!s.is_player_down(i), "player {i} stands");
        assert_eq!(s.player(i).health, s.player(i).max_health);
    }
    s.restore_state(&one_down);
    assert!(!s.is_player_down(0));
    assert_eq!(s.player(0).health, s.player(0).max_health);
    assert_eq!(s.player(1).health, 42.0, "a positive saved health is kept");

    // Nothing is stuck: both going down ends the game again.
    s.player_mut(0).health = 0.0;
    s.player_mut(1).health = 0.0;
    s.step_players(&[idle(), idle()], DT);
    assert_eq!(s.status, GameStatus::GameOver);
}

#[test]
fn a_single_player_snapshot_taken_at_0_hp_restores_at_full_health() {
    let (world, _) = open_room(3, 3, LevelMeta::default());
    let mut s = session(world);
    s.player.health = 0.0;
    let dead = s.capture_state();
    s.restore_state(&dead);
    assert_eq!(s.player.health, s.player.max_health);
    let out = s.step(&idle(), DT);
    assert!(out.events.is_empty(), "{:?}", out.events);
    assert_eq!(s.status, GameStatus::Playing);
}

// ---- Finding 3: rule actions act on the player who triggered them --------------------------------

fn rule(id: &str, when: RuleCondition, actions: Vec<RuleAction>) -> EventRuleDef {
    EventRuleDef { id: id.into(), once: false, when, require_item: None, actions }
}

#[test]
fn a_shrine_used_by_a_guest_heals_the_guest_and_shows_the_guest_the_text() {
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            actors: vec![actor_def("shrine", Pose::new(0, 0.6, 0.5, 0.0), None)],
            rules: vec![rule(
                "bless",
                RuleCondition::OnActorInteracted { actor_id: "shrine".into() },
                vec![
                    RuleAction::HealPlayer { amount: 40.0 },
                    RuleAction::ShowDialogue { speaker: "Shrine".into(), text: "Rest.".into() },
                ],
            )],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(0, 0), 0.2, 0.5, 0.0)).unwrap();
    s.player_mut(0).health = 30.0;
    s.player_mut(1).health = 30.0;
    let out = s.step_players(&[idle(), talk()], DT);
    assert!(out.events.iter().any(|e| matches!(e, GameEvent::ActorInteracted { .. })), "{:?}", out.events);
    assert_eq!(s.player(1).health, 70.0, "the guest who used the shrine is healed");
    assert_eq!(s.player(0).health, 30.0, "player 0 is not");
    assert_eq!(s.dialogue_player, 1, "the text is shown to the guest");
    assert!(s.active_dialogue.is_some());
}

/// A sage whose only choice heals (a choice action) and costs 5 HP (a rule on that choice).
fn sage_session() -> GameSession {
    let node = DialogueNodeDef {
        id: "hello".into(),
        text: "Seek a blessing?".into(),
        choices: vec![DialogueChoiceDef {
            label: "Bless me".into(),
            next_node: None,
            require_item: None,
            actions: vec![
                RuleAction::HealPlayer { amount: 25.0 },
                RuleAction::ShowDialogue { speaker: "Sage".into(), text: "Go well.".into() },
            ],
        }],
    };
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            npcs: vec![npc_def("sage", Pose::new(0, 0.5, 0.5, 0.0), vec![node])],
            rules: vec![rule(
                "toll",
                RuleCondition::OnDialogueChoice { npc_id: "sage".into(), choice_label: "Bless me".into() },
                vec![RuleAction::DamagePlayer { amount: 5.0 }],
            )],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(3, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(0, 0), 0.9, 0.5, 0.0)).unwrap();
    s.player_mut(0).health = 30.0;
    s.player_mut(1).health = 30.0;
    s.step_players(&[idle(), talk()], DT);
    assert_eq!(s.dialogue_player, 1);
    assert!(s.active_npc_dialogue.is_some());
    s
}

#[test]
fn a_guest_choosing_with_its_interact_key_gets_the_choice_and_the_rule_it_triggers() {
    let mut s = sage_session();
    s.step_players(&[idle(), talk()], DT);
    assert_eq!(s.player(1).health, 50.0, "30 + 25 from the choice - 5 from the rule");
    assert_eq!(s.player(0).health, 30.0);
    assert_eq!(s.dialogue_player, 1);
}

#[test]
fn a_guests_choice_picked_through_the_ui_acts_on_the_guest() {
    let mut s = sage_session();
    let events = s.select_dialogue_choice(0);
    assert!(events.iter().any(|e| matches!(e, GameEvent::NpcDialogueChoice { .. })), "{events:?}");
    assert_eq!(s.player(1).health, 50.0, "30 + 25 from the choice - 5 from the rule");
    assert_eq!(s.player(0).health, 30.0);
    assert_eq!(s.dialogue_player, 1, "the follow-up text goes to the guest");
    let ui1 = s.build_ui_context_for_player(1, Vec::new(), UiSettingsSnapshot::default(), None);
    assert!(ui1.dialogue.is_some(), "and is in the guest's HUD");
}

// ---- Finding 5: per-player throw and jump-pad cooldowns -----------------------------------------

/// Orbs player 0 throws in 60 frames of holding throw, with `guests` idle guests in the session.
fn orbs_thrown_by_player_0(guests: usize) -> usize {
    let (world, _) = open_room(6, 3, LevelMeta::default());
    let mut s = session(world);
    for i in 1..=guests {
        let spawn = s.default_guest_spawn(i);
        s.add_guest(spawn).unwrap();
    }
    let mut inputs = vec![idle(); 1 + guests];
    inputs[0] = PlayerInput { throw_prop: true, ..idle() };
    let mut seen = BTreeSet::new();
    for _ in 0..60 {
        s.step_players(&inputs, DT);
        seen.extend(s.physics.bodies.iter().filter(|b| b.tag == "bouncy_orb").map(|b| b.id));
    }
    seen.len()
}

#[test]
fn a_players_throw_rate_does_not_depend_on_how_many_players_there_are() {
    let one = orbs_thrown_by_player_0(0);
    // A throw every 0.35 s; a throw that finds an orb just ahead kicks it instead of making a
    // new one, so one player alone ends up with 2 orbs in this room.
    assert_eq!(one, 2, "single-player throw rate");
    assert_eq!(orbs_thrown_by_player_0(1), one, "two players");
    assert_eq!(orbs_thrown_by_player_0(3), one, "four players");
}

#[test]
fn two_players_throwing_on_the_same_frame_throw_two_orbs() {
    let (world, _) = open_room(6, 3, LevelMeta::default());
    let mut s = session(world);
    let spawn = s.default_guest_spawn(1);
    s.add_guest(spawn).unwrap();
    let throw = PlayerInput { throw_prop: true, ..idle() };
    s.step_players(&[throw, throw], DT);
    assert_eq!(s.physics.bodies.iter().filter(|b| b.tag == "bouncy_orb").count(), 2);
}

#[test]
fn two_players_on_one_jump_pad_are_both_launched() {
    let (world, _) = open_room(
        3,
        3,
        LevelMeta {
            force_fields: vec![ForceFieldDef {
                id: "pad".into(),
                kind: ForceFieldKind::JumpPad,
                cell: 0,
                pos: [0.5, 0.5, 0.0],
                radius: 0.5,
                height: 0.3,
                strength: 8.0,
                direction: [0.0, 0.0, 1.0],
            }],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    place(&mut s, 0, Pose::new(0, 0.4, 0.5, 0.0));
    s.add_guest(Pose::new(0, 0.6, 0.5, 0.0)).unwrap();
    let out = s.step_players(&[idle(), idle()], DT);
    let launched: Vec<Option<usize>> = out
        .events
        .iter()
        .zip(&out.event_players)
        .filter(|(e, _)| matches!(e, GameEvent::JumpPadLaunched { .. }))
        .map(|(_, p)| *p)
        .collect();
    assert_eq!(launched, vec![Some(0), Some(1)], "{:?}", out.events);
    assert!(s.player(0).phys.vel[2] > 1.0 && s.player(1).phys.vel[2] > 1.0);
}

// ---- Finding 6: removing a guest renumbers what refers to players --------------------------------

#[test]
fn removing_a_guest_renumbers_view_models_visibility_and_followers() {
    let follower = |id: &str, cell| NpcSpawnDef {
        behavior: NpcBehavior::FollowPlayer,
        ..npc_def(id, Pose::new(cell, 0.5, 0.5, 0.0), Vec::new())
    };
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            actors: vec![
                actor_def("only_p2", Pose::new(5, 0.5, 0.5, 0.0), None),
                actor_def("hidden_from_p1", Pose::new(6, 0.5, 0.5, 0.0), None),
                actor_def("hidden_from_p2", Pose::new(7, 0.5, 0.5, 0.0), None),
            ],
            npcs: vec![follower("follows_p1", 8), follower("follows_p2", 9)],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(1, 0), 0.5, 0.5, 0.0)).unwrap();
    s.add_guest(Pose::new(r.at(2, 0), 0.5, 0.5, 0.0)).unwrap();
    s.actors[0].view_visibility = ViewVisibility::OnlyIn(2);
    s.actors[1].view_visibility = ViewVisibility::HiddenIn(1);
    s.actors[2].view_visibility = ViewVisibility::HiddenIn(2);
    s.npcs[0].follow_player = 1;
    s.npcs[1].follow_player = 2;
    for (id, player) in [("gun_p1", 1), ("gun_p2", 2)] {
        let mut gun = Actor::from_spawn_def(&actor_def(id, Pose::new(0, 0.5, 0.5, 0.0), None));
        gun.view_model = Some(ViewModelMount { player, ..ViewModelMount::default() });
        s.spawn_actor(gun);
    }

    s.remove_guest(1);
    let actor = |id: &str| s.actors.iter().find(|a| a.id == id);
    assert!(actor("gun_p1").is_none(), "the leaving player's view model is dropped");
    assert_eq!(actor("gun_p2").unwrap().view_model.unwrap().player, 1, "player 2 is player 1 now");
    assert_eq!(actor("only_p2").unwrap().view_visibility, ViewVisibility::OnlyIn(1));
    assert_eq!(actor("hidden_from_p1").unwrap().view_visibility, ViewVisibility::All);
    assert_eq!(actor("hidden_from_p2").unwrap().view_visibility, ViewVisibility::HiddenIn(1));
    let follows = |id: &str| s.npcs.iter().find(|n| n.id == id).unwrap().follow_player;
    assert_eq!(follows("follows_p1"), 0, "the leaving player's followers follow player 0");
    assert_eq!(follows("follows_p2"), 1);

    // The former player 2 sees its own gun in view 1, nobody sees one in view 0.
    let view_models = |view: usize| {
        s.build_visual_entities_for_view(view)
            .0
            .instances
            .iter()
            .filter(|i| i.meta[2] & manifold_assets::INST_FLAG_VIEWMODEL != 0)
            .count()
    };
    assert_eq!(view_models(0), 0);
    assert_eq!(view_models(1), 1);
}

// ---- Finding 8: hit markers per player; down players in triggers, pushes and blasts -------------

fn bolt(owner: &str, cell: u32, x: f32, y: f32, z: f32, vel: [f32; 3]) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, x, y, 0.0),
        z,
        vel,
        radius: 0.05,
        gravity_scale: 0.0,
        damage: 1.0,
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

/// The largest hit-marker strength each of two players' HUDs shows over `frames` frames.
fn hitmarkers(s: &mut GameSession, frames: usize) -> [f32; 2] {
    let mut best = [0.0f32; 2];
    for _ in 0..frames {
        s.step_players(&[idle(), idle()], DT);
        for (p, b) in best.iter_mut().enumerate() {
            let ui = s.build_ui_context_for_player(p, Vec::new(), UiSettingsSnapshot::default(), None);
            *b = b.max(ui.hitmarker_alpha);
        }
    }
    best
}

#[test]
fn a_guests_hit_flashes_only_the_guests_hit_marker() {
    let (world, r) = open_room(
        6,
        3,
        LevelMeta {
            actors: vec![actor_def("target", Pose::new(r_at(6, 4, 1), 0.5, 0.5, 0.0), None)],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(0, 2), 0.5, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(0, 0), 0.5, 0.5, 0.0)).unwrap();
    s.physics.spawn_projectile(bolt("player:1", r.at(1, 1), 0.5, 0.5, 0.3, [6.0, 0.0, 0.0]));
    let [p0, p1] = hitmarkers(&mut s, 60);
    assert!(p1 > 0.5, "the guest's own hit shows in its HUD ({p1})");
    assert_eq!(p0, 0.0, "not in player 0's");

    s.physics.spawn_projectile(bolt("player", r.at(1, 1), 0.5, 0.5, 0.3, [6.0, 0.0, 0.0]));
    let [p0, p1] = hitmarkers(&mut s, 60);
    assert!(p0 > 0.5, "player 0's hit shows in player 0's HUD ({p0})");
    assert_eq!(p1, 0.0, "not in the guest's");
}

/// Cell index of column `x`, row `y` in a room `w` cells wide made first in its world.
fn r_at(w: u32, x: u32, y: u32) -> u32 {
    y * w + x
}

#[test]
fn a_down_player_does_not_count_inside_a_trigger() {
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            triggers: vec![TriggerSpawnDef {
                id: "plate".into(),
                cell: r_at(4, 2, 1),
                pos: [0.5, 0.5],
                radius: 0.4,
                once: false,
                event_tag: String::new(),
            }],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    knock_down(&mut s, 1);
    place(&mut s, 1, Pose::new(r.at(2, 1), 0.5, 0.5, 0.0));
    let ev = s.step_players(&[idle(), idle()], DT).events;
    assert!(!ev.iter().any(|e| matches!(e, GameEvent::TriggerEntered { .. })), "{ev:?}");
    // A standing player on the plate does count.
    place(&mut s, 0, Pose::new(r.at(2, 1), 0.45, 0.5, 0.0));
    let ev = s.step_players(&[idle(), idle()], DT).events;
    assert!(ev.iter().any(|e| matches!(e, GameEvent::TriggerEntered { .. })), "{ev:?}");
}

#[test]
fn a_down_player_does_not_push_props() {
    let (world, r) = open_room(
        4,
        3,
        LevelMeta {
            actors: vec![actor_def("crate", Pose::new(r_at(4, 2, 1), 0.5, 0.5, 0.0), None)],
            ..LevelMeta::default()
        },
    );
    let mut s = session(world);
    s.add_guest(Pose::new(r.at(0, 2), 0.5, 0.5, 0.0)).unwrap();
    knock_down(&mut s, 1);
    for _ in 0..30 {
        s.step_players(&[idle(), idle()], DT); // let the crate settle
    }
    let body = s.actors[0].body_id.expect("the crate has a body");
    let before = s.physics.body(body).unwrap().pose;
    // The down guest ends up overlapping the crate.
    place(&mut s, 1, Pose::new(r.at(2, 1), 0.3, 0.5, 0.0));
    s.step_players(&[idle(), idle()], DT);
    let after = s.physics.body(body).unwrap().pose;
    assert!(
        (after.x - before.x).abs() < 1e-3 && (after.y - before.y).abs() < 1e-3,
        "the crate stays put: {before:?} -> {after:?}"
    );
}

#[test]
fn a_blast_spares_a_down_player_0_as_it_spares_down_guests() {
    let (world, r) = open_room(5, 3, LevelMeta::default());
    let mut s = session(world);
    place(&mut s, 0, Pose::new(r.at(2, 1), 0.3, 0.5, 0.0));
    s.add_guest(Pose::new(r.at(4, 2), 0.5, 0.5, 0.0)).unwrap();
    knock_down(&mut s, 0);
    s.player_mut(0).phys.vel = [0.0; 3];
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::new());
    s.trigger_explosion(r.at(2, 1), [0.5, 0.5, 0.45], 2.0, 10.0, 40.0, &mut ev, &mut dirty, &mut snd);
    assert_eq!(s.player(0).phys.vel, [0.0; 3], "no impulse on the down player 0");
    assert_eq!(s.player(0).health, 0.0);
}
