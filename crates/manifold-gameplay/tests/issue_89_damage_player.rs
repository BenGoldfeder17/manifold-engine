//! `GameSession::damage_player` / `damage_player_from` / `kill_player`: a public way to hurt the
//! player that reports `GameEvent::PlayerDamaged`, raises the `player_damaged` sound-event name
//! and drives the hurt feedback. The engine's own damage (NPC melee, shots, blasts, falls, the
//! `damage_player` rule) goes the same way.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{
    CellId, EventRuleDef, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, RuleAction,
    RuleCondition, World,
};
use manifold_gameplay::session_audio::game_event_sound_name;
use manifold_gameplay::{GameEvent, GameSession, HURT_FLASH_SECS, LevelManager, PlayerInput};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};
use manifold_ui::UiSettingsSnapshot;
use std::f32::consts::{FRAC_PI_2, PI};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// Open `w x h` room; the player spawns in the middle of cell `(sx, sy)` facing east.
fn open_room(w: u32, h: u32, sx: u32, sy: u32, meta: LevelMeta) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(sx, sy), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..meta }), r)
}

fn plain() -> (GameSession, Patch) {
    let (world, r) = open_room(5, 5, 2, 2, LevelMeta::default());
    (session(world), r)
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn run(s: &mut GameSession, inputs: &[PlayerInput], frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step_players(inputs, DT).events);
    }
    all
}

/// The `PlayerDamaged` events among `events`.
fn damaged(events: &[GameEvent]) -> Vec<GameEvent> {
    events.iter().filter(|e| matches!(e, GameEvent::PlayerDamaged { .. })).cloned().collect()
}

fn hit(player: usize, amount: f32, health: f32, source: &str, from: Option<(CellId, [f32; 2])>) -> GameEvent {
    GameEvent::PlayerDamaged { player, amount, health, source: source.into(), from }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn damage_player_takes_health_reports_it_and_flashes() {
    let (mut s, _) = plain();
    assert_eq!(s.damage_player(0, 30.0, "zombie"), 30.0);
    assert_eq!(s.player.health, 70.0, "the health falls at once");
    assert_eq!(s.player.hurt_flash(), 1.0);
    assert_eq!(s.player.hurt_source(), None, "no place was given");

    let out = s.step(&idle(), DT);
    assert_eq!(out.events, vec![hit(0, 30.0, 70.0, "zombie", None)], "reported by the next step, once");
    assert_eq!(out.event_players, vec![None]);
    assert!(s.player.hurt_flash() > 0.9 && s.player.hurt_flash() < 1.0, "the flash fades with game time");
    assert_eq!(damaged(&run(&mut s, &[idle()], 10)), vec![]);
    run(&mut s, &[idle()], (HURT_FLASH_SECS / DT) as usize);
    assert_eq!(s.player.hurt_flash(), 0.0);
    assert_eq!(s.status, GameStatus::Playing);

    // The sound-event name carries the source as its id.
    assert_eq!(
        game_event_sound_name(&hit(0, 30.0, 70.0, "zombie", None)),
        Some(("player_damaged", Some("zombie".to_string())))
    );
}

#[test]
fn lethal_damage_ends_the_game_with_the_source_as_the_killer() {
    let (mut s, _) = plain();
    s.player.health = 20.0;
    assert_eq!(s.damage_player(0, 50.0, "zombie"), 20.0, "only the health that was left is removed");
    assert_eq!(s.player.health, 0.0);
    assert_eq!(s.status, GameStatus::GameOver, "death is immediate, as from any cause");
    assert_eq!(s.hud.status, GameStatus::GameOver);

    let out = s.step(&idle(), DT);
    assert_eq!(
        out.events,
        vec![
            hit(0, 20.0, 0.0, "zombie", None),
            GameEvent::PlayerCaught { by_actor_id: "zombie".into() }
        ],
        "the events of a hit that ended the game are still delivered"
    );
    assert_eq!(s.step(&idle(), DT).events, vec![], "and only once");
}

#[test]
fn lethal_damage_with_guests_or_without_game_over_puts_the_player_down() {
    let (mut s, r) = plain();
    s.add_guest(Pose::new(r.at(0, 0), 0.5, 0.5, 0.0)).unwrap();
    assert_eq!(s.damage_player(1, 500.0, "spikes"), 100.0);
    assert!(s.is_player_down(1));
    assert_eq!(s.status, GameStatus::Playing);
    let ev = run(&mut s, &[idle(), idle()], 2);
    assert_eq!(ev, vec![hit(1, 100.0, 0.0, "spikes", None), GameEvent::PlayerDown { player: 1 }]);
    assert_eq!(s.damage_player(1, 10.0, "spikes"), 0.0, "a down player is not hurt");

    let (mut s, _) = plain();
    s.death_ends_game = false;
    assert_eq!(s.damage_player(0, 500.0, "spikes"), 100.0);
    assert_eq!(s.status, GameStatus::Playing);
    let ev = run(&mut s, &[idle()], 30);
    assert_eq!(
        ev,
        vec![
            hit(0, 100.0, 0.0, "spikes", None),
            GameEvent::PlayerDown { player: 0 },
            GameEvent::PlayerCaught { by_actor_id: "spikes".into() }
        ]
    );
}

#[test]
fn bad_calls_change_nothing() {
    let (mut s, _) = plain();
    for amount in [0.0, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(s.damage_player(0, amount, "x"), 0.0, "amount {amount}");
    }
    assert_eq!(s.damage_player(3, 10.0, "x"), 0.0, "no such player");
    assert_eq!(s.damage_player_from(3, 10.0, "x", 0, [0.5, 0.5]), 0.0);
    assert!(!s.kill_player(3, "x"));
    assert_eq!(s.player.health, 100.0);
    assert_eq!(s.player.hurt_flash(), 0.0);
    assert_eq!(s.step(&idle(), DT).events, vec![]);

    s.status = GameStatus::Paused;
    assert_eq!(s.damage_player(0, 10.0, "x"), 0.0, "not while paused");
    assert!(!s.kill_player(0, "x"));
    assert_eq!(s.player.health, 100.0);
    s.status = GameStatus::Playing;

    // A place that does not exist is no place; the damage still counts.
    assert_eq!(s.damage_player_from(0, 10.0, "x", 9999, [0.5, 0.5]), 10.0);
    assert_eq!(s.player.hurt_source(), None);
    assert_eq!(s.damage_player_from(0, 10.0, "x", 0, [f32::NAN, 0.5]), 10.0);
    assert_eq!(s.player.hurt_source(), None);
}

#[test]
fn kill_player_is_the_public_death() {
    let (mut s, _) = plain();
    assert!(s.kill_player(0, "lava"));
    assert_eq!(s.status, GameStatus::GameOver);
    assert_eq!(s.player.health, 0.0);
    assert_eq!(s.step(&idle(), DT).events, vec![GameEvent::PlayerCaught { by_actor_id: "lava".into() }]);

    let (mut s, _) = plain();
    s.death_ends_game = false;
    assert!(s.kill_player(0, "lava"));
    assert!(!s.kill_player(0, "lava"), "already down");
    assert_eq!(
        run(&mut s, &[idle()], 5),
        vec![
            GameEvent::PlayerDown { player: 0 },
            GameEvent::PlayerCaught { by_actor_id: "lava".into() }
        ]
    );
}

#[test]
fn the_direction_is_a_screen_angle_from_the_players_heading() {
    let (mut s, r) = plain();
    let here = s.player.pose.cell;
    // The player faces east (+x). A hit from the west is from behind.
    s.damage_player_from(0, 1.0, "z", here, [0.1, 0.5]);
    assert_eq!(s.player.hurt_source(), Some((here, [0.1, 0.5])));
    assert!(close(s.hurt_direction(0).unwrap().abs(), PI));
    // From the north (+y) is the left of a player facing east; from the south the right.
    s.damage_player_from(0, 1.0, "z", here, [0.5, 0.9]);
    assert!(close(s.hurt_direction(0).unwrap(), -FRAC_PI_2));
    s.damage_player_from(0, 1.0, "z", here, [0.5, 0.1]);
    assert!(close(s.hurt_direction(0).unwrap(), FRAC_PI_2));
    // Two cells east, in another cell: straight ahead.
    s.damage_player_from(0, 1.0, "z", r.at(4, 2), [0.5, 0.5]);
    assert!(close(s.hurt_direction(0).unwrap(), 0.0));
    // Turning the player turns the indicator: now facing north, the same source is on the right.
    s.player.pose.yaw = FRAC_PI_2;
    assert!(close(s.hurt_direction(0).unwrap(), FRAC_PI_2));
    // In a mirrored chart left and right swap.
    s.player.pose.mirror = true;
    assert!(close(s.hurt_direction(0).unwrap(), -FRAC_PI_2));
    s.player.pose.mirror = false;

    // The HUD gets the same values, and the session switch turns the built-in indicator off.
    let ui = |s: &GameSession| s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
    let ctx = ui(&s);
    assert_eq!(ctx.hurt_alpha, 1.0);
    assert!(close(ctx.hurt_angle.unwrap(), FRAC_PI_2));
    s.hurt_feedback = false;
    let ctx = ui(&s);
    assert_eq!((ctx.hurt_alpha, ctx.hurt_angle), (0.0, None));
    assert_eq!(s.player.hurt_flash(), 1.0, "the game can still read the flash for its own effect");
    s.hurt_feedback = true;

    // On the player's own spot there is no direction; after the flash there is none either.
    let p = s.player.pose;
    s.damage_player_from(0, 1.0, "z", p.cell, [p.x, p.y]);
    assert_eq!(s.hurt_direction(0), None);
    s.damage_player_from(0, 1.0, "z", here, [0.1, 0.5]);
    run(&mut s, &[idle()], (HURT_FLASH_SECS / DT) as usize + 2);
    assert_eq!(s.hurt_direction(0), None);
    assert_eq!(s.player.hurt_source(), None);
    assert_eq!(ui(&s).hurt_alpha, 0.0);
}

#[test]
fn each_player_has_its_own_feedback() {
    let (mut s, r) = plain();
    s.add_guest(Pose::new(r.at(0, 0), 0.5, 0.5, 0.0)).unwrap();
    assert_eq!(s.damage_player(1, 25.0, "bat"), 25.0);
    assert_eq!(s.player(1).health, 75.0);
    assert_eq!(s.player(0).health, 100.0);
    assert_eq!(s.player(1).hurt_flash(), 1.0);
    assert_eq!(s.player(0).hurt_flash(), 0.0);
    let out = s.step_players(&[idle(), idle()], DT);
    assert_eq!(out.events, vec![hit(1, 25.0, 75.0, "bat", None)]);
    let ctx = |i| s.build_ui_context_for_player(i, Vec::new(), UiSettingsSnapshot::default(), None).hurt_alpha;
    assert_eq!(ctx(0), 0.0);
    assert!(ctx(1) > 0.9);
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
        tuning: NpcTuning { chase_cells: 30, melee_damage: 7.0, ..NpcTuning::default() },
    }
}

#[test]
fn an_npc_melee_hit_is_reported_with_the_npc_and_where_it_stands() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(5, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let npc = chaser("brute", Pose::new(r.at(3, 0), 0.5, 0.5, 0.0));
    let world =
        b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), npcs: vec![npc], ..LevelMeta::default() });
    let mut s = session(world);
    let mut first = None;
    for _ in 0..600 {
        let out = s.step(&idle(), DT);
        if let Some(ev) = damaged(&out.events).into_iter().next() {
            first = Some(ev);
            break;
        }
    }
    let npc = &s.npcs[0];
    assert_eq!(
        first,
        Some(hit(0, 7.0, 93.0, "npc:brute", Some((npc.pose.cell, [npc.pose.x, npc.pose.y])))),
        "the brute reached the player and hit once"
    );
    // The brute came from the east, where the player looks.
    assert!(s.hurt_direction(0).unwrap().abs() < 0.2);
    assert_eq!(s.player.health, 93.0);
}

fn bolt(owner: &str, cell: CellId, z: f32) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        z,
        vel: [-6.0, 0.0, 0.0],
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

#[test]
fn shots_blasts_rules_and_falls_are_reported_with_their_source() {
    // A shot whose owner is not in the level: the owner id, no place. Without an owner: "turret".
    let (world, r) = open_room(6, 1, 0, 0, LevelMeta::default());
    let mut s = session(world);
    let z = s.player.phys.z + 0.6;
    s.physics.spawn_projectile(bolt("npc:sniper", r.at(4, 0), z));
    assert_eq!(damaged(&run(&mut s, &[idle()], 90)), vec![hit(0, 15.0, 85.0, "npc:sniper", None)]);
    s.physics.spawn_projectile(bolt("", r.at(4, 0), z));
    assert_eq!(damaged(&run(&mut s, &[idle()], 90)), vec![hit(0, 15.0, 70.0, "turret", None)]);

    // A blast: "explosion", from its centre, after the `Explosion` event.
    let (mut s, _) = plain();
    let c = s.player.pose.cell;
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::new());
    s.trigger_explosion(c, [0.9, 0.5, 0.45], 2.0, 10.0, 40.0, &mut ev, &mut dirty, &mut snd);
    assert!(matches!(ev[0], GameEvent::Explosion { .. }));
    let lost = 100.0 - s.player.health;
    assert!(lost > 1.0);
    assert_eq!(damaged(&ev), vec![hit(0, lost, s.player.health, "explosion", Some((c, [0.9, 0.5])))]);
    assert!(s.hurt_direction(0).unwrap().abs() < 1e-3, "the blast was straight ahead");

    // The `damage_player` rule action: "rule".
    let rule = EventRuleDef {
        id: "ouch".into(),
        once: true,
        when: RuleCondition::OnLevelStart,
        require_item: None,
        actions: vec![RuleAction::DamagePlayer { amount: 5.0 }],
    };
    let (world, _) = open_room(3, 3, 1, 1, LevelMeta { rules: vec![rule], ..LevelMeta::default() });
    let mut s = session(world);
    assert_eq!(damaged(&run(&mut s, &[idle()], 3)), vec![hit(0, 5.0, 95.0, "rule", None)]);

    // A hard landing: "fall".
    let (mut s, _) = plain();
    s.player.phys.z += 2.0;
    s.player.phys.grounded = false;
    s.player.phys.vel = [0.0, 0.0, -7.5];
    let ev = damaged(&run(&mut s, &[idle()], 120));
    assert_eq!(ev.len(), 1, "one landing: {ev:?}");
    let GameEvent::PlayerDamaged { amount, health, source, from, .. } = &ev[0] else { unreachable!() };
    assert_eq!((source.as_str(), *from), ("fall", None));
    assert!(*amount > 10.0 && close(*health, 100.0 - *amount));
    assert_eq!(s.player.health, *health);
}

#[test]
fn a_lethal_hit_between_steps_still_reaches_the_level_manager() {
    let mut mgr = LevelManager::builtin_starter();
    mgr.respawn_delay_secs = 0.0;
    assert_eq!(mgr.session_mut().damage_player(0, 1000.0, "zombie"), 100.0);
    assert_eq!(mgr.session().status, GameStatus::GameOver);
    let mut caught = false;
    for _ in 0..5 {
        let out = mgr.session_mut().step(&idle(), DT);
        caught |= out.events.contains(&GameEvent::PlayerCaught { by_actor_id: "zombie".into() });
        mgr.process_events(&out.events, DT);
    }
    assert!(caught);
    assert_eq!(mgr.session().status, GameStatus::Playing, "the manager respawned the player");
    assert_eq!(mgr.progress.respawns, 1);
    assert!(mgr.session().player.health > 0.0);
}

#[test]
fn a_restore_drops_the_events_of_the_abandoned_timeline() {
    let (mut s, _) = plain();
    let state = s.capture_state();
    s.damage_player(0, 1000.0, "zombie");
    assert_eq!(s.status, GameStatus::GameOver);
    s.restore_state(&state);
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.step(&idle(), DT).events, vec![], "no death is reported after the restore");
    assert_eq!(s.player.health, 100.0);
    assert_eq!(s.player.hurt_flash(), 0.0);
}
