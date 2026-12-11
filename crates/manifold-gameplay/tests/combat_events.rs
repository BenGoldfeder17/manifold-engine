//! Explosion owners, splash damage to NPCs and `NpcDamaged` events (issue #30).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{PostProfile, SoundAt};
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, CellId, LevelMeta, NpcBehavior, NpcDisposition, NpcRole,
    NpcSpawnDef, NpcTuning, Pose, World,
};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput, WeaponDef};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(
        world,
        AssetRegistry::builtin_starter(),
        PostProfile::CleanModern,
    )
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> manifold_core::builder::Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

fn npc_def(id: &str, pose: Pose, disposition: NpcDisposition) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition,
        behavior: NpcBehavior::Idle,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health: 300.0,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 6.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning::default(),
    }
}

fn barrel(id: &str, pose: Pose) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some("explosive_barrel".into()),
        audio_asset: None,
        tag: None,
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

fn bolt(owner: &str, cell: CellId, x: f32, z: f32, vel: [f32; 3], damage: f32) -> Projectile {
    Projectile {
        id: 0,
        owner_id: owner.into(),
        pose: Pose::new(cell, x, 0.5, 0.0),
        z,
        vel,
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

fn run(s: &mut GameSession, input: &PlayerInput, frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step(input, DT).events);
    }
    all
}

/// `(npc_id, amount, source)` of every `NpcDamaged` event.
fn damage(ev: &[GameEvent]) -> Vec<(String, f32, String)> {
    ev.iter()
        .filter_map(|e| match e {
            GameEvent::NpcDamaged {
                npc_id,
                amount,
                source,
                ..
            } => Some((npc_id.clone(), *amount, source.clone())),
            _ => None,
        })
        .collect()
}

fn explosion_owners(ev: &[GameEvent]) -> Vec<String> {
    ev.iter()
        .filter_map(|e| match e {
            GameEvent::Explosion { owner_id, .. } => Some(owner_id.clone()),
            _ => None,
        })
        .collect()
}

fn health(s: &GameSession, id: &str) -> f32 {
    s.npcs.iter().find(|n| n.id == id).unwrap().health
}

#[test]
fn a_rocket_blast_hurts_two_npcs_and_reports_both_amounts_as_the_players() {
    // The player at the west end of a corridor; two raiders standing either side of the spot
    // where the rocket hits the end wall.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 5, 2);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![
            npc_def("left", Pose::new(r.at(4, 1), 0.6, 0.15, 0.0), NpcDisposition::Hostile),
            npc_def("right", Pose::new(r.at(4, 0), 0.6, 0.15, 0.0), NpcDisposition::Hostile),
        ],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let rocket = WeaponDef::rocket_launcher();
    let splash = rocket.blast.splash_damage;
    let i = s.give_weapon(rocket);
    s.equip_weapon(i);
    let mut ev = run(
        &mut s,
        &PlayerInput {
            fire: true,
            fire_held: true,
            ..PlayerInput::default()
        },
        1,
    );
    ev.extend(run(&mut s, &PlayerInput::default(), 120));
    assert_eq!(explosion_owners(&ev), ["player"], "{ev:?}");
    let hits = damage(&ev);
    for id in ["left", "right"] {
        let (_, amount, source) = hits
            .iter()
            .find(|(n, _, _)| n == id)
            .unwrap_or_else(|| panic!("no NpcDamaged for {id}: {ev:?}"));
        assert_eq!(source, "player");
        assert!(*amount > 0.0 && *amount <= splash, "{id}: {amount}");
        assert!(
            (300.0 - health(&s, id) - amount).abs() < 1e-3,
            "{id}: the event reports what the NPC lost"
        );
    }
}

#[test]
fn an_enemys_explosive_shot_names_that_enemy_as_the_owner() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 4, 1);
    let mut grenadier = npc_def("grenadier", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), NpcDisposition::Hostile);
    grenadier.behavior = NpcBehavior::Ranged;
    grenadier.sight_range = 16.0;
    grenadier.tuning.ranged_range = 8.0;
    grenadier.tuning.projectile_explosion_radius = 1.0;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(3, 0), 0.5, 0.5, 0.0),
        npcs: vec![grenadier],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let mut ev = Vec::new();
    for _ in 0..60 {
        ev.extend(run(&mut s, &PlayerInput::default(), 1));
        if !s.physics.projectiles.is_empty() {
            break;
        }
    }
    assert_eq!(s.physics.projectiles[0].owner_id, "npc:grenadier");
    // Sidestep: the shot flies past and bursts on the wall behind.
    s.player.pose.y = 0.9;
    ev.extend(run(&mut s, &PlayerInput::default(), 60));
    let owners = explosion_owners(&ev);
    assert!(!owners.is_empty(), "the shot must explode: {ev:?}");
    assert!(owners.iter().all(|o| o == "npc:grenadier"), "{owners:?}");
}

#[test]
fn a_barrel_chain_set_off_by_the_player_reports_the_player_for_every_blast() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 4, 1);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        actors: vec![
            barrel("barrel_a", Pose::new(r.at(2, 0), 0.5, 0.5, 0.0)),
            barrel("barrel_b", Pose::new(r.at(3, 0), 0.3, 0.5, 0.0)),
        ],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    s.physics
        .spawn_projectile(bolt("player", r.at(1, 0), 0.6, 0.3, [6.0, 0.0, 0.0], 100.0));
    let ev = run(&mut s, &PlayerInput::default(), 60);
    let destroyed = ev
        .iter()
        .filter(|e| matches!(e, GameEvent::ActorDestroyed { .. }))
        .count();
    assert_eq!(destroyed, 2, "the second barrel goes off in the first one's blast: {ev:?}");
    assert_eq!(explosion_owners(&ev), ["player", "player"]);

    // Without a known instigator the owner is empty.
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
    s.trigger_explosion(r.at(0, 0), [0.5, 0.5, 0.4], 1.0, 1.0, 0.0, &mut ev, &mut dirty, &mut snd);
    assert_eq!(explosion_owners(&ev), [""]);
}

#[test]
fn only_hostile_npcs_take_splash_and_a_direct_hit_is_reported_before_the_defeat() {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 3, 1);
    let mut weak = npc_def("weak", Pose::new(r.at(0, 0), 0.7, 0.5, 0.0), NpcDisposition::Hostile);
    weak.health = 20.0;
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(2, 0), 0.8, 0.5, 0.0),
        npcs: vec![
            weak,
            npc_def("medic", Pose::new(r.at(0, 0), 0.3, 0.5, 0.0), NpcDisposition::Friendly),
            npc_def("trader", Pose::new(r.at(0, 0), 0.5, 0.8, 0.0), NpcDisposition::Neutral),
        ],
        ..LevelMeta::default()
    });
    let mut s = session(world);
    let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
    s.trigger_explosion_owned(
        r.at(0, 0),
        [0.5, 0.5, 0.4],
        2.0,
        5.0,
        35.0,
        DEFAULT_SPLASH_DAMAGE,
        "player",
        &mut ev,
        &mut dirty,
        &mut snd,
    );
    assert_eq!(health(&s, "medic"), 300.0);
    assert_eq!(health(&s, "trader"), 300.0);
    let hits = damage(&ev);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!((hits[0].0.as_str(), hits[0].2.as_str()), ("weak", "player"));
    let dmg_at = ev.iter().position(|e| matches!(e, GameEvent::NpcDamaged { .. })).unwrap();
    let dead_at = ev
        .iter()
        .position(|e| matches!(e, GameEvent::NpcDefeated { npc_id } if npc_id == "weak"))
        .expect("defeated");
    assert!(dmg_at < dead_at);

    // A direct hit on a hostile NPC: reported with the shooter, the hit point and the amount.
    let mut t = session({
        let mut b = WorldBuilder::new();
        let r = room(&mut b, 3, 1);
        b.finish(LevelMeta {
            spawn: Pose::new(r.at(0, 0), 0.2, 0.2, 0.0),
            npcs: vec![
                npc_def("target", Pose::new(r.at(1, 0), 0.5, 0.5, 0.0), NpcDisposition::Hostile),
                npc_def("friend", Pose::new(r.at(2, 0), 0.5, 0.5, 0.0), NpcDisposition::Friendly),
            ],
            ..LevelMeta::default()
        })
    });
    t.physics
        .spawn_projectile(bolt("player", 0, 0.9, 0.5, [6.0, 0.0, 0.0], 25.0));
    let ev = run(&mut t, &PlayerInput::default(), 30);
    let hit = ev
        .iter()
        .find_map(|e| match e {
            GameEvent::NpcDamaged {
                npc_id,
                amount,
                cell,
                pos,
                source,
            } => Some((npc_id.clone(), *amount, *cell, *pos, source.clone())),
            _ => None,
        })
        .expect("NpcDamaged");
    assert_eq!((hit.0.as_str(), hit.1, hit.2, hit.4.as_str()), ("target", 25.0, 1, "player"));
    assert!(hit.3[0] < 0.5 && (hit.3[2] - 0.5).abs() < 0.1, "hit point {:?}", hit.3);
    assert_eq!(health(&t, "target"), 275.0);
    // A bolt into a friendly NPC hurts nobody and reports nothing.
    t.physics
        .spawn_projectile(bolt("player", 2, 0.1, 0.5, [6.0, 0.0, 0.0], 25.0));
    let ev = run(&mut t, &PlayerInput::default(), 30);
    assert!(damage(&ev).is_empty(), "{ev:?}");
    assert_eq!(health(&t, "friend"), 300.0);
}

#[test]
fn splash_damage_is_a_per_explosion_value() {
    let make = || {
        let mut b = WorldBuilder::new();
        let r = room(&mut b, 3, 1);
        session(b.finish(LevelMeta {
            spawn: Pose::new(r.at(2, 0), 0.8, 0.5, 0.0),
            npcs: vec![npc_def("raider", Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), NpcDisposition::Hostile)],
            ..LevelMeta::default()
        }))
    };
    let blast = |s: &mut GameSession, splash: Option<f32>| {
        let (mut ev, mut dirty, mut snd) = (Vec::new(), Vec::new(), Vec::<SoundAt>::new());
        match splash {
            None => s.trigger_explosion(0, [0.5, 0.5, 0.4], 2.0, 0.0, 0.0, &mut ev, &mut dirty, &mut snd),
            Some(v) => s.trigger_explosion_owned(
                0, [0.5, 0.5, 0.4], 2.0, 0.0, 0.0, v, "", &mut ev, &mut dirty, &mut snd,
            ),
        }
        damage(&ev)[0].1
    };
    let default_amount = blast(&mut make(), None);
    let ten = blast(&mut make(), Some(10.0));
    assert_eq!(DEFAULT_SPLASH_DAMAGE, 85.0);
    assert!(default_amount > 0.0);
    assert!(
        (ten / default_amount - 10.0 / 85.0).abs() < 1e-5,
        "same falloff, scaled: {ten} vs {default_amount}"
    );

    // A projectile carries its own splash damage into its explosion.
    let mut s = make();
    let mut shell = bolt("player", 1, 0.9, 0.5, [-6.0, 0.0, 0.0], 0.0);
    shell.explosion_radius = 2.0;
    shell.explosion_splash_damage = 10.0;
    s.physics.spawn_projectile(shell);
    let ev = run(&mut s, &PlayerInput::default(), 30);
    let hits = damage(&ev);
    assert!(!hits.is_empty() && hits.iter().all(|h| h.1 <= 10.0 + 1e-4), "{hits:?}");
}
