//! Odd damage values from the engine's own sources now that every hit goes through one damage
//! path: a NaN amount does nothing (it used to zero the health), an infinite one still takes all
//! the health as it always did, and a negative `damage_player` rule amount still heals. The
//! public `GameSession::damage_player` refuses all three (tests/issues/issue_89_damage_player.rs).

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{EventRuleDef, LevelMeta, Pose, RuleAction, RuleCondition};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput};
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};

const DT: f32 = 1.0 / 60.0;

/// A 5x5 open room, the player in its middle facing east; `rules` run in it.
fn session(rules: Vec<EventRuleDef>) -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(5, 5, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(2, 2), 0.5, 0.5, 0.0), rules, ..LevelMeta::default() });
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), r)
}

/// A rule that hurts the player by `amount` when the level starts.
fn rule(amount: f32) -> Vec<EventRuleDef> {
    vec![EventRuleDef {
        id: "hurt".into(),
        once: true,
        when: RuleCondition::OnLevelStart,
        require_item: None,
        actions: vec![RuleAction::DamagePlayer { amount }],
    }]
}

/// A shot from the east straight at the player, `damage` strong, owned by "sniper".
fn shot(s: &mut GameSession, r: &Patch, damage: f32) {
    let z = s.player.phys.z + 0.6;
    s.physics.spawn_projectile(Projectile {
        id: 0,
        owner_id: "sniper".into(),
        pose: Pose::new(r.at(4, 2), 0.5, 0.5, 0.0),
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
    });
}

fn run(s: &mut GameSession, frames: usize) -> Vec<GameEvent> {
    let mut events = Vec::new();
    for _ in 0..frames {
        events.extend(s.step(&PlayerInput::default(), DT).events);
    }
    events
}

fn harmful(events: &[GameEvent]) -> usize {
    events.iter().filter(|e| matches!(e, GameEvent::PlayerDamaged { .. } | GameEvent::PlayerCaught { .. })).count()
}

#[test]
fn a_nan_damage_from_a_shot_or_a_rule_does_nothing() {
    let (mut s, r) = session(Vec::new());
    let health = s.player.health;
    shot(&mut s, &r, f32::NAN);
    let events = run(&mut s, 60);
    assert!(s.physics.projectiles.is_empty(), "the shot arrived");
    assert_eq!(s.player.health, health, "a NaN shot takes no health");
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(harmful(&events), 0);

    let (mut s, _) = session(rule(f32::NAN));
    let events = run(&mut s, 10);
    assert_eq!(s.player.health, health, "a NaN rule amount takes no health");
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(harmful(&events), 0);
}

#[test]
fn an_infinite_damage_from_a_shot_or_a_rule_still_kills() {
    let (mut s, r) = session(Vec::new());
    let health = s.player.health;
    shot(&mut s, &r, f32::INFINITY);
    let events = run(&mut s, 60);
    assert_eq!(s.player.health, 0.0);
    assert_eq!(s.status, GameStatus::GameOver);
    let damaged: Vec<_> = events.iter().filter(|e| matches!(e, GameEvent::PlayerDamaged { .. })).collect();
    assert!(
        matches!(damaged[..], [GameEvent::PlayerDamaged { amount, health: 0.0, source, .. }]
            if *amount == health && source == "sniper"),
        "one hit that took what was left: {damaged:?}"
    );
    assert!(events.contains(&GameEvent::PlayerCaught { by_actor_id: "sniper".into() }));

    let (mut s, _) = session(rule(f32::INFINITY));
    let events = run(&mut s, 10);
    assert_eq!(s.player.health, 0.0);
    assert_eq!(s.status, GameStatus::GameOver);
    assert!(events.iter().any(|e| matches!(e, GameEvent::PlayerDamaged { amount, source, .. }
        if *amount == health && source == "rule")));
    assert!(events.iter().any(|e| matches!(e, GameEvent::PlayerCaught { .. })));
}

#[test]
fn a_negative_rule_amount_still_heals() {
    let (mut s, _) = session(rule(-10.0));
    let health = s.player.health;
    let events = run(&mut s, 10);
    assert_eq!(s.player.health, health + 10.0);
    assert_eq!(harmful(&events), 0, "healing is not damage");
}
