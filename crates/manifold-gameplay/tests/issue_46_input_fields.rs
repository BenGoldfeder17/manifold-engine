//! Issue 46: `PlayerInput` has held states for jump, interact and the ability buttons and the
//! analog trigger axes. They default to off, old serialized inputs without them still load, and
//! the session itself ignores them (games read them in `before_step`).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{ABILITY_SLOTS, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;
const NEW_KEYS: [&str; 4] = ["jump_held", "interact_held", "abilities_held", "triggers"];

#[test]
fn new_fields_default_and_deserialize() {
    let d = PlayerInput::default();
    assert!(!d.jump_held);
    assert!(!d.interact_held);
    assert_eq!(d.abilities_held, [false; ABILITY_SLOTS]);
    assert_eq!(d.triggers, [0.0, 0.0]);

    let full = toml::to_string(&d).expect("serialize PlayerInput");
    for key in NEW_KEYS {
        assert!(full.lines().any(|l| l.starts_with(&format!("{key} ="))), "{key} serialized:\n{full}");
    }
    // An input written before these fields existed still parses, with them off.
    let old: String = full
        .lines()
        .filter(|l| !NEW_KEYS.iter().any(|k| l.starts_with(&format!("{k} ="))))
        .map(|l| format!("{l}\n"))
        .collect();
    let parsed: PlayerInput = toml::from_str(&old).expect("parse an input without the new keys");
    assert_eq!(parsed, d);

    // The builder sets one held ability; slots past the end are ignored.
    let h = PlayerInput::default().with_ability_held(3).with_ability_held(ABILITY_SLOTS);
    assert!(h.abilities_held[3]);
    assert_eq!(h.abilities_held.iter().filter(|&&b| b).count(), 1);
    assert_eq!(h.abilities, [false; ABILITY_SLOTS], "held is not a press");
}

/// A walled 6 x 4 room built in the test, the player in cell (1, 1) facing east.
fn room_world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 4, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
    b.finish(LevelMeta { spawn, ..LevelMeta::default() })
}

fn session() -> GameSession {
    GameSession::new(room_world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

#[test]
fn session_ignores_held_fields() {
    let mut plain = session();
    let mut held = session();
    for frame in 0..60 {
        let base = PlayerInput {
            move_forward: 0.6,
            move_right: if frame < 30 { 0.3 } else { -0.3 },
            look_yaw_delta: 0.01,
            jump: frame == 10,
            ..PlayerInput::default()
        };
        let with_held = PlayerInput {
            jump_held: true,
            interact_held: true,
            abilities_held: [true; ABILITY_SLOTS],
            triggers: [1.0; 2],
            ..base
        };
        plain.step(&base, DT);
        held.step(&with_held, DT);
    }
    assert_eq!(plain.player.pose, held.player.pose);
    assert_eq!(plain.player.pitch, held.player.pitch);
    assert_eq!(plain.rng, held.rng);
    assert_eq!(plain.status, held.status);
    // The inputs did move the player, so the comparison means something.
    assert_ne!(plain.player.pose, room_world().meta.spawn);
}
