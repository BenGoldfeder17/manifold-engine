//! Reaching an exit ends the level by default; with `GameSession::exit_ends_level = false` it
//! only reports `GameEvent::ExitReached` (once per touch) and the game decides what happens.
//! The world is an inline blueprint: a 3x1 room with an exit in its east wall.

use manifold_assets::AssetRegistry;
use manifold_core::LevelBlueprint;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// The player stands in the east cell of a 3x1 room, facing the exit in its east wall.
fn session() -> GameSession {
    let src = r#"
name = "exit behaviour"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 2.4
y = 0.5
yaw_deg = 0.0
[[rooms]]
id = "a"
width = 3
depth = 1
[[exits]]
room = "a"
side = "east"
offset = 0
"#;
    let world = LevelBlueprint::from_toml_str(src)
        .and_then(|b| b.compile())
        .expect("the blueprint compiles");
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.hud.message = None;
    s
}

fn walk(forward: f32) -> PlayerInput {
    PlayerInput {
        move_forward: forward,
        ..PlayerInput::default()
    }
}

/// Step `secs` seconds with `input`; the number of `ExitReached` events.
fn run(s: &mut GameSession, input: &PlayerInput, secs: f32) -> usize {
    let mut n = 0;
    for _ in 0..(secs / DT).round() as usize {
        let out = s.step(input, DT);
        n += out
            .events
            .iter()
            .filter(|e| matches!(e, GameEvent::ExitReached { .. }))
            .count();
    }
    n
}

#[test]
fn default_exit_still_ends_the_level() {
    let mut s = session();
    assert!(s.exit_ends_level, "the default keeps today's behaviour");
    assert_eq!(run(&mut s, &walk(1.0), 1.0), 1);
    assert_eq!(s.status, GameStatus::Victory);
    assert!(s.hud.message.is_some(), "the built-in exit message is shown");
}

#[test]
fn exit_can_be_left_to_the_game() {
    let mut s = session();
    s.exit_ends_level = false;

    // Walk into the exit and keep pushing against it for a second: one report, still playing.
    assert_eq!(run(&mut s, &walk(1.0), 1.0), 1, "one ExitReached per touch");
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.hud.message, None, "no built-in exit message");

    // Walk out and back in: a second report.
    assert_eq!(run(&mut s, &walk(-1.0), 0.4), 0);
    assert_eq!(run(&mut s, &walk(1.0), 1.0), 1, "a new touch reports again");
    assert_eq!(s.status, GameStatus::Playing);

    // Step back from the panel, then press interact facing it: one report, still playing.
    assert_eq!(run(&mut s, &walk(-1.0), 0.1), 0);
    let press = PlayerInput {
        interact: true,
        ..PlayerInput::default()
    };
    assert_eq!(run(&mut s, &press, DT), 1, "interacting with the panel reports it");
    assert_eq!(s.status, GameStatus::Playing);
    assert_eq!(s.hud.message, None);
}

/// Letting go of the key while against the exit is not a new touch: the player drifts the last
/// few hundredths of a cell towards the panel as the velocity decays, touching it on some frames
/// and not on others, but never leaves it. Pushing again is not a new touch either; walking
/// away and back is.
#[test]
fn standing_against_the_exit_reports_once() {
    let mut s = session();
    s.exit_ends_level = false;
    let a = run(&mut s, &walk(1.0), 1.0);
    let b = run(&mut s, &walk(0.0), 2.0);
    let c = run(&mut s, &walk(1.0), 0.5);
    assert_eq!((a, b, c), (1, 0, 0), "push, stand still, push again: one report in all");
    assert_eq!(run(&mut s, &walk(-1.0), 0.4), 0);
    assert_eq!(run(&mut s, &walk(1.0), 1.0), 1, "walking away and back reports again");
    assert_eq!(s.status, GameStatus::Playing);
}
