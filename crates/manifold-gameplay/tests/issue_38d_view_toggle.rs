//! Players switch their view (issue #38): `PlayerInput::toggle_view` flips a player's view
//! between first and third person on the press, before the pitch clamp of the same step; a
//! `locked` view ignores it; each player toggles its own; a paused session ignores it.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput, PlayerView, ThirdPersonRig, ViewMode};

const DT: f32 = 1.0 / 60.0;

/// A walled 6 x 6 room, the player in the middle facing east.
fn room_world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 6, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(3, 3), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn session() -> GameSession {
    GameSession::new(room_world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn toggle() -> PlayerInput {
    PlayerInput { toggle_view: true, ..PlayerInput::default() }
}

#[test]
fn toggle_switches_and_switches_back() {
    let mut s = session();
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    s.step(&PlayerInput::default(), DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson, "a step without the press changes nothing");
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    s.step(&PlayerInput::default(), DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);

    // The clamp of the step that presses the toggle already uses the new mode's limits.
    s.player.pitch = -1.45;
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    assert_eq!(s.player.pitch, ThirdPersonRig::default().pitch_min);
}

#[test]
fn a_locked_view_ignores_the_toggle() {
    let mut s = session();
    s.player.view.locked = true;
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson, "a locked view ignores the press");
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson), "the game still sets the mode");
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    assert!(s.player.view.locked);
    assert!(!PlayerView::default().locked, "unlocked by default");
}

#[test]
fn each_player_toggles_its_own_view() {
    let mut s = session();
    let spawn = s.default_guest_spawn(1);
    s.add_guest(spawn).unwrap();
    s.step_players(&[PlayerInput::default(), toggle()], DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
    s.step_players(&[toggle(), PlayerInput::default()], DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
    // A locked guest ignores its own press; player 0 still toggles.
    s.player_mut(1).view.locked = true;
    s.step_players(&[toggle(), toggle()], DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    assert_eq!(s.view_mode(1), ViewMode::ThirdPerson);
}

#[test]
fn the_field_is_an_edge_with_a_serde_default() {
    let d = PlayerInput::default();
    assert!(!d.toggle_view);
    let full = toml::to_string(&d).expect("serialize PlayerInput");
    assert!(full.lines().any(|l| l.starts_with("toggle_view =")), "{full}");
    let old: String = full
        .lines()
        .filter(|l| !l.starts_with("toggle_view ="))
        .map(|l| format!("{l}\n"))
        .collect();
    let parsed: PlayerInput = toml::from_str(&old).expect("parse an input without toggle_view");
    assert!(!parsed.toggle_view);
    assert_eq!(parsed, d);
}

#[test]
fn paused_sessions_ignore_the_toggle() {
    let mut s = session();
    s.status = GameStatus::Paused;
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::FirstPerson);
    s.status = GameStatus::Playing;
    s.step(&toggle(), DT);
    assert_eq!(s.view_mode(0), ViewMode::ThirdPerson);
}
