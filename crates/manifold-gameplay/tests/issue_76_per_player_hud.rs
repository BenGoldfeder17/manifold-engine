//! Issue 76: split-screen views each get their own game-defined HUD elements
//! (`GameSession::hud_custom_per_player`) after the shared `hud_custom`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::GameSession;
use manifold_ui::{UiAnchor, UiCustomElement, UiSettingsSnapshot};

/// A 3x3 room with player 0 and two guests (three players).
fn session_with_two_guests() -> GameSession {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
    let world = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert_eq!(s.add_guest(Pose::new(r.at(0, 0), 0.5, 0.5, 0.0)), Ok(1));
    assert_eq!(s.add_guest(Pose::new(r.at(2, 2), 0.5, 0.5, 0.0)), Ok(2));
    assert_eq!(s.player_count(), 3);
    s
}

fn label(text: &str) -> UiCustomElement {
    UiCustomElement::Label {
        anchor: UiAnchor::TopLeft,
        offset: [0.0, 0.0],
        text: text.into(),
        color: [255, 255, 255],
        scale: 1.0,
    }
}

fn custom_of(s: &GameSession, player: usize) -> Vec<UiCustomElement> {
    s.build_ui_context_for_player(player, Vec::new(), UiSettingsSnapshot::default(), None).custom
}

#[test]
fn each_view_gets_its_own_elements() {
    let mut s = session_with_two_guests();
    s.hud_custom = vec![label("S")];
    s.hud_custom_per_player = vec![vec![label("A")], Vec::new(), vec![label("C")]];

    assert_eq!(custom_of(&s, 0), vec![label("S"), label("A")]);
    assert_eq!(custom_of(&s, 1), vec![label("S")]);
    assert_eq!(custom_of(&s, 2), vec![label("S"), label("C")]);
    // `build_ui_context` is player 0's view.
    assert_eq!(
        s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None).custom,
        vec![label("S"), label("A")]
    );
}

#[test]
fn removing_a_guest_shifts_the_lists() {
    let mut s = session_with_two_guests();
    s.hud_custom = vec![label("S")];
    s.hud_custom_per_player = vec![vec![label("A")], vec![label("B")], vec![label("C")]];

    assert!(s.remove_guest(1).is_some());
    assert_eq!(s.player_count(), 2);
    assert_eq!(s.hud_custom_per_player, vec![vec![label("A")], vec![label("C")]]);
    assert_eq!(custom_of(&s, 0), vec![label("S"), label("A")]);
    assert_eq!(custom_of(&s, 1), vec![label("S"), label("C")], "the former player 2 keeps its own list");

    // A list shorter than the removed index is left alone.
    let mut s = session_with_two_guests();
    s.hud_custom_per_player = vec![vec![label("A")]];
    assert!(s.remove_guest(2).is_some());
    assert_eq!(s.hud_custom_per_player, vec![vec![label("A")]]);
}

#[test]
fn short_list_is_fine() {
    let mut s = session_with_two_guests();
    s.hud_custom = vec![label("S")];
    s.hud_custom_per_player = vec![vec![label("A")]];

    assert_eq!(custom_of(&s, 0), vec![label("S"), label("A")]);
    assert_eq!(custom_of(&s, 1), vec![label("S")]);
    assert_eq!(custom_of(&s, 2), vec![label("S")]);

    // The session starts with no per-player elements: every view shows the shared list only.
    let mut s = session_with_two_guests();
    assert!(s.hud_custom_per_player.is_empty());
    s.hud_custom = vec![label("S")];
    for p in 0..3 {
        assert_eq!(custom_of(&s, p), vec![label("S")]);
    }
}
