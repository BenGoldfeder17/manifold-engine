//! `GameSession::replace_world` makes the session `GameSession::new` would make: `has_level_manager`
//! is `false` again (`replace_world` is not for a session a `LevelManager` owns), and the HUD
//! (panel switches, `minimal`, the Game Over / Victory texts) comes back as `GameSession::new`
//! makes it, like every other setting.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{HudPanels, PostProfile};
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_core::StatusText;
use manifold_gameplay::GameSession;
use manifold_ui::UiSettingsSnapshot;

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

#[test]
fn replace_world_does_not_carry_has_level_manager() {
    // The flag as a LevelManager sets it on a session it creates.
    let mut s = GameSession::new(room_world(3, 3), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.has_level_manager = true;
    s.replace_world(room_world(4, 2), PostProfile::CleanModern);
    assert_eq!(s.world.len(), 8, "the world was replaced");
    assert!(!s.has_level_manager, "the new session has GameSession::new's false");
    let ctx = s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
    assert!(!ctx.has_level_manager, "so the panels offer no [F9] / [F6] hint");

    // A plain session stays without it.
    let mut plain = GameSession::new(room_world(3, 1), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    plain.replace_world(room_world(2, 2), PostProfile::CleanModern);
    assert!(!plain.has_level_manager);
}

#[test]
fn replace_world_resets_the_hud_settings() {
    let mut s = GameSession::new(room_world(3, 1), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.hud.panels = HudPanels::NONE;
    s.hud.minimal = true;
    s.hud.game_over_text = Some(StatusText { title: "FROZEN".into(), subtitle: "PRESS R".into() });
    s.hud.victory_text = Some(StatusText { title: "THAWED".into(), subtitle: String::new() });

    s.replace_world(room_world(2, 2), PostProfile::CleanModern);

    let fresh = GameSession::new(room_world(2, 2), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert_eq!(s.hud.panels, fresh.hud.panels, "panel switches are GameSession::new's");
    assert_eq!(s.hud.panels, HudPanels::ALL);
    assert_eq!(s.hud.minimal, fresh.hud.minimal);
    assert!(!s.hud.minimal);
    assert_eq!(s.hud.game_over_text, None);
    assert_eq!(s.hud.victory_text, None);
}
