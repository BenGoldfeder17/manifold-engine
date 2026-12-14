//! Issue 39: the game's HUD panel switches (`session.hud.panels`, `session.hud.minimal`) reach
//! the UI context that `manifold-ui` draws.

use manifold_assets::AssetRegistry;
use manifold_core::HudPanels;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::GameSession;
use manifold_ui::{UiRenderContext, UiSettingsSnapshot};

fn session() -> GameSession {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
    let world = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn ui(s: &GameSession) -> UiRenderContext {
    s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None)
}

#[test]
fn session_panels_reach_the_ui_context() {
    let mut s = session();
    assert_eq!(ui(&s).panels, HudPanels::ALL, "every panel is on by default");

    s.hud.panels.compass = false;
    let p = ui(&s).panels;
    assert!(!p.compass);
    assert_eq!(p, HudPanels { compass: false, ..HudPanels::ALL }, "only the compass is off");

    // `minimal` is the MINIMAL preset ...
    s.hud.panels = HudPanels::ALL;
    s.hud.minimal = true;
    assert_eq!(ui(&s).panels, HudPanels::MINIMAL);

    // ... ANDed with the game's own bits.
    s.hud.panels.title_card = false;
    assert_eq!(ui(&s).panels, HudPanels { title_card: false, ..HudPanels::MINIMAL });

    // Without `minimal`, `panels` reaches the context unchanged.
    s.hud.minimal = false;
    s.hud.panels = HudPanels { vitals: false, status_modal: false, ..HudPanels::ALL };
    assert_eq!(ui(&s).panels, s.hud.panels);
}
