//! Issue 60: every session a `LevelManager` creates is marked `has_level_manager` (so the Game
//! Over / Victory panels may mention F9 / F6), a plain `GameSession` is not, and the flag and the
//! game's panel texts reach the UI context.

use manifold_assets::AssetRegistry;
use manifold_core::StatusText;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{GeometryMode, LevelMeta, Pose};
use manifold_gameplay::{GameSession, LevelDescriptor, LevelManager, LevelSource};
use manifold_ui::{UiRenderContext, UiSettingsSnapshot};

fn room(id: &str) -> LevelDescriptor {
    let src = format!(
        r#"
name = "{id}"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 3
depth = 3
"#
    );
    let bp = LevelBlueprint::from_toml_str(&src).expect("blueprint parses");
    LevelDescriptor {
        id: id.into(),
        title: id.into(),
        description: String::new(),
        geometry_mode: GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(bp)),
    }
}

fn manager() -> LevelManager {
    LevelManager::from_descriptors(
        "test",
        AssetRegistry::builtin_starter(),
        vec![room("a"), room("b")],
        Some("a"),
        true,
    )
    .expect("levels compile")
}

fn ui(s: &GameSession) -> UiRenderContext {
    s.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None)
}

#[test]
fn level_manager_sessions_have_the_flag() {
    let mut mgr = manager();
    assert!(mgr.session().has_level_manager, "from_descriptors");
    assert!(ui(mgr.session()).has_level_manager, "the flag reaches the UI context");

    // A checkpoint saved in level "a", restored from level "b": the restore loads "a" again.
    assert!(mgr.save_checkpoint());
    assert!(mgr.load_next_level().expect("next level loads"), "moved to level b");
    assert_eq!(mgr.current_level().id, "b");
    assert!(mgr.session().has_level_manager, "load_next_level");

    mgr.reload_current_level().expect("reload");
    assert!(mgr.session().has_level_manager, "reload_current_level");

    assert!(mgr.restore_checkpoint().expect("restore"), "a checkpoint exists");
    assert_eq!(mgr.current_level().id, "a", "the checkpoint was in level a");
    assert!(mgr.session().has_level_manager, "restore_checkpoint into another level");

    // A restore in the same level keeps the session and its flag.
    assert!(mgr.restore_checkpoint().expect("restore"));
    assert!(mgr.session().has_level_manager, "restore_checkpoint in the same level");
    assert!(mgr.respawn().expect("respawn"));
    assert!(mgr.session().has_level_manager, "respawn");

    // A session built without a manager does not have it.
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let spawn = Pose::new(r.at(1, 1), 0.5, 0.5, 0.0);
    let world = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    let plain = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert!(!plain.has_level_manager, "plain GameSession");
    assert!(!ui(&plain).has_level_manager, "plain GameSession's UI context");
}

#[test]
fn panel_texts_reach_the_ui_context() {
    let mut mgr = manager();
    let s = mgr.session_mut();
    assert_eq!(ui(s).game_over_text, None, "built-in by default");
    assert_eq!(ui(s).victory_text, None, "built-in by default");
    let over = StatusText { title: "FROZEN".into(), subtitle: "PRESS R".into() };
    let won = StatusText { title: "THAWED".into(), subtitle: String::new() };
    s.hud.game_over_text = Some(over.clone());
    s.hud.victory_text = Some(won.clone());
    let ctx = ui(s);
    assert_eq!(ctx.game_over_text, Some(over));
    assert_eq!(ctx.victory_text, Some(won));
}
