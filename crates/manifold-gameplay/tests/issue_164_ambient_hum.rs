//! The luminaire hum is the game's choice (#164): `session.audio.ambient_hum` is off by default,
//! `Auto` gives the old per-level value and `Level` a gain of the game's own; the switch
//! survives `replace_world` and a checkpoint restore.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{AMBIENT_HUM_INDOOR, AMBIENT_HUM_SKY, AmbientHum, GameSession};

/// One 2 x 1 room; `sky` says whether the level has a sky.
fn room_world(sky: bool) -> World {
    let mut b = WorldBuilder::new();
    let ceil = if sky { mat::SKY } else { mat::CONCRETE };
    let r = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, ceil, true, 0);
    let mut meta = LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() };
    meta.sky.enabled = sky;
    b.finish(meta)
}

fn session(sky: bool) -> GameSession {
    GameSession::new(room_world(sky), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

#[test]
fn the_hum_is_off_unless_the_game_asks_for_it() {
    for sky in [false, true] {
        let s = session(sky);
        assert_eq!(s.audio.ambient_hum, AmbientHum::Off);
        assert_eq!(s.ambient_hum_gain(), 0.0, "sky {sky}");
    }
}

#[test]
fn auto_gives_the_level_value_and_level_a_gain_of_the_games_own() {
    let mut indoor = session(false);
    let mut outdoor = session(true);
    indoor.audio.ambient_hum = AmbientHum::Auto;
    outdoor.audio.ambient_hum = AmbientHum::Auto;
    assert_eq!(indoor.ambient_hum_gain(), AMBIENT_HUM_INDOOR);
    assert_eq!(outdoor.ambient_hum_gain(), AMBIENT_HUM_SKY);
    assert_eq!((AMBIENT_HUM_INDOOR, AMBIENT_HUM_SKY), (0.045, 0.012), "the values the app used to hard-code");

    for (asked, want) in [
        (0.02f32, 0.02f32),
        (0.0, 0.0),
        (-0.5, 0.0),
        (9.0, 0.2),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
    ] {
        indoor.audio.ambient_hum = AmbientHum::Level(asked);
        assert_eq!(indoor.ambient_hum_gain(), want, "Level({asked})");
    }
}

#[test]
fn the_switch_survives_replace_world_and_a_checkpoint_restore() {
    let mut s = session(false);
    s.audio.ambient_hum = AmbientHum::Auto;
    s.replace_world(room_world(true), PostProfile::CleanModern);
    assert_eq!(s.audio.ambient_hum, AmbientHum::Auto, "carried into the new world");
    assert_eq!(s.ambient_hum_gain(), AMBIENT_HUM_SKY, "and `Auto` follows the new level");

    // A checkpoint restored on a fresh session of the level (a respawn that reloads the level).
    s.audio.ambient_hum = AmbientHum::Level(0.03);
    let saved = s.capture_state();
    let mut reloaded = session(true);
    assert_eq!(reloaded.audio.ambient_hum, AmbientHum::Off);
    reloaded.restore_state(&saved);
    assert_eq!(reloaded.audio.ambient_hum, AmbientHum::Level(0.03));
}
