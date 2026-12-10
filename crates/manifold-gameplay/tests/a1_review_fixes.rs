//! Review fixes of the gameplay side of the score and palette: palette timing in game time,
//! dialogue choices made through the UI, checkpoint restores and level changes.

use manifold_assets::{AssetRegistry, starter_euclidean_blueprint};
use manifold_audio::AudioEngine;
use manifold_core::view::PostProfile;
use manifold_core::world::EventRuleDef;
use manifold_gameplay::{GameSession, ManifoldGame, PlayerInput, StandardGame};

fn session_with_rules(rules: Vec<EventRuleDef>) -> GameSession {
    let mut bp = starter_euclidean_blueprint();
    bp.rules.extend(rules);
    let world = bp.compile().unwrap();
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn voices(audio: &AudioEngine) -> usize {
    audio.with_center(|ac| ac.inspect().active_voices).unwrap()
}

// Finding 7: `min_gap` is timed in game time, so it works with an engine that renders nothing.
#[test]
fn palette_min_gap_follows_game_time_with_a_silent_engine() {
    let audio = AudioEngine::silent();
    audio
        .with_center(|ac| ac.load_palette_toml("[sounds.zap]\nclips = [\"ui_click_confirm\"]\nmin_gap = 0.1\n", "test").unwrap())
        .unwrap();
    let mut game = StandardGame::new("t", session_with_rules(Vec::new()));
    game.session.play_sound_event("zap", 1.0);
    game.sync_audio(&audio);
    assert_eq!(voices(&audio), 1);
    // 50 ms of game time later: inside the gap.
    game.session.step(&PlayerInput::default(), 0.05);
    game.session.play_sound_event("zap", 1.0);
    game.sync_audio(&audio);
    assert_eq!(voices(&audio), 1, "a retrigger inside min_gap is dropped");
    // 200 ms of game time later: outside it, although no audio was rendered.
    for _ in 0..3 {
        game.session.step(&PlayerInput::default(), 0.05);
    }
    game.session.play_sound_event("zap", 1.0);
    game.sync_audio(&audio);
    assert_eq!(voices(&audio), 2, "a retrigger after min_gap of game time plays");
}
