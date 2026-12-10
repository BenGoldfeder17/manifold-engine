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

// Finding 3: a dialogue choice clicked in the UI (`select_dialogue_choice`, outside `step`)
// reaches score event bindings like one taken with the interact key.
const CHOICE_SCORE: &str = r#"
[parameters.chose]
[parameters.quest]
[[bindings]]
event = "npc_dialogue_choice"
set_param = "chose"
value = 1.0
[[bindings]]
event = "quest_started"
set_param = "quest"
value = 1.0
"#;

fn session_with_talker() -> GameSession {
    let mut s = session_with_rules(Vec::new());
    let p = s.player.pose;
    let def: manifold_core::world::NpcSpawnDef = toml::from_str(&format!(
        r#"
id = "sage"
name = "Sage"
mesh_asset = "npc_guard"
pose = {{ cell = {}, x = {}, y = {}, yaw = 0.0 }}
[[dialogue]]
id = "root"
text = "Help me?"
[[dialogue.choices]]
label = "Yes"
actions = [{{ type = "start_quest", quest_id = "q1", title = "Q", objective = "O" }}]
"#,
        p.cell,
        p.x + 0.3,
        p.y
    ))
    .unwrap();
    s.spawn_npc(&def);
    s
}

#[test]
fn a_dialogue_choice_clicked_in_the_ui_reaches_event_bindings() {
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(CHOICE_SCORE, "test").unwrap()).unwrap();
    let mut game = StandardGame::new("t", session_with_talker());
    assert!(game.session.open_npc_dialogue("sage", None));
    let events = game.session.select_dialogue_choice(0);
    assert!(!events.is_empty(), "the choice produced events");
    game.sync_audio(&audio);
    let p = audio.with_center(|ac| ac.parameters()).unwrap();
    assert_eq!(p["chose"], 1.0, "npc_dialogue_choice binding: {p:?}");
    assert_eq!(p["quest"], 1.0, "quest_started raised by the choice: {p:?}");
}
