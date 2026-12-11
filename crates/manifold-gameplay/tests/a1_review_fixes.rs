//! Review fixes of the gameplay side of the score and palette: palette timing in game time,
//! dialogue choices made through the UI, checkpoint restores and level changes.

use manifold_assets::{AssetRegistry, starter_euclidean_blueprint};
use manifold_audio::AudioEngine;
use manifold_core::view::PostProfile;
use manifold_core::world::EventRuleDef;
use manifold_gameplay::{
    AudioEmitterDef, GameEvent, GameSession, LevelManager, ManagedGame, ManifoldGame, PlayerInput, StandardGame,
};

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
        .with_center(|ac| {
            ac.load_palette_toml("[sounds.zap]\nclips = [\"ui_click_confirm\"]\nmin_gap = 0.1\n", "test").unwrap()
        })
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

// Finding 8: a checkpoint restore or respawn in the same level re-enters the level's music
// state and puts the session's audio (emitters, combat timer) back to the checkpoint's.
const RESPAWN_SCORE: &str = r#"
[states.explore]
track = "@level"
[states.defeat]
track = "track_victory_horizon_theme"
"#;

fn state(audio: &AudioEngine) -> Option<String> {
    audio.with_center(|ac| ac.music_state().map(str::to_string)).unwrap()
}

#[test]
fn a_respawn_in_the_same_level_re_enters_the_level_state() {
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(RESPAWN_SCORE, "test").unwrap()).unwrap();
    let mut game = ManagedGame::new(LevelManager::builtin_starter());
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("explore"));
    let level = game.manager.current_level().id.clone();
    // Caught: the game plays its defeat music, then the automatic respawn happens 2.5 s later.
    game.manager.session_mut().request_music_state("defeat");
    game.manager.process_events(&[GameEvent::PlayerCaught { by_actor_id: "hunter".into() }], 0.016);
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("defeat"));
    game.manager.process_events(&[], 3.0);
    assert_eq!(game.manager.current_level().id, level, "respawned in the same level");
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("explore"), "the respawn re-enters the level's state");
}

#[test]
fn a_checkpoint_restore_puts_back_the_session_audio() {
    let mut game = ManagedGame::new(LevelManager::builtin_starter());
    let input = PlayerInput::default();
    let s = game.manager.session_mut();
    s.player.health = 40.0;
    s.step(&input, 0.016);
    game.manager.save_checkpoint();
    let s = game.manager.session_mut();
    s.add_audio_emitter(AudioEmitterDef {
        id: "radio".into(),
        cell: s.player.pose.cell,
        pos: [0.5, 0.5, 0.0],
        sound: "track_marble_classical_arp".into(),
        gain: 1.0,
        radius: 4.0,
        ..AudioEmitterDef::default()
    });
    s.player.health = 100.0;
    s.step(&input, 0.016);
    assert!(game.manager.restore_checkpoint().unwrap());
    let s = game.manager.session_mut();
    assert!(s.audio_emitters().is_empty(), "an emitter added after the checkpoint is gone");
    s.step(&input, 0.016);
    assert_eq!(s.player.health, 40.0);
    assert_eq!(s.audio_param("combat"), Some(0.0), "restoring to a lower health is not combat");
}

// Finding 9: the new level's configured start state wins over a request carried over from the
// old level's last frame.
#[test]
fn a_configured_level_state_wins_over_a_request_from_the_old_level() {
    let mut game = ManagedGame::new(LevelManager::builtin_starter());
    let next = {
        let m = &game.manager;
        m.current_level().next_level.clone().unwrap_or_else(|| m.levels()[1].id.clone())
    };
    let score = format!(
        "[states.explore]\ntrack = \"@level\"\n[states.victory]\ntrack = \"track_victory_horizon_theme\"\n[levels.{next}]\nstate = \"explore\"\n"
    );
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(&score, "test").unwrap()).unwrap();
    game.sync_audio(&audio);
    // An exit rule asks for the victory music in the frame the player leaves.
    game.manager.session_mut().request_music_state("victory");
    game.manager.process_events(&[GameEvent::ExitReached { cell: 0, edge: 0 }], 0.016);
    assert_eq!(game.manager.current_level().id, next);
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("explore"), "[levels.{next}] state wins");
    let log = audio.with_center(|ac| ac.music_transition_log()).unwrap();
    assert!(!log.iter().any(|(_, s)| s == "victory"), "the overridden request never played: {log:?}");
}
