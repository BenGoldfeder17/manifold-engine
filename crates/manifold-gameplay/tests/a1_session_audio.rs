//! Part 10 (and the gameplay ends of 5 and 7): game code and blueprint rules drive the Audio
//! Center's score through `GameSession` and `sync_audio`, headlessly.

use manifold_assets::{AssetRegistry, starter_euclidean_blueprint, starter_non_euclidean_blueprint};
use manifold_audio::AudioEngine;
use manifold_core::view::{PostProfile, SoundAt, SoundKind, hear};
use manifold_core::world::{EdgeKind, EventRuleDef, NpcSpawnDef, Pose, RuleAction};
use manifold_gameplay::{
    AudioEmitterDef, GameEvent, GameSession, LevelManager, ManagedGame, ManifoldGame, PlayerInput,
    StandardGame,
};

/// A score over the built-in (synthesized) music tracks, so it works with `AudioEngine::silent()`.
const SCORE: &str = r#"
[parameters.intensity]
[parameters.boss_near]

[states.explore]
track = "@level"
[states.combat]
layers = [
  { clip = "track_chase_tension_percussion" },
  { clip = "track_boss_anomaly_overdrive", param = "intensity", curve = [[0.3, 0.0], [0.6, 1.0]] },
]
[states.crypt]
track = "track_arcane_cathedral_choir"

[stingers.hit]
clip = "track_victory_horizon_theme"

[[bindings]]
zone = 7
state = "crypt"

[[bindings]]
near_npc = "warden"
radius = 3.0
proximity_param = "boss_near"

[[bindings]]
event = "player_fired"
set_param = "intensity"
value = 0.9

[levels.scifi_reactor_station]
state = "combat"
"#;

fn engine_with_score() -> AudioEngine {
    let audio = AudioEngine::silent();
    audio.with_center(|ac| ac.load_score_toml(SCORE, "test").unwrap()).unwrap();
    audio
}

fn session_with_rules(rules: Vec<EventRuleDef>) -> GameSession {
    let mut bp = starter_euclidean_blueprint();
    bp.rules.extend(rules);
    let world = bp.compile().unwrap();
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

#[test]
fn blueprint_rule_actions_reach_the_audio_center_through_sync_audio() {
    // The new actions parse from blueprint TOML (snake_case `type` tags).
    let rule: EventRuleDef = toml::from_str(
        r#"
id = "music_on_start"
when = { type = "on_level_start" }
actions = [
  { type = "set_music_state", state = "combat" },
  { type = "set_audio_param", param = "intensity", value = 0.7 },
  { type = "play_stinger", stinger = "hit" },
]
"#,
    )
    .unwrap();
    assert_eq!(rule.actions[0], RuleAction::SetMusicState { state: "combat".into() });
    let mut game = StandardGame::new("t", session_with_rules(vec![rule]));
    let audio = engine_with_score();
    let voices_before = audio.with_center(|ac| ac.inspect().active_voices).unwrap();
    game.session.step(&PlayerInput::default(), 0.016);
    assert_eq!(game.session.audio_param("intensity"), Some(0.7), "the session mirrors what it set");
    game.sync_audio(&audio);
    let st = audio.with_center(|ac| ac.inspect()).unwrap();
    assert_eq!(st.music_state.as_deref(), Some("combat"));
    assert!((st.parameters["intensity"] - 0.7).abs() < 1e-6);
    assert_eq!(st.active_voices, voices_before + 1, "the stinger plays");
    assert!(st.warnings.is_empty(), "{:?}", st.warnings);
    // Unknown names become warnings, not panics.
    game.session.request_music_state("combt");
    game.sync_audio(&audio);
    let w = audio.with_center(|ac| ac.runtime_warnings().to_vec()).unwrap();
    assert!(w.iter().any(|w| w.contains("did you mean 'combat'")), "{w:?}");
}

#[test]
fn game_code_api_events_and_builtin_parameters() {
    let mut game = StandardGame::new("t", session_with_rules(Vec::new()));
    let audio = engine_with_score();
    game.session.set_music_state_now("crypt", 0.0);
    game.session.fire_stinger("hit");
    game.session.play_sound_event("track_victory_horizon_theme", 0.5);
    game.sync_audio(&audio);
    assert_eq!(audio.with_center(|ac| ac.music_state().map(str::to_string)).unwrap().as_deref(), Some("crypt"));

    // Firing is a game event: the score's event binding sets intensity, and `combat` rises.
    game.session.player.health = 50.0;
    let out = game.session.step(&PlayerInput { fire: true, ..PlayerInput::default() }, 0.05);
    assert!(out.events.contains(&GameEvent::PlayerFired));
    game.sync_audio(&audio);
    let p = audio.with_center(|ac| ac.parameters()).unwrap();
    assert!((p["intensity"] - 0.9).abs() < 1e-6, "{p:?}");
    assert_eq!(p["combat"], 1.0);
    assert!((p["health"] - 0.5).abs() < 1e-6);
    assert!(p["level_time"] > 0.0);
    assert_eq!(game.session.audio_param("combat"), Some(1.0));
}

#[test]
fn zone_and_proximity_bindings_follow_the_player() {
    let mut game = StandardGame::new("t", session_with_rules(Vec::new()));
    let audio = engine_with_score();
    game.sync_audio(&audio);
    assert_eq!(audio.with_center(|ac| ac.music_state().map(str::to_string)).unwrap().as_deref(), Some("explore"));
    let cell = game.session.player.pose.cell;
    game.session.world.cell_mut(cell).zone = 7;
    game.sync_audio(&audio);
    assert_eq!(audio.with_center(|ac| ac.music_state().map(str::to_string)).unwrap().as_deref(), Some("crypt"));
    game.session.world.cell_mut(cell).zone = 0;
    game.sync_audio(&audio);
    assert_eq!(audio.with_center(|ac| ac.music_state().map(str::to_string)).unwrap().as_deref(), Some("explore"));

    // An NPC 0.3 cells away, binding radius 3: closeness 0.9.
    let p = game.session.player.pose;
    let def: NpcSpawnDef = toml::from_str(&format!(
        "id = \"warden\"\nname = \"Warden\"\nmesh_asset = \"npc_guard\"\npose = {{ cell = {}, x = {}, y = {}, yaw = 0.0 }}\n",
        p.cell,
        p.x + 0.3,
        p.y
    ))
    .unwrap();
    game.session.spawn_npc(&def);
    game.sync_audio(&audio);
    let near = audio.with_center(|ac| ac.param("boss_near")).unwrap().unwrap();
    assert!((near - 0.9).abs() < 0.02, "closeness {near}");
    game.session.npcs.iter_mut().for_each(|n| n.alive = false);
    game.sync_audio(&audio);
    assert_eq!(audio.with_center(|ac| ac.param("boss_near")).unwrap(), Some(0.0));
}

#[test]
fn level_manager_enters_per_level_states_and_keeps_requests_across_a_load() {
    let audio = engine_with_score();
    let mut game = ManagedGame::new(LevelManager::builtin_starter());
    game.sync_audio(&audio);
    let state = |a: &AudioEngine| a.with_center(|ac| ac.music_state().map(str::to_string)).unwrap();
    assert_eq!(state(&audio).as_deref(), Some("explore"));
    assert_eq!(
        audio.with_center(|ac| ac.inspect().active_music_track).unwrap().as_deref(),
        Some("track_aether_ambient_synth"),
        "the playlist's music_track plays through @level"
    );
    game.manager.load_level("scifi_reactor_station").unwrap();
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("combat"), "[levels.scifi_reactor_station]");

    // A request queued in the frame the level changes is not lost with the old session.
    game.manager.session_mut().request_music_state("crypt");
    game.manager.session_mut().set_audio_param("intensity", 0.4);
    game.manager.process_events(&[GameEvent::ExitReached { cell: 0, edge: 0 }], 0.016);
    game.sync_audio(&audio);
    assert_eq!(state(&audio).as_deref(), Some("crypt"));
    assert!((audio.with_center(|ac| ac.param("intensity")).unwrap().unwrap() - 0.4).abs() < 1e-6);
}

#[test]
fn emitters_are_heard_through_portals_and_fade_with_distance() {
    let world = starter_non_euclidean_blueprint().compile().unwrap();
    // A mirror (flip) portal: put the player on one side and the emitter on the other.
    let (from, to) = (0..world.len() as u32)
        .find_map(|c| {
            world.cell(c).edges.iter().find(|e| e.flip && e.kind != EdgeKind::Wall).map(|e| (c, e.to))
        })
        .expect("the non-Euclidean starter has a mirror portal");
    let mut session = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    session.player.pose = Pose::new(from, 0.5, 0.5, 0.0);
    let expected = hear(
        &session.world,
        &session.player.pose,
        &SoundAt { kind: SoundKind::ImpactKnock, cell: to, pos: [0.5, 0.5], gain: 1.0 },
        10,
    )
    .expect("audible through the portal");
    session.add_audio_emitter(AudioEmitterDef {
        id: "radio".into(),
        cell: to,
        pos: [0.5, 0.5, 0.4],
        sound: "track_marble_classical_arp".into(),
        gain: 1.0,
        radius: 4.0,
        ..AudioEmitterDef::default()
    });
    let mut game = StandardGame::new("t", session);
    let audio = AudioEngine::silent();
    game.sync_audio(&audio);
    let frames = game.session.audio_emitter_frames(false, &|_| true);
    assert_eq!(frames.len(), 1);
    assert!((frames[0].pan - expected.pan).abs() < 1e-6);
    let want = 1.0 / (1.0 + 0.35 * expected.distance * expected.distance);
    assert!((frames[0].gain - want).abs() < 1e-6, "{} vs {want}", frames[0].gain);
    // The emitter loops in the mix (nothing else plays: no music state track, no hum), on its
    // clip's bus.
    let rms_with_music_bus = |vol: f32| {
        audio
            .with_center(|ac| {
                ac.ambient_hum_gain = 0.0;
                ac.set_bus_volume(manifold_audio::AudioBus::Music, vol);
                let mut buf = vec![0.0f32; 2 * 44_100];
                ac.render_stereo(&mut buf);
                (buf[2 * 22_050..].iter().map(|s| s * s).sum::<f32>() / (buf.len() / 2) as f32).sqrt()
            })
            .unwrap()
    };
    assert_eq!(audio.with_center(|ac| ac.inspect().active_music_track).unwrap(), None);
    let heard = rms_with_music_bus(1.0);
    assert!(heard > 0.01, "the emitter is audible: rms {heard}");
    assert_eq!(rms_with_music_bus(0.0), 0.0, "and silent when its bus is");
    audio.with_center(|ac| ac.set_bus_volume(manifold_audio::AudioBus::Music, 0.62));
    let st = audio.with_center(|ac| ac.emitter_status()).unwrap();
    assert_eq!(st[0].0, "radio");
    // Removed emitters fade out and disappear.
    assert!(game.session.remove_audio_emitter("radio"));
    for _ in 0..3 {
        game.sync_audio(&audio);
        audio.with_center(|ac| {
            let mut buf = vec![0.0f32; 2 * 4_410];
            ac.render_stereo(&mut buf);
        });
    }
    game.sync_audio(&audio);
    assert!(audio.with_center(|ac| ac.emitter_status()).unwrap().is_empty());
}

#[test]
fn without_score_or_palette_sync_audio_plays_the_queued_track_in_the_stock_explore_state() {
    // Checks state only (no audio is rendered): with the stock score, a frame with sync plays
    // the queued track in `explore` and adds no warnings or emitters. That the stock sound is
    // unchanged is proved by the reference-model tests in manifold-audio's `director` module.
    let mut game = StandardGame::new("t", session_with_rules(Vec::new()));
    let audio = AudioEngine::silent();
    game.session.queued_music = Some("track_helios_cyber_pulse".into());
    game.session.step(&PlayerInput { fire: true, ..PlayerInput::default() }, 0.05);
    game.sync_audio(&audio);
    let st = audio.with_center(|ac| ac.inspect()).unwrap();
    assert_eq!(st.active_music_track.as_deref(), Some("track_helios_cyber_pulse"));
    assert_eq!(st.music_state.as_deref(), Some("explore"));
    assert_eq!(st.score_source, "stock");
    assert!(st.warnings.is_empty());
    assert!(st.emitters.is_empty());
}
