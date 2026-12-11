//! Sounds made in memory are registered from the session (#82): `GameSession::register_sound`
//! queues the sound and the next audio sync registers it before that sync's other requests, in
//! the default `ManifoldGame::sync_audio` and in `LevelManager`'s flush.

use manifold_assets::AssetRegistry;
use manifold_audio::{AudioBus, AudioCenter, AudioClip, AudioEngine};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_gameplay::{
    AudioEmitterDef, GameSession, LevelDescriptor, LevelManager, LevelSource, ManifoldGame, session_audio,
};

const SR: u32 = 22_050;

/// A 6 x 1 room called `name` with the player at the west end.
fn blueprint(name: &str) -> LevelBlueprint {
    let toml = format!(
        r#"
name = "{name}"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 6
depth = 1
"#
    );
    LevelBlueprint::from_toml_str(&toml).unwrap()
}

fn session() -> GameSession {
    GameSession::new(blueprint("room").compile().unwrap(), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// A 0.2 s sine at `hz`, made in memory.
fn sine(hz: f32) -> AudioClip {
    let n = (SR as f32 * 0.2) as usize;
    AudioClip::from_mono((0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect(), SR)
}

/// The smallest game: the session and the default `sync_audio`.
struct Game(GameSession);

impl ManifoldGame for Game {
    fn title(&self) -> &str {
        "register_sound"
    }
    fn session(&self) -> &GameSession {
        &self.0
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.0
    }
}

fn voices(engine: &AudioEngine) -> usize {
    engine.with_center(|ac| ac.inspect().active_voices).unwrap()
}

/// Registers `game_purr`, lets `play` queue a sound with it in the same frame, syncs once and
/// returns how many voices the sync started and the center's runtime warnings.
fn same_frame(play: impl FnOnce(&mut GameSession)) -> (usize, Vec<String>) {
    let engine = AudioEngine::silent();
    let mut game = Game(session());
    let s = game.session_mut();
    s.register_sound("game_purr", sine(220.0), AudioBus::Sfx, false);
    play(s);
    let before = voices(&engine);
    game.sync_audio(&engine);
    let entry = engine.with_center(|ac| ac.entry("game_purr").cloned()).unwrap();
    let entry = entry.expect("the sync registered the sound");
    assert_eq!((entry.bus, entry.looping), (AudioBus::Sfx, false));
    let warnings = engine.with_center(|ac| ac.runtime_warnings().to_vec()).unwrap();
    (voices(&engine) - before, warnings)
}

#[test]
fn registered_in_the_session_plays_in_the_same_frame() {
    // The legacy positional queue (`play_sfx_at`), played before the score work.
    let (started, warnings) = same_frame(|s| {
        let cell = s.player.pose.cell;
        assert!(s.play_sfx_at(cell, [0.8, 0.5, 0.0], "game_purr", 1.0));
    });
    assert_eq!(started, 1, "play_sfx_at started one voice");
    assert!(warnings.is_empty(), "{warnings:?}");

    // The command path (`play_sound_event_at`).
    let (started, warnings) = same_frame(|s| {
        let cell = s.player.pose.cell;
        assert!(s.play_sound_event_at(cell, [0.8, 0.5, 0.0], "game_purr", 1.0));
    });
    assert_eq!(started, 1, "play_sound_event_at started one voice");
    assert!(warnings.is_empty(), "{warnings:?}");

    // An emitter naming the sound in the same frame is not "unknown".
    let engine = AudioEngine::silent();
    let mut game = Game(session());
    let s = game.session_mut();
    s.register_sound("game_hum", sine(110.0), AudioBus::Ambience, true);
    let cell = s.player.pose.cell;
    s.add_audio_emitter(AudioEmitterDef {
        id: "hum".into(),
        cell,
        sound: "game_hum".into(),
        ..AudioEmitterDef::default()
    });
    game.sync_audio(&engine);
    let (status, warnings) = engine.with_center(|ac| (ac.emitter_status(), ac.runtime_warnings().to_vec())).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(status.len(), 1, "the emitter plays: {status:?}");

    // A game's own sync that calls only `apply_session_score_audio` registers first too.
    let mut ac = AudioCenter::builtin_starter(SR);
    let mut s = session();
    s.register_sound("game_chirp", sine(880.0), AudioBus::Sfx, false);
    let cell = s.player.pose.cell;
    assert!(s.play_sound_event_at(cell, [0.8, 0.5, 0.0], "game_chirp", 1.0));
    s.add_audio_emitter(AudioEmitterDef {
        id: "chirp".into(),
        cell,
        sound: "game_chirp".into(),
        ..AudioEmitterDef::default()
    });
    let before = ac.inspect().active_voices;
    let inputs = session_audio::audio_frame_inputs_from_center(&s, &ac);
    session_audio::apply_session_score_audio(&mut s, &mut ac, &inputs);
    assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());
    assert_eq!(ac.inspect().active_voices, before + 1, "the sound event played");
    assert_eq!(ac.emitter_status().len(), 1, "the emitter plays");

    // Registering again replaces without a new id, and the queue holds one entry per slug.
    let id = engine.with_center(|ac| ac.clip_id("game_hum")).unwrap();
    let s = game.session_mut();
    for hz in [120.0, 130.0, 140.0] {
        s.register_sound("game_hum", sine(hz), AudioBus::Ambience, true);
    }
    let n = engine.with_center(|ac| ac.entries().len()).unwrap();
    game.sync_audio(&engine);
    assert_eq!(engine.with_center(|ac| ac.clip_id("game_hum")).unwrap(), id);
    assert_eq!(engine.with_center(|ac| ac.entries().len()).unwrap(), n);
}

/// Two rooms "a" -> "b" from inline blueprints.
fn two_level_manager() -> LevelManager {
    let desc = |id: &str, next: Option<&str>, bp| LevelDescriptor {
        id: id.into(),
        title: id.into(),
        description: String::new(),
        geometry_mode: manifold_core::world::GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: next.map(str::to_string),
        source: LevelSource::InlineBlueprint(Box::new(bp)),
    };
    LevelManager::from_descriptors(
        "test",
        AssetRegistry::builtin_starter(),
        vec![desc("a", Some("b"), blueprint("a")), desc("b", None, blueprint("b"))],
        Some("a"),
        true,
    )
    .expect("levels compile")
}

#[test]
fn level_manager_applies_and_keeps_registrations() {
    let mut mgr = two_level_manager();
    let mut ac = AudioCenter::builtin_starter(SR);
    mgr.session_mut().register_sound("game_one", sine(220.0), AudioBus::Sfx, false);
    mgr.flush_audio_center(&mut ac);
    assert!(ac.entry("game_one").is_some(), "registered by the flush");

    // Registered in a frame whose events load the next level (the session is replaced).
    mgr.session_mut().register_sound("game_two", sine(330.0), AudioBus::Sfx, false);
    mgr.session_mut().queued_load_level = Some("b".into());
    mgr.process_events(&[], 1.0 / 60.0);
    assert_eq!(mgr.current_level().id, "b", "the level changed");
    mgr.flush_audio_center(&mut ac);
    assert!(ac.entry("game_two").is_some(), "kept across the level change");
    assert!(ac.entry("game_one").is_some(), "the Audio Center keeps earlier sounds");
    let before = ac.inspect().active_voices;
    assert!(ac.play_sfx("game_two", 0.0, 0.0, 1.0));
    assert_eq!(ac.inspect().active_voices, before + 1);
}

#[test]
fn empty_slug_is_refused_with_a_warning() {
    let engine = AudioEngine::silent();
    let mut game = Game(session());
    let n = engine.with_center(|ac| ac.entries().len()).unwrap();
    let s = game.session_mut();
    let w0 = s.setup_warnings.len();
    s.register_sound("", sine(220.0), AudioBus::Sfx, false);
    let zero_rate = AudioClip { samples_left: vec![0.1; 100], samples_right: vec![0.1; 100], sample_rate: 0 };
    s.register_sound("game_zero_rate", zero_rate, AudioBus::Sfx, false);
    let mut nan = sine(220.0);
    nan.samples_left[5] = f32::NAN;
    s.register_sound("game_nan", nan, AudioBus::Sfx, false);
    s.register_sound("game_empty", AudioClip::from_mono(Vec::new(), SR), AudioBus::Sfx, false);
    let w = &s.setup_warnings[w0..];
    assert_eq!(w.len(), 4, "{w:?}");
    for (warning, slug) in w.iter().zip(["", "game_zero_rate", "game_nan", "game_empty"]) {
        assert!(warning.contains(&format!("'{slug}'")), "names '{slug}': {warning}");
    }
    game.sync_audio(&engine);
    let (m, warnings) = engine.with_center(|ac| (ac.entries().len(), ac.runtime_warnings().to_vec())).unwrap();
    assert_eq!(m, n, "nothing was queued or registered");
    assert!(warnings.is_empty(), "the Audio Center saw nothing: {warnings:?}");
}
