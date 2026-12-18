//! Issue 168: `GameSession::register_sound_with` takes gain, pitch variation and rolloff
//! (`SoundOptions`), says why a sound was refused, and every registration can be inspected
//! with `GameSession::sound_registrations` without an `AudioCenter`. The rolloff also sets how
//! far `play_sfx_at` / `play_sound_event_at` carry and how emitters of the sound fade.

use manifold_assets::AssetRegistry;
use manifold_audio::{AudioBus, AudioCenter, AudioClip, DEFAULT_ROLLOFF, SoundOptions, audible_distance};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_gameplay::{
    AudioEmitterDef, GameSession, LevelDescriptor, LevelManager, LevelSource, MAX_SFX_RANGE, session_audio,
};

const SR: u32 = 22_050;

/// A `w` x 1 open-sky hall; the player stands in its west cell.
fn hall(w: u32) -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let cells = (0..w).map(|x| r.at(x, 0)).collect();
    (b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() }), cells)
}

fn session(w: u32) -> (GameSession, Vec<CellId>) {
    let (world, cells) = hall(w);
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), cells)
}

/// A 0.2 s sine at `hz`, made in memory.
fn sine(hz: f32) -> AudioClip {
    let n = (SR as f32 * 0.2) as usize;
    AudioClip::from_mono((0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect(), SR)
}

#[test]
fn a_registration_reports_the_channels_the_sound_is_stored_with() {
    // A stereo clip whose two channels are identical is stored as mono (`AudioClip::compact`,
    // #167), so its record says 1 channel, as the Audio Center holds it; real stereo stays 2.
    let (mut s, _) = session(1);
    let same = AudioClip::from_stereo(vec![0.25; 100], vec![0.25; 100], 48_000);
    s.register_sound_with("twin", same, SoundOptions::new(AudioBus::Sfx, false)).unwrap();
    s.register_sound("wide", AudioClip::from_stereo(vec![0.25; 100], vec![-0.25; 100], 48_000), AudioBus::Sfx, false);
    let twin = s.sound_registration("twin").unwrap();
    assert_eq!((twin.frames, twin.channels, twin.sample_rate), (100, 1, 48_000));
    assert_eq!(s.sound_registration("wide").unwrap().channels, 2);
    let mut ac = AudioCenter::new(48_000);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert_eq!(ac.clip("twin").map(|c| c.channels()), Some(1), "what the record says is what is stored");
    assert_eq!(ac.clip("wide").map(|c| c.channels()), Some(2));
}

#[test]
fn registrations_are_listed_without_an_audio_center() {
    let (mut s, _) = session(3);
    assert!(s.sound_registrations().is_empty());
    let opts = SoundOptions::new(AudioBus::Ambience, true).with_gain(0.6).with_pitch_variance(0.1).with_rolloff(0.05);
    s.register_sound_with("wind", sine(110.0), opts.clone()).expect("accepted");
    s.register_sound("chime", sine(880.0), AudioBus::Ui, false);

    let regs = s.sound_registrations();
    assert_eq!(regs.iter().map(|r| r.slug.as_str()).collect::<Vec<_>>(), ["wind", "chime"]);
    let wind = s.sound_registration("wind").expect("wind");
    assert_eq!(wind.options, opts);
    assert_eq!((wind.frames, wind.channels, wind.sample_rate), (4_410, 1, SR));
    assert!((wind.duration_secs - 0.2).abs() < 1e-6);
    assert!(wind.queued);
    let chime = s.sound_registration("chime").expect("chime");
    assert_eq!(chime.options, SoundOptions::new(AudioBus::Ui, false), "register_sound keeps its defaults");

    // Registering a slug again replaces its record in place.
    let stereo = AudioClip::from_stereo(vec![0.1; 100], vec![-0.1; 100], 48_000);
    s.register_sound_with("wind", stereo, SoundOptions::new(AudioBus::Sfx, false)).unwrap();
    assert_eq!(s.sound_registrations().len(), 2);
    assert_eq!(s.sound_registrations()[0].slug, "wind", "keeps its place");
    let wind = s.sound_registration("wind").unwrap();
    assert_eq!((wind.frames, wind.channels, wind.sample_rate), (100, 2, 48_000));
    assert_eq!(wind.options.rolloff, None);

    // The sync registers them with their options and flips `queued`.
    let mut ac = AudioCenter::builtin_starter(SR);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert!(s.sound_registrations().iter().all(|r| !r.queued), "{:?}", s.sound_registrations());
    assert_eq!(ac.entry("chime").map(|e| (e.bus, e.default_gain)), Some((AudioBus::Ui, 1.0)));
    assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());
}

#[test]
fn a_refused_sound_returns_the_reason_and_is_not_listed() {
    let (mut s, _) = session(3);
    let w0 = s.setup_warnings.len();
    let err = s.register_sound_with("loud", sine(220.0), SoundOptions::default().with_gain(-1.0)).unwrap_err();
    assert!(err.starts_with("sound 'loud' not registered: ") && err.contains("gain"), "{err}");
    let err = s.register_sound_with("", sine(220.0), SoundOptions::default()).unwrap_err();
    assert!(err.contains("the slug is empty"), "{err}");
    assert_eq!(
        &s.setup_warnings[w0..],
        [
            "sound 'loud' not registered: gain -1 is not a finite number >= 0",
            "sound '' not registered: the slug is empty"
        ]
    );
    assert!(s.sound_registrations().is_empty());

    let mut ac = AudioCenter::builtin_starter(SR);
    let n = ac.entries().len();
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert_eq!(ac.entries().len(), n, "nothing was queued");
}

#[test]
fn the_options_reach_the_audio_center() {
    let (mut s, _) = session(3);
    let opts = SoundOptions::default().with_gain(0.5).with_pitch_variance(0.2).with_rolloff(0.01);
    s.register_sound_with("bell", sine(660.0), opts).unwrap();
    let mut ac = AudioCenter::builtin_starter(SR);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    let e = ac.entry("bell").expect("registered");
    assert_eq!((e.default_gain, e.pitch_variance, e.bus, e.looping), (0.5, 0.2, AudioBus::Sfx, false));
    assert_eq!(ac.sound_rolloff("bell"), 0.01);
}

#[test]
fn records_survive_replace_world_and_level_loads() {
    let (mut s, _) = session(3);
    s.register_sound_with("synced", sine(220.0), SoundOptions::default().with_rolloff(0.1)).unwrap();
    let mut ac = AudioCenter::builtin_starter(SR);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    s.register_sound_with("waiting", sine(330.0), SoundOptions::default().with_gain(0.3)).unwrap();
    s.replace_world(hall(5).0, PostProfile::CleanModern);
    // A sound registered after the swap comes after the carried ones.
    s.register_sound("after", sine(440.0), AudioBus::Sfx, false);
    let listed: Vec<_> = s.sound_registrations().iter().map(|r| (r.slug.as_str(), r.queued)).collect();
    assert_eq!(listed, [("synced", false), ("waiting", true), ("after", true)]);
    assert_eq!(s.sound_registration("synced").unwrap().options.rolloff, Some(0.1));
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert!(ac.entry("waiting").is_some() && ac.entry("after").is_some());

    // A LevelManager level load and a respawn keep the records.
    let bp = |name: &str| {
        let toml = format!(
            "name = \"{name}\"\ngeometry_mode = \"euclidean\"\n[spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
             [[rooms]]\nid = \"r\"\nwidth = 4\ndepth = 1\n"
        );
        LevelBlueprint::from_toml_str(&toml).unwrap()
    };
    let desc = |id: &str, next: Option<&str>| LevelDescriptor {
        id: id.into(),
        title: id.into(),
        description: String::new(),
        geometry_mode: manifold_core::world::GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: next.map(str::to_string),
        source: LevelSource::InlineBlueprint(Box::new(bp(id))),
    };
    let mut mgr = LevelManager::from_descriptors(
        "test",
        AssetRegistry::builtin_starter(),
        vec![desc("a", Some("b")), desc("b", None)],
        Some("a"),
        true,
    )
    .expect("levels compile");
    let mut ac = AudioCenter::builtin_starter(SR);
    mgr.session_mut().register_sound_with("far_horn", sine(150.0), SoundOptions::default().with_rolloff(0.02)).unwrap();
    mgr.flush_audio_center(&mut ac);
    // Registered in the frame whose events load the next level.
    mgr.session_mut().register_sound_with("late", sine(250.0), SoundOptions::default().with_gain(0.8)).unwrap();
    mgr.session_mut().queued_load_level = Some("b".into());
    mgr.process_events(&[], 1.0 / 60.0);
    assert_eq!(mgr.current_level().id, "b");
    let slugs: Vec<_> = mgr.session().sound_registrations().iter().map(|r| r.slug.clone()).collect();
    assert_eq!(slugs, ["far_horn", "late"]);
    assert_eq!(mgr.session().sound_registration("far_horn").unwrap().options.rolloff, Some(0.02));
    mgr.flush_audio_center(&mut ac);
    assert_eq!(ac.entry("late").map(|e| e.default_gain), Some(0.8), "registered after the level change");
    assert!(mgr.respawn().unwrap());
    assert_eq!(mgr.session().sound_registrations().len(), 2, "kept by the respawn");
    mgr.reload_current_level().unwrap();
    assert_eq!(mgr.session().sound_registrations().len(), 2, "kept by a reload");
}

#[test]
fn the_rolloff_and_gain_set_the_hearing_range() {
    let (mut s, cells) = session(40);
    s.register_sound_with("far_horn", sine(150.0), SoundOptions::default().with_rolloff(0.05)).unwrap();
    s.register_sound_with("faint", sine(150.0), SoundOptions::default().with_gain(0.25)).unwrap();
    s.register_sound("plain", sine(150.0), AudioBus::Sfx, false);

    assert_eq!(s.sound_hearing_range("plain", 1.0), audible_distance(1.0));
    assert_eq!(s.sound_hearing_range("not_registered", 1.0), audible_distance(1.0));
    assert_eq!(s.sound_hearing_range("far_horn", 1.0), MAX_SFX_RANGE, "about 71 cells, capped");
    assert_eq!(s.sound_hearing_range("faint", 1.0), audible_distance(0.25));
    assert_eq!(s.sound_hearing_range("faint", 4.0), audible_distance(1.0), "the entry gain times the play gain");

    // 35 cells away: past the default reach (about 27 cells at gain 1), within the low rolloff's.
    let far = cells[35];
    assert!(!s.play_sfx_at(far, [0.5, 0.5, 0.0], "plain", 1.0));
    assert!(s.play_sfx_at(far, [0.5, 0.5, 0.0], "far_horn", 1.0));
    assert!(!s.play_sound_event_at(far, [0.5, 0.5, 0.0], "plain", 1.0));
    assert!(s.play_sound_event_at(far, [0.5, 0.5, 0.0], "far_horn", 1.0));
    // 20 cells away: within the default reach, past a quarter-gain sound's (about 13 cells).
    let mid = cells[20];
    assert!(s.play_sfx_at(mid, [0.5, 0.5, 0.0], "plain", 1.0));
    assert!(!s.play_sfx_at(mid, [0.5, 0.5, 0.0], "faint", 1.0));
}

#[test]
fn emitters_fade_with_the_registered_rolloff() {
    let (mut s, cells) = session(8);
    s.register_sound("hum", sine(110.0), AudioBus::Ambience, true);
    s.register_sound_with("hum_far", sine(110.0), SoundOptions::new(AudioBus::Ambience, true).with_rolloff(0.05))
        .unwrap();
    s.register_sound_with("hum_flat", sine(110.0), SoundOptions::new(AudioBus::Ambience, true).with_rolloff(0.0))
        .unwrap();
    for sound in ["hum", "hum_far", "hum_flat"] {
        s.add_audio_emitter(AudioEmitterDef {
            id: sound.into(),
            cell: cells[5],
            pos: [0.5, 0.5, 0.0],
            sound: sound.into(),
            ..AudioEmitterDef::default()
        });
    }
    let frames = s.audio_emitter_frames(false, &|_| false);
    let gain = |id: &str| frames.iter().find(|f| f.id == id).unwrap().gain;
    // The distance the default rolloff saw, from its gain.
    let d2 = (1.0 / gain("hum") - 1.0) / DEFAULT_ROLLOFF;
    assert!((d2.sqrt() - 5.0).abs() < 0.1, "about 5 cells: {}", d2.sqrt());
    assert!((gain("hum_far") - 1.0 / (1.0 + 0.05 * d2)).abs() < 1e-4, "{}", gain("hum_far"));
    assert_eq!(gain("hum_flat"), 1.0, "rolloff 0 does not fade");
}
