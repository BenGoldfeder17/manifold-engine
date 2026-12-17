//! Issue 168: `AudioCenter::register_sound_with` registers a sound made in memory with its own
//! entry gain, pitch variation and distance rolloff, and says why a sound was refused;
//! `register_sound` keeps its old defaults.

use manifold_audio::{
    AudioBus, AudioCenter, AudioClip, DEFAULT_ROLLOFF, MIN_AUDIBLE_GAIN, SoundOptions, audible_distance,
    audible_distance_with,
};

const SR: u32 = 8_000;
/// Level of the constant test clip.
const DC: f32 = 0.2;

/// Unit bus volumes and no hum, so a rendered level is the voice's gain.
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    ac
}

/// A 50 ms clip holding the constant `DC`.
fn dc() -> AudioClip {
    AudioClip::from_mono(vec![DC; 400], SR)
}

/// Gain of the voice just triggered: the rendered level over the clip's level (a centred voice
/// is at -3 dB and the output is soft-clipped with tanh).
fn rendered_gain(ac: &mut AudioCenter) -> f32 {
    let mut out = vec![0.0f32; 1_000];
    ac.render_stereo(&mut out);
    out[20].atanh() / 0.5f32.sqrt() / DC
}

#[test]
fn options_set_the_entry_gain_pitch_variance_and_rolloff() {
    let mut ac = center();
    let opts = SoundOptions::new(AudioBus::Ambience, true).with_gain(0.6).with_pitch_variance(0.1).with_rolloff(0.05);
    let id = ac.register_sound_with("opt_sound", dc(), &opts).expect("registered");
    let e = ac.entry("opt_sound").unwrap();
    assert_eq!((e.clip_id, e.bus, e.looping), (id, AudioBus::Ambience, true));
    assert_eq!((e.default_gain, e.pitch_variance), (0.6, 0.1));
    assert_eq!(e.category, "game");
    assert_eq!(ac.sound_rolloff("opt_sound"), 0.05);
    assert!(ac.runtime_warnings().is_empty());

    // The old call keeps its defaults.
    let plain = ac.register_sound("plain_sound", dc(), AudioBus::Sfx, false);
    assert_eq!(plain, id + 1);
    let e = ac.entry("plain_sound").unwrap();
    assert_eq!((e.default_gain, e.pitch_variance, e.looping), (1.0, 0.0, false));
    assert_eq!(ac.sound_rolloff("plain_sound"), DEFAULT_ROLLOFF);
    assert_eq!(ac.sound_rolloff("no_such_sound"), DEFAULT_ROLLOFF);
    assert_eq!(SoundOptions::default(), SoundOptions::new(AudioBus::Sfx, false));
}

#[test]
fn the_entry_gain_and_the_rolloff_shape_what_is_heard() {
    let mut ac = center();
    ac.register_sound_with("near", dc(), &SoundOptions::default()).unwrap();
    ac.register_sound_with("far", dc(), &SoundOptions::default().with_rolloff(0.05)).unwrap();
    ac.register_sound_with("flat", dc(), &SoundOptions::default().with_rolloff(0.0)).unwrap();
    ac.register_sound_with("quiet", dc(), &SoundOptions::default().with_gain(0.5)).unwrap();
    let d = 4.0f32;
    for (slug, gain) in [
        ("near", 1.0 / (1.0 + DEFAULT_ROLLOFF * d * d)),
        ("far", 1.0 / (1.0 + 0.05 * d * d)),
        ("flat", 1.0),
        ("quiet", 0.5 / (1.0 + DEFAULT_ROLLOFF * d * d)),
    ] {
        assert!(ac.play_sfx(slug, 0.0, d, 1.0), "{slug}");
        let heard = rendered_gain(&mut ac);
        assert!((heard - gain).abs() < 0.01, "{slug} at {d} cells: gain {heard}, expected {gain}");
    }
    // At the source every rolloff is the same.
    for slug in ["near", "far", "flat"] {
        assert!(ac.play_sfx(slug, 0.0, 0.0, 1.0));
        assert!((rendered_gain(&mut ac) - 1.0).abs() < 0.01, "{slug}");
    }
    // 30 cells is past the default cut-off (about 27 cells) but not past a rolloff of 0.05.
    assert!(ac.play_sfx("near", 0.0, 30.0, 1.0));
    assert_eq!(ac.inspect().active_voices, 0, "inaudible with the default rolloff");
    assert!(ac.play_sfx("far", 0.0, 30.0, 1.0));
    assert_eq!(ac.inspect().active_voices, 1, "audible with rolloff 0.05");
}

#[test]
fn audible_distance_with_matches_the_mixer_cut_off() {
    assert_eq!(audible_distance_with(1.0, DEFAULT_ROLLOFF), audible_distance(1.0));
    let d = audible_distance_with(1.0, 0.05);
    assert!((d - ((1.0 / MIN_AUDIBLE_GAIN - 1.0) / 0.05).sqrt()).abs() < 1e-3, "{d}");
    assert!(d > 2.0 * audible_distance(1.0));
    assert_eq!(audible_distance_with(1.0, 0.0), f32::INFINITY);
    assert_eq!(audible_distance_with(MIN_AUDIBLE_GAIN, 0.0), 0.0);
    assert_eq!(audible_distance_with(f32::NAN, 0.1), 0.0);

    let mut ac = center();
    ac.register_sound_with("far", dc(), &SoundOptions::default().with_rolloff(0.05)).unwrap();
    assert!(ac.play_sfx("far", 0.0, d - 0.5, 1.0));
    assert_eq!(ac.inspect().active_voices, 1, "just inside the range");
    assert!(ac.play_sfx("far", 0.0, d + 0.5, 1.0));
    assert_eq!(ac.inspect().active_voices, 1, "just outside: no new voice");
}

/// Zero crossings of six plays of a tone registered with `variance`.
fn crossings(variance: f32) -> Vec<usize> {
    let mut ac = center();
    let tone: Vec<f32> =
        (0..2_000).map(|i| (i as f32 / SR as f32 * 400.0 * std::f32::consts::TAU).sin() * 0.3).collect();
    let opts = SoundOptions::default().with_pitch_variance(variance);
    ac.register_sound_with("tone", AudioClip::from_mono(tone, SR), &opts).unwrap();
    (0..6)
        .map(|_| {
            assert!(ac.play_sfx("tone", 0.0, 0.0, 1.0));
            let mut out = vec![0.0f32; 2 * 1_200];
            ac.render_stereo(&mut out);
            // Let the voice end before the next play.
            ac.render_stereo(&mut vec![0.0f32; 2 * 4_000]);
            // The left channel.
            out.iter().step_by(2).copied().collect::<Vec<_>>().windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count()
        })
        .collect()
}

#[test]
fn pitch_variance_varies_one_shots_and_zero_does_not() {
    let steady = crossings(0.0);
    assert!(steady.iter().all(|&c| c == steady[0]), "no variance: every play is the same: {steady:?}");
    let varied = crossings(0.2);
    assert!(varied.iter().any(|&c| c != varied[0]), "variance 0.2: the plays differ: {varied:?}");
    // 0.15 s of a 400 Hz tone is 60 cycles; the mixer keeps the rate within 0.75..=1.35.
    assert!(varied.iter().all(|&c| (44..=82).contains(&c)), "{varied:?}");
    assert_eq!(varied, crossings(0.2), "the variation is deterministic");
}

#[test]
fn bad_options_and_bad_clips_are_refused_with_a_reason() {
    let mut ac = center();
    let n = ac.entries().len();
    for (opts, field) in [
        (SoundOptions::default().with_gain(-0.1), "gain"),
        (SoundOptions::default().with_gain(f32::NAN), "gain"),
        (SoundOptions::default().with_pitch_variance(1.5), "pitch_variance"),
        (SoundOptions::default().with_pitch_variance(-0.1), "pitch_variance"),
        (SoundOptions::default().with_rolloff(-1.0), "rolloff"),
        (SoundOptions::default().with_rolloff(f32::INFINITY), "rolloff"),
    ] {
        assert!(opts.check().is_err(), "{opts:?}");
        let e = ac.register_sound_with("bad_sound", dc(), &opts).unwrap_err();
        assert!(e.starts_with("sound 'bad_sound' not registered: ") && e.contains(field), "{e}");
    }
    let e = ac.register_sound_with("", dc(), &SoundOptions::default()).unwrap_err();
    assert!(e.contains("the slug is empty"), "{e}");
    let e =
        ac.register_sound_with("empty", AudioClip::from_mono(Vec::new(), SR), &SoundOptions::default()).unwrap_err();
    assert!(e.contains("the clip has no samples"), "{e}");
    assert_eq!(ac.entries().len(), n, "nothing was registered");
    assert!(ac.entry("bad_sound").is_none() && ac.entry("empty").is_none());
    assert!(ac.runtime_warnings().is_empty(), "the reason is returned, not logged: {:?}", ac.runtime_warnings());

    // `register_sound` still logs and returns the "no clip" id.
    assert_eq!(ac.register_sound("empty", AudioClip::from_mono(Vec::new(), SR), AudioBus::Sfx, false), u16::MAX);
    assert_eq!(ac.runtime_warnings(), ["sound 'empty' not registered: the clip has no samples"]);
}

#[test]
fn a_rolloff_follows_the_registration_not_the_clip_id() {
    let mut ac = center();
    let id = ac.register_sound_with("moo", dc(), &SoundOptions::default().with_rolloff(0.02)).unwrap();
    assert_eq!(ac.sound_rolloff("moo"), 0.02);
    // Registered again without one: back to the default.
    assert_eq!(ac.register_sound_with("moo", dc(), &SoundOptions::default()).unwrap(), id);
    assert_eq!(ac.sound_rolloff("moo"), DEFAULT_ROLLOFF);
    // The game's own entry for the slug forgets it too.
    ac.register_sound_with("moo", dc(), &SoundOptions::default().with_rolloff(0.02)).unwrap();
    let entry = ac.entry("moo").unwrap().clone();
    ac.register_entry(entry);
    assert_eq!(ac.sound_rolloff("moo"), DEFAULT_ROLLOFF);
}

#[test]
fn a_palette_entry_without_a_rolloff_uses_the_clips() {
    let d = 4.0f32;
    let mut ac = center();
    ac.register_sound_with("far_bell", dc(), &SoundOptions::default().with_rolloff(0.05)).unwrap();
    ac.load_palette_toml("[sounds.bell]\nclips = [\"far_bell\"]\n", "test").unwrap();
    assert!(ac.play_event_at("bell", 0.0, d, 1.0));
    let heard = rendered_gain(&mut ac);
    assert!((heard - 1.0 / (1.0 + 0.05 * d * d)).abs() < 0.01, "the clip's rolloff: {heard}");

    // The palette entry's own rolloff still wins.
    let mut ac = center();
    ac.register_sound_with("far_bell", dc(), &SoundOptions::default().with_rolloff(0.05)).unwrap();
    ac.load_palette_toml("[sounds.bell]\nclips = [\"far_bell\"]\nrolloff = 0.2\n", "test").unwrap();
    assert!(ac.play_event_at("bell", 0.0, d, 1.0));
    let heard = rendered_gain(&mut ac);
    assert!((heard - 1.0 / (1.0 + 0.2 * d * d)).abs() < 0.01, "the entry's rolloff: {heard}");
}
