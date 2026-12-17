//! Offline renders and the luminaire hum (#170): a fresh Audio Center renders silence (the hum
//! is off until something turns it on), a preview leaves the center it was asked of unchanged,
//! and a timeline render gives the hum gain back.

use manifold_audio::{AudioBus, AudioCenter, AudioClip, TIMELINE_HUM_GAIN, TimelineFile};

const SR: u32 = 8_000;

/// 16-bit samples of a WAV made by `render_offline_wav` (44-byte header).
fn pcm(wav: &[u8]) -> Vec<i16> {
    assert_eq!(&wav[..4], b"RIFF");
    wav[44..].as_chunks::<2>().0.iter().map(|&b| i16::from_le_bytes(b)).collect()
}

/// A center with a 50 ms blip, a looping 1 s ambience bed and a looping 1 s music track.
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    let tone =
        |hz: f32, n: usize| (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.4).collect();
    ac.register_sound("blip", AudioClip::from_mono(tone(1_000.0, 400), SR), AudioBus::Sfx, false);
    ac.register_sound("bed", AudioClip::from_mono(tone(200.0, SR as usize), SR), AudioBus::Ambience, true);
    ac.register_sound("song", AudioClip::from_mono(tone(300.0, SR as usize), SR), AudioBus::Music, true);
    ac
}

#[test]
fn a_fresh_center_renders_silence_offline() {
    let mut ac = AudioCenter::new(SR);
    assert_eq!(ac.ambient_hum_gain, 0.0);
    ac.set_bus_volume(AudioBus::Ambience, 1.0);
    ac.set_bus_volume(AudioBus::Master, 1.0);
    let wav = ac.render_offline_wav(1.0);
    let samples = pcm(&wav);
    assert_eq!(samples.len(), SR as usize * 2);
    assert!(samples.iter().all(|&s| s == 0), "a center that plays nothing renders digital silence");

    let mut starter = AudioCenter::builtin_starter(SR);
    assert!(pcm(&starter.render_offline_wav(0.5)).iter().all(|&s| s == 0), "also with the starter clips loaded");

    // The hum is still there for whoever asks for it.
    ac.ambient_hum_gain = 0.045;
    assert!(pcm(&ac.render_offline_wav(0.5)).iter().any(|&s| s.unsigned_abs() > 100));
}

#[test]
fn a_preview_leaves_the_center_unchanged() {
    for slug in ["blip", "bed", "song"] {
        let mut ac = center();
        let mut twin = center();
        for c in [&mut ac, &mut twin] {
            c.ambient_hum_gain = 0.03;
            assert!(c.set_ambience("bed", 0.0));
            assert!(c.play_sfx("blip", 0.3, 1.0, 0.8));
            let mut warm = vec![0.0f32; 246];
            c.render_stereo(&mut warm);
        }
        let before = ac.inspect();

        let wav = ac.render_preview_wav(slug, 0.5).expect("preview");
        assert_eq!(wav, ac.preview_wav(slug, 0.5).expect("preview by reference"), "{slug}: repeatable");

        assert_eq!(ac.ambient_hum_gain, 0.03, "{slug}: the hum gain is the caller's");
        let after = ac.inspect();
        assert_eq!(after.clock_frames, before.clock_frames, "{slug}: the clock did not advance");
        assert_eq!(after.active_voices, before.active_voices, "{slug}");
        assert_eq!(after.active_music_track, before.active_music_track, "{slug}");
        assert_eq!(after.active_ambience_track, before.active_ambience_track, "{slug}");
        assert_eq!(after.exploration_music_track, before.exploration_music_track, "{slug}");
        assert_eq!(after.music_state, before.music_state, "{slug}");

        // What the center plays next is what a center that never previewed plays.
        let (mut a, mut b) = (vec![0.0f32; 4_000], vec![0.0f32; 4_000]);
        ac.render_stereo(&mut a);
        twin.render_stereo(&mut b);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{slug}: the mix after a preview differs");
        assert!(a.iter().any(|s| s.abs() > 0.01), "{slug}: the bed and the hum are still playing");
    }
}

#[test]
fn a_preview_holds_only_the_asset() {
    let mut ac = center();
    ac.ambient_hum_gain = 0.1;
    assert!(ac.set_ambience("bed", 0.0));
    assert!(ac.play_music("song", 0.0));
    let mut warm = vec![0.0f32; 800];
    ac.render_stereo(&mut warm);
    assert!(warm.iter().any(|s| s.abs() > 0.05));

    // The blip is 50 ms long: after it the preview is silent although the center itself is
    // playing a bed, music and the hum.
    let blip = pcm(&ac.preview_wav("blip", 0.5).unwrap());
    assert!(blip[..800].iter().any(|&s| s.unsigned_abs() > 1_000), "the blip is in the preview");
    assert!(blip[1_000..].iter().all(|&s| s == 0), "nothing but the blip is in the preview");

    // Music and ambience assets play on their decks for the whole preview.
    for slug in ["song", "bed"] {
        let samples = pcm(&ac.preview_wav(slug, 0.5).unwrap());
        assert!(samples[6_000..].iter().any(|&s| s.unsigned_abs() > 1_000), "{slug} plays to the end");
    }
    assert!(ac.preview_wav("no_such_sound", 0.2).unwrap_err().contains("unknown audio asset"));
}

#[test]
fn a_timeline_render_gives_the_hum_gain_back() {
    let silent = TimelineFile::from_toml_str("seconds = 0.5\nsample_rate = 8000\n").unwrap();
    assert!(!silent.hum);
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.03;
    let r = ac.render_timeline(&silent).unwrap();
    assert!(r.samples.iter().all(|&s| s == 0.0), "hum = false leaves the hum out");
    assert_eq!(ac.ambient_hum_gain, 0.03, "and gives the gain back");

    // hum = true: the center's own gain, or TIMELINE_HUM_GAIN on a center where it is off.
    let hum = TimelineFile::from_toml_str("seconds = 0.5\nsample_rate = 8000\nhum = true\n").unwrap();
    let mut fresh = AudioCenter::new(SR);
    let peak_default = fresh.render_timeline(&hum).unwrap().stats.peak;
    assert!(peak_default > 0.001, "hum = true adds the hum to a fresh center's render ({peak_default})");
    assert_eq!(fresh.ambient_hum_gain, 0.0);
    let mut loud = AudioCenter::new(SR);
    loud.ambient_hum_gain = TIMELINE_HUM_GAIN * 2.0;
    let peak_loud = loud.render_timeline(&hum).unwrap().stats.peak;
    assert!((peak_loud / peak_default - 2.0).abs() < 0.05, "{peak_loud} vs {peak_default}");
    assert_eq!(loud.ambient_hum_gain, TIMELINE_HUM_GAIN * 2.0);

    // An error path gives it back too.
    let bad = TimelineFile::from_toml_str("seconds = 0.5\nsample_rate = 8000\nambience = \"nope\"\n").unwrap();
    assert!(ac.render_timeline(&bad).is_err());
    assert_eq!(ac.ambient_hum_gain, 0.03);
    let wrong_rate = TimelineFile::from_toml_str("seconds = 0.5\nsample_rate = 44100\n").unwrap();
    assert!(ac.render_timeline(&wrong_rate).is_err());
    assert_eq!(ac.ambient_hum_gain, 0.03);
}
