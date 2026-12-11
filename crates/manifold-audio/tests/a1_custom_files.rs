//! Part 1: sound and music files a game drops into `assets/audio/` and `assets/music/` (and
//! their sub-folders) are playable by file stem without a catalog entry, with bus, looping and
//! gain defaults from the folder; a catalog entry still overrides; unreadable or missing files
//! are reported in `load_errors`, never replaced by a beep.

use manifold_audio::{AudioBus, AudioCenter, decode_wav, encode_wav_pcm16};
use std::fs;
use std::path::{Path, PathBuf};

fn tone(secs: f32, sr: u32, hz: f32, amp: f32) -> Vec<f32> {
    let n = (secs * sr as f32) as usize;
    (0..n)
        .map(|i| (i as f32 / sr as f32 * hz * std::f32::consts::TAU).sin() * amp)
        .collect()
}

fn temp_assets(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_a1_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_mono(dir: &Path, rel: &str, secs: f32, hz: f32) {
    let path = dir.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, encode_wav_pcm16(&tone(secs, 22_050, hz, 0.5), 22_050, 1)).unwrap();
}

#[test]
fn dropped_files_are_found_by_stem_with_folder_defaults() {
    let dir = temp_assets("drop");
    write_mono(&dir, "audio/my_zap.wav", 0.3, 880.0);
    write_mono(&dir, "audio/ambient_cave_drip.wav", 1.0, 220.0);
    write_mono(&dir, "audio/ambience/reactor_whine.wav", 1.0, 330.0);
    write_mono(&dir, "audio/ui/menu_blip.wav", 0.1, 1200.0);
    write_mono(&dir, "audio/creatures/ghoul_moan.wav", 0.5, 140.0);
    write_mono(&dir, "music/my_theme.wav", 2.0, 110.0);
    write_mono(&dir, "music/stems/boss_drums.wav", 2.0, 55.0);
    let ac = AudioCenter::load_from_dir(&dir, 22_050);
    let _ = fs::remove_dir_all(&dir);
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());

    let check = |slug: &str, bus: AudioBus, looping: bool| {
        let e = ac.entry(slug).unwrap_or_else(|| panic!("'{slug}' was not discovered"));
        assert_eq!(e.bus, bus, "{slug} bus");
        assert_eq!(e.looping, looping, "{slug} looping");
        assert!(ac.has_pcm(slug), "{slug} has decoded audio");
        e.clone()
    };
    let zap = check("my_zap", AudioBus::Sfx, false);
    // Top-level files keep today's defaults (Sfx, gain 0.8) so existing custom content sounds
    // the same; an ambience bed still plays on the ambience deck by stem.
    check("ambient_cave_drip", AudioBus::Sfx, false);
    check("reactor_whine", AudioBus::Ambience, true);
    check("menu_blip", AudioBus::Ui, false);
    let ghoul = check("ghoul_moan", AudioBus::Sfx, false);
    assert_eq!(ghoul.category, "creatures");
    let theme = check("my_theme", AudioBus::Music, true);
    check("boss_drums", AudioBus::Music, true);
    assert!((zap.duration_secs - 0.3).abs() < 0.01);
    assert!((theme.duration_secs - 2.0).abs() < 0.01);
    assert_eq!(theme.path, "music/my_theme.wav");
    assert_eq!(
        ac.entry("boss_drums").unwrap().path,
        "music/stems/boss_drums.wav",
        "sub-folder paths are kept"
    );
    // Clip ids are unique across the catalog and the discovered files.
    let mut ids: Vec<u16> = ac.entries().iter().map(|e| e.clip_id).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n, "duplicate clip ids");
}

#[test]
fn dropped_music_plays_on_the_deck_and_sfx_as_a_voice() {
    let dir = temp_assets("play");
    write_mono(&dir, "music/my_theme.wav", 1.0, 110.0);
    write_mono(&dir, "audio/my_zap.wav", 0.3, 880.0);
    let mut ac = AudioCenter::load_from_dir(&dir, 22_050);
    let _ = fs::remove_dir_all(&dir);
    ac.ambient_hum_gain = 0.0;
    assert!(ac.play_music("my_theme", 0.0));
    assert!(ac.play_sfx("my_zap", 0.0, 0.0, 1.0));
    let clip = decode_wav(&ac.render_offline_wav(0.5)).unwrap();
    let rms = (clip.samples_left.iter().map(|s| s * s).sum::<f32>() / clip.samples_left.len() as f32).sqrt();
    assert!(rms > 0.05, "dropped music and sfx are audible (rms {rms})");
}

#[test]
fn catalog_entries_override_and_missing_or_broken_files_are_reported() {
    let dir = temp_assets("catalog");
    write_mono(&dir, "audio/my_zap.wav", 0.3, 880.0);
    fs::write(dir.join("audio/broken_clip.wav"), b"RIFF\x04\x00\x00\x00WAVE").unwrap();
    fs::create_dir_all(dir.join("music")).unwrap();
    fs::write(dir.join("music/bad_song.ogg"), b"OggS not really").unwrap();
    // A full catalog (as written by `bake-assets` / the forge) that lists my_zap on the UI bus
    // with its own gain, and a clip whose file is missing.
    let mut cat = manifold_audio::AudioCenterCatalog::default();
    let mut zap = cat.entries[10].clone();
    zap.id = "my_zap".into();
    zap.clip_id = 300;
    zap.bus = AudioBus::Ui;
    zap.default_gain = 0.31;
    zap.path = "audio/my_zap.wav".into();
    cat.entries.push(zap);
    let mut ghost = cat.entries[10].clone();
    ghost.id = "ghost_clip".into();
    ghost.clip_id = 301;
    ghost.path = "audio/ghost_clip.wav".into();
    cat.entries.push(ghost);
    fs::write(dir.join("audio/audio_center.toml"), toml::to_string(&cat).unwrap()).unwrap();

    let ac = AudioCenter::load_from_dir(&dir, 22_050);
    let _ = fs::remove_dir_all(&dir);
    let zap = ac.entry("my_zap").unwrap();
    assert_eq!((zap.bus, zap.default_gain, zap.clip_id), (AudioBus::Ui, 0.31, 300));
    assert!(ac.has_pcm("my_zap"));
    let errs = ac.load_errors().join("\n");
    assert!(errs.contains("broken_clip.wav"), "{errs}");
    assert!(errs.contains("bad_song.ogg"), "{errs}");
    assert!(errs.contains("ghost_clip"), "a catalog entry whose file is missing is reported: {errs}");
    assert!(ac.entry("broken_clip").is_none());
}

#[test]
fn a_dropped_file_replaces_a_catalog_track_whose_file_is_gone() {
    // The catalog says music/track_aether_ambient_synth.wav; the game deleted it and dropped an
    // edited version under another extension / folder. The dropped file must be the one heard,
    // not the built-in synthesized loop.
    let dir = temp_assets("replace");
    write_mono(&dir, "music/stems/track_aether_ambient_synth.wav", 1.5, 150.0);
    fs::create_dir_all(dir.join("audio")).unwrap();
    fs::write(
        dir.join("audio/audio_center.toml"),
        toml::to_string(&manifold_audio::AudioCenterCatalog::default()).unwrap(),
    )
    .unwrap();
    let ac = AudioCenter::load_from_dir(&dir, 22_050);
    let _ = fs::remove_dir_all(&dir);
    let e = ac.entry("track_aether_ambient_synth").unwrap();
    assert_eq!(e.path, "music/stems/track_aether_ambient_synth.wav");
    assert!((ac.clip_duration_secs("track_aether_ambient_synth").unwrap() - 1.5).abs() < 0.01);
}
