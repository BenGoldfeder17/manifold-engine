//! Issue 169: sounds registered from code are invisible to the CLI audio tools, which host no
//! game code. `AudioCenter::export_sounds` writes them to an assets folder (WAV files and
//! `registered_sounds/sounds.toml`), and `AudioCenter::load_from_dirs` on that folder registers
//! them again with their options, next to the game's own files.

use manifold_audio::{
    AudioBus, AudioCenter, AudioClip, ExportSounds, REGISTERED_SOUNDS_MANIFEST, SoundOptions, encode_wav_pcm16,
};
use std::fs;
use std::path::{Path, PathBuf};

const SR: u32 = 22_050;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue169_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A tone of `secs` seconds at `hz`.
fn tone(hz: f32, secs: f32) -> Vec<f32> {
    let n = (secs * SR as f32) as usize;
    (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.4).collect()
}

/// A center with the sounds a game registered: a looping ambience bed with options, a stereo
/// one-shot, a slug that is not a safe file name, and a built-in slug the game replaced.
fn game_center() -> AudioCenter {
    let mut ac = AudioCenter::builtin_starter(SR);
    let bed = SoundOptions::new(AudioBus::Ambience, true).with_gain(0.6).with_pitch_variance(0.1).with_rolloff(0.05);
    ac.register_sound_with("forest_bed", AudioClip::from_mono(tone(110.0, 0.5), SR), &bed).unwrap();
    let chop = AudioClip::from_stereo(tone(300.0, 0.2), tone(310.0, 0.2), 48_000);
    ac.register_sound_with("axe_chop", chop, &SoundOptions::default().with_gain(0.7)).unwrap();
    ac.register_sound("bird song/1", AudioClip::from_mono(tone(2_000.0, 0.1), SR), AudioBus::Sfx, false);
    ac.register_sound("footstep_wood", AudioClip::from_mono(tone(80.0, 0.1), SR), AudioBus::Sfx, false);
    assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());
    ac
}

#[test]
fn exported_sounds_load_back_with_their_options() {
    let root = temp_dir("roundtrip");
    let game = game_center();
    let report = game.export_sounds(&root, ExportSounds::InMemory).unwrap();
    assert_eq!(report.manifest, root.join(REGISTERED_SOUNDS_MANIFEST));
    let slugs: Vec<&str> = report.written.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(slugs, ["footstep_wood", "forest_bed", "axe_chop", "bird song/1"], "in catalog order");
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
    for (_, path) in &report.written {
        assert!(path.is_file(), "{}", path.display());
        assert_eq!(path.parent().unwrap(), root.join("registered_sounds"));
    }
    let manifest = fs::read_to_string(&report.manifest).unwrap();
    assert!(manifest.contains("gain = 0.6\n") && manifest.contains("rolloff = 0.05\n"), "{manifest}");

    let ac = AudioCenter::load_from_dir(&root, SR);
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    for slug in ["forest_bed", "axe_chop", "bird song/1", "footstep_wood"] {
        let (a, b) = (game.entry(slug).unwrap(), ac.entry(slug).expect(slug));
        assert_eq!(
            (b.bus, b.looping, b.default_gain, b.pitch_variance),
            (a.bus, a.looping, a.default_gain, a.pitch_variance)
        );
        assert_eq!(ac.sound_rolloff(slug), game.sound_rolloff(slug), "{slug}");
        let (ca, cb) = (game.clip(slug).unwrap(), ac.clip(slug).unwrap());
        assert_eq!(
            (&cb.samples_left, &cb.samples_right, cb.sample_rate),
            (&ca.samples_left, &ca.samples_right, ca.sample_rate)
        );
        assert_eq!(b.duration_secs, a.duration_secs);
        assert_eq!(b.category, "game");
        assert!(b.path.starts_with("registered_sounds/") && b.path.ends_with(".wav"), "{}", b.path);
    }
    assert_eq!(ac.sound_rolloff("forest_bed"), 0.05);
    assert_eq!(ac.clip("axe_chop").unwrap().channels(), 2);
    assert_eq!(ac.clip("forest_bed").unwrap().channels(), 1);
    // The built-in slug the game replaced keeps its built-in clip id.
    assert_eq!(ac.clip_id("footstep_wood"), AudioCenter::builtin_starter(SR).clip_id("footstep_wood"));

    // The CLI tools work on them.
    let mut ac = ac;
    let wav = ac.render_preview_wav("forest_bed", 0.3).unwrap();
    assert!(wav.len() > 44);
    let v = ac.validate_content();
    assert!(v.errors.is_empty(), "{:?}", v.errors);
    let listing = ac.describe_catalog();
    assert!(listing.contains("forest_bed") && listing.contains("registered_sounds/"), "{listing}");
    // Loaded from files, they are no longer "in memory".
    let again = temp_dir("roundtrip_again");
    assert!(ac.export_sounds(&again, ExportSounds::InMemory).unwrap().written.is_empty());
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&again);
}

#[test]
fn file_backed_entries_are_exported_only_with_all() {
    let root = temp_dir("all");
    let mut ac = AudioCenter::new(SR);
    let assets = root.join("assets");
    fs::create_dir_all(assets.join("audio")).unwrap();
    fs::write(assets.join("audio/thud.wav"), encode_wav_pcm16(&tone(60.0, 0.1), SR, 1)).unwrap();
    ac.load_clip_file(900, &assets.join("audio/thud.wav")).unwrap();
    let mut thud = ac.entries()[0].clone();
    thud.id = "thud".into();
    thud.clip_id = 900;
    thud.path = "audio/thud.wav".into();
    ac.register_entry(thud);
    ac.register_sound("purr", AudioClip::from_mono(tone(55.0, 0.2), SR), AudioBus::Sfx, true);

    let report = ac.export_sounds(&root.join("mem"), ExportSounds::InMemory).unwrap();
    assert_eq!(report.written.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(), ["purr"]);
    assert!(report.skipped.is_empty());

    let report = ac.export_sounds(&root.join("all"), ExportSounds::All).unwrap();
    let written: Vec<&str> = report.written.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(written, ["thud", "purr"]);
    // The built-in catalog's entries have no decoded audio in a bare `AudioCenter::new`.
    assert_eq!(report.skipped.len(), ac.entries().len() - 2, "{:?}", report.skipped);
    assert!(report.skipped.iter().all(|s| s.ends_with(": no decoded audio")), "{:?}", report.skipped);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn an_export_folder_adds_to_the_game_assets_without_replacing_the_catalog() {
    let root = temp_dir("merge");
    let (assets, export) = (root.join("assets"), root.join("game_audio"));
    // Game assets with a dropped file and no catalog of their own.
    fs::create_dir_all(assets.join("audio")).unwrap();
    fs::write(assets.join("audio/door_creak.wav"), encode_wav_pcm16(&tone(150.0, 0.3), SR, 1)).unwrap();
    game_center().export_sounds(&export, ExportSounds::InMemory).unwrap();

    let ac = AudioCenter::load_from_dirs(&[assets.clone(), export.clone()], SR);
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    let builtin = AudioCenter::builtin_starter(SR);
    for e in builtin.entries() {
        assert!(ac.entry(&e.id).is_some(), "built-in entry '{}' is still listed", e.id);
    }
    for slug in ["door_creak", "forest_bed", "axe_chop", "bird song/1"] {
        assert!(ac.has_pcm(slug), "{slug}");
    }
    assert_eq!(ac.entry("forest_bed").unwrap().bus, AudioBus::Ambience);

    // An earlier folder's export of a slug wins.
    let mut other = AudioCenter::new(SR);
    let opts = SoundOptions::new(AudioBus::Ui, false).with_gain(0.25);
    other.register_sound_with("axe_chop", AudioClip::from_mono(tone(900.0, 0.05), SR), &opts).unwrap();
    let first = root.join("first");
    other.export_sounds(&first, ExportSounds::InMemory).unwrap();
    let ac = AudioCenter::load_from_dirs(&[first, export.clone()], SR);
    let e = ac.entry("axe_chop").unwrap();
    assert_eq!((e.bus, e.default_gain), (AudioBus::Ui, 0.25));
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());

    // A palette in the game's assets may name an exported sound.
    fs::write(assets.join("audio/palette.toml"), "[sounds.chop]\nclips = [\"axe_chop\"]\n").unwrap();
    let ac = AudioCenter::load_from_dirs(&[assets, export], SR);
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    assert!(ac.palette_has("chop"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_new_export_replaces_the_manifest() {
    let root = temp_dir("replace");
    game_center().export_sounds(&root, ExportSounds::InMemory).unwrap();
    let report = AudioCenter::new(SR).export_sounds(&root, ExportSounds::InMemory).unwrap();
    assert!(report.written.is_empty());
    let ac = AudioCenter::load_from_dir(&root, SR);
    assert!(ac.entry("forest_bed").is_none(), "the old export's sounds are gone");
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    let _ = fs::remove_dir_all(&root);
}

/// Writes `manifest` as the folder's sound list, with one valid WAV `ok.wav` beside it.
fn folder_with_manifest(tag: &str, manifest: &str) -> PathBuf {
    let root = temp_dir(tag);
    let dir = root.join("registered_sounds");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("ok.wav"), encode_wav_pcm16(&tone(200.0, 0.1), SR, 1)).unwrap();
    fs::write(root.join(REGISTERED_SOUNDS_MANIFEST), manifest).unwrap();
    root
}

fn load_errors(root: &Path) -> Vec<String> {
    let ac = AudioCenter::load_from_dir(root, SR);
    let _ = fs::remove_dir_all(root);
    ac.load_errors().to_vec()
}

#[test]
fn bad_manifests_are_load_errors() {
    let unknown_key = folder_with_manifest("unknown", "[[sounds]]\nslug = \"a\"\nfile = \"ok.wav\"\nvolume = 2.0\n");
    let e = load_errors(&unknown_key);
    assert!(e.len() == 1 && e[0].contains("sounds.toml") && e[0].contains("volume"), "{e:?}");

    let escape = folder_with_manifest("escape", "[[sounds]]\nslug = \"a\"\nfile = \"../audio/x.wav\"\n");
    let e = load_errors(&escape);
    assert!(e.len() == 1 && e[0].contains("must be a file name"), "{e:?}");

    let missing = folder_with_manifest("missing", "[[sounds]]\nslug = \"a\"\nfile = \"gone.wav\"\n");
    let e = load_errors(&missing);
    assert!(e.len() == 1 && e[0].contains("sound 'a' not registered") && e[0].contains("gone.wav"), "{e:?}");

    let bad_option = folder_with_manifest("option", "[[sounds]]\nslug = \"a\"\nfile = \"ok.wav\"\ngain = -1.0\n");
    let e = load_errors(&bad_option);
    assert!(e.len() == 1 && e[0].contains("sound 'a' not registered") && e[0].contains("gain"), "{e:?}");

    // Defaults: the sfx bus, one-shot, gain 1, no variation, the default rolloff.
    let minimal = folder_with_manifest("minimal", "[[sounds]]\nslug = \"a\"\nfile = \"ok.wav\"\n");
    let ac = AudioCenter::load_from_dir(&minimal, SR);
    let _ = fs::remove_dir_all(&minimal);
    let e = ac.entry("a").unwrap();
    assert_eq!((e.bus, e.looping, e.default_gain, e.pitch_variance), (AudioBus::Sfx, false, 1.0, 0.0));
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
}
