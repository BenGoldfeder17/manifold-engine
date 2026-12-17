//! Issue 169: `manifold audio list|preview|validate|score|timeline` take `--dir` more than once,
//! so a folder of sounds a game exported from code (`--export-audio`, `AudioCenter::export_sounds`)
//! is seen together with the game's assets.

use manifold_audio::{AudioBus, AudioCenter, AudioClip, ExportSounds, SoundOptions, encode_wav_pcm16};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SR: u32 = 22_050;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_issue169_{}_{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn tone(hz: f32, secs: f32) -> Vec<f32> {
    let n = (secs * SR as f32) as usize;
    (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.4).collect()
}

fn manifold(args: &[&str], cwd: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_manifold")).args(args).current_dir(cwd).output().expect("run manifold")
}

/// `assets/` with a dropped file and `game_audio/` with one sound exported from code.
fn folders(name: &str) -> PathBuf {
    let root = scratch_dir(name);
    fs::create_dir_all(root.join("assets/audio")).unwrap();
    fs::write(root.join("assets/audio/door_creak.wav"), encode_wav_pcm16(&tone(150.0, 0.3), SR, 1)).unwrap();
    let mut game = AudioCenter::new(SR);
    let opts = SoundOptions::new(AudioBus::Ambience, true).with_gain(0.6);
    game.register_sound_with("forest_bed", AudioClip::from_mono(tone(110.0, 0.5), SR), &opts).unwrap();
    game.export_sounds(&root.join("game_audio"), ExportSounds::InMemory).unwrap();
    root
}

#[test]
fn list_and_validate_read_every_dir() {
    let root = folders("list");
    let both = ["--dir", "assets", "--dir", "game_audio"];

    let out = manifold(&[&["audio", "list"][..], &both].concat(), &root);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("door_creak"), "the assets folder's file: {stdout}");
    let bed =
        stdout.lines().find(|l| l.contains("forest_bed")).unwrap_or_else(|| panic!("the exported sound: {stdout}"));
    assert!(bed.contains("bus=ambience") && bed.contains("loop=true") && bed.contains("mono"), "{bed}");
    assert!(bed.contains("registered_sounds/forest_bed.wav"), "{bed}");
    assert!(!stdout.contains("[LOAD ERROR]"), "{stdout}");

    // One folder alone does not see the other's sounds.
    let out = manifold(&["audio", "list", "--dir", "assets"], &root);
    assert!(!String::from_utf8_lossy(&out.stdout).contains("forest_bed"));

    let out = manifold(&[&["audio", "validate"][..], &both].concat(), &root);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{stdout}");
    assert!(stdout.contains("(assets, game_audio)"), "{stdout}");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn preview_renders_an_exported_sound() {
    let root = folders("preview");
    let out = manifold(
        &[
            "audio",
            "preview",
            "forest_bed",
            "--dir",
            "assets",
            "--dir",
            "game_audio",
            "--out",
            "bed.wav",
            "--secs",
            "0.5",
        ],
        &root,
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let wav = fs::read(root.join("bed.wav")).expect("preview written");
    assert!(wav.len() > 44 + 4 * SR as usize / 4, "{} bytes", wav.len());

    let out = manifold(&["audio", "preview", "forest_bed", "--dir", "assets", "--out", "x.wav"], &root);
    assert!(!out.status.success(), "unknown without the export folder");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn init_score_takes_one_dir_and_a_missing_dir_is_reported() {
    let root = folders("init");
    let out = manifold(&["audio", "init-score", "--dir", "a", "--dir", "b"], &root);
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("give --dir once"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!root.join("a").exists() && !root.join("b").exists(), "nothing written");

    let out = manifold(&["audio", "list", "--dir", "assets", "--dir", "typo_dir"], &root);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--dir 'typo_dir' does not exist"));
    let _ = fs::remove_dir_all(&root);
}
