//! CLI tests for `manifold make realism-kit` (R28a).

use manifold_assets::realism_kit::manifest::KitManifest;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn scratch_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold_r28a_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("create scratch dir");
    d
}

#[test]
fn realism_kit_help_prints_usage_and_writes_nothing() {
    let dir = scratch_dir("help");
    for flag in ["--help", "-h"] {
        let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
            .current_dir(&dir)
            .args(["make", "realism-kit", flag])
            .output()
            .expect("run make realism-kit --help");
        assert!(out.status.success(), "{flag} failed: {}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("realism-kit"), "help missing realism-kit:\n{text}");
        assert!(text.contains("--out"), "help missing --out:\n{text}");
    }
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0, "help should write nothing");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn realism_kit_needs_out_and_rejects_unknown_input() {
    let dir = scratch_dir("bad");
    for (args, needle) in [
        (&["make", "realism-kit"][..], "--out"),
        (&["make", "realism-kit", "--out", dir.to_str().unwrap(), "--bogus"][..], "--bogus"),
        (&["make", "realism-kit", "--out", dir.to_str().unwrap(), "--only", "nope"][..], "calibration"),
        (&["make", "realism-kit", "--out", dir.to_str().unwrap(), "--seed", "x"][..], "--seed"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_manifold")).args(args).output().expect("run make realism-kit");
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(needle), "stderr for {args:?} missing '{needle}':\n{stderr}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn realism_kit_quick_calibration_writes_files() {
    let dir = scratch_dir("quick");
    let out_dir = dir.join("kit");
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args([
            "make",
            "realism-kit",
            "--out",
            out_dir.to_str().unwrap(),
            "--quick",
            "--only",
            "calibration",
        ])
        .output()
        .expect("run make realism-kit --quick");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "make realism-kit failed:\n{stdout}\n{stderr}");

    let toml_str = fs::read_to_string(out_dir.join("kit.toml")).expect("read kit.toml");
    let manifest = KitManifest::from_toml_str(&toml_str).expect("parse kit.toml");
    assert_eq!(manifest.meshes.len(), 9);
    assert_eq!(manifest.references.len(), 2);

    for m in &manifest.meshes {
        let p = out_dir.join(&m.file);
        let bytes = fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        assert!(bytes.len() > 20 && &bytes[0..4] == b"glTF", "bad GLB at {}", p.display());
    }
    for r in &manifest.references {
        let p = out_dir.join(&r.file);
        let bytes = fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        assert!(bytes.len() > 64 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n", "bad PNG at {}", p.display());
    }
    let _ = fs::remove_dir_all(&dir);
}
