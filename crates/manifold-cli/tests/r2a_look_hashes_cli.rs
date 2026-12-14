//! CLI tests for `manifold look-hashes` (R2a).

use std::path::PathBuf;
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_r2a_cli_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[test]
fn bad_options_are_errors() {
    let dir = scratch_dir("bad");
    for (args, must_mention) in [
        (
            &["look-hashes", "--fixture", "nope"][..],
            &["room_lights", "courtyard_sun", "portals", "meshes", "materials", "dynamic"][..],
        ),
        (&["look-hashes", "--frobnicate"][..], &["--frobnicate"][..]),
        (&["look-hashes", "--out"][..], &["--out"][..]),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
            .args(args)
            .current_dir(&dir)
            .env_remove("MANIFOLD_ASSETS_DIR")
            .output()
            .expect("run manifold");
        assert!(!out.status.success(), "`manifold {}` unexpectedly succeeded", args.join(" "));
        let err = String::from_utf8_lossy(&out.stderr);
        for needle in must_mention {
            assert!(err.contains(needle), "`manifold {}` stderr missing '{needle}':\n{err}", args.join(" "));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn one_fixture_to_a_file() {
    let dir = scratch_dir("portals");
    let out_file = dir.join("h.txt");
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["look-hashes", "--fixture", "portals", "--out", &out_file.to_string_lossy()])
        .current_dir(&dir)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold");
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        let lower = stderr.to_ascii_lowercase();
        if lower.contains("no usable gpu adapter")
            || lower.contains("adapter")
            || lower.contains("software")
            || lower.contains("gpu")
        {
            eprintln!("skipping one_fixture_to_a_file: {stderr}");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        panic!("look-hashes failed unexpectedly:\n{stderr}");
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let file_text = std::fs::read_to_string(&out_file).expect("read --out file");
    assert_eq!(stdout.as_ref(), file_text, "stdout must equal --out file");
    let lines: Vec<&str> = file_text.lines().collect();
    assert_eq!(lines.len(), 13, "expected 13 lines for portals, got {}", lines.len());
    for line in &lines {
        assert!(line.starts_with("portals stylised "), "unexpected line: {line}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
