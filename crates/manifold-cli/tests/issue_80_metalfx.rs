//! GitHub issue 80: there is no MetalFX path, so `manifold shot --upscale metalfx` says so on
//! stderr and runs TSR+RCAS; an unknown `--upscale` value is still an error.
//! Uses the CPU preview (`--cpu`), so it needs no GPU.

use std::path::PathBuf;
use std::process::{Command, Output};

const LEVEL: &str = r#"
name = "metalfx alias"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "r"
x = 0.5
y = 1.5
[[rooms]]
id = "r"
width = 3
depth = 3
"#;

const WARNING: &str = "there is no MetalFX path; --upscale metalfx runs TSR+RCAS";

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_issue80_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    std::fs::write(dir.join("room.toml"), LEVEL).expect("write blueprint");
    dir
}

fn shot(dir: &PathBuf, upscale: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["shot", "--blueprint", "room.toml", "--cpu", "--upscale", upscale])
        .args(["--size", "64x36", "--out", "m.png"])
        .current_dir(dir)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run the manifold binary")
}

#[test]
fn upscale_metalfx_warns_and_runs_tsr() {
    let dir = scratch_dir("metalfx");
    let out = shot(&dir, "metalfx");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "`shot --upscale metalfx` failed:\n{}{stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(stderr.contains(WARNING), "stderr has no MetalFX warning:\n{stderr}");
    assert!(dir.join("m.png").is_file(), "no screenshot written");

    // `tsr` itself gives no such warning.
    let out = shot(&dir, "tsr");
    assert!(out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("MetalFX"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unknown_upscale_is_still_an_error() {
    let dir = scratch_dir("bogus");
    let out = shot(&dir, "bogus");
    assert!(!out.status.success(), "`shot --upscale bogus` succeeded");
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown --upscale 'bogus'"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shot_usage_lists_metalfx_as_an_alias_of_tsr() {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["shot", "--help"])
        .output()
        .expect("run the manifold binary");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("--upscale auto|dlss|tsr|bilinear (metalfx = tsr)"), "usage text:\n{text}");
}
