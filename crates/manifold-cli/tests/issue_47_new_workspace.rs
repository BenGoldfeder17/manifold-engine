//! `manifold new` outside this checkout and the `--member` flag (GitHub issue 47: game crates
//! under games/ modified the engine's Cargo.lock). The default `games/<slug>` layout writes inside
//! the checkout, so it is tested on a fake engine root by the unit tests in `main.rs`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_issue47_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn run(cwd: &Path, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("run the manifold binary");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn new_outside_the_checkout_is_standalone_with_absolute_paths() {
    let dir = scratch_dir("outside");
    let game = dir.join("t47-game");
    let game_s = game.to_string_lossy().into_owned();
    let (ok, stdout, stderr) = run(&dir, &["new", "t47-game", "--dir", &game_s, "--force"]);
    assert!(ok, "{stdout}\n{stderr}");

    let manifest = std::fs::read_to_string(game.join("Cargo.toml")).unwrap();
    assert!(manifest.contains("\n[workspace]\n"), "{manifest}");
    assert!(!manifest.contains("path = \"../"), "absolute engine paths outside the checkout: {manifest}");
    assert!(manifest.contains("/crates/manifold-app\" }"), "{manifest}");
    assert!(manifest.contains("[profile.release]"), "{manifest}");
    assert!(game.join(".gitignore").is_file(), "a game elsewhere has its own target/");
    assert!(!game.join(".cargo").exists(), "no shared target outside the checkout");
    assert!(!game.join("Cargo.lock").exists());
    let main_rs = std::fs::read_to_string(game.join("src/main.rs")).unwrap();
    assert!(main_rs.contains("const ENGINE_ASSETS: &str = \""), "{main_rs}");
    assert!(!main_rs.contains("CARGO_MANIFEST_DIR"), "{main_rs}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn member_flag_outside_games_is_an_error() {
    let dir = scratch_dir("member");
    let game = dir.join("t47-member");
    let game_s = game.to_string_lossy().into_owned();
    let (ok, stdout, stderr) = run(&dir, &["new", "t47-member", "--member", "--dir", &game_s]);
    assert!(!ok, "{stdout}");
    assert!(stderr.contains("--member"), "{stderr}");
    assert!(!game.join("Cargo.toml").exists());

    let (ok, stdout, _) = run(&dir, &["new", "--help"]);
    assert!(ok);
    assert!(stdout.contains("--member"), "usage documents --member: {stdout}");
    std::fs::remove_dir_all(&dir).ok();
}
