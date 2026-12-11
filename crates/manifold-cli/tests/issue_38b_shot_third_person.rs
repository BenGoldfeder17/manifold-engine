//! `manifold shot --third-person` renders player 0's built-in third-person view (issue #38), here
//! with the CPU preview so it needs no GPU.

use std::path::{Path, PathBuf};
use std::process::Command;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose, World};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_issue38b_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// A 5x5 room; the player stands in the middle cell facing east.
fn room_world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(5, 5, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    b.finish(LevelMeta {
        name: "issue38b room".into(),
        spawn: Pose::new(r.at(2, 2), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn run(cwd: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run the manifold binary");
    (
        out.status.success(),
        format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
    )
}

#[test]
fn third_person_cpu_shot_differs() {
    let dir = scratch_dir("cpu");
    std::fs::write(dir.join("w.ron"), room_world().to_ron_string().unwrap()).unwrap();
    let base = ["shot", "--world", "w.ron", "--cpu", "--size", "64x36"];
    let (ok, text) = run(&dir, &[&base[..], &["--out", "a.png"]].concat());
    assert!(ok, "first-person shot failed:\n{text}");
    let (ok, text) = run(&dir, &[&base[..], &["--third-person", "--out", "b.png"]].concat());
    assert!(ok, "third-person shot failed:\n{text}");
    let a = std::fs::read(dir.join("a.png")).expect("a.png written");
    let b = std::fs::read(dir.join("b.png")).expect("b.png written");
    assert!(!a.is_empty() && !b.is_empty());
    assert_ne!(a, b, "the third-person shot is drawn from another camera");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shot_help_lists_the_flag() {
    let dir = scratch_dir("help");
    let (ok, text) = run(&dir, &["shot", "--help"]);
    assert!(ok, "{text}");
    assert!(text.contains("--third-person"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
