//! CLI tests for `manifold agree --meshes` (R70).

use std::path::PathBuf;
use std::process::Command;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{ActorSpawnDef, LevelMeta, Pose};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_r70_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[test]
fn agree_usage_mentions_meshes() {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["agree", "--help"])
        .output()
        .expect("run manifold agree --help");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("--meshes"), "agree --help missing --meshes:\n{text}");
}

#[test]
fn agree_meshes_runs() {
    if let Err(err) = manifold_render::create_headless_context(manifold_render::BackendPreference::Auto) {
        manifold_render::test_support::gpu_unavailable("agree_meshes_runs", &err);
        return;
    }

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(4, 3, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let actor = ActorSpawnDef {
        id: "crate_0".into(),
        pose: Pose::new(room.at(2, 1), 0.5, 0.5, 0.0),
        mesh_asset: Some("cargo_crate".into()),
        ..ActorSpawnDef::default()
    };
    let world = b.finish(LevelMeta {
        name: "r70 agree meshes room".into(),
        spawn: Pose::new(room.at(0, 1), 0.5, 0.5, 0.0),
        actors: vec![actor],
        ..LevelMeta::default()
    });

    let dir = scratch_dir("agree_meshes");
    let world_path = dir.join("room.ron");
    std::fs::write(&world_path, world.to_ron_string().unwrap()).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["agree", "--meshes", "--world", world_path.to_str().unwrap()])
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold agree --meshes");
    let _ = std::fs::remove_dir_all(&dir);

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "agree --meshes failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("mismatches:"), "stdout missing mismatches breakdown:\n{stdout}");

    // Parse `<N> instances` and `(<P>%)` from the summary line.
    let summary = stdout
        .lines()
        .find(|l| l.contains("CPU/GPU Primary Ray Parity with meshes"))
        .unwrap_or_else(|| panic!("missing mesh parity summary line:\n{stdout}"));
    let inst_count: usize = summary
        .split(" instances")
        .next()
        .and_then(|s| s.rsplit(": ").next())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| panic!("could not parse instance count from:\n{summary}"));
    assert!(inst_count >= 1, "expected at least 1 instance, got {inst_count}:\n{summary}");

    let pct: f64 = summary
        .split("%)")
        .next()
        .and_then(|s| s.rsplit('(').next())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| panic!("could not parse percentage from:\n{summary}"));
    assert!(pct >= 99.5, "expected >= 99.5% agreement, got {pct}:\n{summary}");
}
