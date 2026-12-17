//! CLI tests for `manifold bench --walk-cost` and `manifold shot --debug walk_cost` (R1c).

use std::fs;
use std::process::Command;

#[test]
fn bench_usage_mentions_walk_cost() {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["bench", "--help"])
        .output()
        .expect("run manifold bench --help");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("--walk-cost"), "bench --help missing --walk-cost:\n{text}");
}

#[test]
fn bench_prints_walk_cost() {
    if let Err(err) = manifold_render::create_headless_context(manifold_render::BackendPreference::Auto) {
        manifold_render::test_support::gpu_unavailable("bench_prints_walk_cost", &err);
        return;
    }

    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args([
            "bench",
            "--fixture",
            "room_lights",
            "--walk-cost",
            "--size",
            "160x90",
            "--frames",
            "2",
        ])
        .output()
        .expect("run manifold bench --walk-cost");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "bench --walk-cost failed:\n{stdout}\n{stderr}");
    for needle in ["Walk cost", "gbuffer", "light loop", "job 0 light 0", "any job cut short"] {
        assert!(stdout.contains(needle), "stdout missing '{needle}':\n{stdout}");
    }

    let scratch = std::env::temp_dir().join(format!("manifold_r1c_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch).expect("create scratch dir");
    let bp = scratch.join("room.toml");
    let png = scratch.join("w.png");
    fs::write(
        &bp,
        "name = \"r1c cli room\"\ngeometry_mode = \"euclidean\"\n\
         [spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
         [[rooms]]\nid = \"r\"\nwidth = 3\ndepth = 3\nfloor_mat = \"white_tile\"\nwall_mat = \"plaster\"\nlight_every = 2\n",
    )
    .expect("write inline blueprint");

    let shot = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args([
            "shot",
            "--blueprint",
            bp.to_str().unwrap(),
            "--debug",
            "walk_cost",
            "--size",
            "160x90",
            "--frames",
            "1",
            "--out",
            png.to_str().unwrap(),
        ])
        .output()
        .expect("run manifold shot --debug walk_cost");
    let shot_out = String::from_utf8_lossy(&shot.stdout);
    let shot_err = String::from_utf8_lossy(&shot.stderr);
    assert!(shot.status.success(), "shot --debug walk_cost failed:\n{shot_out}\n{shot_err}");
    let bytes = fs::read(&png).expect("read rendered PNG");
    assert!(bytes.len() > 64 && &bytes[..8] == b"\x89PNG\r\n\x1a\n", "invalid PNG output");

    let _ = fs::remove_dir_all(&scratch);
}
