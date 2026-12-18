//! CLI tests for `bench --fixture/--shading/--memory` and `agree --fixture/--shading` (R1b).

use std::process::Command;

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold")).args(args).output().expect("run manifold binary");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn scene_flags_are_checked_before_the_gpu() {
    let (ok, _, err) = run(&["bench", "--fixture", "nope"]);
    assert!(!ok);
    for name in ["room_lights", "courtyard_sun", "portals", "meshes", "materials", "dynamic"] {
        assert!(err.contains(name), "bench --fixture nope missing {name}:\n{err}");
    }

    let (ok, _, err) = run(&["bench", "--shading", "pbr"]);
    assert!(!ok);
    assert!(err.contains("--shading"), "bench --shading pbr:\n{err}");

    let (ok, _, err) = run(&["bench", "--fixture", "room_lights", "--blueprint", "x.toml"]);
    assert!(!ok);
    assert!(
        err.contains("cannot be combined with --blueprint") && !err.contains("cannot read"),
        "bench --fixture + --blueprint:\n{err}"
    );

    let (ok, _, err) = run(&["bench", "--fixture", "meshes", "--sprites", "4"]);
    assert!(!ok);
    assert!(err.contains("cannot be combined with --sprites"), "bench --fixture + --sprites:\n{err}");

    let (ok, _, err) = run(&["agree", "--fixture", "nope"]);
    assert!(!ok);
    assert!(err.contains("room_lights") && err.contains("dynamic"), "agree --fixture nope:\n{err}");

    let (ok, _, err) = run(&["agree", "--shading", "pbr"]);
    assert!(!ok);
    assert!(err.contains("--shading"), "agree --shading pbr:\n{err}");

    let (ok, _, err) = run(&["agree", "--fixture", "all", "--seed", "3"]);
    assert!(!ok);
    assert!(err.contains("cannot be combined with --seed"), "agree --fixture all + --seed:\n{err}");
}

#[test]
fn usage_mentions_the_new_flags() {
    let (ok, out, _) = run(&["bench", "--help"]);
    assert!(ok);
    for flag in ["--fixture", "--shading", "--memory"] {
        assert!(out.contains(flag), "bench --help missing {flag}:\n{out}");
    }

    let (ok, out, _) = run(&["agree", "--help"]);
    assert!(ok);
    for flag in ["--fixture", "--shading"] {
        assert!(out.contains(flag), "agree --help missing {flag}:\n{out}");
    }
}

#[test]
fn bench_runs_a_fixture() {
    if let Err(err) = manifold_render::create_headless_context(manifold_render::BackendPreference::Auto) {
        manifold_render::test_support::gpu_unavailable("bench_runs_a_fixture", &err);
        return;
    }
    let (ok, out, err) = run(&[
        "bench",
        "--fixture",
        "room_lights",
        "--passes",
        "--size",
        "320x180",
        "--frames",
        "4",
        "--warmup",
        "2",
        "--memory",
    ]);
    assert!(ok, "bench --fixture room_lights failed:\n{out}\n{err}");
    for needle in [
        "Scene          : fixture room_lights",
        "Compile split",
        "GPU memory",
        "manifold-g-pos-t",
        "GPU passes",
    ] {
        assert!(out.contains(needle), "stdout missing '{needle}':\n{out}");
    }
}

#[test]
fn agree_runs_every_fixture() {
    if let Err(err) = manifold_render::create_headless_context(manifold_render::BackendPreference::Auto) {
        manifold_render::test_support::gpu_unavailable("agree_runs_every_fixture", &err);
        return;
    }
    let (ok, out, err) = run(&["agree", "--fixture", "all"]);
    assert!(ok, "agree --fixture all failed:\n{out}\n{err}");
    let lines: Vec<&str> = out.lines().collect();
    let mut scene_lines = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        if line.starts_with("agree: scene ") {
            scene_lines += 1;
            let next = lines.get(idx + 1).copied().unwrap_or("");
            assert!(next.contains("CPU/GPU Primary Ray Parity"), "expected parity line after '{line}', got '{next}'");
        }
    }
    assert_eq!(scene_lines, 6, "expected 6 agree: scene lines, got {scene_lines}:\n{out}");
}
