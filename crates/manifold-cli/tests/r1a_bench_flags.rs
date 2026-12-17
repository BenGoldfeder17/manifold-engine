//! CLI tests for `manifold bench --passes`, `--preset`, `--quality`, and `--warmup` (R1a).

use std::process::Command;

#[test]
fn bench_usage_lists_the_new_flags() {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["bench", "--help"])
        .output()
        .expect("run manifold bench --help");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for flag in ["--passes", "--preset", "--quality", "--warmup"] {
        assert!(text.contains(flag), "bench --help missing {flag}:\n{text}");
    }
}

#[test]
fn bench_rejects_bad_values() {
    for (args, flag) in [
        (&["bench", "--preset", "fast"][..], "--preset"),
        (&["bench", "--quality", "extreme"][..], "--quality"),
        (&["bench", "--warmup", "x"][..], "--warmup"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_manifold")).args(args).output().expect("run manifold bench");
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(flag), "stderr for {args:?} did not name {flag}:\n{stderr}");
    }
}

#[test]
fn bench_passes_runs_headless() {
    if let Err(err) = manifold_render::create_headless_context(manifold_render::BackendPreference::Auto) {
        manifold_render::test_support::gpu_unavailable("bench_passes_runs_headless", &err);
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["bench", "--passes", "--size", "320x180", "--frames", "6", "--warmup", "2"])
        .output()
        .expect("run manifold bench --passes");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "bench --passes failed:\n{stdout}\n{stderr}");
    for needle in ["Wall frame", "CPU build", "CPU encode", "GPU passes"] {
        assert!(stdout.contains(needle), "stdout missing '{needle}':\n{stdout}");
    }
}
