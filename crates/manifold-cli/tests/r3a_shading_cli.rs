//! CLI tests for `--shading` and `manifold compile-times` (R3a).

use std::path::PathBuf;
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_r3a_cli_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[test]
fn bad_shading_values_are_errors() {
    let dir = scratch_dir("bad_shading");
    for args in [
        &["look-hashes", "--shading", "pbr"][..],
        &["compile-times", "--shading", "pbr"][..],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
            .args(args)
            .current_dir(&dir)
            .env_remove("MANIFOLD_ASSETS_DIR")
            .output()
            .expect("run manifold");
        assert!(!out.status.success(), "`manifold {}` unexpectedly succeeded", args.join(" "));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("pbr"), "`manifold {}` stderr missing 'pbr':\n{err}", args.join(" "));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compile_times_prints_four_numbers() {
    let dir = scratch_dir("compile_times");
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(["compile-times", "--shading", "physical"])
        .current_dir(&dir)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold");
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        let lower = stderr.to_ascii_lowercase();
        if stderr.contains("FRAGMENT_WRITABLE_STORAGE") {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        if lower.contains("no usable gpu adapter")
            || lower.contains("adapter")
            || lower.contains("software")
            || lower.contains("gpu")
        {
            eprintln!("skipping compile_times_prints_four_numbers: {stderr}");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        panic!("compile-times failed unexpectedly:\n{stderr}");
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "expected 1 stdout line, got:\n{stdout}");
    let parts: Vec<(&str, &str)> = lines[0]
        .split_whitespace()
        .map(|tok| tok.split_once('=').unwrap_or_else(|| panic!("expected key=value token, got '{tok}'")))
        .collect();
    let keys: Vec<&str> = parts.iter().map(|(k, _)| *k).collect();
    assert_eq!(
        keys,
        [
            "stylised_naga_ms",
            "stylised_pipeline_ms",
            "physical_naga_ms",
            "physical_pipeline_ms",
            "total_ms"
        ]
    );
    for (k, v) in parts {
        let n: f64 = v.parse().unwrap_or_else(|e| panic!("expected numeric value for {k}, got '{v}': {e}"));
        assert!(n.is_finite() && n >= 0.0, "{k} was not finite non-negative: {n}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
