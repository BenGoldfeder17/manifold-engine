//! Issue 118 follow-up: `manifold shot --sharpness 0.15 --shading stylised` keeps the 0.15 the
//! user gave, in either flag order (the app's twin is `manifold-app`'s `issue_118_sharpness_order`).

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue118_sharp_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// One `manifold shot` with `flags`; `None` when the machine has no usable GPU (the shared
/// helper has then printed `skipping ...`, or failed the test under `MANIFOLD_REQUIRE_GPU=1`).
fn shot(dir: &Path, name: &str, flags: &[&str]) -> Option<Vec<u8>> {
    let out_path = dir.join(format!("{name}.png"));
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args([
            "shot",
            "--size",
            "160x90",
            "--quality",
            "off",
            "--frames",
            "2",
            "--upscale",
            "tsr",
            "--out",
        ])
        .arg(&out_path)
        .args(flags)
        .current_dir(dir)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold");
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if manifold_render::test_support::cli_failure_is_skip("issue_118_sharpness_order", &err) {
            return None;
        }
        panic!("manifold shot {flags:?} failed:\n{err}");
    }
    Some(std::fs::read(&out_path).expect("shot written"))
}

/// The three shots a test compares (explicit value first, shading first, no explicit value), or
/// `None` when there is no usable GPU.
fn three_shots(dir: &Path, sharpness: &str, shading: &str) -> Option<[Vec<u8>; 3]> {
    let first = shot(dir, "sharp_then_shading", &["--sharpness", sharpness, "--shading", shading])?;
    let second = shot(dir, "shading_then_sharp", &["--shading", shading, "--sharpness", sharpness])?;
    let default = shot(dir, "default", &["--shading", shading])?;
    Some([first, second, default])
}

#[test]
fn an_explicit_sharpness_is_kept_in_either_order_with_shading() {
    let _gpu = crate::gpu_lock();
    let dir = scratch_dir("order");
    let Some([first, second, default]) = three_shots(&dir, "0.15", "stylised") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    assert_eq!(first, second, "the order of --sharpness and --shading changed the picture");
    assert_ne!(first, default, "--sharpness 0.15 was replaced by the stylised default 0.45");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Saved settings from before `rcas_sharpness_explicit` existed load as "not chosen" and change
/// nothing; the flag round-trips.
#[test]
fn settings_saved_before_the_explicit_flag_load_unchanged() {
    use manifold_render::RenderConfig;
    let mut value = serde_json::to_value(RenderConfig::default()).unwrap();
    value.as_object_mut().unwrap().remove("rcas_sharpness_explicit");
    let old: RenderConfig = serde_json::from_value(value).expect("settings without the field");
    assert_eq!(old, RenderConfig::default());
    let own = RenderConfig::default().with_rcas_sharpness(0.3);
    assert_eq!(serde_json::from_str::<RenderConfig>(&serde_json::to_string(&own).unwrap()).unwrap(), own);
}

/// `--sharpness 0.45 --shading physical` is 0.45 on the frame, not the physical default 0.15: the
/// picture differs from the default physical shot (0.15) and does
/// not depend on the flag order.
#[test]
fn an_explicit_stylised_default_is_kept_on_a_physical_shot() {
    let _gpu = crate::gpu_lock();
    let dir = scratch_dir("physical_045");
    let Some([first, second, default]) = three_shots(&dir, "0.45", "physical") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    assert_eq!(first, second, "the order of --sharpness and --shading changed the picture");
    assert_ne!(first, default, "--sharpness 0.45 was replaced by the physical default 0.15");
    let _ = std::fs::remove_dir_all(&dir);
}
