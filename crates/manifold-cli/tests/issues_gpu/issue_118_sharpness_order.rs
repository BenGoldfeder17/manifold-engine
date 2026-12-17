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

fn shot(dir: &Path, name: &str, flags: &[&str]) -> Vec<u8> {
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
    assert!(out.status.success(), "manifold shot {flags:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    std::fs::read(&out_path).expect("shot written")
}

#[test]
fn an_explicit_sharpness_is_kept_in_either_order_with_shading() {
    let _gpu = crate::gpu_lock();
    let dir = scratch_dir("order");
    let first = shot(&dir, "sharp_then_shading", &["--sharpness", "0.15", "--shading", "stylised"]);
    let second = shot(&dir, "shading_then_sharp", &["--shading", "stylised", "--sharpness", "0.15"]);
    let default = shot(&dir, "default", &["--shading", "stylised"]);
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
    let first = shot(&dir, "sharp_then_shading", &["--sharpness", "0.45", "--shading", "physical"]);
    let second = shot(&dir, "shading_then_sharp", &["--shading", "physical", "--sharpness", "0.45"]);
    let default = shot(&dir, "default", &["--shading", "physical"]);
    assert_eq!(first, second, "the order of --sharpness and --shading changed the picture");
    assert_ne!(first, default, "--sharpness 0.45 was replaced by the physical default 0.15");
    let _ = std::fs::remove_dir_all(&dir);
}
