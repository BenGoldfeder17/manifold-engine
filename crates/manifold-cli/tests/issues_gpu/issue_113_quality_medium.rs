//! Issue 113: `--quality medium` (physical reflections without near-field GI) in the CLI, and
//! render settings saved before `RenderConfig::physical` existed still load.

use manifold_render::{PhysicalOptions, RayQuality, RenderConfig, ShadingModel};
use std::path::PathBuf;
use std::process::Command;

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue113_cli_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn manifold(dir: &PathBuf, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(dir)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold")
}

#[test]
fn settings_saved_before_the_physical_options_still_load() {
    let _gpu = crate::gpu_lock();
    let old = r#"{
        "quality": "low", "upscale_mode": "auto", "quality_preset": "quality", "rcas_sharpness": 0.45,
        "output_size": [1280, 720], "debug_view": "none"
    }"#;
    // The spelling of the enums is whatever today's build writes; take it from a round trip.
    let now = serde_json::to_value(RenderConfig::default()).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(old).unwrap();
    for key in ["upscale_mode", "quality_preset", "debug_view"] {
        value[key] = now[key].clone();
    }
    let cfg: RenderConfig = serde_json::from_value(value).expect("an old config without `physical`");
    assert_eq!(cfg.quality, RayQuality::Low);
    assert_eq!(cfg.physical, PhysicalOptions::default());

    // A partial `physical` table fills the rest with defaults, and a full config round-trips.
    let partial: PhysicalOptions = serde_json::from_str(r#"{ "near_field_gi": false }"#).unwrap();
    assert_eq!(partial, PhysicalOptions { near_field_gi: Some(false), ..PhysicalOptions::default() });
    let tuned = RenderConfig {
        shading: ShadingModel::Physical,
        physical: PhysicalOptions { reflections: Some(false), ..PhysicalOptions::performance() },
        ..RenderConfig::default()
    };
    let text = serde_json::to_string(&tuned).unwrap();
    assert_eq!(serde_json::from_str::<RenderConfig>(&text).unwrap(), tuned);
}

#[test]
fn quality_names_resolve_to_tier_and_features() {
    let _gpu = crate::gpu_lock();
    let mut cfg = RenderConfig { shading: ShadingModel::Physical, ..RenderConfig::default() };
    assert!(cfg.set_quality_name("Medium"));
    assert_eq!(cfg.quality, RayQuality::High);
    assert!(cfg.traces_reflections() && !cfg.traces_near_field_gi());
    assert!(cfg.set_quality_name("ultra"));
    assert_eq!((cfg.quality, cfg.physical.near_field_gi), (RayQuality::Ultra, None));
    assert!(!cfg.set_quality_name("epic"));
    assert_eq!(cfg.quality, RayQuality::Ultra, "an unknown name changes nothing");
}

#[test]
fn shot_and_bench_accept_medium_and_name_it_in_errors() {
    let _gpu = crate::gpu_lock();
    let dir = scratch_dir("medium");
    for cmd in ["shot", "bench"] {
        let out = manifold(&dir, &[cmd, "--quality", "epic"]);
        assert!(!out.status.success(), "`manifold {cmd} --quality epic` unexpectedly succeeded");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("epic") && err.contains("medium"), "`manifold {cmd}` stderr:\n{err}");
    }
    let help = manifold(&dir, &["shot", "--help"]);
    let text = format!("{}{}", String::from_utf8_lossy(&help.stdout), String::from_utf8_lossy(&help.stderr));
    assert!(text.contains("off|low|medium|high|ultra"), "shot help does not list medium:\n{text}");

    // A physical shot at medium renders (skipped without a GPU that can run physical shading).
    let shot = dir.join("medium.png");
    let out = manifold(
        &dir,
        &[
            "shot",
            "--quality",
            "medium",
            "--shading",
            "physical",
            "--size",
            "160x90",
            "--no-hud",
            "--out",
            &shot.to_string_lossy(),
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        let lower = err.to_ascii_lowercase();
        if err.contains("FRAGMENT_WRITABLE_STORAGE") || lower.contains("adapter") || lower.contains("gpu") {
            eprintln!("skipping the GPU half: {err}");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        panic!("shot --quality medium failed:\n{err}");
    }
    assert!(shot.exists(), "no PNG written");
    // An untouched session in a physical shot is drawn with automatic exposure, so the renderer's
    // "Fixed exposes at EV100 9" warning must not appear.
    assert!(!err.contains("EV100 9"), "the shot was exposed at the fixed EV100 9:\n{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
