//! Verify committed environment preset TOML files still load with physical sky unit defaults (R4).

use manifold_assets::EnvironmentPreset;
use std::path::Path;

#[test]
fn committed_environment_presets_still_load() {
    let env_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/environments");
    let mut entries: Vec<_> = std::fs::read_dir(&env_dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", env_dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
        .collect();
    entries.sort();
    assert!(!entries.is_empty(), "no environment TOMLs found in {}", env_dir.display());
    let path = &entries[0];
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let preset: EnvironmentPreset = toml::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    assert_eq!(preset.sky.sun_illuminance_lux, 100_000.0);
    assert_eq!(preset.sky.sun_angular_radius, 0.00465);
}
