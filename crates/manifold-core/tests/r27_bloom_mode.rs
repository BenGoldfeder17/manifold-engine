use manifold_core::view::{AutoExposure, BloomMode, ExposureMode, PHYSICAL_BLOOM_LEVELS, PostEffectsState, ToneMapper};

#[test]
fn bloom_mode_default_and_names() {
    assert_eq!(BloomMode::default(), BloomMode::Legacy);
    assert_eq!(PHYSICAL_BLOOM_LEVELS, 6);
    assert_eq!(serde_json::to_string(&BloomMode::Legacy).unwrap(), "\"legacy\"");
    assert_eq!(serde_json::to_string(&BloomMode::Physical).unwrap(), "\"physical\"");
    assert_eq!(serde_json::from_str::<BloomMode>("\"legacy\"").unwrap(), BloomMode::Legacy);
    assert_eq!(serde_json::from_str::<BloomMode>("\"physical\"").unwrap(), BloomMode::Physical);
}

#[test]
fn old_post_state_json_still_loads() {
    let raw = r#"{
        "profile": "clean_modern",
        "time": 0.0,
        "exposure": 1.0,
        "bloom_intensity": 0.18,
        "glitch": 0.0,
        "threat": 0.0,
        "snow": 0.0,
        "vignette": 0.22
    }"#;
    let state: PostEffectsState = serde_json::from_str(raw).unwrap();
    assert_eq!(state.bloom_mode, BloomMode::Legacy);
    assert_eq!(state.bloom_intensity, 0.18);
}

#[test]
fn photographic_uses_physical_bloom() {
    let p = PostEffectsState::photographic();
    assert_eq!(p.bloom_mode, BloomMode::Physical);
    assert_eq!(p.bloom_intensity, 0.04);
    assert_eq!(p.tone_mapper, ToneMapper::Agx);
    assert_eq!(p.exposure_mode, ExposureMode::Auto(AutoExposure::default()));
}
