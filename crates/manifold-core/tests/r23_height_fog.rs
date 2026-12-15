use manifold_core::{HeightFog, SkySettings};

#[test]
fn old_settings_load_default_height_fog() {
    let json_old = r#"{
        "enabled": true,
        "zenith_color": [0.1, 0.2, 0.5],
        "horizon_color": [0.5, 0.7, 0.9],
        "sun_dir": [0.0, 0.6, 0.8],
        "sun_color": [1.0, 0.95, 0.85],
        "sun_intensity": 2.5
    }"#;
    let from_json: SkySettings = serde_json::from_str(json_old).expect("old JSON SkySettings must load");
    assert_eq!(from_json.height_fog, HeightFog::default());

    let ron_old = r#"(
        enabled: true,
        zenith_color: (0.1, 0.2, 0.5),
        horizon_color: (0.5, 0.7, 0.9),
        sun_dir: (0.0, 0.6, 0.8),
        sun_color: (1.0, 0.95, 0.85),
        sun_intensity: 2.5,
    )"#;
    let from_ron: SkySettings = ron::from_str(ron_old).expect("old RON SkySettings must load");
    assert_eq!(from_ron.height_fog, HeightFog::default());

    // Default height_fog is skipped on serialization.
    let serialized = serde_json::to_string(&SkySettings::default()).expect("serialize default SkySettings");
    assert!(!serialized.contains("height_fog"), "default height_fog should be skipped: {serialized}");

    // Partial HeightFog fills the rest with defaults.
    let partial_json: HeightFog = serde_json::from_str(r#"{ "falloff": 0.5 }"#).expect("partial JSON HeightFog");
    assert_eq!(partial_json, HeightFog { falloff: 0.5, ..HeightFog::default() });

    let partial_ron: HeightFog = ron::from_str("(falloff: 0.5)").expect("partial RON HeightFog");
    assert_eq!(partial_ron, HeightFog { falloff: 0.5, ..HeightFog::default() });
}
