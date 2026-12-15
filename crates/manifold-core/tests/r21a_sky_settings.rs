use manifold_core::{SkyModel, SkySettings};

#[test]
fn old_sky_settings_load_with_defaults() {
    let ron_str = r#"(
        enabled: true,
        zenith_color: (0.1, 0.2, 0.5),
        horizon_color: (0.5, 0.7, 0.9),
        sun_dir: (0.0, 0.6, 0.8),
        sun_color: (1.0, 0.95, 0.85),
        sun_intensity: 2.5,
    )"#;
    let from_ron: SkySettings = ron::from_str(ron_str).expect("old RON SkySettings must deserialize");
    assert!(from_ron.enabled);
    assert_eq!(from_ron.model, SkyModel::Gradient);
    assert_eq!(from_ron.map_yaw, 0.0);
    assert_eq!(from_ron.map_intensity, 1.0);
    assert_eq!(from_ron.ground_albedo, [0.3, 0.3, 0.3]);

    let json_str = r#"{
        "enabled": true,
        "zenith_color": [0.1, 0.2, 0.5],
        "horizon_color": [0.5, 0.7, 0.9],
        "sun_dir": [0.0, 0.6, 0.8],
        "sun_color": [1.0, 0.95, 0.85],
        "sun_intensity": 2.5
    }"#;
    let from_json: SkySettings = serde_json::from_str(json_str).expect("old JSON SkySettings must deserialize");
    assert_eq!(from_json, from_ron);

    // Default fields are omitted during serialization so saved worlds stay byte-identical.
    let serialized = serde_json::to_string(&SkySettings::default()).expect("serialize default SkySettings");
    assert!(!serialized.contains("model"), "default model should be skipped: {serialized}");
    assert!(!serialized.contains("map_yaw"), "default map_yaw should be skipped: {serialized}");
    assert!(!serialized.contains("map_intensity"), "default map_intensity should be skipped: {serialized}");
    assert!(!serialized.contains("ground_albedo"), "default ground_albedo should be skipped: {serialized}");
}

#[test]
fn sky_model_serializes_snake_case() {
    let json = serde_json::to_string(&SkyModel::Map).expect("serialize SkyModel::Map to JSON");
    assert_eq!(json, "\"map\"");
    let back_json: SkyModel = serde_json::from_str(&json).expect("deserialize SkyModel::Map from JSON");
    assert_eq!(back_json, SkyModel::Map);

    let ron_str = ron::to_string(&SkyModel::Map).expect("serialize SkyModel::Map to RON");
    assert_eq!(ron_str, "map");
    let back_ron: SkyModel = ron::from_str(&ron_str).expect("deserialize SkyModel::Map from RON");
    assert_eq!(back_ron, SkyModel::Map);

    // Also verify string form in JSON for the other variants.
    assert_eq!(serde_json::to_string(&SkyModel::Gradient).unwrap(), "\"gradient\"");
    assert_eq!(serde_json::to_string(&SkyModel::Physical).unwrap(), "\"physical\"");
}
