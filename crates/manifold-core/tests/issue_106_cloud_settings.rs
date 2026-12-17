//! Issue #106: `SkySettings::clouds`. Old level files load without clouds, levels without clouds
//! serialise as before, and bad values are validation errors.

use manifold_core::world::LevelMeta;
use manifold_core::{CloudLayer, SkyModel, SkySettings, physical_sky_notes, validate};

#[test]
fn clouds_default_off_and_are_not_written() {
    let json = r#"{"enabled": true, "zenith_color": [0.1, 0.2, 0.5], "horizon_color": [0.5, 0.7, 0.9],
        "sun_dir": [0.0, 0.6, 0.8], "sun_color": [1.0, 0.95, 0.85], "sun_intensity": 2.5}"#;
    let sky: SkySettings = serde_json::from_str(json).expect("an old SkySettings must load");
    assert_eq!(sky.clouds, CloudLayer::default());
    assert_eq!(sky.clouds.coverage, 0.0);
    assert!(sky.clouds.shade_sun);
    assert!(!serde_json::to_string(&SkySettings::default()).unwrap().contains("clouds"));
}

#[test]
fn clouds_round_trip_and_accept_partial_tables() {
    let mut sky = SkySettings { enabled: true, model: SkyModel::Physical, ..SkySettings::default() };
    sky.clouds = CloudLayer {
        coverage: 0.6,
        opacity: 0.9,
        scale: 1.5,
        softness: 0.1,
        drift: [0.25, -0.5],
        seed: 11,
        shade_sun: false,
    };
    let back: SkySettings = serde_json::from_str(&serde_json::to_string(&sky).unwrap()).unwrap();
    assert_eq!(back, sky);
    let ron_back: SkySettings = ron::from_str(&ron::to_string(&sky).unwrap()).unwrap();
    assert_eq!(ron_back, sky);

    let partial: CloudLayer = serde_json::from_str(r#"{"coverage": 0.4}"#).unwrap();
    assert_eq!(partial, CloudLayer { coverage: 0.4, ..CloudLayer::default() });
}

#[test]
fn bad_cloud_values_fail_validation_and_the_map_model_is_noted() {
    let mut wb = manifold_core::builder::WorldBuilder::new();
    let _ = wb.grid(2, 2);
    let mut world = wb.finish(LevelMeta::default());
    world.meta.sky.clouds.coverage = f32::NAN;
    let report = validate(&world);
    assert!(report.errors.iter().any(|e| e.contains("clouds.coverage=NaN")), "{:?}", report.errors);

    let mut sky = SkySettings { enabled: true, model: SkyModel::Map, ..SkySettings::default() };
    sky.clouds.coverage = 0.5;
    let notes = physical_sky_notes(&sky, LevelMeta::default().fog_color, 0.0);
    assert!(notes.iter().any(|n| n.contains("sky.clouds")), "{notes:?}");
    sky.model = SkyModel::Physical;
    assert!(physical_sky_notes(&sky, LevelMeta::default().fog_color, 0.0).is_empty());
}
