//! Tests for physical sky units, ExposureMode defaults/serialization, and validation (R4).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::validate::validate;
use manifold_core::view::{ExposureMode, PostEffectsState};
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};

#[test]
fn sky_settings_have_unit_defaults_and_old_files_load() {
    let def = SkySettings::default();
    assert_eq!(def.sun_illuminance_lux, 100_000.0);
    assert_eq!(def.sun_angular_radius, 0.00465);

    // Default World saved via to_ron_string omits both keys (skip_serializing_if) and loads equal.
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 2, 0.0, 1.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let ron_str = world.to_ron_string().expect("serialize default world");
    assert!(!ron_str.contains("sun_illuminance_lux"), "default lux should be omitted from RON");
    assert!(!ron_str.contains("sun_angular_radius"), "default radius should be omitted from RON");
    let round_trip = World::from_ron_str(&ron_str).expect("load default world RON");
    assert_eq!(round_trip.meta.sky, world.meta.sky);

    // JSON round-trip with omitted fields also loads the defaults.
    let json_default = serde_json::to_string(&world).expect("serialize default world JSON");
    assert!(!json_default.contains("sun_illuminance_lux"));
    assert!(!json_default.contains("sun_angular_radius"));
    let json_rt = World::from_json_str(&json_default).expect("load default world JSON");
    assert_eq!(json_rt.meta.sky, world.meta.sky);

    // Non-default values serialize and round-trip in both RON and JSON.
    let mut custom_world = world.clone();
    custom_world.meta.sky.sun_illuminance_lux = 42_500.0;
    custom_world.meta.sky.sun_angular_radius = 0.012;
    let custom_ron = custom_world.to_ron_string().expect("serialize custom world RON");
    assert!(custom_ron.contains("sun_illuminance_lux"));
    assert!(custom_ron.contains("sun_angular_radius"));
    let custom_rt = World::from_ron_str(&custom_ron).expect("load custom world RON");
    assert_eq!(custom_rt.meta.sky.sun_illuminance_lux, 42_500.0);
    assert_eq!(custom_rt.meta.sky.sun_angular_radius, 0.012);

    let custom_json = serde_json::to_string(&custom_world).expect("serialize custom world JSON");
    let custom_json_rt = World::from_json_str(&custom_json).expect("load custom world JSON");
    assert_eq!(custom_json_rt.meta.sky.sun_illuminance_lux, 42_500.0);
    assert_eq!(custom_json_rt.meta.sky.sun_angular_radius, 0.012);

    // NaN lux produces a validate error naming the field.
    let mut bad_world = world;
    bad_world.meta.sky.sun_illuminance_lux = f32::NAN;
    let rep = validate(&bad_world);
    assert!(
        rep.errors.iter().any(|e| e.contains("sun_illuminance_lux")),
        "expected validation error naming sun_illuminance_lux, got: {:?}",
        rep.errors
    );
}

#[test]
fn exposure_mode_defaults_and_round_trips() {
    assert_eq!(PostEffectsState::default().exposure_mode, ExposureMode::Fixed);

    let manual = PostEffectsState { exposure_mode: ExposureMode::Manual { ev100: 7.5 }, ..PostEffectsState::default() };
    let ron_str = ron::to_string(&manual).expect("serialize PostEffectsState");
    let rt: PostEffectsState = ron::from_str(&ron_str).expect("deserialize PostEffectsState");
    assert_eq!(rt.exposure_mode, ExposureMode::Manual { ev100: 7.5 });

    // Legacy RON without exposure_mode loads as Fixed.
    let legacy = "(profile: clean_modern, time: 0.0, exposure: 1.0, bloom_intensity: 0.18, glitch: 0.0, threat: 0.0, snow: 0.0, vignette: 0.22)";
    let loaded: PostEffectsState = ron::from_str(legacy).expect("deserialize legacy PostEffectsState");
    assert_eq!(loaded.exposure_mode, ExposureMode::Fixed);
}
