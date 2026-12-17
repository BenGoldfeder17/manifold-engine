//! Issue #105: `SkySettings` gained a moon and a night sky. Old level files must still load, and
//! levels that do not use them must serialise exactly as before.

use manifold_core::world::LevelMeta;
use manifold_core::{MoonSettings, NightSky, SkySettings, World, validate};

#[test]
fn old_sky_settings_load_with_the_moon_and_night_off() {
    let json = r#"{
        "enabled": true,
        "zenith_color": [0.1, 0.2, 0.5],
        "horizon_color": [0.5, 0.7, 0.9],
        "sun_dir": [0.0, 0.6, 0.8],
        "sun_color": [1.0, 0.95, 0.85],
        "sun_intensity": 2.5
    }"#;
    let sky: SkySettings = serde_json::from_str(json).expect("an old SkySettings must load");
    assert_eq!(sky.moon, MoonSettings::default());
    assert_eq!(sky.night, NightSky::default());
    assert!(!sky.moon.enabled);
    assert_eq!(sky.moon.illuminance_lux, SkySettings::FULL_MOON_LUX);
    assert_eq!(sky.night.airglow_lux, 0.0);
    assert_eq!(sky.night.stars, 0.0);
}

#[test]
fn default_moon_and_night_are_not_written() {
    let text = serde_json::to_string(&SkySettings::default()).unwrap();
    assert!(!text.contains("moon") && !text.contains("night"), "{text}");
}

#[test]
fn moon_and_night_round_trip_and_accept_partial_tables() {
    let mut sky = SkySettings { enabled: true, ..SkySettings::default() };
    sky.moon = MoonSettings { enabled: true, dir: [0.0, 0.6, 0.8], illuminance_lux: 0.1, ..MoonSettings::default() };
    sky.night = NightSky { airglow_lux: 0.002, stars: 1.5, star_yaw: 0.3, seed: 42 };
    let text = serde_json::to_string(&sky).unwrap();
    let back: SkySettings = serde_json::from_str(&text).unwrap();
    assert_eq!(back, sky);
    let ron_back: SkySettings = ron::from_str(&ron::to_string(&sky).unwrap()).unwrap();
    assert_eq!(ron_back, sky);

    // A hand-written file names only what it changes.
    let partial: SkySettings = serde_json::from_str(
        r#"{"enabled": true, "zenith_color": [0,0,0], "horizon_color": [0,0,0], "sun_dir": [0,0,1],
            "sun_color": [1,1,1], "sun_intensity": 1.0,
            "moon": {"enabled": true, "dir": [0.0, 0.0, 1.0]}, "night": {"stars": 1.0}}"#,
    )
    .unwrap();
    assert!(partial.moon.enabled);
    assert_eq!(partial.moon.illuminance_lux, 0.25);
    assert_eq!(partial.moon.color, MoonSettings::default().color);
    assert_eq!(partial.night.stars, 1.0);
    assert_eq!(partial.night.airglow_lux, 0.0);
}

#[test]
fn non_finite_moon_and_night_values_fail_validation() {
    let mut wb = manifold_core::builder::WorldBuilder::new();
    let _ = wb.grid(2, 2);
    let world: World = wb.finish(LevelMeta::default());
    assert!(validate(&world).ok());

    let mut bad = world.clone();
    bad.meta.sky.moon.dir = [f32::NAN, 0.0, 1.0];
    let report = validate(&bad);
    assert!(report.errors.iter().any(|e| e.contains("moon or night setting")), "{:?}", report.errors);

    let mut bad = world;
    bad.meta.sky.night.airglow_lux = f32::INFINITY;
    assert!(validate(&bad).errors.iter().any(|e| e.contains("night.airglow_lux=inf")));
}
