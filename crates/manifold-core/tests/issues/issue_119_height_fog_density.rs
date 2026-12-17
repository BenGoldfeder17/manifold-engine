//! Issue 119: physical fog can have its own density (`HeightFog::density`), so a game that
//! supports both shading models does not share one `fog_density` between two meanings.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::validate::non_finite_values;
use manifold_core::world::LevelMeta;
use manifold_core::{HeightFog, SkySettings};

#[test]
fn density_is_optional_and_old_data_loads() {
    assert_eq!(HeightFog::default().density, None);
    // A sky written before the field existed.
    let old: HeightFog = serde_json::from_str(r#"{ "falloff": 0.5, "albedo": [1.0, 0.9, 0.8] }"#).unwrap();
    assert_eq!(old, HeightFog { falloff: 0.5, albedo: [1.0, 0.9, 0.8], ..HeightFog::default() });
    // `None` is not written, so files saved now still load in older builds.
    let text = serde_json::to_string(&old).unwrap();
    assert!(!text.contains("density"), "{text}");

    let own = HeightFog { density: Some(0.004), ..HeightFog::default() };
    let sky = SkySettings { height_fog: own, ..SkySettings::default() };
    let json = serde_json::to_string(&sky).unwrap();
    assert!(json.contains("\"density\":0.004"), "{json}");
    assert_eq!(serde_json::from_str::<SkySettings>(&json).unwrap(), sky);
    let from_toml: HeightFog = toml::from_str("density = 0.25\nfalloff = 1.0").unwrap();
    assert_eq!(from_toml, HeightFog { density: Some(0.25), falloff: 1.0, ..HeightFog::default() });
}

#[test]
fn a_non_finite_density_is_reported() {
    let world_with = |density: Option<f32>| {
        let mut b = WorldBuilder::new();
        b.euclidean_room(2, 2, 0.0, 1.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        let sky = SkySettings { height_fog: HeightFog { density, ..HeightFog::default() }, ..SkySettings::default() };
        b.finish(LevelMeta { sky, ..LevelMeta::default() })
    };
    assert!(non_finite_values(&world_with(None)).is_empty());
    assert!(non_finite_values(&world_with(Some(0.01))).is_empty());
    let bad = non_finite_values(&world_with(Some(f32::NAN)));
    assert!(bad.iter().any(|m| m.contains("height_fog.density")), "{bad:?}");
}
