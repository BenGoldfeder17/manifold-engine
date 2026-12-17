//! Issue #109: every field of a `DynamicLightDef` (units, shape, source size, shadow switch,
//! profile) reaches the renderer's `DynamicLightInput` through `build_dynamic_lights`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{DynamicLightDef, LevelMeta, LightShape, LightUnits, Pose};
use manifold_gameplay::GameSession;
use manifold_render::DynamicLightInput;

#[test]
fn light_defs_reach_the_renderer_unchanged() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(2, 1, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let fire = DynamicLightDef::candela("fire", r.at(1, 0), [0.5, 0.5, 0.3], [1.0, 0.45, 0.12], 900.0)
        .with_sphere(0.15)
        .without_shadow();
    let panel = DynamicLightDef {
        id: "panel".into(),
        cell: r.at(0, 0),
        pos: [0.5, 0.5, 1.9],
        intensity: 3_000.0,
        radius: 0.0,
        units: LightUnits::Lumens,
        shape: LightShape::Rect,
        half_size: [0.3, 0.2],
        spot_dir: [0.0, 0.0, -1.0],
        axis_u: [1.0, 0.0, 0.0],
        axis_v: [0.0, 1.0, 0.0],
        two_sided: true,
        profile_id: 2,
        ..DynamicLightDef::default()
    };
    let old = DynamicLightDef::point("old", r.at(0, 0), [0.5, 0.5, 0.8], [1.0, 0.8, 0.6], 2.2, 4.5);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        lights: vec![fire.clone(), panel.clone(), old.clone()],
        ..LevelMeta::default()
    });
    let s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert_eq!(s.dynamic_lights, vec![fire.clone(), panel.clone(), old.clone()]);

    let lights = s.build_dynamic_lights();
    assert_eq!(lights.len(), 3);
    assert_eq!(
        lights[0],
        DynamicLightInput {
            cell: fire.cell,
            pos: fire.pos,
            color: fire.color,
            intensity: 900.0,
            radius: 0.0,
            units: LightUnits::Candela,
            shape: LightShape::Sphere,
            half_size: [0.15, 0.0],
            casts_shadow: false,
            ..DynamicLightInput::default()
        }
    );
    assert_eq!(
        lights[1],
        DynamicLightInput {
            cell: panel.cell,
            pos: panel.pos,
            color: [1.0; 3],
            intensity: 3_000.0,
            radius: 0.0,
            spot_dir: [0.0, 0.0, -1.0],
            units: LightUnits::Lumens,
            shape: LightShape::Rect,
            half_size: [0.3, 0.2],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            two_sided: true,
            casts_shadow: true,
            profile_id: 2,
            ..DynamicLightInput::default()
        }
    );
    // A light written the old way is exactly what it was: stylised, point, shadowed.
    assert_eq!(
        lights[2],
        DynamicLightInput {
            cell: old.cell,
            pos: old.pos,
            color: old.color,
            intensity: 2.2,
            radius: 4.5,
            ..DynamicLightInput::default()
        }
    );
}
