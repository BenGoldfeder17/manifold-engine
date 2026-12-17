//! Issue #109: `DynamicLightDef` carries physical units, a source shape and a shadow switch,
//! implements `Default`, and old saved lights and blueprints still load unchanged.

use manifold_core::LevelBlueprint;
use manifold_core::validate::non_finite_values;
use manifold_core::world::{DynamicLightDef, LightShape, LightUnits, World};

fn blueprint(lights: &str) -> Result<LevelBlueprint, String> {
    LevelBlueprint::from_toml_str(&format!(
        r#"
name = "lights"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 3
depth = 1
floor_z = 0.5
ceil_z = 2.0
{lights}
"#
    ))
}

const OLD_LIGHT: &str = r#"
[[lights]]
id = "old"
room = "a"
x = 1.5
y = 0.5
color = [1.0, 0.8, 0.6]
"#;

const NEW_LIGHTS: &str = r#"
[[lights]]
id = "fire"
room = "a"
x = 1.5
y = 0.5
z = 0.3
color = [1.0, 0.45, 0.12]
intensity = 900.0
radius = 0.0
flicker = 0.2
units = "candela"
shape = "sphere"
source_radius = 0.15

[[lights]]
id = "panel"
room = "a"
x = 2.5
y = 0.5
color = [1.0, 1.0, 1.0]
intensity = 3000.0
units = "lumens"
shape = "rect"
half_size = [0.3, 0.2]
two_sided = true
casts_shadow = false
"#;

#[test]
fn default_and_constructors() {
    let d = DynamicLightDef::default();
    assert_eq!((d.units, d.shape, d.casts_shadow), (LightUnits::Stylised, LightShape::Point, true));
    assert_eq!((d.intensity, d.radius, d.color), (1.0, 3.0, [1.0; 3]));

    // `..Default::default()` keeps game code compiling when fields are added.
    let custom = DynamicLightDef { id: "lamp".into(), cell: 4, intensity: 2.0, ..DynamicLightDef::default() };
    assert_eq!(custom, DynamicLightDef::point("lamp", 4, d.pos, d.color, 2.0, 3.0));

    let cd = DynamicLightDef::candela("torch", 2, [0.5, 0.5, 0.7], [1.0, 0.5, 0.2], 1_800.0)
        .with_spot([1.0, 0.0, 0.0], 0.88)
        .without_shadow();
    assert_eq!((cd.units, cd.intensity, cd.radius), (LightUnits::Candela, 1_800.0, 0.0));
    assert_eq!((cd.spot_dir, cd.spot_cos, cd.casts_shadow), ([1.0, 0.0, 0.0], 0.88, false));

    let fire = DynamicLightDef::lumens("fire", 1, [0.5; 3], [1.0, 0.4, 0.1], 20_000.0).with_sphere(0.15);
    assert_eq!((fire.units, fire.shape, fire.half_size), (LightUnits::Lumens, LightShape::Sphere, [0.15, 0.0]));
    assert!(fire.casts_shadow);
}

#[test]
fn lights_saved_before_the_new_fields_still_load() {
    // The nine fields a light had before this change, as JSON and as RON.
    let json = r#"{"id":"old","cell":3,"pos":[0.5,0.5,0.8],"color":[1.0,0.5,0.2],"intensity":2.5,"radius":4.0,
                   "flicker":0.1,"spot_dir":[0.0,0.0,-1.0],"spot_cos":0.7}"#;
    let from_json: DynamicLightDef = serde_json::from_str(json).unwrap();
    let ron = r#"(id:"old",cell:3,pos:(0.5,0.5,0.8),color:(1.0,0.5,0.2),intensity:2.5,radius:4.0,
                  flicker:0.1,spot_dir:(0.0,0.0,-1.0),spot_cos:0.7)"#;
    let from_ron: DynamicLightDef = ron::from_str(ron).unwrap();
    let expect = DynamicLightDef {
        id: "old".into(),
        cell: 3,
        pos: [0.5, 0.5, 0.8],
        color: [1.0, 0.5, 0.2],
        intensity: 2.5,
        radius: 4.0,
        flicker: 0.1,
        spot_dir: [0.0, 0.0, -1.0],
        spot_cos: 0.7,
        ..DynamicLightDef::default()
    };
    assert_eq!(from_json, expect);
    assert_eq!(from_ron, expect);
    assert!(from_json.casts_shadow, "an old light keeps its shadows");

    // And the new fields round-trip through a saved world.
    let mut world = blueprint(NEW_LIGHTS).unwrap().compile().unwrap();
    world.meta.lights[0].profile_id = 3;
    let back = World::from_ron_str(&world.to_ron_string().unwrap()).unwrap();
    assert_eq!(back.meta.lights, world.meta.lights);
    let back = World::from_json_str(&world.to_json_string().unwrap()).unwrap();
    assert_eq!(back.meta.lights, world.meta.lights);
}

#[test]
fn blueprint_keys_compile_into_the_light() {
    let old = blueprint(OLD_LIGHT).unwrap();
    // A blueprint without the new keys is written back without them.
    let saved = old.to_toml_string().unwrap();
    for key in ["units", "shape", "source_radius", "half_size", "two_sided", "casts_shadow"] {
        assert!(!saved.contains(key), "'{key}' must not be written for a plain light:\n{saved}");
    }
    let world = old.compile().unwrap();
    let l = &world.meta.lights[0];
    assert_eq!(
        (l.units, l.shape, l.half_size, l.two_sided, l.casts_shadow),
        (LightUnits::Stylised, LightShape::Point, [0.0; 2], false, true)
    );

    let bp = blueprint(NEW_LIGHTS).unwrap();
    let again = LevelBlueprint::from_toml_str(&bp.to_toml_string().unwrap()).unwrap();
    assert_eq!(again.lights, bp.lights, "the new keys round-trip through TOML");
    let again = LevelBlueprint::from_ron_str(&bp.to_ron_string().unwrap()).unwrap();
    assert_eq!(again.lights, bp.lights, "and through RON");

    let world = bp.compile().unwrap();
    let fire = &world.meta.lights[0];
    assert_eq!((fire.units, fire.shape, fire.half_size), (LightUnits::Candela, LightShape::Sphere, [0.15, 0.0]));
    assert_eq!((fire.intensity, fire.radius, fire.flicker, fire.casts_shadow), (900.0, 0.0, 0.2, true));
    assert!((fire.pos[2] - 0.8).abs() < 1.0e-6, "z is measured from the room floor");
    let panel = &world.meta.lights[1];
    assert_eq!((panel.units, panel.shape, panel.half_size), (LightUnits::Lumens, LightShape::Rect, [0.3, 0.2]));
    assert!(panel.two_sided && !panel.casts_shadow);

    // Unknown values and keys are still errors.
    assert!(blueprint(&OLD_LIGHT.replace("color =", "units = \"watts\"\ncolor =")).is_err());
    assert!(blueprint(&OLD_LIGHT.replace("color =", "source_size = 0.1\ncolor =")).is_err());
}

#[test]
fn non_finite_source_shapes_are_reported() {
    let mut world = blueprint(NEW_LIGHTS).unwrap().compile().unwrap();
    assert!(non_finite_values(&world).is_empty());
    world.meta.lights[0].half_size[0] = f32::NAN;
    let errors = non_finite_values(&world);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("light 'fire'") && errors[0].contains("half_size"), "{errors:?}");
}
