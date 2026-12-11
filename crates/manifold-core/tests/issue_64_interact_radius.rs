//! `[[actors]] interact_radius` compiles into `ActorSpawnDef::interact_radius`, and a value
//! that is not a finite number > 0 is a validation warning (#64).

use manifold_core::LevelBlueprint;
use manifold_core::validate::validate;

fn compile(actors: &str) -> manifold_core::world::World {
    let src = format!(
        r#"
name = "reach"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 3
depth = 1
{actors}
"#
    );
    LevelBlueprint::from_toml_str(&src)
        .and_then(|bp| bp.compile())
        .expect("the blueprint compiles")
}

fn actor(id: &str, x: f32, radius: &str) -> String {
    format!(
        "[[actors]]\nid = \"{id}\"\narchetype = \"static_prop\"\nroom = \"a\"\nx = {x}\ny = 0.5\ntag = \"pickup\"\n{radius}\n"
    )
}

fn radius_warnings(world: &manifold_core::world::World) -> Vec<String> {
    validate(world)
        .warnings
        .into_iter()
        .filter(|w| w.contains("interact_radius"))
        .collect()
}

#[test]
fn interact_radius_compiles_and_bad_values_warn() {
    let good = compile(&(actor("set", 1.5, "interact_radius = 0.8") + &actor("unset", 2.5, "")));
    assert_eq!(good.meta.actors[0].interact_radius, Some(0.8));
    assert_eq!(good.meta.actors[1].interact_radius, None);
    assert!(radius_warnings(&good).is_empty());

    let bad = compile(&(actor("zero", 1.5, "interact_radius = 0.0") + &actor("neg", 2.5, "interact_radius = -2.0")));
    let w = radius_warnings(&bad);
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].contains("'zero'") && w[1].contains("'neg'"), "{w:?}");
}
