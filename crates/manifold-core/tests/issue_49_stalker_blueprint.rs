//! `[actors.stalker]` in a blueprint compiles into `ActorSpawnDef::stalker`; unknown keys are
//! errors, an absent table is the default tuning, and bad values are validation warnings (#49).

use manifold_core::LevelBlueprint;
use manifold_core::validate::validate;
use manifold_core::world::{StalkerTuning, World};

fn blueprint(actors: &str) -> Result<LevelBlueprint, String> {
    let src = format!(
        r#"
name = "stalker_tuning"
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
}

fn compile(actors: &str) -> Result<World, String> {
    blueprint(actors).and_then(|bp| bp.compile())
}

const TUNED: &str = r#"
[[actors]]
id = "tuned"
archetype = "stalker_ai"
room = "a"
x = 2.5
y = 0.5
[actors.stalker]
chase_speed = 3.0
hearing_cells = 5

[[actors]]
id = "plain"
archetype = "stalker_ai"
room = "a"
x = 1.5
y = 0.5
"#;

#[test]
fn stalker_table_compiles_into_the_spawn_def() {
    let world = compile(TUNED).expect("the blueprint compiles");
    let tuned = &world.meta.actors[0];
    assert_eq!(tuned.id, "tuned");
    assert_eq!(tuned.stalker.chase_speed, 3.0);
    assert_eq!(tuned.stalker.hearing_cells, 5);
    // Keys left out keep their defaults.
    assert_eq!(tuned.stalker.patrol_speed, StalkerTuning::default().patrol_speed);
    assert_eq!(tuned.stalker.catch_margin, StalkerTuning::default().catch_margin);
    // An actor without the table has the default tuning.
    assert_eq!(world.meta.actors[1].stalker, StalkerTuning::default());

    let unknown = TUNED.replace("hearing_cells = 5", "hearing_range = 5");
    let err = compile(&unknown).expect_err("an unknown key in [actors.stalker] is an error");
    assert!(err.contains("hearing_range"), "error names the key: {err}");
}

#[test]
fn default_tuning_is_not_written_back() {
    let bp = blueprint(TUNED).expect("parses");
    let toml = bp.to_toml_string().expect("serializes");
    assert_eq!(toml.matches("[actors.stalker]").count(), 1, "only the tuned actor's table:\n{toml}");
    let back = LevelBlueprint::from_toml_str(&toml).expect("round trip parses");
    assert_eq!(back.actors[0].stalker.chase_speed, 3.0);
    assert_eq!(back.actors[1].stalker, StalkerTuning::default());
}

#[test]
fn bad_tuning_is_a_validation_warning() {
    let good = compile(TUNED).expect("compiles");
    let r = validate(&good);
    assert!(
        !r.warnings.iter().any(|w| w.contains("stalker")),
        "no stalker warning for good tuning: {:?}",
        r.warnings
    );

    let mut bad = good.clone();
    bad.meta.actors[0].stalker.chase_speed = -1.0;
    bad.meta.actors[1].stalker.catch_margin = f32::NAN;
    let r = validate(&bad);
    let stalker: Vec<&String> = r.warnings.iter().filter(|w| w.contains("stalker")).collect();
    assert_eq!(stalker.len(), 2, "{stalker:?}");
    assert!(stalker[0].contains("'tuned'") && stalker[0].contains("chase_speed"), "{}", stalker[0]);
    assert!(stalker[1].contains("'plain'") && stalker[1].contains("catch_margin"), "{}", stalker[1]);
    assert!(
        !r.errors.iter().any(|e| e.contains("stalker")),
        "bad tuning is a warning, not an error: {:?}",
        r.errors
    );
}
