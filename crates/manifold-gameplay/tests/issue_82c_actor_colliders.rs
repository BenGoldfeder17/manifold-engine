//! An actor's collider comes from its `[actors.physics]` keys when they are set: `radius` and
//! `height` size the cylinder, `half_extents` makes a box turned with the actor's yaw, and
//! `pushable` overrides the list of pushable meshes; with none set the old automatic rule holds
//! (#82).

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_core::world::ActorPhysicsDef;
use manifold_gameplay::{DEFAULT_PUSHABLE_MESHES, GameSession};
use manifold_physics::rigid::{ColliderShape, RigidBody};

/// Target height (cells) of the unlisted mesh made here.
const BENCH_HEIGHT: f32 = 0.8;

const HEADER: &str = r#"
name = "colliders"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 6
depth = 6
"#;

/// The starter registry plus `test_bench`, a mesh that is not in the pushable list.
fn assets() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.4, -0.15, 0.0], [0.4, 0.15, 0.4], [0.5, 0.4, 0.3, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let bench = MeshAsset::finish_full(
        "test_bench",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        BENCH_HEIGHT,
    );
    reg.add_mesh(bench, false).unwrap();
    reg
}

fn blueprint(actors: &str) -> Result<LevelBlueprint, String> {
    LevelBlueprint::from_toml_str(&format!("{HEADER}{actors}"))
}

fn session(actors: &str) -> GameSession {
    let world = blueprint(actors)
        .expect("the blueprint parses")
        .compile()
        .expect("the blueprint compiles");
    GameSession::new(world, assets(), PostProfile::CleanModern)
}

fn body<'a>(s: &'a GameSession, id: &str) -> &'a RigidBody {
    let actor = s.actors.iter().find(|a| a.id == id).expect("actor exists");
    s.physics
        .body(actor.body_id.expect("actor has a body"))
        .expect("body exists")
}

fn body_id(s: &GameSession, id: &str) -> manifold_physics::rigid::BodyId {
    s.actors.iter().find(|a| a.id == id).unwrap().body_id.unwrap()
}

fn warnings_about<'a>(s: &'a GameSession, id: &str) -> Vec<&'a String> {
    s.setup_warnings
        .iter()
        .filter(|w| w.contains(&format!("actor '{id}'")))
        .collect()
}

/// The collider rule before `[actors.physics]` had shape keys.
fn old_shape(target_h: f32, scale: f32) -> ColliderShape {
    ColliderShape::Cylinder {
        radius: (0.20 * scale).clamp(0.10, 0.34),
        height: target_h.clamp(0.24, 1.35),
    }
}

fn cylinder(shape: ColliderShape) -> (f32, f32) {
    match shape {
        ColliderShape::Cylinder { radius, height } => (radius, height),
        other => panic!("expected a cylinder, got {other:?}"),
    }
}

#[test]
fn default_collider_is_unchanged() {
    let s = session(
        r#"
[[actors]]
id = "crate"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
scale = 1.3
mesh_asset = "cargo_crate"
[[actors]]
id = "bench"
archetype = "static_prop"
room = "a"
x = 3.5
y = 1.5
scale = 0.6
mesh_asset = "test_bench"
[[actors]]
id = "bare"
archetype = "static_prop"
room = "a"
x = 3.5
y = 3.5
scale = 2.0
"#,
    );
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let crate_h = AssetRegistry::builtin_starter()
        .mesh("cargo_crate")
        .expect("cargo_crate exists")
        .target_height;

    let c = body(&s, "crate");
    assert_eq!(c.shape, old_shape(crate_h * 1.3, 1.3));
    assert_eq!(c.mass, 15.0);
    assert_eq!(c.restitution, 0.28);
    assert!(c.can_be_pushed && c.inv_mass() > 0.0);

    let b = body(&s, "bench");
    assert_eq!(b.shape, old_shape(BENCH_HEIGHT * 0.6, 0.6));
    assert_eq!(b.inv_mass(), 0.0);
    assert!(!b.can_be_pushed);

    // No mesh: 0.65 cells high whatever the scale.
    let bare = body(&s, "bare");
    assert_eq!(bare.shape, old_shape(0.65, 2.0));
    assert!(!bare.can_be_pushed);
}

#[test]
fn radius_and_height_set_the_cylinder() {
    let s = session(
        r#"
[[actors]]
id = "big"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
scale = 2.5
mesh_asset = "test_bench"
[actors.physics]
radius = 0.8
height = 1.2
[[actors]]
id = "small"
archetype = "static_prop"
room = "a"
x = 3.5
y = 3.5
scale = 0.5
mesh_asset = "test_bench"
[actors.physics]
radius = 0.8
height = 1.2
[[actors]]
id = "only_height"
archetype = "static_prop"
room = "a"
x = 4.5
y = 1.5
scale = 1.0
mesh_asset = "test_bench"
[actors.physics]
height = 2.0
"#,
    );
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    for id in ["big", "small"] {
        assert_eq!(
            body(&s, id).shape,
            ColliderShape::Cylinder { radius: 0.8, height: 1.2 },
            "{id}: the keys are not scaled"
        );
    }
    // Unset radius keeps the automatic one; a set height is not clamped to 1.35.
    assert_eq!(
        body(&s, "only_height").shape,
        ColliderShape::Cylinder { radius: 0.20, height: 2.0 }
    );
}

#[test]
fn half_extents_make_a_box() {
    let s = session(
        r#"
[[actors]]
id = "hedge"
archetype = "static_prop"
room = "a"
x = 2.5
y = 2.5
yaw_deg = 90.0
scale = 1.7
mesh_asset = "test_bench"
[actors.physics]
half_extents = [0.9, 0.25, 0.4]
"#,
    );
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let b = body(&s, "hedge");
    assert_eq!(b.shape, ColliderShape::Box { half_extents: [0.9, 0.25, 0.4] });
    let actor = s.actors.iter().find(|a| a.id == "hedge").unwrap();
    assert!((actor.pose.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    assert_eq!(b.pose.yaw, actor.pose.yaw, "the box turns with the actor");
}

#[test]
fn pushable_overrides_the_list() {
    assert_eq!(
        DEFAULT_PUSHABLE_MESHES,
        &["cargo_crate", "oil_drum", "explosive_barrel", "traffic_cone", "wooden_pallet"]
    );
    let mut s = session(
        r#"
[[actors]]
id = "fixed_crate"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
mesh_asset = "cargo_crate"
[actors.physics]
pushable = false
[[actors]]
id = "plain_crate"
archetype = "static_prop"
room = "a"
x = 3.5
y = 1.5
mesh_asset = "cargo_crate"
[[actors]]
id = "loose_bench"
archetype = "static_prop"
room = "a"
x = 3.5
y = 3.5
mesh_asset = "test_bench"
[actors.physics]
pushable = true
"#,
    );
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);

    let fixed = body(&s, "fixed_crate");
    assert!(!fixed.can_be_pushed, "pushable = false stops shoving");
    assert_eq!(fixed.mass, 15.0, "a listed mesh keeps its 15 kg body");
    assert!(fixed.inv_mass() > 0.0, "and stays dynamic");

    let loose = body(&s, "loose_bench");
    assert!(loose.can_be_pushed);
    assert!(loose.inv_mass() > 0.0);
    assert_eq!(loose.mass, 15.0);
    assert_eq!(loose.restitution, 0.28);

    let (fixed_id, plain_id) = (body_id(&s, "fixed_crate"), body_id(&s, "plain_crate"));
    assert!(!s.physics.grab_body(fixed_id), "pushable = false stops picking up");
    assert!(s.physics.grab_body(plain_id));
}

#[test]
fn bad_values_warn_and_fall_back() {
    let s = session(
        r#"
[[actors]]
id = "neg"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
mesh_asset = "test_bench"
[actors.physics]
radius = -1.0
[[actors]]
id = "not_a_number"
archetype = "static_prop"
room = "a"
x = 2.5
y = 1.5
mesh_asset = "test_bench"
[actors.physics]
height = nan
[[actors]]
id = "flat_box"
archetype = "static_prop"
room = "a"
x = 3.5
y = 1.5
mesh_asset = "test_bench"
[actors.physics]
half_extents = [1.0, 0.0, 0.5]
[[actors]]
id = "box_and_radius"
archetype = "static_prop"
room = "a"
x = 4.5
y = 1.5
mesh_asset = "test_bench"
[actors.physics]
half_extents = [0.5, 0.5, 0.5]
radius = 0.5
[[actors]]
id = "stalker"
archetype = "stalker_ai"
room = "a"
x = 4.5
y = 4.5
[actors.physics]
pushable = true
"#,
    );
    let auto = old_shape(BENCH_HEIGHT, 1.0);

    let w = warnings_about(&s, "neg");
    assert_eq!(w.len(), 1, "{:?}", s.setup_warnings);
    assert!(w[0].contains("physics.radius") && w[0].contains("-1"), "{}", w[0]);
    assert_eq!(body(&s, "neg").shape, auto);

    let w = warnings_about(&s, "not_a_number");
    assert_eq!(w.len(), 1, "{:?}", s.setup_warnings);
    assert!(w[0].contains("physics.height"), "{}", w[0]);
    assert_eq!(body(&s, "not_a_number").shape, auto);

    let w = warnings_about(&s, "flat_box");
    assert_eq!(w.len(), 1, "{:?}", s.setup_warnings);
    assert!(w[0].contains("physics.half_extents"), "{}", w[0]);
    assert_eq!(body(&s, "flat_box").shape, auto);

    let w = warnings_about(&s, "box_and_radius");
    assert_eq!(w.len(), 1, "{:?}", s.setup_warnings);
    assert!(w[0].contains("ignored") && w[0].contains("physics.radius"), "{}", w[0]);
    assert_eq!(
        body(&s, "box_and_radius").shape,
        ColliderShape::Box { half_extents: [0.5, 0.5, 0.5] }
    );

    let w = warnings_about(&s, "stalker");
    assert_eq!(w.len(), 1, "{:?}", s.setup_warnings);
    assert!(w[0].contains("physics.pushable"), "{}", w[0]);
    let st = body(&s, "stalker");
    assert_eq!(st.inv_mass(), 0.0, "a stalker keeps its static hitbox");
    assert!(!st.can_be_pushed);
}

#[test]
fn unknown_physics_key_is_an_error() {
    let err = blueprint(
        r#"
[[actors]]
id = "typo"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
[actors.physics]
half_extent = [0.5, 0.5, 0.5]
"#,
    )
    .expect_err("a misspelt physics key is an error");
    assert!(err.contains("half_extent"), "{err}");
}

#[test]
fn runtime_spawn_uses_the_keys() {
    let mut s = session(
        r#"
[[actors]]
id = "template"
archetype = "static_prop"
room = "a"
x = 1.5
y = 1.5
mesh_asset = "test_bench"
"#,
    );
    let mut def = s.world.meta.actors[0].clone();
    def.id = "spawned".into();
    def.pose.x = 0.2;
    def.physics.radius = 0.45;
    let i = s.spawn_actor_from_def(&def);
    let bid = s.actors[i].body_id.expect("a body");
    let (radius, height) = cylinder(s.physics.body(bid).unwrap().shape);
    assert_eq!(radius, 0.45);
    assert_eq!(height, BENCH_HEIGHT);
}

#[test]
fn toml_round_trip() {
    let text = toml::to_string(&ActorPhysicsDef::default()).expect("serialises");
    let table: toml::Table = toml::from_str(&text).expect("a table");
    for key in ["radius", "half_extents", "height", "pushable"] {
        assert!(!table.contains_key(key), "{key} written for a default def: {text}");
    }
    let back: ActorPhysicsDef = toml::from_str(&text).expect("parses back");
    assert_eq!(back, ActorPhysicsDef::default());
}
