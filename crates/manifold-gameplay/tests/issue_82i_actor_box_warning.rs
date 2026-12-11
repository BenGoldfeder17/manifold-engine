//! An actor whose `[actors.physics] half_extents` reach past what the player-vs-body tests look
//! for (`manifold_physics::MAX_PLAYER_BODY_REACH`) still gets its box, and one warning in
//! `setup_warnings` advising to split it, from a level and from `spawn_actor_from_def` (#82).

use manifold_assets::AssetRegistry;
use manifold_core::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_gameplay::GameSession;
use manifold_physics::rigid::ColliderShape;

fn session(half_extents: &str) -> GameSession {
    let toml = format!(
        r#"
name = "box_warning"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 12
depth = 12
[[actors]]
id = "wall"
archetype = "static_prop"
room = "a"
x = 6.0
y = 6.0
[actors.physics]
half_extents = {half_extents}
"#
    );
    let world = LevelBlueprint::from_toml_str(&toml)
        .expect("the blueprint parses")
        .compile()
        .expect("the blueprint compiles");
    GameSession::new(world, AssetRegistry::empty(), PostProfile::CleanModern)
}

fn warnings_about<'a>(s: &'a GameSession, id: &str) -> Vec<&'a String> {
    s.setup_warnings
        .iter()
        .filter(|w| w.contains(&format!("actor '{id}'")))
        .collect()
}

fn shape_of(s: &GameSession, id: &str) -> ColliderShape {
    let actor = s.actors.iter().find(|a| a.id == id).expect("actor exists");
    s.physics
        .body(actor.body_id.expect("actor has a body"))
        .expect("body exists")
        .shape
}

#[test]
fn oversize_actor_box_is_warned_once() {
    // Half diagonal 5.0 cells: 5.18 with the player's radius, past the 4.95 limit.
    let mut s = session("[4.0, 3.0, 0.5]");
    let def = s
        .world
        .meta
        .actors
        .iter()
        .find(|d| d.id == "wall")
        .expect("the level actor's definition")
        .clone();
    let mut second = def;
    second.id = "wall_b".into();
    s.spawn_actor_from_def(&second);

    for id in ["wall", "wall_b"] {
        assert_eq!(
            shape_of(&s, id),
            ColliderShape::Box { half_extents: [4.0, 3.0, 0.5] },
            "{id}: the box is still used"
        );
        let w = warnings_about(&s, id);
        assert_eq!(w.len(), 1, "{id}: {:?}", s.setup_warnings);
        assert!(w[0].contains("half diagonal of 5.00 cells"), "{}", w[0]);
        assert!(w[0].contains("8 portal steps"), "{}", w[0]);
        assert!(w[0].contains("4.77"), "{}", w[0]);
        assert!(w[0].contains("split it"), "{}", w[0]);
    }
}

#[test]
fn ordinary_actor_box_is_not_warned() {
    let s = session("[1.0, 0.5, 0.5]");
    assert_eq!(shape_of(&s, "wall"), ColliderShape::Box { half_extents: [1.0, 0.5, 0.5] });
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
}
