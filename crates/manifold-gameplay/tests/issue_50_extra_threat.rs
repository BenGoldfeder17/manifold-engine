//! Game-made enemies drive the threat parameter (#50): `GameSession::extra_threat` is maxed into
//! the step's `threat_level` and `post.threat`, next to the built-in stalkers' threat.

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::World;
use manifold_gameplay::{GameSession, PlayerInput};

/// A 6 x 1 room with the player at the west end; `actors` is appended to the blueprint.
fn world(actors: &str) -> World {
    let toml = format!(
        r#"
name = "threat"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 6
depth = 1
{actors}
"#
    );
    LevelBlueprint::from_toml_str(&toml).unwrap().compile().unwrap()
}

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn step(s: &mut GameSession) -> f32 {
    s.step(&PlayerInput::default(), 1.0 / 60.0).threat_level
}

#[test]
fn extra_threat_reaches_the_step_output() {
    let mut s = session(world(""));
    assert_eq!(s.extra_threat, 0.0, "default");
    assert_eq!(step(&mut s), 0.0, "no stalker, no extra threat");

    s.extra_threat = 0.7;
    assert_eq!(step(&mut s), 0.7);
    assert_eq!(s.post.threat, 0.7);
    assert_eq!(s.extra_threat, 0.7, "the session never changes the field");

    s.extra_threat = 3.0;
    assert_eq!(step(&mut s), 1.0, "clamped to 1");
    assert_eq!(s.post.threat, 1.0);
    assert_eq!(s.extra_threat, 3.0);

    s.extra_threat = -2.0;
    assert_eq!(step(&mut s), 0.0, "clamped to 0");

    s.extra_threat = f32::NAN;
    assert_eq!(step(&mut s), 0.0, "NaN adds nothing");
    assert_eq!(s.post.threat, 0.0);

    s.extra_threat = f32::INFINITY;
    assert_eq!(step(&mut s), 0.0, "infinity adds nothing");
}

#[test]
fn stalker_threat_still_wins_when_higher() {
    // A stalker three cells east, in plain sight: distance term 1 - 3/10 = 0.7, sight floor 0.85.
    let actors = r#"
[[actors]]
id = "stalker"
archetype = "stalker_ai"
room = "r"
x = 3.5
y = 0.5
"#;
    let mut s = session(world(actors));
    assert_eq!(s.actors.len(), 1);
    s.extra_threat = 0.3;
    assert_eq!(step(&mut s), 0.85, "the stalker's threat is higher");
    assert_eq!(s.post.threat, 0.85);

    // And the game's threat wins when it is the higher one.
    let mut s = session(world(actors));
    s.extra_threat = 0.95;
    assert_eq!(step(&mut s), 0.95);
}

#[test]
fn paused_session_reports_zero() {
    let mut s = session(world(""));
    s.extra_threat = 0.7;
    s.status = GameStatus::Paused;
    assert_eq!(step(&mut s), 0.0, "not playing: no threat");
}
