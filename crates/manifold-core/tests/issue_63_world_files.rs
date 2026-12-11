//! World files: `World::{to_ron_string, from_ron_str, to_json_string, from_json_str}`.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Plane, Pose, World};

/// Two rooms with sloped floors, a flipped seam between them, a one-way link to a third room,
/// a pillar and a ceiling light. Slopes use values with no short decimal form (1/3, 0.1 * 7).
fn sample_world() -> World {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 2);
    let r = b.euclidean_room(2, 2, 0.25, 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let c = b.euclidean_room(1, 1, 0.5, 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.cell_mut(a.at(1, 0)).floor = Plane::sloped(0.0, 1.0 / 3.0, 0.1 * 7.0);
    b.cell_mut(r.at(0, 1)).floor = Plane::sloped(0.25, -0.2, 0.05);
    b.cell_mut(r.at(1, 1)).light = Light::Flicker;
    b.seam(&a, 0, 0, &r, 2, 0, 2, EdgeKind::Open, true, 0.25);
    b.link_one_way(r.at(1, 0), 0, c.at(0, 0), 2, EdgeKind::Open, false, 0.25);
    b.pillar(a.at(1, 1), 2);
    b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.3),
        ..LevelMeta::default()
    })
}

#[test]
fn ron_and_json_round_trip() {
    let w = sample_world();
    // The sample has what the issue names: a sloped floor, a flipped seam, a one-way edge,
    // a pillar and a light.
    assert!(w.cells.iter().any(|c| c.floor.gx != 0.0));
    assert!(w.cells.iter().any(|c| c.edges.iter().any(|e| e.flip)));
    assert!(w.cells.iter().any(|c| c.edges.iter().any(|e| e.no_return)));
    assert!(w.cells.iter().any(|c| c.pillars != 0));
    assert!(w.cells.iter().any(|c| c.light != Light::None));

    let ron = w.to_ron_string().expect("RON");
    assert_eq!(World::from_ron_str(&ron).expect("RON back"), w);

    let json = w.to_json_string().expect("JSON");
    assert_eq!(World::from_json_str(&json).expect("JSON back"), w);
}

#[test]
fn garbage_is_an_error() {
    let ron = World::from_ron_str("this is not a world").unwrap_err();
    assert!(ron.contains("RON"), "{ron}");
    let json = World::from_json_str("{\"cells\": 3}").unwrap_err();
    assert!(json.contains("JSON"), "{json}");
    // A blueprint is not a world file.
    assert!(World::from_json_str("{\"rooms\": []}").is_err());
}

#[test]
fn non_finite_values_do_not_come_back_as_a_valid_world() {
    let mut w = sample_world();
    w.cells[1].floor.z = f32::NAN;
    // Either writing fails, or what was written does not read back as a world that validates.
    for (to, from) in [
        (
            World::to_ron_string as fn(&World) -> Result<String, String>,
            World::from_ron_str as fn(&str) -> Result<World, String>,
        ),
        (World::to_json_string, World::from_json_str),
    ] {
        match to(&w) {
            Err(e) => assert!(!e.is_empty()),
            Ok(s) => {
                if let Ok(back) = from(&s) {
                    assert!(!manifold_core::validate(&back).errors.is_empty());
                }
            }
        }
    }
}
