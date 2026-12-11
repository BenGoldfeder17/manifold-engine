//! `validate` reports NaN and infinite numbers that shape the world or place something in it, and
//! `validate::non_finite_values` lists the same messages for game code (issue 42).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::validate::{non_finite_values, validate};
use manifold_core::world::{EdgeKind, LevelMeta, Plane, Pose, World};
use manifold_core::LevelBlueprint;

/// One room with one actor, one NPC and one light; every number finite.
const LEVEL: &str = r#"
name = "non-finite check"
spawn = { room = "hall", x = 0.5, y = 0.5 }

[[rooms]]
id = "hall"
width = 3
depth = 2

[[actors]]
id = "lantern"
archetype = "static_prop"
room = "hall"
x = 1.5
y = 0.5
z_offset = 0.1
scale = 0.8
pitch_deg = 5.0
roll_deg = -3.0

[[npcs]]
id = "keeper"
name = "Keeper"
room = "hall"
x = 2.5
y = 1.5
yaw_deg = 180.0
mesh_asset = "test_only_figure"

[[lights]]
id = "lamp"
room = "hall"
x = 1.5
y = 1.5
color = [1.0, 0.8, 0.6]
spot_dir = [0.0, 0.0, -1.0]
spot_cos = 0.7
flicker = 0.2
"#;

/// More things to check, appended to [`LEVEL`]: NPC waypoints, a trigger, a force field, a
/// constraint, sky colours, a showcase and a kill plane.
const MORE: &str = r#"
[[npcs]]
id = "guide"
name = "Guide"
room = "hall"
x = 0.5
y = 1.5
mesh_asset = "test_only_figure"
behavior = "patrol"
waypoints = [
    { room = "hall", x = 0.5, y = 1.5 },
    { room = "hall", x = 2.5, y = 0.5, yaw_deg = 45.0 },
]

[[triggers]]
id = "plate"
room = "hall"
x = 2.5
y = 0.5
radius = 0.4

[[force_fields]]
id = "pad"
kind = "jump_pad"
room = "hall"
x = 1.5
y = 1.5
strength = 4.0
direction = [0.0, 0.3, 1.0]

[[constraints]]
id = "rope"
kind = "distance_rope"
actor_a = "lantern"
anchor_room = "hall"
anchor_x = 1.5
anchor_y = 0.5
anchor_z = 1.2

[[showcases]]
name = "overview"
pose = { room = "hall", x = 1.5, y = 1.0, yaw_deg = 90.0 }

[sky]
enabled = true
zenith_color = [0.1, 0.2, 0.6]
horizon_color = [0.5, 0.7, 0.9]
sun_dir = [0.4, 0.3, 0.86]
sun_color = [1.0, 0.95, 0.85]
sun_intensity = 2.0

[void]
kill_z = -6.0
"#;

fn compile(src: &str) -> World {
    LevelBlueprint::from_toml_str(src)
        .expect("parse")
        .compile()
        .expect("compile")
}

fn errors_naming<'a>(errors: &'a [String], parts: &[&str]) -> Vec<&'a String> {
    errors
        .iter()
        .filter(|e| parts.iter().all(|p| e.contains(p)))
        .collect()
}

#[test]
fn nan_floor_plane_is_an_error() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 1, 0.0, 2.0, mat::GRASS_TURF, mat::GRANITE, mat::SKY, true, 0);
    b.cell_mut(p.at(1, 0)).floor = Plane::sloped(f32::NAN, 0.0, 0.0);
    let w = b.finish(LevelMeta::default());

    let r = validate(&w);
    assert!(!r.ok(), "a NaN floor must be an error");
    assert_eq!(r.errors.len(), 1, "{:?}", r.errors);
    let msg = &r.errors[0];
    assert!(msg.starts_with(&format!("cell {}:", p.at(1, 0))), "{msg}");
    assert!(msg.contains("floor") && msg.contains("z=NaN"), "{msg}");
    assert_eq!(non_finite_values(&w), r.errors);
}

#[test]
fn infinite_ceiling_gradient_and_edge_lift_are_errors() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let mut w = b.finish(LevelMeta::default());
    w.cell_mut(p.at(0, 0)).ceil = Plane::sloped(2.5, f32::INFINITY, 0.0);
    // Both sides of the link between cells 1 and 2 carry the same infinite lift, so their sum is
    // infinite too: only the non-finite message may name it, not the asymmetric-lift check.
    w.cell_mut(p.at(1, 0)).edges[0].dz = f32::INFINITY;
    w.cell_mut(p.at(2, 0)).edges[2].dz = f32::INFINITY;

    let r = validate(&w);
    let ceil = format!("cell {}:", p.at(0, 0));
    assert!(
        !errors_naming(&r.errors, &[&ceil, "ceiling", "gx=inf"]).is_empty(),
        "{:?}",
        r.errors
    );
    for (cell, e) in [(p.at(1, 0), 0), (p.at(2, 0), 2)] {
        let at = format!("cell {cell} edge {e}:");
        assert!(
            !errors_naming(&r.errors, &[&at, "dz=inf"]).is_empty(),
            "{:?}",
            r.errors
        );
    }
    // The checks that would compute with the bad numbers stay quiet: no duplicate noise.
    assert!(errors_naming(&r.errors, &["clearance"]).is_empty(), "{:?}", r.errors);
    assert!(errors_naming(&r.errors, &["asymmetric"]).is_empty(), "{:?}", r.errors);
    assert_eq!(non_finite_values(&w), r.errors);
}

#[test]
fn non_finite_spawn_actor_npc_and_light_positions_are_errors() {
    let mut w = compile(LEVEL);
    assert!(validate(&w).ok(), "{:?}", validate(&w).errors);
    w.meta.actors[0].pose.x = f32::NAN;
    w.meta.npcs[0].pose.y = f32::INFINITY;
    w.meta.lights[0].pos[2] = f32::NAN;
    w.meta.spawn.yaw = f32::NAN;

    let r = validate(&w);
    assert_eq!(r.errors.len(), 4, "{:?}", r.errors);
    for (item, value) in [
        ("actor 'lantern'", "x=NaN"),
        ("npc 'keeper'", "y=inf"),
        ("light 'lamp'", "NaN"),
        ("spawn pose", "yaw=NaN"),
    ] {
        assert_eq!(
            errors_naming(&r.errors, &[item, value, "non-finite"]).len(),
            1,
            "expected one error naming {item}: {:?}",
            r.errors
        );
    }
    assert_eq!(non_finite_values(&w), r.errors);
}

#[test]
fn other_non_finite_level_values_are_errors() {
    let mut w = compile(&format!("{LEVEL}{MORE}"));
    w.meta.npcs[1].waypoints[1].x = f32::NEG_INFINITY;
    w.meta.triggers[0].radius = f32::NAN;
    w.meta.force_fields[0].direction[1] = f32::NAN;
    w.meta.constraints[0].anchor_pos[0] = f32::INFINITY;
    w.meta.showcases[0].1.yaw = f32::NAN;
    w.meta.sky.sun_dir[2] = f32::NAN;
    w.meta.fog_density = f32::INFINITY;
    w.meta.kill_z = Some(f32::NAN);
    w.meta.lights[0].spot_cos = f32::NAN;
    w.meta.actors[0].scale = f32::INFINITY;

    let r = validate(&w);
    for item in [
        "npc 'guide' waypoint 1",
        "trigger 'plate'",
        "force field 'pad'",
        "constraint 'rope'",
        "showcase 'overview'",
        "sky",
        "fog_density=inf",
        "kill_z=NaN",
        "light 'lamp'",
        "actor 'lantern'",
    ] {
        assert!(
            !errors_naming(&r.errors, &[item, "non-finite"]).is_empty(),
            "expected an error naming {item}: {:?}",
            r.errors
        );
    }
    assert_eq!(non_finite_values(&w), r.errors);
}

#[test]
fn messages_stop_at_two_hundred() {
    let mut b = WorldBuilder::new();
    b.euclidean_room(16, 16, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let mut w = b.finish(LevelMeta::default());
    for c in &mut w.cells {
        c.floor.z = f32::NAN;
    }
    assert_eq!(non_finite_values(&w).len(), 200);
    assert_eq!(validate(&w).errors.len(), 200);
}

#[test]
fn finite_worlds_have_no_messages() {
    // Rust-built: a sloped floor, a lifted link between two rooms and a flipped seam to a third.
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let c = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let d = b.euclidean_room(1, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    b.cell_mut(a.at(1, 0)).floor = Plane::sloped(0.05, 0.1, -0.05);
    b.link_ex(a.at(2, 0), 0, c.at(0, 0), 2, EdgeKind::Open, false, 0.25);
    b.seam(&c, 1, 0, &d, 0, 0, 1, EdgeKind::Open, true, 0.0);
    let built = b.finish(LevelMeta {
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    assert!(built.cells.iter().any(|c| c.edges.iter().any(|e| e.dz != 0.0)));
    assert!(built.cells.iter().any(|c| c.edges.iter().any(|e| e.flip)));

    // Blueprint-built: everything the checks read, with ordinary values.
    let compiled = compile(&format!("{LEVEL}{MORE}"));
    assert_eq!(compiled.meta.npcs[1].waypoints.len(), 2);
    assert!(compiled.meta.kill_z.is_some() && compiled.meta.sky.enabled);

    for (name, w) in [("built", &built), ("compiled", &compiled)] {
        assert!(non_finite_values(w).is_empty(), "{name}: {:?}", non_finite_values(w));
        let r = validate(w);
        assert!(r.ok(), "{name}: {:?}", r.errors);
    }
}
