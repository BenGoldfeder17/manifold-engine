//! Regression tests for defects found in the 2026-12-09 review of manifold-core.

use manifold_core::consts::{BODY_H, BODY_R, EYE};
use manifold_core::{Body, LevelBlueprint, Surf, World, march, try_move, validate};

fn body() -> Body {
    Body {
        radius: BODY_R,
        height: BODY_H,
    }
}

fn compile(src: &str) -> World {
    LevelBlueprint::from_toml_str(src)
        .expect("parse")
        .compile()
        .expect("compile")
}

/// Walk straight along `dir` (unit, chart of the start cell) in small steps; returns final (cell, p).
fn walk(world: &World, cell: u32, p: [f32; 2], dir: [f32; 2], dist: f32) -> (u32, [f32; 2]) {
    let (mut cell, mut p, mut dir) = (cell, p, dir);
    let steps = (dist / 0.05).ceil() as usize;
    for _ in 0..steps {
        let m = try_move(world, cell, p, [dir[0] * 0.05, dir[1] * 0.05], body());
        cell = m.cell;
        p = m.p;
        dir = m.xf.dir(dir);
    }
    (cell, p)
}

const ONE_WAY_LEVEL: &str = r#"
name = "one way"
spawn = { room = "a", x = 0.5, y = 0.5 }

[[rooms]]
id = "a"
width = 1
depth = 1

[[rooms]]
id = "b"
width = 2
depth = 1

[[connections]]
from_room = "a"
from_side = "east"
to_room = "b"
to_side = "west"
kind = "door"
one_way = true
"#;

#[test]
fn one_way_connection_validates_walks_forward_and_blocks_return() {
    let world = compile(ONE_WAY_LEVEL);
    let rep = validate(&world);
    assert!(rep.ok(), "errors: {:?}", rep.errors);
    assert_eq!(rep.stats.one_way, 1);

    let a = world.meta.spawn.cell;
    // Walk east from room a through the one-way door into room b.
    let (cell, p) = walk(&world, a, [0.5, 0.5], [1.0, 0.0], 1.0);
    assert_ne!(cell, a, "body must pass through the one-way door");
    assert!(p[0] > 0.3, "body must not be stuck in the doorway: {p:?}");

    // Walking back west must be refused.
    let (back_cell, _) = walk(&world, cell, p, [-1.0, 0.0], 1.5);
    assert_eq!(back_cell, cell, "walking back through a one-way door must be blocked");

    // But rays still see through the arrival doorway into room a.
    let h = march(&world, cell, [p[0], 0.5, EYE], [-1.0, 0.0, 0.0], 20.0, 16);
    assert_eq!(h.surf, Surf::Wall);
    assert_eq!(h.cell, a, "ray from b must reach room a's far wall, got {h:?}");
}

const MIRROR_SEAM_LEVEL: &str = r#"
name = "mirror seam"
spawn = { room = "a", x = 0.5, y = 0.5 }

[[rooms]]
id = "a"
width = 1
depth = 2
pillars = [[1, 1]]

[[rooms]]
id = "b"
width = 1
depth = 2

[[connections]]
from_room = "a"
from_side = "east"
to_room = "b"
to_side = "west"
length = 2
kind = "open"
flip = true
"#;

#[test]
fn vertex_ring_walks_through_mirror_gluings() {
    let world = compile(MIRROR_SEAM_LEVEL);
    // The interior seam vertex touches all four cells; the pillar must be placed in all of them.
    let with_pillar = world.cells.iter().filter(|c| c.pillars != 0).count();
    assert_eq!(with_pillar, 4, "pillar must propagate across the mirror seam");
    let a0 = world.meta.spawn.cell;
    let (ring, closed) = manifold_core::vertex_ring(&world, a0, 1);
    assert!(closed, "interior seam vertex is a closed ring: {ring:?}");
    assert_eq!(ring.len(), 4);
    let rep = validate(&world);
    assert!(rep.ok(), "errors: {:?}", rep.errors);
    assert_eq!(rep.stats.odd_corners, [0, 0, 0], "a mirror seam is flat: {rep:?}");
    assert!(rep.warnings.is_empty(), "warnings: {:?}", rep.warnings);
}

#[test]
fn mirror_corridor_end_corners_are_not_counted_as_cone_points() {
    let world = compile(
        r#"
name = "mobius"
spawn = { room = "hall", x = 1.5, y = 0.5 }
[[rooms]]
id = "hall"
width = 3
depth = 1
[[connections]]
from_room = "hall"
from_side = "east"
to_room = "hall"
to_side = "west"
kind = "open"
flip = true
"#,
    );
    let rep = validate(&world);
    assert!(rep.ok(), "errors: {:?}", rep.errors);
    assert_eq!(rep.stats.odd_corners, [0, 0, 0]);
}

#[test]
fn one_way_into_an_edge_that_leads_elsewhere_keeps_that_link() {
    let src = format!(
        "{ONE_WAY_LEVEL}\n{}",
        r#"
[[rooms]]
id = "c"
width = 1
depth = 1
"#
    );
    // Link b.west <-> c.east first (two-way), then the one-way a -> b.west.
    let mut bp = LevelBlueprint::from_toml_str(&src).unwrap();
    let one_way = bp.connections.remove(0);
    let mut two_way = one_way.clone();
    two_way.from_room = "c".into();
    two_way.from_side = manifold_core::CardinalSide::East;
    two_way.one_way = false;
    bp.connections = vec![two_way, one_way];
    let world = bp.compile().unwrap();
    let rep = validate(&world);
    assert!(rep.ok(), "errors: {:?}", rep.errors);

    let a = world.meta.spawn.cell;
    let (cell, p) = walk(&world, a, [0.5, 0.5], [1.0, 0.0], 1.0);
    assert_ne!(cell, a);
    // Back through b.west now leads to room c, which is walkable.
    let (back, _) = walk(&world, cell, p, [-1.0, 0.0], 1.0);
    assert_ne!(back, a, "the door behind leads elsewhere, not back to a");
    assert_ne!(back, cell);
}
