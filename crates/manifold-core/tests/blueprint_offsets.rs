//! Wall offsets and `[[connections]]` pairing in blueprints, as AGENTS.md documents them:
//! offsets count counter-clockwise, and the two walls are paired in opposite order unless `flip`.

use manifold_core::LevelBlueprint;
use manifold_core::world::World;

/// Room `a` is 2 wide and 4 deep, room `b` 3 wide and 4 deep; cells are numbered row by row.
fn a(x: u32, y: u32) -> u32 {
    y * 2 + x
}
fn b(x: u32, y: u32) -> u32 {
    8 + y * 3 + x
}

fn level(connection: &str) -> World {
    let src = format!(
        r#"
name = "offsets"
geometry_mode = "non_euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 2
depth = 4
[[rooms]]
id = "b"
width = 3
depth = 4
[[connections]]
{connection}
"#
    );
    LevelBlueprint::from_toml_str(&src).and_then(|bp| bp.compile()).expect("level compiles")
}

const EAST: usize = 0;
const NORTH: usize = 1;
const WEST: u8 = 2;
const SOUTH: u8 = 3;

#[test]
fn facing_walls_meet_on_the_same_rows_with_to_offset_depth_minus_length_minus_row() {
    // Rows 1 and 2 of a's east wall to the same rows of b's west wall: 4 - 2 - 1 = 1.
    let w = level(
        "from_room = \"a\"\nfrom_side = \"east\"\nfrom_offset = 1\nto_room = \"b\"\nto_side = \"west\"\nto_offset = 1\nlength = 2",
    );
    for y in [1, 2] {
        let e = &w.cell(a(1, y)).edges[EAST];
        assert!(e.linked(), "row {y} is linked");
        assert_eq!((e.to, e.to_edge), (b(0, y), WEST), "row {y}");
    }
    assert!(!w.cell(a(1, 0)).edges[EAST].linked());
    assert!(!w.cell(a(1, 3)).edges[EAST].linked());
}

#[test]
fn a_single_door_on_row_zero_needs_the_last_offset_on_the_facing_wall() {
    // West offsets run north to south, so row 0 of b's west wall is offset depth - 1 = 3.
    let w = level(
        "from_room = \"a\"\nfrom_side = \"east\"\nfrom_offset = 0\nto_room = \"b\"\nto_side = \"west\"\nto_offset = 3",
    );
    let e = &w.cell(a(1, 0)).edges[EAST];
    assert_eq!((e.to, e.to_edge), (b(0, 0), WEST));
    // The naive `to_offset = 0` is the far end of that wall: row 3.
    let w = level(
        "from_room = \"a\"\nfrom_side = \"east\"\nfrom_offset = 0\nto_room = \"b\"\nto_side = \"west\"\nto_offset = 0",
    );
    let e = &w.cell(a(1, 0)).edges[EAST];
    assert_eq!((e.to, e.to_edge), (b(0, 3), WEST));
}

#[test]
fn north_and_south_offsets_run_in_opposite_directions_and_flip_pairs_in_the_same_order() {
    // a's north wall counts east to west: offset 0 is column 1. b's south wall counts west to
    // east. Paired in opposite order, a column 1 meets b offset 0 + 2 - 1 - 0 = 1.
    let plain = "from_room = \"a\"\nfrom_side = \"north\"\nto_room = \"b\"\nto_side = \"south\"\nlength = 2";
    let w = level(plain);
    assert_eq!(
        (w.cell(a(1, 3)).edges[NORTH].to, w.cell(a(1, 3)).edges[NORTH].to_edge),
        (b(1, 0), SOUTH)
    );
    assert_eq!(w.cell(a(0, 3)).edges[NORTH].to, b(0, 0));
    // With `flip` the pairs run in the same order: a column 1 meets b offset 0.
    let w = level(&format!("{plain}\nflip = true"));
    let e = &w.cell(a(1, 3)).edges[NORTH];
    assert_eq!((e.to, e.flip), (b(0, 0), true));
    assert_eq!(w.cell(a(0, 3)).edges[NORTH].to, b(1, 0));
}
