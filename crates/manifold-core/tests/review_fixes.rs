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

const SELF_GLUE_LEVEL: &str = r#"
name = "self glue"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 1
depth = 1
[[connections]]
from_room = "a"
from_side = "east"
to_room = "a"
to_side = "east"
kind = "open"
dz = 0.5
"#;

#[test]
fn blueprint_self_glue_with_lift_is_an_error_not_a_panic() {
    let bp = LevelBlueprint::from_toml_str(SELF_GLUE_LEVEL).unwrap();
    let res = std::panic::catch_unwind(|| bp.compile());
    let res = res.expect("compile must not panic");
    assert!(res.is_err(), "self glue with dz must be rejected");
}

#[test]
fn blueprint_offset_overflow_is_an_error_not_a_panic() {
    let mut bp = LevelBlueprint::from_toml_str(ONE_WAY_LEVEL).unwrap();
    bp.connections[0].from_offset = u32::MAX;
    let res = std::panic::catch_unwind(|| bp.compile()).expect("compile must not panic");
    assert!(res.is_err());
    let mut bp = LevelBlueprint::from_toml_str(ONE_WAY_LEVEL).unwrap();
    bp.connections[0].to_offset = u32::MAX - 1;
    bp.connections[0].length = 4;
    let res = std::panic::catch_unwind(|| bp.compile()).expect("compile must not panic");
    assert!(res.is_err());
}

#[test]
fn blueprint_huge_room_is_an_error() {
    let mut bp = LevelBlueprint::from_toml_str(ONE_WAY_LEVEL).unwrap();
    bp.rooms[0].width = u32::MAX;
    bp.rooms[0].depth = u32::MAX;
    let res = std::panic::catch_unwind(|| bp.compile()).expect("compile must not panic");
    assert!(res.is_err());
}

#[test]
fn clear_line_with_huge_or_infinite_length_does_not_panic() {
    let world = compile(ONE_WAY_LEVEL);
    let c = world.meta.spawn.cell;
    for to in [[5.0e9, 0.5, 0.5], [f32::INFINITY, 0.5, 0.5], [f32::NAN, 0.5, 0.5]] {
        let r = std::panic::catch_unwind(|| manifold_core::march::clear_line(&world, c, [0.5, 0.5, 0.5], to));
        assert!(r.is_ok(), "clear_line panicked for {to:?}");
    }
}

fn corridor_with_prop(prop: &str) -> World {
    compile(&format!(
        r#"
name = "prop corridor"
spawn = {{ room = "c", x = 0.5, y = 0.5 }}
[[rooms]]
id = "c"
width = 3
depth = 1
props = [{{ x = 1, y = 0, kind = "{prop}" }}]
[[exits]]
room = "c"
side = "east"
"#
    ))
}

#[test]
fn low_prop_does_not_make_a_corridor_unwalkable() {
    let world = corridor_with_prop("teleport_dais");
    let rep = validate(&world);
    assert!(rep.ok(), "a 0.14-high dais must not block the corridor: {:?}", rep.errors);
    assert_eq!(rep.stats.reachable, 3);
    // try_move agrees: the player can walk over the dais to the far cell.
    let (cell, _) = walk(&world, world.meta.spawn.cell, [0.5, 0.5], [1.0, 0.0], 2.0);
    assert_eq!(cell, world.meta.spawn.cell + 2);
}

#[test]
fn blocking_prop_still_blocks_a_corridor() {
    let world = corridor_with_prop("server_rack");
    let rep = validate(&world);
    assert!(!rep.ok(), "a full-height rack filling the corridor must block the exit");
}

/// Five 1x1 rooms spiralling once around: l (0,0) -> a (1,0) -> b (1,1) -> c (0,1) -> u (0,0),
/// where the last hop lifts by `lift` so room `u` sits directly above room `l`.
fn spiral_level(lift: f32) -> World {
    compile(&format!(
        r#"
name = "spiral"
geometry_mode = "hybrid"
spawn = {{ room = "l", x = 0.5, y = 0.5 }}
[[rooms]]
id = "l"
width = 1
depth = 1
[[rooms]]
id = "a"
width = 1
depth = 1
[[rooms]]
id = "b"
width = 1
depth = 1
[[rooms]]
id = "c"
width = 1
depth = 1
[[rooms]]
id = "u"
width = 1
depth = 1
[[connections]]
from_room = "l"
from_side = "east"
to_room = "a"
to_side = "west"
[[connections]]
from_room = "a"
from_side = "north"
to_room = "b"
to_side = "south"
[[connections]]
from_room = "b"
from_side = "west"
to_room = "c"
to_side = "east"
[[connections]]
from_room = "c"
from_side = "south"
to_room = "u"
to_side = "north"
dz = {dz}
"#,
        dz = -lift
    ))
}

#[test]
fn meters_to_pose_uses_z_to_pick_the_storey() {
    let world = spiral_level(1.6);
    let l = world.meta.spawn.cell;
    let u = l + 4;
    let emb = manifold_core::EuclideanEmbedding::from_world(&world, l);
    let m = world.meta.unit_meters;
    let low = emb.meters_to_pose(&world, [0.5 * m, 0.5 * m, 0.2 * m], 0.0).unwrap();
    assert_eq!(low.cell, l);
    let high = emb.meters_to_pose(&world, [0.5 * m, 0.5 * m, 1.8 * m], 0.0).unwrap();
    assert_eq!(high.cell, u, "a point 1.8 cells up must land in the upper room");
    // Round trip keeps Z.
    let back = emb.pose_to_meters(&high, 0.2).unwrap();
    assert!((back[2] - 1.8 * m).abs() < 1e-3, "{back:?}");
}

#[test]
fn euclidean_check_detects_overlapping_storeys() {
    let clear = spiral_level(1.6);
    let emb = manifold_core::EuclideanEmbedding::from_world(&clear, clear.meta.spawn.cell);
    assert!(emb.is_strictly_euclidean, "rooms 1.6 apart stack without overlap");
    // Upper room floor only 0.6 above the lower one (lower ceiling 1.4): they overlap.
    let overlapping = spiral_level(0.6);
    let emb = manifold_core::EuclideanEmbedding::from_world(&overlapping, overlapping.meta.spawn.cell);
    assert!(!emb.is_strictly_euclidean, "overlapping storeys must not count as Euclidean");
    assert!(!validate(&overlapping).stats.is_strictly_euclidean);
}

#[test]
fn euclidean_check_detects_rotation_mismatch() {
    use manifold_core::{EdgeKind, WorldBuilder};
    let mut b = WorldBuilder::new();
    let a = b.add_cell();
    let c = b.add_cell();
    b.link(a, 0, c, 2, EdgeKind::Open);
    b.link(a, 3, c, 3, EdgeKind::Open);
    let world = b.finish(Default::default());
    let emb = manifold_core::EuclideanEmbedding::from_world(&world, a);
    assert!(!emb.is_strictly_euclidean, "a 180-degree turn about a shared corner is not Euclidean");
}

fn compile_err(src: &str) -> String {
    match LevelBlueprint::from_toml_str(src) {
        Err(e) => e,
        Ok(bp) => bp.compile().err().unwrap_or_else(|| panic!("expected an error for:\n{src}")),
    }
}

const REF_BASE: &str = r#"
name = "refs"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 2
depth = 1
"#;

#[test]
fn door_on_an_unconnected_wall_is_an_error() {
    let e = compile_err(&format!(
        "{REF_BASE}\n[[doors]]\nid = \"d1\"\nroom = \"a\"\nside = \"east\"\n"
    ));
    assert!(e.contains("d1"), "{e}");
}

#[test]
fn rule_referencing_unknown_ids_is_an_error() {
    let e = compile_err(&format!(
        r#"{REF_BASE}
[[rules]]
id = "r1"
when = {{ type = "on_trigger_entered", trigger_id = "nope_trigger" }}
actions = [{{ type = "open_door", door_id = "nope_door" }}, {{ type = "set_npc_behavior", npc_id = "nope_npc", behavior = "idle" }}]
"#
    ));
    for needle in ["nope_trigger", "nope_door", "nope_npc"] {
        assert!(e.contains(needle), "missing {needle} in: {e}");
    }
}

#[test]
fn constraint_and_dialogue_references_are_checked() {
    let e = compile_err(&format!(
        r#"{REF_BASE}
[[constraints]]
id = "c1"
kind = "distance_rope"
actor_a = "ghost_actor"
anchor_room = "a"
anchor_x = 0.5
anchor_y = 0.5

[[npcs]]
id = "n1"
name = "N"
room = "a"
x = 0.5
y = 0.5
mesh_asset = "npc_guard"
[[npcs.dialogue]]
id = "root"
text = "hi"
[[npcs.dialogue.choices]]
label = "go"
next_node = "missing_node"
"#
    ));
    assert!(e.contains("ghost_actor"), "{e}");
    assert!(e.contains("missing_node"), "{e}");
}

#[test]
fn duplicate_ids_are_an_error() {
    let e = compile_err(&format!(
        r#"{REF_BASE}
[[actors]]
id = "x"
archetype = "static_prop"
room = "a"
x = 0.5
y = 0.5
[[actors]]
id = "x"
archetype = "static_prop"
room = "a"
x = 1.5
y = 0.5
"#
    ));
    assert!(e.contains("duplicate actor id 'x'"), "{e}");
}

#[test]
fn misspelled_blueprint_field_is_an_error() {
    let e = compile_err(&REF_BASE.replace("depth = 1", "depth = 1\nceiling_mat = \"sky\""));
    assert!(e.contains("ceiling_mat"), "{e}");
}

#[test]
fn sky_is_enabled_for_any_spelling_of_the_sky_material() {
    for spelling in ["sky", "Sky", " open_sky ", "SKY"] {
        let world = compile(&REF_BASE.replace("depth = 1", &format!("depth = 1\nceil_mat = \"{spelling}\"")));
        assert!(world.meta.sky.enabled, "ceil_mat = {spelling:?} must enable the sun and sky");
    }
}

const TWO_ROOMS: &str = r#"
name = "overlap"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 1
depth = 1
[[rooms]]
id = "b"
width = 1
depth = 1
[[rooms]]
id = "c"
width = 1
depth = 1
[[connections]]
from_room = "a"
from_side = "east"
to_room = "b"
to_side = "west"
"#;

#[test]
fn second_connection_on_the_same_wall_is_an_error() {
    let e = compile_err(&format!(
        "{TWO_ROOMS}\n[[connections]]\nfrom_room = \"c\"\nfrom_side = \"south\"\nto_room = \"b\"\nto_side = \"west\"\n"
    ));
    assert!(e.contains("already connected"), "{e}");
}

#[test]
fn exit_on_a_connected_wall_is_an_error() {
    let e = compile_err(&format!("{TWO_ROOMS}\n[[exits]]\nroom = \"a\"\nside = \"east\"\n"));
    assert!(e.contains("already has a connection"), "{e}");
}

#[test]
fn light_field_and_anchor_heights_are_relative_to_the_room_floor() {
    let world = compile(
        r#"
name = "raised"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 1
depth = 1
floor_z = 2.0
ceil_z = 3.4
[[actors]]
id = "orb"
archetype = "static_prop"
room = "a"
x = 0.5
y = 0.5
[[lights]]
id = "l"
room = "a"
x = 0.5
y = 0.5
color = [1.0, 1.0, 1.0]
[[force_fields]]
id = "f"
kind = "jump_pad"
room = "a"
x = 0.5
y = 0.5
z = 0.1
strength = 3.0
[[constraints]]
id = "c"
kind = "distance_rope"
actor_a = "orb"
anchor_room = "a"
anchor_x = 0.5
anchor_y = 0.5
anchor_z = 1.0
"#,
    );
    assert!((world.meta.lights[0].pos[2] - 2.85).abs() < 1e-5, "{:?}", world.meta.lights[0].pos);
    assert!((world.meta.force_fields[0].pos[2] - 2.1).abs() < 1e-5);
    assert!((world.meta.constraints[0].anchor_pos[2] - 3.0).abs() < 1e-5);
}

const NPC_RULE_LEVEL: &str = r#"
name = "npc rules"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 2
depth = 1
[[npcs]]
id = "n1"
name = "N"
room = "a"
x = 1.5
y = 0.5
mesh_asset = "npc_guard"
[[rules]]
id = "r1"
when = { type = "on_level_start" }
actions = [
  { type = "set_npc_behavior", npc_id = "n1", behavior = "follow_player" },
  { type = "set_npc_disposition", npc_id = "n1", disposition = "hostile" },
]
"#;

#[test]
fn ron_round_trip_of_npc_behavior_and_disposition_rule_actions() {
    let bp = LevelBlueprint::from_toml_str(NPC_RULE_LEVEL).unwrap();
    let ron = bp.to_ron_string().unwrap();
    let back = LevelBlueprint::from_ron_str(&ron).unwrap_or_else(|e| panic!("{e}\n{ron}"));
    assert_eq!(back, bp);
    // TOML and JSON spell the values exactly as before (plain strings).
    let toml = bp.to_toml_string().unwrap();
    assert!(toml.contains("behavior = \"follow_player\""), "{toml}");
    assert!(toml.contains("disposition = \"hostile\""), "{toml}");
    let json = serde_json::to_string(&bp.rules).unwrap();
    assert!(json.contains("\"behavior\":\"follow_player\""), "{json}");
    assert!(json.contains("\"disposition\":\"hostile\""), "{json}");
    assert_eq!(LevelBlueprint::from_toml_str(&toml).unwrap(), bp);
}
