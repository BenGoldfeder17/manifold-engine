//! Runtime portal API: `World::glue_runtime` / `World::unglue`.

use manifold_core::consts::{BODY_H, BODY_R, EYE};
use manifold_core::{Body, EdgeKind, LevelBlueprint, Surf, World, march, try_move, validate};

/// Room `a` (3x1, floor 0) and room `b` (2x1, floor 0.5), not connected to each other.
fn two_rooms() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "portal test"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 3
depth = 1
[[rooms]]
id = "b"
width = 2
depth = 1
floor_z = 0.5
ceil_z = 1.9
"#,
    )
    .unwrap()
    .compile()
    .unwrap()
}

const A0: u32 = 0;
const A1: u32 = 1;
const A2: u32 = 2;
const B0: u32 = 3;
const B1: u32 = 4;

fn walk(world: &World, cell: u32, p: [f32; 2], dir: [f32; 2], dist: f32) -> (u32, [f32; 2]) {
    let body = Body {
        radius: BODY_R,
        height: BODY_H,
    };
    let (mut cell, mut p, mut dir) = (cell, p, dir);
    for _ in 0..(dist / 0.05).ceil() as usize {
        let m = try_move(world, cell, p, [dir[0] * 0.05, dir[1] * 0.05], body);
        cell = m.cell;
        p = m.p;
        dir = m.xf.dir(dir);
    }
    (cell, p)
}

#[test]
fn glue_walk_ray_and_unglue_restores_exactly() {
    let original = two_rooms();
    let mut world = original.clone();
    let h = world.glue_runtime((A2, 0), (B0, 2), EdgeKind::Door).unwrap();
    assert_eq!(h.changed_cells(), &[A2, B0]);
    let e = world.cells[A2 as usize].edges[0];
    assert!((e.dz - 0.5).abs() < 1e-6, "dz comes from the floor heights: {e:?}");
    let rep = validate(&world);
    assert!(rep.ok(), "{:?}", rep.errors);

    // Walk from a's west end east through the portal into b.
    let (cell, _) = walk(&world, A0, [0.5, 0.5], [1.0, 0.0], 3.5);
    assert_eq!(cell, B1, "body must walk through the runtime portal");

    // A ray at eye height from a travels through the portal and hits b's far east wall.
    let h_ray = march(&world, A0, [0.5, 0.5, EYE], [1.0, 0.0, 0.0], 20.0, 16);
    assert_eq!(h_ray.surf, Surf::Wall);
    assert_eq!(h_ray.cell, B1, "{h_ray:?}");
    assert!((h_ray.pos[2] - (EYE + 0.5)).abs() < 1e-4, "height carried across: {h_ray:?}");

    let changed = world.unglue(h).unwrap();
    assert_eq!(changed, vec![A2, B0]);
    assert_eq!(world, original, "unglue must restore the world exactly");
}

#[test]
fn glue_replaces_the_far_face_of_a_shared_wall_and_restores_it() {
    let original = two_rooms();
    let mut world = original.clone();
    // a0's east edge is currently open into a1; glue it to b0's west instead.
    let h = world.glue_runtime((A0, 0), (B0, 2), EdgeKind::Wide).unwrap();
    assert_eq!(h.changed_cells(), &[A0, A1, B0]);
    let far = world.cells[A1 as usize].edges[2];
    assert!(!far.linked() && far.kind == EdgeKind::Wall, "old neighbour must get a wall: {far:?}");
    let rep = validate(&world);
    assert!(rep.ok(), "{:?}", rep.errors);
    // a1 can no longer be walked into from a0.
    let (cell, _) = walk(&world, A0, [0.5, 0.5], [1.0, 0.0], 1.2);
    assert_eq!(cell, B0);
    world.unglue(h).unwrap();
    assert_eq!(world, original);
}

#[test]
fn portals_can_be_removed_in_any_order() {
    let original = two_rooms();
    for reverse in [false, true] {
        let mut world = original.clone();
        let p1 = world.glue_runtime((A2, 0), (B0, 2), EdgeKind::Door).unwrap();
        let p2 = world.glue_runtime((A0, 2), (B1, 0), EdgeKind::Open).unwrap();
        assert_eq!(world.runtime_portals.len(), 2);
        assert!(validate(&world).ok());
        if reverse {
            world.unglue(p2).unwrap();
            world.unglue(p1).unwrap();
        } else {
            world.unglue(p1).unwrap();
            world.unglue(p2).unwrap();
        }
        assert_eq!(world, original);
    }
}

#[test]
fn invalid_glue_requests_are_errors() {
    let mut world = two_rooms();
    let before = world.clone();
    assert!(world.glue_runtime((99, 0), (B0, 2), EdgeKind::Door).is_err());
    assert!(world.glue_runtime((A0, 4), (B0, 2), EdgeKind::Door).is_err());
    assert!(world.glue_runtime((A0, 3), (A0, 3), EdgeKind::Door).is_err());
    assert!(world.glue_runtime((A0, 3), (B0, 3), EdgeKind::Wall).is_err());
    assert!(world.glue_runtime((A0, 3), (B0, 3), EdgeKind::Exit).is_err());
    assert_eq!(world, before, "failed requests must not change the world");

    let h = world.glue_runtime((A0, 0), (B0, 2), EdgeKind::Door).unwrap();
    // a1's west edge was replaced (far face) by the open portal: it cannot be reused.
    assert!(world.glue_runtime((A1, 2), (B1, 0), EdgeKind::Door).is_err());
    assert!(world.glue_runtime((B0, 2), (B1, 0), EdgeKind::Door).is_err());
    let stale = h.clone();
    world.unglue(h).unwrap();
    assert!(world.unglue(stale).is_err(), "a used handle must be rejected");
    assert_eq!(world, before);
}

#[test]
fn world_with_open_portal_round_trips_through_serde() {
    let mut world = two_rooms();
    world.glue_runtime((A2, 0), (B0, 2), EdgeKind::Door).unwrap();
    let json = serde_json::to_string(&world).unwrap();
    let back: World = serde_json::from_str(&json).unwrap();
    assert_eq!(back, world);
}
