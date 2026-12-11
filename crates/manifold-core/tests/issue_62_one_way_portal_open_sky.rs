//! One-way runtime portals (`World::glue_runtime_one_way`) next to an open-sky boundary
//! (`WorldBuilder::open_boundary`): the old neighbour face a portal walls is a wall, not sky, and a
//! portal glued on the world's open edge leads through it until `unglue` gives the sky back.

use manifold_core::consts::{WALL_T, flag, mat};
use manifold_core::solid::open_boundary_edge;
use manifold_core::{EdgeKind, LevelMeta, Patch, Pose, Surf, World, WorldBuilder, march};

const CEIL_Z: f32 = 30.0;
const EAST: [f32; 3] = [1.0, 0.0, 0.0];

/// A 4 x 4 open-sky courtyard flagged with `open_boundary`, then a roofed 3 x 3 house joined to
/// its east side through a linked `Wall` seam (yard (3, 1) edge 0 <-> house (0, 1) edge 2).
fn yard_and_house() -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    assert_eq!(b.open_boundary(&yard), 16);
    let house = b.euclidean_room(3, 3, 0.0, 1.5, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link(yard.at(3, 1), 0, house.at(0, 1), 2, EdgeKind::Wall);
    let world = b.finish(LevelMeta { spawn: Pose::new(yard.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (world, yard, house)
}

#[test]
fn walled_neighbour_face_of_a_one_way_portal_is_not_sky() {
    // Case 1: `to` is a plain wall (linked back with no_return); case 2: `to` already leads
    // elsewhere (left unchanged, so `kind` must match its Open link). Both wall the courtyard's
    // face of the seam.
    for case in 1..=2 {
        let (mut world, yard, house) = yard_and_house();
        let (to, kind) = if case == 1 { ((house.at(2, 2), 1), EdgeKind::Door) } else { ((house.at(1, 1), 0), EdgeKind::Open) };
        let h = world
            .glue_runtime_one_way((house.at(0, 1), 2), to, kind)
            .expect("glue");
        assert!(!world.cell(yard.at(3, 1)).edges[0].linked(), "case {case}: the seam's yard face is walled");
        assert!(!open_boundary_edge(world.cell(yard.at(3, 1)), 0), "case {case}: and not the world's edge");
        let hit = march(&world, yard.at(1, 1), [0.5, 0.5, 0.5], EAST, 60.0, 64);
        assert_eq!((hit.surf, hit.cell, hit.index), (Surf::Wall, yard.at(3, 1), 0), "case {case}: {hit:?}");
        assert!((hit.pos[0] - (1.0 - WALL_T)).abs() < 1.0e-5, "case {case}: on the slab face: {hit:?}");
        // The rest of the ring is still open to the sky.
        let hit = march(&world, yard.at(1, 2), [0.5, 0.5, 0.5], EAST, 60.0, 64);
        assert_eq!((hit.surf, hit.cell, hit.index), (Surf::Sky, yard.at(3, 2), 0), "case {case}: {hit:?}");

        world.unglue(h).expect("unglue");
        assert!(world.cell(yard.at(3, 1)).edges[0].linked(), "case {case}: the seam is back");
    }
}

#[test]
fn one_way_portal_on_the_open_edge_leads_through_until_closed() {
    let (mut world, yard, house) = yard_and_house();
    let ring = (yard.at(3, 2), 0u8);
    assert_ne!(world.cell(ring.0).flags & flag::OPEN_BOUNDARY_EDGE0, 0, "a recorded ring edge");
    let open = march(&world, yard.at(1, 2), [0.5, 0.5, 0.5], EAST, 60.0, 64);
    assert_eq!((open.surf, open.cell, open.index), (Surf::Sky, ring.0, ring.1), "{open:?}");

    let h = world
        .glue_runtime_one_way(ring, (house.at(2, 2), 1), EdgeKind::Door)
        .expect("glue on the world's open edge");
    assert!(!open_boundary_edge(world.cell(ring.0), ring.1), "a linked edge is not the world's edge");
    let hit = march(&world, yard.at(1, 2), [0.5, 0.5, 0.5], EAST, 60.0, 64);
    assert_ne!(hit.surf, Surf::Sky, "the ray goes through the portal: {hit:?}");
    let house_cells: Vec<_> = (0..3).flat_map(|y| (0..3).map(move |x| (x, y))).map(|(x, y)| house.at(x, y)).collect();
    assert!(house_cells.contains(&hit.cell), "it ends in the house: {hit:?}");

    world.unglue(h).expect("unglue");
    let back = march(&world, yard.at(1, 2), [0.5, 0.5, 0.5], EAST, 60.0, 64);
    assert_eq!((back.surf, back.cell, back.index), (Surf::Sky, ring.0, ring.1), "the sky is back: {back:?}");
}
