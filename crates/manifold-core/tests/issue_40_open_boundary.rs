//! Open-sky world boundaries (`flag::OPEN_BOUNDARY`, `WorldBuilder::open_boundary`): rays leave an
//! open-sky area through its unlinked edges into the sky instead of stopping on an infinitely tall
//! wall, while walking bodies are still stopped there.

use manifold_core::consts::{BODY_H, BODY_R, WALL_T, flag, mat};
use manifold_core::solid::{SlabPart, Tag, cell_boxes, open_boundary_edge, open_boundary_slab, ray_solid_at, solid_at};
use manifold_core::{Body, EdgeKind, LevelMeta, Patch, Pose, Surf, World, WorldBuilder, march, try_move};

const CEIL_Z: f32 = 30.0;

fn builder_room(w: u32, h: u32, open_sky: bool) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(w, h, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, open_sky, 0);
    (b, room)
}

fn finish(b: WorldBuilder, room: &Patch) -> World {
    let spawn = Pose::new(room.at(room.w / 2, room.h / 2), 0.5, 0.5, 0.0);
    b.finish(LevelMeta { spawn, ..LevelMeta::default() })
}

/// An open-sky `w x h` room, with or without `open_boundary` on it.
fn sky_room(w: u32, h: u32, flagged: bool) -> (World, Patch) {
    let (mut b, room) = builder_room(w, h, true);
    if flagged {
        assert_eq!(b.open_boundary(&room), (w * h) as usize);
    }
    (finish(b, &room), room)
}

#[test]
fn ray_leaving_a_flagged_edge_is_sky() {
    let west = [-1.0, 0.0, 0.0];
    let (world, room) = sky_room(10, 10, true);
    let h = march(&world, room.at(5, 5), [0.5, 0.5, 0.5], west, 60.0, 64);
    assert_eq!(h.surf, Surf::Sky, "{h:?}");
    assert_eq!(h.cell, room.at(0, 5));
    assert_eq!(h.index, 2);
    assert!(h.pos[0].abs() < 1.0e-5, "the hit is on the edge plane x = 0: {:?}", h.pos);
    assert!((h.t - 5.5).abs() < 1.0e-4, "t = {}", h.t);
    assert_eq!(h.n, [1.0, 0.0, 0.0]);

    let (world, room) = sky_room(10, 10, false);
    let h = march(&world, room.at(5, 5), [0.5, 0.5, 0.5], west, 60.0, 64);
    assert_eq!(h.surf, Surf::Wall, "{h:?}");
    assert_eq!(h.cell, room.at(0, 5));
    assert_eq!(h.index, 2);
    assert!((h.pos[0] - WALL_T).abs() < 1.0e-5, "the hit is on the slab face x = WALL_T: {:?}", h.pos);
}

#[test]
fn grazing_entry_along_the_boundary_is_not_a_wall() {
    // x = 0.03 lies inside the west slab (0..WALL_T) of every cell of the west ring column.
    let (o, north) = ([0.03, 0.5, 0.5], [0.0, 1.0, 0.0]);
    let (world, room) = sky_room(10, 10, true);
    let h = march(&world, room.at(0, 2), o, north, 60.0, 64);
    assert_ne!(h.surf, Surf::Wall, "{h:?}");
    assert_eq!(h.surf, Surf::Sky, "{h:?}");
    assert_eq!((h.cell, h.index), (room.at(0, 9), 1), "{h:?}");
    assert!((h.t - 7.5).abs() < 1.0e-4, "t = {}", h.t);
    // Looking up past the boundary from inside the slab: the sky ceiling.
    let up = march(&world, room.at(0, 2), o, [0.0, 0.6, 0.8], 60.0, 64);
    assert_eq!(up.surf, Surf::Sky, "{up:?}");

    let (world, room) = sky_room(10, 10, false);
    let h = march(&world, room.at(0, 2), o, north, 60.0, 64);
    assert_eq!(h.surf, Surf::Wall, "{h:?}");
    assert_eq!((h.cell, h.index), (room.at(0, 3), 2), "{h:?}");
}

#[test]
fn open_boundary_flags_every_open_sky_cell() {
    let (mut b, room) = builder_room(10, 10, true);
    assert_eq!(b.open_boundary(&room), 100);
    assert!(room.cells().all(|c| b.cell(c).flags & flag::OPEN_BOUNDARY != 0));
    // Other flags are kept.
    b.cell_mut(room.at(3, 3)).flags |= flag::NO_SPAWN;
    assert_eq!(b.open_boundary(&room), 100);
    assert_eq!(b.cell(room.at(3, 3)).flags, flag::NO_SPAWN | flag::OPEN_BOUNDARY);

    // A roofed room has no open-sky cell.
    let (mut b, room) = builder_room(10, 10, false);
    assert_eq!(b.open_boundary(&room), 0);
    assert!(room.cells().all(|c| b.cell(c).flags == 0));

    // Only the sky-ceiling cells of a mixed patch.
    let (mut b, room) = builder_room(4, 4, true);
    b.cell_mut(room.at(1, 2)).ceil_mat = mat::CEIL_TILE;
    assert_eq!(b.open_boundary(&room), 15);
    assert_eq!(b.cell(room.at(1, 2)).flags & flag::OPEN_BOUNDARY, 0);

    // Ids outside the builder are skipped, without a panic.
    let (mut b, _) = builder_room(10, 10, true);
    assert_eq!(b.open_boundary(&Patch { base: 1000, w: 5, h: 5 }), 0);
    assert_eq!(b.open_boundary(&Patch { base: 90, w: 10, h: 3 }), 10);
    assert_eq!(b.open_boundary(&Patch { base: u32::MAX - 3, w: 100, h: 100 }), 0);
    assert_eq!(b.open_boundary(&Patch { base: 0, w: u32::MAX, h: u32::MAX }), 100);
}

#[test]
fn unlinked_door_in_a_flagged_cell_opens_to_sky() {
    let west = [-1.0, 0.0, 0.0];
    for flagged in [true, false] {
        let (mut b, room) = builder_room(10, 10, true);
        assert!(!b.edge(room.at(0, 5), 2).linked());
        b.set_kind(room.at(0, 5), 2, EdgeKind::Door);
        if flagged {
            b.open_boundary(&room);
        }
        let world = finish(b, &room);
        let c = world.cell(room.at(0, 5));
        assert_eq!(open_boundary_edge(c, 2), flagged);
        assert!(!open_boundary_slab(c, 2), "a door keeps its jambs and lintel");

        // Through the doorway (centre, below the lintel).
        let h = march(&world, room.at(5, 5), [0.5, 0.5, 0.5], west, 60.0, 64);
        let want = if flagged { Surf::Sky } else { Surf::Void };
        assert_eq!((h.surf, h.cell, h.index), (want, room.at(0, 5), 2), "flagged {flagged}: {h:?}");
        assert!(h.pos[0].abs() < 1.0e-5, "{h:?}");

        // At a jamb and above the lintel: the wall stays.
        let jamb = march(&world, room.at(5, 5), [0.5, 0.1, 0.5], west, 60.0, 64);
        assert_eq!((jamb.surf, jamb.index), (Surf::Wall, 2), "flagged {flagged}: {jamb:?}");
        assert!((jamb.pos[0] - WALL_T).abs() < 1.0e-5, "{jamb:?}");
        let lintel = march(&world, room.at(5, 5), [0.5, 0.5, 1.3], west, 60.0, 64);
        assert_eq!((lintel.surf, lintel.part), (Surf::Wall, SlabPart::Lintel), "flagged {flagged}: {lintel:?}");
    }
}

/// Walls that portals leave behind inside a flagged area (the old neighbours' faces, which gluing
/// unlinks) and inner edges unlinked by the game stay walls for rays: only the patch's outer ring
/// is the world's edge.
#[test]
fn portal_back_faces_in_a_flagged_area_stay_walls() {
    let (west, south) = ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]);
    // Behind the mouth at (2,2) edge 0: (3,2) edge 2, seen from (4,2). Behind the mouth at (1,4)
    // edge 1: (1,5) edge 3, seen from inside (1,5).
    let check = |world: &World, room: &Patch, what: &str| {
        let h = march(world, room.at(4, 2), [0.5, 0.5, 0.5], west, 60.0, 64);
        assert_eq!((h.surf, h.cell, h.index), (Surf::Wall, room.at(3, 2), 2), "{what}: {h:?}");
        assert!((h.pos[0] - WALL_T).abs() < 1.0e-5, "{what}: the hit is on the slab face: {h:?}");
        assert!(!open_boundary_edge(world.cell(room.at(3, 2)), 2), "{what}");
        assert!(!open_boundary_slab(world.cell(room.at(3, 2)), 2), "{what}");
        assert_eq!(
            ray_solid_at(world.cell(room.at(3, 2)), [0.03, 0.5], 0.0, 1.0),
            Some(Tag::Slab { edge: 2, part: SlabPart::Whole }),
            "{what}"
        );
        let h = march(world, room.at(1, 5), [0.5, 0.9, 0.5], south, 60.0, 64);
        assert_eq!((h.surf, h.cell, h.index), (Surf::Wall, room.at(1, 5), 3), "{what}: {h:?}");
        // The outer ring is still the world's edge (row 3 runs west to the ring).
        let h = march(world, room.at(4, 3), [0.5, 0.5, 0.5], west, 60.0, 64);
        let flagged = world.cell(room.at(0, 3)).flags & flag::OPEN_BOUNDARY != 0;
        let want = if flagged { Surf::Sky } else { Surf::Wall };
        assert_eq!((h.surf, h.cell, h.index), (want, room.at(0, 3), 2), "{what}: {h:?}");
    };
    for flagged in [false, true] {
        // A runtime portal, glued in a 6x6 open-sky room with a linked inner wall between (2,2)
        // and (3,2).
        let (mut b, room) = builder_room(6, 6, true);
        b.set_kind(room.at(2, 2), 0, EdgeKind::Wall);
        if flagged {
            b.open_boundary(&room);
        }
        let mut world = finish(b, &room);
        world.glue_runtime((room.at(2, 2), 0), (room.at(1, 4), 1), EdgeKind::Door).expect("glue");
        assert!(!world.cell(room.at(3, 2)).edges[2].linked());
        check(&world, &room, &format!("runtime portal, flagged {flagged}"));

        // Build-time portals, linked before and after `open_boundary`.
        for link_first in [false, true] {
            let (mut b, room) = builder_room(6, 6, true);
            if link_first {
                b.link(room.at(2, 2), 0, room.at(1, 4), 1, EdgeKind::Door);
            }
            if flagged {
                b.open_boundary(&room);
            }
            if !link_first {
                b.link(room.at(2, 2), 0, room.at(1, 4), 1, EdgeKind::Door);
            }
            check(
                &finish(b, &room),
                &room,
                &format!("build-time portal, linked first {link_first}, flagged {flagged}"),
            );
        }

        // Inner edges the game unlinks itself, before and after `open_boundary`.
        for unlink_first in [false, true] {
            let (mut b, room) = builder_room(6, 6, true);
            if unlink_first {
                b.unlink(room.at(2, 2), 0);
                b.unlink(room.at(1, 4), 1);
            }
            if flagged {
                b.open_boundary(&room);
            }
            if !unlink_first {
                b.unlink(room.at(2, 2), 0);
                b.unlink(room.at(1, 4), 1);
            }
            check(
                &finish(b, &room),
                &room,
                &format!("unlinked inner edges, unlinked first {unlink_first}, flagged {flagged}"),
            );
        }
    }
}

/// `open_boundary` records the world's edge per edge: the patch's outer-ring edges that are
/// unlinked when it runs. Calling it again records the edges anew.
#[test]
fn open_boundary_records_the_unlinked_outer_ring() {
    let bit = |e: u8| flag::OPEN_BOUNDARY_EDGE0 << e;
    let (mut b, room) = builder_room(4, 3, true);
    b.open_boundary(&room);
    for c in room.cells() {
        let (x, y) = room.xy(c);
        let outer = [x == 3, y == 2, x == 0, y == 0];
        for e in 0..4u8 {
            assert_eq!(b.cell(c).flags & bit(e) != 0, outer[e as usize], "cell ({x}, {y}) edge {e}");
        }
    }
    assert_eq!(b.cell(room.at(1, 1)).flags, flag::OPEN_BOUNDARY, "an inner cell has no world edge");
    assert_eq!(b.cell(room.at(0, 0)).flags, flag::OPEN_BOUNDARY | bit(2) | bit(3));

    // Two open-sky rooms linked along a seam before the call: the seam is not the world's edge,
    // so a portal glued on it later leaves a wall behind its mouth.
    let mut b = WorldBuilder::new();
    let wr = b.euclidean_room(3, 3, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let er = b.euclidean_room(3, 3, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    for y in 0..3 {
        b.link(wr.at(2, y), 0, er.at(0, y), 2, EdgeKind::Open);
    }
    assert_eq!(b.open_boundary(&wr) + b.open_boundary(&er), 18);
    assert_eq!(b.cell(wr.at(2, 1)).flags & bit(0), 0);
    assert_eq!(b.cell(er.at(0, 1)).flags & bit(2), 0);
    assert_ne!(b.cell(wr.at(0, 1)).flags & bit(2), 0);
    let mut world = finish(b, &wr);
    world.glue_runtime((wr.at(2, 1), 0), (wr.at(1, 1), 1), EdgeKind::Door).expect("glue");
    let h = march(&world, er.at(2, 1), [0.5, 0.5, 0.5], [-1.0, 0.0, 0.0], 60.0, 64);
    assert_eq!((h.surf, h.cell, h.index), (Surf::Wall, er.at(0, 1), 2), "{h:?}");
    // The far ends of both rooms are still open to the sky.
    let h = march(&world, er.at(0, 0), [0.5, 0.5, 0.5], [1.0, 0.0, 0.0], 60.0, 64);
    assert_eq!((h.surf, h.cell, h.index), (Surf::Sky, er.at(2, 0), 0), "{h:?}");

    // Linked after the call, the seam loses its record, and a second call does not bring it back.
    let (mut b, room) = builder_room(3, 3, true);
    let other = b.euclidean_room(3, 3, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    b.open_boundary(&room);
    b.link(room.at(2, 1), 0, other.at(0, 1), 2, EdgeKind::Open);
    assert_eq!(b.cell(room.at(2, 1)).flags & bit(0), 0, "linking clears the record");
    assert!(!open_boundary_edge(b.cell(room.at(2, 1)), 0), "a linked edge never opens to the sky");
    b.open_boundary(&room);
    assert_eq!(b.cell(room.at(2, 1)).flags & bit(0), 0);
    assert_ne!(b.cell(room.at(2, 0)).flags & bit(0), 0, "the rest of the ring is kept");

    // Without `OPEN_BOUNDARY` a recorded edge does nothing.
    let (mut b, room) = builder_room(3, 3, true);
    b.open_boundary(&room);
    b.cell_mut(room.at(0, 1)).flags &= !flag::OPEN_BOUNDARY;
    assert!(!open_boundary_edge(b.cell(room.at(0, 1)), 2));
    assert!(open_boundary_edge(b.cell(room.at(0, 0)), 2));
}

/// A courtyard flagged right after it is made, then joined to a building through a linked `Wall`
/// seam (`link`, or `link_one_way` either way round): linking clears the seam's record, so a
/// portal opened later on the building's side of that wall (the portal gun) leaves a wall on the
/// courtyard's side, not a strip of sky.
#[test]
fn a_seam_linked_after_open_boundary_is_not_the_worlds_edge() {
    let east = [1.0, 0.0, 0.0];
    let rec = flag::OPEN_BOUNDARY_EDGE0; // edge 0
    // 0: `link`; 1: `link_one_way` onto an unlinked face (linked back with `no_return`);
    // 2: `link_one_way` onto a face that already leads elsewhere (only the courtyard side changes).
    for how in 0..3 {
        let mut b = WorldBuilder::new();
        let yard = b.euclidean_room(4, 4, 0.0, CEIL_Z, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
        assert_eq!(b.open_boundary(&yard), 16);
        assert!(open_boundary_edge(b.cell(yard.at(3, 1)), 0));
        let house = b.euclidean_room(3, 3, 0.0, 1.5, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        match how {
            0 => b.link(yard.at(3, 1), 0, house.at(0, 1), 2, EdgeKind::Wall),
            1 => b.link_one_way(yard.at(3, 1), 0, house.at(0, 1), 2, EdgeKind::Wall, false, 0.0),
            _ => {
                b.link(house.at(0, 1), 2, house.at(2, 1), 0, EdgeKind::Open);
                b.link_one_way(yard.at(3, 1), 0, house.at(0, 1), 2, EdgeKind::Wall, false, 0.0);
            }
        }
        assert_eq!(b.cell(yard.at(3, 1)).flags & rec, 0, "how {how}: linking clears the record of edge 0");
        assert_ne!(b.cell(yard.at(3, 2)).flags & rec, 0, "how {how}: the rest of the ring is kept");
        if how == 2 {
            // The one-way face is not glued back, so a portal on the house side cannot unlink it;
            // the game removing it can.
            b.unlink(yard.at(3, 1), 0);
        }
        let mut world = finish(b, &yard);
        if how < 2 {
            world.glue_runtime((house.at(0, 1), 2), (house.at(2, 2), 1), EdgeKind::Door).expect("glue");
        }
        assert!(!world.cell(yard.at(3, 1)).edges[0].linked(), "how {how}");
        let h = march(&world, yard.at(1, 1), [0.5, 0.5, 0.5], east, 60.0, 64);
        assert_eq!((h.surf, h.cell, h.index), (Surf::Wall, yard.at(3, 1), 0), "how {how}: {h:?}");
        assert!((h.pos[0] - (1.0 - WALL_T)).abs() < 1.0e-5, "how {how}: the hit is on the slab face: {h:?}");
        let h = march(&world, yard.at(1, 2), [0.5, 0.5, 0.5], east, 60.0, 64);
        assert_eq!((h.surf, h.cell, h.index), (Surf::Sky, yard.at(3, 2), 0), "how {how}: {h:?}");
    }
}

/// `flag::OPEN_BOUNDARY` set by hand records no edge, so it opens none; `open_boundary` on a 1x1
/// patch (or the edge bits set by hand) opens every unlinked edge of a single cell.
#[test]
fn a_flag_set_by_hand_opens_no_edge() {
    let mut b = WorldBuilder::new();
    let cells: Vec<_> = (0..3).map(|_| b.add_cell()).collect();
    for &c in &cells {
        b.cell_mut(c).ceil_mat = mat::SKY;
        b.cell_mut(c).ceil = manifold_core::world::Plane::flat(10.0);
    }
    b.cell_mut(cells[0]).flags |= flag::OPEN_BOUNDARY;
    assert_eq!(b.open_boundary(&Patch { base: cells[1], w: 1, h: 1 }), 1);
    b.cell_mut(cells[2]).flags |= flag::OPEN_BOUNDARY | (flag::OPEN_BOUNDARY_EDGE0 * 0xF);
    let world = b.finish(LevelMeta { spawn: Pose::new(cells[0], 0.5, 0.5, 0.0), ..LevelMeta::default() });
    for (i, &c) in cells.iter().enumerate() {
        for e in 0..4u8 {
            assert_eq!(open_boundary_edge(world.cell(c), e), i > 0, "cell {i} edge {e}");
        }
        // A low ray toward the west, as a sun shadow ray at about 20 degrees.
        let h = march(&world, c, [0.95, 0.5, 0.05], [-0.94, 0.0, 0.342], 60.0, 64);
        let want = if i > 0 { Surf::Sky } else { Surf::Wall };
        assert_eq!(h.surf, want, "cell {i}: {h:?}");
    }
}

#[test]
fn walking_is_unchanged() {
    let body = Body { radius: BODY_R, height: BODY_H };
    let (flagged, room) = sky_room(10, 10, true);
    let (plain, _) = sky_room(10, 10, false);
    let ring = room.at(0, 5);
    for delta in [[-0.8, 0.0], [-0.6, 0.3], [0.0, -0.4]] {
        let a = try_move(&flagged, ring, [0.5, 0.5], delta, body);
        let b = try_move(&plain, ring, [0.5, 0.5], delta, body);
        assert_eq!(a, b, "delta {delta:?}");
    }
    let m = try_move(&flagged, ring, [0.5, 0.5], [-0.8, 0.0], body);
    assert!(m.blocked && m.cell == ring, "{m:?}");
    assert!(m.p[0] >= WALL_T + BODY_R - 1.0e-3, "the body went into the slab: {m:?}");

    // `solid_at` and `cell_boxes` still have the slab; only the ray test leaves it out.
    let c = flagged.cell(ring);
    let slab = Tag::Slab { edge: 2, part: SlabPart::Whole };
    assert_eq!(solid_at(c, [0.03, 0.5], 0.0, 1.0), Some(slab));
    assert!(cell_boxes(c).as_slice().iter().any(|b| b.tag == slab));
    assert!(open_boundary_slab(c, 2) && open_boundary_edge(c, 2));
    assert!(!open_boundary_edge(c, 0), "a linked edge is not the world's edge");
    assert_eq!(ray_solid_at(c, [0.03, 0.5], 0.0, 1.0), None);
    assert_eq!(ray_solid_at(plain.cell(ring), [0.03, 0.5], 0.0, 1.0), Some(slab));
}
