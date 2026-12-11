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
