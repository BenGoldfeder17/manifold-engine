//! One-way runtime portals: `World::glue_runtime_one_way` / `World::unglue`.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, EYE, mat};
use manifold_core::solid::edge_floor_z;
use manifold_core::visuals::{EdgeVisuals, FrameTint};
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{Body, Surf, march, try_move, validate};

/// Rooms `a` (3x1, floor 0), `b` (2x1, floor 0.5) and `c` (1x1, floor 0.5), not connected.
fn rooms() -> (WorldBuilder, Patch, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let mut room = |w: u32, floor_z: f32| {
        b.euclidean_room(
            w,
            1,
            floor_z,
            floor_z + 2.5,
            mat::CONCRETE,
            mat::BRICK,
            mat::SKY,
            true,
            0,
        )
    };
    let a = room(3, 0.0);
    let bp = room(2, 0.5);
    let c = room(1, 0.5);
    (b, a, bp, c)
}

/// A non-Euclidean world (one-way portals are not allowed in a Euclidean one).
fn finish(b: WorldBuilder, spawn: CellId) -> World {
    b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(spawn, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

/// Walk a body from `(cell, p)` along `dir` for `dist` cells; returns where it ends.
fn walk(world: &World, cell: CellId, p: [f32; 2], dir: [f32; 2], dist: f32) -> CellId {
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
    cell
}

fn edge(world: &World, (c, e): (CellId, u8)) -> manifold_core::world::Edge {
    world.cell(c).edges[e as usize]
}

fn assert_valid(world: &World) {
    let rep = validate(world);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    assert!(rep.stats.one_way >= 1, "the portal counts as one-way: {:?}", rep.stats);
}

fn tint(rgb: [f32; 3]) -> EdgeVisuals {
    EdgeVisuals {
        wall_mat: None,
        frame_tint: Some(FrameTint { rgb, strength: 2.0 }),
    }
}

#[test]
fn one_way_runtime_portal_matches_link_one_way() {
    let (b, a, bp, _) = rooms();
    let (from, to) = ((a.at(2, 0), 0u8), (bp.at(0, 0), 2u8));

    let mut built = b.clone();
    let dz = edge_floor_z(built.cell(to.0), to.1) - edge_floor_z(built.cell(from.0), from.1);
    assert!((dz - 0.5).abs() < 1e-6, "seamless lift from the floor heights: {dz}");
    built.link_one_way(from.0, from.1, to.0, to.1, EdgeKind::Door, false, dz);
    let built = finish(built, a.at(1, 0));

    let mut world = finish(b, a.at(1, 0));
    let h = world
        .glue_runtime_one_way(from, to, EdgeKind::Door)
        .unwrap();
    assert_eq!((h.a(), h.b()), (from, to));
    assert_eq!(h.changed_cells(), &[from.0, to.0]);
    for slot in [from, to] {
        let (got, want) = (edge(&world, slot), edge(&built, slot));
        assert_eq!(
            (got.to, got.to_edge, got.kind, got.no_return, got.dz, got.flip),
            (want.to, want.to_edge, want.kind, want.no_return, want.dz, want.flip),
            "edge {slot:?}"
        );
    }
    assert_eq!(world.cells, built.cells, "every edge equals the build-time one-way link");
    assert!(edge(&world, to).no_return && !edge(&world, from).no_return);
    assert_valid(&world);

    // A body walks from a into b, but not back; a ray from b still sees into a.
    assert!(bp.contains(walk(&world, a.at(1, 0), [0.5, 0.5], [1.0, 0.0], 2.5)));
    assert_eq!(
        walk(&world, bp.at(0, 0), [0.5, 0.5], [-1.0, 0.0], 2.0),
        bp.at(0, 0),
        "walking back through the arrival side is refused"
    );
    let hit = march(&world, bp.at(1, 0), [0.5, 0.5, 0.5 + EYE], [-1.0, 0.0, 0.0], 20.0, 32);
    assert_eq!((hit.surf, hit.cell), (Surf::Wall, a.at(0, 0)), "{hit:?}");
}

#[test]
fn unglue_restores_every_edge() {
    // `from` = a0's east edge, open into a1: a1's west face is walled while the portal is open.
    let (b, a, bp, _) = rooms();
    let original = finish(b, a.at(1, 0));
    let (from, to) = ((a.at(0, 0), 0u8), (bp.at(0, 0), 2u8));
    let mut world = original.clone();
    let h = world
        .glue_runtime_one_way(from, to, EdgeKind::Wide)
        .unwrap();
    assert_eq!(h.changed_cells(), &[a.at(0, 0), a.at(1, 0), bp.at(0, 0)]);
    let far = edge(&world, (a.at(1, 0), 2));
    assert!(!far.linked() && far.kind == EdgeKind::Wall, "old neighbour face walled: {far:?}");
    assert_valid(&world);
    assert_eq!(world.unglue(h).unwrap(), vec![a.at(0, 0), a.at(1, 0), bp.at(0, 0)]);
    assert_eq!(world, original, "unglue restores every edge");

    // With visuals: both mouths get their look while open, and get the old one back.
    let (orange, blue) = (tint([1.0, 0.43, 0.0]), tint([0.0, 0.43, 1.0]));
    let from = (a.at(2, 0), 0u8);
    let h = world
        .glue_runtime_one_way_with(from, to, EdgeKind::Door, orange, blue)
        .unwrap();
    assert_eq!(edge(&world, from).visuals, orange);
    assert_eq!(edge(&world, to).visuals, blue);
    world.unglue(h).unwrap();
    assert_eq!(world, original);
}

#[test]
fn case_two_leaves_the_far_side() {
    // b0's west edge already leads into c (a two-way door).
    let (mut b, a, bp, c) = rooms();
    b.link(bp.at(0, 0), 2, c.at(0, 0), 0, EdgeKind::Door);
    let original = finish(b, a.at(1, 0));
    let (from, to) = ((a.at(2, 0), 0u8), (bp.at(0, 0), 2u8));
    let mut world = original.clone();

    for kind in [EdgeKind::Wide, EdgeKind::Open, EdgeKind::Window] {
        let err = world.glue_runtime_one_way(from, to, kind).unwrap_err();
        assert!(err.contains("match"), "{kind:?} on a Door: {err}");
        assert_eq!(world, original, "a refused request changes nothing");
    }

    let h = world
        .glue_runtime_one_way(from, to, EdgeKind::Door)
        .unwrap();
    assert_eq!(h.changed_cells(), &[from.0], "only `from`'s cell changes");
    assert_eq!(edge(&world, to), edge(&original, to), "`to` is left unchanged");
    assert_eq!(edge(&world, (c.at(0, 0), 0)), edge(&original, (c.at(0, 0), 0)));
    let e = edge(&world, from);
    assert_eq!(
        (e.to, e.to_edge, e.kind, e.no_return, e.flip),
        (to.0, to.1, EdgeKind::Door, false, false)
    );
    assert!((e.dz - 0.5).abs() < 1e-6, "{e:?}");
    assert_valid(&world);
    // Walk a -> b; walking back west leads on into c ("the door behind you leads elsewhere").
    assert!(bp.contains(walk(&world, a.at(1, 0), [0.5, 0.5], [1.0, 0.0], 2.0)));
    assert_eq!(walk(&world, bp.at(0, 0), [0.5, 0.5], [-1.0, 0.0], 1.0), c.at(0, 0));
    world.unglue(h).unwrap();
    assert_eq!(world, original);

    // `to` leads back to `from`, but `from` leads elsewhere (into c): only `from` is relinked,
    // c's face toward `from` is walled, `to` stays as it is.
    let (mut b, a, bp, c) = rooms();
    b.link_ex(a.at(2, 0), 0, c.at(0, 0), 2, EdgeKind::Door, false, 0.5);
    b.link_one_way(bp.at(0, 0), 2, a.at(2, 0), 0, EdgeKind::Door, false, -0.5);
    let original = finish(b, a.at(1, 0));
    let mut world = original.clone();
    let h = world
        .glue_runtime_one_way(from, to, EdgeKind::Door)
        .unwrap();
    assert_eq!(h.changed_cells(), &[a.at(2, 0), c.at(0, 0)]);
    assert_eq!(edge(&world, to), edge(&original, to));
    assert!(!edge(&world, (c.at(0, 0), 2)).linked(), "c's old face is walled");
    assert_eq!(edge(&world, from).to, to.0);
    let rep = validate(&world);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    world.unglue(h).unwrap();
    assert_eq!(world, original);
}

#[test]
fn existing_two_way_opening_becomes_one_way() {
    for flip in [false, true] {
        let (mut b, a, bp, _) = rooms();
        let (from, to) = ((a.at(2, 0), 0u8), (bp.at(0, 0), 2u8));
        b.link_ex(from.0, from.1, to.0, to.1, EdgeKind::Door, flip, 0.5);
        let original = finish(b, a.at(1, 0));
        let mut world = original.clone();

        let err = world
            .glue_runtime_one_way(from, to, EdgeKind::Wide)
            .unwrap_err();
        assert!(err.contains("match"), "{err}");
        assert_eq!(world, original);

        let h = world
            .glue_runtime_one_way(from, to, EdgeKind::Door)
            .unwrap();
        assert_eq!(h.changed_cells(), &[from.0, to.0]);
        let mut expected = original.clone();
        expected.cell_mut(to.0).edges[to.1 as usize].no_return = true;
        assert_eq!(
            world.cells, expected.cells,
            "flip {flip}: `to` keeps its link and only gets no_return; nothing is walled"
        );
        assert_eq!((edge(&world, from).flip, edge(&world, to).flip), (flip, flip));
        assert_valid(&world);
        if !flip {
            assert!(bp.contains(walk(&world, a.at(1, 0), [0.5, 0.5], [1.0, 0.0], 2.5)));
            assert_eq!(walk(&world, bp.at(0, 0), [0.5, 0.5], [-1.0, 0.0], 2.0), bp.at(0, 0));
        }
        world.unglue(h).unwrap();
        assert_eq!(world, original, "unglue restores both edges");
    }

    // A Door on an Open pair is refused and changes nothing.
    let (mut b, a, bp, _) = rooms();
    let (from, to) = ((a.at(2, 0), 0u8), (bp.at(0, 0), 2u8));
    b.link_ex(from.0, from.1, to.0, to.1, EdgeKind::Open, false, 0.5);
    let mut world = finish(b, a.at(1, 0));
    let before = world.clone();
    assert!(world.glue_runtime_one_way(from, to, EdgeKind::Door).is_err());
    assert_eq!(world, before);

    // An existing one-way the other way round (b -> a) is reversed: `from` may be walked again,
    // `to` becomes the arrival side. `from` gets its new look; `to` keeps its own.
    let (mut b, a, bp, _) = rooms();
    b.link_one_way(to.0, to.1, from.0, from.1, EdgeKind::Door, false, -0.5);
    let original = finish(b, a.at(1, 0));
    assert!(edge(&original, from).no_return);
    let mut world = original.clone();
    let orange = tint([1.0, 0.43, 0.0]);
    let h = world
        .glue_runtime_one_way_with(from, to, EdgeKind::Door, orange, tint([0.0, 0.43, 1.0]))
        .unwrap();
    assert!(!edge(&world, from).no_return && edge(&world, to).no_return);
    assert_eq!(edge(&world, from).visuals, orange);
    assert_eq!(edge(&world, to).visuals, edge(&original, to).visuals);
    assert!(bp.contains(walk(&world, a.at(1, 0), [0.5, 0.5], [1.0, 0.0], 2.5)));
    assert_eq!(walk(&world, bp.at(0, 0), [0.5, 0.5], [-1.0, 0.0], 2.0), bp.at(0, 0));
    world.unglue(h).unwrap();
    assert_eq!(world, original);
}

#[test]
fn refuses_edges_of_open_portals_and_bad_input() {
    let (b, a, bp, c) = rooms();
    let mut world = finish(b, a.at(1, 0));
    let before = world.clone();
    let (from, to) = ((a.at(2, 0), 0u8), (bp.at(0, 0), 2u8));
    for kind in [EdgeKind::Wall, EdgeKind::Exit] {
        assert!(world.glue_runtime_one_way(from, to, kind).is_err(), "{kind:?}");
    }
    assert!(world.glue_runtime_one_way((99, 0), to, EdgeKind::Door).is_err());
    assert!(world.glue_runtime_one_way(from, (99, 2), EdgeKind::Door).is_err());
    assert!(world.glue_runtime_one_way((a.at(2, 0), 4), to, EdgeKind::Door).is_err());
    assert!(world.glue_runtime_one_way(from, (bp.at(0, 0), 7), EdgeKind::Door).is_err());
    assert!(world.glue_runtime_one_way(from, from, EdgeKind::Door).is_err(), "same edge");
    let bad = EdgeVisuals {
        wall_mat: Some(mat::COUNT),
        frame_tint: None,
    };
    let ok = EdgeVisuals::NONE;
    assert!(world.glue_runtime_one_way_with(from, to, EdgeKind::Door, bad, ok).is_err());
    assert!(world.glue_runtime_one_way_with(from, to, EdgeKind::Door, ok, bad).is_err());
    assert_eq!(world, before, "failed requests must not change the world");

    // An open two-way portal a0 <-> c0 (a1's west face walled).
    let p = world
        .glue_runtime((a.at(0, 0), 0), (c.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    let with_p = world.clone();
    let free = (bp.at(1, 0), 0u8);
    let used = [
        ((a.at(0, 0), 0), free),          // `from` is a mouth of the open portal
        (free, (c.at(0, 0), 2)),          // `to` is a mouth (linked: it would be left unchanged)
        (free, (a.at(1, 0), 2)),          // `to` is the face the open portal walled
        ((a.at(1, 0), 2), free),          // `from` is that face
    ];
    for (f, t) in used {
        let err = world
            .glue_runtime_one_way(f, t, EdgeKind::Door)
            .unwrap_err();
        assert!(err.contains("already used"), "{f:?} -> {t:?}: {err}");
    }
    assert_eq!(world, with_p);
    world.unglue(p).unwrap();
    assert_eq!(world, before);

    // Two one-way portals may arrive at the same unchanged edge (a1's east face, open into a2),
    // but no portal may replace that edge, or wall it, while they are open.
    let arrival = (a.at(1, 0), 0u8);
    let q1 = world
        .glue_runtime_one_way(free, arrival, EdgeKind::Open)
        .unwrap();
    let q2 = world
        .glue_runtime_one_way((c.at(0, 0), 0), arrival, EdgeKind::Open)
        .unwrap();
    assert_eq!(edge(&world, arrival), edge(&before, arrival));
    let rep = validate(&world);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    let open = world.clone();
    assert!(world.glue_runtime(arrival, (c.at(0, 0), 1), EdgeKind::Open).is_err());
    assert!(
        world.glue_runtime((a.at(2, 0), 2), (c.at(0, 0), 1), EdgeKind::Open).is_err(),
        "gluing a2's west face would wall the arrival edge"
    );
    assert!(world.glue_runtime_one_way(arrival, (c.at(0, 0), 1), EdgeKind::Open).is_err());
    assert_eq!(world, open);
    world.unglue(q1).unwrap();
    world.unglue(q2).unwrap();
    assert_eq!(world, before);
}
