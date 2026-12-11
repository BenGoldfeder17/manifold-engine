//! One-way runtime portals in a running game: `GameSession::open_one_way_portal`.

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, EYE, mat};
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, DoorSpawnDef, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{Body, Surf, march, try_move};
use manifold_gameplay::{GameSession, PlayerInput, PortalStyle};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(
        world,
        AssetRegistry::builtin_starter(),
        PostProfile::CleanModern,
    )
}

fn run(s: &mut GameSession, input: &PlayerInput, secs: f32) {
    for _ in 0..(secs / DT).round() as usize {
        s.step(input, DT);
    }
}

fn idle() -> PlayerInput {
    PlayerInput::default()
}

fn forward() -> PlayerInput {
    PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    }
}

fn room(b: &mut WorldBuilder, w: u32, floor_z: f32) -> Patch {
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
}

fn meta(spawn: CellId) -> LevelMeta {
    LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(spawn, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    }
}

/// Room A (3x1, floor 0) and room B (2x1, floor 0.5), not connected. The player stands in A's
/// middle cell facing east, toward A's east wall.
fn two_rooms() -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3, 0.0);
    let bp = room(&mut b, 2, 0.5);
    let world = b.finish(meta(a.at(1, 0)));
    (world, a, bp)
}

#[test]
fn player_walks_through_but_not_back() {
    let (world, a, bp) = two_rooms();
    let mut s = session(world);
    run(&mut s, &idle(), 0.5);
    s.open_one_way_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    let rep = manifold_core::validate(&s.world);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    assert!(rep.stats.one_way >= 1);

    run(&mut s, &forward(), 2.5);
    assert!(
        bp.contains(s.player.pose.cell),
        "the player walks through into room B, is in cell {}",
        s.player.pose.cell
    );
    assert!((s.player.phys.z - 0.5).abs() < 0.03, "feet on B's floor, z = {}", s.player.phys.z);

    // Turn round and walk back west from where the player arrived: the arrival side refuses a
    // body walking with `try_move` (the motion NPCs and AI actors use), so the cell stays in B.
    let body = Body {
        radius: BODY_R,
        height: BODY_H,
    };
    let (mut cell, mut p) = (s.player.pose.cell, [s.player.pose.x, 0.5]);
    for _ in 0..60 {
        let m = try_move(&s.world, cell, p, [-0.05, 0.0], body);
        (cell, p) = (m.cell, m.p);
    }
    assert_eq!(cell, bp.at(0, 0), "walking back stops at the doorway, at {p:?}");
    assert!(p[0] < 0.05, "the body reached the doorway: {p:?}");
    let m = try_move(&s.world, bp.at(0, 0), [0.3, 0.5], [-0.5, 0.0], body);
    assert_eq!(m.cell, bp.at(0, 0), "try_move refuses the way back: {m:?}");
    assert!(m.blocked);

    // Rays still see through the doorway from the arrival side into room A.
    let hit = march(&s.world, bp.at(1, 0), [0.5, 0.5, 0.5 + EYE], [-1.0, 0.0, 0.0], 20.0, 32);
    assert_eq!((hit.surf, hit.cell), (Surf::Wall, a.at(0, 0)), "{hit:?}");
    assert!((hit.pos[2] - EYE).abs() < 1e-4, "height carried across: {hit:?}");
}

#[test]
fn close_portal_closes_a_one_way_portal() {
    let (world, a, bp) = two_rooms();
    let mut s = session(world);
    run(&mut s, &idle(), 0.5);
    let before = s.world.clone();

    let h = s
        .open_one_way_portal((a.at(2, 0), 0), (bp.at(0, 0), 2), EdgeKind::Door)
        .unwrap();
    let changed = h.changed_cells().to_vec();
    assert_eq!(changed, vec![a.at(2, 0), bp.at(0, 0)]);
    assert!(s.world.cell(bp.at(0, 0)).edges[2].no_return, "the portal is one-way");
    let out = s.step(&idle(), DT);
    for c in &changed {
        assert!(out.dirty_cells.contains(c), "opening must dirty cell {c}");
    }
    assert_ne!(s.world, before);

    s.close_portal(h.clone()).unwrap();
    assert_eq!(s.world, before, "closing must restore the world exactly");
    let out = s.step(&idle(), DT);
    for c in &changed {
        assert!(out.dirty_cells.contains(c), "closing must dirty cell {c}");
    }
    assert!(s.close_portal(h).is_err(), "a closed portal's handle is stale");
}

#[test]
fn refuses_door_and_exit_edges_and_styles_only_a_new_mouth() {
    // Room R (2x1) with a closed door between its cells; room F (1x1) whose north edge is an
    // exit; room G (1x1) glued two-way to R's east end.
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 2, 0.0);
    let f = room(&mut b, 1, 0.0).at(0, 0);
    let g = room(&mut b, 1, 0.0).at(0, 0);
    let (west, east) = (r.at(0, 0), r.at(1, 0));
    b.set_kind(west, 0, EdgeKind::Wall);
    b.cell_mut(f).edges[1].kind = EdgeKind::Exit;
    b.link(east, 0, g, 2, EdgeKind::Door);
    let door: DoorSpawnDef =
        toml::from_str(&format!("id = \"gate\"\ncell = {west}\nedge = 0")).unwrap();
    let world = b.finish(LevelMeta {
        doors: vec![door],
        exits: vec![(f, 1)],
        ..meta(f)
    });
    let mut s = session(world);
    let before = s.world.clone();

    for (from, to, what) in [
        ((f, 0), (west, 0), "door"),  // `to` holds the door (left unchanged: still refused)
        ((f, 0), (east, 2), "door"),  // `to` is the door's other face
        ((west, 0), (f, 0), "door"),  // `from` holds the door
        ((f, 2), (f, 1), "exit"),     // `to` is the exit
        ((f, 1), (g, 1), "exit"),     // `from` is the exit
    ] {
        let err = s
            .open_one_way_portal(from, to, EdgeKind::Door)
            .unwrap_err();
        assert!(err.contains(what), "{from:?} -> {to:?}: {err}");
    }
    assert!(s.open_one_way_portal((99, 0), (f, 0), EdgeKind::Door).is_err());
    assert_eq!(s.world, before, "refused requests change nothing");

    // Into G's existing doorway: `from` gets mouth A's look, `to` is left as it is.
    let orange = [1.0, 0.43, 0.0];
    let h = s
        .open_one_way_portal_with(
            (f, 0),
            (east, 0),
            EdgeKind::Door,
            &PortalStyle::tinted(orange, [0.0, 0.43, 1.0], 2.0),
        )
        .unwrap();
    assert_eq!(h.changed_cells(), &[f]);
    let tint = s.world.cell(f).edges[0].visuals.frame_tint.map(|t| (t.rgb, t.strength));
    assert_eq!(tint, Some((orange, 2.0)));
    assert_eq!(s.world.cell(east).edges[0], before.cell(east).edges[0]);
    let out = s.step(&idle(), DT);
    assert!(out.dirty_cells.contains(&f));
    s.close_portal(h).unwrap();
    assert_eq!(s.world, before);
}
