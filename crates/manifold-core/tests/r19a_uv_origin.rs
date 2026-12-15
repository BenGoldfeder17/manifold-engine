//! R19a: per-cell `UvOrigin` in `WorldBuilder::grid`, `set_uv_origin`, `match_uv_origin`,
//! `GpuCell::floor_blend.w` packing, and backward-compatible RON/JSON serialisation.

use manifold_core::builder::{UV_PATCH_SALT, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cell, pack_uv_origin, unpack_uv_origin};
use manifold_core::rng::hash2;
use manifold_core::topo::{EDGE_A, EDGE_T, xf_of};
use manifold_core::world::{EdgeKind, FloorBlend, LevelMeta, UvOrigin, World};

fn eq_mod_256(a: f32, b: f32) -> bool {
    let d = (a - b).rem_euclid(256.0);
    d < 1.0e-5 || d > 256.0 - 1.0e-5
}

fn assert_patch_continuous(world: &World, cells: &[u32], label: &str) {
    for &c_id in cells {
        let c = world.cell(c_id);
        for e in 0..4u8 {
            let edge = c.edges[e as usize];
            if !edge.linked() || !cells.contains(&edge.to) {
                continue;
            }
            let xf = xf_of(e, &edge);
            let a = EDGE_A[e as usize];
            let t = EDGE_T[e as usize];
            let n_cell = world.cell(edge.to);
            for step in 0..=4 {
                let f = step as f32 * 0.25;
                let p = [a[0] + t[0] * f, a[1] + t[1] * f];
                let q = xf.point(p);
                let uv_a = c.uv_origin.apply(p);
                let uv_b = n_cell.uv_origin.apply(q);
                assert!(
                    eq_mod_256(uv_a[0], uv_b[0]) && eq_mod_256(uv_a[1], uv_b[1]),
                    "{label}: cell {c_id} edge {e} -> {} at f={f}: uv_a={uv_a:?} != uv_b={uv_b:?}",
                    edge.to
                );
            }
        }
    }
}

#[test]
fn grid_texture_space_is_continuous() {
    let mut b = WorldBuilder::new();
    let p = b.grid(5, 4);
    let w = b.finish(LevelMeta::default());
    let ids: Vec<u32> = p.cells().collect();
    assert_patch_continuous(&w, &ids, "5x4 grid");
}

#[test]
fn grid_offsets_are_deterministic() {
    let build = || {
        let mut b = WorldBuilder::new();
        let p1 = b.grid(3, 2);
        let p2 = b.grid(4, 3);
        let w = b.finish(LevelMeta::default());
        (p1, p2, w)
    };
    let (p1a, p2a, wa) = build();
    let (_p1b, _p2b, wb) = build();
    assert_eq!(
        wa.cells.iter().map(|c| c.uv_origin).collect::<Vec<_>>(),
        wb.cells.iter().map(|c| c.uv_origin).collect::<Vec<_>>()
    );

    for patch in [p1a, p2a] {
        let h = hash2(patch.base, UV_PATCH_SALT);
        let (ox, oy) = ((h & 0xFF) as u8, ((h >> 8) & 0xFF) as u8);
        assert_eq!(wa.cell(patch.at(0, 0)).uv_origin, UvOrigin { x: ox, y: oy, turn: 0, mirror: false });
    }
}

#[test]
fn packing_round_trips() {
    let bake = LightBake::flat(4, 0.25);
    let origins = [
        UvOrigin { x: 0, y: 0, turn: 0, mirror: false },
        UvOrigin { x: 255, y: 17, turn: 3, mirror: true },
        UvOrigin { x: 9, y: 200, turn: 1, mirror: false },
    ];
    for o in origins {
        let mut b = WorldBuilder::new();
        let c0 = b.add_cell();
        b.cell_mut(c0).uv_origin = o;
        let w = b.finish(LevelMeta::default());
        let g = pack_cell(&w, &bake, c0);
        assert_eq!(unpack_uv_origin(&g), o);
        assert_eq!(g.floor_blend[3] & !0x7_FFFF, 0, "bits 19-31 must be zero");
    }

    // Deserialised `turn = 7` packs as `3` (`turn & 3`).
    let weird = UvOrigin { x: 12, y: 34, turn: 7, mirror: true };
    assert_eq!((pack_uv_origin(&weird) >> 16) & 3, 3);
    assert_eq!(pack_uv_origin(&weird) & !0x7_FFFF, 0);

    // A cell with `floor_blend: Some(..)` keeps x, y, z unchanged when uv_origin is set.
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.4, offset: -0.1, width: 0.2 };
    let mut b1 = WorldBuilder::new();
    let id1 = b1.add_cell();
    b1.cell_mut(id1).floor_blend = Some(blend);
    let g1 = pack_cell(&b1.finish(LevelMeta::default()), &bake, id1);

    let mut b2 = WorldBuilder::new();
    let id2 = b2.add_cell();
    b2.cell_mut(id2).floor_blend = Some(blend);
    b2.cell_mut(id2).uv_origin = UvOrigin { x: 77, y: 88, turn: 2, mirror: true };
    let g2 = pack_cell(&b2.finish(LevelMeta::default()), &bake, id2);
    assert_eq!(g1.floor_blend[..3], g2.floor_blend[..3]);
    assert_eq!(unpack_uv_origin(&g2), UvOrigin { x: 77, y: 88, turn: 2, mirror: true });
}

#[test]
fn match_across_turned_and_mirrored_seams() {
    for flip in [false, true] {
        let mut b = WorldBuilder::new();
        let pa = b.grid(3, 2);
        let pb = b.grid(2, 3);
        // A's east side (side 0, length 2) stitched to B's south side (side 3, length 2): quarter turn.
        b.seam(&pa, 0, 0, &pb, 3, 0, 2, EdgeKind::Open, flip, 0.0);
        let from = pa.side_cell(0, 0);
        b.match_uv_origin(from, 0, &pb).expect("match_uv_origin across seam");
        let w = b.finish(LevelMeta::default());

        // Check continuity across both linked cells on the seam.
        for i in 0..2 {
            let ca = pa.side_cell(0, i);
            let edge = w.cell(ca).edges[0];
            assert!(edge.linked() && pb.contains(edge.to));
            let xf = xf_of(0, &edge);
            for step in 0..=4 {
                let f = step as f32 * 0.25;
                let p = [1.0, f];
                let q = xf.point(p);
                let uv_a = w.cell(ca).uv_origin.apply(p);
                let uv_b = w.cell(edge.to).uv_origin.apply(q);
                assert!(
                    eq_mod_256(uv_a[0], uv_b[0]) && eq_mod_256(uv_a[1], uv_b[1]),
                    "flip={flip} seam i={i} f={f}: uv_a={uv_a:?} != uv_b={uv_b:?}"
                );
            }
        }
        // Check internal continuity of B as well.
        let b_ids: Vec<u32> = pb.cells().collect();
        assert_patch_continuous(&w, &b_ids, &format!("patch B (flip={flip})"));
    }

    // Error cases leave origins unchanged.
    let mut b = WorldBuilder::new();
    let pa = b.grid(2, 2);
    let pb = b.grid(2, 2);
    let pc = b.grid(2, 2);
    b.seam(&pa, 0, 0, &pb, 2, 0, 2, EdgeKind::Open, false, 0.0);
    let before: Vec<UvOrigin> = (0..b.len()).map(|id| b.cell_mut(id).uv_origin).collect();

    // Unlinked wall edge -> Err.
    assert!(b.match_uv_origin(pa.at(0, 0), 2, &pb).is_err());
    // Neighbour in pb, not pc -> Err.
    assert!(b.match_uv_origin(pa.side_cell(0, 0), 0, &pc).is_err());
    let after: Vec<UvOrigin> = (0..b.len()).map(|id| b.cell_mut(id).uv_origin).collect();
    assert_eq!(before, after, "failed match_uv_origin must leave origins unchanged");
}

#[test]
fn set_uv_origin_checks_turn() {
    let mut b = WorldBuilder::new();
    let p = b.grid(2, 2);
    let before: Vec<UvOrigin> = p.cells().map(|id| b.cell_mut(id).uv_origin).collect();
    assert!(b.set_uv_origin(&p, UvOrigin { x: 1, y: 2, turn: 4, mirror: false }).is_err());
    let after: Vec<UvOrigin> = p.cells().map(|id| b.cell_mut(id).uv_origin).collect();
    assert_eq!(before, after, "invalid turn must leave origins unchanged");
}

#[test]
fn serde_keeps_old_worlds() {
    // Strip `uv_origin` from a serialised RON world to simulate a pre-R19a save.
    let mut b = WorldBuilder::new();
    let c0 = b.add_cell();
    let w_zero = b.finish(LevelMeta::default());
    let ron_zero = w_zero.to_ron_string().expect("to_ron_string");
    assert!(!ron_zero.contains("uv_origin"), "ZERO uv_origin should be skipped in serialisation:\n{ron_zero}");
    let loaded_zero = World::from_ron_str(&ron_zero).expect("load old world without uv_origin");
    assert_eq!(loaded_zero.cell(c0).uv_origin, UvOrigin::ZERO);

    // Round-trip of a grid world preserves non-zero origins.
    let mut bg = WorldBuilder::new();
    let p = bg.grid(3, 2);
    bg.set_uv_origin(&p, UvOrigin { x: 40, y: 250, turn: 3, mirror: true }).unwrap();
    let wg = bg.finish(LevelMeta::default());
    let ron_g = wg.to_ron_string().expect("grid to_ron_string");
    let loaded_g = World::from_ron_str(&ron_g).expect("grid from_ron_str");
    assert_eq!(
        wg.cells.iter().map(|c| c.uv_origin).collect::<Vec<_>>(),
        loaded_g.cells.iter().map(|c| c.uv_origin).collect::<Vec<_>>()
    );
}
