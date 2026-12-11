//! Floor blends (issue #73): a second floor material on one side of a straight line through a
//! cell, packed into the GPU cell record and read back exactly as the shader reads it.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cell, unpack_floor_blend_t};
use manifold_core::world::{FloorBlend, LevelMeta, Pose, World};
use manifold_core::Rng;

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The definition in `FloorBlend`'s doc: signed distance `d` of cell-local `p` from the line.
fn signed_d(b: &FloorBlend, p: [f32; 2]) -> f32 {
    (p[0] - 0.5) * b.angle.cos() + (p[1] - 0.5) * b.angle.sin() - b.offset
}

/// One-cell world whose cell carries `blend`.
fn one_cell(blend: Option<FloorBlend>) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    b.cell_mut(r.at(0, 0)).floor_blend = blend;
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

#[test]
fn pack_matches_definition() {
    let bake = LightBake::flat(1, 0.3);
    let plain = pack_cell(&one_cell(None), &bake, 0);
    assert_eq!(plain.floor_blend, [0; 4], "a cell without a blend packs to zeros");
    let mut rng = Rng::new(73);
    let mut checked = 0;
    for &angle in &[0.0f32, 0.7, std::f32::consts::FRAC_PI_2, 2.5, -1.2, std::f32::consts::PI] {
        for &offset in &[0.0f32, 0.2, -0.35] {
            for &width in &[0.0f32, 0.05, 0.25, 0.5] {
                let blend = FloorBlend { mat: mat::GRASS_TURF, angle, offset, width };
                assert!(blend.check().is_ok(), "{blend:?}");
                let g = pack_cell(&one_cell(Some(blend)), &bake, 0);
                // Only the new words change.
                let mut rest = g;
                rest.floor_blend = [0; 4];
                assert_eq!(rest, plain, "{blend:?} changed other words of the record");
                assert_eq!(g.floor_blend[0] & 0xFF, mat::GRASS_TURF as u32);
                assert_ne!(g.floor_blend[0] & 0x100, 0, "enabled bit");
                assert_eq!(g.floor_blend[0] & 0xFF00_FE00, 0, "reserved bits of x");
                assert_eq!(g.floor_blend[3], 0, "reserved w");
                for _ in 0..100 {
                    let p = [rng.f32(), rng.f32()];
                    let d = signed_d(&blend, p);
                    let t = unpack_floor_blend_t(&g, p);
                    assert!((0.0..=1.0).contains(&t), "{blend:?} at {p:?}: t = {t}");
                    if d.abs() > 1.0e-3 {
                        assert_eq!(t > 0.5, d > 0.0, "{blend:?} at {p:?}: side (d = {d}, t = {t})");
                    }
                    let want = if width > 0.0 { smoothstep(-0.5 * width, 0.5 * width, d) } else if d > 0.0 { 1.0 } else { 0.0 };
                    if width > 0.0 || d.abs() > 1.0e-3 {
                        assert!((t - want).abs() <= 0.01, "{blend:?} at {p:?}: t = {t}, definition {want}");
                    }
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 6 * 3 * 4 * 100);

    // Blends that fail `check` pack to all zeros and are drawn without a blend.
    let ok = FloorBlend { mat: mat::GRASS_TURF, angle: 0.3, offset: 0.1, width: 0.2 };
    let bad = [
        FloorBlend { width: 0.6, ..ok },
        FloorBlend { width: -0.1, ..ok },
        FloorBlend { width: f32::NAN, ..ok },
        FloorBlend { angle: f32::NAN, ..ok },
        FloorBlend { offset: f32::INFINITY, ..ok },
        FloorBlend { angle: f32::NEG_INFINITY, ..ok },
    ];
    for blend in bad {
        assert!(blend.check().is_err(), "{blend:?} passes check");
        let g = pack_cell(&one_cell(Some(blend)), &bake, 0);
        assert_eq!(g.floor_blend, [0; 4], "{blend:?} packs to non-zero words");
        assert_eq!(unpack_floor_blend_t(&g, [0.9, 0.5]), 0.0);
    }
    // `width` may be left out in data; it defaults to a sharp edge.
    let parsed: FloorBlend = serde_json::from_str(r#"{"mat": 29, "angle": 1.0, "offset": 0.0}"#).unwrap();
    assert_eq!(parsed, FloorBlend { mat: 29, angle: 1.0, offset: 0.0, width: 0.0 });
}

#[test]
fn cells_without_blends_serialize_as_before() {
    let w = one_cell(None);
    let json = serde_json::to_string(&w.cells[0]).unwrap();
    assert!(!json.contains("floor_blend"), "{json}");
    let back: manifold_core::world::Cell = serde_json::from_str(&json).unwrap();
    assert_eq!(back, w.cells[0]);
    let blend = FloorBlend { mat: mat::ASPHALT, angle: 0.5, offset: -0.1, width: 0.05 };
    let w = one_cell(Some(blend));
    let back: manifold_core::world::Cell = serde_json::from_str(&serde_json::to_string(&w.cells[0]).unwrap()).unwrap();
    assert_eq!(back.floor_blend, Some(blend));
}
