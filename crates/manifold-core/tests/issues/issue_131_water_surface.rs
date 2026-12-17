//! Water surfaces (issue #131): a water plane per cell, packed into the GPU cell record, with
//! builder helpers for lakes and streams, a depth query and validation.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::gpu::{GpuCell, LightBake, pack_cell, unpack_water};
use manifold_core::validate;
use manifold_core::water::water_cover;
use manifold_core::world::{Cell, LevelMeta, Plane, Pose, WaterSurface, World};

fn room(w: u32, h: u32) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 4.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 2);
    (b, p)
}

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn one_cell(water: Option<WaterSurface>) -> World {
    let (mut b, p) = room(1, 1);
    b.cell_mut(p.at(0, 0)).water = water;
    finish(b, &p)
}

#[test]
fn packs_into_its_own_words() {
    assert_eq!(std::mem::size_of::<GpuCell>(), 224);
    let bake = LightBake::flat(1, 0.3);
    let plain = pack_cell(&one_cell(None), &bake, 0);
    assert_eq!(plain.water, [0; 4]);
    assert_eq!(unpack_water(&plain), None);

    let w = WaterSurface::on(Plane::sloped(0.25, -0.1, 0.05)).with_material(mat::WATER_RIPPLE).with_look(1.5, 0.4);
    let g = pack_cell(&one_cell(Some(w)), &bake, 0);
    let mut rest = g;
    rest.water = [0; 4];
    assert_eq!(rest, plain, "water changed other words of the record");
    assert_eq!(g.water[..3], [0.25f32.to_bits(), (-0.1f32).to_bits(), 0.05f32.to_bits()]);
    assert_eq!(g.water[3], mat::WATER_RIPPLE as u32 | 0x100 | (48 << 16) | (102 << 24));
    assert_eq!(g.water[3] & 0xFE00, 0, "reserved bits");
    let back = unpack_water(&g).unwrap();
    assert_eq!((back.plane, back.mat, back.clarity), (w.plane, w.mat, 1.5));
    assert!((back.ripple - 0.4).abs() < 1.0 / 255.0);

    // The defaults, and the clarity range's ends, survive the packing.
    let d = unpack_water(&pack_cell(&one_cell(Some(WaterSurface::flat(0.1))), &bake, 0)).unwrap();
    assert_eq!((d.mat, d.clarity), (mat::DEEP_WATER, WaterSurface::DEFAULT_CLARITY));
    for clarity in [0.02, 8.0] {
        let w = WaterSurface::flat(0.0).with_look(clarity, 0.0);
        assert!(w.check().is_ok());
        let back = unpack_water(&pack_cell(&one_cell(Some(w)), &bake, 0)).unwrap();
        assert!(back.clarity > 0.0 && (back.clarity - clarity).abs() <= 1.0 / 32.0, "{clarity} -> {}", back.clarity);
    }

    // A surface that fails its check is not packed (drawn as no water) and is a validation error.
    let ok = WaterSurface::flat(0.0);
    let bad = [
        WaterSurface::on(Plane::flat(f32::NAN)),
        WaterSurface::on(Plane::sloped(0.0, f32::INFINITY, 0.0)),
        ok.with_look(0.0, 0.5),
        ok.with_look(9.0, 0.5),
        ok.with_look(f32::NAN, 0.5),
        ok.with_look(1.0, 1.5),
        ok.with_look(1.0, -0.1),
    ];
    for w in bad {
        assert!(w.check().is_err(), "{w:?} passes its check");
        let world = one_cell(Some(w));
        assert_eq!(pack_cell(&world, &bake, 0), plain, "{w:?}");
        let r = validate(&world);
        assert!(r.errors.iter().any(|e| e.starts_with("cell 0: water: ")), "{w:?}: {:?}", r.errors);
        assert_eq!(world.water_depth_at(0, 0.5, 0.5), None);
    }
    assert!(validate(&one_cell(Some(ok))).errors.is_empty());
}

#[test]
fn cells_without_water_serialize_as_before() {
    let w = one_cell(None);
    let json = serde_json::to_string(&w.cells[0]).unwrap();
    assert!(!json.contains("water"), "{json}");
    assert_eq!(serde_json::from_str::<Cell>(&json).unwrap(), w.cells[0]);
    let water = WaterSurface::flat(0.3).with_look(2.0, 0.25);
    let w = one_cell(Some(water));
    let back: Cell = serde_json::from_str(&serde_json::to_string(&w.cells[0]).unwrap()).unwrap();
    assert_eq!(back.water, Some(water));
    // Only the plane is required in data.
    let parsed: WaterSurface = serde_json::from_str(r#"{"plane": {"z": 0.5}}"#).unwrap();
    assert_eq!(parsed, WaterSurface::flat(0.5));
}

#[test]
fn a_lake_meets_the_terrain_inside_cells() {
    // A beach falling to the east: 0.3 at x = 0 down to -0.5 at x = 2.
    let (mut b, p) = room(2, 2);
    b.set_floor_heights(&p, &[0.3, -0.1, -0.5, 0.3, -0.1, -0.5, 0.3, -0.1, -0.5]).unwrap();
    assert_eq!(b.set_water(&p, Some(WaterSurface::flat(0.0))), 4);
    assert_eq!(b.set_water(&p, Some(WaterSurface::flat(0.0))), 0, "the same water again changes nothing");
    let w = finish(b.clone(), &p);
    assert!(validate(&w).errors.is_empty());
    // The waterline is at x = 0.75 of the west cells, not on a cell edge.
    let west = p.at(0, 1);
    assert_eq!(w.water_depth_at(west, 0.7, 0.5), None, "dry beach");
    let d = w.water_depth_at(west, 0.8, 0.5).unwrap();
    assert!((d - 0.02).abs() < 1e-5, "{d}");
    let deep = w.water_depth_at(p.at(1, 0), 1.0, 0.2).unwrap();
    assert!((deep - 0.5).abs() < 1e-5, "{deep}");
    // Depth is continuous across the shared edge.
    let (l, r) = (w.water_depth_at(west, 1.0, 0.5).unwrap(), w.water_depth_at(p.at(1, 1), 0.0, 0.5).unwrap());
    assert!((l - r).abs() < 1e-6 && (l - 0.1).abs() < 1e-5);
    assert_eq!(w.water_depth_at(999, 0.5, 0.5), None, "a cell out of range");

    // Draining, and refusing bad input.
    assert_eq!(b.set_water(&p, Some(WaterSurface::flat(0.0).with_look(-1.0, 0.0))), 0, "a bad surface changes nothing");
    assert_eq!(b.set_water(&Patch { base: p.base, w: 9, h: 9 }, None), 0, "a patch past the builder");
    assert!(b.cells.iter().all(|c| c.water == Some(WaterSurface::flat(0.0))));
    assert_eq!(b.set_water(&p, None), 4);
    assert!(b.cells.iter().all(|c| c.water.is_none()));
}

#[test]
fn a_stream_follows_corner_heights() {
    let (mut b, p) = room(3, 1);
    let look = WaterSurface::flat(99.0).with_material(mat::WATER_RIPPLE).with_look(0.5, 1.0);
    // The surface drops 0.1 per cell to the east.
    let heights: Vec<f32> = (0..2).flat_map(|_| (0..4).map(|i| 0.2 - 0.1 * i as f32)).collect();
    b.set_water_heights(&p, &heights, look).unwrap();
    for x in 0..3u32 {
        let w = b.cell(p.at(x, 0)).water.unwrap();
        assert_eq!((w.mat, w.clarity, w.ripple), (mat::WATER_RIPPLE, 0.5, 1.0));
        assert!((w.plane.at(0.0, 0.5) - (0.2 - 0.1 * x as f32)).abs() < 1e-6, "cell {x}: {:?}", w.plane);
        assert!((w.plane.gx + 0.1).abs() < 1e-6 && w.plane.gy.abs() < 1e-6);
    }
    let (a, c) = (b.cell(p.at(0, 0)).water.unwrap().plane, b.cell(p.at(1, 0)).water.unwrap().plane);
    assert!((a.at(1.0, 0.5) - c.at(0.0, 0.5)).abs() < 1e-6, "neighbours agree on their shared edge");

    let before = b.cells.clone();
    let e = b.set_water_heights(&p, &heights[..7], look).unwrap_err();
    assert!(e.starts_with("set_water_heights: 7 heights for a 3x1 patch"), "{e}");
    let mut nan = heights.clone();
    nan[2] = f32::NAN;
    assert!(b.set_water_heights(&p, &nan, look).unwrap_err().contains("corner (2, 0) is NaN"));
    let e = b.set_water_heights(&p, &heights, look.with_look(1.0, 2.0)).unwrap_err();
    assert_eq!(e, "set_water_heights: water: ripple 2 is outside 0..=1");
    assert_eq!(b.cells, before, "a refused call changed a cell");
}

#[test]
fn cover_grows_with_the_path_under_water() {
    assert_eq!(water_cover(0.0, 0.5), 0.0);
    assert_eq!(water_cover(-1.0, 0.5), 0.0);
    assert!((water_cover(0.5, 0.5) - 0.632_120_56).abs() < 1e-6, "one clarity length hides 63 %");
    let mut last = 0.0;
    for k in 1..200 {
        let c = water_cover(k as f32 * 0.02, 0.75);
        assert!(c > last && c < 1.0, "{k}: {c}");
        last = c;
    }
    assert!(last > 0.99);
}
