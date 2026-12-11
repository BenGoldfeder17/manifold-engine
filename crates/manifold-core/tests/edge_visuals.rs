//! Per-edge visuals: wall-material override and opening-frame tint, from blueprint to GPU bits.

use manifold_core::gpu::unpack_edge_visuals;
use manifold_core::visuals::{frame_weight, pack_word, unpack_word};
use manifold_core::{
    EdgeKind, EdgeVisuals, FrameTint, LevelBlueprint, LightBake, World, pack_cell, pack_cells,
};

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// FNV-1a hashes of `pack_cells(flat bake)` for the shipped levels, recorded before per-edge
/// visuals existed. Worlds without edge visuals must keep packing to exactly these bytes.
const PACKED_HASHES: [(&str, u64); 10] = [
    ("arctic_anomaly_observatory", 0xb2e5492bc4b95288),
    ("classical_marble_museum", 0x88cc62eae3b64575),
    ("euclidean_facility", 0xd30569cb088e1dd2),
    ("industrial_warehouse_yard", 0x7fc943c9f1cdc261),
    ("medieval_arcane_sanctum", 0x5793b21c49267f2f),
    ("nexus_citadel_hub", 0x116be31acc8aa5cf),
    ("non_euclidean_backrooms", 0xb434a650d3716414),
    ("physics_proving_grounds", 0x4628b4fc6e4af1b6),
    ("scifi_reactor_station", 0x3ecfc58b86864f19),
    ("zen_garden_sanctuary", 0xa4d27a1ba1701ccc),
];

fn level(name: &str) -> World {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/levels")
        .join(format!("{name}.toml"));
    LevelBlueprint::from_toml_str(&std::fs::read_to_string(path).unwrap())
        .unwrap()
        .compile()
        .unwrap()
}

#[test]
fn worlds_without_edge_visuals_pack_to_the_same_bytes_as_before() {
    for (name, want) in PACKED_HASHES {
        let w = level(name);
        let cells = pack_cells(&w, &LightBake::flat(w.len(), 0.15));
        // The hashes cover the first 192 bytes of each record, its size when they were taken;
        // the floor-blend words added after them are zero without a blend.
        let old: Vec<u8> = cells.iter().flat_map(|c| bytemuck::bytes_of(c)[..192].to_vec()).collect();
        let got = fnv(&old);
        assert_eq!(got, want, "{name}: packed bytes changed (0x{got:016x})");
        assert!(cells.iter().all(|c| c.floor[3] == 0.0 && c.ceil[3] == 0.0 && c.floor_blend == [0; 4]));
    }
}

#[test]
fn packed_words_are_always_finite_normal_or_zero() {
    let mut payloads = vec![0u32, 1, 0x7F, 0x7F_FFFF, 0x80_0000, (1 << 28) - 1];
    let mut x = 0x1234_5678u32;
    for _ in 0..10_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        payloads.push(x & ((1 << 28) - 1));
    }
    for p in payloads {
        let f = pack_word(p);
        assert_eq!(unpack_word(f), p);
        assert!(f.is_finite() && (p == 0 || f.is_normal()), "payload {p:#x} -> {f:e}");
        assert!(f >= 0.0);
    }
}

fn sample_visuals() -> [EdgeVisuals; 4] {
    [
        EdgeVisuals {
            wall_mat: Some(127),
            frame_tint: Some(FrameTint {
                rgb: [1.0, 3.0 / 7.0, 0.0],
                strength: 4.0,
            }),
        },
        EdgeVisuals {
            wall_mat: Some(0),
            frame_tint: None,
        },
        EdgeVisuals::NONE,
        EdgeVisuals {
            wall_mat: None,
            frame_tint: Some(FrameTint {
                rgb: [0.0, 0.4, 1.0],
                strength: 1.3,
            }),
        },
    ]
}

#[test]
fn set_pack_unpack_round_trip() {
    let mut w = level("non_euclidean_backrooms");
    let c = w.meta.spawn.cell;
    let vis = sample_visuals();
    for (e, v) in vis.iter().enumerate() {
        w.set_edge_visuals(c, e as u8, *v, false).unwrap();
    }
    let g = pack_cell(&w, &LightBake::flat(w.len(), 0.15), c);
    for (e, v) in vis.iter().enumerate() {
        let back = unpack_edge_visuals(&g, e);
        assert_eq!(back, v.quantized(), "edge {e}");
        assert_eq!(back.quantized(), back, "quantisation is idempotent");
    }
    // A value on the quantisation grid packs exactly.
    assert_eq!(vis[0].quantized(), vis[0]);
    // Existing fields keep their meaning.
    let plain = pack_cell(&level("non_euclidean_backrooms"), &LightBake::flat(w.len(), 0.15), c);
    for e in 0..4 {
        assert_eq!(g.e_info[e] & !0xF8, plain.e_info[e] & !0xF8);
        assert_eq!(g.e_to[e], plain.e_to[e]);
    }
    assert_eq!(g.floor[..3], plain.floor[..3]);
    assert_eq!(g.ceil[..3], plain.ceil[..3]);
    assert!(g.floor[3].is_normal() && g.ceil[3].is_normal());
}

#[test]
fn invalid_edge_visuals_are_errors() {
    let mut w = level("non_euclidean_backrooms");
    let before = w.clone();
    let bad_mat = EdgeVisuals {
        wall_mat: Some(200),
        frame_tint: None,
    };
    assert!(w.set_edge_visuals(0, 0, bad_mat, false).is_err());
    let nan = EdgeVisuals {
        wall_mat: None,
        frame_tint: Some(FrameTint {
            rgb: [f32::NAN, 0.0, 0.0],
            strength: 1.0,
        }),
    };
    assert!(w.set_edge_visuals(0, 0, nan, false).is_err());
    assert!(w.set_edge_visuals(99_999, 0, EdgeVisuals::NONE, false).is_err());
    assert!(w.set_edge_visuals(0, 4, EdgeVisuals::NONE, false).is_err());
    assert_eq!(w, before);
}

#[test]
fn set_both_faces_and_clear_restores_the_world() {
    let original = level("euclidean_facility");
    let mut w = original.clone();
    let (cell, edge) = (0..w.len() as u32)
        .flat_map(|c| (0..4u8).map(move |e| (c, e)))
        .find(|&(c, e)| w.cells[c as usize].edges[e as usize].linked())
        .unwrap();
    let far = w.cells[cell as usize].edges[edge as usize];
    let v = sample_visuals()[0];
    let changed = w.set_edge_visuals(cell, edge, v, true).unwrap();
    let mut expect = vec![cell, far.to];
    expect.sort_unstable();
    expect.dedup();
    assert_eq!(changed, expect);
    assert_eq!(w.cells[far.to as usize].edges[far.to_edge as usize].visuals, v);
    w.clear_edge_visuals(cell, edge, true).unwrap();
    assert_eq!(w, original);
}

#[test]
fn blueprint_visuals_reach_the_packed_cell() {
    let src = r#"
name = "visuals"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 1
depth = 1
[[rooms]]
id = "b"
width = 1
depth = 1
[[connections]]
from_room = "a"
from_side = "east"
to_room = "b"
to_side = "west"
kind = "door"
visuals = { wall_mat = "neon_amber", frame_tint = [1.0, 0.45, 0.0], frame_strength = 2.0 }
[[exits]]
room = "b"
side = "east"
visuals = { frame_strength = 1.0 }
"#;
    let bp = LevelBlueprint::from_toml_str(src).unwrap();
    // Round trips through TOML and RON.
    assert_eq!(LevelBlueprint::from_toml_str(&bp.to_toml_string().unwrap()).unwrap(), bp);
    assert_eq!(LevelBlueprint::from_ron_str(&bp.to_ron_string().unwrap()).unwrap(), bp);
    let w = bp.compile().unwrap();
    assert!(manifold_core::validate(&w).ok());
    let bake = LightBake::flat(w.len(), 0.15);
    let amber = manifold_core::consts::mat::NEON_AMBER;
    let (a, b) = (0u32, 1u32);
    let ga = pack_cell(&w, &bake, a);
    let gb = pack_cell(&w, &bake, b);
    let va = unpack_edge_visuals(&ga, 0);
    assert_eq!(va.wall_mat, Some(amber));
    let t = va.frame_tint.unwrap();
    assert!((t.strength - 2.0).abs() < 0.2 && t.rgb[0] == 1.0 && t.rgb[2] == 0.0, "{t:?}");
    assert_eq!(unpack_edge_visuals(&gb, 2), va, "both faces of the connection");
    let exit = unpack_edge_visuals(&gb, 0);
    assert_eq!(exit.wall_mat, None);
    assert_eq!(exit.frame_tint.unwrap().rgb, [1.0, 1.0, 1.0]);
    // Untouched edges stay plain.
    assert!(unpack_edge_visuals(&ga, 1).is_none());

    for bad in [
        r#"visuals = { wall_mat = "no_such_material" }"#,
        r#"visuals = { wall_mat = "sky" }"#,
        r#"visuals = { frame_colour = [1.0, 0.0, 0.0] }"#,
    ] {
        let s = src.replace(
            r#"visuals = { wall_mat = "neon_amber", frame_tint = [1.0, 0.45, 0.0], frame_strength = 2.0 }"#,
            bad,
        );
        let r = LevelBlueprint::from_toml_str(&s).and_then(|bp| bp.compile().map(|_| ()));
        assert!(r.is_err(), "{bad} must be rejected");
    }
}

#[test]
fn glue_with_visuals_then_unglue_restores_the_world() {
    let original = LevelBlueprint::from_toml_str(
        r#"
name = "portal gun"
spawn = { room = "a", x = 0.5, y = 0.5 }
[[rooms]]
id = "a"
width = 3
depth = 1
[[rooms]]
id = "b"
width = 2
depth = 1
[[connections]]
from_room = "a"
from_side = "north"
to_room = "b"
to_side = "south"
kind = "door"
visuals = { wall_mat = "brick" }
"#,
    )
    .unwrap()
    .compile()
    .unwrap();
    let mut w = original.clone();
    let [orange, _, _, blue] = sample_visuals();
    let h = w
        .glue_runtime_with((2, 0), (4, 0), EdgeKind::Wide, orange, blue)
        .unwrap();
    assert_eq!(w.cells[2].edges[0].visuals, orange);
    assert_eq!(w.cells[4].edges[0].visuals, blue);
    let bake = LightBake::flat(w.len(), 0.15);
    assert_eq!(unpack_edge_visuals(&pack_cell(&w, &bake, 2), 0), orange.quantized());
    assert_eq!(unpack_edge_visuals(&pack_cell(&w, &bake, 4), 0), blue.quantized());
    // Gluing a face that already has visuals keeps them with plain glue_runtime.
    let h2 = w.glue_runtime((0, 2), (3, 2), EdgeKind::Door).unwrap();
    w.unglue(h).unwrap();
    w.unglue(h2).unwrap();
    assert_eq!(w, original, "unglue restores the previous visuals exactly");
}

#[test]
fn frame_weight_marks_the_band_around_the_opening() {
    let mut w = level("euclidean_facility");
    // Make sure one linked edge is a door.
    let (cell, e) = (0..w.len() as u32)
        .flat_map(|c| (0..4u8).map(move |e| (c, e)))
        .find(|&(c, e)| w.cells[c as usize].edges[e as usize].linked())
        .unwrap();
    w.cells[cell as usize].edges[e as usize].kind = EdgeKind::Door;
    let c = &w.cells[cell as usize];
    let o = EdgeKind::Door.opening().unwrap();
    let fz = c.floor.at(0.5, 0.5);
    let at = |f: f32, z: f32| {
        let p = manifold_core::topo::edge_point(e, manifold_core::consts::WALL_T, f);
        frame_weight(c, e, [p[0], p[1], fz + z])
    };
    assert_eq!(at(o.f0 - 0.02, 0.5), 1.0, "jamb face next to the opening");
    assert_eq!(at(0.5, o.z1 + 0.02), 1.0, "lintel face above the opening");
    assert_eq!(at(0.05, 0.5), 0.0, "far end of the jamb");
    assert_eq!(at(0.5, o.z1 + 0.3), 0.0, "high above the lintel");
    let wall = w.cells[cell as usize]
        .edges
        .iter()
        .position(|x| x.kind == EdgeKind::Wall)
        .map(|k| k as u8);
    if let Some(k) = wall {
        let p = manifold_core::topo::edge_point(k, manifold_core::consts::WALL_T, 0.5);
        assert_eq!(frame_weight(c, k, [p[0], p[1], fz + 0.5]), 0.0, "plain walls have no frame");
    }
}

#[test]
fn wgsl_edge_visual_helpers_parse() {
    let mut src = manifold_core::wgsl::prelude();
    src.push_str(
        r#"
@group(0) @binding(0) var<storage, read> cells: array<Cell>;
@compute @workgroup_size(1)
fn main() {
    let c = cells[0];
    let m = edge_wall_mat(c, 1u);
    let t = edge_frame_tint(c, 2u);
    let f = edge_frame_weight(c, 3u, vec3<f32>(0.5, 0.0, 0.5));
    if (m == 0u && t.w > 0.0 && f > 0.0) {}
}
"#,
    );
    let module = naga::front::wgsl::parse_str(&src).expect("prelude with edge visual helpers must parse");
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    v.validate(&module).expect("prelude must validate");
}
