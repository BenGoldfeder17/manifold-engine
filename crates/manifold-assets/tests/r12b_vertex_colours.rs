//! Per-vertex colour baking during glTF import (R12b): baking varying vertex colours into a
//! base-colour texture layer over the primitive's UVs, refusal reasons with per-triangle fallback,
//! gutter dilation, cut-out alpha, round-trip invariance, and the 200k-triangle import budget.

use manifold_assets::math::{linear_to_srgb, srgb_to_linear};
use manifold_assets::{
    AtlasImage, ImportLimits, MESH_TEX_BYTES, MESH_TEX_SIZE, MeshImportOptions, builtin_cargo_crate,
    builtin_column_pillar, builtin_obelisk_core, builtin_sentinel_construct, builtin_survey_drone, export_glb,
    load_gltf_bytes_with_options, load_gltf_bytes_with_report, tri_alpha_layers,
};
use serde_json::{Value, json};
use std::time::Instant;

fn pack_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(doc).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

fn solid_png(side: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::with_capacity((side * side * 4) as usize);
    for _ in 0..(side * side) {
        buf.extend_from_slice(&rgba);
    }
    AtlasImage { width: side, height: side, rgba: buf }.encode_png().unwrap()
}

struct GlbPrim<'a> {
    positions: &'a [[f32; 3]],
    uvs: Option<&'a [[f32; 2]]>,
    colors: &'a [[f32; 4]],
    indices: &'a [u32],
    material: Option<Value>,
    base_png: Option<&'a [u8]>,
}

fn build_glb(p: GlbPrim<'_>) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();

    let push_bytes = |bin: &mut Vec<u8>, views: &mut Vec<Value>, data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let idx = views.len();
        views.push(json!({ "buffer": 0, "byteOffset": off, "byteLength": data.len() }));
        idx
    };

    let mut pos_bytes = Vec::with_capacity(p.positions.len() * 12);
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for pos in p.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(pos[k]);
            hi[k] = hi[k].max(pos[k]);
            pos_bytes.extend_from_slice(&pos[k].to_le_bytes());
        }
    }
    let pos_v = push_bytes(&mut bin, &mut views, &pos_bytes);
    let pos_a = accessors.len();
    accessors.push(json!({
        "bufferView": pos_v, "componentType": 5126, "count": p.positions.len(),
        "type": "VEC3", "min": lo, "max": hi
    }));

    let mut attrs = json!({ "POSITION": pos_a });

    if let Some(uvs) = p.uvs {
        let mut uv_bytes = Vec::with_capacity(uvs.len() * 8);
        for uv in uvs {
            uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
            uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
        }
        let uv_v = push_bytes(&mut bin, &mut views, &uv_bytes);
        let uv_a = accessors.len();
        accessors.push(json!({
            "bufferView": uv_v, "componentType": 5126, "count": uvs.len(), "type": "VEC2"
        }));
        attrs["TEXCOORD_0"] = json!(uv_a);
    }

    let mut col_bytes = Vec::with_capacity(p.colors.len() * 16);
    for c in p.colors {
        for ch in c {
            col_bytes.extend_from_slice(&ch.to_le_bytes());
        }
    }
    let col_v = push_bytes(&mut bin, &mut views, &col_bytes);
    let col_a = accessors.len();
    accessors.push(json!({
        "bufferView": col_v, "componentType": 5126, "count": p.colors.len(), "type": "VEC4"
    }));
    attrs["COLOR_0"] = json!(col_a);

    let mut idx_bytes = Vec::with_capacity(p.indices.len() * 4);
    for &i in p.indices {
        idx_bytes.extend_from_slice(&i.to_le_bytes());
    }
    let idx_v = push_bytes(&mut bin, &mut views, &idx_bytes);
    let idx_a = accessors.len();
    accessors.push(json!({
        "bufferView": idx_v, "componentType": 5125, "count": p.indices.len(), "type": "SCALAR"
    }));

    let mut prim = json!({ "attributes": attrs, "indices": idx_a, "mode": 4 });
    let mut doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "card", "mesh": 0 }],
        "meshes": [{ "name": "card_mesh", "primitives": [] }],
        "buffers": [{ "byteLength": 0 }],
        "bufferViews": [],
        "accessors": [],
    });

    if let Some(png) = p.base_png {
        let img_v = push_bytes(&mut bin, &mut views, png);
        doc["images"] = json!([{ "bufferView": img_v, "mimeType": "image/png" }]);
        doc["textures"] = json!([{ "source": 0 }]);
    }
    if let Some(mut mat) = p.material {
        if p.base_png.is_some() {
            mat["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": 0 });
        }
        doc["materials"] = json!([mat]);
        prim["material"] = json!(0);
    } else if p.base_png.is_some() {
        doc["materials"] = json!([{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }]);
        prim["material"] = json!(0);
    }

    doc["meshes"][0]["primitives"] = json!([prim]);
    doc["buffers"][0]["byteLength"] = json!(bin.len());
    doc["bufferViews"] = json!(views);
    doc["accessors"] = json!(accessors);
    pack_glb(&doc, &bin)
}

fn quad_positions() -> [[f32; 3]; 4] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
}

fn quad_uvs() -> [[f32; 2]; 4] {
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
}

fn quad_indices() -> [u32; 6] {
    [0, 1, 2, 0, 2, 3]
}

fn red_blue_quad_colors() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 1.0], // u = 0
        [0.0, 0.0, 1.0, 1.0], // u = 1
        [0.0, 0.0, 1.0, 1.0], // u = 1
        [1.0, 0.0, 0.0, 1.0], // u = 0
    ]
}

fn encode_srgb_byte(v: f32) -> u8 {
    (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8
}

fn load_report(id: &str, bytes: &[u8], height: f32) -> (manifold_assets::MeshAsset, manifold_assets::ImportReport) {
    load_gltf_bytes_with_report(id, bytes, &MeshImportOptions::target_height(height)).unwrap()
}

#[test]
fn varying_vertex_colours_are_baked_over_the_uvs() {
    let glb = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&quad_uvs()),
        colors: &red_blue_quad_colors(),
        indices: &quad_indices(),
        material: None,
        base_png: None,
    });
    let (asset, report) = load_report("quad", &glb, 1.0);
    assert_eq!(asset.textures.len(), 1, "expected one new 256 layer");
    assert_eq!(asset.textures[0].len(), MESH_TEX_BYTES);
    assert!(
        report.kept.iter().any(|l| l.contains("vertex colours baked into a 256x256 layer")),
        "expected kept report line, got: {report:?}"
    );
    assert!(report.dropped.is_empty(), "unexpected dropped lines: {:?}", report.dropped);

    let x = 63usize;
    let y = 128usize;
    let u = (x as f32 + 0.5) / MESH_TEX_SIZE as f32;
    let expected_r = encode_srgb_byte(1.0 - u);
    let expected_b = encode_srgb_byte(u);
    let off = (y * MESH_TEX_SIZE as usize + x) * 4;
    let px = &asset.textures[0][off..off + 4];
    assert!(px[0].abs_diff(expected_r) <= 2, "R: got {}, want {expected_r} (u={u})", px[0]);
    assert_eq!(px[1], 0, "G should be 0, got {}", px[1]);
    assert!(px[2].abs_diff(expected_b) <= 2, "B: got {}, want {expected_b} (u={u})", px[2]);
    assert_eq!(px[3], 255, "A should be 255, got {}", px[3]);

    let white = u32::from_le_bytes([255, 255, 255, 255]);
    assert_eq!(asset.parts[0].tris.len(), 2);
    for tri in &asset.parts[0].tris {
        assert_eq!(tri.rgba, white, "part triangle rgba must be white");
        assert_eq!(tri.tex_layer, 0);
    }
    for tri in &asset.rest_bvh.tris {
        assert_eq!(tri.rgba, white, "rest_bvh triangle rgba must be white");
        assert_eq!(tri.tex_layer, 0);
    }
}

#[test]
fn baking_multiplies_the_base_texture() {
    let grey = solid_png(16, [128, 128, 128, 255]);
    // Varying colours across all three channels so the (1.0, 0.5, 1.0, 1.0) baseColorFactor is tested on G as well.
    let colors = [
        [1.0, 1.0, 0.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let factor = [1.0f32, 0.5, 1.0, 1.0];
    let glb = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&quad_uvs()),
        colors: &colors,
        indices: &quad_indices(),
        material: Some(json!({
            "name": "tinted",
            "pbrMetallicRoughness": { "baseColorFactor": factor }
        })),
        base_png: Some(&grey),
    });
    let (asset, report) = load_report("quad_tex", &glb, 1.0);
    assert_eq!(asset.textures.len(), 2, "base layer + baked layer");
    assert!(report.kept.iter().any(|l| l.contains("vertex colours baked")), "{report:?}");

    let baked_layer = asset.parts[0].tris[0].tex_layer as usize;
    assert_eq!(baked_layer, 1);

    let x = 63usize;
    let y = 128usize;
    let u = (x as f32 + 0.5) / MESH_TEX_SIZE as f32;
    let base_lin = srgb_to_linear(128.0 / 255.0);
    let col = [1.0 - u, 1.0 - 0.5 * u, u];
    let expected = [
        encode_srgb_byte(base_lin * col[0] * factor[0]),
        encode_srgb_byte(base_lin * col[1] * factor[1]),
        encode_srgb_byte(base_lin * col[2] * factor[2]),
    ];
    let off = (y * MESH_TEX_SIZE as usize + x) * 4;
    let px = &asset.textures[baked_layer][off..off + 4];
    for c in 0..3 {
        assert!(px[c].abs_diff(expected[c]) <= 2, "channel {c}: got {}, want {} (px={px:?})", px[c], expected[c]);
    }
    assert_eq!(px[3], 255);
    let white = u32::from_le_bytes([255, 255, 255, 255]);
    for tri in &asset.rest_bvh.tris {
        assert_eq!(tri.rgba, white);
        assert_eq!(tri.tex_layer, 1);
    }
}

#[test]
fn constant_colours_keep_todays_path() {
    let flat_color = [0.25f32, 0.5, 0.75, 1.0];
    let glb = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&quad_uvs()),
        colors: &[flat_color; 4],
        indices: &quad_indices(),
        material: None,
        base_png: None,
    });
    let (asset, report) = load_report("const_quad", &glb, 1.0);
    assert!(asset.textures.is_empty(), "constant colours must not bake a new layer");
    assert!(report.is_empty(), "constant colours must emit no report line, got {report:?}");
    let want_rgba = u32::from_le_bytes([
        encode_srgb_byte(flat_color[0]),
        encode_srgb_byte(flat_color[1]),
        encode_srgb_byte(flat_color[2]),
        255,
    ]);
    for tri in &asset.rest_bvh.tris {
        assert_eq!(tri.rgba, want_rgba);
    }

    // Export of five built-in meshes re-imports with no extra layer and no report line.
    let builtins = [
        builtin_cargo_crate(),
        builtin_column_pillar(),
        builtin_obelisk_core(),
        builtin_sentinel_construct(),
        builtin_survey_drone(),
    ];
    for m in &builtins {
        let bytes = export_glb(m);
        let (re, rep) = load_report(&m.id, &bytes, m.target_height);
        assert_eq!(re.textures.len(), m.textures.len(), "{}: texture layer count changed", m.id);
        assert_eq!(re.large_textures.len(), m.large_textures.len(), "{}: large layer count changed", m.id);
        assert!(rep.is_empty(), "{}: unexpected report lines: {rep:?}", m.id);
    }
}

#[test]
fn tiling_and_overlap_fall_back_with_a_reason() {
    // 1. Tiling: UVs reaching 2.0 -> not baked; the report (kept: drawn per vertex) mentions tiling.
    let tiled_uvs = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
    let glb_tiled = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&tiled_uvs),
        colors: &red_blue_quad_colors(),
        indices: &quad_indices(),
        material: None,
        base_png: None,
    });
    let (tiled, rep_tiled) = load_report("tiled", &glb_tiled, 1.0);
    assert!(tiled.textures.is_empty());
    assert!(
        rep_tiled.kept.iter().any(|l| l.contains("tiling")),
        "expected a not-baked note mentioning tiling in kept, got: {rep_tiled:?}"
    );
    let white = u32::from_le_bytes([255, 255, 255, 255]);
    assert_ne!(
        tiled.rest_bvh.tris[0].rgba, white,
        "the triangle colour stays the averaged colour even when drawn per vertex"
    );

    // 2. Overlapping UV islands with different colours -> not baked; the kept note mentions overlapping.
    let overlap_pos = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.1],
        [1.0, 0.0, 0.1],
        [0.0, 1.0, 0.1],
    ];
    let overlap_uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let overlap_diff_cols = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ];
    let glb_diff = build_glb(GlbPrim {
        positions: &overlap_pos,
        uvs: Some(&overlap_uvs),
        colors: &overlap_diff_cols,
        indices: &[0, 1, 2, 3, 4, 5],
        material: None,
        base_png: None,
    });
    let (diff, rep_diff) = load_report("overlap_diff", &glb_diff, 1.0);
    assert!(diff.textures.is_empty());
    assert!(
        rep_diff.kept.iter().any(|l| l.contains("overlapping")),
        "expected a not-baked note mentioning overlapping in kept, got: {rep_diff:?}"
    );

    // 3. Same UV region with equal colours -> baked cleanly.
    let overlap_same_cols = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    let glb_same = build_glb(GlbPrim {
        positions: &overlap_pos,
        uvs: Some(&overlap_uvs),
        colors: &overlap_same_cols,
        indices: &[0, 1, 2, 3, 4, 5],
        material: None,
        base_png: None,
    });
    let (same, rep_same) = load_report("overlap_same", &glb_same, 1.0);
    assert_eq!(same.textures.len(), 1, "overlapping triangles with equal colours must bake");
    assert!(rep_same.dropped.is_empty(), "{rep_same:?}");
    assert!(rep_same.kept.iter().any(|l| l.contains("vertex colours baked")), "{rep_same:?}");

    // 4. Missing UVs -> not baked; the kept note mentions no texture coordinates.
    let glb_no_uv = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: None,
        colors: &red_blue_quad_colors(),
        indices: &quad_indices(),
        material: None,
        base_png: None,
    });
    let (no_uv, rep_no_uv) = load_report("no_uv", &glb_no_uv, 1.0);
    assert!(no_uv.textures.is_empty());
    assert!(
        rep_no_uv.kept.iter().any(|l| l.contains("no texture coordinates")),
        "expected a not-baked note mentioning missing UVs in kept, got: {rep_no_uv:?}"
    );

    // 5. A part whose triangles have no room for per-vertex colours (a textured cut-out) still falls back
    // to one averaged colour per triangle, and the report says so under `dropped`.
    let grey = solid_png(16, [128, 128, 128, 255]);
    let glb_cutout = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&tiled_uvs),
        colors: &red_blue_quad_colors(),
        indices: &quad_indices(),
        material: Some(json!({
            "name": "cutout",
            "alphaMode": "MASK",
            "alphaCutoff": 0.5,
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0] }
        })),
        base_png: Some(&grey),
    });
    let (_, rep_cutout) = load_report("tiled_cutout", &glb_cutout, 1.0);
    assert!(
        rep_cutout.dropped.iter().any(|l| l.contains("averaged per triangle") && l.contains("tiling")),
        "a textured cut-out cannot hold per-vertex colours; expected the averaging note in dropped, got: {rep_cutout:?}"
    );
}

#[test]
fn uncovered_texels_take_the_nearest_colour() {
    // One triangle covering only the left half of UV space (u in 0..0.5), varying slightly in red so baking runs.
    let pos = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let uvs = [[0.0, 0.0], [0.5, 0.0], [0.0, 1.0]];
    let cols = [[1.0, 0.0, 0.0, 1.0], [0.95, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]];
    let glb = build_glb(GlbPrim {
        positions: &pos,
        uvs: Some(&uvs),
        colors: &cols,
        indices: &[0, 1, 2],
        material: None,
        base_png: None,
    });
    let (asset, report) = load_report("half_red", &glb, 1.0);
    assert_eq!(asset.textures.len(), 1, "{report:?}");
    let x = 250usize;
    let y = 128usize;
    let off = (y * MESH_TEX_SIZE as usize + x) * 4;
    let px = &asset.textures[0][off..off + 4];
    assert!(px[0] >= 245 && px[1] == 0 && px[2] == 0 && px[3] == 255, "texel at (250,128) = {px:?}, expected red");
}

#[test]
fn cut_out_alpha_follows_the_vertex_alpha() {
    let colors = [
        [1.0, 1.0, 1.0, 0.0], // (u=0, v=0): transparent
        [1.0, 1.0, 1.0, 1.0], // (u=1, v=0): opaque
        [1.0, 1.0, 1.0, 1.0], // (u=1, v=1): opaque
        [1.0, 1.0, 1.0, 1.0], // (u=0, v=1): opaque
    ];
    let glb = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&quad_uvs()),
        colors: &colors,
        indices: &quad_indices(),
        material: Some(json!({
            "name": "mask_alpha",
            "alphaMode": "MASK",
            "alphaCutoff": 0.5,
            "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0] }
        })),
        base_png: None,
    });
    let (asset, report) = load_report("mask_quad", &glb, 1.0);
    assert_eq!(asset.textures.len(), 1, "{report:?}");
    // First triangle in rest_bvh has vertices 0 (0,0), 1 (1,0), 2 (1,1); check alpha near (0,0) vs near (1,1).
    let tri = asset
        .rest_bvh
        .tris
        .iter()
        .find(|t| (t.uv01[0] == 0.0 && t.uv01[1] == 0.0) && (t.uv01[2] == 1.0 && t.uv01[3] == 0.0))
        .expect("triangle covering (0,0)-(1,0)-(1,1)");
    // Barycentrics (u, v) = weights of vertex 1 and vertex 2.
    let near_transparent = tri_alpha_layers(tri, &asset.textures, &asset.large_textures, 0.05, 0.05);
    let near_opaque = tri_alpha_layers(tri, &asset.textures, &asset.large_textures, 0.05, 0.90);
    assert!(near_transparent < 0.5, "expected alpha < 0.5 near transparent corner, got {near_transparent}");
    assert!(near_opaque > 0.5, "expected alpha > 0.5 near opaque corner, got {near_opaque}");
}

#[test]
fn baked_meshes_round_trip() {
    let glb = build_glb(GlbPrim {
        positions: &quad_positions(),
        uvs: Some(&quad_uvs()),
        colors: &red_blue_quad_colors(),
        indices: &quad_indices(),
        material: None,
        base_png: None,
    });
    let (first, rep1) = load_report("quad_rt", &glb, 1.0);
    assert_eq!(first.textures.len(), 1);
    assert!(rep1.kept.iter().any(|l| l.contains("vertex colours baked")));

    let exported = export_glb(&first);
    let (second, rep2) = load_report("quad_rt", &exported, 1.0);
    assert!(rep2.is_empty(), "re-import of baked export must not bake or report: {rep2:?}");
    assert_eq!(second.textures, first.textures, "texture layers must match exactly");
    assert_eq!(second.large_textures, first.large_textures);
    assert_eq!(second.posed_triangles(0, 0.0), first.posed_triangles(0, 0.0), "posed triangles must match exactly");
}

#[test]
#[ignore]
fn bench_200k_tris_1024_bake() {
    // 400 x 250 grid = 100,000 quads = 200,000 triangles, non-overlapping UVs in 0..1, 1024 base PNG.
    let (nx, ny) = (400usize, 250usize);
    let vcount = (nx + 1) * (ny + 1);
    let mut positions = Vec::with_capacity(vcount);
    let mut uvs = Vec::with_capacity(vcount);
    let mut varying = Vec::with_capacity(vcount);
    let constant = vec![[0.8f32, 0.6, 0.4, 1.0]; vcount];
    for y in 0..=ny {
        let fy = y as f32 / ny as f32;
        for x in 0..=nx {
            let fx = x as f32 / nx as f32;
            positions.push([fx, fy, 0.0]);
            uvs.push([fx, fy]);
            varying.push([fx, fy, 1.0 - fx, 1.0]);
        }
    }
    let mut indices = Vec::with_capacity(nx * ny * 6);
    for y in 0..ny {
        for x in 0..nx {
            let a = (y * (nx + 1) + x) as u32;
            let b = a + 1;
            let c = a + (nx + 1) as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    assert_eq!(indices.len() / 3, 200_000);
    let base_png = solid_png(1024, [200, 200, 200, 255]);
    let glb_const = build_glb(GlbPrim {
        positions: &positions,
        uvs: Some(&uvs),
        colors: &constant,
        indices: &indices,
        material: None,
        base_png: Some(&base_png),
    });
    let glb_vary = build_glb(GlbPrim {
        positions: &positions,
        uvs: Some(&uvs),
        colors: &varying,
        indices: &indices,
        material: None,
        base_png: Some(&base_png),
    });
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let _ = ImportLimits::default();

    let mut base_times = Vec::new();
    let mut head_times = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let m = load_gltf_bytes_with_options("bench_const", &glb_const, &opts).unwrap();
        base_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(m.large_textures.len(), 1);

        let t1 = Instant::now();
        let m = load_gltf_bytes_with_options("bench_vary", &glb_vary, &opts).unwrap();
        head_times.push(t1.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(m.large_textures.len(), 2);
    }
    base_times.sort_by(f64::total_cmp);
    head_times.sort_by(f64::total_cmp);
    println!(
        "200k-tri 1024 import (median of 5): base(no-bake)={:.2} ms, head(with-bake)={:.2} ms (delta={:+.2} ms)",
        base_times[2],
        head_times[2],
        head_times[2] - base_times[2]
    );
}
