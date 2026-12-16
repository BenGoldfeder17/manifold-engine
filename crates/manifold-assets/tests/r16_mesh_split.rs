//! R16 tests: automatic splitting of oversized meshes (above `MAX_MESH_TRIS` or the 32-step copy
//! extent limit) by node then median along the longest axis, authored origin & zero vertex moves,
//! `split = false` errors, `ImportReport::split`, `AssetRegistry::mesh_group`, transparent frame
//! builder expansion, shared textures/materials, skinning + tangents preservation, determinism,
//! and a real >524,288-triangle mesh.

use manifold_assets::bvh::{MAX_MESH_TRIS, RayMask, cpu_ray_mesh_in_cell};
use manifold_assets::gltf_mesh::{MeshVertex, StaticTri};
use manifold_assets::math::{dot3, oct_decode_snorm16, quat_from_axis_angle};
use manifold_assets::realism_kit::geom::MeshBuilder;
use manifold_assets::realism_kit::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitScene, write_glb};
use manifold_assets::starter::{MeshManifestEntry, MeshPlacement};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, ImportLimits, Interpolation,
    MAX_SPLIT_EXTENT_CELLS, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, MeshPart, MeshSkin, NO_MESH_TEX,
    PartSkin, PartSurface, Skin, SplitLimits, TANGENT_PRESENT_BIT, generate_part_tangents,
    import_mesh_file_with_report, load_gltf_bytes_split_with_limits, load_gltf_bytes_split_with_report,
    load_gltf_bytes_with_options, split_mesh_asset, unpack_tri_tangents,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};
use std::collections::BTreeMap;
use std::f32::consts::FRAC_PI_2;

fn make_single_mesh_glb(name: &str, mb: MeshBuilder, with_texture: bool) -> Vec<u8> {
    let mut mat = KitMaterial::new(&format!("{name}_mat"));
    mat.base_color_factor = [0.6, 0.7, 0.8, 1.0];
    let mut images = Vec::new();
    if with_texture {
        mat.base_color_texture = Some(0);
        mat.normal_texture = Some(1);
        images.push(KitImage { name: "alb".into(), width: 16, height: 16, rgba: vec![200u8; 16 * 16 * 4] });
        let mut nrm = Vec::with_capacity(16 * 16 * 4);
        for _ in 0..(16 * 16) {
            nrm.extend_from_slice(&[128, 128, 255, 255]);
        }
        images.push(KitImage { name: "nrm".into(), width: 16, height: 16, rgba: nrm });
    }
    let mut scene = KitScene::new(name);
    let mut root = KitNode::new(name);
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: name.into(), primitives: vec![mb.finish(0)] });
    scene.materials.push(mat);
    scene.images = images;
    write_glb(&scene).expect("write_glb")
}

/// Multiset of sorted triangle vertex-position triples (quantised to raw IEEE bits after `-0.0`
/// canonicalisation) for exact "zero moved vertices" equality.
fn triangle_vertex_multiset(meshes: &[MeshAsset]) -> BTreeMap<[[u32; 3]; 3], usize> {
    let canon = |p: [f32; 3]| -> [u32; 3] {
        [
            if p[0] == 0.0 { 0.0_f32.to_bits() } else { p[0].to_bits() },
            if p[1] == 0.0 { 0.0_f32.to_bits() } else { p[1].to_bits() },
            if p[2] == 0.0 { 0.0_f32.to_bits() } else { p[2].to_bits() },
        ]
    };
    let mut map = BTreeMap::new();
    for m in meshes {
        for tri in &m.rest_bvh.tris {
            let p0 = tri.v0;
            let p1 = [tri.v0[0] + tri.e1[0], tri.v0[1] + tri.e1[1], tri.v0[2] + tri.e1[2]];
            let p2 = [tri.v0[0] + tri.e2[0], tri.v0[1] + tri.e2[1], tri.v0[2] + tri.e2[2]];
            let mut key = [canon(p0), canon(p1), canon(p2)];
            key.sort_unstable();
            *map.entry(key).or_insert(0) += 1;
        }
    }
    map
}

fn chunk_max_extent(m: &MeshAsset) -> f32 {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in &m.rest_bvh.tris {
        let (tlo, thi) = t.aabb();
        for k in 0..3 {
            lo[k] = lo[k].min(tlo[k]);
            hi[k] = hi[k].max(thi[k]);
        }
    }
    (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2])
}

#[test]
fn split_by_node_then_median_preserves_every_vertex_without_moves() {
    // 1. Multi-node glTF (2 separate nodes of 128 tris each = 256 tris total), limit = 150 tris:
    //    must cut cleanly by node into 2 chunks (`nodes__0`, `nodes__1`).
    let mut mb_a = MeshBuilder::new();
    mb_a.add_uv_sphere([-1.0, 0.0, 0.5], 0.4, 8, 9); // 8 * (2 + 2*7) = 128 tris
    let mut mb_b = MeshBuilder::new();
    mb_b.add_uv_sphere([1.0, 0.0, 0.5], 0.4, 8, 9);

    let mut scene = KitScene::new("two_nodes");
    let mut n0 = KitNode::new("left");
    n0.mesh = Some(0);
    let mut n1 = KitNode::new("right");
    n1.mesh = Some(1);
    scene.nodes.push(n0);
    scene.nodes.push(n1);
    scene.roots.extend_from_slice(&[0, 1]);
    scene.meshes.push(KitMesh { name: "m0".into(), primitives: vec![mb_a.finish(0)] });
    scene.meshes.push(KitMesh { name: "m1".into(), primitives: vec![mb_b.finish(0)] });
    scene.materials.push(KitMaterial::new("mat0"));
    let multi_glb = write_glb(&scene).expect("write multi_glb");

    let opts = MeshImportOptions::real_scale().keep_origin();
    let limits = SplitLimits { max_tris_per_part: 150, max_extent_cells: MAX_SPLIT_EXTENT_CELLS };
    let whole = load_gltf_bytes_with_options("two_nodes", &multi_glb, &opts).unwrap();
    let (chunks, report) =
        load_gltf_bytes_split_with_limits("two_nodes", &multi_glb, &opts, &ImportLimits::default(), limits).unwrap();

    assert_eq!(chunks.len(), 2, "expected 2 node chunks, got {}", chunks.len());
    assert_eq!(chunks[0].id, "two_nodes__0");
    assert_eq!(chunks[1].id, "two_nodes__1");
    assert_eq!(chunks[0].rest_bvh.tris.len(), 128);
    assert_eq!(chunks[1].rest_bvh.tris.len(), 128);
    assert_eq!(report.split.len(), 1);
    assert!(
        report.split[0].contains("two_nodes") && report.split[0].contains("2 chunks"),
        "unexpected split report: {:?}",
        report.split
    );
    assert_eq!(
        triangle_vertex_multiset(&[whole]),
        triangle_vertex_multiset(&chunks),
        "node split must not move any vertex"
    );

    // 2. Single-part mesh (2,000 tris) with limit = 600 tris: recursive median split along
    //    longest axis -> 4 chunks <= 600 tris, tested for BOTH Authored and Grounded origins.
    let mut sphere = MeshBuilder::new();
    sphere.add_uv_sphere([3.0, -2.0, 1.5], 1.0, 32, 32); // 32 * (2 + 2*30) = 1984 tris
    let sphere_glb = make_single_mesh_glb("big_part", sphere, false);
    let sp_limits = SplitLimits { max_tris_per_part: 600, max_extent_cells: MAX_SPLIT_EXTENT_CELLS };

    for opts in [
        MeshImportOptions::real_scale().keep_origin(),
        MeshImportOptions::target_height(1.5),
    ] {
        let whole = load_gltf_bytes_with_options("big_part", &sphere_glb, &opts).unwrap();
        let (chunks, report) =
            load_gltf_bytes_split_with_limits("big_part", &sphere_glb, &opts, &ImportLimits::default(), sp_limits)
                .unwrap();
        assert_eq!(chunks.len(), 4, "opts={opts:?}: expected 4 chunks, got {}", chunks.len());
        for (k, c) in chunks.iter().enumerate() {
            assert_eq!(c.id, format!("big_part__{k}"));
            assert!(c.rest_bvh.tris.len() <= 600, "chunk {k} exceeded max_tris: {}", c.rest_bvh.tris.len());
        }
        assert_eq!(chunks.iter().map(|c| c.rest_bvh.tris.len()).sum::<usize>(), whole.rest_bvh.tris.len());
        assert_eq!(report.split.len(), 1);
        assert_eq!(
            triangle_vertex_multiset(&[whole]),
            triangle_vertex_multiset(&chunks),
            "median split must preserve every vertex identically for opts={opts:?}"
        );
    }
}

#[test]
fn extent_exceeding_copy_limit_splits_along_longest_axis() {
    // A 140 m (70-cell) bridge made of 70 consecutive 2 m x 2 m floor quads (140 tris total):
    // far below MAX_MESH_TRIS, but exceeds MAX_SPLIT_EXTENT_CELLS (30 cells).
    let mut bridge = MeshBuilder::new();
    for i in 0..70 {
        let x0 = (i as f32) * 2.0 - 70.0; // -70 m .. +70 m -> -35 .. +35 cells
        bridge.add_quad([x0, 1.0, 0.2], [2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0], [1.0, 1.0]);
    }
    let glb = make_single_mesh_glb("long_bridge", bridge, false);
    let opts = MeshImportOptions::real_scale().keep_origin();

    let whole = load_gltf_bytes_with_options("long_bridge", &glb, &opts).unwrap();
    let (chunks, report) = load_gltf_bytes_split_with_report("long_bridge", &glb, &opts).unwrap();

    assert!(chunks.len() >= 4, "expected >= 4 chunks for 70-cell bridge, got {}", chunks.len());
    for (k, c) in chunks.iter().enumerate() {
        assert_eq!(c.id, format!("long_bridge__{k}"));
        let ext = chunk_max_extent(c);
        assert!(ext <= MAX_SPLIT_EXTENT_CELLS + 1.0e-3, "chunk {k} extent {ext:.2} > {MAX_SPLIT_EXTENT_CELLS}");
    }
    assert_eq!(report.split.len(), 1);
    assert!(report.split[0].contains("long_bridge"), "{:?}", report.split);
    assert_eq!(triangle_vertex_multiset(&[whole]), triangle_vertex_multiset(&chunks));

    // `split = false` must return an explicit Err naming the extent limit.
    let err = load_gltf_bytes_split_with_report("long_bridge", &glb, &opts.with_split(false)).unwrap_err();
    assert!(
        err.contains("30.0") && err.contains("70.00"),
        "expected error naming 30.0-cell limit and 70.00 span, got: {err}"
    );
}

#[test]
fn split_false_returns_explicit_error_and_manifest_key_round_trips() {
    let mut sp = MeshBuilder::new();
    sp.add_uv_sphere([0.0, 0.0, 0.5], 0.5, 16, 16); // 480 tris
    let glb = make_single_mesh_glb("capped", sp, false);

    let limits = SplitLimits { max_tris_per_part: 200, max_extent_cells: MAX_SPLIT_EXTENT_CELLS };
    let opts_no_split = MeshImportOptions::real_scale().keep_origin().with_split(false);
    let err = load_gltf_bytes_split_with_limits("capped", &glb, &opts_no_split, &ImportLimits::default(), limits)
        .unwrap_err();
    assert!(
        err.contains("480") && err.contains("200"),
        "split=false error must name actual count (480) and limit (200), got: {err}"
    );

    // Manifest `split` key defaults to `true` when omitted and round-trips `false`.
    let default_entry: MeshManifestEntry = toml::from_str("id = \"m\"\n").unwrap();
    assert!(default_entry.split);
    assert!(default_entry.import_options(1.0).split);
    let ser_default = toml::to_string(&default_entry).unwrap();
    assert!(!ser_default.contains("split"), "default split=true should be omitted: {ser_default}");

    let false_entry: MeshManifestEntry = toml::from_str("id = \"m\"\nsplit = false\n").unwrap();
    assert!(!false_entry.split);
    assert!(!false_entry.import_options(1.0).split);
    let ser_false = toml::to_string(&false_entry).unwrap();
    assert!(ser_false.contains("split = false"), "split=false must serialize: {ser_false}");
}

#[test]
fn frame_builder_expands_mesh_group_transparently_and_shares_textures() {
    // 140 m (70-cell) textured bridge -> splits into >= 4 chunks sharing 2 textures & 1 material.
    let mut bridge = MeshBuilder::new();
    for i in 0..70 {
        let x0 = (i as f32) * 2.0 - 70.0;
        bridge.add_quad([x0, 0.4, 0.4], [2.0, 0.0, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0], [1.0, 1.0]);
    }
    let glb = make_single_mesh_glb("tex_bridge", bridge, true);

    let mut reg = AssetRegistry::empty();
    let opts = MeshImportOptions::real_scale().keep_origin();
    let (ids, report) = reg.import_gltf_bytes("tex_bridge", &glb, &opts, false).expect("import split group");

    assert!(ids.len() >= 4, "expected >= 4 chunks, got {ids:?}");
    assert_eq!(reg.mesh_group("tex_bridge"), ids.as_slice());
    assert_eq!(report.split.len(), 1);
    // Textures and material table entries must be deduplicated across split chunks (not N copies!).
    assert_eq!(reg.mesh_textures.len(), 2, "split chunks must share the 2 texture layers");
    assert_eq!(reg.mesh_materials.len(), 2, "split chunks must share the 1 material table entry (+ slot 0)");

    // Build a long corridor world and place the group with a single placement.
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(11, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta::default());

    let p_group = MeshPlacement {
        mesh_id: "tex_bridge",
        pose: Pose::new(room.at(5, 1), 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        casts_shadow: false,
        ray_mask: RayMask::NO_SHADOW,
        ..Default::default()
    };
    let frame_group = reg.build_gpu_frame(&world, std::slice::from_ref(&p_group));

    // Compare against placing every chunk explicitly: must be bit-identical!
    let explicit: Vec<MeshPlacement<'_>> =
        ids.iter().map(|cid| MeshPlacement { mesh_id: cid.as_str(), ..p_group.clone() }).collect();
    let frame_explicit = reg.build_gpu_frame(&world, &explicit);

    assert_eq!(frame_group.instances, frame_explicit.instances);
    assert!(!frame_group.instances.is_empty());

    // Ray straight down at the pivot cell hits the bridge at z = 0.2 cells (0.4 m * 0.5).
    let hit = cpu_ray_mesh_in_cell(&frame_group, room.at(5, 1), [0.5, 0.5, 1.5], [0.0, 0.0, -1.0], 5.0)
        .expect("bridge hit in pivot cell");
    assert!((hit.t - 1.3).abs() < 1.0e-3, "unexpected hit distance {}", hit.t);
}

#[test]
fn split_preserves_packed_tangents_and_skinning() {
    // 6-quad skinned strip with normals, UVs, tangents, and 1 rotating bone; split with limit = 4 tris.
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for i in 0..6u32 {
        let x0 = i as f32;
        let x1 = x0 + 1.0;
        let base = verts.len() as u32;
        verts.extend_from_slice(&[
            MeshVertex { pos: [x0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0], color: [1.0; 4] },
            MeshVertex { pos: [x1, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], color: [1.0; 4] },
            MeshVertex { pos: [x1, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], color: [1.0; 4] },
            MeshVertex { pos: [x0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], color: [1.0; 4] },
        ]);
        tris.push(StaticTri {
            indices: [base, base + 1, base + 2],
            tex_layer: NO_MESH_TEX,
            rgba: 0xFFFF_FFFF,
            rough_emit: 0,
            metallic: 0.0,
            alpha_cutoff: 0.0,
        });
        tris.push(StaticTri {
            indices: [base, base + 2, base + 3],
            tex_layer: NO_MESH_TEX,
            rgba: 0xFFFF_FFFF,
            rough_emit: 0,
            metallic: 0.0,
            alpha_cutoff: 0.0,
        });
    }
    let mut part = MeshPart {
        node_idx: 0,
        vertices: verts,
        tris,
        surface: PartSurface { material: 1, tangents: Vec::new(), uvs_missing: false },
    };
    part.surface.tangents = generate_part_tangents(&part);

    let q_ident = [0.0, 0.0, 0.0, 1.0];
    let q_rot90_y = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2);
    let anim = AnimationClip::named(
        "bend",
        1.0,
        vec![AnimChannel {
            node_idx: 1,
            times: vec![0.0, 1.0],
            values: ChannelValues::Rotation(vec![q_ident, q_rot90_y]),
            interpolation: Interpolation::Linear,
        }],
    );
    let skin = MeshSkin {
        skins: vec![Skin {
            name: "s0".into(),
            joints: vec![1],
            inverse_bind: vec![manifold_assets::math::MAT4_IDENTITY],
        }],
        parts: vec![Some(PartSkin {
            skin: 0,
            joints: vec![[0, 0, 0, 0]; part.vertices.len()],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; part.vertices.len()],
        })],
        notes: Vec::new(),
    };
    let asset = MeshAsset::finish_full_with_options(
        "skinned_strip",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        vec![
            MeshNode::from_trs("mesh", None, [0.0; 3], q_ident, [1.0; 3]),
            MeshNode::from_trs("bone", None, [0.0; 3], q_ident, [1.0; 3]),
        ],
        vec![part],
        vec![anim],
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![MeshMaterial { name: "m".into(), ..MeshMaterial::default() }])
    .with_skin(skin)
    .unwrap();

    let whole_posed = asset.posed_triangles(0, 0.5);
    let chunks = split_mesh_asset(asset, SplitLimits { max_tris_per_part: 4, max_extent_cells: 30.0 });
    assert_eq!(chunks.len(), 4);

    let mut total_posed = 0usize;
    for chunk in &chunks {
        assert!(chunk.is_skinned());
        assert_eq!(chunk.skin.as_ref().unwrap().parts.len(), chunk.parts.len());
        let posed = chunk.posed_triangles(0, 0.5);
        total_posed += posed.len();
        for tri in &posed {
            let bits = tri.uv2[3].to_bits();
            assert_ne!(bits & TANGENT_PRESENT_BIT, 0, "split skinned chunk lost packed tangent");
            let ns = [
                oct_decode_snorm16(tri.normals[0]),
                oct_decode_snorm16(tri.normals[1]),
                oct_decode_snorm16(tri.normals[2]),
            ];
            let (ts, sign) = unpack_tri_tangents(ns, bits).unwrap();
            assert_eq!(sign, 1.0);
            for c in 0..3 {
                assert!(dot3(ns[c], ts[c]).abs() < 1.0e-4);
            }
        }
    }
    assert_eq!(total_posed, whole_posed.len());
}

#[test]
fn splitting_is_deterministic_across_repeated_runs() {
    let mut sp = MeshBuilder::new();
    sp.add_uv_sphere([0.0, 0.0, 0.5], 0.5, 24, 24);
    let glb = make_single_mesh_glb("det_sphere", sp, false);
    let opts = MeshImportOptions::real_scale().keep_origin();
    let limits = SplitLimits { max_tris_per_part: 250, max_extent_cells: MAX_SPLIT_EXTENT_CELLS };

    let (a, rep_a) = load_gltf_bytes_split_with_limits("det", &glb, &opts, &ImportLimits::default(), limits).unwrap();
    let (b, rep_b) = load_gltf_bytes_split_with_limits("det", &glb, &opts, &ImportLimits::default(), limits).unwrap();

    assert_eq!(rep_a, rep_b);
    assert_eq!(a.len(), b.len());
    for (ca, cb) in a.iter().zip(&b) {
        assert_eq!(ca.id, cb.id);
        assert_eq!(ca.rest_bvh.tris, cb.rest_bvh.tris);
        assert_eq!(ca.rest_bvh.nodes, cb.rest_bvh.nodes);
    }
}

#[test]
fn real_oversized_mesh_above_max_mesh_tris_splits_cleanly() {
    // 768 x 384 UV sphere = 768 * (2 + 2 * 382) = 588,288 triangles > MAX_MESH_TRIS (524,288).
    let mut mb = MeshBuilder::new();
    mb.add_uv_sphere([0.0, 0.0, 1.0], 1.0, 768, 384);
    let expected_tris = mb.triangle_count();
    assert_eq!(expected_tris, 588_288);
    assert!(expected_tris > MAX_MESH_TRIS);

    let mut scene = KitScene::new("mega_sphere");
    let mut root = KitNode::new("mega_sphere");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: "mega_sphere".into(), primitives: vec![mb.finish_without_tangents(0)] });
    scene.materials.push(KitMaterial::new("m"));
    let glb = write_glb(&scene).expect("write mega_sphere glb");

    let opts = MeshImportOptions::real_scale().keep_origin();

    // split = false -> explicit error naming 588288 and 524288.
    let err = load_gltf_bytes_split_with_report("mega_sphere", &glb, &opts.with_split(false)).unwrap_err();
    assert!(
        err.contains("588288") && err.contains("524288"),
        "expected error naming 588288 tris and 524288 limit, got: {err}"
    );

    // split = true (default) -> 2 chunks <= MAX_MESH_TRIS, zero vertex moves, ImportReport.split set.
    let (chunks, report) = load_gltf_bytes_split_with_report("mega_sphere", &glb, &opts).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].id, "mega_sphere__0");
    assert_eq!(chunks[1].id, "mega_sphere__1");
    assert!(chunks[0].rest_bvh.tris.len() <= MAX_MESH_TRIS);
    assert!(chunks[1].rest_bvh.tris.len() <= MAX_MESH_TRIS);
    assert_eq!(chunks[0].rest_bvh.tris.len() + chunks[1].rest_bvh.tris.len(), expected_tris);
    assert_eq!(report.split.len(), 1);
    assert!(report.split[0].contains("mega_sphere") && report.split[0].contains("2 chunks"));
}

#[test]
fn disk_import_and_load_from_dir_round_trip_split_group() {
    let tmp = std::env::temp_dir().join(format!("manifold_r16_split_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut bridge = MeshBuilder::new();
    for i in 0..70 {
        let x0 = (i as f32) * 2.0 - 70.0;
        bridge.add_quad([x0, 0.4, 0.4], [2.0, 0.0, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0], [1.0, 1.0]);
    }
    let glb_path = tmp.join("source_bridge.glb");
    std::fs::write(&glb_path, make_single_mesh_glb("disk_bridge", bridge, false)).unwrap();

    let assets_dir = tmp.join("assets");
    let opts = MeshImportOptions::real_scale().keep_origin();
    let res = import_mesh_file_with_report(&glb_path, &assets_dir, "disk_bridge", &opts, false, false).unwrap();
    assert!(res.chunks.len() >= 4, "expected >= 4 disk chunks");
    assert_eq!(res.report.split.len(), 1);
    for (p, c) in &res.chunks {
        assert!(p.is_file(), "chunk glb missing: {}", p.display());
        assert!(c.id.starts_with("disk_bridge__"));
    }

    let reg = AssetRegistry::load_from_dir(&assets_dir);
    let expected_ids: Vec<String> = res.chunks.iter().map(|(_, c)| c.id.clone()).collect();
    assert_eq!(reg.mesh_group("disk_bridge"), expected_ids.as_slice());

    let _ = std::fs::remove_dir_all(&tmp);
}
