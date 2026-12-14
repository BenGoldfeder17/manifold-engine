//! CPU tests for the realism kit `trees` and `cover` groups (R29a).

use manifold_assets::math::{dot3, srgb_to_linear, sub3};
use manifold_assets::realism_kit::trees::{
    TreeParams, bark_maps, grow_tree, leaf_atlas, proxy_scene, tree_bounds, tree_triangle_count,
};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into, group_rng};
use manifold_assets::{MeshImportOptions, load_gltf_bytes_with_options};
use std::collections::BTreeMap;

fn pos_key(p: [f32; 3]) -> [u32; 3] {
    let norm = |v: f32| if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() };
    [norm(p[0]), norm(p[1]), norm(p[2])]
}

fn glb_json(bytes: &[u8]) -> serde_json::Value {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + json_len]).expect("parse GLB JSON")
}

#[test]
fn trees_stay_under_six_cells() {
    let mut rng = group_rng(1, KitGroup::Trees);
    for idx in 0..16u32 {
        let params = TreeParams::variant(KitProfile::Full, idx, &mut rng);
        assert!(params.height_m >= 7.0 && params.height_m <= 11.5);
        let tree = grow_tree(&params);

        let tris = tree_triangle_count(&tree);
        assert!((6_000..=25_000).contains(&tris), "{} tris {tris} out of [6000, 25000]", params.name);

        let (lo, hi) = tree_bounds(&tree);
        let max_z = hi[2];
        let min_z = lo[2];
        assert!(
            (max_z - params.height_m).abs() < 1.0e-3,
            "{} max_z {max_z} != height_m {}",
            params.name,
            params.height_m
        );
        assert!(max_z <= 12.0, "{} exceeds 6 cells (12 m): {max_z}", params.name);
        assert!(min_z >= -0.3, "{} min_z {min_z} < -0.3 m", params.name);
    }
}

#[test]
fn cards_hang_on_outer_branches() {
    let mut rng = group_rng(2, KitGroup::Trees);
    for idx in 0..4u32 {
        let params = TreeParams::variant(KitProfile::Full, idx, &mut rng);
        let tree = grow_tree(&params);
        let max_depth = tree.branches.iter().map(|b| b.depth).max().unwrap_or(0);
        assert!(!tree.cards.is_empty());

        for card in &tree.cards {
            let b = &tree.branches[card.branch];
            assert!(
                b.depth == max_depth || b.depth + 1 == max_depth,
                "card on inner branch depth {} (max {max_depth})",
                b.depth
            );
            let mut min_dist = f32::INFINITY;
            for seg in b.points.windows(2) {
                let ab = sub3(seg[1], seg[0]);
                let ap = sub3(card.anchor, seg[0]);
                let denom = dot3(ab, ab).max(1.0e-12);
                let t = (dot3(ap, ab) / denom).clamp(0.0, 1.0);
                let closest = [seg[0][0] + ab[0] * t, seg[0][1] + ab[1] * t, seg[0][2] + ab[2] * t];
                let d = dot3(sub3(card.anchor, closest), sub3(card.anchor, closest)).sqrt();
                min_dist = min_dist.min(d);
            }
            assert!(min_dist <= 0.02, "card anchor {min_dist:.4} m from branch centreline (> 2 cm)");
        }
    }
}

#[test]
fn tree_files_import_with_cutout_leaves() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");

    let tree_entries: Vec<_> = manifest.meshes.iter().filter(|m| m.tags.contains(&"alpha_cut".to_string())).collect();
    assert_eq!(tree_entries.len(), 2);

    let import_opts = MeshImportOptions::real_scale().keep_origin();
    for entry in tree_entries {
        let bytes = sink.files.get(&entry.file).expect("tree glb");
        gltf::Gltf::from_slice(bytes).expect("valid glTF");
        let json = glb_json(bytes);
        assert_eq!(json["materials"][1]["doubleSided"], serde_json::json!(true));
        assert_eq!(json["materials"][1]["alphaMode"], serde_json::json!("MASK"));

        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts).expect("import tree");
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles);

        let mut saw_bark = false;
        let mut saw_leaves = false;
        for part in &asset.parts {
            assert!(!part.tris.is_empty());
            if part.tris[0].alpha_cutoff > 0.0 {
                saw_leaves = true;
                for tri in &part.tris {
                    assert!((tri.alpha_cutoff - 0.5).abs() < 1.0e-6);
                    assert_ne!(tri.tex_layer, manifold_assets::NO_MESH_TEX);
                }
            } else {
                saw_bark = true;
                for tri in &part.tris {
                    assert_eq!(tri.alpha_cutoff, 0.0);
                }
            }
        }
        assert!(saw_bark && saw_leaves, "{} must have both bark and leaf parts", entry.name);
    }
}

#[test]
fn leaf_atlas_is_binary_with_bled_colour() {
    let px = 256u32;
    let atlas = leaf_atlas(px, 123);
    assert_eq!(atlas.len(), (px * px * 4) as usize);

    for pix in atlas.as_chunks::<4>().0 {
        assert!(pix[3] == 0 || pix[3] == 255, "non-binary alpha {}", pix[3]);
    }

    let sp = (px / 4) as usize;
    let w = px as usize;
    for sy in 0..4usize {
        for sx in 0..4usize {
            let mut opaque = 0usize;
            for ly in 0..sp {
                for lx in 0..sp {
                    let idx = (sy * sp + ly) * w + sx * sp + lx;
                    if atlas[idx * 4 + 3] == 255 {
                        opaque += 1;
                    }
                }
            }
            let frac = opaque as f64 / (sp * sp) as f64;
            assert!((0.15..=0.6).contains(&frac), "sprite ({sx},{sy}) opaque fraction {frac:.3} out of [0.15, 0.6]");
        }
    }

    let mut op_sum = [0.0f64; 3];
    let mut op_n = 0usize;
    let mut border_sum = [0.0f64; 3];
    let mut border_n = 0usize;

    for y in 0..w {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let lin = [
                f64::from(srgb_to_linear(atlas[o] as f32 / 255.0)),
                f64::from(srgb_to_linear(atlas[o + 1] as f32 / 255.0)),
                f64::from(srgb_to_linear(atlas[o + 2] as f32 / 255.0)),
            ];
            if atlas[o + 3] == 255 {
                for c in 0..3 {
                    op_sum[c] += lin[c];
                }
                op_n += 1;
            } else {
                let mut adj = false;
                for ny in y.saturating_sub(1)..=(y + 1).min(w - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        if atlas[(ny * w + nx) * 4 + 3] == 255 {
                            adj = true;
                        }
                    }
                }
                if adj {
                    for c in 0..3 {
                        border_sum[c] += lin[c];
                    }
                    border_n += 1;
                }
            }
        }
    }
    assert!(op_n > 100 && border_n > 100);
    for c in 0..3 {
        let op_m = op_sum[c] / op_n as f64;
        let bd_m = border_sum[c] / border_n as f64;
        let rel = (bd_m - op_m).abs() / op_m.max(1e-6);
        assert!(rel <= 0.25, "channel {c} border bled mean {bd_m:.4} vs opaque {op_m:.4} (rel {rel:.3} > 0.25)");
    }
}

#[test]
fn proxy_is_closed_opaque_and_covers_the_crown() {
    let mut rng = group_rng(1, KitGroup::Trees);
    let params = TreeParams::variant(KitProfile::Full, 0, &mut rng);
    let tree = grow_tree(&params);
    let proxy = proxy_scene(&tree).expect("proxy_scene");
    let prim = &proxy.meshes[0].primitives[0];

    // Edge-manifold check by position bits.
    let mut edges: BTreeMap<([u32; 3], [u32; 3]), u32> = BTreeMap::new();
    for tri in prim.indices.as_chunks::<3>().0 {
        let k = [
            pos_key(prim.positions[tri[0] as usize]),
            pos_key(prim.positions[tri[1] as usize]),
            pos_key(prim.positions[tri[2] as usize]),
        ];
        for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
            let e = if a <= b { (a, b) } else { (b, a) };
            *edges.entry(e).or_insert(0) += 1;
        }
    }
    assert!(edges.values().all(|&c| c == 2), "proxy is not edge-manifold");

    // Crown coverage: >= 70% of card anchors inside crown ellipsoid scaled by 1.25.
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for card in &tree.cards {
        for k in 0..3 {
            lo[k] = lo[k].min(card.anchor[k]);
            hi[k] = hi[k].max(card.anchor[k]);
        }
    }
    let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let semi = [
        (0.4 * (hi[0] - lo[0])).max(0.25) * 1.25,
        (0.4 * (hi[1] - lo[1])).max(0.25) * 1.25,
        (0.4 * (hi[2] - lo[2])).max(0.25) * 1.25,
    ];
    let inside = tree
        .cards
        .iter()
        .filter(|c| {
            let dx = (c.anchor[0] - centre[0]) / semi[0];
            let dy = (c.anchor[1] - centre[1]) / semi[1];
            let dz = (c.anchor[2] - centre[2]) / semi[2];
            dx * dx + dy * dy + dz * dz <= 1.0
        })
        .count();
    let cov = inside as f64 / tree.cards.len() as f64;
    assert!(cov >= 0.70, "proxy crown covers only {:.1}% of card anchors (< 70%)", cov * 100.0);

    // Quick files: material has no alphaMode, manifest import matches tree, imported AABB inside tree.
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate quick trees");
    let import_opts = MeshImportOptions::real_scale().keep_origin();

    for i in 0..2u32 {
        let t_name = format!("kit_tree_{i:02}");
        let p_name = format!("{t_name}_proxy");
        let te = manifest.mesh(&t_name).expect("tree entry");
        let pe = manifest.mesh(&p_name).expect("proxy entry");
        assert_eq!(pe.import, te.import);
        assert!(pe.import.real_scale && pe.import.keep_origin);

        let pbytes = sink.files.get(&pe.file).expect("proxy glb");
        let json = glb_json(pbytes);
        assert!(json["materials"][0].get("alphaMode").is_none(), "proxy must have no alphaMode");

        let tbytes = sink.files.get(&te.file).expect("tree glb");
        let ta = load_gltf_bytes_with_options(&t_name, tbytes, &import_opts).expect("import tree");
        let pa = load_gltf_bytes_with_options(&p_name, pbytes, &import_opts).expect("import proxy");
        for k in 0..3 {
            assert!(
                pa.rest_bvh.aabb_min[k] >= ta.rest_bvh.aabb_min[k] - 1.0e-3,
                "{p_name} min[{k}] {} < tree min {}",
                pa.rest_bvh.aabb_min[k],
                ta.rest_bvh.aabb_min[k]
            );
            assert!(
                pa.rest_bvh.aabb_max[k] <= ta.rest_bvh.aabb_max[k] + 1.0e-3,
                "{p_name} max[{k}] {} > tree max {}",
                pa.rest_bvh.aabb_max[k],
                ta.rest_bvh.aabb_max[k]
            );
        }
    }
}

#[test]
fn bark_maps_tile() {
    let n = 128usize;
    let (albedo, normal) = bark_maps(n as u32, 77);
    for (label, rgba) in [("bark albedo", &albedo), ("bark normal", &normal)] {
        let mut seam_x = 0.0f64;
        let mut int_x = 0.0f64;
        for y in 0..n {
            let row = y * n;
            for c in 0..3 {
                seam_x += (f64::from(rgba[(row + n - 1) * 4 + c]) - f64::from(rgba[row * 4 + c])).abs();
            }
            for x in 0..(n - 1) {
                for c in 0..3 {
                    int_x += (f64::from(rgba[(row + x) * 4 + c]) - f64::from(rgba[(row + x + 1) * 4 + c])).abs();
                }
            }
        }
        let mx = seam_x / (n * 3) as f64;
        let ix = int_x / (n * (n - 1) * 3) as f64;
        assert!(mx <= 2.0 * ix + 1.0, "{label} horiz seam {mx:.3} > 2*{ix:.3}+1");

        let mut seam_y = 0.0f64;
        let mut int_y = 0.0f64;
        for x in 0..n {
            for c in 0..3 {
                seam_y += (f64::from(rgba[((n - 1) * n + x) * 4 + c]) - f64::from(rgba[x * 4 + c])).abs();
            }
            for y in 0..(n - 1) {
                for c in 0..3 {
                    int_y += (f64::from(rgba[(y * n + x) * 4 + c]) - f64::from(rgba[((y + 1) * n + x) * 4 + c])).abs();
                }
            }
        }
        let my = seam_y / (n * 3) as f64;
        let iy = int_y / (n * (n - 1) * 3) as f64;
        assert!(my <= 2.0 * iy + 1.0, "{label} vert seam {my:.3} > 2*{iy:.3}+1");
    }
}

#[test]
fn cover_sits_on_the_ground() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Cover] };
    let manifest = generate_into(&opts, &mut sink).expect("generate cover");
    assert_eq!(manifest.meshes.len(), 4);

    let import_opts = MeshImportOptions::real_scale().keep_origin();
    for entry in &manifest.meshes {
        let bytes = sink.files.get(&entry.file).expect("cover glb");
        gltf::Gltf::from_slice(bytes).expect("valid glTF");
        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts).expect("import cover");
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles);

        if entry.name.starts_with("kit_grass_") {
            assert!(
                (0.15..=0.40).contains(&entry.bounds_max_m[2]),
                "{} max z {} out of [0.15, 0.40]",
                entry.name,
                entry.bounds_max_m[2]
            );
            assert!(entry.bounds_min_m[2] >= -0.02, "{} min z {} < -0.02", entry.name, entry.bounds_min_m[2]);
        } else {
            assert!(entry.bounds_max_m[2] <= 0.06, "{} max z {} > 0.06", entry.name, entry.bounds_max_m[2]);
            assert!(entry.bounds_min_m[2] >= -0.03, "{} min z {} < -0.03", entry.name, entry.bounds_min_m[2]);
        }
    }
}

#[test]
fn vegetation_is_deterministic_and_seeded() {
    let opts = |seed| KitOptions { seed, profile: KitProfile::Quick, groups: vec![KitGroup::Trees, KitGroup::Cover] };
    let mut s1a = MemorySink::default();
    let m1 = generate_into(&opts(10), &mut s1a).expect("seed 10a");
    let mut s1b = MemorySink::default();
    let _ = generate_into(&opts(10), &mut s1b).expect("seed 10b");
    assert_eq!(s1a.files, s1b.files);

    let mut s2 = MemorySink::default();
    let _ = generate_into(&opts(11), &mut s2).expect("seed 11");
    for entry in &m1.meshes {
        assert_ne!(s1a.files.get(&entry.file), s2.files.get(&entry.file), "seed 11 should change {}", entry.file);
    }
}
