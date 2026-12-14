//! CPU tests for the realism kit `scale` and `variants` groups (R29b).

use manifold_assets::math::srgb_to_linear;
use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::realism_kit::layouts::{KitLayout, budget_spec, build_layout, density_spec, mesh_triangle_count};
use manifold_assets::realism_kit::maps::luminance_rec709;
use manifold_assets::realism_kit::rock::{RockParams, build_rock, rock_scene};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::{ImportLimits, MAX_MESH_TRIS, MeshImportOptions, load_gltf_bytes_with_options};
use manifold_core::Rng;
use std::collections::BTreeSet;
use std::time::Instant;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn large_rock_is_above_the_cap_and_within_import_limits() {
    let p = RockParams::rock_large(KitProfile::Full, 7);
    let tris = p.triangle_count();
    let verts = p.vertex_count();
    let limits = ImportLimits::default();
    assert_eq!(tris, 1_200_500);
    assert!(tris > MAX_MESH_TRIS as u64);
    assert!(3 * tris < limits.max_accessor_elements as u64);
    assert!(tris < limits.max_triangles as u64);
    assert_eq!(verts, 607_620);
}

#[test]
fn quick_scale_rocks_import() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Scale] };
    let manifest = generate_into(&opts, &mut sink).expect("generate scale");
    assert_eq!(manifest.meshes.len(), 4);

    let import_opts = MeshImportOptions::real_scale().keep_origin();
    for entry in &manifest.meshes {
        let bytes = sink.files.get(&entry.file).expect("rock glb");
        gltf::Gltf::from_slice(bytes).expect("valid glTF");
        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts).expect("import rock");
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles);
        if entry.name == "kit_rock_large" {
            assert!(entry.tags.contains(&"split_input".to_string()));
        }
    }
}

#[test]
#[ignore]
fn full_large_rock_imports_whole() {
    let t0 = Instant::now();
    let rock = build_rock(&RockParams::rock_large(KitProfile::Full, 7)).expect("build full large rock");
    let glb = write_glb(&rock_scene(&rock)).expect("write full large rock glb");
    let build_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let asset = load_gltf_bytes_with_options("kit_rock_large", &glb, &MeshImportOptions::real_scale().keep_origin())
        .expect("import full large rock");
    let import_s = t1.elapsed().as_secs_f64();
    assert_eq!(asset.rest_bvh.tris.len(), 1_200_500);
    println!(
        "full_large_rock_imports_whole: 1,200,500 tris, {:.2} MB, build {:.2} s, import {:.2} s",
        glb.len() as f64 / 1_048_576.0,
        build_s,
        import_s
    );
}

#[test]
fn layouts_have_the_requested_counts() {
    for (spec, seed) in [(budget_spec(), 101u64), (density_spec(), 202u64)] {
        let mut rng = Rng::new(seed);
        let layout = build_layout(&spec, KitProfile::Full, &mut rng).expect("build layout");

        let rocks: Vec<_> = layout.placements.iter().filter(|p| p.mesh.starts_with("kit_rock_")).collect();
        let trees: Vec<_> = layout.placements.iter().filter(|p| p.mesh.starts_with("kit_tree_")).collect();
        let cover: Vec<_> = layout
            .placements
            .iter()
            .filter(|p| p.mesh.starts_with("kit_grass_") || p.mesh.starts_with("kit_pebbles_"))
            .collect();

        assert_eq!(rocks.len(), spec.rocks.len());
        assert_eq!(trees.len(), spec.trees);
        assert_eq!(cover.len(), spec.cover);
        assert_eq!(layout.placements.len(), rocks.len() + trees.len() + cover.len());

        for p in &layout.placements {
            assert!(p.x_m >= 0.0 && p.x_m < layout.region_m[0]);
            assert!(p.y_m >= 0.0 && p.y_m < layout.region_m[1]);
            for r in &layout.clear_rects_m {
                assert!(
                    !(p.x_m >= r[0] && p.x_m < r[2] && p.y_m >= r[1] && p.y_m < r[3]),
                    "{} placement ({}, {}) inside clear rect {r:?}",
                    spec.name,
                    p.x_m,
                    p.y_m
                );
            }
        }

        let min_sq = spec.min_tree_spacing_m * spec.min_tree_spacing_m - 1.0e-9;
        for (i, a) in trees.iter().enumerate() {
            for b in trees.iter().skip(i + 1) {
                let d2 = (a.x_m - b.x_m).powi(2) + (a.y_m - b.y_m).powi(2);
                assert!(d2 >= min_sq, "{} trees closer than {}", spec.name, spec.min_tree_spacing_m);
            }
        }

        for c in &cover {
            for t in &trees {
                let d2 = (c.x_m - t.x_m).powi(2) + (c.y_m - t.y_m).powi(2);
                assert!(d2 >= 1.0 - 1.0e-9, "{} cover within 1.0 m of tree", spec.name);
            }
        }
    }
}

#[test]
fn density_layout_has_two_million_unique_triangles() {
    let opts = KitOptions { seed: 1, profile: KitProfile::Full, groups: vec![KitGroup::Scale] };
    let mut rng = Rng::new(77);
    let layout = build_layout(&density_spec(), KitProfile::Full, &mut rng).expect("density layout");

    let distinct = layout.distinct_meshes();
    let mut unique = 0u64;
    let mut counts = std::collections::BTreeMap::new();
    for m in &distinct {
        let tris = mesh_triangle_count(m, &opts).expect("mesh_triangle_count");
        counts.insert(m.clone(), tris);
        unique += tris;
    }
    let instanced: u64 = layout.placements.iter().map(|p| counts[&p.mesh]).sum();
    assert!(unique >= 2_000_000, "density unique_triangles {unique} < 2,000,000");
    assert!(instanced > unique, "instanced {instanced} <= unique {unique}");
}

#[test]
fn layout_files_round_trip_and_filter() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Scale] };
    let manifest = generate_into(&opts, &mut sink).expect("generate scale");
    assert_eq!(manifest.layouts.len(), 2);

    let budget_entry = manifest.layout("kit_budget").expect("kit_budget entry");
    let raw = std::str::from_utf8(sink.files.get(&budget_entry.file).expect("budget toml")).expect("utf8");
    let parsed = KitLayout::from_toml_str(raw).expect("parse budget layout");
    let reserialized = parsed.to_toml_string().expect("reserialize");
    let reparsed = KitLayout::from_toml_str(&reserialized).expect("reparse");
    assert_eq!(parsed, reparsed);

    let rect = [20.0, 20.0, 40.0, 40.0];
    let filtered = parsed.retain_outside(&[rect]);
    let expected_removed = parsed
        .placements
        .iter()
        .filter(|p| p.x_m >= rect[0] && p.x_m < rect[2] && p.y_m >= rect[1] && p.y_m < rect[3])
        .count();
    assert!(expected_removed > 0);
    assert_eq!(filtered.placements.len() + expected_removed, parsed.placements.len());
    for p in &filtered.placements {
        assert!(!(p.x_m >= rect[0] && p.x_m < rect[2] && p.y_m >= rect[1] && p.y_m < rect[3]));
    }
}

#[test]
fn variants_are_distinct_and_keep_luminance() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Surfaces, KitGroup::Variants] };
    let manifest = generate_into(&opts, &mut sink).expect("generate surfaces + variants");

    let base_entries: Vec<_> = manifest.surfaces.iter().filter(|s| s.variant_of.is_none()).collect();
    let var_entries: Vec<_> = manifest.surfaces.iter().filter(|s| s.variant_of.is_some()).collect();
    assert_eq!(base_entries.len(), 4);
    assert_eq!(var_entries.len(), 32);

    let mut hashes = BTreeSet::new();
    for v in &var_entries {
        for path in [&v.albedo, &v.normal, &v.orm] {
            let bytes = sink.files.get(path).expect("variant file");
            assert!(hashes.insert(fnv1a_64(bytes)), "duplicate variant file hash for {path}");
        }
    }
    assert_eq!(hashes.len(), 96);

    let mean_luma = |bytes: &[u8]| -> f64 {
        let img = image::load_from_memory(bytes).expect("png").to_rgba8();
        let raw = img.into_raw();
        let px = raw.len() / 4;
        let mut sum = 0.0f64;
        for p in raw.as_chunks::<4>().0 {
            let lin = [
                srgb_to_linear(p[0] as f32 / 255.0),
                srgb_to_linear(p[1] as f32 / 255.0),
                srgb_to_linear(p[2] as f32 / 255.0),
            ];
            sum += f64::from(luminance_rec709(lin));
        }
        sum / px as f64
    };

    for v in &var_entries {
        let base_name = v.variant_of.as_deref().unwrap();
        let base = manifest.surface(base_name).expect("base surface");
        let base_y = mean_luma(sink.files.get(&base.albedo).expect("base albedo"));
        let var_y = mean_luma(sink.files.get(&v.albedo).expect("var albedo"));
        let rel = (var_y - base_y).abs() / base_y.max(1e-6);
        assert!(rel <= 0.03, "{} luminance {var_y:.4} drifted {:.2}% from base {base_y:.4}", v.name, rel * 100.0);

        let delta = *v.facts.get("roughness_delta").expect("roughness_delta");
        let base_orm = image::load_from_memory(sink.files.get(&base.orm).unwrap()).unwrap().to_rgba8().into_raw();
        let var_orm = image::load_from_memory(sink.files.get(&v.orm).unwrap()).unwrap().to_rgba8().into_raw();
        let mut shift_sum = 0.0f64;
        let mut unclipped = 0usize;
        for (bp, vp) in base_orm.as_chunks::<4>().0.iter().zip(var_orm.as_chunks::<4>().0) {
            let bg = f64::from(bp[1]) / 255.0;
            let expected = bg + delta;
            if expected > 0.05 && expected < 0.99 {
                let vg = f64::from(vp[1]) / 255.0;
                shift_sum += vg - bg;
                unclipped += 1;
            }
        }
        assert!(unclipped > 100, "{} had too few unclipped roughness texels", v.name);
        let mean_shift = shift_sum / unclipped as f64;
        assert!(
            (mean_shift - delta).abs() <= 0.01,
            "{} mean roughness shift {mean_shift:.4} != delta {delta:.4}",
            v.name
        );
    }
}

#[test]
fn scale_groups_are_deterministic_and_seeded() {
    let opts =
        |seed| KitOptions { seed, profile: KitProfile::Quick, groups: vec![KitGroup::Scale, KitGroup::Variants] };
    let mut s1a = MemorySink::default();
    let m1 = generate_into(&opts(33), &mut s1a).expect("seed 33a");
    let mut s1b = MemorySink::default();
    let _ = generate_into(&opts(33), &mut s1b).expect("seed 33b");
    assert_eq!(s1a.files, s1b.files);

    let mut s2 = MemorySink::default();
    let _ = generate_into(&opts(34), &mut s2).expect("seed 34");
    for m in &m1.meshes {
        assert_ne!(s1a.files.get(&m.file), s2.files.get(&m.file), "seed 34 should change {}", m.file);
    }
    for l in &m1.layouts {
        assert_ne!(s1a.files.get(&l.file), s2.files.get(&l.file), "seed 34 should change {}", l.file);
    }
}

#[test]
fn triangle_counts_match_the_written_files() {
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: Vec::new() };
    let mut sink = MemorySink::default();
    let manifest = generate_into(&opts, &mut sink).expect("generate all quick groups");
    assert!(!manifest.meshes.is_empty());
    for entry in &manifest.meshes {
        let computed = mesh_triangle_count(&entry.name, &opts).expect("mesh_triangle_count");
        assert_eq!(computed, entry.triangles, "triangle count mismatch for {}", entry.name);
    }
}
