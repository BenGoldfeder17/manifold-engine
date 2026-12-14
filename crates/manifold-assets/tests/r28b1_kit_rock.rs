//! Tests for the realism kit `rock` group: noise, baker, 300k rock, and tangent-test spheres (R28b1).

use manifold_assets::math::{cross3, dot3, normalize3, srgb_to_linear, sub3};
use manifold_assets::realism_kit::maps::perturb_normal;
use manifold_assets::realism_kit::noise::{tangent_basis, value_noise2_periodic, value_noise3};
use manifold_assets::realism_kit::rock::{RockParams, build_rock, rock_detail_normal};
use manifold_assets::realism_kit::spheres::{SPHERE_RADIUS_M, decimated_sphere};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::{MAX_MESH_TRIS, MeshImportOptions, load_gltf_bytes_with_options};
use manifold_core::Rng;
use std::collections::BTreeMap;

fn quick_rock_opts(seed: u64) -> KitOptions {
    KitOptions { seed, profile: KitProfile::Quick, groups: vec![KitGroup::Rock] }
}

fn yup_to_kit(v: [f32; 3]) -> [f32; 3] {
    [v[2], v[0], v[1]]
}

fn bary_in_uv(uv: [f32; 2], uv0: [f32; 2], uv1: [f32; 2], uv2: [f32; 2]) -> [f32; 3] {
    let e01 = [uv1[0] - uv0[0], uv1[1] - uv0[1]];
    let e02 = [uv2[0] - uv0[0], uv2[1] - uv0[1]];
    let area = e01[0] * e02[1] - e01[1] * e02[0];
    let p = [uv[0] - uv0[0], uv[1] - uv0[1]];
    let b1 = (p[0] * e02[1] - p[1] * e02[0]) / area;
    let b2 = (e01[0] * p[1] - e01[1] * p[0]) / area;
    [1.0 - b1 - b2, b1, b2]
}

fn angle_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot3(normalize3(a), normalize3(b)).clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn noise_is_deterministic_bounded_and_periodic() {
    let mut rng = Rng::new(42);
    for _ in 0..10_000 {
        let p = [rng.f32() * 40.0 - 20.0, rng.f32() * 40.0 - 20.0, rng.f32() * 40.0 - 20.0];
        let v1 = value_noise3(p, 7);
        let v2 = value_noise3(p, 7);
        assert_eq!(v1, v2);
        assert!((0.0..1.0).contains(&v1), "value_noise3 out of [0, 1): {v1}");
    }

    for _ in 0..1_000 {
        // Use dyadic fractions representable alongside `u + 1.0` without f32 input rounding.
        let u = (rng.below(4096) as f32) / 4096.0;
        let v = (rng.below(4096) as f32) / 4096.0;
        let base = value_noise2_periodic(u, v, 8, 99);
        assert!((0.0..1.0).contains(&base));
        assert_eq!(base, value_noise2_periodic(u + 1.0, v, 8, 99));
        assert_eq!(base, value_noise2_periodic(u, v + 1.0, 8, 99));
    }

    let mut dirs = vec![[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for _ in 0..1_000 {
        let d = normalize3([rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0]);
        dirs.push(d);
    }
    for d in dirs {
        let (t1, t2) = tangent_basis(d);
        assert!((dot3(t1, t1).sqrt() - 1.0).abs() < 1e-6);
        assert!((dot3(t2, t2).sqrt() - 1.0).abs() < 1e-6);
        assert!(dot3(d, t1).abs() < 1e-6);
        assert!(dot3(d, t2).abs() < 1e-6);
        assert!(dot3(t1, t2).abs() < 1e-6);
    }
}

#[test]
fn icosphere_is_closed_and_counts_match() {
    let params = RockParams::rock_a(KitProfile::Quick, 11);
    let rock = build_rock(&params).expect("build quick rock");
    assert_eq!(rock.prim.indices.len() as u64 / 3, params.triangle_count());
    assert_eq!(rock.prim.positions.len() as u64, params.vertex_count());

    let pos_key = |p: [f32; 3]| -> [u32; 3] { [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()] };
    let mut edges: BTreeMap<([u32; 3], [u32; 3]), u32> = BTreeMap::new();

    for tri in rock.prim.indices.as_chunks::<3>().0 {
        // Undo ground shift so rock centre is at the origin.
        let p = [0, 1, 2].map(|k| {
            let mut v = rock.prim.positions[tri[k] as usize];
            v[2] -= rock.ground_offset_m;
            v
        });
        let c = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
        let area2 = dot3(c, c).sqrt();
        assert!(area2 > 1e-8, "degenerate triangle");
        let centroid = [
            (p[0][0] + p[1][0] + p[2][0]) / 3.0,
            (p[0][1] + p[1][1] + p[2][1]) / 3.0,
            (p[0][2] + p[1][2] + p[2][2]) / 3.0,
        ];
        assert!(dot3(c, centroid) > 0.0, "inward-facing triangle");

        for e in [(0, 1), (1, 2), (2, 0)] {
            let ka = pos_key(p[e.0]);
            let kb = pos_key(p[e.1]);
            let edge = if ka <= kb { (ka, kb) } else { (kb, ka) };
            *edges.entry(edge).or_insert(0) += 1;
        }
    }
    assert!(edges.values().all(|&count| count == 2), "icosphere is not closed / seams are not bit-identical");
}

#[test]
fn full_rock_counts() {
    let full = RockParams::rock_a(KitProfile::Full, 7);
    let quick = RockParams::rock_a(KitProfile::Quick, 7);
    assert_eq!(full.triangle_count(), 297_680);
    assert!((full.triangle_count() as usize) < MAX_MESH_TRIS);
    assert_eq!(full.vertex_count(), 152_520);
    assert!(full.mesh_octaves().len() > quick.mesh_octaves().len());
    assert!(full.detail_octaves().len() >= 2);
}

#[test]
fn charts_do_not_overlap_and_keep_their_gutter() {
    let params = RockParams::rock_a(KitProfile::Quick, 13);
    let rock = build_rock(&params).expect("build quick rock");
    let tris_per_face = params.subdivisions * params.subdivisions;

    for uv in &rock.prim.uvs {
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]), "UV out of [0,1]: {uv:?}");
    }
    for t in rock.prim.tangents.as_ref().unwrap() {
        assert_eq!(t[3], 1.0, "rock chart tangent must have w = +1");
    }

    let w = rock.maps.width as usize;
    let h = rock.maps.height as usize;
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let cov = rock.maps.coverage[y * w + x];
            if cov == 0 {
                continue;
            }
            let face = (cov - 1) / tris_per_face;
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let ncov = rock.maps.coverage[ny * w + nx];
                    if ncov != 0 {
                        let nface = (ncov - 1) / tris_per_face;
                        assert_eq!(face, nface, "charts {face} and {nface} within 3x3 at ({x},{y})");
                    }
                }
            }
        }
    }
}

#[test]
fn rock_bake_reproduces_the_detail_normals() {
    let mut sink = MemorySink::default();
    let _ = generate_into(&quick_rock_opts(1), &mut sink).expect("generate rock");
    let glb = sink.files.get("meshes/kit_rock_a.glb").expect("kit_rock_a.glb");
    let (doc, buffers, images) = gltf::import_slice(glb).expect("import rock glb");
    let gp = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = gp.reader(|b| Some(&buffers[b.index()].0));
    let positions: Vec<[f32; 3]> = reader.read_positions().unwrap().map(yup_to_kit).collect();
    let normals: Vec<[f32; 3]> = reader.read_normals().unwrap().map(yup_to_kit).collect();
    let tangents: Vec<[f32; 4]> = reader.read_tangents().unwrap().map(|t| [t[2], t[0], t[1], t[3]]).collect();
    let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).unwrap().into_f32().collect();
    let indices: Vec<u32> = reader.read_indices().unwrap().into_u32().collect();

    // Reconstruct the exact same Rock to get coverage and ground_offset_m.
    let mut rng = manifold_assets::realism_kit::group_rng(1, KitGroup::Rock);
    let params = RockParams::rock_a(KitProfile::Quick, rng.next_u32());
    let rock = build_rock(&params).expect("build rock");
    let norm_img = &images[1];
    let bpp = match norm_img.format {
        gltf::image::Format::R8G8B8A8 => 4,
        gltf::image::Format::R8G8B8 => 3,
        other => panic!("unexpected format {other:?}"),
    };

    let mut total = 0usize;
    let mut within_2_5 = 0usize;
    let mut max_err = 0.0f32;
    let mut seen = 0usize;
    for (idx, &cov) in rock.maps.coverage.iter().enumerate() {
        if cov == 0 {
            continue;
        }
        seen += 1;
        if !seen.is_multiple_of(7) {
            continue;
        }
        let tri = (cov - 1) as usize;
        let i0 = indices[tri * 3] as usize;
        let i1 = indices[tri * 3 + 1] as usize;
        let i2 = indices[tri * 3 + 2] as usize;
        let x = (idx as u32) % norm_img.width;
        let y = (idx as u32) / norm_img.width;
        let uv = [
            (x as f32 + 0.5) / norm_img.width as f32,
            (y as f32 + 0.5) / norm_img.height as f32,
        ];
        let b = bary_in_uv(uv, uvs[i0], uvs[i1], uvs[i2]);

        let mut pos = [
            b[0] * positions[i0][0] + b[1] * positions[i1][0] + b[2] * positions[i2][0],
            b[0] * positions[i0][1] + b[1] * positions[i1][1] + b[2] * positions[i2][1],
            b[0] * positions[i0][2] + b[1] * positions[i1][2] + b[2] * positions[i2][2],
        ];
        pos[2] -= rock.ground_offset_m;
        let n_i = normalize3([
            b[0] * normals[i0][0] + b[1] * normals[i1][0] + b[2] * normals[i2][0],
            b[0] * normals[i0][1] + b[1] * normals[i1][1] + b[2] * normals[i2][1],
            b[0] * normals[i0][2] + b[1] * normals[i1][2] + b[2] * normals[i2][2],
        ]);
        let t_i = [
            b[0] * tangents[i0][0] + b[1] * tangents[i1][0] + b[2] * tangents[i2][0],
            b[0] * tangents[i0][1] + b[1] * tangents[i1][1] + b[2] * tangents[i2][1],
            b[0] * tangents[i0][2] + b[1] * tangents[i1][2] + b[2] * tangents[i2][2],
            tangents[i0][3],
        ];
        let o = idx * bpp;
        let texel = [norm_img.pixels[o], norm_img.pixels[o + 1], norm_img.pixels[o + 2]];
        let decoded = perturb_normal(n_i, t_i, texel, 1.0);
        let expected = rock_detail_normal(&params, normalize3(pos));
        let err = angle_deg(decoded, expected);
        max_err = max_err.max(err);
        if err <= 2.5 {
            within_2_5 += 1;
        }
        total += 1;
    }
    assert!(total > 100);
    let frac = within_2_5 as f64 / total as f64;
    assert!(frac >= 0.99, "only {:.2}% within 2.5 deg (max {max_err:.2} deg)", frac * 100.0);
    assert!(max_err <= 10.0, "max normal error {max_err:.2} deg > 10 deg");
}

#[test]
fn decimated_sphere_map_makes_it_round() {
    let (_, baked) = decimated_sphere(KitProfile::Quick, true).expect("decimated sphere");
    let mut sink = MemorySink::default();
    let _ = generate_into(&quick_rock_opts(1), &mut sink).expect("generate rock");
    let glb = sink.files.get("meshes/kit_decimated_sphere.glb").expect("decimated sphere glb");
    let (doc, buffers, images) = gltf::import_slice(glb).expect("import decimated sphere");
    let gp = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = gp.reader(|b| Some(&buffers[b.index()].0));
    let positions: Vec<[f32; 3]> = reader.read_positions().unwrap().map(yup_to_kit).collect();
    let normals: Vec<[f32; 3]> = reader.read_normals().unwrap().map(yup_to_kit).collect();
    let tangents: Vec<[f32; 4]> = reader.read_tangents().unwrap().map(|t| [t[2], t[0], t[1], t[3]]).collect();
    let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).unwrap().into_f32().collect();
    let indices: Vec<u32> = reader.read_indices().unwrap().into_u32().collect();

    // Every triangle's three vertices have identical tangents (flat-shaded, unshared).
    for tri in indices.as_chunks::<3>().0 {
        let t0 = tangents[tri[0] as usize];
        let t1 = tangents[tri[1] as usize];
        let t2 = tangents[tri[2] as usize];
        for k in 0..4 {
            assert!((t0[k] - t1[k]).abs() < 1e-6 && (t0[k] - t2[k]).abs() < 1e-6);
        }
    }

    let img = &images[0];
    let bpp = match img.format {
        gltf::image::Format::R8G8B8A8 => 4,
        gltf::image::Format::R8G8B8 => 3,
        other => panic!("unexpected format {other:?}"),
    };
    let centre = [0.0, 0.0, SPHERE_RADIUS_M];

    let mut total = 0usize;
    let mut within_1_5 = 0usize;
    let mut face_err_sum = 0.0f64;
    let mut seen = 0usize;
    for (idx, &cov) in baked.coverage.iter().enumerate() {
        if cov == 0 {
            continue;
        }
        seen += 1;
        if !seen.is_multiple_of(5) {
            continue;
        }
        let tri = (cov - 1) as usize;
        let i0 = indices[tri * 3] as usize;
        let i1 = indices[tri * 3 + 1] as usize;
        let i2 = indices[tri * 3 + 2] as usize;
        let x = (idx as u32) % img.width;
        let y = (idx as u32) / img.width;
        let uv = [(x as f32 + 0.5) / img.width as f32, (y as f32 + 0.5) / img.height as f32];
        let b = bary_in_uv(uv, uvs[i0], uvs[i1], uvs[i2]);
        let pos = [
            b[0] * positions[i0][0] + b[1] * positions[i1][0] + b[2] * positions[i2][0],
            b[0] * positions[i0][1] + b[1] * positions[i1][1] + b[2] * positions[i2][1],
            b[0] * positions[i0][2] + b[1] * positions[i1][2] + b[2] * positions[i2][2],
        ];
        let n_true = normalize3(sub3(pos, centre));
        let face_n = normals[i0];
        let o = idx * bpp;
        let texel = [img.pixels[o], img.pixels[o + 1], img.pixels[o + 2]];
        let decoded = perturb_normal(face_n, tangents[i0], texel, 1.0);
        if angle_deg(decoded, n_true) <= 1.5 {
            within_1_5 += 1;
        }
        face_err_sum += f64::from(angle_deg(face_n, n_true));
        total += 1;
    }
    assert!(total > 100);
    let frac = within_1_5 as f64 / total as f64;
    let face_mean = face_err_sum / total as f64;
    assert!(frac >= 0.99, "only {:.2}% within 1.5 deg", frac * 100.0);
    assert!(face_mean >= 3.0, "flat face normal mean error {face_mean:.2} deg < 3 deg");
}

#[test]
fn rock_and_spheres_import_through_todays_importer() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick_rock_opts(1), &mut sink).expect("generate rock");
    assert_eq!(manifest.meshes.len(), 4);
    let import_opts = MeshImportOptions::real_scale().keep_origin();

    for entry in &manifest.meshes {
        let bytes = sink.files.get(&entry.file).expect("glb");
        gltf::Gltf::from_slice(bytes).unwrap_or_else(|e| panic!("{} validate failed: {e}", entry.name));
        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts)
            .unwrap_or_else(|e| panic!("{} import failed: {e}", entry.name));
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles, "{} tris", entry.name);
        for k in 0..3 {
            let exp_min = entry.bounds_min_m[k] as f32 / 2.0;
            let exp_max = entry.bounds_max_m[k] as f32 / 2.0;
            assert!((asset.rest_bvh.aabb_min[k] - exp_min).abs() <= 1e-3);
            assert!((asset.rest_bvh.aabb_max[k] - exp_max).abs() <= 1e-3);
        }
        if entry.name == "kit_rock_a" {
            let height = entry.bounds_max_m[2] - entry.bounds_min_m[2];
            assert!(
                (entry.bounds_min_m[2] - (-0.2 * height)).abs() <= 1e-3,
                "rock lowest point {} != -0.2 * height ({})",
                entry.bounds_min_m[2],
                -0.2 * height
            );
        }
    }
}

#[test]
fn rock_maps_are_sane() {
    let params = RockParams::rock_a(KitProfile::Quick, 17);
    let rock = build_rock(&params).expect("build rock");
    let w = rock.maps.width as usize;
    let h = rock.maps.height as usize;

    let mut alb_sum = 0.0f64;
    let mut alb_cnt = 0usize;
    let mut ao_vals = Vec::new();
    for (idx, &cov) in rock.maps.coverage.iter().enumerate() {
        if cov == 0 {
            continue;
        }
        let o = idx * 4;
        let r = srgb_to_linear(rock.maps.maps[0][o] as f32 / 255.0);
        let g = srgb_to_linear(rock.maps.maps[0][o + 1] as f32 / 255.0);
        let b = srgb_to_linear(rock.maps.maps[0][o + 2] as f32 / 255.0);
        alb_sum += f64::from((r + g + b) / 3.0);
        alb_cnt += 1;

        let ao = rock.maps.maps[2][o] as f32 / 255.0;
        let rough = rock.maps.maps[2][o + 1] as f32 / 255.0;
        let metal = rock.maps.maps[2][o + 2];
        ao_vals.push(ao);
        assert!((0.70..=0.99).contains(&rough), "rock roughness {rough} out of [0.70, 0.99]");
        assert_eq!(metal, 0, "rock metallic must be 0");
    }

    let alb_mean = alb_sum / alb_cnt as f64;
    assert!((0.15..=0.45).contains(&alb_mean), "rock linear albedo mean {alb_mean:.4} out of [0.15, 0.45]");
    ao_vals.sort_by(|a, b| a.total_cmp(b));
    let p5 = ao_vals[ao_vals.len() / 20];
    let p95 = ao_vals[(ao_vals.len() * 19) / 20];
    assert!(p95 - p5 >= 0.2, "rock AO p95-p5 = {:.3} < 0.2 (p5={p5:.3}, p95={p95:.3})", p95 - p5);

    // Every texel of every map is filled (alpha == 255 everywhere; bake_texels starts at 0).
    for (m, map) in rock.maps.maps.iter().enumerate() {
        assert!(map.as_chunks::<4>().0.iter().all(|px| px[3] == 255), "map {m} has an unfilled texel (alpha != 255)");
    }

    // No 3x3 neighbourhood of a covered texel holds the fill triple, and sentinel dilation on the
    // rock's coverage leaves zero sentinel texels in any covered texel's 3x3 neighbourhood.
    let fill_alb = [128u8, 128, 128, 255];
    let fill_nrm = [128u8, 128, 255, 255];
    let fill_orm = [255u8, 200, 0, 255];
    let sentinel = [255u8, 0, 255, 255];
    let mut probe = manifold_assets::realism_kit::bake::BakedMaps {
        width: rock.maps.width,
        height: rock.maps.height,
        maps: vec![vec![1u8; w * h * 4]],
        coverage: rock.maps.coverage.clone(),
    };
    manifold_assets::realism_kit::bake::dilate(&mut probe, 2, &[sentinel]);

    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if rock.maps.coverage[y * w + x] == 0 {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let o = (ny * w + nx) * 4;
                    assert_ne!(
                        &probe.maps[0][o..o + 4],
                        &sentinel,
                        "dilate left sentinel fill adjacent to covered texel at ({nx},{ny})"
                    );
                    assert!(
                        rock.maps.maps[0][o..o + 4] != fill_alb
                            || rock.maps.maps[1][o..o + 4] != fill_nrm
                            || rock.maps.maps[2][o..o + 4] != fill_orm,
                        "fill triple adjacent to covered texel at ({nx},{ny})"
                    );
                }
            }
        }
    }
}

#[test]
fn rock_group_is_deterministic_and_seeded() {
    let mut s3a = MemorySink::default();
    let _ = generate_into(&quick_rock_opts(3), &mut s3a).expect("seed 3a");
    let mut s3b = MemorySink::default();
    let _ = generate_into(&quick_rock_opts(3), &mut s3b).expect("seed 3b");
    assert_eq!(s3a.files, s3b.files);

    let mut s4 = MemorySink::default();
    let _ = generate_into(&quick_rock_opts(4), &mut s4).expect("seed 4");
    assert_ne!(s3a.files.get("meshes/kit_rock_a.glb"), s4.files.get("meshes/kit_rock_a.glb"));
    for sp in [
        "meshes/kit_decimated_sphere.glb",
        "meshes/kit_decimated_sphere_no_tangents.glb",
        "meshes/kit_smooth_sphere.glb",
    ] {
        assert_eq!(s3a.files.get(sp), s4.files.get(sp), "{sp} should not depend on seed");
    }
}

#[test]
#[ignore]
fn full_rock_build_time() {
    let t0 = std::time::Instant::now();
    let params = RockParams::rock_a(KitProfile::Full, 1);
    let rock = build_rock(&params).expect("full rock");
    let scene = manifold_assets::realism_kit::rock::rock_scene(&rock);
    let glb = manifold_assets::realism_kit::gltf_writer::write_glb(&scene).expect("write full rock glb");
    eprintln!(
        "full_rock_build_time: {} tris, {:.2} MB, {:.2} s",
        rock.params.triangle_count(),
        glb.len() as f64 / 1_048_576.0,
        t0.elapsed().as_secs_f64()
    );
}
