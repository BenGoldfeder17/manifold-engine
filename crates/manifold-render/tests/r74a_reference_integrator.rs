//! CPU-only integration tests for the deterministic path-traced reference (`manifold_render::reference`).

use manifold_assets::math::{oct_encode_snorm16, pack_rgba_f32, pack_rough_emit, pack_tri_material};
use manifold_assets::{
    GpuMeshTri, INST_FLAG_NO_SHADOW, INST_FLAG_SHADOW_ONLY, MESH_TEX_SIZE, MeshGpuFrame, MeshTilt, NO_MESH_TEX,
    append_bvh_to_frame, build_bvh, make_gpu_mesh_inst_tilted,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CELL_METERS, EYE, mat};
use manifold_core::rng::Rng;
use manifold_core::topo::xf_of;
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Plane, World};
use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, fixture};
use manifold_render::reference::brdf::{self, BrdfInput};
use manifold_render::reference::{
    BsdfModel, PixelFilter, RefCamera, RefConfig, RefConstMaterial, RefCrop, RefEnvironment, RefEquirect, RefLight,
    RefMeshes, RefScene, RefSky, RefSun, RefTextures, luminance, render_reference,
};
use manifold_render::{PARITY_MAX_STEPS, PARITY_RANGE, trace_primary_with_meshes};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn rel_err(actual: f32, expected: f32) -> f32 {
    (actual - expected).abs() / expected.abs().max(1.0e-9)
}

fn mean_radiance(img: &manifold_render::reference::RefImage) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    for p in &img.radiance {
        sum[0] += f64::from(p[0]);
        sum[1] += f64::from(p[1]);
        sum[2] += f64::from(p[2]);
    }
    let inv = 1.0 / img.radiance.len().max(1) as f64;
    [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
}

fn make_tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], uv: [[f32; 2]; 3], tex_layer: u32, cutoff: f32) -> GpuMeshTri {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let n = norm3([
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ]);
    let oct = oct_encode_snorm16(n);
    GpuMeshTri {
        v0,
        tex_layer,
        e1,
        rgba: pack_rgba_f32([0.8, 0.8, 0.8, 1.0]),
        e2,
        rough_emit: pack_rough_emit(0.8, 0.0),
        normals: [oct, oct, oct],
        material: pack_tri_material(0.0, cutoff),
        uv01: [uv[0][0], uv[0][1], uv[1][0], uv[1][1]],
        uv2: [uv[2][0], uv[2][1], 0.0, 0.0],
    }
}

fn make_box_tris(lo: [f32; 3], hi: [f32; 3]) -> Vec<GpuMeshTri> {
    let p000 = [lo[0], lo[1], lo[2]];
    let p100 = [hi[0], lo[1], lo[2]];
    let p110 = [hi[0], hi[1], lo[2]];
    let p010 = [lo[0], hi[1], lo[2]];
    let p001 = [lo[0], lo[1], hi[2]];
    let p101 = [hi[0], lo[1], hi[2]];
    let p111 = [hi[0], hi[1], hi[2]];
    let p011 = [lo[0], hi[1], hi[2]];
    let faces = [
        [p001, p101, p111, p011], // +z
        [p000, p010, p110, p100], // -z
        [p100, p110, p111, p101], // +x
        [p000, p001, p011, p010], // -x
        [p010, p011, p111, p110], // +y
        [p000, p100, p101, p001], // -y
    ];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
    let uv2 = [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut tris = Vec::with_capacity(12);
    for f in faces {
        tris.push(make_tri(f[0], f[1], f[2], uv, NO_MESH_TEX, 0.0));
        tris.push(make_tri(f[0], f[2], f[3], uv2, NO_MESH_TEX, 0.0));
    }
    tris
}

fn build_open_courtyard(n: u32, ceil_h: f32) -> (World, u32) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(n, n, 0.0, ceil_h, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let centre = p.at(n / 2, n / 2);
    (b.finish(LevelMeta::default()), centre)
}

#[test]
fn furnace_lambert_converges_to_geometric_series() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.4, mat::PLASTER, mat::PLASTER, mat::PLASTER, false, 0);
    let world = b.finish(LevelMeta::default());
    let mut m = RefConstMaterial::lambert(0.5);
    m.emission = [1.0; 3];
    let scene = RefScene::new(&world).with_all_materials(m);
    let cam = RefCamera::new(
        Camera { cell: p.at(1, 1), pos: [0.5, 0.5, EYE], yaw: 0.0, pitch: 0.0, ..Camera::default() },
        16,
        9,
    );
    // At 32 spp, the crop mean converges within 1% of 2.0 (exact geometric series with RR).
    let cfg = RefConfig { spp: 32, max_bounces: 64, threads: 4, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(16, 9), &cfg).expect("render furnace");
    assert_eq!(img.stats.nonfinite_samples, 0);
    let mean = mean_radiance(&img);
    eprintln!("furnace_lambert (32 spp) mean = {mean:?} (expected 2.0)");
    for (ch, &val) in mean.iter().enumerate() {
        assert!(rel_err(val, 2.0) <= 0.01, "mean[{ch}] = {val} not within 1% of 2.0");
    }
    // With RR starting at bounce 3 (p = 0.125), single-pixel variance is 0.6875/spp; at 1024 spp
    // sigma is 1.3% so every one of the 144 pixels stays well within 6% of 2.0.
    let cfg_hi = RefConfig { spp: 1024, max_bounces: 64, threads: 4, ..RefConfig::default() };
    let img_hi = render_reference(&scene, &cam, RefCrop::full(16, 9), &cfg_hi).expect("render furnace 1024");
    assert_eq!(img_hi.stats.nonfinite_samples, 0);
    let mean_hi = mean_radiance(&img_hi);
    eprintln!("furnace_lambert (1024 spp) mean = {mean_hi:?} (expected 2.0)");
    for (ch, &val) in mean_hi.iter().enumerate() {
        assert!(rel_err(val, 2.0) <= 0.01, "mean_hi[{ch}] = {val} not within 1% of 2.0");
    }
    for (i, px) in img_hi.radiance.iter().enumerate() {
        for (ch, &val) in px.iter().enumerate() {
            assert!(rel_err(val, 2.0) <= 0.06, "pixel {i}[{ch}] = {val} not within 6% of 2.0");
        }
    }
}

#[test]
fn furnace_one_bounce_is_le_times_one_plus_a() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.4, mat::PLASTER, mat::PLASTER, mat::PLASTER, false, 0);
    let world = b.finish(LevelMeta::default());
    let mut m = RefConstMaterial::lambert(0.5);
    m.emission = [1.0; 3];
    let scene = RefScene::new(&world).with_all_materials(m);
    let cam = RefCamera::new(
        Camera { cell: p.at(1, 1), pos: [0.5, 0.5, EYE], yaw: 0.0, pitch: 0.0, ..Camera::default() },
        16,
        9,
    );
    let cfg = RefConfig { spp: 16, max_bounces: 1, threads: 4, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(16, 9), &cfg).expect("render 1-bounce furnace");
    assert_eq!(img.stats.nonfinite_samples, 0);
    for (i, px) in img.radiance.iter().enumerate() {
        for (ch, &val) in px.iter().enumerate() {
            assert!((val - 1.5).abs() <= 1.0e-3, "pixel {i}[{ch}] = {val} not within 1e-3 of 1.5");
        }
    }
}

#[test]
fn brdf_white_surfaces_conserve_energy() {
    let n = [0.0, 0.0, 1.0];
    let mut rng = Rng::new(0xBEEF_CAFE_0074);
    let samples = 65_536usize;
    eprintln!("BRDF white-surface directional albedo (65536 samples):");
    for metallic in [1.0f32, 0.0f32] {
        for rough in [0.1f32, 0.5, 0.9] {
            let input = BrdfInput { base: [1.0; 3], roughness: rough, metallic, model: BsdfModel::Physical };
            for nv in [0.2f32, 0.5, 0.9] {
                let v = [(1.0 - nv * nv).sqrt(), 0.0, nv];
                let mut sum = 0.0f64;
                for _ in 0..samples {
                    let u = [rng.f32(), rng.f32(), rng.f32()];
                    if let Some(s) = brdf::sample(&input, n, v, u) {
                        assert!(s.weight[0].is_finite() && s.weight[1].is_finite() && s.weight[2].is_finite());
                        sum += f64::from(luminance(s.weight));
                    }
                }
                let albedo = (sum / samples as f64) as f32;
                eprintln!("  metallic={metallic:.1} rough={rough:.1} nv={nv:.1} -> {albedo:.4}");
                if metallic > 0.5 {
                    assert!(
                        (0.94..=1.03).contains(&albedo),
                        "metallic={metallic} rough={rough} nv={nv}: albedo={albedo} outside [0.94, 1.03]"
                    );
                } else if nv >= 0.5 || rough >= 0.8 {
                    assert!(
                        (0.92..=1.03).contains(&albedo),
                        "metallic={metallic} rough={rough} nv={nv}: albedo={albedo} outside [0.92, 1.03]"
                    );
                } else {
                    // For dielectrics with constant diffuse factor (1 - F_avg), grazing Fresnel F(0.2) > F_avg
                    // makes directional albedo exceed 1 while the cosine-weighted hemispherical average stays <= 1.
                    let (ka, kb) = brdf::karis_ab(rough, nv);
                    let f_avg = brdf::F0_DIELECTRIC + (1.0 - brdf::F0_DIELECTRIC) / 21.0;
                    let e_ss = (ka + kb).max(1.0e-3);
                    let comp = 1.0 + brdf::F0_DIELECTRIC * (1.0 / e_ss - 1.0);
                    let model_expected = (1.0 - f_avg) + (brdf::F0_DIELECTRIC * ka + kb) * comp;
                    assert!(
                        rel_err(albedo, model_expected) <= 0.03,
                        "metallic=0 rough={rough} nv={nv}: albedo={albedo} vs model {model_expected}"
                    );
                }
            }
            // Verify white dielectric bihemispherical reflectance <= 1.01 (multi-bounce furnace cannot diverge).
            if metallic < 0.5 {
                let mut hh = 0.0f64;
                let nv_steps = 16usize;
                let per_nv = 4096usize;
                for iv in 0..nv_steps {
                    // Cosine-weighted nv: nv = sqrt((iv + 0.5) / nv_steps) has density 2 * nv d(nv).
                    let nv = ((iv as f32 + 0.5) / nv_steps as f32).sqrt();
                    let v = [(1.0 - nv * nv).sqrt(), 0.0, nv];
                    for _ in 0..per_nv {
                        let u = [rng.f32(), rng.f32(), rng.f32()];
                        if let Some(s) = brdf::sample(&input, n, v, u) {
                            hh += f64::from(luminance(s.weight));
                        }
                    }
                }
                let rho_hh = (hh / (nv_steps * per_nv) as f64) as f32;
                eprintln!("  metallic=0.0 rough={rough:.1} hemispherical -> {rho_hh:.4}");
                assert!(
                    (0.92..=1.02).contains(&rho_hh),
                    "metallic=0 rough={rough}: hemispherical albedo {rho_hh} outside [0.92, 1.02]"
                );
            }
        }
    }
}

#[test]
fn brdf_pdf_integrates_to_one_and_matches_samples() {
    let n = [0.0, 0.0, 1.0];
    let mut rng = Rng::new(0x1234_5678_9ABC);
    for metallic in [1.0f32, 0.0f32] {
        for rough in [0.1f32, 0.5, 0.9] {
            let input = BrdfInput { base: [0.8, 0.6, 0.4], roughness: rough, metallic, model: BsdfModel::Physical };
            for nv in [0.2f32, 0.5, 0.9] {
                let v = [(1.0 - nv * nv).sqrt(), 0.0, nv];
                // Stratified uniform-sphere Monte Carlo integral of `pdf`: z in [-1, 1], phi in [0, 2*pi).
                // At rough=0.1 and grazing nv=0.2 the specular peak has azimuthal half-width ~2*alpha*nv (~0.004 rad),
                // so stratify phi finely (8192) to cover the peak cleanly with < 0.5% variance.
                let (nz, nphi) = if rough <= 0.15 { (512usize, 8192usize) } else { (128usize, 128usize) };
                let total = nz * nphi;
                let mut sum = 0.0f64;
                for iz in 0..nz {
                    for ip in 0..nphi {
                        let z = -1.0 + 2.0 * ((iz as f32 + rng.f32()) / nz as f32);
                        if z <= 0.0 {
                            continue;
                        }
                        let phi = TAU * ((ip as f32 + rng.f32()) / nphi as f32);
                        let sin_t = (1.0 - z * z).max(0.0).sqrt();
                        let l = [sin_t * phi.cos(), sin_t * phi.sin(), z];
                        sum += f64::from(brdf::pdf(&input, n, v, l));
                    }
                }
                let integral_upper = (4.0 * std::f64::consts::PI * sum / total as f64) as f32;
                // VNDF reflects a fraction of microfacets below the horizon (n.l <= 0), where `sample`
                // returns `None` and `pdf` is 0. Measure P(None) from `sample` so `integral_upper + P(None) == 1`.
                let mut rejected = 0usize;
                let n_prob = 16_384usize;
                for _ in 0..n_prob {
                    let u = [rng.f32(), rng.f32(), rng.f32()];
                    if brdf::sample(&input, n, v, u).is_none() {
                        rejected += 1;
                    }
                }
                let p_none = rejected as f32 / n_prob as f32;
                let total_prob = integral_upper + p_none;
                assert!(
                    (total_prob - 1.0).abs() <= 0.02,
                    "metallic={metallic} rough={rough} nv={nv}: integral(pdf)={integral_upper:.4} + P(None)={p_none:.4} = {total_prob:.4} (not within 2% of 1)"
                );

                for _ in 0..1_000 {
                    let u = [rng.f32(), rng.f32(), rng.f32()];
                    if let Some(s) = brdf::sample(&input, n, v, u) {
                        let f = brdf::eval(&input, n, v, s.l);
                        let p = brdf::pdf(&input, n, v, s.l);
                        let ndl = s.l[2];
                        assert!(rel_err(s.pdf, p) <= 1.0e-5, "pdf mismatch: {} vs {}", s.pdf, p);
                        for ch in 0..3 {
                            let want = f[ch] * ndl / p;
                            let diff = (s.weight[ch] - want).abs();
                            assert!(
                                diff <= 1.0e-4 * want.abs().max(1.0e-6),
                                "weight[{ch}] = {} vs expected {want}",
                                s.weight[ch]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn inverse_square_point_light() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let centre = p.at(2, 2);

    let measure = |h: f32| -> f32 {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.lights.push(RefLight::point(centre, [0.5, 0.5, h], [10.0; 3]));
        let cam = RefCamera::new(
            Camera {
                cell: centre,
                pos: [0.5, 0.5, 1.35],
                yaw: 0.0,
                pitch: -FRAC_PI_2,
                fov_y: 2.0_f32.to_radians(),
                ..Camera::default()
            },
            8,
            8,
        );
        let cfg = RefConfig { spp: 4, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render point light");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let mut sum = 0.0f64;
        for y in 2..6 {
            for x in 2..6 {
                sum += f64::from(img.radiance[y * 8 + x][0]);
            }
        }
        (sum / 16.0) as f32
    };

    let l_half = measure(0.5);
    let l_one = measure(1.0);
    let exp_half = 0.5 / PI * 10.0 / (0.5 * CELL_METERS).powi(2);
    let exp_one = 0.5 / PI * 10.0 / (1.0 * CELL_METERS).powi(2);
    assert!(rel_err(l_half, exp_half) <= 0.002, "h=0.5: {l_half} vs {exp_half}");
    assert!(rel_err(l_one, exp_one) <= 0.002, "h=1.0: {l_one} vs {exp_one}");
    assert!(rel_err(l_half / l_one, 4.0) <= 0.002, "ratio {} vs 4.0", l_half / l_one);
}

#[test]
fn point_light_through_rotated_and_mirrored_portals() {
    let spot_unfolded = [1.45f32, 0.62, 0.8];

    let run_case = |to_edge: u8, flip: bool, kind: EdgeKind| -> ([f32; 3], u64) {
        let mut b = WorldBuilder::new();
        let p0 = b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        let p1 = b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        let (c0, c1) = (p0.at(0, 0), p1.at(0, 0));
        b.link_ex(c0, 0, c1, to_edge, kind, flip, 0.0);
        let world = b.finish(LevelMeta::default());
        let edge = &world.cell(c0).edges[0];
        let light_pos_c1 = xf_of(0, edge).point3(spot_unfolded);
        assert!(
            (0.0..=1.0).contains(&light_pos_c1[0]) && (0.0..=1.0).contains(&light_pos_c1[1]),
            "transformed light pos {light_pos_c1:?} outside c1"
        );
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.lights.push(RefLight::point(c1, light_pos_c1, [20.0; 3]));
        let cam =
            RefCamera::new(Camera { cell: c0, pos: [0.3, 0.5, 1.1], yaw: 0.0, pitch: -0.9, ..Camera::default() }, 9, 9);
        let cfg = RefConfig { spp: 4, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(9, 9), &cfg).expect("render portal light");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let pts = [
            img.radiance[4 * 9 + 2][0],
            img.radiance[4 * 9 + 4][0],
            img.radiance[4 * 9 + 6][0],
        ];
        (pts, img.stats.light_images)
    };

    let (euc, imgs_euc) = run_case(2, false, EdgeKind::Open);
    let (rot, imgs_rot) = run_case(3, false, EdgeKind::Open);
    let (mir, imgs_mir) = run_case(2, true, EdgeKind::Open);
    let (wall, _) = run_case(2, false, EdgeKind::Wall);

    assert!(imgs_euc >= 2 && imgs_rot >= 2 && imgs_mir >= 2);
    for k in 0..3 {
        assert!(euc[k] > 0.01, "expected lit floor at sample {k}, got {}", euc[k]);
        assert!(rel_err(rot[k], euc[k]) <= 0.003, "rot[{k}]={} vs euc[{k}]={}", rot[k], euc[k]);
        assert!(rel_err(mir[k], euc[k]) <= 0.003, "mir[{k}]={} vs euc[{k}]={}", mir[k], euc[k]);
        assert!(wall[k] < 1.0e-6, "walled portal leaked radiance {}", wall[k]);
    }
}

#[test]
fn sun_on_open_floor_matches_cosine_law() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let elev = 35.0_f32.to_radians();
    let sun_dir = norm3([elev.cos(), 0.0, elev.sin()]);
    let sun = RefSun::from_illuminance(sun_dir, 0.00465, 100_000.0, [1.0, 1.0, 1.0]);
    assert!(rel_err(sun.illuminance(), 100_000.0) <= 1.0e-5, "illuminance = {}", sun.illuminance());

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
    scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };

    let cam = RefCamera::new(
        Camera { cell: centre, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -FRAC_PI_2, ..Camera::default() },
        8,
        8,
    );
    let cfg = RefConfig { spp: 16, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render sun floor");
    assert_eq!(img.stats.nonfinite_samples, 0);
    let expected = 0.5 / PI * 100_000.0 * elev.sin();
    let got = mean_radiance(&img)[0];
    assert!(rel_err(got, expected) <= 0.003, "sun floor {got} vs expected {expected}");
}

#[test]
fn sun_direction_follows_portal_rotation() {
    let mut b = WorldBuilder::new();
    let p0 = b.euclidean_room(1, 1, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    let p1 = b.euclidean_room(1, 1, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    let (c0, c1) = (p0.at(0, 0), p1.at(0, 0));
    b.cell_mut(c1).floor = Plane::sloped(0.0, 0.4, 0.0);
    b.link_ex(c0, 0, c1, 3, EdgeKind::Open, false, 0.0);
    b.open_boundary(&p0);
    b.open_boundary(&p1);
    let world = b.finish(LevelMeta::default());

    let elev = 35.0_f32.to_radians();
    let s_root = norm3([elev.cos(), 0.0, elev.sin()]);
    let sun = RefSun::from_illuminance(s_root, 0.00465, 100_000.0, [1.0, 1.0, 1.0]);

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
    scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };

    // Look from c0 across edge 0 into c1's sloped floor.
    let cam = RefCamera::new(
        Camera {
            cell: c0,
            pos: [0.5, 0.5, 1.0],
            yaw: 0.0,
            pitch: -0.78,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg = RefConfig { spp: 16, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render rotated sun");
    assert_eq!(img.stats.nonfinite_samples, 0);
    assert!(img.aov.iter().all(|a| a.cell == c1 && a.surf == 2), "camera must see c1's floor");

    let edge = &world.cell(c0).edges[0];
    let s_c1 = xf_of(0, edge).dir3(s_root);
    let n_c1 = norm3([-0.4, 0.0, 1.0]);
    let dot_rot = (n_c1[0] * s_c1[0] + n_c1[1] * s_c1[1] + n_c1[2] * s_c1[2]).max(0.0);
    let dot_unrot = (n_c1[0] * s_root[0] + n_c1[1] * s_root[1] + n_c1[2] * s_root[2]).max(0.0);
    let exp_rot = 0.5 / PI * 100_000.0 * dot_rot;
    let exp_unrot = 0.5 / PI * 100_000.0 * dot_unrot;
    let got = mean_radiance(&img)[0];
    assert!(rel_err(got, exp_rot) <= 0.005, "got {got} vs rotated {exp_rot}");
    assert!(rel_err(got, exp_unrot) > 0.10, "got {got} too close to unrotated {exp_unrot}");
}

#[test]
fn environment_lights_open_floor() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let mut base_scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    base_scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
    let cam = RefCamera::new(
        Camera { cell: centre, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -FRAC_PI_2, ..Camera::default() },
        8,
        8,
    );
    let cfg = RefConfig { spp: 128, threads: 4, ..RefConfig::default() };

    let envs = [
        ("constant", RefEnvironment::Constant([1000.0; 3])),
        (
            "equirect",
            RefEnvironment::Equirect(RefEquirect { width: 64, height: 32, texels: vec![[1000.0; 3]; 64 * 32] }),
        ),
        ("function", RefEnvironment::Function(Arc::new(|_| [1000.0; 3]))),
    ];
    let mut means = Vec::new();
    for (name, env) in envs {
        let mut s = base_scene.clone();
        s.sky = RefSky { sun: None, environment: env };
        let img = render_reference(&s, &cam, RefCrop::full(8, 8), &cfg).expect("render env");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let m = mean_radiance(&img)[0];
        assert!(rel_err(m, 500.0) <= 0.015, "{name}: mean {m} not within 1.5% of 500");
        means.push((name, m));
    }
    for i in 0..means.len() {
        for j in (i + 1)..means.len() {
            assert!(
                rel_err(means[i].1, means[j].1) <= 0.02,
                "{} ({}) vs {} ({}) differ by > 2%",
                means[i].0,
                means[i].1,
                means[j].0,
                means[j].1
            );
        }
    }
}

#[test]
fn mesh_hits_and_shadows() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let elev = 60.0_f32.to_radians();
    // Sun toward +x, so a box centred at x=0.65 casts a shadow toward -x (around x=0.35..0.55).
    let sun_dir = norm3([elev.cos(), 0.0, elev.sin()]);
    let sun = RefSun::from_illuminance(sun_dir, 0.00465, 100_000.0, [1.0, 1.0, 1.0]);

    let tris = make_box_tris([-0.12, -0.12, 0.0], [0.12, 0.12, 0.4]);
    let bvh = build_bvh(&tris);
    let build_frame = |flags: u32| -> MeshGpuFrame {
        let mut frame = MeshGpuFrame::new();
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        frame.instances.push(make_gpu_mesh_inst_tilted(
            centre,
            [0.65, 0.5, 0.0],
            0.0,
            MeshTilt::NONE,
            1.0,
            false,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            0,
            flags,
        ));
        frame
    };

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.6],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 45.0_f32.to_radians(),
            ..Camera::default()
        },
        32,
        32,
    );
    let cfg = RefConfig { spp: 8, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let render_with = |frame: &MeshGpuFrame| {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.meshes = Some(RefMeshes::from_frame(frame));
        let img = render_reference(&scene, &cam, RefCrop::full(32, 32), &cfg).expect("render mesh shadow");
        assert_eq!(img.stats.nonfinite_samples, 0);
        img
    };

    let f_opaque = build_frame(0);
    let img_opaque = render_with(&f_opaque);
    let exp_lit = 0.5 / PI * 100_000.0 * elev.sin();

    // Find a shadowed floor pixel, a lit floor pixel, and a box pixel from the opaque render.
    let shadow_idx = img_opaque
        .aov
        .iter()
        .enumerate()
        .find(|&(i, a)| a.surf == 2 && img_opaque.radiance[i][0] < 1.0e-6 * exp_lit)
        .map(|(i, _)| i)
        .expect("must have at least one shadowed floor pixel");
    let lit_idx = img_opaque
        .aov
        .iter()
        .enumerate()
        .find(|&(i, a)| a.surf == 2 && rel_err(img_opaque.radiance[i][0], exp_lit) <= 0.005)
        .map(|(i, _)| i)
        .expect("must have at least one lit floor pixel matching cosine law");
    let box_idx = img_opaque
        .aov
        .iter()
        .enumerate()
        .find(|&(_, a)| a.surf == 11)
        .map(|(i, _)| i)
        .expect("camera must see opaque box");
    assert!(img_opaque.radiance[shadow_idx][0] < 1.0e-6 * img_opaque.radiance[lit_idx][0]);

    let f_no_shadow = build_frame(INST_FLAG_NO_SHADOW);
    let img_no_shadow = render_with(&f_no_shadow);
    assert!(
        rel_err(img_no_shadow.radiance[shadow_idx][0], exp_lit) <= 0.01,
        "NO_SHADOW pixel should be lit: {} vs {exp_lit}",
        img_no_shadow.radiance[shadow_idx][0]
    );

    let f_shadow_only = build_frame(INST_FLAG_SHADOW_ONLY);
    let img_shadow_only = render_with(&f_shadow_only);
    assert_eq!(img_shadow_only.aov[box_idx].surf, 2, "SHADOW_ONLY box should be invisible to camera");
    assert!(
        img_shadow_only.radiance[shadow_idx][0] < 1.0e-6 * exp_lit,
        "SHADOW_ONLY box must still cast shadow, got {}",
        img_shadow_only.radiance[shadow_idx][0]
    );
}

#[test]
fn alpha_cutout_shadow_uses_level_zero() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let elev = 45.0_f32.to_radians();
    // Sun from +x; vertical card in y-z plane at x=0.5 casts shadow onto floor x < 0.5.
    let sun_dir = norm3([elev.cos(), 0.0, elev.sin()]);
    let sun = RefSun::from_illuminance(sun_dir, 0.00465, 100_000.0, [1.0, 1.0, 1.0]);

    let side = MESH_TEX_SIZE as usize;
    let mut tex = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let o = (y * side + x) * 4;
            tex[o] = 255;
            tex[o + 1] = 255;
            tex[o + 2] = 255;
            // Left half (u < 0.5) transparent, right half (u >= 0.5) opaque.
            tex[o + 3] = if x < side / 2 { 0 } else { 255 };
        }
    }

    // Vertical card at x = 0, y in [-0.35, 0.35], z in [0.0, 0.6]; u runs along +y.
    let p0 = [0.0, -0.35, 0.0];
    let p1 = [0.0, 0.35, 0.0];
    let p2 = [0.0, 0.35, 0.6];
    let p3 = [0.0, -0.35, 0.6];
    let tris = vec![
        make_tri(p0, p1, p2, [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], 0, 0.5),
        make_tri(p0, p2, p3, [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], 0, 0.5),
    ];
    let bvh = build_bvh(&tris);
    let mut frame = MeshGpuFrame::new();
    let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
    frame.instances.push(make_gpu_mesh_inst_tilted(
        centre,
        [0.55, 0.5, 0.0],
        0.0,
        MeshTilt::NONE,
        1.0,
        false,
        root,
        count,
        0,
        bvh.aabb_min,
        bvh.aabb_max,
        0,
        0,
    ));

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
    scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
    scene.meshes = Some(RefMeshes::from_frame(&frame));
    scene.textures = RefTextures { small: vec![&tex], large: Vec::new(), huge: Vec::new() };

    let exp_lit = 0.5 / PI * 100_000.0 * elev.sin();
    let sample_floor_at = |x: f32, y: f32| -> f32 {
        let cam = RefCamera::new(
            Camera {
                cell: centre,
                pos: [x, y, 1.0],
                yaw: 0.0,
                pitch: -FRAC_PI_2,
                fov_y: 2.0_f32.to_radians(),
                ..Camera::default()
            },
            4,
            4,
        );
        let cfg =
            RefConfig { spp: 8, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render cutout shadow");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)[0]
    };

    // Card is at x=0.55, y in [0.15, 0.85], z in [0, 0.6]. With sun at 45 deg toward +x,
    // floor at x = 0.30 projects through the card at z = 0.25.
    // y = 0.30 -> u < 0.5 (transparent left half); y = 0.70 -> u > 0.5 (opaque right half).
    let under_transparent = sample_floor_at(0.30, 0.30);
    let under_opaque = sample_floor_at(0.30, 0.70);
    assert!(rel_err(under_transparent, exp_lit) <= 0.01, "transparent half: {under_transparent} vs {exp_lit}");
    assert!(under_opaque < 1.0e-6 * exp_lit, "opaque half must be dark, got {under_opaque}");
}

#[test]
fn walk_matches_cpu_twin() {
    for id in [FixtureId::Portals, FixtureId::Meshes] {
        let f = fixture(id);
        let small: Vec<&[u8]> = f.registry.mesh_textures.iter().map(AsRef::as_ref).collect();
        let mut scene = RefScene::new(&f.world).with_all_materials(RefConstMaterial::lambert(0.5));
        if !f.meshes.instances.is_empty() {
            scene.meshes = Some(RefMeshes::from_frame(&f.meshes));
        }
        // Match `trace_primary_with_meshes`, which reads only 256-class layers.
        scene.textures = RefTextures { small, large: Vec::new(), huge: Vec::new() };

        let cam = RefCamera::new(f.camera, 64, 36);
        let cfg = RefConfig {
            spp: 1,
            pixel_filter: PixelFilter::Centre,
            primary_range: PARITY_RANGE,
            max_portal_steps: PARITY_MAX_STEPS,
            threads: 4,
            ..RefConfig::default()
        };
        let img = render_reference(&scene, &cam, RefCrop::full(64, 36), &cfg).expect("render twin check");
        assert_eq!(img.stats.nonfinite_samples, 0);

        let mut mismatches = 0usize;
        let total = (64 * 36) as usize;
        for py in 0..36u32 {
            for px in 0..64u32 {
                let d = cam.ray_dir(px as f32 + 0.5, py as f32 + 0.5);
                let twin = trace_primary_with_meshes(
                    &f.world,
                    &f.meshes,
                    &f.registry.mesh_textures,
                    f.camera.cell,
                    f.camera.pos,
                    d,
                    PARITY_RANGE,
                );
                let aov = img.aov[(py * 64 + px) as usize];
                let twin_mesh = twin.mesh.map(|m| (m.inst_idx, m.tri_idx));
                let t_ok = (aov.t - twin.t).abs() <= 1.0e-4 * twin.t.max(1.0);
                let ok = aov.surf == twin.surf && aov.cell == twin.cell && aov.mesh == twin_mesh && t_ok;
                if !ok {
                    if mismatches < 10 {
                        eprintln!(
                            "mismatch {} ({px},{py}): ref=(surf={} cell={} t={} mesh={:?}) twin=(surf={} cell={} t={} mesh={:?})",
                            id.name(),
                            aov.surf,
                            aov.cell,
                            aov.t,
                            aov.mesh,
                            twin.surf,
                            twin.cell,
                            twin.t,
                            twin_mesh
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        let agree = 1.0 - (mismatches as f64 / total as f64);
        assert!(agree >= 0.999, "{}: agreement {:.4}% ({mismatches}/{total} mismatches)", id.name(), agree * 100.0);
    }
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let f = fixture(FixtureId::Portals);
    let mut scene = RefScene::new(&f.world).with_all_materials(RefConstMaterial::lambert(0.5));
    for dl in &f.dynamic_lights {
        scene.lights.push(RefLight::point(
            dl.cell,
            dl.pos,
            [
                dl.color[0] * dl.intensity,
                dl.color[1] * dl.intensity,
                dl.color[2] * dl.intensity,
            ],
        ));
    }
    // Also place point lights at lit cells so portal-unfolded NEE is exercised.
    for id in 0..f.world.len() as u32 {
        if f.world.cell(id).light.lit() {
            scene.lights.push(RefLight::point(id, [0.5, 0.5, 1.4], [50.0, 48.0, 44.0]));
        }
    }

    let cam = RefCamera::new(f.camera, 64, 36);
    let crop = RefCrop { x: 16, y: 8, w: 24, h: 16 };
    let base_cfg = RefConfig { spp: 8, seed: 1, threads: 1, ..RefConfig::default() };
    let img1 = render_reference(&scene, &cam, crop, &base_cfg).expect("threads=1");
    let img3 = render_reference(&scene, &cam, crop, &RefConfig { threads: 3, ..base_cfg }).expect("threads=3");
    let img8 = render_reference(&scene, &cam, crop, &RefConfig { threads: 8, ..base_cfg }).expect("threads=8");

    assert_eq!(img1.stats.nonfinite_samples, 0);
    for other in [&img3, &img8] {
        assert_eq!(
            bytemuck::cast_slice::<[f32; 3], u8>(&img1.radiance),
            bytemuck::cast_slice::<[f32; 3], u8>(&other.radiance)
        );
        assert_eq!(bytemuck::cast_slice::<f32, u8>(&img1.variance), bytemuck::cast_slice::<f32, u8>(&other.variance));
        assert_eq!(img1.aov, other.aov);
        let mut s1 = img1.stats;
        let mut s2 = other.stats;
        s1.millis = 0.0;
        s2.millis = 0.0;
        assert_eq!(s1, s2);
    }

    let img_seed2 =
        render_reference(&scene, &cam, crop, &RefConfig { seed: 2, threads: 4, ..base_cfg }).expect("seed2");
    assert_ne!(
        bytemuck::cast_slice::<[f32; 3], u8>(&img1.radiance),
        bytemuck::cast_slice::<[f32; 3], u8>(&img_seed2.radiance)
    );

    let sub = RefCrop { x: crop.x + 5, y: crop.y + 3, w: 10, h: 7 };
    let img_sub = render_reference(&scene, &cam, sub, &RefConfig { threads: 4, ..base_cfg }).expect("subcrop");
    for sy in 0..sub.h {
        for sx in 0..sub.w {
            let fi = ((sy + 3) * crop.w + (sx + 5)) as usize;
            let si = (sy * sub.w + sx) as usize;
            assert_eq!(img_sub.radiance[si].map(f32::to_bits), img1.radiance[fi].map(f32::to_bits));
            assert_eq!(img_sub.variance[si].to_bits(), img1.variance[fi].to_bits());
            assert_eq!(img_sub.aov[si], img1.aov[fi]);
        }
    }
}

#[test]
fn bad_input_is_rejected() {
    let mut b = WorldBuilder::new();
    b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.5));
    let cam = RefCamera::new(Camera::default(), 16, 9);
    let crop = RefCrop::full(16, 9);
    let cfg = RefConfig { spp: 1, threads: 1, ..RefConfig::default() };

    let err = render_reference(&scene, &cam, crop, &RefConfig { spp: 0, ..cfg }).unwrap_err();
    assert!(err.contains("spp"), "expected 'spp' in: {err}");

    let err = render_reference(&scene, &cam, RefCrop { x: 10, y: 0, w: 10, h: 9 }, &cfg).unwrap_err();
    assert!(err.contains("crop"), "expected 'crop' in: {err}");

    let bad_cam = RefCamera::new(Camera { cell: 99, ..Camera::default() }, 16, 9);
    let err = render_reference(&scene, &bad_cam, crop, &cfg).unwrap_err();
    assert!(err.contains("cell"), "expected 'cell' in: {err}");

    let mut bad_light = scene.clone();
    bad_light.lights.push(RefLight::point(0, [0.5, 0.5, 0.5], [f32::NAN, 1.0, 1.0]));
    let err = render_reference(&bad_light, &cam, crop, &cfg).unwrap_err();
    assert!(err.contains("intensity"), "expected 'intensity' in: {err}");

    let mut bad_sun = scene.clone();
    bad_sun.sky.sun = Some(RefSun { dir_root: [0.0, 0.0, 1.0], angular_radius: 0.0, radiance: [1.0; 3] });
    let err = render_reference(&bad_sun, &cam, crop, &cfg).unwrap_err();
    assert!(err.contains("angular_radius"), "expected 'angular_radius' in: {err}");

    let mut bad_eq = scene.clone();
    bad_eq.sky.environment = RefEnvironment::Equirect(RefEquirect { width: 3, height: 2, texels: vec![[1.0; 3]; 5] });
    let err = render_reference(&bad_eq, &cam, crop, &cfg).unwrap_err();
    assert!(err.contains("equirect"), "expected 'equirect' in: {err}");

    let empty_world = WorldBuilder::new().finish(LevelMeta::default());
    let empty_scene = RefScene::new(&empty_world);
    let err = render_reference(&empty_scene, &cam, crop, &cfg).unwrap_err();
    assert!(err.contains("world"), "expected 'world' in: {err}");
}

#[test]
fn fixtures_render_without_nonfinite_values() {
    for id in ALL_FIXTURES {
        let f = fixture(id);
        let small: Vec<&[u8]> = f.registry.mesh_textures.iter().map(AsRef::as_ref).collect();
        let large: Vec<&[u8]> = f.registry.large_mesh_textures.iter().map(AsRef::as_ref).collect();
        let mut scene = RefScene::new(&f.world).with_all_materials(RefConstMaterial::lambert(0.5));
        if !f.meshes.instances.is_empty() {
            scene.meshes = Some(RefMeshes::from_frame(&f.meshes));
        }
        scene.textures = RefTextures { small, large, huge: Vec::new() };
        if f.sky.enabled {
            let sun = RefSun::from_illuminance(
                norm3(f.sky.sun_dir),
                f.sky.sun_angular_radius,
                f.sky.sun_illuminance_lux,
                f.sky.sun_color,
            );
            scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Constant([100.0; 3]) };
        }
        let cam = RefCamera::new(f.camera, 32, 18);
        let cfg = RefConfig { spp: 4, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(32, 18), &cfg).expect("render fixture");
        assert_eq!(img.stats.nonfinite_samples, 0, "fixture {}", id.name());
        for (i, px) in img.radiance.iter().enumerate() {
            assert!(
                px[0].is_finite() && px[1].is_finite() && px[2].is_finite(),
                "fixture {} pixel {i} non-finite: {px:?}",
                id.name()
            );
        }
    }
}

#[test]
#[ignore]
fn reference_throughput() {
    let out_dir = std::env::var("MANIFOLD_R74A_OUT").ok();
    for id in [FixtureId::CourtyardSun, FixtureId::Meshes, FixtureId::Portals] {
        let f = fixture(id);
        let small: Vec<&[u8]> = f.registry.mesh_textures.iter().map(AsRef::as_ref).collect();
        let large: Vec<&[u8]> = f.registry.large_mesh_textures.iter().map(AsRef::as_ref).collect();
        let mut scene = RefScene::new(&f.world).with_all_materials(RefConstMaterial::lambert(0.5));
        if !f.meshes.instances.is_empty() {
            scene.meshes = Some(RefMeshes::from_frame(&f.meshes));
        }
        scene.textures = RefTextures { small, large, huge: Vec::new() };
        if f.sky.enabled {
            let sun = RefSun::from_illuminance(
                norm3(f.sky.sun_dir),
                f.sky.sun_angular_radius,
                f.sky.sun_illuminance_lux,
                f.sky.sun_color,
            );
            scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Constant([4000.0, 5200.0, 7000.0]) };
        } else {
            for cid in 0..f.world.len() as u32 {
                if f.world.cell(cid).light.lit() {
                    scene.lights.push(RefLight::point(cid, [0.5, 0.5, 1.4], [120.0, 112.0, 98.0]));
                }
            }
        }

        let cam = RefCamera::new(f.camera, 160, 90);
        let crop = RefCrop::full(160, 90);

        if matches!(id, FixtureId::CourtyardSun | FixtureId::Meshes) {
            for threads in [1usize, 0usize] {
                let cfg = RefConfig { spp: 64, threads, ..RefConfig::default() };
                let img = render_reference(&scene, &cam, crop, &cfg).expect("throughput render");
                let rps = img.stats.rays as f64 / (img.stats.millis / 1000.0).max(1.0e-9);
                let s256 = (img.stats.millis / 1000.0) * 4.0;
                let s1024 = (img.stats.millis / 1000.0) * 16.0;
                let label = if threads == 1 { "1 thread" } else { "all threads" };
                eprintln!(
                    "{} ({label}): 160x90 @ 64 spp -> {:.1} ms, {} rays ({:.2}M rays/s); est 256 spp = {:.2} s, 1024 spp = {:.2} s",
                    id.name(),
                    img.stats.millis,
                    img.stats.rays,
                    rps / 1.0e6,
                    s256,
                    s1024
                );
                if threads == 0
                    && let Some(ref dir) = out_dir
                {
                    write_tonemapped_png(dir, &format!("r74a_{}.png", id.name()), &img);
                }
            }
        } else if let Some(ref dir) = out_dir {
            let cfg = RefConfig { spp: 64, threads: 0, ..RefConfig::default() };
            let img = render_reference(&scene, &cam, crop, &cfg).expect("portals preview");
            write_tonemapped_png(dir, "r74a_portals.png", &img);
        }
    }
}

fn write_tonemapped_png(dir: &str, name: &str, img: &manifold_render::reference::RefImage) {
    let mean_l: f64 =
        img.radiance.iter().map(|c| f64::from(luminance(*c))).sum::<f64>() / img.radiance.len().max(1) as f64;
    let inv = if mean_l > 1.0e-6 { (0.5 / mean_l) as f32 } else { 1.0 };
    let mut atlas = manifold_assets::AtlasImage::new(img.crop.w, img.crop.h);
    for y in 0..img.crop.h {
        for x in 0..img.crop.w {
            let c = img.radiance[(y * img.crop.w + x) as usize];
            let tm = |v: f32| {
                let s = (v * inv).max(0.0);
                let m = s / (1.0 + s);
                (manifold_assets::math::linear_to_srgb(m) * 255.0).round().clamp(0.0, 255.0) as u8
            };
            atlas.set_px(x as i32, y as i32, [tm(c[0]), tm(c[1]), tm(c[2]), 255]);
        }
    }
    let _ = std::fs::create_dir_all(dir);
    let png = atlas.encode_png().expect("encode png");
    let path = std::path::Path::new(dir).join(name);
    std::fs::write(&path, png).expect("write png");
    eprintln!("wrote {}", path.display());
}
