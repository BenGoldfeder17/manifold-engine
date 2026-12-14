//! CPU-only integration tests for area/spot lights with MIS, smooth thin/solid glass with
//! Beer-Lambert absorption, and two-sided translucent leaves (`manifold_render::reference`).

use manifold_assets::math::{linear_to_srgb, oct_encode_snorm16, pack_rgba_f32, pack_rough_emit, pack_tri_material};
use manifold_assets::{
    GpuMeshMaterial, GpuMeshTri, MESH_MAT_THIN, MESH_MAT_TRANSLUCENCY_SHIFT, MESH_MAT_TRANSLUCENT_FOLIAGE,
    MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE, MeshGpuFrame, MeshTilt, NO_MESH_TEX, TRI_MATERIAL_SHIFT,
    append_bvh_to_frame, build_bvh, make_gpu_mesh_inst_tilted,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CELL_METERS, mat};
use manifold_core::topo::xf_of;
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, World};
use manifold_render::reference::{
    LightSampling, PixelFilter, RefCamera, RefConfig, RefConstMaterial, RefCrop, RefEnvironment, RefImage, RefLight,
    RefMeshes, RefScene, RefSky, RefSun, SolidGlassShadows, luminance, render_reference,
};
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn rel_err(actual: f32, expected: f32) -> f32 {
    (actual - expected).abs() / expected.abs().max(1.0e-9)
}

fn mean_radiance(img: &RefImage) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    for p in &img.radiance {
        sum[0] += f64::from(p[0]);
        sum[1] += f64::from(p[1]);
        sum[2] += f64::from(p[2]);
    }
    let inv = 1.0 / img.radiance.len().max(1) as f64;
    [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
}

fn pack_linear_rgba(lin: [f32; 3]) -> u32 {
    pack_rgba_f32([linear_to_srgb(lin[0]), linear_to_srgb(lin[1]), linear_to_srgb(lin[2]), 1.0])
}

fn make_tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], rgba_linear: [f32; 3], mat_id: u32) -> GpuMeshTri {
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
        tex_layer: NO_MESH_TEX,
        e1,
        rgba: pack_linear_rgba(rgba_linear),
        e2,
        rough_emit: pack_rough_emit(0.5, 0.0),
        normals: [oct, oct, oct],
        material: pack_tri_material(0.0, 0.0) | (mat_id << TRI_MATERIAL_SHIFT),
        uv01: [0.0, 0.0, 1.0, 0.0],
        uv2: [1.0, 1.0, 0.0, 0.0],
    }
}

fn make_quad_tris(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    rgba_linear: [f32; 3],
    mat_id: u32,
) -> Vec<GpuMeshTri> {
    vec![
        make_tri(p0, p1, p2, rgba_linear, mat_id),
        make_tri(p0, p2, p3, rgba_linear, mat_id),
    ]
}

/// Outward CCW closed axis-aligned box `[lo, hi]`.
fn make_box_tris(lo: [f32; 3], hi: [f32; 3], rgba_linear: [f32; 3], mat_id: u32) -> Vec<GpuMeshTri> {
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
    let mut tris = Vec::with_capacity(12);
    for f in faces {
        tris.push(make_tri(f[0], f[1], f[2], rgba_linear, mat_id));
        tris.push(make_tri(f[0], f[2], f[3], rgba_linear, mat_id));
    }
    tris
}

fn add_mesh_to_frame(frame: &mut MeshGpuFrame, cell: u32, tris: Vec<GpuMeshTri>) {
    let bvh = build_bvh(&tris);
    let (root, count) = append_bvh_to_frame(frame, &bvh);
    let inst = make_gpu_mesh_inst_tilted(
        cell,
        [0.0, 0.0, 0.0],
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
    );
    frame.instances.push(inst);
}

fn glass_material(
    thin: bool,
    transmission: f32,
    ior: f32,
    att_color: Option<[f32; 3]>,
    att_dist_m: f32,
) -> GpuMeshMaterial {
    let t_u8 = (transmission.clamp(0.0, 1.0) * 255.0).round() as u32;
    let flags0 = MESH_MAT_TRANSMISSIVE | if thin { MESH_MAT_THIN } else { 0 };
    let flags1 = t_u8 << MESH_MAT_TRANSMISSION_SHIFT;
    let (flags2, flags3) = match att_color {
        Some(c) => (pack_rgba_f32([c[0], c[1], c[2], 1.0]), att_dist_m.to_bits()),
        None => (0, 0),
    };
    GpuMeshMaterial {
        layers: [NO_MESH_TEX; 4],
        emissive: [0.0, 0.0, 0.0, 1.0],
        params: [0.0, 0.0, 1.0, ior],
        flags: [flags0, flags1, flags2, flags3],
    }
}

fn translucent_material(translucency: f32) -> GpuMeshMaterial {
    let tr_u8 = (translucency.clamp(0.0, 1.0) * 255.0).round() as u32;
    GpuMeshMaterial {
        layers: [NO_MESH_TEX; 4],
        emissive: [0.0, 0.0, 0.0, 1.0],
        params: [0.9, 0.0, 1.0, 1.5],
        flags: [
            if tr_u8 > 0 { MESH_MAT_TRANSLUCENT_FOLIAGE } else { 0 },
            tr_u8 << MESH_MAT_TRANSLUCENCY_SHIFT,
            0,
            0,
        ],
    }
}

fn build_open_courtyard(n: u32, ceil_h: f32) -> (World, u32) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(n, n, 0.0, ceil_h, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let centre = p.at(n / 2, n / 2);
    (b.finish(LevelMeta::default()), centre)
}

fn corner_form_factor(x: f64, y: f64) -> f64 {
    let sx = (1.0 + x * x).sqrt();
    let sy = (1.0 + y * y).sqrt();
    (1.0 / (2.0 * std::f64::consts::PI)) * ((x / sx) * (y / sx).atan() + (y / sy) * (x / sy).atan())
}

#[test]
fn rect_light_matches_form_factor() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 5.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let centre = p.at(2, 2);

    let a = 0.25f32;
    let l_emit = 1000.0f32;
    for h in [0.5f32, 1.0, 3.0] {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        // half_u x half_v = (a, 0, 0) x (0, -a, 0) = (0, 0, -a^2) -> downward front normal.
        scene.lights.push(RefLight::rect(centre, [0.5, 0.5, h], [a, 0.0, 0.0], [0.0, -a, 0.0], [l_emit; 3], false));
        let cam = RefCamera::new(
            Camera {
                cell: centre,
                pos: [0.5, 0.5, 0.35],
                yaw: 0.0,
                pitch: -FRAC_PI_2,
                fov_y: 2.0_f32.to_radians(),
                ..Camera::default()
            },
            4,
            4,
        );
        let cfg = RefConfig { spp: 256, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render rect light");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let got = mean_radiance(&img)[0];
        let f_corner = corner_form_factor(f64::from(a / h), f64::from(a / h));
        let expected = (0.5 / std::f64::consts::PI * 4.0 * std::f64::consts::PI * f64::from(l_emit) * f_corner) as f32;
        assert!(
            rel_err(got, expected) <= 0.01,
            "rect h={h}: got {got:.4} vs expected {expected:.4} (rel {:.4})",
            rel_err(got, expected)
        );
    }
}

#[test]
fn disc_and_sphere_lights_on_axis() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 5.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let centre = p.at(2, 2);

    let l_emit = 1000.0f32;
    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 0.35],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 2.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );
    let cfg = RefConfig { spp: 256, threads: 4, ..RefConfig::default() };

    // Disc light: E = pi * L * R^2 / (R^2 + h^2).
    let r_disc = 0.25f32;
    for h in [0.5f32, 1.5] {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.lights.push(RefLight::disc(centre, [0.5, 0.5, h], [0.0, 0.0, -1.0], r_disc, [l_emit; 3], false));
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render disc");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let got = mean_radiance(&img)[0];
        let expected = 0.5 / PI * (PI * l_emit * r_disc * r_disc / (r_disc * r_disc + h * h));
        assert!(
            rel_err(got, expected) <= 0.01,
            "disc h={h}: got {got:.4} vs expected {expected:.4} (rel {:.4})",
            rel_err(got, expected)
        );
    }

    // Sphere light: E = pi * L * (R / d)^2.
    let r_sphere = 0.20f32;
    for d in [0.7f32, 1.5] {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.lights.push(RefLight::sphere(centre, [0.5, 0.5, d], r_sphere, [l_emit; 3]));
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render sphere");
        assert_eq!(img.stats.nonfinite_samples, 0);
        let got = mean_radiance(&img)[0];
        let expected = 0.5 / PI * (PI * l_emit * (r_sphere / d).powi(2));
        assert!(
            rel_err(got, expected) <= 0.01,
            "sphere d={d}: got {got:.4} vs expected {expected:.4} (rel {:.4})",
            rel_err(got, expected)
        );
    }
}

#[test]
fn spot_light_profile() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let centre = p.at(2, 2);

    let h = 1.0f32;
    let intensity = 50.0f32;
    let cos_inner = 20.0_f32.to_radians().cos();
    let cos_outer = 40.0_f32.to_radians().cos();

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
    scene.lights.push(RefLight::spot(centre, [0.5, 0.5, h], [0.0, 0.0, -1.0], [intensity; 3], cos_inner, cos_outer));

    let measure_at = |dx: f32| -> f32 {
        let gx = 2.5 + dx;
        let cx = gx.floor() as u32;
        let lx = gx - cx as f32;
        let cam = RefCamera::new(
            Camera {
                cell: p.at(cx, 2),
                pos: [lx, 0.5, 0.4],
                yaw: 0.0,
                pitch: -FRAC_PI_2,
                fov_y: 0.5_f32.to_radians(),
                ..Camera::default()
            },
            4,
            4,
        );
        let cfg = RefConfig { spp: 4, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render spot");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)[0]
    };

    let point_at_angle = |theta: f32| -> f32 {
        let cos_t = theta.cos();
        let dist_m = (h / cos_t) * CELL_METERS;
        0.5 / PI * (intensity / (dist_m * dist_m)) * cos_t
    };

    // 1. Inside inner cone (10 deg < 20 deg): matches point formula within 0.2%.
    let th_in = 10.0_f32.to_radians();
    let got_in = measure_at(h * th_in.tan());
    let exp_in = point_at_angle(th_in);
    assert!(rel_err(got_in, exp_in) <= 0.002, "inner: {got_in} vs {exp_in}");

    // 2. Halfway between cones (30 deg): matches Hermite smoothstep within 0.5% of point value.
    let th_mid = 30.0_f32.to_radians();
    let got_mid = measure_at(h * th_mid.tan());
    let pt_mid = point_at_angle(th_mid);
    let t = ((th_mid.cos() - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    let exp_mid = pt_mid * smooth;
    assert!((got_mid - exp_mid).abs() <= 0.005 * pt_mid, "mid: {got_mid} vs {exp_mid} (pt {pt_mid})");

    // 3. Outside outer cone (50 deg > 40 deg): below 1e-6.
    let th_out = 50.0_f32.to_radians();
    let got_out = measure_at(h * th_out.tan());
    assert!(got_out < 1.0e-6, "outside cone leaked {got_out}");
}

#[test]
fn visible_rect_light_counts_once() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(5, 5, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::physical([1.0, 1.0, 1.0], 0.3, 1.0));
    let l_rad = [200.0f32, 150.0, 100.0];
    // Camera at (1.95, 2.5, 0.6) looks down at floor around (2.5, 2.5, 0.0); mirror reflection passes
    // through (3.5, 2.5, 1.1) = cell (3, 2) [0.5, 0.5, 1.1].
    scene.lights.push(RefLight::rect(p.at(3, 2), [0.5, 0.5, 1.1], [0.35, 0.0, 0.0], [0.0, -0.35, 0.0], l_rad, false));

    // Specular reflection on the metallic floor: compare Mis, NeeOnly, BsdfOnly.
    let cam_floor = RefCamera::new(
        Camera {
            cell: p.at(1, 2),
            pos: [0.95, 0.5, 0.6],
            yaw: 0.0,
            pitch: -0.82,
            fov_y: 20.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let run = |mode: LightSampling| {
        let cfg = RefConfig { spp: 256, light_sampling: mode, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam_floor, RefCrop::full(8, 8), &cfg).expect("render mis mode");
        assert_eq!(img.stats.nonfinite_samples, 0);
        (mean_radiance(&img), img.stats)
    };
    let (m_mis, st_mis) = run(LightSampling::Mis);
    let (m_nee, _) = run(LightSampling::NeeOnly);
    let (m_bsdf, st_bsdf) = run(LightSampling::BsdfOnly);
    assert!(st_mis.light_hits > 0 && st_bsdf.light_hits > 0, "expected visible light hits");
    for ch in 0..3 {
        assert!(m_mis[ch] > 1.0, "expected bright reflection on channel {ch}, got {}", m_mis[ch]);
        assert!(rel_err(m_nee[ch], m_mis[ch]) <= 0.03, "ch {ch}: NeeOnly {} vs Mis {}", m_nee[ch], m_mis[ch]);
        assert!(rel_err(m_bsdf[ch], m_mis[ch]) <= 0.03, "ch {ch}: BsdfOnly {} vs Mis {}", m_bsdf[ch], m_mis[ch]);
    }

    // Direct camera view of front side reads L exactly; back side (one-sided) reads 0.
    let cam_front = RefCamera::new(
        Camera {
            cell: p.at(3, 2),
            pos: [0.5, 0.5, 0.5],
            yaw: 0.0,
            pitch: FRAC_PI_2,
            fov_y: 4.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );
    let cam_back = RefCamera::new(
        Camera {
            cell: p.at(3, 2),
            pos: [0.5, 0.5, 1.8],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 4.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );
    let cfg_cam = RefConfig { spp: 4, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
    let front_img = render_reference(&scene, &cam_front, RefCrop::full(4, 4), &cfg_cam).expect("front view");
    let back_img = render_reference(&scene, &cam_back, RefCrop::full(4, 4), &cfg_cam).expect("back view");
    let front_px = mean_radiance(&front_img);
    let back_px = mean_radiance(&back_img);
    for ch in 0..3 {
        assert!((front_px[ch] - l_rad[ch]).abs() <= 1.0e-4, "front[{ch}] = {} vs {}", front_px[ch], l_rad[ch]);
        assert!(back_px[ch] < 1.0e-6, "one-sided back[{ch}] = {}", back_px[ch]);
    }
}

#[test]
fn area_light_through_portals() {
    let centre_unfolded = [1.45f32, 0.62, 0.9];
    let hu_unfolded = [0.18f32, 0.04, 0.0];
    let hv_unfolded = [0.02f32, -0.18, 0.0]; // cross ~ (0, 0, -0.0332) -> downward

    let run_case = |to_edge: u8, flip: bool, kind: EdgeKind| -> [f32; 3] {
        let mut b = WorldBuilder::new();
        let p0 = b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        let p1 = b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        let (c0, c1) = (p0.at(0, 0), p1.at(0, 0));
        b.link_ex(c0, 0, c1, to_edge, kind, flip, 0.0);
        let world = b.finish(LevelMeta::default());
        let edge = &world.cell(c0).edges[0];
        let x = xf_of(0, edge);
        let centre_c1 = x.point3(centre_unfolded);
        let hu_c1 = x.dir3(hu_unfolded);
        let hv_raw = x.dir3(hv_unfolded);
        // Under a reflection (flip), negate one half vector so the parallelogram is identical and
        // `half_u x half_v` still maps to `x.dir3(front_unfolded)` (downward).
        let hv_c1 = if flip { [-hv_raw[0], -hv_raw[1], -hv_raw[2]] } else { hv_raw };

        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        scene.lights.push(RefLight::rect(c1, centre_c1, hu_c1, hv_c1, [800.0; 3], false));

        let cam =
            RefCamera::new(Camera { cell: c0, pos: [0.3, 0.5, 1.1], yaw: 0.0, pitch: -0.9, ..Camera::default() }, 8, 8);
        let cfg = RefConfig { spp: 256, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render portal rect");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)
    };

    let euc = run_case(2, false, EdgeKind::Open);
    let rot = run_case(3, false, EdgeKind::Open);
    let mir = run_case(2, true, EdgeKind::Open);
    let wall = run_case(2, false, EdgeKind::Wall);

    assert!(euc[0] > 1.0, "expected lit floor through portal, got {}", euc[0]);
    assert!(rel_err(rot[0], euc[0]) <= 0.01, "rot {} vs euc {}", rot[0], euc[0]);
    assert!(rel_err(mir[0], euc[0]) <= 0.01, "mir {} vs euc {}", mir[0], euc[0]);
    assert!(wall[0] < 1.0e-6, "walled portal leaked {}", wall[0]);
}

#[test]
fn thin_glass_transmits_straight() {
    let (world, centre) = build_open_courtyard(5, 4.0);
    let elev = 50.0_f32.to_radians();
    let sun_dir = norm3([elev.cos(), 0.0, elev.sin()]);
    let sun = RefSun::from_illuminance(sun_dir, 0.00465, 10_000.0, [1.0, 1.0, 1.0]);

    // Low floor albedo (0.05) keeps 1-bounce floor->pane-underside->floor reflection below 0.1%
    // while keeping multi-bounce active so any sun double-counting through the pane would fail.
    let mut base_scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    base_scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.05));
    base_scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };

    // Unshadowed baseline floor.
    let cam_below = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 0.3],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 4.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );
    let cfg_shadow = RefConfig { spp: 128, threads: 4, ..RefConfig::default() };
    let unshadowed =
        render_reference(&base_scene, &cam_below, RefCrop::full(4, 4), &cfg_shadow).expect("unshadowed floor");

    // Horizontal thin glass pane at z = 0.5 spanning almost all of cell `centre` (so the 50 deg
    // sun ray at x = 0.5 + 0.5 / tan(50 deg) = 0.9195 passes cleanly through it).
    let mats = vec![GpuMeshMaterial::default(), glass_material(true, 1.0, 1.5, None, 0.0)];
    let mut frame = MeshGpuFrame::default();
    let pane =
        make_quad_tris([0.02, 0.02, 0.5], [0.98, 0.02, 0.5], [0.98, 0.98, 0.5], [0.02, 0.98, 0.5], [1.0, 1.0, 1.0], 1);
    add_mesh_to_frame(&mut frame, centre, pane);

    let mut scene_pane = base_scene;
    scene_pane.meshes = Some(RefMeshes::from_frame(&frame));
    scene_pane.mesh_materials = &mats;
    let shadowed = render_reference(&scene_pane, &cam_below, RefCrop::full(4, 4), &cfg_shadow).expect("shadowed floor");
    assert_eq!(shadowed.stats.nonfinite_samples, 0);

    let u_val = mean_radiance(&unshadowed)[0];
    let s_val = mean_radiance(&shadowed)[0];
    let schlick_sun = 0.04 + 0.96 * (1.0 - elev.sin()).powi(5);
    let expected_shadow_ratio = 1.0 - schlick_sun;
    let got_shadow_ratio = s_val / u_val;
    assert!(
        rel_err(got_shadow_ratio, expected_shadow_ratio) <= 0.005,
        "thin glass shadow ratio {got_shadow_ratio:.5} vs expected {expected_shadow_ratio:.5}"
    );

    // Camera looking straight down through the thin pane sees floor * (1 - 0.04) within 1%.
    let cam_above = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.2],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 4.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg_view = RefConfig { spp: 256, threads: 4, ..RefConfig::default() };
    let through = render_reference(&scene_pane, &cam_above, RefCrop::full(8, 8), &cfg_view).expect("through pane");
    assert_eq!(through.stats.nonfinite_samples, 0);
    assert!(through.stats.glass_events > 0);
    let t_val = mean_radiance(&through)[0];
    let got_view_ratio = t_val / s_val;
    assert!(rel_err(got_view_ratio, 0.96) <= 0.01, "through-pane ratio {got_view_ratio:.5} vs expected 0.96");
}

#[test]
fn solid_glass_slab_beer_lambert() {
    let (world, centre) = build_open_courtyard(3, 3.0);
    let att_color = [0.5f32, 0.8, 1.0];
    let mats = vec![
        GpuMeshMaterial::default(),
        glass_material(false, 1.0, 1.5, Some(att_color), 1.0),
    ];

    // Closed solid box 0.5 cells (= 1.0 m) thick along +x.
    let mut frame = MeshGpuFrame::default();
    let slab = make_box_tris([0.25, 0.05, 0.05], [0.75, 0.95, 0.95], [1.0, 1.0, 1.0], 1);
    add_mesh_to_frame(&mut frame, centre, slab);

    // Constant environment 1000 behind the slab (+x), black behind the camera (-x) so front
    // reflection does not add background radiance.
    let env = RefEnvironment::Function(Arc::new(|d: [f32; 3]| if d[0] > 0.0 { [1000.0; 3] } else { [0.0; 3] }));

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.sky = RefSky { sun: None, environment: env };
    scene.meshes = Some(RefMeshes::from_frame(&frame));
    scene.mesh_materials = &mats;

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.05, 0.5, 0.5],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 2.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg = RefConfig { spp: 128, threads: 4, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render glass slab");
    assert_eq!(img.stats.nonfinite_samples, 0);
    assert!(img.stats.glass_events > 0);

    let got = mean_radiance(&img);
    let f0 = 0.04f32;
    for ch in 0..3 {
        let tau = att_color[ch];
        let expected = 1000.0 * (1.0 - f0).powi(2) * tau / (1.0 - f0 * f0 * tau * tau);
        assert!(
            rel_err(got[ch], expected) <= 0.01,
            "slab ch {ch}: got {:.4} vs expected {expected:.4} (rel {:.4})",
            got[ch],
            rel_err(got[ch], expected)
        );
    }
}

#[test]
fn solid_glass_shadow_modes() {
    let (world, centre) = build_open_courtyard(5, 4.0);
    let sun = RefSun::from_illuminance([0.0, 0.0, 1.0], 0.00465, 10_000.0, [1.0, 1.0, 1.0]);
    let att_color = [0.5f32, 0.8, 1.0];
    let mats = vec![
        GpuMeshMaterial::default(),
        glass_material(false, 1.0, 1.5, Some(att_color), 1.0),
    ];

    // Solid glass box 0.5 cells (1 m) tall hovering just above the floor so the camera can inspect
    // the shadowed floor beneath it.
    let mut frame = MeshGpuFrame::default();
    let box_tris = make_box_tris([0.1, 0.1, 0.12], [0.9, 0.9, 0.62], [1.0, 1.0, 1.0], 1);
    add_mesh_to_frame(&mut frame, centre, box_tris);

    let make_scene = |with_box: bool| {
        let mut s = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        s.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.5));
        s.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        if with_box {
            s.meshes = Some(RefMeshes::from_frame(&frame));
            s.mesh_materials = &mats;
        }
        s
    };

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 0.08],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 4.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );

    let cfg_direct = RefConfig {
        spp: 64,
        max_bounces: 0,
        solid_glass_shadows: SolidGlassShadows::Straight,
        threads: 4,
        ..RefConfig::default()
    };
    let unshadowed = mean_radiance(
        &render_reference(&make_scene(false), &cam, RefCrop::full(4, 4), &cfg_direct).expect("unshadowed"),
    );
    let straight_direct = mean_radiance(
        &render_reference(&make_scene(true), &cam, RefCrop::full(4, 4), &cfg_direct).expect("straight direct"),
    );

    let f0 = 0.04f32;
    for ch in 0..3 {
        let ratio = straight_direct[ch] / unshadowed[ch];
        let expected = (1.0 - f0).powi(2) * att_color[ch];
        assert!((0.3..=0.95).contains(&ratio), "ch {ch} ratio {ratio} outside [0.3, 0.95]");
        assert!(rel_err(ratio, expected) <= 0.02, "straight ch {ch}: ratio {ratio:.4} vs expected {expected:.4}");
    }

    // Verify no double counting in Straight mode with multi-bounce enabled (Lambert 0.1 floor keeps
    // glass-bottom interreflection < 0.4% while a broken caustic guard would double the sun).
    let mut s_mb = make_scene(true);
    s_mb.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.1));
    let mut s_mb_ref = make_scene(false);
    s_mb_ref.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.1));
    let cfg_mb = RefConfig {
        spp: 128,
        max_bounces: 16,
        solid_glass_shadows: SolidGlassShadows::Straight,
        threads: 4,
        ..RefConfig::default()
    };
    let mb_unsh = mean_radiance(&render_reference(&s_mb_ref, &cam, RefCrop::full(4, 4), &cfg_mb).expect("mb unsh"));
    let mb_sh = mean_radiance(&render_reference(&s_mb, &cam, RefCrop::full(4, 4), &cfg_mb).expect("mb sh"));
    for ch in 0..3 {
        let ratio = mb_sh[ch] / mb_unsh[ch];
        let expected = (1.0 - f0).powi(2) * att_color[ch];
        assert!(
            rel_err(ratio, expected) <= 0.02,
            "straight multi-bounce ch {ch}: ratio {ratio:.4} vs expected {expected:.4}"
        );
    }

    // Opaque mode blocks solid glass shadows (< 1e-3).
    let cfg_opaque = RefConfig {
        spp: 64,
        max_bounces: 0,
        solid_glass_shadows: SolidGlassShadows::Opaque,
        threads: 4,
        ..RefConfig::default()
    };
    let opaque = mean_radiance(
        &render_reference(&make_scene(true), &cam, RefCrop::full(4, 4), &cfg_opaque).expect("opaque shadow"),
    );
    for (ch, &val) in opaque.iter().enumerate() {
        assert!(val < 1.0e-3, "opaque shadow ch {ch} = {val} (expected < 1e-3)");
    }
}

#[test]
fn translucent_leaf_passes_sun() {
    let (world, centre) = build_open_courtyard(3, 3.0);
    let illuminance = 2000.0f32;
    let sun = RefSun::from_illuminance([1.0, 0.0, 0.0], 0.00465, illuminance, [1.0, 1.0, 1.0]);

    let run = |translucency: f32| -> [f32; 3] {
        let mats = vec![GpuMeshMaterial::default(), translucent_material(translucency)];
        let mut frame = MeshGpuFrame::default();
        // Vertical quad at x = 0.5 facing -x (camera side), with the sun behind it at +x.
        let quad =
            make_quad_tris([0.5, 0.1, 0.1], [0.5, 0.1, 0.9], [0.5, 0.9, 0.9], [0.5, 0.9, 0.1], [0.5, 0.5, 0.5], 1);
        add_mesh_to_frame(&mut frame, centre, quad);

        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.meshes = Some(RefMeshes::from_frame(&frame));
        scene.mesh_materials = &mats;

        let cam = RefCamera::new(
            Camera {
                cell: centre,
                pos: [0.15, 0.5, 0.5],
                yaw: 0.0,
                pitch: 0.0,
                fov_y: 8.0_f32.to_radians(),
                ..Camera::default()
            },
            4,
            4,
        );
        let cfg = RefConfig { spp: 64, threads: 4, ..RefConfig::default() };
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render leaf");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)
    };

    let lit = run(0.5);
    let expected = 0.5 * 0.5 / PI * illuminance;
    for (ch, &val) in lit.iter().enumerate() {
        assert!(rel_err(val, expected) <= 0.02, "leaf ch {ch}: got {val:.4} vs expected {expected:.4}");
    }

    let opaque = run(0.0);
    for (ch, &val) in opaque.iter().enumerate() {
        assert!(val < 1.0e-6, "translucency=0 ch {ch} leaked {val}");
    }
}

#[test]
fn bad_lights_are_rejected() {
    let (world, centre) = build_open_courtyard(1, 2.0);
    let cam = RefCamera::new(Camera { cell: centre, pos: [0.5, 0.5, 0.5], ..Camera::default() }, 4, 4);
    let cfg = RefConfig { spp: 1, threads: 1, ..RefConfig::default() };

    let cases: [(&str, RefLight, &[&str]); 6] = [
        (
            "spot cos_outer >= cos_inner",
            RefLight::spot(centre, [0.5, 0.5, 1.0], [0.0, 0.0, -1.0], [10.0; 3], 0.5, 0.5),
            &["lights[0]", "cos_outer", "cos_inner"],
        ),
        (
            "rect parallel halves",
            RefLight::rect(centre, [0.5, 0.5, 1.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0], [10.0; 3], false),
            &["lights[0]", "half_u", "half_v"],
        ),
        ("sphere radius 0", RefLight::sphere(centre, [0.5, 0.5, 1.0], 0.0, [10.0; 3]), &["lights[0]", "radius"]),
        (
            "rect reach < extent",
            RefLight::Rect {
                cell: centre,
                centre: [0.5, 0.5, 1.0],
                half_u: [0.3, 0.0, 0.0],
                half_v: [0.0, 0.4, 0.0],
                radiance: [10.0; 3],
                two_sided: false,
                visible: true,
                reach: 0.4, // half-diagonal is 0.5
            },
            &["lights[0]", "reach"],
        ),
        (
            "disc reach < radius",
            RefLight::Disc {
                cell: centre,
                centre: [0.5, 0.5, 1.0],
                normal: [0.0, 0.0, -1.0],
                radius: 0.5,
                radiance: [10.0; 3],
                two_sided: false,
                visible: true,
                reach: 0.25,
            },
            &["lights[0]", "reach"],
        ),
        (
            "sphere reach < radius",
            RefLight::Sphere {
                cell: centre,
                centre: [0.5, 0.5, 1.0],
                radius: 0.5,
                radiance: [10.0; 3],
                visible: true,
                reach: 0.25,
            },
            &["lights[0]", "reach"],
        ),
    ];

    for (label, light, tokens) in cases {
        let mut scene = RefScene::new(&world);
        scene.lights.push(light);
        let err = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg)
            .expect_err(&format!("{label}: expected validation Err"));
        for tok in tokens {
            assert!(err.contains(tok), "{label}: error `{err}` missing `{tok}`");
        }
    }
}

fn write_preview_png(path: &std::path::Path, img: &RefImage, exposure: f32) {
    let w = img.crop.w;
    let h = img.crop.h;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in &img.radiance {
        for &c in px {
            let x = (c * exposure).max(0.0);
            let mapped = x / (1.0 + x);
            let s = linear_to_srgb(mapped);
            rgb.push((s * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    let file = std::fs::File::create(path).expect("create png");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().expect("png header");
    writer.write_image_data(&rgb).expect("png data");
}

#[test]
#[ignore = "throughput measurement and visual preview; run in --release with -- --ignored --nocapture"]
fn r74b2_interior_preview_and_throughput() {
    // 3x3 enclosed interior room with an eastern sunlit window cell (open sky outside),
    // a thin glass window pane, a ceiling rect light, a warm spot light, a tinted solid glass
    // box on the sunlit floor, and a backlit translucent leaf quad near the window.
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 1.6, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let patio = b.euclidean_room(2, 3, 0.0, 3.0, mat::BRICK, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&patio);
    // Open window on the middle east wall between room(2, 1) and patio(0, 1).
    b.link_ex(room.at(2, 1), 0, patio.at(0, 1), 2, EdgeKind::Open, false, 0.0);
    let world = b.finish(LevelMeta::default());

    let mats = vec![
        GpuMeshMaterial::default(),
        // 1: Thin clear window pane
        glass_material(true, 1.0, 1.5, None, 0.0),
        // 2: Tinted solid glass block (emerald-cyan tint)
        glass_material(false, 1.0, 1.52, Some([0.35, 0.85, 0.95]), 0.6),
        // 3: Translucent green leaf quad
        translucent_material(0.55),
    ];

    let mut frame = MeshGpuFrame::default();
    // Window frame thin glass pane at x = 0.99 in room(2, 1), covering z in [0.35, 1.35], y in [0.1, 0.9].
    add_mesh_to_frame(
        &mut frame,
        room.at(2, 1),
        make_quad_tris(
            [0.99, 0.1, 0.35],
            [0.99, 0.9, 0.35],
            [0.99, 0.9, 1.35],
            [0.99, 0.1, 1.35],
            [0.96, 0.99, 1.0],
            1,
        ),
    );
    // Tinted solid glass box sitting in the sun patch in room(1, 1).
    add_mesh_to_frame(
        &mut frame,
        room.at(1, 1),
        make_box_tris([0.45, 0.25, 0.02], [0.85, 0.65, 0.42], [1.0, 1.0, 1.0], 2),
    );
    // Translucent leaf quad standing inside the window light in room(2, 1).
    add_mesh_to_frame(
        &mut frame,
        room.at(2, 1),
        make_quad_tris(
            [0.65, 0.58, 0.15],
            [0.65, 0.58, 0.78],
            [0.65, 0.92, 0.78],
            [0.65, 0.92, 0.15],
            [0.25, 0.72, 0.18],
            3,
        ),
    );

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::physical([0.55, 0.53, 0.50], 0.85, 0.0));
    scene.cell_materials[mat::CONCRETE as usize] = Some(RefConstMaterial::physical([0.38, 0.36, 0.34], 0.75, 0.0));
    scene.cell_materials[mat::CEIL_TILE as usize] = Some(RefConstMaterial::physical([0.75, 0.74, 0.72], 0.9, 0.0));
    scene.cell_materials[mat::BRICK as usize] = Some(RefConstMaterial::physical([0.18, 0.36, 0.12], 0.9, 0.0));
    scene.meshes = Some(RefMeshes::from_frame(&frame));
    scene.mesh_materials = &mats;

    // Low-elevation sun shining in through the east window (+x).
    let sun_dir = norm3([0.84, 0.12, 0.53]);
    scene.sky = RefSky {
        sun: Some(RefSun::from_illuminance(sun_dir, 0.00465, 8000.0, [1.0, 0.95, 0.85])),
        environment: RefEnvironment::Constant([180.0, 260.0, 420.0]),
    };
    // Overhead cool-white ceiling rect light in room(1, 1).
    scene.lights.push(RefLight::rect(
        room.at(1, 1),
        [0.5, 0.5, 1.54],
        [0.28, 0.0, 0.0],
        [0.0, -0.28, 0.0],
        [1400.0, 1450.0, 1550.0],
        false,
    ));
    // Warm spot light highlighting the left side of the room.
    scene.lights.push(RefLight::spot(
        room.at(1, 2),
        [0.45, 0.55, 1.48],
        norm3([0.1, -0.25, -0.96]),
        [2600.0, 1900.0, 1100.0],
        18.0_f32.to_radians().cos(),
        36.0_f32.to_radians().cos(),
    ));

    let cam = RefCamera::new(
        Camera {
            cell: room.at(0, 1),
            pos: [0.35, 0.52, 0.62],
            yaw: 0.02,
            pitch: -0.18,
            fov_y: 58.0_f32.to_radians(),
            ..Camera::default()
        },
        160,
        90,
    );

    // 1. Budget throughput measurement: 160x90 at 64 spp.
    let cfg_64 = RefConfig { spp: 64, ..RefConfig::default() };
    let img_64 = render_reference(&scene, &cam, RefCrop::full(160, 90), &cfg_64).expect("throughput render");
    let mrays_s = (img_64.stats.rays as f64 / (img_64.stats.millis * 1.0e-3)) * 1.0e-6;
    let shadow_per_path = img_64.stats.shadow_rays as f64 / img_64.stats.paths as f64;
    eprintln!(
        "r74b2 interior 160x90 @ 64 spp: {:.1} ms, {:.2} M rays/s, {:.2} shadow rays/path (light_hits={}, glass_events={}, glass_cut={})",
        img_64.stats.millis,
        mrays_s,
        shadow_per_path,
        img_64.stats.light_hits,
        img_64.stats.glass_events,
        img_64.stats.glass_cut,
    );

    // 2. Window-lit floor crop variance at 256 and 1024 spp.
    let floor_crop = RefCrop { x: 56, y: 58, w: 48, h: 24 };
    for spp in [256u32, 1024] {
        let cfg_v = RefConfig { spp, ..RefConfig::default() };
        let img_v = render_reference(&scene, &cam, floor_crop, &cfg_v).expect("variance crop");
        let mean_var = img_v.variance.iter().map(|&v| f64::from(v)).sum::<f64>() / img_v.variance.len() as f64;
        let mean_lum =
            img_v.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / img_v.radiance.len() as f64;
        eprintln!(
            "r74b2 floor crop {}x{} @ {} spp: mean_lum={:.2} cd/m2, mean_var={:.4}, rel_stderr={:.2}% ({:.1} ms)",
            floor_crop.w,
            floor_crop.h,
            spp,
            mean_lum,
            mean_var,
            100.0 * mean_var.sqrt() / mean_lum.max(1.0e-6),
            img_v.stats.millis,
        );
    }

    // 3. Visual preview PNG at 256 spp (320x180) when MANIFOLD_R74B2_OUT is set.
    if let Ok(out_dir) = std::env::var("MANIFOLD_R74B2_OUT") {
        let dir = std::path::Path::new(&out_dir);
        std::fs::create_dir_all(dir).expect("create preview dir");
        let cam_hi = RefCamera::new(cam.camera, 320, 180);
        let cfg_256 = RefConfig { spp: 256, ..RefConfig::default() };
        let img_256 = render_reference(&scene, &cam_hi, RefCrop::full(320, 180), &cfg_256).expect("preview 256");
        let out_path = dir.join("r74b2_interior.png");
        write_preview_png(&out_path, &img_256, 1.0 / 600.0);
        eprintln!("wrote preview to {} ({:.1} ms)", out_path.display(), img_256.stats.millis);
    }
}
