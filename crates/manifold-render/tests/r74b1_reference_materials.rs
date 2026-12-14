//! CPU-only integration tests for mesh maps, material tables, and cell overrides in `manifold_render::reference`.

use bytemuck::Zeroable;
use manifold_assets::math::{oct_encode_snorm16, pack_rgba_f32, pack_rough_emit, pack_tri_material};
use manifold_assets::{
    GpuMeshMaterial, GpuMeshTri, MESH_MAT_NORMAL_GREEN_DOWN, MESH_TEX_SIZE, MeshGpuFrame, MeshTilt, NO_MESH_TEX,
    TRI_MATERIAL_SHIFT, append_bvh_to_frame, build_bvh, make_gpu_mesh_inst_tilted,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::Camera;
use manifold_core::world::{FloorBlend, LevelMeta, World};
use manifold_render::STYL_TO_NITS;
use manifold_render::fixtures::{FixtureId, fixture};
use manifold_render::reference::{
    PixelFilter, REF_MESH_EMISSIVE_NITS, RefCamera, RefCellOverride, RefConfig, RefConstMaterial, RefCrop,
    RefEnvironment, RefLight, RefMeshes, RefScene, RefSky, RefSun, RefTextures, luminance, render_reference,
};
use std::f32::consts::{FRAC_PI_2, PI};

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

fn constant_layer(side: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut out = vec![0u8; (side * side * 4) as usize];
    for px in out.as_chunks_mut::<4>().0 {
        *px = rgba;
    }
    out
}

fn build_open_courtyard(n: u32, ceil_h: f32) -> (World, u32) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(n, n, 0.0, ceil_h, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let centre = p.at(n / 2, n / 2);
    (b.finish(LevelMeta::default()), centre)
}

fn make_quad_tris(
    p: [[f32; 3]; 4],
    uvs: [[f32; 2]; 4],
    tex_layer: u32,
    mat_id: u32,
    rough: f32,
    metallic: f32,
) -> Vec<GpuMeshTri> {
    let mk = |i0: usize, i1: usize, i2: usize| {
        let v0 = p[i0];
        let v1 = p[i1];
        let v2 = p[i2];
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
            rgba: pack_rgba_f32([1.0, 1.0, 1.0, 1.0]),
            e2,
            rough_emit: pack_rough_emit(rough, 0.0),
            normals: [oct, oct, oct],
            material: pack_tri_material(metallic, 0.0) | (mat_id << TRI_MATERIAL_SHIFT),
            uv01: [uvs[i0][0], uvs[i0][1], uvs[i1][0], uvs[i1][1]],
            uv2: [uvs[i2][0], uvs[i2][1], 0.0, 0.0],
        }
    };
    vec![mk(0, 1, 2), mk(0, 2, 3)]
}

fn place_quad_frame(cell: u32, pos: [f32; 3], tris: &[GpuMeshTri], mirrored: bool) -> MeshGpuFrame {
    let bvh = build_bvh(tris);
    let mut frame = MeshGpuFrame::new();
    let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
    frame.instances.push(make_gpu_mesh_inst_tilted(
        cell,
        pos,
        0.0,
        MeshTilt::NONE,
        1.0,
        mirrored,
        root,
        count,
        0,
        bvh.aabb_min,
        bvh.aabb_max,
        0,
        0,
    ));
    frame
}

fn floor_quad_verts(half: f32, z: f32) -> ([[f32; 3]; 4], [[f32; 2]; 4]) {
    // +u along +x, +v along +y (so image-up = -v = -y).
    let p = [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    (p, uvs)
}

#[test]
fn mesh_base_colour_map_is_sampled() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 32usize;
    let mut tex = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let o = (y * side + x) * 4;
            if x < side / 2 {
                tex[o..o + 4].copy_from_slice(&[255, 0, 0, 255]);
            } else {
                tex[o..o + 4].copy_from_slice(&[0, 0, 255, 255]);
            }
        }
    }

    let (p, uvs) = floor_quad_verts(0.4, 0.02);
    let frame_mat = place_quad_frame(centre, [0.5, 0.5, 0.0], &make_quad_tris(p, uvs, NO_MESH_TEX, 1, 1.0, 0.0), false);
    let frame_raw = place_quad_frame(centre, [0.5, 0.5, 0.0], &make_quad_tris(p, uvs, 0, 0, 1.0, 0.0), false);

    let mut mat1 = GpuMeshMaterial::zeroed();
    mat1.layers = [0, NO_MESH_TEX, NO_MESH_TEX, NO_MESH_TEX];
    mat1.emissive = [0.0, 0.0, 0.0, 1.0];
    mat1.params = [1.0, 0.0, 1.0, 1.5];
    let table = [GpuMeshMaterial::zeroed(), mat1];

    // Camera straight down: yaw = -FRAC_PI_2 makes camera right = -x? Let's use yaw = FRAC_PI_2:
    // fwd = [0, 0, -1], r0 = [1, 0, 0] (+x right), u0 = [0, 1, 0] (+y up).
    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.0],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 35.0_f32.to_radians(),
            ..Camera::default()
        },
        16,
        16,
    );
    let cfg = RefConfig { spp: 16, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let mut scene_mat = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene_mat.sky = RefSky { sun: None, environment: RefEnvironment::Constant([500.0; 3]) };
    scene_mat.meshes = Some(RefMeshes::from_frame(&frame_mat));
    scene_mat.textures = RefTextures { small: vec![&tex], large: Vec::new(), huge: Vec::new() };
    scene_mat.mesh_materials = &table;

    let mut scene_raw = scene_mat.clone();
    scene_raw.meshes = Some(RefMeshes::from_frame(&frame_raw));
    scene_raw.mesh_materials = &[];

    let img_mat = render_reference(&scene_mat, &cam, RefCrop::full(16, 16), &cfg).expect("render mat");
    let img_raw = render_reference(&scene_raw, &cam, RefCrop::full(16, 16), &cfg).expect("render raw");
    assert_eq!(img_mat.stats.nonfinite_samples, 0);
    assert_eq!(img_raw.stats.nonfinite_samples, 0);

    // Sample well inside the left (-x, red) and right (+x, blue) halves.
    let red_px = img_mat.radiance[8 * 16 + 4];
    let blue_px = img_mat.radiance[8 * 16 + 11];
    assert!(red_px[0] > 8.0 * red_px[2] && red_px[0] > 50.0, "expected red on left half, got {red_px:?}");
    assert!(blue_px[2] > 8.0 * blue_px[0] && blue_px[2] > 50.0, "expected blue on right half, got {blue_px:?}");

    for (i, (a, b)) in img_mat.radiance.iter().zip(&img_raw.radiance).enumerate() {
        for ch in 0..3 {
            assert!((a[ch] - b[ch]).abs() <= 1.0e-5, "pixel {i}[{ch}]: mat={} vs raw={}", a[ch], b[ch]);
        }
    }
}

#[test]
fn normal_map_tilts_the_shading_normal() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 16u32;
    let tilt_deg = 30.0_f32;
    let st = tilt_deg.to_radians().sin();
    let ct = tilt_deg.to_radians().cos();
    let enc = |v: f32| ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;

    let flat_n = constant_layer(side, [128, 128, 255, 255]);
    // Tilted 30 deg toward +u (+x).
    let tilt_u = constant_layer(side, [enc(st), 128, enc(ct), 255]);
    // Tilted 30 deg along +G (green-only): glTF (+Y = image-up = -v = -y), DirectX (+Y = +v = +y).
    let tilt_g = constant_layer(side, [128, enc(st), enc(ct), 255]);
    let base_grey = constant_layer(side, [200, 200, 200, 255]);

    let (p, uvs) = floor_quad_verts(0.4, 0.02);
    let tris = make_quad_tris(p, uvs, NO_MESH_TEX, 1, 1.0, 0.0);
    let frame_std = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris, false);
    let frame_mir = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris, true);

    let elev = 20.0_f32.to_radians();
    let sun_x = RefSun::from_illuminance(norm3([elev.cos(), 0.0, elev.sin()]), 0.00465, 100_000.0, [1.0; 3]);
    let sun_y = RefSun::from_illuminance(norm3([0.0, elev.cos(), elev.sin()]), 0.00465, 100_000.0, [1.0; 3]);

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.0],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg =
        RefConfig { spp: 16, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let render_case = |frame: &MeshGpuFrame, normal_layer: u32, flags0: u32, sun: RefSun| -> f32 {
        let mut m1 = GpuMeshMaterial::zeroed();
        m1.layers = [0, normal_layer, NO_MESH_TEX, NO_MESH_TEX];
        m1.emissive = [0.0, 0.0, 0.0, 1.0];
        m1.params = [1.0, 0.0, 1.0, 1.5];
        m1.flags[0] = flags0;
        let table = [GpuMeshMaterial::zeroed(), m1];

        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.meshes = Some(RefMeshes::from_frame(frame));
        scene.textures =
            RefTextures { small: vec![&base_grey, &flat_n, &tilt_u, &tilt_g], large: Vec::new(), huge: Vec::new() };
        scene.mesh_materials = &table;
        let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render normal");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)[0]
    };

    let expected_ratio = (st * elev.cos() + ct * elev.sin()) / elev.sin();
    let l_flat = render_case(&frame_std, 1, 0, sun_x);
    let l_tilt = render_case(&frame_std, 2, 0, sun_x);
    let ratio_std = l_tilt / l_flat;
    assert!(rel_err(ratio_std, expected_ratio) <= 0.03, "std tilt ratio {ratio_std} vs {expected_ratio}");

    let l_flat_m = render_case(&frame_mir, 1, 0, sun_x);
    let l_tilt_m = render_case(&frame_mir, 2, 0, sun_x);
    let ratio_mir = l_tilt_m / l_flat_m;
    assert!(rel_err(ratio_mir, expected_ratio) <= 0.03, "mirrored tilt ratio {ratio_mir} vs {expected_ratio}");

    // Green-only tilt with sun from +y:
    // glTF (flag bit 6 clear): +G tilts toward image-up = -v = -y -> dimmer than flat.
    // DirectX (flag bit 6 set): +G tilts toward image-down = +v = +y -> brighter than flat.
    let l_y_flat = render_case(&frame_std, 1, 0, sun_y);
    let l_y_gl = render_case(&frame_std, 3, 0, sun_y);
    let l_y_dx = render_case(&frame_std, 3, MESH_MAT_NORMAL_GREEN_DOWN, sun_y);
    assert!(l_y_gl < l_y_flat * 0.6, "OpenGL green-up should tilt away from +y sun: {l_y_gl} vs {l_y_flat}");
    assert!(
        rel_err(l_y_dx / l_y_flat, expected_ratio) <= 0.03,
        "DirectX green-down ratio {} vs {expected_ratio}",
        l_y_dx / l_y_flat
    );
}

#[test]
fn orm_factors_and_emission() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 8u32;
    let white = constant_layer(side, [255, 255, 255, 255]);
    // ORM: r = 0.5 (128/255), g = 0.5 (128/255), b = 0.
    let orm = constant_layer(side, [128, 128, 0, 255]);

    let (p, uvs) = floor_quad_verts(0.4, 0.02);
    let tris = make_quad_tris(p, uvs, NO_MESH_TEX, 1, 1.0, 0.0);
    let frame = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris, false);

    // 1. Emission factor (0.5, 0.25, 0.125) x white layer x mesh_emission_nits.
    let mut m_em = GpuMeshMaterial::zeroed();
    m_em.layers = [0, NO_MESH_TEX, 1, 0];
    m_em.emissive = [0.5, 0.25, 0.125, 1.0];
    m_em.params = [0.6, 0.0, 1.0, 1.5];
    let table_em = [GpuMeshMaterial::zeroed(), m_em];

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.0],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        4,
        4,
    );
    let cfg =
        RefConfig { spp: 4, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.meshes = Some(RefMeshes::from_frame(&frame));
    scene.textures = RefTextures { small: vec![&white, &orm], large: Vec::new(), huge: Vec::new() };
    scene.mesh_materials = &table_em;

    let img_def = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render default emission");
    assert_eq!(img_def.stats.nonfinite_samples, 0);
    let got_def = mean_radiance(&img_def);
    let want_def = [
        0.5 * REF_MESH_EMISSIVE_NITS,
        0.25 * REF_MESH_EMISSIVE_NITS,
        0.125 * REF_MESH_EMISSIVE_NITS,
    ];
    for ch in 0..3 {
        assert!(rel_err(got_def[ch], want_def[ch]) <= 1.0e-4, "ch {ch}: {} vs {}", got_def[ch], want_def[ch]);
    }

    scene.mesh_emission_nits = 1.0;
    let img_unit = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render unit emission");
    let got_unit = mean_radiance(&img_unit);
    let want_unit = [0.5, 0.25, 0.125];
    for ch in 0..3 {
        assert!(rel_err(got_unit[ch], want_unit[ch]) <= 1.0e-4, "unit ch {ch}: {} vs {}", got_unit[ch], want_unit[ch]);
    }

    // 2. Verify roughness = 0.6 * (128/255) ~= 0.301 produces a much brighter normal-incidence
    // specular highlight than roughness = 1.0 on a black-albedo dielectric under zenith sun.
    let black = constant_layer(side, [0, 0, 0, 255]);
    let mut m_r3 = GpuMeshMaterial::zeroed();
    m_r3.layers = [0, NO_MESH_TEX, 1, NO_MESH_TEX];
    m_r3.emissive = [0.0, 0.0, 0.0, 1.0];
    m_r3.params = [0.6, 0.0, 1.0, 1.5];
    let mut m_r1 = m_r3;
    m_r1.layers[2] = NO_MESH_TEX;
    m_r1.params[0] = 1.0;

    let sun = RefSun::from_illuminance([0.0, 0.0, 1.0], 0.00465, 100_000.0, [1.0; 3]);
    let mut s_spec = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    s_spec.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
    s_spec.meshes = Some(RefMeshes::from_frame(&frame));
    s_spec.textures = RefTextures { small: vec![&black, &orm], large: Vec::new(), huge: Vec::new() };

    let t3 = [GpuMeshMaterial::zeroed(), m_r3];
    s_spec.mesh_materials = &t3;
    let l_r3 = mean_radiance(&render_reference(&s_spec, &cam, RefCrop::full(4, 4), &cfg).unwrap())[0];

    let t1 = [GpuMeshMaterial::zeroed(), m_r1];
    s_spec.mesh_materials = &t1;
    let l_r1 = mean_radiance(&render_reference(&s_spec, &cam, RefCrop::full(4, 4), &cfg).unwrap())[0];

    // GGX peak scales ~1 / alpha^2 = 1 / r^4: (1 / 0.3^4) ~= 123x brighter at normal incidence!
    assert!(l_r3 > l_r1 * 80.0, "rough 0.3 specular {l_r3} should vastly exceed rough 1.0 {l_r1}");
}

#[test]
fn occlusion_applies_to_indirect_only() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 8u32;
    let white = constant_layer(side, [255, 255, 255, 255]);
    let orm_half = constant_layer(side, [128, 255, 0, 255]); // ao = 128/255 ~= 0.50196, rough = 1, metal = 0
    let orm_one = constant_layer(side, [255, 255, 0, 255]); // ao = 1.0, rough = 1, metal = 0
    let ao_val = 128.0 / 255.0;

    let (p, uvs) = floor_quad_verts(0.4, 0.02);
    let tris = make_quad_tris(p, uvs, NO_MESH_TEX, 1, 1.0, 0.0);
    let frame = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris, false);

    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.0],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );

    let run = |orm_layer: u32, sky: RefSky, mat_occ: bool, spp: u32| -> f32 {
        let mut m = GpuMeshMaterial::zeroed();
        m.layers = [0, NO_MESH_TEX, orm_layer, NO_MESH_TEX];
        m.emissive = [0.0, 0.0, 0.0, 1.0];
        m.params = [1.0, 0.0, 1.0, 1.5];
        let table = [GpuMeshMaterial::zeroed(), m];
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = sky;
        scene.meshes = Some(RefMeshes::from_frame(&frame));
        scene.textures = RefTextures { small: vec![&white, &orm_half, &orm_one], large: Vec::new(), huge: Vec::new() };
        scene.mesh_materials = &table;
        let cfg = RefConfig {
            spp,
            pixel_filter: PixelFilter::Centre,
            material_occlusion: mat_occ,
            threads: 4,
            ..RefConfig::default()
        };
        let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render occ");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)[0]
    };

    let sun = RefSun::from_illuminance(norm3([0.5, 0.0, 0.866_025_4]), 0.00465, 100_000.0, [1.0; 3]);
    let sky_sun = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
    let sky_env = RefSky { sun: None, environment: RefEnvironment::Constant([1000.0; 3]) };

    let sun_ao1 = run(2, sky_sun.clone(), true, 16);
    let sun_ao_half = run(1, sky_sun.clone(), true, 16);
    assert!(rel_err(sun_ao_half, sun_ao1) <= 0.005, "sun direct should ignore AO: {sun_ao_half} vs {sun_ao1}");

    let env_ao1 = run(2, sky_env.clone(), true, 128);
    let env_ao_half = run(1, sky_env.clone(), true, 128);
    assert!(rel_err(env_ao_half / env_ao1, ao_val) <= 0.02, "env indirect ratio {} vs {ao_val}", env_ao_half / env_ao1);

    let sun_no_occ = run(1, sky_sun, false, 16);
    let env_no_occ = run(1, sky_env, false, 128);
    assert!(rel_err(sun_no_occ, sun_ao1) <= 0.005);
    assert!(rel_err(env_no_occ, env_ao1) <= 0.02);
}

#[test]
fn cell_override_with_scale_and_upright() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 32u32;
    let flat_n = constant_layer(side, [128, 128, 255, 255]);
    let orm = constant_layer(side, [255, 255, 0, 255]);

    // Vertical stripes: left half (x < side/2) black, right half white.
    let mut stripes_x = vec![0u8; (side * side * 4) as usize];
    // Horizontal split: top half (y < side/2 -> low v) dark, bottom half (y >= side/2 -> high v) bright.
    let mut split_y = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            let o = ((y * side + x) * 4) as usize;
            let cx = if x < side / 2 { 0u8 } else { 255u8 };
            stripes_x[o..o + 4].copy_from_slice(&[cx, cx, cx, 255]);
            let cy = if y < side / 2 { 0u8 } else { 255u8 };
            split_y[o..o + 4].copy_from_slice(&[cy, cy, cy, 255]);
        }
    }

    let sun = RefSun::from_illuminance([0.0, 0.0, 1.0], 0.00465, 100_000.0, [1.0; 3]);
    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.2],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 42.0_f32.to_radians(),
            ..Camera::default()
        },
        64,
        64,
    );
    let cfg =
        RefConfig { spp: 1, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let count_transitions = |scale: f32| -> usize {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.cell_overrides[mat::CONCRETE as usize] = Some(RefCellOverride {
            albedo: &stripes_x,
            normal: &flat_n,
            orm: &orm,
            side,
            scale,
            emission: [0.0; 3],
            normal_y_down: true,
            upright: false,
        });
        let img = render_reference(&scene, &cam, RefCrop::full(64, 64), &cfg).expect("render stripes");
        assert_eq!(img.stats.nonfinite_samples, 0);
        // Restrict to pixels inside the centre cell along the middle row.
        let row: Vec<bool> = (0..64usize)
            .filter(|&x| img.aov[32 * 64 + x].cell == centre)
            .map(|x| img.radiance[32 * 64 + x][0] > 5000.0)
            .collect();
        row.windows(2).filter(|w| w[0] != w[1]).count()
    };

    let t1 = count_transitions(1.0);
    let t_half = count_transitions(0.5);
    assert!(t1 >= 1, "expected at least 1 transition at scale 1.0, got {t1}");
    assert!(t_half >= 2 * t1, "scale 0.5 transitions ({t_half}) should be >= 2x scale 1.0 ({t1})");

    // Upright check: with upright=false, low-y half (bottom of image, larger py) is dark and high-y is bright;
    // with upright=true, v = 1 - v flips dark to high-y half (top of image, smaller py).
    let mean_halves = |upright: bool| -> (f32, f32) {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.cell_overrides[mat::CONCRETE as usize] = Some(RefCellOverride {
            albedo: &split_y,
            normal: &flat_n,
            orm: &orm,
            side,
            scale: 1.0,
            emission: [0.0; 3],
            normal_y_down: true,
            upright,
        });
        let img = render_reference(&scene, &cam, RefCrop::full(64, 64), &cfg).expect("render upright");
        // Camera looks down with +y = image top (py < 32), -y = image bottom (py >= 32).
        let hi_y = img.radiance[16 * 64 + 32][0];
        let lo_y = img.radiance[48 * 64 + 32][0];
        (lo_y, hi_y)
    };

    let (lo0, hi0) = mean_halves(false);
    let (lo1, hi1) = mean_halves(true);
    assert!(lo0 < hi0 * 0.1, "upright=false: low-y ({lo0}) should be dark, high-y ({hi0}) bright");
    assert!(hi1 < lo1 * 0.1, "upright=true: high-y ({hi1}) should be dark, low-y ({lo1}) bright");
}

#[test]
fn cell_override_normal_and_emission() {
    // 3x3 open-sky courtyard with a single solid wall on edge 0 (+x) of cell (2, 1):
    // clearing OPEN_BOUNDARY_EDGE0 keeps that wall's slab while leaving the courtyard open to the sky.
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let c0 = p.at(2, 1);
    b.cell_mut(c0).flags &= !(manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0);
    let world = b.finish(LevelMeta::default());

    let side = 16u32;
    let grey = constant_layer(side, [200, 200, 200, 255]);
    let flat_n = constant_layer(side, [128, 128, 255, 255]);
    let tilt_deg = 30.0_f32;
    let st = tilt_deg.to_radians().sin();
    let ct = tilt_deg.to_radians().cos();
    let enc = |v: f32| ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    // Tilted 30 deg toward +u (EDGE_T[0] = +y on east wall).
    let tilt_u = constant_layer(side, [enc(st), 128, enc(ct), 255]);
    let orm_no_emit = constant_layer(side, [255, 255, 0, 0]);
    let orm_emit = constant_layer(side, [255, 255, 0, 255]);

    // Sun coming from (-x, +y, +z): hits the east wall (normal -x) from the +u (+y) side.
    let s_dir = norm3([-0.35, 0.70, 0.62]);
    let sun = RefSun::from_illuminance(s_dir, 0.00465, 100_000.0, [1.0; 3]);
    let cam = RefCamera::new(
        Camera {
            cell: c0,
            pos: [0.5, 0.5, 0.8],
            yaw: 0.0, // looking toward +x (east wall)
            pitch: 0.0,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg =
        RefConfig { spp: 8, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let run_wall = |normal: &[u8]| -> f32 {
        let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
        scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
        scene.cell_overrides[mat::PLASTER as usize] = Some(RefCellOverride {
            albedo: &grey,
            normal,
            orm: &orm_no_emit,
            side,
            scale: 1.0,
            emission: [0.0; 3],
            normal_y_down: true,
            upright: false,
        });
        let img = render_reference(&scene, &cam, RefCrop::full(8, 8), &cfg).expect("render wall normal");
        assert_eq!(img.stats.nonfinite_samples, 0);
        mean_radiance(&img)[0]
    };

    let l_flat = run_wall(&flat_n);
    let l_tilt = run_wall(&tilt_u);
    let cos_flat = -s_dir[0];
    let cos_tilt = ct * (-s_dir[0]) + st * s_dir[1];
    let expected_ratio = cos_tilt / cos_flat;
    assert!(l_tilt > l_flat, "tilted wall ({l_tilt}) should be brighter than flat ({l_flat})");
    assert!(rel_err(l_tilt / l_flat, expected_ratio) <= 0.03, "wall ratio {} vs {expected_ratio}", l_tilt / l_flat);

    // Emission check: ORM alpha = 1 with emission = [50; 3] under black lighting gives 50 exactly.
    let mut scene_em = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene_em.cell_overrides[mat::PLASTER as usize] = Some(RefCellOverride {
        albedo: &grey,
        normal: &flat_n,
        orm: &orm_emit,
        side,
        scale: 1.0,
        emission: [50.0; 3],
        normal_y_down: true,
        upright: false,
    });
    let img_em = render_reference(&scene_em, &cam, RefCrop::full(8, 8), &cfg).expect("render wall emission");
    let got_em = mean_radiance(&img_em);
    for (ch, &val) in got_em.iter().enumerate() {
        assert!(rel_err(val, 50.0) <= 1.0e-4, "emission[{ch}] = {val} vs 50.0");
    }
}

#[test]
fn material_id_out_of_range_falls_back() {
    let (world, centre) = build_open_courtyard(3, 4.0);
    let (p, uvs) = floor_quad_verts(0.4, 0.02);
    // Out-of-range mat_id 900 + missing tex_layer 7.
    let tris_bad = make_quad_tris(p, uvs, 7, 900, 0.8, 0.0);
    let tris_nomat = make_quad_tris(p, uvs, NO_MESH_TEX, 0, 0.8, 0.0);
    let frame_bad = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris_bad, false);
    let frame_nomat = place_quad_frame(centre, [0.5, 0.5, 0.0], &tris_nomat, false);

    let table = [GpuMeshMaterial::zeroed(); 4];
    let cam = RefCamera::new(
        Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.0],
            yaw: FRAC_PI_2,
            pitch: -FRAC_PI_2,
            fov_y: 8.0_f32.to_radians(),
            ..Camera::default()
        },
        8,
        8,
    );
    let cfg =
        RefConfig { spp: 4, max_bounces: 1, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    let mut scene_bad = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene_bad.sky = RefSky { sun: None, environment: RefEnvironment::Constant([200.0; 3]) };
    scene_bad.meshes = Some(RefMeshes::from_frame(&frame_bad));
    scene_bad.mesh_materials = &table;

    let mut scene_nomat = scene_bad.clone();
    scene_nomat.meshes = Some(RefMeshes::from_frame(&frame_nomat));
    scene_nomat.mesh_materials = &[];

    let img_bad = render_reference(&scene_bad, &cam, RefCrop::full(8, 8), &cfg).expect("fallback render");
    let img_nomat = render_reference(&scene_nomat, &cam, RefCrop::full(8, 8), &cfg).expect("nomat render");
    assert_eq!(img_bad.stats.nonfinite_samples, 0);
    assert!(img_bad.stats.material_fallbacks > 0, "expected material_fallbacks > 0");
    assert!(img_bad.stats.missing_layers > 0, "expected missing_layers > 0");
    assert_eq!(img_bad.radiance, img_nomat.radiance, "out-of-range mat_id must render like no-material path");
}

#[test]
fn floor_blend_mixes_override_and_constant() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let centre = p.at(1, 1);
    // Blend along +x across width 0.5 centred at x = 0.5: x <= 0.25 is floor_mat (CONCRETE override),
    // x >= 0.75 is PLASTER constant.
    b.cell_mut(centre).floor_blend = Some(FloorBlend { mat: mat::PLASTER, angle: 0.0, offset: 0.0, width: 0.5 });
    let world = b.finish(LevelMeta::default());

    let side = 8u32;
    let dark_alb = constant_layer(side, [50, 50, 50, 255]);
    let flat_n = constant_layer(side, [128, 128, 255, 255]);
    let orm = constant_layer(side, [255, 255, 0, 255]);

    let sun = RefSun::from_illuminance([0.0, 0.0, 1.0], 0.00465, 100_000.0, [1.0; 3]);
    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
    scene.cell_overrides[mat::CONCRETE as usize] = Some(RefCellOverride {
        albedo: &dark_alb,
        normal: &flat_n,
        orm: &orm,
        side,
        scale: 1.0,
        emission: [0.0; 3],
        normal_y_down: true,
        upright: false,
    });
    scene.cell_materials[mat::PLASTER as usize] = Some(RefConstMaterial::physical([0.9; 3], 1.0, 0.0));

    let cfg =
        RefConfig { spp: 8, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };

    // Sample straight down (constant normal view angle) across the blend band x in [0.15, 0.85].
    let xs = [0.15f32, 0.30, 0.40, 0.50, 0.60, 0.70, 0.85];
    let mut vals = Vec::with_capacity(xs.len());
    for &x in &xs {
        let cam = RefCamera::new(
            Camera {
                cell: centre,
                pos: [x, 0.5, 1.0],
                yaw: FRAC_PI_2,
                pitch: -FRAC_PI_2,
                fov_y: 2.0_f32.to_radians(),
                ..Camera::default()
            },
            4,
            4,
        );
        let img = render_reference(&scene, &cam, RefCrop::full(4, 4), &cfg).expect("render blend");
        assert_eq!(img.stats.nonfinite_samples, 0);
        vals.push(mean_radiance(&img)[0]);
    }
    assert!(
        vals[0] < vals[vals.len() - 1] * 0.15,
        "left ({}) should be much darker than right ({})",
        vals[0],
        vals[vals.len() - 1]
    );
    for w in vals.windows(2) {
        assert!(w[1] > w[0], "blend should increase monotonically across band: {} -> {}", w[0], w[1]);
    }
    let mid = vals[vals.len() / 2];
    assert!(
        mid > vals[0] * 2.0 && mid < vals[vals.len() - 1] * 0.85,
        "midpoint {mid} should sit strictly between ends"
    );
}

#[test]
#[ignore]
fn r74b1_materials_preview_and_throughput() {
    let out_dir = std::env::var("MANIFOLD_R74B1_OUT").ok();

    // 1. Render the `materials` fixture with its overrides translated by hand.
    let f = fixture(FixtureId::Materials);
    let mut scene = RefScene::new(&f.world).with_all_materials(RefConstMaterial::physical([0.55; 3], 0.8, 0.0));
    scene.cell_materials[mat::GRASS_TURF as usize] = Some(RefConstMaterial::physical([0.14, 0.34, 0.10], 0.9, 0.0));
    scene.cell_materials[mat::MIRROR as usize] = Some(RefConstMaterial::physical([0.92; 3], 0.05, 1.0));
    scene.cell_materials[mat::CEIL_TILE as usize] = Some(RefConstMaterial::physical([0.78; 3], 0.85, 0.0));
    for (mat_id, &slot) in f.registry.custom_pbr_slots.iter().enumerate() {
        if slot == u32::MAX {
            continue;
        }
        let base = slot as usize;
        if base + 2 < f.registry.custom_pbr_layers.len() {
            let em = f.registry.custom_pbr_emissive[mat_id];
            let scale = f.registry.custom_pbr_scale[mat_id].clamp(0.001, 1.0);
            scene.cell_overrides[mat_id] = Some(RefCellOverride {
                albedo: &f.registry.custom_pbr_layers[base],
                normal: &f.registry.custom_pbr_layers[base + 1],
                orm: &f.registry.custom_pbr_layers[base + 2],
                side: MESH_TEX_SIZE,
                scale,
                emission: [em[0] * STYL_TO_NITS, em[1] * STYL_TO_NITS, em[2] * STYL_TO_NITS],
                normal_y_down: true,
                upright: false,
            });
        }
    }
    for cid in 0..f.world.len() as u32 {
        if f.world.cell(cid).light.lit() {
            scene.lights.push(RefLight::point(cid, [0.5, 0.5, 1.45], [160.0, 150.0, 132.0]));
        }
    }

    let cam = RefCamera::new(f.camera, 160, 90);
    let cfg = RefConfig { spp: 64, threads: 0, ..RefConfig::default() };
    let img = render_reference(&scene, &cam, RefCrop::full(160, 90), &cfg).expect("render materials fixture");
    assert_eq!(img.stats.nonfinite_samples, 0);
    let rps = img.stats.rays as f64 / (img.stats.millis / 1000.0).max(1.0e-9);
    eprintln!(
        "materials fixture (all threads): 160x90 @ 64 spp -> {:.1} ms, {} rays ({:.2}M rays/s)",
        img.stats.millis,
        img.stats.rays,
        rps / 1.0e6
    );
    if let Some(ref dir) = out_dir {
        write_tonemapped_png(dir, "r74b1_materials.png", &img);
    }

    // 2. Compare unused-map path (`courtyard_sun`) vs textured quad room.
    let fc = fixture(FixtureId::CourtyardSun);
    let mut sc = RefScene::new(&fc.world).with_all_materials(RefConstMaterial::lambert(0.5));
    let sun_d = norm3(fc.sky.sun_dir);
    sc.sky = RefSky {
        sun: Some(RefSun::from_illuminance(
            sun_d,
            fc.sky.sun_angular_radius,
            fc.sky.sun_illuminance_lux,
            fc.sky.sun_color,
        )),
        environment: RefEnvironment::Constant([4000.0, 5200.0, 7000.0]),
    };
    let img_c = render_reference(&sc, &RefCamera::new(fc.camera, 160, 90), RefCrop::full(160, 90), &cfg).unwrap();
    let rps_c = img_c.stats.rays as f64 / (img_c.stats.millis / 1000.0).max(1.0e-9);
    eprintln!(
        "courtyard_sun no-maps (all threads): 160x90 @ 64 spp -> {:.1} ms, {} rays ({:.2}M rays/s)",
        img_c.stats.millis,
        img_c.stats.rays,
        rps_c / 1.0e6
    );

    // 3. Textured quad room (160x90, 64 spp) with full albedo+normal+ORM mesh material.
    let (world, centre) = build_open_courtyard(3, 4.0);
    let side = 64u32;
    let alb = constant_layer(side, [200, 160, 120, 255]);
    let nrm = constant_layer(side, [148, 128, 240, 255]);
    let orm = constant_layer(side, [220, 150, 0, 255]);
    let (p, uvs) = floor_quad_verts(0.45, 0.02);
    let frame = place_quad_frame(centre, [0.5, 0.5, 0.0], &make_quad_tris(p, uvs, NO_MESH_TEX, 1, 0.6, 0.0), false);
    let mut m1 = GpuMeshMaterial::zeroed();
    m1.layers = [0, 1, 2, NO_MESH_TEX];
    m1.emissive = [0.0, 0.0, 0.0, 1.0];
    m1.params = [1.0, 0.0, 1.0, 1.5];
    let table = [GpuMeshMaterial::zeroed(), m1];
    let mut st = RefScene::new(&world).with_all_materials(RefConstMaterial::physical([0.4; 3], 0.9, 0.0));
    st.meshes = Some(RefMeshes::from_frame(&frame));
    st.textures = RefTextures { small: vec![&alb, &nrm, &orm], large: Vec::new(), huge: Vec::new() };
    st.mesh_materials = &table;
    st.sky = RefSky {
        sun: Some(RefSun::from_illuminance(norm3([0.5, 0.3, 0.8]), 0.00465, 80_000.0, [1.0; 3])),
        environment: RefEnvironment::Constant([3000.0, 4000.0, 5500.0]),
    };
    let cam_q = RefCamera::new(
        Camera { cell: centre, pos: [0.5, 0.5, 1.0], yaw: FRAC_PI_2, pitch: -FRAC_PI_2, ..Camera::default() },
        160,
        90,
    );
    let img_t = render_reference(&st, &cam_q, RefCrop::full(160, 90), &cfg).unwrap();
    let rps_t = img_t.stats.rays as f64 / (img_t.stats.millis / 1000.0).max(1.0e-9);
    eprintln!(
        "textured quad (all threads): 160x90 @ 64 spp -> {:.1} ms, {} rays ({:.2}M rays/s)",
        img_t.stats.millis,
        img_t.stats.rays,
        rps_t / 1.0e6
    );
    let _ = PI;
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
