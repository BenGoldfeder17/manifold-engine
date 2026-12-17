//! R74d tests: alignment of the CPU path-traced reference and GPU comparison harness with Stage B
//! contracts (ceiling luminaires & profiles, R35 emissive mesh lights + single-counting, R33a
//! dynamic light shapes/units/reach, R11b/R13/R46 material tables & 2048 class, R19 world UVs,
//! R50a 160-cell primary range, `last_sky_frame()` sky/sun capture, `--denoise`, and fog zeroing).

use manifold_assets::math::srgb_to_linear;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, INST_FLAG_SAMPLED_EMITTER, MaterialOverride, MeshAsset, MeshImportOptions,
    MeshMaterial, MeshNode, MeshOrigin, NO_MESH_TEX, PartBuilder, extract_emissive_lights_for_frame,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CELL_METERS, mat};
use manifold_core::gpu::{LightBake, pack_cells, unpack_light_src};
use manifold_core::view::Camera;
use manifold_core::world::{HeightFog, LevelMeta, Light, Pose, SkyModel, SkySettings, UvOrigin};
use manifold_light::{BakeConfig, bake};
use manifold_render::reference::{
    CompareInput, EngineUnits, GPU_PRIMARY_RANGE, GpuCompareConfig, RefCamera, RefConfig, RefConstMaterial, RefCrop,
    RefEnvironment, RefLight, RefMeshes, RefPose, RefScene, build_valid_mask, capture_sky_and_sun_gpu, compare,
    light_flicker_level, luminance, ref_lights_from_dynamic, ref_lights_from_luminaires, ref_scene_from_pose,
    ref_scene_from_pose_with_sun, render_gpu_linear, render_gpu_linear_with, render_reference,
};
use manifold_render::{
    DEFAULT_PANEL_COLOR, DEFAULT_PANEL_SIZE, Denoise, DynamicLightInput, FrameScene, LightProfile, LightShape,
    LightUnits, PHYSICAL_PRIMARY_RANGE, RayQuality, STYL_TO_NITS, effective_light_reach, test_support,
};
use std::f32::consts::{FRAC_PI_2, PI};

fn solid_override(rgb: [u8; 3], rough: u8, side: u32) -> MaterialOverride {
    let n = (side * side) as usize;
    let mut alb = Vec::with_capacity(n * 4);
    let mut nrm = Vec::with_capacity(n * 4);
    let mut orm = Vec::with_capacity(n * 4);
    for _ in 0..n {
        alb.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        nrm.extend_from_slice(&[128, 128, 255, 255]);
        orm.extend_from_slice(&[255, rough, 0, 255]);
    }
    let mut ov = MaterialOverride::new(AtlasImage { width: side, height: side, rgba: alb });
    ov.normal = Some(AtlasImage { width: side, height: side, rgba: nrm });
    ov.orm = Some(AtlasImage { width: side, height: side, rgba: orm });
    ov
}

#[test]
fn gpu_primary_range_matches_physical_160_cells() {
    assert_eq!(GPU_PRIMARY_RANGE, PHYSICAL_PRIMARY_RANGE);
    assert_eq!(GPU_PRIMARY_RANGE, 160.0);
}

#[test]
fn luminaires_translate_with_profiles_flicker_and_bit_masking() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 2, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(0, 0)).light = Light::On;
    b.cell_mut(p.at(0, 0)).light_profile = 0;

    b.cell_mut(p.at(1, 0)).light = Light::On;
    b.cell_mut(p.at(1, 0)).light_profile = 1;

    b.cell_mut(p.at(0, 1)).light = Light::Flicker;
    b.cell_mut(p.at(0, 1)).light_profile = 0;

    b.cell_mut(p.at(1, 1)).light = Light::None;

    let world = b.finish(LevelMeta::default());
    let lb = bake(&world, &BakeConfig::default());
    let cells = pack_cells(&world, &lb);

    // Verify `light_src` packs cell id in bits 0..15 and profile in bits 16..31.
    let c1_id = p.at(1, 0);
    let found_c1 = cells[c1_id as usize]
        .light_src
        .iter()
        .filter_map(|&raw| unpack_light_src(raw))
        .find(|&(src, _)| src == c1_id)
        .expect("cell 1 self light_src");
    assert_eq!(found_c1, (c1_id, 1));

    let custom_prof =
        LightProfile { color: [0.8, 0.9, 1.0], lumens: 4000.0, size: [0.80, 0.40], spot_cos: 0.0, two_sided: true };
    let units = EngineUnits { light_profiles: vec![LightProfile::default(), custom_prof], ..EngineUnits::default() };

    let reg = AssetRegistry::empty();
    let lc = [1.0, 0.9, 0.8];
    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: None,
        registry: &reg,
        camera: Camera::default(),
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        dynamic_lights: &[],
        light_color: lc,
        time_secs: 1.25,
    };

    let lums = ref_lights_from_luminaires(&pose, &units);
    assert_eq!(lums.len(), 3, "expected 3 lit luminaires (2 On + 1 Flicker)");

    // Cell 0: default profile 0 (0.52 x 0.32, scene-tinted, one-sided facing down).
    match lums[0] {
        RefLight::Rect { cell, centre, half_u, half_v, radiance, two_sided, visible, .. } => {
            assert_eq!(cell, p.at(0, 0));
            assert!((centre[2] - 1.98).abs() < 1.0e-4, "centre={centre:?}");
            assert!((half_u[0] - DEFAULT_PANEL_SIZE[0] * 0.5).abs() < 1.0e-5);
            assert!((half_v[1] + DEFAULT_PANEL_SIZE[1] * 0.5).abs() < 1.0e-5);
            assert!(!two_sided);
            assert!(visible);
            for ch in 0..3 {
                let want = DEFAULT_PANEL_COLOR[ch] * 3.8 * STYL_TO_NITS * lc[ch].powf(2.2);
                assert!(
                    (radiance[ch] - want).abs() / want <= 1.0e-4,
                    "default luminaire ch {ch}: got {} want {want}",
                    radiance[ch]
                );
            }
        }
        other => panic!("expected Rect for cell 0, got {other:?}"),
    }

    // Cell 1: custom profile 1 (0.80 x 0.40, two-sided, no scene tint).
    match lums[1] {
        RefLight::Rect { cell, half_u, half_v, radiance, two_sided, .. } => {
            assert_eq!(cell, p.at(1, 0));
            assert!((half_u[0] - 0.40).abs() < 1.0e-5);
            assert!((half_v[1] + 0.20).abs() < 1.0e-5);
            assert!(two_sided);
            let area_m2 = 0.80 * 0.40 * 4.0;
            let rad_scalar = 4000.0 / (2.0 * PI * area_m2);
            for ch in 0..3 {
                let want = custom_prof.color[ch] * rad_scalar;
                assert!(
                    (radiance[ch] - want).abs() / want <= 1.0e-4,
                    "custom luminaire ch {ch}: got {} want {want}",
                    radiance[ch]
                );
            }
        }
        other => panic!("expected Rect for cell 1, got {other:?}"),
    }

    // Cell 2: flickering luminaire scaled by `light_flicker_level`.
    let flick = light_flicker_level(Light::Flicker, p.at(0, 1), 1.25);
    assert!((0.12..=1.0).contains(&flick), "flick={flick}");
    match lums[2] {
        RefLight::Rect { cell, radiance, .. } => {
            assert_eq!(cell, p.at(0, 1));
            let want_r = DEFAULT_PANEL_COLOR[0] * 3.8 * STYL_TO_NITS * lc[0].powf(2.2) * flick;
            assert!((radiance[0] - want_r).abs() / want_r <= 1.0e-4, "flicker r: {} vs {want_r}", radiance[0]);
        }
        other => panic!("expected Rect for flicker cell, got {other:?}"),
    }
    assert_eq!(light_flicker_level(Light::On, 0, 5.0), 1.0);
    assert_eq!(light_flicker_level(Light::None, 0, 5.0), 0.0);
    assert_eq!(light_flicker_level(Light::Dead, 0, 5.0), 0.0);

    let translated = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    assert_eq!(translated.luminaires_ignored, 0);
    assert_eq!(translated.scene.lights.len(), 3);
}

#[test]
fn dynamic_lights_translate_all_shapes_units_and_derived_reach() {
    let mut b = WorldBuilder::new();
    let _p = b.euclidean_room(2, 2, 0.0, 2.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let units = EngineUnits::default();

    let lights = vec![
        // 0: Sphere in Candela with intensity-derived reach (`radius = 0.0`).
        DynamicLightInput {
            cell: 0,
            pos: [0.5, 0.5, 1.5],
            radius: 0.0,
            color: [1.0, 0.8, 0.6],
            intensity: 500.0,
            shape: LightShape::Sphere,
            units: LightUnits::Candela,
            half_size: [0.15, 0.0],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        // 1: Rect in Lumens, two-sided, custom tangent axes, derived reach.
        DynamicLightInput {
            cell: 1,
            pos: [0.5, 0.5, 2.0],
            radius: 0.0,
            color: [0.9, 1.0, 0.85],
            intensity: 3000.0,
            spot_dir: [0.0, 0.0, -1.0],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, -1.0, 0.0],
            shape: LightShape::Rect,
            units: LightUnits::Lumens,
            half_size: [0.30, 0.20],
            two_sided: true,
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        // 2: Disc in Lumens, one-sided, explicit reach.
        DynamicLightInput {
            cell: 2,
            pos: [0.5, 0.5, 1.8],
            radius: 6.0,
            color: [0.7, 0.85, 1.0],
            intensity: 1500.0,
            spot_dir: [0.0, 0.0, -1.0],
            shape: LightShape::Disc,
            units: LightUnits::Lumens,
            half_size: [0.25, 0.0],
            two_sided: false,
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        // 3: Point in Stylised units, casts_shadow = false (triggers warning).
        DynamicLightInput {
            cell: 3,
            pos: [0.5, 0.5, 1.0],
            radius: 4.0,
            color: [1.0, 0.5, 0.25],
            intensity: 1.0,
            shape: LightShape::Point,
            units: LightUnits::Stylised,
            casts_shadow: false,
            ..DynamicLightInput::default()
        },
    ];

    let mut warnings = Vec::new();
    let (out, skipped) = ref_lights_from_dynamic(&world, &lights, &units, &mut warnings);
    assert_eq!(skipped, 0);
    assert_eq!(out.len(), 4);
    assert!(
        warnings.iter().any(|w| w.contains("casts_shadow = false")),
        "expected warning for unshadowed dynamic light, got {warnings:?}"
    );

    // 0: Sphere -> L = cd / (pi * r_m^2), reach = effective_light_reach.
    let want_reach0 = effective_light_reach(&lights[0]);
    match out[0] {
        RefLight::Sphere { radius, radiance, visible, reach, .. } => {
            assert!(!visible);
            assert!((radius - 0.15).abs() < 1.0e-6);
            assert!((reach - want_reach0).abs() < 1.0e-5, "reach {reach} vs {want_reach0}");
            let r_m = 0.15 * CELL_METERS;
            let want_r = 500.0 / (PI * r_m * r_m);
            assert!((radiance[0] - want_r).abs() / want_r < 1.0e-5);
        }
        other => panic!("expected Sphere, got {other:?}"),
    }

    // 1: Two-sided Rect in Lumens -> L = lumens / (2 * pi * area_m2).
    match out[1] {
        RefLight::Rect { half_u, half_v, radiance, two_sided, visible, reach, .. } => {
            assert!(!visible);
            assert!(two_sided);
            assert!((half_u[0] - 0.30).abs() < 1.0e-5);
            assert!((half_v[1] + 0.20).abs() < 1.0e-5);
            let want_reach1 = effective_light_reach(&lights[1]);
            assert!((reach - want_reach1).abs() < 1.0e-5);
            let area_m2 = (2.0 * 0.30 * CELL_METERS) * (2.0 * 0.20 * CELL_METERS);
            let want_g = 3000.0 / (2.0 * PI * area_m2);
            assert!((radiance[1] - want_g).abs() / want_g < 1.0e-5);
        }
        other => panic!("expected Rect, got {other:?}"),
    }

    // 2: One-sided Disc in Lumens -> L = lumens / (pi * area_m2).
    match out[2] {
        RefLight::Disc { normal, radius, radiance, two_sided, visible, reach, .. } => {
            assert!(!visible);
            assert!(!two_sided);
            assert_eq!(normal, [0.0, 0.0, -1.0]);
            assert!((radius - 0.25).abs() < 1.0e-6);
            assert!((reach - 6.0).abs() < 1.0e-5);
            let area_m2 = PI * (0.25 * CELL_METERS).powi(2);
            let want_b = 1500.0 / (PI * area_m2);
            assert!((radiance[2] - want_b).abs() / want_b < 1.0e-5);
        }
        other => panic!("expected Disc, got {other:?}"),
    }

    // 3: Point in Stylised units.
    match out[3] {
        RefLight::Point { intensity, reach, .. } => {
            assert!((reach - 4.0).abs() < 1.0e-5);
            let want_g = srgb_to_linear(0.5) * units.dynamic_light_candela;
            assert!((intensity[1] - want_g).abs() / want_g < 1.0e-5);
        }
        other => panic!("expected Point, got {other:?}"),
    }
}

#[test]
fn emissive_mesh_lights_translate_and_count_once() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let centre = p.at(1, 1);
    let world = b.finish(LevelMeta::default());
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    // Build an emissive flat panel facing down at z = 1.85 in the centre cell (~2,000 cd/m^2).
    let mut reg = AssetRegistry::empty();
    let emit_nits = 2000.0_f32;
    let factor = emit_nits / STYL_TO_NITS;
    let em_mat = MeshMaterial {
        name: "emissive_panel".to_string(),
        roughness: 0.5,
        metallic: 0.0,
        emissive: [factor, factor, factor],
        sampled_emitter: true,
        ..MeshMaterial::default()
    };

    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_quad(
        [[-0.25, -0.25, 0.0], [-0.25, 0.25, 0.0], [0.25, 0.25, 0.0], [0.25, -0.25, 0.0]],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
        0.5,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full_with_options(
        "em_panel",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![em_mat]);
    reg.add_mesh(asset, false).expect("add em_panel");

    let placements = vec![MeshPlacement {
        mesh_id: "em_panel",
        pose: Pose::new(centre, 0.5, 0.5, 0.0),
        z_offset: 1.85,
        ..MeshPlacement::default()
    }];
    let mut frame = reg.build_gpu_frame(&world, &placements);
    if frame.emissive_lights.is_empty() {
        extract_emissive_lights_for_frame(&mut frame, &reg.mesh_materials);
    }
    assert!(!frame.emissive_lights.is_empty(), "expected extracted R35 emissive mesh light");
    assert!(
        frame.instances.iter().any(|i| (i.meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0),
        "expected INST_FLAG_SAMPLED_EMITTER on emissive instance"
    );

    let cam_pose = Camera {
        cell: centre,
        pos: [0.5, 0.5, 1.0],
        yaw: FRAC_PI_2,
        pitch: -FRAC_PI_2,
        fov_y: 45.0_f32.to_radians(),
        ..Camera::default()
    };
    let mut units = EngineUnits::default();
    for slot in &mut units.cell_constants {
        *slot = Some(RefConstMaterial::lambert(0.5));
    }

    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: Some(&frame),
        registry: &reg,
        camera: cam_pose,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let translated = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    assert!(translated.scene.exclude_sampled_emitter_emission);
    assert!(!translated.scene.lights.is_empty(), "emissive_lights must translate into scene.lights");
    assert!(!translated.scene.mesh_materials.is_empty(), "mesh_materials must be wired from registry");

    let rcam = RefCamera::new(cam_pose, 16, 16);
    let cfg_nee = RefConfig { spp: 128, max_bounces: 2, threads: 4, ..RefConfig::default() };
    let img_nee = render_reference(&translated.scene, &rcam, RefCrop::full(16, 16), &cfg_nee).expect("render nee");

    // Independent baseline: remove extracted `lights` and let pure BSDF rays hit the emissive mesh directly.
    let mut direct_scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.5));
    direct_scene.meshes = Some(RefMeshes::from_frame(&frame));
    direct_scene.mesh_materials = &reg.mesh_materials;
    direct_scene.exclude_sampled_emitter_emission = false;
    let cfg_bsdf = RefConfig { spp: 512, max_bounces: 2, threads: 4, ..RefConfig::default() };
    let img_bsdf = render_reference(&direct_scene, &rcam, RefCrop::full(16, 16), &cfg_bsdf).expect("render bsdf");

    let mean_nee =
        img_nee.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / img_nee.radiance.len() as f64;
    let mean_bsdf =
        img_bsdf.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / img_bsdf.radiance.len() as f64;
    let rel = (mean_nee - mean_bsdf).abs() / mean_bsdf.max(1.0e-6);
    eprintln!("R35 single-count check: nee={mean_nee:.2}, bsdf_only={mean_bsdf:.2}, rel={:.2}%", rel * 100.0);
    assert!(mean_nee > 10.0, "expected lit floor under emissive fixture, got {mean_nee}");
    assert!(rel <= 0.12, "emissive mesh double-counted or mismatched: nee={mean_nee:.2} vs bsdf={mean_bsdf:.2}");
}

#[test]
fn material_table_glass_huge_textures_and_r19_world_uvs() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 1, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    for cx in 0..4u32 {
        b.cell_mut(p.at(cx, 0)).uv_origin = UvOrigin { x: cx as u8, y: 0, turn: 0, mirror: false };
    }
    let world = b.finish(LevelMeta::default());
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    // Register a 2-stripe override with R19 `world_uv = true, scale = 4.0, macro_strength = 0.25`.
    // Left half of texture (u in [0, 0.5)) is bright (230), right half (u in [0.5, 1)) is dark (30).
    let side = 64u32;
    let mut alb = Vec::with_capacity((side * side * 4) as usize);
    let mut nrm = Vec::with_capacity((side * side * 4) as usize);
    let mut orm = Vec::with_capacity((side * side * 4) as usize);
    for _y in 0..side {
        for x in 0..side {
            let v = if x < side / 2 { 230u8 } else { 30u8 };
            alb.extend_from_slice(&[v, v, v, 255]);
            nrm.extend_from_slice(&[128, 128, 255, 255]);
            orm.extend_from_slice(&[255, 220, 0, 255]);
        }
    }
    let mut ov = MaterialOverride::new(AtlasImage { width: side, height: side, rgba: alb });
    ov.normal = Some(AtlasImage { width: side, height: side, rgba: nrm });
    ov.orm = Some(AtlasImage { width: side, height: side, rgba: orm });
    ov.scale = 4.0;
    ov.world_uv = true;
    ov.macro_strength = 0.25;
    reg.set_material_override(mat::CONCRETE, ov).expect("set world_uv override");

    // Register a solid-glass material + a 2048 huge texture class layer.
    let glass_mat = MeshMaterial {
        name: "bottle_glass".to_string(),
        transmission: 1.0,
        ior: 1.52,
        thickness: 0.08,
        attenuation_distance: 0.20,
        attenuation_color: [0.7, 0.9, 0.75],
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [1.0, 1.0, 1.0, 1.0], 0.05, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full_with_options(
        "glass_cube",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![glass_mat]);
    reg.add_mesh(asset, false).expect("add glass_cube");
    reg.huge_mesh_textures.push(vec![180u8; 2048 * 2048 * 4].into());

    let mut units = EngineUnits::default();
    for slot in &mut units.cell_constants {
        *slot = Some(RefConstMaterial::lambert(0.5));
    }

    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: None,
        registry: &reg,
        camera: Camera { cell: p.at(0, 0), pos: [0.5, 0.5, 1.0], yaw: 0.0, pitch: -FRAC_PI_2, ..Camera::default() },
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        dynamic_lights: &[DynamicLightInput {
            cell: p.at(0, 0),
            pos: [0.5, 0.5, 1.8],
            intensity: 1000.0,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        }],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };

    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    assert_eq!(tr.scene.textures.huge.len(), 1);
    assert!(tr.scene.mesh_materials.len() >= 2, "glass material must populate scene.mesh_materials");
    let gm = tr.scene.mesh_materials[1];
    assert!((gm.params[3] - 1.52).abs() < 1.0e-5, "glass ior");
    assert_eq!(f32::from_bits(gm.flags[3]), 0.20, "glass attenuation_distance");

    let ov_ref = tr.scene.cell_overrides[mat::CONCRETE as usize].expect("concrete override");
    assert!((ov_ref.scale - 4.0).abs() < 1.0e-5);
    let wuv = tr.scene.cell_world_uv[mat::CONCRETE as usize];
    assert!((wuv.world_uv_scale - 4.0).abs() < 1.0e-5);
    assert!((wuv.macro_strength - 0.25).abs() < 1.0e-5);

    // Sample cell (0,0) vs cell (2,0) directly downward under an identical point light: with
    // `world_uv = true, scale = 4.0`, cell 0 maps u in [0, 0.25) (bright 230) and cell 2 maps
    // u in [0.5, 0.75) (dark 30), whereas per-cell UV would give identical radiance in both cells!
    let render_cell = |cx: u32| -> f32 {
        let cid = p.at(cx, 0);
        let dl = [DynamicLightInput {
            cell: cid,
            pos: [0.5, 0.5, 1.5],
            intensity: 1000.0,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        }];
        let cam = Camera {
            cell: cid,
            pos: [0.5, 0.5, 1.2],
            yaw: 0.0,
            pitch: -FRAC_PI_2,
            fov_y: 25.0_f32.to_radians(),
            ..Camera::default()
        };
        let rp = RefPose { dynamic_lights: &dl, camera: cam, ..pose.clone() };
        let t = ref_scene_from_pose(&rp, RefEnvironment::Black, &units).expect("translate cell");
        let img = render_reference(
            &t.scene,
            &RefCamera::new(cam, 8, 8),
            RefCrop::full(8, 8),
            &RefConfig { spp: 16, max_bounces: 0, threads: 2, ..RefConfig::default() },
        )
        .expect("render");
        img.radiance.iter().map(|&c| luminance(c)).sum::<f32>() / img.radiance.len() as f32
    };
    let l0 = render_cell(0);
    let l2 = render_cell(2);
    assert!(l0 > l2 * 10.0, "expected world-UV bright cell 0 ({l0:.3}) >> dark cell 2 ({l2:.3})");
}

#[test]
fn gpu_lit_room_and_physical_sky_align_with_reference() {
    let Some(ctx) = test_support::physical_context_or_skip("gpu_lit_room_and_physical_sky_align_with_reference") else {
        return;
    };

    // 1. Lit interior room: cell overrides + ceiling luminaire (custom profile) + shadowed dynamic spot.
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(1, 1)).light = Light::On;
    b.cell_mut(p.at(1, 1)).light_profile = 1;
    let world = b.finish(LevelMeta::default());
    let lb = bake(&world, &BakeConfig::default());
    let cells = pack_cells(&world, &lb);

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(mat::CONCRETE, solid_override([170, 170, 170], 220, 64)).expect("floor");
    reg.set_material_override(mat::PLASTER, solid_override([190, 185, 178], 225, 64)).expect("wall");
    reg.set_material_override(mat::CEIL_TILE, solid_override([200, 200, 200], 230, 64)).expect("ceil");

    let custom_prof =
        LightProfile { color: [1.0, 0.96, 0.90], lumens: 3000.0, size: [0.52, 0.32], spot_cos: 0.0, two_sided: false };
    let profiles = vec![LightProfile::default(), custom_prof];
    let dyn_lights = vec![DynamicLightInput {
        cell: p.at(1, 1),
        pos: [0.5, 0.5, 1.6],
        radius: 0.0,
        color: [0.95, 0.9, 0.85],
        intensity: 600.0,
        spot_dir: [0.0, 0.0, -1.0],
        spot_cos: 0.7,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    }];
    let cam = Camera {
        cell: p.at(0, 1),
        pos: [0.35, 0.5, 0.9],
        yaw: 0.0,
        pitch: -0.35,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: None,
        registry: &reg,
        camera: cam,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        dynamic_lights: &dyn_lights,
        light_color: FrameScene::default().light_color,
        time_secs: 0.0,
    };

    let size = (128u32, 72u32);
    let crop = RefCrop { x: 24, y: 20, w: 80, h: 40 };

    let units = EngineUnits { light_profiles: profiles.clone(), ..EngineUnits::default() };
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate room");
    let ref_img = render_reference(
        &tr.scene,
        &RefCamera::new(cam, size.0, size.1),
        crop,
        &RefConfig { spp: 128, max_bounces: 8, primary_range: GPU_PRIMARY_RANGE, threads: 4, ..RefConfig::default() },
    )
    .expect("render ref room");

    for denoise in [Denoise::Filtered, Denoise::Raw] {
        let gpu = render_gpu_linear_with(
            &ctx,
            &pose,
            &GpuCompareConfig { size, quality: RayQuality::High, ev100: 8.0, frames: 32, denoise },
            &profiles,
            None,
        )
        .expect("render gpu room");
        let mut gpu_crop = Vec::with_capacity((crop.w * crop.h) as usize);
        for row in 0..crop.h {
            let off = ((crop.y + row) * gpu.width + crop.x) as usize;
            gpu_crop.extend_from_slice(&gpu.radiance[off..off + crop.w as usize]);
        }
        let (valid, misaligned) = build_valid_mask(&ref_img, &gpu.radiance, &gpu.saturated, &gpu.gbuffer);
        let rep = compare(
            &CompareInput {
                width: crop.w,
                height: crop.h,
                test: &gpu_crop,
                reference: &ref_img.radiance,
                ref_variance: Some(&ref_img.variance),
                valid: &valid,
            },
            gpu.pre_exposure,
            &[],
            None,
        );
        eprintln!(
            "R74d lit room ({denoise:?}): valid={} misaligned={} mare={:.4} ssim={:.4}",
            rep.valid_pixels, misaligned, rep.mare, rep.ssim
        );
        assert!(rep.valid_pixels > 1000, "expected >1000 valid pixels");
        assert_eq!(misaligned, 0, "expected zero misaligned pixels in lit room");
        assert!(rep.mare <= 0.18, "lit room ({denoise:?}) MARE {:.4} > 0.18", rep.mare);
    }

    // 2. Physical sky + height fog zeroing + `last_sky_frame()` sun/sky alignment.
    let mut b2 = WorldBuilder::new();
    let patch = b2.euclidean_room(8, 8, 0.0, 6.0, mat::CONCRETE, mat::PLASTER, mat::CONCRETE, true, 0);
    b2.open_boundary(&patch);
    let world_sky = b2.finish(LevelMeta::default());
    let cells_sky = pack_cells(&world_sky, &LightBake::flat(world_sky.len(), 0.0));
    let elev = 35.0_f32.to_radians();
    let sky_phys = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_illuminance_lux: 100_000.0,
        height_fog: HeightFog {
            falloff: 0.4,
            base_height: 0.0,
            phase_g: 0.6,
            max_opacity: 0.9,
            ..HeightFog::default()
        },
        ..SkySettings::default()
    };
    let cam_sky = Camera {
        cell: patch.at(4, 4),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: -0.75,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose_sky = RefPose {
        world: &world_sky,
        cells: &cells_sky,
        meshes: None,
        registry: &reg,
        camera: cam_sky,
        sky: sky_phys,
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };

    let (eq, cap_sun) = capture_sky_and_sun_gpu(&ctx, &sky_phys, 0.0, None).expect("capture physical sky");
    assert!(cap_sun.is_some(), "expected captured physical sun from last_sky_frame()");
    let tr_sky =
        ref_scene_from_pose_with_sun(&pose_sky, RefEnvironment::Equirect(eq), cap_sun, &EngineUnits::default())
            .expect("translate physical sky");

    let sky_crop = RefCrop { x: 32, y: 24, w: 64, h: 32 };
    let ref_sky = render_reference(
        &tr_sky.scene,
        &RefCamera::new(cam_sky, size.0, size.1),
        sky_crop,
        &RefConfig { spp: 64, max_bounces: 4, primary_range: GPU_PRIMARY_RANGE, threads: 4, ..RefConfig::default() },
    )
    .expect("render ref sky");
    let gpu_sky = render_gpu_linear(
        &ctx,
        &pose_sky,
        &GpuCompareConfig { size, quality: RayQuality::High, ev100: 14.0, frames: 16, denoise: Denoise::Filtered },
    )
    .expect("render gpu sky");
    assert!(gpu_sky.sky_frame.is_some(), "GpuLinear must expose last_sky_frame()");

    let mut gpu_sky_crop = Vec::with_capacity((sky_crop.w * sky_crop.h) as usize);
    for row in 0..sky_crop.h {
        let off = ((sky_crop.y + row) * gpu_sky.width + sky_crop.x) as usize;
        gpu_sky_crop.extend_from_slice(&gpu_sky.radiance[off..off + sky_crop.w as usize]);
    }
    let (valid_sky, misaligned_sky) =
        build_valid_mask(&ref_sky, &gpu_sky.radiance, &gpu_sky.saturated, &gpu_sky.gbuffer);
    let rep_sky = compare(
        &CompareInput {
            width: sky_crop.w,
            height: sky_crop.h,
            test: &gpu_sky_crop,
            reference: &ref_sky.radiance,
            ref_variance: Some(&ref_sky.variance),
            valid: &valid_sky,
        },
        gpu_sky.pre_exposure,
        &[],
        None,
    );
    eprintln!(
        "R74d physical sky courtyard: valid={} misaligned={} mare={:.4} ssim={:.4}",
        rep_sky.valid_pixels, misaligned_sky, rep_sky.mare, rep_sky.ssim
    );
    assert!(rep_sky.valid_pixels > 500);
    assert_eq!(misaligned_sky, 0);
    assert!(rep_sky.mare <= 0.12, "physical sky courtyard MARE {:.4} > 0.12", rep_sky.mare);
}
