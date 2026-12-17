//! R55b whole-wave GPU validation tests of physical shading (the realism demo's own checks are
//! listed in `docs/ARCHITECTURE.md`, *Realism demo checks*):
//! 1. Multi-bounce probe furnace (within 5% of analytic equilibrium).
//! 2. Glass transmittance — thin pane and solid volume slab (within 5% of analytic).
//! 3. Auto-exposure equality — interior (~300 lux) vs exterior (100k lux) display luminance (within 15%).
//! 4. RIS sum accuracy across multiple luminaires + dynamic lights (`R34`, within 5%).
//! 5. Shadowed rect & spot light penumbra/umbra and 0.15-cell contact box against CPU reference `R74` (within 15%).
//! 6. Spot light 5 portal hops away (`R33a`).
//! 7. Mesh-wall leak room against CPU reference `R74` (dark-side irradiance ratio within 5% of reference's).
//! 8. Tangent orientation across floor, wall, mirrored instance, and mirrored portal (`R52`).
//! 9. Ground illuminance at 35° sun against `R22` atmosphere model.
//! 10. Zero NaN/Inf in `read_resolved`, probe atlas, and denoiser history targets across demo poses.

use manifold_assets::math::{linear_to_srgb, srgb_to_linear};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshOrigin, NO_MESH_TEX, PartBuilder, TANGENT_PRESENT_BIT, TextureSize, load_gltf_bytes_with_options,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{AutoExposure, Camera, ExposureMode};
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Pose, SkyModel, SkySettings, UvOrigin, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::atmosphere::{Atmosphere, AtmosphereParams};
use manifold_render::probes::{PROBE_SCALE, PROBES_PER_CELL, sh_irradiance};
use manifold_render::realism_demo::{DemoPoseId, DemoSet, DemoSuite};
use manifold_render::reference::{
    CompareInput, EngineUnits, GPU_PRIMARY_RANGE, GpuCompareConfig, RefCamera, RefConfig, RefCrop, RefEnvironment,
    RefPose, build_valid_mask, capture_sky_and_sun_gpu, compare, luminance, ref_scene_from_pose,
    ref_scene_from_pose_with_sun, render_gpu_linear_with, render_reference,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, DynamicLightInput, FrameScene, GpuContext, LightProfile, LightShape, LightUnits, QualityPreset,
    RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::{FRAC_PI_2, PI};

fn srgb_byte(lin: f32) -> u8 {
    (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0).round() as u8
}

fn flat_override(lin_rgb: [f32; 3], rough: f32) -> MaterialOverride {
    let r = srgb_byte(lin_rgb[0]);
    let g = srgb_byte(lin_rgb[1]);
    let b = srgb_byte(lin_rgb[2]);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [r, g, b, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rb, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1.0e-8 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, -1.0] }
}

fn phys_cfg(size: (u32, u32), quality: RayQuality, denoise: Denoise) -> RenderConfig {
    RenderConfig {
        shading: ShadingModel::Physical,
        quality,
        denoise,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    }
}

fn patch_mean_luma(pixels: &[[f32; 4]], w: u32, h: u32, cx: u32, cy: u32, half: u32) -> f32 {
    let x0 = cx.saturating_sub(half);
    let y0 = cy.saturating_sub(half);
    let x1 = (cx + half + 1).min(w);
    let y1 = (cy + half + 1).min(h);
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixels[(y * w + x) as usize];
            sum += f64::from(luma([p[0], p[1], p[2]]));
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (sum / n as f64) as f32 }
}

fn patch_mean_rgb(pixels: &[[f32; 4]], w: u32, h: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> [f32; 3] {
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    let mut sum = [0.0f64; 3];
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixels[(y * w + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
            n += 1;
        }
    }
    let inv = 1.0 / n.max(1) as f64;
    [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn authored_unit_opts() -> MeshImportOptions {
    MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) }
}

/// 1. Multi-bounce probe furnace (within 5% of analytic equilibrium `L_e / (1 - rho)`).
#[test]
fn t01_multi_bounce_probe_furnace_within_5pct() {
    let Some(ctx) = physical_context_or_skip("t01_multi_bounce_probe_furnace_within_5pct") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let c0 = room.at(0, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let a_lin = 0.50f32;
    let a_srgb = linear_to_srgb(a_lin);
    // Keep L_e = 0.06 * 614.4 = 36.86 cd/m² (< 50 cd/m² R35 threshold) so the enclosing furnace
    // box is not extracted as a single sampled area light.
    let emit_factor = 0.06f32;
    let l_e = emit_factor * STYL_TO_NITS;

    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    // Stay strictly inside WALL_T = 0.06 (`[0.09, 0.91]^2 x [0.03, 1.47]`) while enclosing all 16
    // cell probes (`[0.25, 0.75]^2 x [0.15, 1.35]`).
    let hx = 0.41f32;
    let z0 = 0.03f32;
    let z1 = 1.47f32;
    let col = [a_srgb, a_srgb, a_srgb, 1.0];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    pb.add_quad_uv([[-hx, -hx, z0], [hx, -hx, z0], [hx, hx, z0], [-hx, hx, z0]], uv, [0.0, 0.0, 1.0], col, 1.0, 0.0);
    pb.add_quad_uv([[-hx, hx, z1], [hx, hx, z1], [hx, -hx, z1], [-hx, -hx, z1]], uv, [0.0, 0.0, -1.0], col, 1.0, 0.0);
    pb.add_quad_uv([[hx, -hx, z0], [hx, -hx, z1], [hx, hx, z1], [hx, hx, z0]], uv, [-1.0, 0.0, 0.0], col, 1.0, 0.0);
    pb.add_quad_uv([[-hx, hx, z0], [-hx, hx, z1], [-hx, -hx, z1], [-hx, -hx, z0]], uv, [1.0, 0.0, 0.0], col, 1.0, 0.0);
    pb.add_quad_uv([[hx, hx, z0], [hx, hx, z1], [-hx, hx, z1], [-hx, hx, z0]], uv, [0.0, -1.0, 0.0], col, 1.0, 0.0);
    pb.add_quad_uv([[-hx, -hx, z0], [-hx, -hx, z1], [hx, -hx, z1], [hx, -hx, z0]], uv, [0.0, 1.0, 0.0], col, 1.0, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;

    let mat_def = MeshMaterial {
        name: "furnace_wall".into(),
        emissive: [emit_factor; 3],
        roughness: 1.0,
        metallic: 0.0,
        double_sided: true,
        authored: true,
        ..MeshMaterial::default()
    };
    let asset = MeshAsset::finish_full_with_options(
        "furnace_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![part],
        Vec::new(),
        Vec::new(),
        authored_unit_opts(),
    )
    .with_materials(vec![mat_def]);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).expect("add furnace");
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "furnace_box", pose: Pose::new(c0, 0.5, 0.5, 0.0), ..Default::default() }],
    );

    let ev100 = 7.0;
    let p_exp = ev100_to_exposure(ev100);
    let cam = Camera { cell: c0, pos: [0.5, 0.5, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let mut r = renderer_for(&ctx, phys_cfg((128, 72), RayQuality::High, Denoise::Raw));
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 192), 192);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);

    let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
    let mut probe_sum = 0.0f64;
    for p in 0..PROBES_PER_CELL {
        let pr = atlas.probe(c0, p);
        let un = |sh: [f32; 4]| {
            [
                sh[0] / PROBE_SCALE,
                sh[1] / PROBE_SCALE,
                sh[2] / PROBE_SCALE,
                sh[3] / PROBE_SCALE,
            ]
        };
        let er = sh_irradiance(un(pr[0]), [0.0, 0.0, 1.0]) / PI;
        let eg = sh_irradiance(un(pr[1]), [0.0, 0.0, 1.0]) / PI;
        let eb = sh_irradiance(un(pr[2]), [0.0, 0.0, 1.0]) / PI;
        probe_sum += f64::from(luma([er, eg, eb]));
    }
    let probe_l = (probe_sum / f64::from(PROBES_PER_CELL)) as f32;

    let lin = read_resolved_linear(&ctx, &r);
    let res_l = (lin.iter().map(|p| f64::from(luma([p[0], p[1], p[2]])) / f64::from(p_exp)).sum::<f64>()
        / lin.len() as f64) as f32;

    let f_avg = 0.04 + 0.96 / 21.0;
    let rho = a_lin * (1.0 - f_avg);
    let expected = l_e / (1.0 - rho);
    let rel_probe = (probe_l - expected).abs() / expected;
    let rel_res = (res_l - expected).abs() / expected;
    eprintln!(
        "R55b T01 probe furnace: probe_L={probe_l:.2} ({:.2}%), resolved_L={res_l:.2} ({:.2}%), expected={expected:.2}",
        rel_probe * 100.0,
        rel_res * 100.0
    );
    assert!(rel_probe <= 0.05, "probe furnace error {:.2}% > 5%", rel_probe * 100.0);
    assert!(rel_res <= 0.05, "resolved furnace error {:.2}% > 5%", rel_res * 100.0);
}

/// Test 2: Glass transmittance — thin glass pane and solid glass slab with Beer-Lambert absorption
/// (within 5% of analytic normal-incidence transmittance).
#[test]
fn t02_glass_transmittance_thin_and_solid_within_5pct() {
    let Some(ctx) = physical_context_or_skip("t02_glass_transmittance_thin_and_solid_within_5pct") else {
        return;
    };

    const MAT_BACK: u8 = 200;
    const MAT_BLACK: u8 = 201;

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 1, 0.0, 2.0, MAT_BLACK, MAT_BLACK, MAT_BLACK, false, 0);
    // Back wall of cell (2, 0) emits uniform known linear radiance; all other walls are black.
    wb.cell_mut(room.at(2, 0)).wall_mat = MAT_BACK;
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut back_ov = flat_override([0.02, 0.02, 0.02], 1.0);
    back_ov.emissive = [1.0, 1.0, 1.0];
    back_ov.emissive_strength = 0.5;
    let black_ov = flat_override([0.0, 0.0, 0.0], 1.0);

    // Thin glass pane (ior = 1.5, transmission = 1.0, thickness = 0).
    let mut pb_thin = PartBuilder::new(0);
    pb_thin.set_texture(NO_MESH_TEX);
    pb_thin.add_quad(
        [[0.0, -0.45, 0.1], [0.0, -0.45, 1.9], [0.0, 0.45, 1.9], [0.0, 0.45, 0.1]],
        [-1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        0.0,
        0.0,
    );
    let mut thin_part = pb_thin.finish();
    thin_part.surface.material = 1;
    let thin_mat = MeshMaterial {
        name: "thin_glass".into(),
        roughness: 0.0,
        metallic: 0.0,
        transmission: 1.0,
        ior: 1.5,
        double_sided: true,
        ..MeshMaterial::default()
    };
    let thin_asset = MeshAsset::finish_full_with_options(
        "thin_pane",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![thin_part],
        Vec::new(),
        Vec::new(),
        authored_unit_opts(),
    )
    .with_materials(vec![thin_mat]);

    // Solid glass slab: 0.10 cells = 0.20 m thick along X, Beer-Lambert green tint.
    let slab_half_x = 0.05f32;
    let slab_thick_m = 2.0 * slab_half_x * 2.0; // 0.20 m
    let att_dist_m = 0.25f32;
    let att_col = [0.55f32, 0.85, 0.65];
    let mut pb_solid = PartBuilder::new(0);
    pb_solid.set_texture(NO_MESH_TEX);
    pb_solid.add_box([-slab_half_x, -0.45, 0.1], [slab_half_x, 0.45, 1.9], [1.0, 1.0, 1.0, 1.0], 0.0, 0.0);
    let mut solid_part = pb_solid.finish();
    solid_part.surface.material = 1;
    let solid_mat = MeshMaterial {
        name: "solid_glass".into(),
        roughness: 0.0,
        metallic: 0.0,
        transmission: 1.0,
        ior: 1.5,
        thickness: slab_thick_m,
        attenuation_distance: att_dist_m,
        attenuation_color: att_col,
        ..MeshMaterial::default()
    };
    let solid_asset = MeshAsset::finish_full_with_options(
        "solid_slab",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![solid_part],
        Vec::new(),
        Vec::new(),
        authored_unit_opts(),
    )
    .with_materials(vec![solid_mat]);

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_BACK, back_ov).unwrap();
    reg.set_material_override(MAT_BLACK, black_ov).unwrap();
    reg.add_mesh(thin_asset, false).unwrap();
    reg.add_mesh(solid_asset, false).unwrap();

    let size = (128u32, 72u32);
    let cam = Camera {
        cell: room.at(0, 0),
        pos: [0.3, 0.5, 1.0],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 35.0_f32.to_radians(),
        ..Camera::default()
    };
    let ev100 = 8.0;
    let p_exp = ev100_to_exposure(ev100);

    let measure_center = |mesh_id: Option<&str>| -> [f32; 3] {
        let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let frame = mesh_id.map(|id| {
            reg.build_gpu_frame(
                &world,
                &[MeshPlacement { mesh_id: id, pose: Pose::new(room.at(1, 0), 0.5, 0.5, 0.0), ..Default::default() }],
            )
        });
        render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: frame.as_ref(),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(ev100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let rgb = patch_mean_rgb(&lin, size.0, size.1, size.0 / 2 - 8, size.1 / 2 - 8, 16, 16);
        [rgb[0] / p_exp, rgb[1] / p_exp, rgb[2] / p_exp]
    };

    let bg = measure_center(None);
    let thin = measure_center(Some("thin_pane"));
    let solid = measure_center(Some("solid_slab"));

    // Normal-incidence Fresnel F0 for n = 1.5 is ((1.5 - 1) / (1.5 + 1))^2 = 0.04.
    let f0 = 0.04f32;
    let want_thin = 1.0 - f0; // 0.96
    let got_thin = luma(thin) / luma(bg).max(1.0e-6);
    let err_thin = (got_thin - want_thin).abs() / want_thin;

    // Solid glass: two Fresnel interfaces `(1 - F0)^2` times Beer-Lambert `exp(-d * (-ln(C) / d_att))`.
    let mut max_err_solid = 0.0f32;
    let mut got_solid = [0.0f32; 3];
    let mut want_solid = [0.0f32; 3];
    for ch in 0..3 {
        let sigma = -att_col[ch].ln() / att_dist_m;
        want_solid[ch] = (1.0 - f0) * (1.0 - f0) * (-sigma * slab_thick_m).exp();
        got_solid[ch] = solid[ch] / bg[ch].max(1.0e-6);
        max_err_solid = max_err_solid.max((got_solid[ch] - want_solid[ch]).abs() / want_solid[ch]);
    }
    eprintln!(
        "R55b T02 glass: thin={got_thin:.4} (want {want_thin:.4}, err={:.2}%), solid={got_solid:?} (want {want_solid:?}, max_err={:.2}%)",
        err_thin * 100.0,
        max_err_solid * 100.0
    );
    assert!(err_thin <= 0.05, "thin glass transmittance err {:.2}% > 5%", err_thin * 100.0);
    assert!(max_err_solid <= 0.05, "solid glass transmittance max err {:.2}% > 5%", max_err_solid * 100.0);
}

/// Test 3: Auto-exposure equality — ~300 lux interior vs 100k lux sunlit exterior display luminance
/// within 15%.
#[test]
fn t03_auto_exposure_interior_vs_exterior_within_15pct() {
    let Some(ctx) = physical_context_or_skip("t03_auto_exposure_interior_vs_exterior_within_15pct") else {
        return;
    };

    const MAT_GREY: u8 = 200;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_GREY, flat_override([0.35, 0.35, 0.35], 0.90)).unwrap();

    // Interior: 4x4 room lit by 4 ceiling luminaires (~300 lux on floor).
    let mut wb_in = WorldBuilder::new();
    let p_in = wb_in.euclidean_room(4, 4, 0.0, 1.5, MAT_GREY, MAT_GREY, MAT_GREY, false, 0);
    for &(x, y) in &[(1, 1), (2, 1), (1, 2), (2, 2)] {
        wb_in.cell_mut(p_in.at(x, y)).light = Light::On;
        wb_in.cell_mut(p_in.at(x, y)).light_profile = 1;
    }
    let world_in = wb_in.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cells_in = pack_cells(&world_in, &bake(&world_in, &BakeConfig::default()));
    let profiles = vec![
        LightProfile::default(),
        LightProfile { color: [1.0, 0.96, 0.90], lumens: 1_200.0, size: [0.52, 0.32], spot_cos: 0.0, two_sided: false },
    ];

    // Exterior: 8x8 open-sky courtyard under 100,000 lux physical sun at 35°.
    let mut wb_ex = WorldBuilder::new();
    let p_ex = wb_ex.euclidean_room(8, 8, 0.0, 6.0, MAT_GREY, MAT_GREY, MAT_GREY, true, 0);
    wb_ex.open_boundary(&p_ex);
    let elev = 35.0_f32.to_radians();
    let sky_ex = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world_ex =
        wb_ex.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, sky: sky_ex, ..LevelMeta::default() });
    let cells_ex = pack_cells(&world_ex, &LightBake::flat(world_ex.len(), 0.0));

    let size = (160u32, 90u32);
    let render_auto =
        |world: &World, cells: &[manifold_core::gpu::GpuCell], cam: Camera, sky: SkySettings| -> (f32, f32) {
            let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Filtered));
            r.upload_cells(&ctx.device, &ctx.queue, cells);
            r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
            r.upload_light_profiles(&ctx.queue, &profiles);
            let mut scene = FrameScene {
                world: Some(world),
                camera: cam,
                sky,
                fog_density: 0.0,
                time_secs: 0.0,
                ..FrameScene::default()
            };
            scene.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
            scene.post.bloom_intensity = 0.0;
            let mut rgba = Vec::new();
            for f in 0..40u32 {
                scene.reset_history = f == 0;
                scene.time_secs = f as f32 * 0.25;
                let (buf, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                rgba = buf;
            }
            let ev = r.read_exposure(&ctx.device, &ctx.queue).expect("exposure").ev100;
            let mean_y = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| {
                    let rgb = [
                        srgb_to_linear(p[0] as f32 / 255.0),
                        srgb_to_linear(p[1] as f32 / 255.0),
                        srgb_to_linear(p[2] as f32 / 255.0),
                    ];
                    f64::from(luma(rgb))
                })
                .sum::<f64>()
                / (rgba.len() / 4) as f64;
            (mean_y as f32, ev)
        };

    let cam_in = Camera {
        cell: p_in.at(0, 1),
        pos: [0.35, 0.5, 0.85],
        yaw: 0.0,
        pitch: -0.35,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam_ex = Camera {
        cell: p_ex.at(3, 3),
        pos: [0.5, 0.5, 0.90],
        yaw: 0.0,
        pitch: -0.50,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };

    let (y_in, ev_in) = render_auto(&world_in, &cells_in, cam_in, world_in.meta.sky);
    let (y_ex, ev_ex) = render_auto(&world_ex, &cells_ex, cam_ex, sky_ex);
    let rel = (y_in - y_ex).abs() / y_in.max(y_ex).max(1.0e-6);
    eprintln!(
        "R55b T03 auto-exposure: interior Y={y_in:.4} (EV100={ev_in:.2}), exterior Y={y_ex:.4} (EV100={ev_ex:.2}), rel={:.2}%",
        rel * 100.0
    );
    assert!(
        ev_ex - ev_in >= 5.0,
        "expected large EV separation between exterior ({ev_ex:.2}) and interior ({ev_in:.2})"
    );
    assert!(rel <= 0.15, "auto-exposure display luminance mismatch {:.2}% > 15%", rel * 100.0);
}

/// Test 4: RIS sum accuracy across multiple luminaires + dynamic lights (`R34`):
/// combined 4-light render equals sum of 4 single-light renders within 5%.
#[test]
fn t04_ris_sum_across_luminaires_and_dynamic_lights() {
    let Some(ctx) = physical_context_or_skip("t04_ris_sum_across_luminaires_and_dynamic_lights") else {
        return;
    };

    const MAT_FLOOR: u8 = 200;
    const MAT_WALL: u8 = 201;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override([0.5, 0.5, 0.5], 0.95)).unwrap();
    reg.set_material_override(MAT_WALL, flat_override([0.0, 0.0, 0.0], 1.0)).unwrap();

    let profiles = vec![
        LightProfile::default(),
        LightProfile { color: [1.0, 0.85, 0.70], lumens: 2_200.0, size: [0.52, 0.32], spot_cos: 0.0, two_sided: false },
    ];
    let dyn_a = DynamicLightInput {
        cell: 4, // (1, 1)
        pos: [0.30, 0.35, 1.50],
        radius: 0.0,
        color: [0.80, 0.95, 1.0],
        intensity: 1_800.0,
        spot_dir: [0.0, 0.0, -1.0],
        shape: LightShape::Rect,
        units: LightUnits::Lumens,
        half_size: [0.22, 0.16],
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let dyn_b = DynamicLightInput {
        cell: 4,
        pos: [0.72, 0.68, 1.45],
        radius: 0.0,
        color: [1.0, 0.92, 0.80],
        intensity: 450.0,
        shape: LightShape::Sphere,
        units: LightUnits::Candela,
        half_size: [0.10, 0.0],
        casts_shadow: true,
        ..DynamicLightInput::default()
    };

    let build_room = |lum0: bool, lum1: bool| -> (World, Vec<manifold_core::gpu::GpuCell>, u32) {
        let mut wb = WorldBuilder::new();
        let p = wb.euclidean_room(3, 3, 0.0, 2.0, MAT_FLOOR, MAT_WALL, MAT_WALL, false, 0);
        if lum0 {
            wb.cell_mut(p.at(0, 1)).light = Light::On;
            wb.cell_mut(p.at(0, 1)).light_profile = 1;
        }
        if lum1 {
            wb.cell_mut(p.at(2, 1)).light = Light::On;
            wb.cell_mut(p.at(2, 1)).light_profile = 1;
        }
        let world = wb.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            ..LevelMeta::default()
        });
        let cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));
        (world, cells, p.at(1, 1))
    };

    let size = (128u32, 72u32);
    let ev100 = 8.0;
    let p_exp = ev100_to_exposure(ev100);

    let measure = |lum0: bool, lum1: bool, dyns: &[DynamicLightInput]| -> f32 {
        let (world, cells, centre) = build_room(lum0, lum1);
        let cam = Camera {
            cell: centre,
            pos: [0.5, 0.5, 1.15],
            yaw: 0.0,
            pitch: -FRAC_PI_2 + 0.01,
            fov_y: 45.0_f32.to_radians(),
            ..Camera::default()
        };
        let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_light_profiles(&ctx.queue, &profiles);
        let mut scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky: world.meta.sky,
            fog_density: 0.0,
            dynamic_lights: dyns,
            post: manual_exposure(ev100),
            ..FrameScene::default()
        };
        // Average over 64 independent Raw frames so RIS stochastic variance is tiny (< 1%).
        let mut acc = 0.0f64;
        let frames = 64u32;
        for f in 0..frames {
            scene.reset_history = f == 0;
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            acc += f64::from(patch_mean_luma(&lin, size.0, size.1, size.0 / 2, size.1 / 2, 18)) / f64::from(p_exp);
        }
        (acc / f64::from(frames)) as f32
    };

    let combined = measure(true, true, &[dyn_a, dyn_b]);
    let s0 = measure(true, false, &[]);
    let s1 = measure(false, true, &[]);
    let s2 = measure(false, false, &[dyn_a]);
    let s3 = measure(false, false, &[dyn_b]);
    let sum = s0 + s1 + s2 + s3;
    let rel = (combined - sum).abs() / sum.max(1.0e-6);
    eprintln!(
        "R55b T04 RIS sum: combined={combined:.3}, sum={sum:.3} (l0={s0:.3}, l1={s1:.3}, da={s2:.3}, db={s3:.3}), rel={:.2}%",
        rel * 100.0
    );
    assert!(sum > 5.0, "expected non-trivial floor radiance, got {sum:.3}");
    assert!(rel <= 0.05, "RIS sum error {:.2}% > 5%", rel * 100.0);
}

/// Test 5: Shadowed rect & spot light penumbra/umbra AND 0.15-cell contact box against CPU reference
/// `R74` (both within 15%).
#[test]
fn t05_shadowed_rect_spot_and_contact_box_vs_reference() {
    let Some(ctx) = physical_context_or_skip("t05_shadowed_rect_spot_and_contact_box_vs_reference") else {
        return;
    };

    // Part A: Shadowed rect area light + shadowed spot light casting umbra & soft penumbra behind
    // an elevated opaque box occluder onto a neutral matte floor.
    const MAT_FLOOR: u8 = 200;
    const MAT_WALL: u8 = 201;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override([0.45, 0.45, 0.45], 0.90)).unwrap();
    reg.set_material_override(MAT_WALL, flat_override([0.35, 0.35, 0.35], 0.90)).unwrap();

    let mut pb_occ = PartBuilder::new(0);
    pb_occ.set_texture(NO_MESH_TEX);
    pb_occ.add_box([-0.14, -0.14, 0.35], [0.14, 0.14, 0.65], [0.25, 0.25, 0.25, 1.0], 0.85, 0.0);
    let occ_asset = MeshAsset::finish_full_with_options(
        "shadow_blocker",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb_occ.finish()],
        Vec::new(),
        Vec::new(),
        authored_unit_opts(),
    );
    reg.add_mesh(occ_asset, false).unwrap();

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 2.0, MAT_FLOOR, MAT_WALL, MAT_WALL, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "shadow_blocker",
            pose: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0),
            ..Default::default()
        }],
    );

    let dyns = vec![
        DynamicLightInput {
            cell: room.at(1, 1),
            pos: [0.35, 0.50, 1.65],
            radius: 0.0,
            color: [1.0, 0.95, 0.88],
            intensity: 2_800.0,
            spot_dir: [0.0, 0.0, -1.0],
            shape: LightShape::Rect,
            units: LightUnits::Lumens,
            half_size: [0.26, 0.18],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: room.at(1, 1),
            pos: [0.75, 0.35, 1.55],
            radius: 0.0,
            color: [0.88, 0.94, 1.0],
            intensity: 650.0,
            spot_dir: norm3([-0.25, 0.15, -1.0]),
            spot_cos: 0.72,
            shape: LightShape::Point,
            units: LightUnits::Candela,
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
    ];
    let cam_a = Camera {
        cell: room.at(0, 1),
        pos: [0.35, 0.50, 1.15],
        yaw: 0.0,
        pitch: -0.68,
        fov_y: 52.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose_a = RefPose {
        world: &world,
        cells: &cells,
        meshes: Some(&frame),
        registry: &reg,
        camera: cam_a,
        sky: world.meta.sky,
        dynamic_lights: &dyns,
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let size = (128u32, 72u32);
    let crop_a = RefCrop { x: 24, y: 20, w: 80, h: 44 };
    let tr_a = ref_scene_from_pose(&pose_a, RefEnvironment::Black, &EngineUnits::default()).expect("translate A");
    let ref_a = render_reference(
        &tr_a.scene,
        &RefCamera::new(cam_a, size.0, size.1),
        crop_a,
        &RefConfig { spp: 128, max_bounces: 6, primary_range: GPU_PRIMARY_RANGE, threads: 4, ..RefConfig::default() },
    )
    .expect("ref A");
    let gpu_a = render_gpu_linear_with(
        &ctx,
        &pose_a,
        &GpuCompareConfig { size, quality: RayQuality::High, ev100: 8.0, frames: 48, denoise: Denoise::Filtered },
        &[LightProfile::default()],
        None,
    )
    .expect("gpu A");
    let mut gpu_a_crop = Vec::with_capacity((crop_a.w * crop_a.h) as usize);
    for row in 0..crop_a.h {
        let off = ((crop_a.y + row) * gpu_a.width + crop_a.x) as usize;
        gpu_a_crop.extend_from_slice(&gpu_a.radiance[off..off + crop_a.w as usize]);
    }
    let (valid_a, mis_a) = build_valid_mask(&ref_a, &gpu_a.radiance, &gpu_a.saturated, &gpu_a.gbuffer);
    let rep_a = compare(
        &CompareInput {
            width: crop_a.w,
            height: crop_a.h,
            test: &gpu_a_crop,
            reference: &ref_a.radiance,
            ref_variance: Some(&ref_a.variance),
            valid: &valid_a,
        },
        gpu_a.pre_exposure,
        &[],
        None,
    );
    eprintln!(
        "R55b T05A rect+spot shadow: valid={} mis={} mare={:.4} ssim={:.4}",
        rep_a.valid_pixels, mis_a, rep_a.mare, rep_a.ssim
    );
    assert_eq!(mis_a, 0);
    assert!(rep_a.mare <= 0.15, "rect+spot penumbra/umbra MARE {:.4} > 0.15", rep_a.mare);

    // Part B: 0.15-cell contact box (`kit_contact_box`) on a shaded courtyard floor in facade
    // shade (pure sky + bounce GI + R71 near-field occlusion) against CPU reference `R74`.
    let mut sink_b = MemorySink::default();
    generate_into(
        &KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Calibration] },
        &mut sink_b,
    )
    .expect("generate calibration kit");
    let box_glb = sink_b.files.get("meshes/kit_contact_box.glb").expect("kit_contact_box.glb");
    let box_mesh =
        load_gltf_bytes_with_options("kit_contact_box", box_glb, &MeshImportOptions::real_scale().keep_origin())
            .expect("import kit_contact_box");

    let mut reg_b = AssetRegistry::empty();
    reg_b.set_material_override(MAT_FLOOR, flat_override([0.38, 0.36, 0.33], 0.90)).unwrap();
    reg_b.set_material_override(MAT_WALL, flat_override([0.35, 0.25, 0.22], 0.85)).unwrap();
    reg_b.add_mesh(box_mesh, false).unwrap();

    // 6x6 open-sky courtyard (36 cells -> all probes update every frame for full convergence),
    // with a 6-cell-tall South facade wall along y = 0 casting deep shade over cell (3, 1).
    let mut wb_b = WorldBuilder::new();
    let patch_b = wb_b.euclidean_room(6, 6, 0.0, 6.0, MAT_FLOOR, MAT_WALL, MAT_FLOOR, true, 0);
    wb_b.open_boundary(&patch_b);
    for x in 0..6u32 {
        wb_b.cell_mut(patch_b.at(x, 0)).flags &= !(manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0 << 3);
    }
    let elev = 35.0_f32.to_radians();
    let az = (-90.0_f32).to_radians(); // Due South -> South wall casts shadow North across y = 0..4
    let sky_b = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world_b = wb_b.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, sky: sky_b, ..LevelMeta::default() });
    let cells_b = pack_cells(&world_b, &LightBake::flat(world_b.len(), 0.0));
    let frame_b = reg_b.build_gpu_frame(
        &world_b,
        &[MeshPlacement {
            mesh_id: "kit_contact_box",
            pose: Pose::new(patch_b.at(3, 1), 0.50, 0.50, 0.0),
            ..Default::default()
        }],
    );

    // Camera directly above/north looking down at the 0.15-cell box at (3.5, 1.5, 0..0.15) so the
    // box sits centred horizontally and its shaded floor apron spans both sides & foreground.
    let cam_b = Camera {
        cell: patch_b.at(3, 2),
        pos: [0.50, 0.10, 0.55],
        yaw: -FRAC_PI_2,
        pitch: -0.78,
        fov_y: 48.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose_b = RefPose {
        world: &world_b,
        cells: &cells_b,
        meshes: Some(&frame_b),
        registry: &reg_b,
        camera: cam_b,
        sky: sky_b,
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let (eq_b, sun_b) = capture_sky_and_sun_gpu(&ctx, &sky_b, 0.0, None).expect("capture sky B");
    let tr_b = ref_scene_from_pose_with_sun(&pose_b, RefEnvironment::Equirect(eq_b), sun_b, &EngineUnits::default())
        .expect("translate contact");
    let crop_b = RefCrop { x: 24, y: 12, w: 80, h: 52 };
    let ref_b = render_reference(
        &tr_b.scene,
        &RefCamera::new(cam_b, size.0, size.1),
        crop_b,
        &RefConfig { spp: 128, max_bounces: 4, primary_range: GPU_PRIMARY_RANGE, threads: 4, ..RefConfig::default() },
    )
    .expect("ref B");
    let gpu_b = render_gpu_linear_with(
        &ctx,
        &pose_b,
        &GpuCompareConfig { size, quality: RayQuality::High, ev100: 12.0, frames: 64, denoise: Denoise::Filtered },
        &[LightProfile::default()],
        None,
    )
    .expect("gpu B");
    let mut gpu_b_crop = Vec::with_capacity((crop_b.w * crop_b.h) as usize);
    for row in 0..crop_b.h {
        let off = ((crop_b.y + row) * gpu_b.width + crop_b.x) as usize;
        gpu_b_crop.extend_from_slice(&gpu_b.radiance[off..off + crop_b.w as usize]);
    }
    let (valid_b, mis_b) = build_valid_mask(&ref_b, &gpu_b.radiance, &gpu_b.saturated, &gpu_b.gbuffer);
    // Floor contact seam directly touching the near base edge of the 0.15-cell box (`y_crop = 27..31`)
    // vs open shaded floor in the foreground corner (`y_crop = 40..50`), both strictly floor pixels.
    let regions_b = [
        ("under_box".to_string(), RefCrop { x: 33, y: 27, w: 14, h: 4 }),
        ("open_floor".to_string(), RefCrop { x: 4, y: 40, w: 16, h: 10 }),
    ];
    let rep_b = compare(
        &CompareInput {
            width: crop_b.w,
            height: crop_b.h,
            test: &gpu_b_crop,
            reference: &ref_b.radiance,
            ref_variance: Some(&ref_b.variance),
            valid: &valid_b,
        },
        gpu_b.pre_exposure,
        &regions_b,
        Some((0, 1)),
    );
    let contact_err = rep_b.contact_error.expect("contact error");
    let ref_contact_ratio = rep_b.regions[0].reference_mean / rep_b.regions[1].reference_mean.max(1.0e-6);
    let gpu_contact_ratio = rep_b.regions[0].test_mean / rep_b.regions[1].test_mean.max(1.0e-6);
    eprintln!(
        "R55b T05B contact box: valid={} mis={} gpu_ratio={gpu_contact_ratio:.4} ref_ratio={ref_contact_ratio:.4} contact_err={:.4}",
        rep_b.valid_pixels, mis_b, contact_err
    );
    assert_eq!(mis_b, 0);
    assert!(ref_contact_ratio < 0.95, "expected real contact darkening in reference, got {ref_contact_ratio:.4}");
    assert!(gpu_contact_ratio < 0.95, "expected real contact darkening on GPU, got {gpu_contact_ratio:.4}");
    assert!(contact_err <= 0.15, "contact-box luminance ratio err {:.4} > 0.15", contact_err);
}

/// Test 6: Spot light 5 portal hops away (`R33a`): intensity-derived reach unfolds across 5+ cells
/// and illuminates cell 5 cleanly.
#[test]
fn t06_spot_light_5_portal_hops_away() {
    let Some(ctx) = physical_context_or_skip("t06_spot_light_5_portal_hops_away") else {
        return;
    };

    const MAT_WALL: u8 = 200;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_WALL, flat_override([0.65, 0.65, 0.65], 0.90)).unwrap();

    // 7-cell linear corridor (`0..7`), spot light in cell 0 pointing +X down the corridor,
    // camera in cell 5 (5 portal hops from cell 0) looking at the end wall of cell 5/6.
    let mut wb = WorldBuilder::new();
    let corr = wb.euclidean_room(7, 1, 0.0, 2.0, MAT_WALL, MAT_WALL, MAT_WALL, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let spot = DynamicLightInput {
        cell: corr.at(0, 0),
        pos: [0.25, 0.50, 1.00],
        radius: 0.0, // intensity-derived reach (must unfold >= 6 cells!)
        color: [1.0, 0.95, 0.85],
        intensity: 15_000.0,
        spot_dir: [1.0, 0.0, 0.0],
        spot_cos: 0.85,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };

    let size = (128u32, 72u32);
    let ev100 = 8.0;
    let p_exp = ev100_to_exposure(ev100);
    // Camera at cell 5 (`x = 0.2`) looking +X at the back wall of cell 6 (`distance = 6.75` cells = 13.5 m, 6 hops!).
    let cam = Camera {
        cell: corr.at(5, 0),
        pos: [0.20, 0.50, 1.00],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 45.0_f32.to_radians(),
        ..Camera::default()
    };

    let run_corridor = |lights: &[DynamicLightInput]| -> f32 {
        let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        render_frames(&ctx, &mut r, 8, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            sky: world.meta.sky,
            fog_density: 0.0,
            dynamic_lights: lights,
            post: manual_exposure(ev100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        patch_mean_luma(&lin, size.0, size.1, size.0 / 2, size.1 / 2, 16) / p_exp
    };

    let lit = run_corridor(&[spot]);
    let dark = run_corridor(&[]);
    // Distance from (0.25) to end wall of cell 6 (7.0) is 6.75 cells = 13.5 m.
    // Direct Lambert radiance on albedo 0.65 * kd (~0.594): (I / d^2) * (0.594 / PI) ≈ 82.3 * 0.189 ≈ 15.6 cd/m².
    eprintln!("R55b T06 5-hop spotlight: lit={lit:.3} cd/m², dark={dark:.6} cd/m²");
    assert!(dark < 1.0e-3, "unlit corridor should be dark, got {dark:.6}");
    assert!(lit > 8.0, "expected bright illumination 5+ portal hops away (> 8 cd/m²), got {lit:.3}");
}

/// Test 7: Mesh-wall leak room against CPU reference `R74`: dark-side / lit-side irradiance ratio
/// within 5% of the reference's ratio.
#[test]
fn t07_mesh_wall_leak_room_vs_reference() {
    let Some(ctx) = physical_context_or_skip("t07_mesh_wall_leak_room_vs_reference") else {
        return;
    };

    let suite = DemoSuite::build(DemoSet::Budget, KitProfile::Quick).expect("quick suite");
    let dw = &suite.leak_room;
    let frame = dw.build_frame(&suite.kit.registry, &[]);

    // Aim cleanly downward at the lit-side floor (`x ≈ 0.22`) and dark-side floor (`x ≈ 0.78`) to
    // measure dark-side vs lit-side floor irradiance across the overlapping `kit_mesh_wall_panel`.
    let cam_lit = Camera {
        cell: 0,
        pos: [0.22, 0.50, 0.72],
        yaw: FRAC_PI_2,
        pitch: -1.35,
        fov_y: 36.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam_dark = Camera {
        cell: 0,
        pos: [0.78, 0.50, 0.72],
        yaw: FRAC_PI_2,
        pitch: -1.35,
        fov_y: 36.0_f32.to_radians(),
        ..Camera::default()
    };

    let size = (96u32, 64u32);
    let crop = RefCrop { x: 16, y: 16, w: 64, h: 32 };
    let units = EngineUnits { light_profiles: dw.light_profiles.clone(), ..EngineUnits::default() };

    let eval_side = |cam: Camera| -> (f32, f32) {
        let pose = RefPose {
            world: &dw.world,
            cells: &dw.cells,
            meshes: Some(&frame),
            registry: &suite.kit.registry,
            camera: cam,
            sky: dw.world.meta.sky,
            dynamic_lights: &dw.dynamic_lights,
            light_color: dw.light_color,
            time_secs: 0.0,
        };
        let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate leak");
        let ref_img = render_reference(
            &tr.scene,
            &RefCamera::new(cam, size.0, size.1),
            crop,
            &RefConfig {
                spp: 128,
                max_bounces: 6,
                primary_range: GPU_PRIMARY_RANGE,
                threads: 4,
                ..RefConfig::default()
            },
        )
        .expect("ref leak");
        let ref_mean = (ref_img.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>()
            / ref_img.radiance.len() as f64) as f32;

        let gpu = render_gpu_linear_with(
            &ctx,
            &pose,
            &GpuCompareConfig { size, quality: RayQuality::High, ev100: 8.0, frames: 64, denoise: Denoise::Filtered },
            &dw.light_profiles,
            None,
        )
        .expect("gpu leak");
        let mut gpu_sum = 0.0f64;
        for row in 0..crop.h {
            let off = ((crop.y + row) * gpu.width + crop.x) as usize;
            for &c in &gpu.radiance[off..off + crop.w as usize] {
                gpu_sum += f64::from(luminance(c));
            }
        }
        let gpu_mean = (gpu_sum / f64::from(crop.w * crop.h)) as f32;
        (gpu_mean, ref_mean)
    };

    let (gpu_lit, ref_lit) = eval_side(cam_lit);
    let (gpu_dark, ref_dark) = eval_side(cam_dark);
    let ratio_gpu = gpu_dark / gpu_lit.max(1.0e-6);
    let ratio_ref = ref_dark / ref_lit.max(1.0e-6);
    let diff = (ratio_gpu - ratio_ref).abs();
    eprintln!(
        "R55b T07 leak room: gpu(dark={gpu_dark:.4}, lit={gpu_lit:.3}, ratio={:.4}), ref(dark={ref_dark:.4}, lit={ref_lit:.3}, ratio={:.4}), diff={:.4}",
        ratio_gpu, ratio_ref, diff
    );
    assert!(gpu_lit > 10.0, "lit side should be strongly illuminated, got {gpu_lit:.3}");
    assert!(diff <= 0.05, "leak-room dark/lit ratio diff {diff:.4} > 0.05 (gpu={ratio_gpu:.4}, ref={ratio_ref:.4})");
}

/// 8. Tangent orientation across floor, wall, mirrored instance, and mirrored portal (`R52`).
#[test]
fn t08_tangent_orientation_floor_wall_mirrored_instance_and_portal() {
    let Some(ctx) = physical_context_or_skip("t08_tangent_orientation_floor_wall_mirrored_instance_and_portal") else {
        return;
    };

    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Full, groups: vec![KitGroup::Calibration] };
    generate_into(&opts, &mut sink).expect("generate calibration");
    let imp = MeshImportOptions::real_scale().keep_origin().with_texture_size(TextureSize::S1024);
    let floor_tile = load_gltf_bytes_with_options(
        "floor_tile",
        sink.files.get("meshes/kit_orientation_tile_floor.glb").expect("floor tile"),
        &imp,
    )
    .expect("import floor tile");
    let wall_tile = load_gltf_bytes_with_options(
        "wall_tile",
        sink.files.get("meshes/kit_orientation_tile_wall.glb").expect("wall tile"),
        &imp,
    )
    .expect("import wall tile");
    assert!(floor_tile.rest_bvh.tris.iter().all(|t| (t.uv2[3].to_bits() & TANGENT_PRESENT_BIT) != 0));
    assert!(wall_tile.rest_bvh.tris.iter().all(|t| (t.uv2[3].to_bits() & TANGENT_PRESENT_BIT) != 0));

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(floor_tile, false).unwrap();
    reg.add_mesh(wall_tile, false).unwrap();

    let size = (320u32, 180u32);
    let render_one = |ctx: &GpuContext,
                      world: &World,
                      placements: &[MeshPlacement<'_>],
                      cam: Camera,
                      lights: &[DynamicLightInput]|
     -> Vec<[f32; 4]> {
        let frame = reg.build_gpu_frame(world, placements);
        let packed = pack_cells(world, &LightBake::flat(world.len(), 0.0));
        let mut r = renderer_for(ctx, phys_cfg(size, RayQuality::Low, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        render_frames(ctx, &mut r, 2, |reset| FrameScene {
            world: Some(world),
            camera: cam,
            meshes: Some(&frame),
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            dynamic_lights: lights,
            post: manual_exposure(8.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        read_resolved_linear(ctx, &r)
    };

    let check_domes_horiz = |img: &[[f32; 4]], label: &str, dx_frac: f32| {
        let (w, h) = size;
        let cy = h / 2;
        let dx = (w as f32 * dx_frac).round() as u32;
        let off = (w as f32 * 0.020).round().max(3.0) as u32;
        for (side, x) in [("left_dome", w / 2 - dx), ("right_dome", w / 2 + dx)] {
            let l_left = patch_mean_luma(img, w, h, x - off, cy, 2);
            let l_right = patch_mean_luma(img, w, h, x + off, cy, 2);
            assert!(
                l_left > l_right * 1.15,
                "{label} {side}: expected screen-left ({l_left:.5}) > screen-right ({l_right:.5}) by >= 15%"
            );
        }
    };

    // Room for floor, wall, and mirrored instance.
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cam_cell = room.at(0, 1);
    let cell = room.at(1, 1);

    // (a) Floor orientation tile: lies in XY plane at z = 0.05 facing +Z; camera directly above at
    // z = 0.95 looking straight down (`yaw = FRAC_PI_2`, so screen-left is -X and screen-right is +X).
    let cam_floor = Camera {
        cell,
        pos: [0.5, 0.5, 0.95],
        yaw: FRAC_PI_2,
        pitch: -FRAC_PI_2 + 0.001,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let light_floor_left = DynamicLightInput {
        cell,
        pos: [0.5 - 0.70, 0.5, 0.35],
        color: [1.0; 3],
        intensity: 6.0,
        radius: 6.0,
        casts_shadow: false,
        ..DynamicLightInput::default()
    };
    let p_floor = MeshPlacement {
        mesh_id: "floor_tile",
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        z_offset: 0.05,
        ..Default::default()
    };
    let img_floor = render_one(&ctx, &world, &[p_floor], cam_floor, &[light_floor_left]);
    check_domes_horiz(&img_floor, "floor_tile", 0.1675);

    // (b) Wall orientation tile & (c) Mirrored instance (`pose.mirror = true`).
    let tile_z = 0.45;
    let mid_z = tile_z + 0.25;
    let cam_wall = Camera {
        cell: cam_cell,
        pos: [0.45, 0.5, mid_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let light_wall_left = DynamicLightInput {
        cell,
        pos: [0.05, 0.5 + 0.65, mid_z],
        color: [1.0; 3],
        intensity: 6.0,
        radius: 6.0,
        casts_shadow: false,
        ..DynamicLightInput::default()
    };
    for (label, mirror) in [("wall_direct", false), ("wall_mirrored_instance", true)] {
        let mut pose = Pose::new(cell, 0.35, 0.5, PI);
        pose.mirror = mirror;
        let p = MeshPlacement { mesh_id: "wall_tile", pose, z_offset: tile_z, ..Default::default() };
        let img = render_one(&ctx, &world, &[p], cam_wall, &[light_wall_left]);
        check_domes_horiz(&img, label, 0.1675);
    }

    // (d) Viewed through a mirrored portal (`flip = true`).
    let mut wb_p = WorldBuilder::new();
    let ra = wb_p.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let rb = wb_p.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    wb_p.link_ex(ra.at(0, 0), 0, rb.at(0, 0), 2, EdgeKind::Open, true, 0.0);
    let p_world = wb_p.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cam_p = Camera {
        cell: ra.at(0, 0),
        pos: [0.45, 0.5, mid_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let p_tile = MeshPlacement {
        mesh_id: "wall_tile",
        pose: Pose::new(rb.at(0, 0), 0.35, 0.5, PI),
        z_offset: tile_z,
        ..Default::default()
    };
    // Through a Y-mirroring portal, cell_b -Y maps to screen-left.
    let light_portal_left = DynamicLightInput {
        cell: rb.at(0, 0),
        pos: [0.05, 0.5 - 0.65, mid_z],
        color: [1.0; 3],
        intensity: 6.0,
        radius: 6.0,
        casts_shadow: false,
        ..DynamicLightInput::default()
    };
    let img_portal = render_one(&ctx, &p_world, &[p_tile], cam_p, &[light_portal_left]);
    check_domes_horiz(&img_portal, "wall_mirrored_portal", 0.1675);
    eprintln!("R55b T08 tangents: floor, wall, mirrored_instance, mirrored_portal ALL PASSED");
}

/// 9. Ground illuminance at 35° sun against `R22` atmosphere model.
#[test]
fn t09_ground_illuminance_at_35deg_sun_matches_r22_atmosphere() {
    let Some(ctx) = physical_context_or_skip("t09_ground_illuminance_at_35deg_sun_matches_r22_atmosphere") else {
        return;
    };

    const MAT_GROUND: u8 = 200;
    let albedo = 0.50f32;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_GROUND, flat_override([albedo; 3], 1.0)).unwrap();

    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 20.0, MAT_GROUND, MAT_GROUND, MAT_GROUND, true, 0);
    wb.set_uv_origin(&patch, UvOrigin { x: 0, y: 0, turn: 0, mirror: false }).unwrap();
    wb.open_boundary(&patch);
    let elev = 35.0_f32.to_radians();
    let sun_dir = [elev.cos(), 0.0, elev.sin()];
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir,
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, sky, ..LevelMeta::default() });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let size = (96u32, 64u32);
    let ev100 = 14.0;
    let p_exp = ev100_to_exposure(ev100);
    let cam = Camera {
        cell: patch.at(4, 4),
        pos: [0.5, 0.5, 1.0],
        yaw: 0.0,
        pitch: -FRAC_PI_2 + 0.001,
        fov_y: 35.0_f32.to_radians(),
        ..Camera::default()
    };

    let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Raw));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        ..FrameScene::default()
    };
    // Warm up probes so sky hemisphere irradiance is converged.
    r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 32);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let lin = read_resolved_linear(&ctx, &r);
    let gpu_l = patch_mean_luma(&lin, size.0, size.1, size.0 / 2, size.1 / 2, 16) / p_exp;

    // Analytic R22 ground illuminance: direct sun `E_sun * sin(35°)` + cosine-weighted upper
    // hemisphere integral of the R22 `SkyViewLut`.
    let atm = Atmosphere::new(AtmosphereParams::from_sky(&sky));
    let sun = atm.sun(sun_dir, sky.sun_illuminance_lux, sky.sun_angular_radius);
    let e_sun_horiz = sun.illuminance_lux * elev.sin();
    let e_toa = atm.toa_illuminance(sky.sun_illuminance_lux);
    let lut = atm.sky_view(sun_dir, e_toa);
    let eq = lut.to_equirect(256, 128);
    let (ew, eh) = (eq.width() as usize, eq.height() as usize);
    let mut e_sky_horiz = 0.0f64;
    for y in 0..(eh / 2) {
        let theta = (y as f64 + 0.5) * std::f64::consts::PI / eh as f64; // polar angle from +Z
        let cos_t = theta.cos();
        let d_omega = (std::f64::consts::TAU / ew as f64) * (std::f64::consts::PI / eh as f64) * theta.sin();
        for x in 0..ew {
            let t = eq.texels()[y * ew + x];
            e_sky_horiz += f64::from(luma(t)) * cos_t * d_omega;
        }
    }
    let e_total = f64::from(e_sun_horiz) + e_sky_horiz;
    let f_avg = 0.04 + 0.96 / 21.0;
    let kd = 1.0 - f_avg;
    let expected_l = (f64::from(albedo * kd) / std::f64::consts::PI * e_total) as f32;
    let rel = (gpu_l - expected_l).abs() / expected_l;
    eprintln!(
        "R55b T09 35° ground illuminance: gpu_L={gpu_l:.1} cd/m², expected_L={expected_l:.1} cd/m² (E_sun={e_sun_horiz:.0} lx, E_sky={e_sky_horiz:.0} lx), rel={:.2}%",
        rel * 100.0
    );
    assert!(rel <= 0.08, "35° ground illuminance rel error {:.2}% > 8%", rel * 100.0);
}

/// Test 10: Zero NaN or Inf in `read_resolved`, probe atlas, and denoiser history targets across
/// realism demo poses.
#[test]
fn t10_zero_nan_inf_across_resolved_probes_and_denoiser_histories() {
    let Some(ctx) = physical_context_or_skip("t10_zero_nan_inf_across_resolved_probes_and_denoiser_histories") else {
        return;
    };

    let suite = DemoSuite::build(DemoSet::Budget, KitProfile::Quick).expect("quick suite");
    let size = (160u32, 90u32);
    let poses = [
        DemoPoseId::P1ExteriorWide,
        DemoPoseId::P2InteriorWindowPortal,
        DemoPoseId::P3BrickGrazing,
        DemoPoseId::P4CalibrationChrome,
        DemoPoseId::P5Canopy,
        DemoPoseId::P7Night,
        DemoPoseId::P9ContactBox,
        DemoPoseId::P9LeakRoom,
    ];

    for pid in poses {
        let spec = suite.pose_spec(pid, DemoSet::Budget);
        let dw = suite.world_for(spec.world_kind);
        let dyn_p = suite.dynamic_placements_for_pose(pid, DemoSet::Budget, 0, true);
        let frame = dw.build_frame(&suite.kit.registry, &dyn_p);

        let mut r = renderer_for(&ctx, phys_cfg(size, RayQuality::High, Denoise::Filtered));
        r.set_denoise_capture(true);
        r.upload_cells(&ctx.device, &ctx.queue, &dw.cells);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &suite.kit.registry);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &suite.kit.registry);
        r.upload_light_profiles(&ctx.queue, &dw.light_profiles);

        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: spec.camera,
            meshes: Some(&frame),
            sky: spec.sky,
            fog_density: spec.fog_density,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            time_secs: 0.0,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
        for f in 0..8u32 {
            scene.reset_history = f == 0;
            scene.time_secs = f as f32 / 60.0;
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }

        // Check resolved HDR buffer.
        let res = read_resolved_linear(&ctx, &r);
        let bad_res = res.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count();
        assert_eq!(bad_res, 0, "pose {}: {bad_res} non-finite pixels in read_resolved", pid.name());

        // Check probe atlas.
        let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
        let bad_probes = atlas.texels.iter().filter(|t| t.iter().any(|v| !v.is_finite())).count();
        assert_eq!(bad_probes, 0, "pose {}: {bad_probes} non-finite texels in probe atlas", pid.name());

        // Check denoiser history and raw targets.
        let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
        for (name, buf) in [
            ("history_diff", dn.history_diff.as_deref()),
            ("moments", dn.moments.as_deref()),
            ("history_spec", dn.history_spec.as_deref()),
            ("raw_diff", dn.raw_diff.as_deref()),
            ("raw_spec", dn.raw_spec.as_deref()),
        ] {
            if let Some(slice) = buf {
                let bad = slice.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count();
                assert_eq!(bad, 0, "pose {}: {bad} non-finite pixels in denoise::{name}", pid.name());
            }
        }
        eprintln!(
            "R55b T10 pose {}: resolved={} px, probes={} texels, denoise histories ALL FINITE",
            pid.name(),
            res.len(),
            atlas.texels.len()
        );
    }
}
