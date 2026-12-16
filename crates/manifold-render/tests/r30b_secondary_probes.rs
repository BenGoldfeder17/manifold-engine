//! GPU tests for R30b: real probe irradiance in `shade_secondary` (cells and meshes) enabling
//! multi-bounce GI around corners, reflections of unlit shaded alcoves, and stable energy-conserving
//! convergence in a multi-bounce closed furnace.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshMaterial, MeshNode, MeshPlacement,
    PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, LightRef, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Plane, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::probes::{PROBES_PER_CELL, sh_irradiance};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DebugView, Denoise, EV100_UNITY, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS,
    ShadingModel, UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::PI;

const MAT_WALL: u8 = 200;
const MAT_FLOOR: u8 = 201;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_byte(lin: f32) -> u8 {
    (srgb_oetf(lin) * 255.0).round() as u8
}

fn flat_override(lin_alb: f32, rough: f32) -> MaterialOverride {
    let b = srgb_byte(lin_alb);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [b, b, b, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rb, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn phys_cfg(quality: RayQuality, size: (u32, u32), debug_view: DebugView) -> RenderConfig {
    RenderConfig {
        quality,
        denoise: Denoise::Raw,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

/// Test 1: Multi-bounce L-shaped corridor: cell C around a 90-degree corner has zero direct sight
/// to the sunlit shaft S, so it receives light only through 2+ probe bounces via corner cell B,
/// while an isolated sealed cell D stays dark.
#[test]
fn multi_bounce_l_room_reaches_around_corner() {
    let Some(ctx) = physical_context_or_skip("multi_bounce_l_room_reaches_around_corner") else { return };

    // Layout:
    //   S (sunlit open-sky shaft, ceil=8) --east-- A (roofed) --east-- B (corner, roofed)
    //                                                                    |
    //                                                                  north
    //                                                                    |
    //                                                                  C1 (roofed)
    //                                                                    |
    //                                                                  north
    //                                                                    |
    //                                                                  C2 (deep alcove, roofed)
    //   D (isolated closed room)
    // From C2, no straight ray can reach S (blocked by the L corner).
    let mut wb = WorldBuilder::new();
    let s = wb.add_cell();
    let a = wb.add_cell();
    let b = wb.add_cell();
    let c1 = wb.add_cell();
    let c2 = wb.add_cell();
    let d = wb.add_cell();

    for cell in [a, b, c1, c2, d] {
        wb.cell_mut(cell).floor = Plane::flat(0.0);
        wb.cell_mut(cell).ceil = Plane::flat(1.5);
        wb.cell_mut(cell).floor_mat = MAT_FLOOR;
        wb.cell_mut(cell).wall_mat = MAT_WALL;
        wb.cell_mut(cell).ceil_mat = MAT_WALL;
    }
    wb.cell_mut(s).floor = Plane::flat(0.0);
    wb.cell_mut(s).ceil = Plane::flat(8.0);
    wb.cell_mut(s).floor_mat = MAT_FLOOR;
    wb.cell_mut(s).wall_mat = MAT_WALL;
    wb.cell_mut(s).ceil_mat = mat::SKY;

    wb.link(s, 0, a, 2, EdgeKind::Open);
    wb.link(a, 0, b, 2, EdgeKind::Open);
    wb.link(b, 1, c1, 3, EdgeKind::Open);
    wb.link(c1, 1, c2, 3, EdgeKind::Open);
    wb.link(b, 0, d, 2, EdgeKind::Wall);

    // Nearly overhead sun shines down the shaft onto S's bright floor (not directly into A or B).
    let sky = SkySettings {
        enabled: true,
        sun_dir: [-0.05, 0.0, 0.998_749_2],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r30b_l_room".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override(0.75, 1.0)).expect("floor");
    reg.set_material_override(MAT_WALL, flat_override(0.75, 1.0)).expect("wall");

    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::Low, (128, 72), DebugView::DiffuseIrradiance));
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

    let post = manual_exposure(EV100_UNITY);
    let cam_c2 = Camera { cell: c2, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.5, ..Camera::default() };

    let measure_floor = |r: &mut manifold_render::Renderer, cell: u32| -> f32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -1.5, ..Camera::default() },
            sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let img = read_resolved_linear(&ctx, r);
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (gs, px) in g.samples.iter().zip(&img) {
            if gs.cell == cell && gs.surf == GBufferSample::SURF_FLOOR {
                assert!(px.iter().all(|v| v.is_finite()), "non-finite pixel in cell {cell}: {px:?}");
                sum += f64::from(luma([px[0], px[1], px[2]]));
                cnt += 1;
            }
        }
        assert!(cnt >= 100, "cell {cell}: expected >= 100 floor pixels, got {cnt}");
        (sum / cnt as f64) as f32
    };

    // Frame 1: before multi-bounce, C2 has no direct line of sight to S, so it receives ~0.
    let e_c2_frame1 = measure_floor(&mut r, c2);

    // Warm up 64 frames so bounce light propagates S -> A -> B -> C1 -> C2.
    let warm_scene = FrameScene {
        world: Some(&world),
        camera: cam_c2,
        sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 64), 64);

    let e_a = measure_floor(&mut r, a);
    let e_b = measure_floor(&mut r, b);
    let e_c1 = measure_floor(&mut r, c1);
    let e_c2 = measure_floor(&mut r, c2);
    let e_d = measure_floor(&mut r, d);
    eprintln!(
        "R30b L-room multi-bounce: E_C2(f1)={e_c2_frame1:.6}, E_A={e_a:.4}, E_B={e_b:.4}, \
         E_C1={e_c1:.4}, E_C2(f64)={e_c2:.4}, E_D={e_d:.6}"
    );

    assert!(e_a > 0.0 && e_b > 0.0 && e_c1 > 0.0, "expected positive bounce chain");
    assert!(e_c2 > 1.0, "deep around-the-corner cell C2 received too little multi-bounce light: {e_c2:.6}");
    assert!(
        e_c2 > e_c2_frame1 * 5.0 + 1.0,
        "C2 did not gain multi-bounce light after warmup: f1={e_c2_frame1:.6}, f64={e_c2:.4}"
    );
    assert!(e_d < 1.0e-3 * e_a, "sealed room D leaked light: E_D={e_d:.6} vs E_A={e_a:.4}");
}

/// Test 2: Reflection of an unlit shaded alcove shows real probe bounce illumination (brighter
/// when probes are warmed up vs dark when probes are disabled).
#[test]
fn reflection_of_shaded_alcove_shows_probe_bounce() {
    let Some(ctx) = physical_context_or_skip("reflection_of_shaded_alcove_shows_probe_bounce") else { return };

    // Layout (all roofed, zero sky, zero corner ambient):
    //   A (0,0) [Light::On] --east-- B (1,0) --north-- C (1,1) [unlit shaded alcove]
    //                                                    ^
    //                                             mirror on west wall of B (1,0)?
    // Simpler straight reflection line into shaded alcove C:
    //   A (0,0) [Light::On] --north-- B (0,1) --east-- C (1,1) [unlit] --east-- M (2,1) [east wall = MIRROR]
    // Clear all baked luminaire slots in C and M so C's west/south walls have ZERO direct local light!
    // Wait: make the mirror on M's east wall (edge 0, facing -x into C) reflecting C's shaded north wall?
    // Even cleaner: camera in B(1, 0) looks at mirror on east wall of B(1, 0), reflecting west into A's? No,
    // we want the mirror to reflect the SHADED alcove C!
    // Put:
    //   Lit room L at (0, 0) [Light::On] --north-- Hall H at (0, 1) --east-- Alcove C at (1, 1)
    //   Mirror on east wall of C (edge 0, facing -x), and camera in C looking east at mirror?
    //   No, then the reflected ray travels -x from C into H (which is lit by L!).
    // Instead:
    //   Lit room L at (0, 0) [Light::On] --east-- Hall H at (1, 0) --north-- Alcove C at (1, 1) --north-- Alcove D at (1, 2)
    //   Mirror on south wall of C? No, H is south of C.
    //   Put mirror on WEST wall of C (edge 2, facing +x) and Alcove D on EAST of C (2, 1)!
    //   Camera in C(1, 1) at (0.7, 0.5, 0.75) looks west (-x) at mirror on C's west wall (x = 1 + WALL_T).
    //   Reflected ray goes +x straight into D(2, 1)'s east wall (shaded alcove D)!
    //   Strip `light_src` in C and D so neither C nor D has any direct luminaire slot -> D's east wall has
    //   ZERO direct light, ONLY probe bounce light from L -> H -> C -> D!
    let mut wb = WorldBuilder::new();
    let l_cell = wb.add_cell();
    let h_cell = wb.add_cell();
    let c_cell = wb.add_cell();
    let d_cell = wb.add_cell();

    for cell in [l_cell, h_cell, c_cell, d_cell] {
        wb.cell_mut(cell).floor = Plane::flat(0.0);
        wb.cell_mut(cell).ceil = Plane::flat(1.5);
        wb.cell_mut(cell).floor_mat = MAT_FLOOR;
        wb.cell_mut(cell).wall_mat = MAT_WALL;
        wb.cell_mut(cell).ceil_mat = mat::CEIL_TILE;
    }
    wb.cell_mut(l_cell).light = Light::On;
    wb.cell_mut(c_cell).wall_mat = mat::MIRROR;

    wb.link(l_cell, 0, h_cell, 2, EdgeKind::Open);
    wb.link(h_cell, 1, c_cell, 3, EdgeKind::Open);
    wb.link(c_cell, 0, d_cell, 2, EdgeKind::Open);

    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = wb.finish(LevelMeta {
        name: "r30b_alcove_refl".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    // Ensure C (mirror) and D (shaded alcove) have zero baked luminaire references (bounce-only).
    baked.lights[c_cell as usize] = [LightRef::NONE; 4];
    baked.lights[d_cell as usize] = [LightRef::NONE; 4];
    let packed = pack_cells(&world, &baked);

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override(0.75, 1.0)).expect("floor");
    reg.set_material_override(MAT_WALL, flat_override(0.75, 1.0)).expect("wall");

    // Camera in C looking straight west (-x) at C's west mirror wall (edge 2), reflecting straight
    // east (+x) onto D's east wall (which is MAT_WALL with zero direct light).
    let cam = Camera {
        cell: c_cell,
        pos: [0.75, 0.50, 0.75],
        yaw: PI,
        pitch: 0.0,
        fov_y: 45.0f32.to_radians(),
        ..Camera::default()
    };
    let post = manual_exposure(8.0);

    let measure_mirror = |probes_on: bool| -> f64 {
        let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High, (160, 90), DebugView::None));
        r.set_probe_updates(probes_on);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        if probes_on {
            assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 64), 64);
        }
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let lin = read_resolved_linear(&ctx, &r);

        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for (gs, px) in g.samples.iter().zip(&lin) {
            if gs.cell == c_cell
                && gs.surf == GBufferSample::SURF_WALL
                && gs.index == 2
                && (0.40..=0.60).contains(&gs.pos[1])
                && (0.60..=0.90).contains(&gs.pos[2])
            {
                assert!(px.iter().all(|v| v.is_finite()), "non-finite reflected alcove px: {px:?}");
                sum += f64::from(luma([px[0], px[1], px[2]]));
                cnt += 1;
            }
        }
        assert!(cnt >= 30, "too few mirror pixels: {cnt}");
        sum / cnt as f64
    };

    let ref_off = measure_mirror(false);
    let ref_warm = measure_mirror(true);
    eprintln!("R30b alcove reflection: probes_off={ref_off:.6}, probes_warm={ref_warm:.6}");

    assert!(ref_off < 1.0e-5, "shaded alcove reflection without probes should be dark, got {ref_off:.6}");
    assert!(ref_warm > 1.0e-3, "shaded alcove reflection with warmed probes should be lit, got {ref_warm:.6}");
}

/// Test 3: Multi-bounce closed white furnace with albedo `a = 0.5` converges cleanly toward
/// `L_e / (1 - rho)` (energy-conserving `<= L_e / (1 - a)`) with zero NaN/Inf.
#[test]
fn multi_bounce_closed_furnace_converges_stably() {
    let Some(ctx) = physical_context_or_skip("multi_bounce_closed_furnace_converges_stably") else { return };

    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    wb.cell_mut(c0).floor_mat = MAT_FLOOR;
    wb.cell_mut(c0).wall_mat = MAT_WALL;
    wb.cell_mut(c0).ceil_mat = MAT_WALL;
    let world = wb.finish(LevelMeta {
        name: "r30b_furnace".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(1, 0.0));

    // Line the entire interior of the 1x1 room (just inside WALL_T = 0.06) with an inward-facing
    // double-sided emissive box mesh (linear albedo a = 0.5, metallic = 0.0, emission = 0.2 * STYL_TO_NITS)
    // enclosing all 16 probes ([0.25, 0.75]^2 x [0.15, 1.35]).
    let a_lin = 0.5f32;
    let a_srgb = srgb_oetf(a_lin);
    let emit_factor = 0.2f32;
    let l_e = emit_factor * STYL_TO_NITS;

    let mut pb = PartBuilder::new(0);
    pb.set_metallic(0.0);
    // Six inward-facing quads spanning [0.08, 0.92]^2 x [0.02, 1.48] relative to cell centre (0.5, 0.5, 0.0).
    let hx = 0.42f32;
    let z0 = 0.02f32;
    let z1 = 1.48f32;
    let col = [a_srgb, a_srgb, a_srgb, 1.0];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    // Floor (+z)
    pb.add_quad_uv([[-hx, -hx, z0], [hx, -hx, z0], [hx, hx, z0], [-hx, hx, z0]], uv, [0.0, 0.0, 1.0], col, 1.0, 0.0);
    // Ceiling (-z)
    pb.add_quad_uv([[-hx, hx, z1], [hx, hx, z1], [hx, -hx, z1], [-hx, -hx, z1]], uv, [0.0, 0.0, -1.0], col, 1.0, 0.0);
    // +x wall (-x normal)
    pb.add_quad_uv([[hx, -hx, z0], [hx, -hx, z1], [hx, hx, z1], [hx, hx, z0]], uv, [-1.0, 0.0, 0.0], col, 1.0, 0.0);
    // -x wall (+x normal)
    pb.add_quad_uv([[-hx, hx, z0], [-hx, hx, z1], [-hx, -hx, z1], [-hx, -hx, z0]], uv, [1.0, 0.0, 0.0], col, 1.0, 0.0);
    // +y wall (-y normal)
    pb.add_quad_uv([[hx, hx, z0], [hx, hx, z1], [-hx, hx, z1], [-hx, hx, z0]], uv, [0.0, -1.0, 0.0], col, 1.0, 0.0);
    // -y wall (+y normal)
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

    let asset = MeshAsset::finish_full(
        "r30b_furnace_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![part],
        Vec::new(),
        Vec::new(),
        1.5,
    )
    .with_materials(vec![mat_def]);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).expect("add furnace box");
    let placements =
        [MeshPlacement { mesh_id: "r30b_furnace_box", pose: Pose::new(c0, 0.5, 0.5, 0.0), ..Default::default() }];
    let mesh_frame = reg.build_gpu_frame(&world, &placements);

    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    let cam = Camera { cell: c0, pos: [0.5, 0.5, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High, (128, 72), DebugView::None));
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&mesh_frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    };

    // Warm up 128 frames for multi-bounce equilibrium.
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 128), 128);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);

    let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
    for (i, tex) in atlas.texels.iter().enumerate() {
        for (ch, &v) in tex.iter().enumerate() {
            assert!(v.is_finite(), "probe atlas texel {i} ch {ch} non-finite: {v}");
        }
    }

    // Evaluate mean L_eq = E_probe(+z) / PI across all 16 probes of cell 0.
    let probe_scale = manifold_render::probes::PROBE_SCALE;
    let mut probe_l_sum = 0.0f64;
    for p in 0..PROBES_PER_CELL {
        let pr = atlas.probe(c0, p);
        let unscaled = |sh: [f32; 4]| {
            [
                sh[0] / probe_scale,
                sh[1] / probe_scale,
                sh[2] / probe_scale,
                sh[3] / probe_scale,
            ]
        };
        let er = sh_irradiance(unscaled(pr[0]), [0.0, 0.0, 1.0]) / PI;
        let eg = sh_irradiance(unscaled(pr[1]), [0.0, 0.0, 1.0]) / PI;
        let eb = sh_irradiance(unscaled(pr[2]), [0.0, 0.0, 1.0]) / PI;
        probe_l_sum += f64::from(luma([er, eg, eb]));
    }
    let probe_l_mean = (probe_l_sum / f64::from(PROBES_PER_CELL)) as f32;

    let lin = read_resolved_linear(&ctx, &r);
    let mut px_l_sum = 0.0f64;
    for px in &lin {
        assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "bad resolved furnace px: {px:?}");
        px_l_sum += f64::from(luma([px[0], px[1], px[2]])) / f64::from(p_exp);
    }
    let resolved_l_mean = (px_l_sum / lin.len() as f64) as f32;

    // Analytic equilibrium: in `shade_secondary`, `rho = a * (1 - fresnel_avg(0.04)) = 0.5 * (1 - 0.085714) = 0.457143`,
    // so multi-bounce equilibrium is `L_inf = L_e / (1 - rho) = 1.8421 * L_e` (bounded above by `L_e / (1 - a) = 2.0 * L_e`).
    let f_avg = 0.04 + 0.96 / 21.0;
    let rho = a_lin * (1.0 - f_avg);
    let expected_eq = l_e / (1.0 - rho);
    let ideal_lambert_eq = l_e / (1.0 - a_lin);
    let rel_probe = (probe_l_mean - expected_eq).abs() / expected_eq;
    let rel_res = (resolved_l_mean - expected_eq).abs() / expected_eq;

    eprintln!(
        "R30b furnace (a={a_lin}, L_e={l_e:.2}): probe_L={probe_l_mean:.2} (rel={:.2}%), \
         resolved_L={resolved_l_mean:.2} (rel={:.2}%), expected_eq={expected_eq:.2}, lambert_eq={ideal_lambert_eq:.2}",
        rel_probe * 100.0,
        rel_res * 100.0
    );

    assert!(
        probe_l_mean > l_e * 1.45,
        "multi-bounce did not accumulate beyond 1-bounce: {probe_l_mean:.2} vs L_e={l_e:.2}"
    );
    assert!(
        probe_l_mean <= ideal_lambert_eq * 1.05,
        "furnace probe radiance exceeded energy-conserving limit: {probe_l_mean:.2} > {:.2}",
        ideal_lambert_eq * 1.05
    );
    assert!(rel_probe <= 0.10, "probe furnace equilibrium rel error {:.2}% > 10%", rel_probe * 100.0);
    assert!(rel_res <= 0.10, "resolved furnace equilibrium rel error {:.2}% > 10%", rel_res * 100.0);
}
