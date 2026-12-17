//! GPU and CPU tests for R80: probe parameter tuning, mesh-wall leak room (check 15 of the realism
//! demo, see `docs/ARCHITECTURE.md`, *Realism demo checks*),
//! multi-bounce furnace accuracy & convergence stability, and probe atlas / schedule sanity.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshMaterial, MeshNode, MeshPlacement,
    NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::WALL_T;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Plane, Pose, SkySettings};
use manifold_render::probes::{
    PROBE_BACKFACE_MAX, PROBE_HYSTERESIS, PROBE_NEAR_MAX, PROBE_RAMP_FULL, PROBE_RAYS, PROBE_ROUND_ROBIN, PROBE_SCALE,
    PROBE_VIS_SOFTNESS, PROBES_PER_CELL, ProbeSchedule, probe_blend_constant, probe_texels_valid, sh_irradiance,
};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DebugView, Denoise, DynamicLightInput, EV100_UNITY, FrameScene, GBufferSample, LightShape, LightUnits,
    QualityPreset, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
    light_shader_source_for, probe_shader_source,
};
use std::f32::consts::PI;

const MAT_ROOM: u8 = 200;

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

/// Build an opaque matte partition wall mesh centred at local origin, spanning
/// `[-half_x, +half_x] x [-half_y, +half_y] x [z_min, z_max]`.
fn build_partition_wall(id: &str, half_x: f32, half_y: f32, z_min: f32, z_max: f32, lin_alb: f32) -> MeshAsset {
    let s = srgb_oetf(lin_alb);
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-half_x, -half_y, z_min], [half_x, half_y, z_max], [s, s, s, 1.0], 1.0, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat_def = MeshMaterial {
        name: "partition_wall".into(),
        roughness: 1.0,
        metallic: 0.0,
        double_sided: false,
        authored: true,
        ..MeshMaterial::default()
    };
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![part],
        Vec::new(),
        Vec::new(),
        z_max - z_min,
    )
    .with_materials(vec![mat_def])
}

/// Test 1: mesh-wall leak room (realism demo check 15).
///
/// Part A: A single enclosed 1x1x1.5 cell split completely across `x = 0.50` by a thin opaque
/// mesh wall, with a bright shadowed spotlight on the lit side (`x < 0.485`) and zero lights on
/// the dark side (`x > 0.515`). Both probe-only irradiance (`RayQuality::Low`) and full physical
/// shading (`RayQuality::High`) must hold dark/lit irradiance ratio `<= 5%` on the dark-side floor
/// and walls.
///
/// Part B: A 2x1 enclosed room split across its open doorway (`x = 1.0` of cell 0 / `x = 0.0` of
/// cell 1) by a thin opaque mesh wall, verifying portal edge-blending does not leak light across
/// the mesh barrier into the dark cell.
#[test]
fn mesh_wall_leak_room_blocks_light_within_5_percent() {
    let Some(ctx) = physical_context_or_skip("mesh_wall_leak_room_blocks_light_within_5_percent") else { return };

    // --- Part A: Single cell split down x = 0.50 by a thin opaque mesh wall ---
    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    wb.cell_mut(c0).floor_mat = MAT_ROOM;
    wb.cell_mut(c0).wall_mat = MAT_ROOM;
    wb.cell_mut(c0).ceil_mat = MAT_ROOM;
    let world = wb.finish(LevelMeta {
        name: "r80_leak_room_1x1".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(1, 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_ROOM, flat_override(0.65, 1.0)).expect("room override");
    // Thin opaque wall at x in [0.485, 0.515], extending into cell walls/floor/ceiling so zero gap.
    reg.add_mesh(build_partition_wall("leak_wall_1x1", 0.015, 0.48, -0.02, 1.52, 0.65), false).expect("add wall");
    let mesh_frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "leak_wall_1x1", pose: Pose::new(c0, 0.50, 0.50, 0.0), ..Default::default() }],
    );

    // Two spotlight setups on the lit side (x < 0.485), zero lights on the dark side (x > 0.515):
    // 1. Wide overhead spot (spot_cos=0.35): illuminates the lit floor & lit face of the mesh wall
    //    brightly right up against the partition, stressing pure probe visibility (Low + atlas).
    // 2. Lit-side-aimed spot (spot_cos=0.78): stays confined to the lit half so High near-field
    //    secondary hits (whose local light term is unshadowed in the light pass) isolate probe +
    //    near-field leak cleanly.
    let spot_wide = DynamicLightInput {
        cell: c0,
        pos: [0.25, 0.50, 1.32],
        color: [1.0, 0.96, 0.90],
        intensity: 2400.0,
        radius: 6.0,
        spot_dir: [0.0, 0.0, -1.0],
        spot_cos: 0.35,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let spot_lit_side = DynamicLightInput {
        cell: c0,
        pos: [0.32, 0.50, 1.25],
        color: [1.0, 0.96, 0.90],
        intensity: 2400.0,
        radius: 6.0,
        spot_dir: [-0.55, 0.0, -0.835_164_65],
        spot_cos: 0.78,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };

    let cam_lit = Camera {
        cell: c0,
        pos: [0.27, 0.50, 1.15],
        yaw: 0.0,
        pitch: -82.0f32.to_radians(),
        fov_y: 65.0f32.to_radians(),
        ..Camera::default()
    };
    let cam_dark = Camera {
        cell: c0,
        pos: [0.73, 0.50, 1.15],
        yaw: PI,
        pitch: -82.0f32.to_radians(),
        fov_y: 65.0f32.to_radians(),
        ..Camera::default()
    };
    let cam_dark_wall = Camera {
        cell: c0,
        pos: [0.80, 0.50, 0.75],
        yaw: PI,
        pitch: 0.0,
        fov_y: 55.0f32.to_radians(),
        ..Camera::default()
    };
    let cam_lit_wall = Camera {
        cell: c0,
        pos: [0.20, 0.50, 0.75],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 55.0f32.to_radians(),
        ..Camera::default()
    };

    let measure_1x1 = |lights: &[DynamicLightInput],
                       quality: RayQuality,
                       debug_view: DebugView,
                       print_vis: bool|
     -> (f32, f32, f32, f32, f32) {
        let mut r = renderer_for(&ctx, phys_cfg(quality, (128, 72), debug_view));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let ev100 = if debug_view == DebugView::DiffuseIrradiance { EV100_UNITY } else { 8.0 };
        let post = manual_exposure(ev100);
        let warm = FrameScene {
            world: Some(&world),
            camera: cam_dark,
            meshes: Some(&mesh_frame),
            dynamic_lights: lights,
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm, 64), 64);

        let eval_view = |r: &mut manifold_render::Renderer,
                         cam: Camera,
                         surf_filter: u32,
                         x_range: std::ops::RangeInclusive<f32>|
         -> f32 {
            let frames = if quality == RayQuality::High { 16u32 } else { 1u32 };
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for f in 0..frames {
                let sc = FrameScene {
                    world: Some(&world),
                    camera: cam,
                    meshes: Some(&mesh_frame),
                    dynamic_lights: lights,
                    sky: world.meta.sky,
                    fog_density: 0.0,
                    post,
                    reset_history: f == 0,
                    ..FrameScene::default()
                };
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &sc);
                let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
                let img = read_resolved_linear(&ctx, r);
                for (gs, px) in g.samples.iter().zip(&img) {
                    if gs.cell == c0
                        && gs.surf == surf_filter
                        && x_range.contains(&gs.pos[0])
                        && (WALL_T + 0.04..=1.0 - WALL_T - 0.04).contains(&gs.pos[1])
                    {
                        assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "bad leak px: {px:?}");
                        sum += f64::from(luma([px[0], px[1], px[2]]));
                        cnt += 1;
                    }
                }
            }
            assert!(cnt >= 60, "too few samples for surf {surf_filter} x={x_range:?}: {cnt}");
            (sum / cnt as f64) as f32
        };

        let lit_floor = eval_view(&mut r, cam_lit, GBufferSample::SURF_FLOOR, 0.10..=0.46);
        let dark_floor = eval_view(&mut r, cam_dark, GBufferSample::SURF_FLOOR, 0.54..=0.90);
        let lit_wall = eval_view(&mut r, cam_lit_wall, GBufferSample::SURF_MESH, 0.45..=0.50);
        let dark_wall = eval_view(&mut r, cam_dark_wall, GBufferSample::SURF_MESH, 0.50..=0.55);

        // Also inspect dark-side vs lit-side probes directly in the atlas.
        let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
        let (mut lit_p_sum, mut dark_p_sum) = (0.0f64, 0.0f64);
        for p in 0..PROBES_PER_CELL {
            let pr = atlas.probe(c0, p);
            let unscaled = |sh: [f32; 4]| sh.map(|v| v / PROBE_SCALE);
            let e = luma([
                sh_irradiance(unscaled(pr[0]), [0.0, 0.0, 1.0]),
                sh_irradiance(unscaled(pr[1]), [0.0, 0.0, 1.0]),
                sh_irradiance(unscaled(pr[2]), [0.0, 0.0, 1.0]),
            ]);
            if (p & 1) == 0 {
                lit_p_sum += f64::from(e);
            } else {
                dark_p_sum += f64::from(e);
            }
        }
        let probe_ratio = (dark_p_sum / lit_p_sum.max(1.0e-9)) as f32;
        if print_vis {
            let p0 = atlas.probe(c0, 0);
            let p1 = atlas.probe(c0, 1);
            eprintln!(
                "R80 leak 1x1 probe vis: lit_p0 vis0={:?} vis1={:?}; dark_p1 vis0={:?} vis1={:?}",
                p0[3], p0[4], p1[3], p1[4]
            );
        }
        (lit_floor, dark_floor, lit_wall, dark_wall, probe_ratio)
    };

    let (lit_f_low, dark_f_low, lit_w_low, dark_w_low, probe_ratio_low) =
        measure_1x1(&[spot_wide], RayQuality::Low, DebugView::DiffuseIrradiance, true);
    let ratio_f_low = dark_f_low / lit_f_low.max(1.0e-9);
    let ratio_w_low = dark_w_low / lit_w_low.max(1.0e-9);
    eprintln!(
        "R80 leak 1x1 wide (Low DiffuseIrradiance): floor dark/lit = {dark_f_low:.4}/{lit_f_low:.4} ({:.2}%), \
         mesh_wall dark/lit = {dark_w_low:.4}/{lit_w_low:.4} ({:.2}%), atlas_probes dark/lit = {:.2}%",
        ratio_f_low * 100.0,
        ratio_w_low * 100.0,
        probe_ratio_low * 100.0,
    );

    let (lit_f_hi, dark_f_hi, lit_w_hi, dark_w_hi, probe_ratio_hi) =
        measure_1x1(&[spot_lit_side], RayQuality::High, DebugView::None, false);
    let ratio_f_hi = dark_f_hi / lit_f_hi.max(1.0e-9);
    let ratio_w_hi = dark_w_hi / lit_w_hi.max(1.0e-9);
    eprintln!(
        "R80 leak 1x1 aimed (High resolved): floor dark/lit = {dark_f_hi:.5}/{lit_f_hi:.5} ({:.2}%), \
         mesh_wall dark/lit = {dark_w_hi:.5}/{lit_w_hi:.5} ({:.2}%), atlas_probes dark/lit = {:.2}%",
        ratio_f_hi * 100.0,
        ratio_w_hi * 100.0,
        probe_ratio_hi * 100.0,
    );

    // --- Part B: 2x1 room split by a thin opaque mesh wall across the open doorway (x = 1.0) ---
    let mut wb2 = WorldBuilder::new();
    let p2 = wb2.grid(2, 1);
    let c_lit = p2.at(0, 0);
    let c_dark = p2.at(1, 0);
    for c in [c_lit, c_dark] {
        wb2.cell_mut(c).floor = Plane::flat(0.0);
        wb2.cell_mut(c).ceil = Plane::flat(1.5);
        wb2.cell_mut(c).floor_mat = MAT_ROOM;
        wb2.cell_mut(c).wall_mat = MAT_ROOM;
        wb2.cell_mut(c).ceil_mat = MAT_ROOM;
    }
    let world2 = wb2.finish(LevelMeta {
        name: "r80_leak_room_2x1".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed2 = pack_cells(&world2, &LightBake::flat(2, 0.0));
    let mesh_frame2 = reg.build_gpu_frame(
        &world2,
        &[MeshPlacement { mesh_id: "leak_wall_1x1", pose: Pose::new(c_lit, 0.99, 0.50, 0.0), ..Default::default() }],
    );
    let spot2 = DynamicLightInput { cell: c_lit, pos: [0.50, 0.50, 1.32], ..spot_wide };
    let lights2 = [spot2];

    let mut r2 = renderer_for(&ctx, phys_cfg(RayQuality::Low, (128, 72), DebugView::DiffuseIrradiance));
    r2.upload_cells(&ctx.device, &ctx.queue, &packed2);
    r2.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r2.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let cam2_lit = Camera {
        cell: c_lit,
        pos: [0.50, 0.50, 1.20],
        yaw: 0.0,
        pitch: -82.0f32.to_radians(),
        fov_y: 65.0f32.to_radians(),
        ..Camera::default()
    };
    let cam2_dark = Camera {
        cell: c_dark,
        pos: [0.16, 0.50, 1.10],
        yaw: 0.0,
        pitch: -82.0f32.to_radians(),
        fov_y: 65.0f32.to_radians(),
        ..Camera::default()
    };
    let post2 = manual_exposure(EV100_UNITY);
    let warm2 = FrameScene {
        world: Some(&world2),
        camera: cam2_dark,
        meshes: Some(&mesh_frame2),
        dynamic_lights: &lights2,
        sky: world2.meta.sky,
        fog_density: 0.0,
        post: post2,
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r2.warm_up_lighting(&ctx.device, &ctx.queue, &warm2, 64), 64);

    let eval_2x1 =
        |r: &mut manifold_render::Renderer, cam: Camera, cell: u32, x_range: std::ops::RangeInclusive<f32>| {
            let sc = FrameScene {
                world: Some(&world2),
                camera: cam,
                meshes: Some(&mesh_frame2),
                dynamic_lights: &lights2,
                sky: world2.meta.sky,
                fog_density: 0.0,
                post: post2,
                reset_history: true,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &sc);
            let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            let img = read_resolved_linear(&ctx, r);
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for (gs, px) in g.samples.iter().zip(&img) {
                if gs.cell == cell && gs.surf == GBufferSample::SURF_FLOOR && x_range.contains(&gs.pos[0]) {
                    sum += f64::from(luma([px[0], px[1], px[2]]));
                    cnt += 1;
                }
            }
            assert!(cnt >= 60, "2x1 cell {cell} too few floor samples: {cnt}");
            (sum / cnt as f64) as f32
        };
    let e2_lit = eval_2x1(&mut r2, cam2_lit, c_lit, 0.20..=0.80);
    // Measure right next to the open-edge mesh partition (within PROBE_EDGE_BLEND = 0.25 of x = 0).
    let e2_dark_edge = eval_2x1(&mut r2, cam2_dark, c_dark, 0.04..=0.25);
    let ratio_2x1_edge = e2_dark_edge / e2_lit.max(1.0e-9);
    eprintln!(
        "R80 leak 2x1 doorway (Low DiffuseIrradiance): edge dark/lit = {e2_dark_edge:.4}/{e2_lit:.4} ({:.2}%)",
        ratio_2x1_edge * 100.0
    );

    assert!(lit_f_low > 50.0, "lit side too dim: {lit_f_low}");
    assert!(
        ratio_f_low <= 0.05,
        "1x1 leak room floor (Low) leaked {:.2}% (> 5%): dark={dark_f_low:.4} lit={lit_f_low:.4}",
        ratio_f_low * 100.0
    );
    assert!(
        ratio_w_low <= 0.05,
        "1x1 leak room mesh wall (Low) leaked {:.2}% (> 5%): dark={dark_w_low:.4} lit={lit_w_low:.4}",
        ratio_w_low * 100.0
    );
    assert!(
        ratio_f_hi <= 0.05,
        "1x1 leak room floor (High) leaked {:.2}% (> 5%): dark={dark_f_hi:.5} lit={lit_f_hi:.5}",
        ratio_f_hi * 100.0
    );
    assert!(
        ratio_w_hi <= 0.05,
        "1x1 leak room mesh wall (High) leaked {:.2}% (> 5%): dark={dark_w_hi:.5} lit={lit_w_hi:.5}",
        ratio_w_hi * 100.0
    );
    assert!(
        probe_ratio_low <= 0.05,
        "1x1 dark-side probes absorbed {:.2}% (> 5%) of lit-side irradiance",
        probe_ratio_low * 100.0
    );
    assert!(
        ratio_2x1_edge <= 0.05,
        "2x1 doorway mesh partition leaked {:.2}% (> 5%) within PROBE_EDGE_BLEND",
        ratio_2x1_edge * 100.0
    );
}

/// Test 2: Multi-bounce furnace accuracy (`<= 5%` of analytic) and 64-frame convergence stability.
#[test]
fn multi_bounce_furnace_accuracy_and_64_frame_convergence() {
    let Some(ctx) = physical_context_or_skip("multi_bounce_furnace_accuracy_and_64_frame_convergence") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    wb.cell_mut(c0).floor_mat = MAT_ROOM;
    wb.cell_mut(c0).wall_mat = MAT_ROOM;
    wb.cell_mut(c0).ceil_mat = MAT_ROOM;
    let world = wb.finish(LevelMeta {
        name: "r80_furnace".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(1, 0.0));

    let a_lin = 0.5f32;
    let a_srgb = srgb_oetf(a_lin);
    let emit_factor = 0.2f32;
    let l_e = emit_factor * STYL_TO_NITS;

    let mut pb = PartBuilder::new(0);
    pb.set_metallic(0.0);
    let hx = 0.42f32;
    let z0 = 0.02f32;
    let z1 = 1.48f32;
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
        name: "r80_furnace_wall".into(),
        emissive: [emit_factor; 3],
        roughness: 1.0,
        metallic: 0.0,
        double_sided: true,
        authored: true,
        ..MeshMaterial::default()
    };
    let asset = MeshAsset::finish_full(
        "r80_furnace_box",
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
    reg.set_material_override(MAT_ROOM, flat_override(a_lin, 1.0)).expect("room override");
    reg.add_mesh(asset, false).expect("add furnace box");
    let mesh_frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "r80_furnace_box", pose: Pose::new(c0, 0.5, 0.5, 0.0), ..Default::default() }],
    );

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

    let f_avg = 0.04 + 0.96 / 21.0;
    let rho = a_lin * (1.0 - f_avg);
    let expected_eq = l_e / (1.0 - rho);

    let sample_state = |r: &mut manifold_render::Renderer| -> (f32, f32) {
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &FrameScene { reset_history: false, ..scene });
        let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("atlas");
        let mut p_sum = 0.0f64;
        for p in 0..PROBES_PER_CELL {
            let pr = atlas.probe(c0, p);
            for tex in &pr {
                assert!(tex.iter().all(|v| v.is_finite()), "non-finite probe texel");
            }
            let u = |sh: [f32; 4]| sh.map(|v| v / PROBE_SCALE);
            p_sum += f64::from(luma([
                sh_irradiance(u(pr[0]), [0.0, 0.0, 1.0]) / PI,
                sh_irradiance(u(pr[1]), [0.0, 0.0, 1.0]) / PI,
                sh_irradiance(u(pr[2]), [0.0, 0.0, 1.0]) / PI,
            ]));
        }
        let probe_l = (p_sum / f64::from(PROBES_PER_CELL)) as f32;
        let lin = read_resolved_linear(&ctx, r);
        let px_sum: f64 = lin.iter().map(|px| f64::from(luma([px[0], px[1], px[2]])) / f64::from(p_exp)).sum();
        let res_l = (px_sum / lin.len() as f64) as f32;
        (probe_l, res_l)
    };

    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 32), 32);
    let (p32, r32) = sample_state(&mut r);
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &FrameScene { reset_history: false, ..scene }, 31), 31);
    let (p64, r64) = sample_state(&mut r);
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &FrameScene { reset_history: false, ..scene }, 63), 63);
    let (p128, r128) = sample_state(&mut r);

    let err_p64 = (p64 - expected_eq).abs() / expected_eq;
    let err_r64 = (r64 - expected_eq).abs() / expected_eq;
    let err_p128 = (p128 - expected_eq).abs() / expected_eq;
    let err_r128 = (r128 - expected_eq).abs() / expected_eq;
    let drift_64_128 = (p128 - p64).abs() / expected_eq;

    eprintln!(
        "R80 furnace (expected={expected_eq:.2}): f32=({p32:.2},{r32:.2}) f64=({p64:.2} [{:.2}%], {r64:.2} [{:.2}%]) \
         f128=({p128:.2} [{:.2}%], {r128:.2} [{:.2}%]) drift64->128={:.2}%",
        err_p64 * 100.0,
        err_r64 * 100.0,
        err_p128 * 100.0,
        err_r128 * 100.0,
        drift_64_128 * 100.0,
    );

    assert!(err_p64 <= 0.05, "furnace probe @64 rel err {:.2}% > 5%", err_p64 * 100.0);
    assert!(err_r64 <= 0.05, "furnace resolved @64 rel err {:.2}% > 5%", err_r64 * 100.0);
    assert!(err_p128 <= 0.05, "furnace probe @128 rel err {:.2}% > 5%", err_p128 * 100.0);
    assert!(err_r128 <= 0.05, "furnace resolved @128 rel err {:.2}% > 5%", err_r128 * 100.0);
    assert!(drift_64_128 <= 0.04, "furnace unstable between f64 and f128: drift {:.2}%", drift_64_128 * 100.0);
}

/// Test 3: Probe atlas finiteness, tuned constants, public WGSL signatures, and deterministic
/// batch scheduling sanity.
#[test]
fn probe_constants_and_schedule_sanity() {
    assert!((0.90..=0.99).contains(&PROBE_HYSTERESIS), "PROBE_HYSTERESIS={PROBE_HYSTERESIS}");
    assert!((10..=64).contains(&PROBE_RAMP_FULL), "PROBE_RAMP_FULL={PROBE_RAMP_FULL}");
    assert!((0.04..=0.15).contains(&PROBE_VIS_SOFTNESS), "PROBE_VIS_SOFTNESS={PROBE_VIS_SOFTNESS} out of tuned range");
    assert!((0.15..=0.35).contains(&PROBE_BACKFACE_MAX), "PROBE_BACKFACE_MAX={PROBE_BACKFACE_MAX}");
    assert_eq!(PROBE_RAYS, 8);
    assert_eq!(PROBE_NEAR_MAX + PROBE_ROUND_ROBIN, 640);

    // Ramp monotonically reaches PROBE_HYSTERESIS exactly at PROBE_RAMP_FULL.
    assert_eq!(probe_blend_constant(0), 0.0);
    assert!(probe_blend_constant(PROBE_RAMP_FULL - 1) < PROBE_HYSTERESIS);
    assert_eq!(probe_blend_constant(PROBE_RAMP_FULL), PROBE_HYSTERESIS);
    assert_eq!(probe_blend_constant(u8::MAX), PROBE_HYSTERESIS);

    // Back-face validity threshold sanity.
    assert!(probe_texels_valid([1.0, 1.0, 0.0, 1.0]));
    assert!(!probe_texels_valid([1.0, 1.0, 0.375, 1.0]));
    assert!(!probe_texels_valid([1.0, 1.0, 0.0, 0.0]));

    // Every public WGSL signature in `light_phys_probe.wgsl` must stay intact and validate with Naga.
    let light_src = light_shader_source_for(ShadingModel::Physical);
    let probe_src = probe_shader_source();
    for required in [
        "fn indirect_diffuse_primary(",
        "fn probe_indirect_and_dir(",
        "fn probe_radiance_dir(",
        "fn probe_spec_radiance_n(",
        "fn probe_spec_radiance(",
        "fn secondary_probe_irradiance(",
        "fn probe_debug_radiance(",
        "fn probe_pos(",
        "fn probe_is_valid(",
        "fn probe_capacity(",
        "fn probe_texel(",
        "fn probe_irradiance(",
        "fn probe_radiance(",
    ] {
        assert!(light_src.contains(required), "physical light shader missing `{required}`");
        assert!(probe_src.contains(required), "probe shader missing `{required}`");
    }
    for (name, src) in [("light:physical", &light_src), ("probe", &probe_src)] {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("validate {name}: {e:?}"));
    }

    // Deterministic scheduling across two identical runs on a multi-room portal graph.
    let mut wb = WorldBuilder::new();
    let g = wb.grid(20, 20);
    wb.set_kind(g.at(9, 10), 0, EdgeKind::Wall);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let cam_cell = g.at(5, 5);

    let run_sched = || {
        let mut s = ProbeSchedule::default();
        s.reset(&packed);
        let mut plans = Vec::new();
        for _ in 0..8 {
            let plan = s.plan(cam_cell, world.len() as u32);
            s.commit(&plan);
            plans.push(plan);
        }
        plans
    };
    assert_eq!(run_sched(), run_sched(), "ProbeSchedule must be deterministic");

    // GPU probe atlas finiteness across all texels after warm-up.
    let Some(ctx) = physical_context_or_skip("probe_constants_and_schedule_sanity_gpu") else { return };
    let mut wb_small = WorldBuilder::new();
    let patch = wb_small.grid(3, 2);
    for c in patch.cells() {
        wb_small.cell_mut(c).floor = Plane::flat(0.0);
        wb_small.cell_mut(c).ceil = Plane::flat(1.8);
        wb_small.cell_mut(c).floor_mat = MAT_ROOM;
        wb_small.cell_mut(c).wall_mat = MAT_ROOM;
        wb_small.cell_mut(c).ceil_mat = MAT_ROOM;
    }
    let small_world = wb_small.finish(LevelMeta {
        name: "r80_atlas_sanity".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let small_packed = pack_cells(&small_world, &LightBake::flat(small_world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_ROOM, flat_override(0.5, 1.0)).expect("room override");
    let light = DynamicLightInput {
        cell: patch.at(0, 0),
        pos: [0.5, 0.5, 1.4],
        color: [1.0, 0.95, 0.85],
        intensity: 1200.0,
        radius: 6.0,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let mut r = renderer_for(&ctx, phys_cfg(RayQuality::High, (96, 54), DebugView::None));
    r.upload_cells(&ctx.device, &ctx.queue, &small_packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    let scene = FrameScene {
        world: Some(&small_world),
        camera: Camera { cell: patch.at(1, 0), pos: [0.5, 0.5, 0.9], ..Camera::default() },
        dynamic_lights: &[light],
        sky: small_world.meta.sky,
        fog_density: 0.0,
        post: manual_exposure(8.0),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 16), 16);
    let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
    assert!(!atlas.texels.is_empty());
    for (i, tex) in atlas.texels.iter().enumerate() {
        for (ch, &v) in tex.iter().enumerate() {
            assert!(v.is_finite() && v.abs() <= 65_504.0, "atlas texel {i} ch {ch} invalid: {v}");
        }
    }
}
