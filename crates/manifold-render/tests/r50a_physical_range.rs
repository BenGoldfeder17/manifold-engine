//! Tests for R50a: physical primary view range (`env.ranges.x = 160`), raised portal-step and
//! loop bounds, saturated 6-bit portal-step packing, open-sky rising run-out -> `SURF_SKY` else
//! far-field `SURF_MISS`, and physical CPU/GPU primary-ray parity (with and without meshes).

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march, march_physical};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::env::{PHYSICAL_MAX_RAY_STEPS, PHYSICAL_PRIMARY_RANGE, build_env_uniforms};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_env_uniforms, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, PARITY_MAX_STEPS, PARITY_RANGE, ParityMeshes, RayQuality, RenderConfig,
    ShadingModel, UpscaleMode,
};

fn box_asset(id: &str, half: f32, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, height], [0.8, 0.35, 0.25, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        height,
    )
}

fn open_sky_corridor(len: u32, width: u32, ceil_h: f32) -> (manifold_core::World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(len, width, 0.0, ceil_h, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = b.finish(LevelMeta {
        name: format!("r50a_open_corridor_{len}x{width}"),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(yard.at(0, width / 2), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, yard)
}

fn roofed_corridor(len: u32, width: u32, ceil_h: f32) -> (manifold_core::World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let hall = b.euclidean_room(len, width, 0.0, ceil_h, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        name: format!("r50a_roofed_corridor_{len}x{width}"),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(hall.at(0, width / 2), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, hall)
}

#[test]
fn env_uniforms_report_physical_range_and_far_field_flag() {
    let cfg = RenderConfig::default();
    let scene = FrameScene { post: manual_exposure(12.0), ..FrameScene::default() };

    let styl = build_env_uniforms(&scene, &cfg, false, None);
    assert_eq!(styl.ranges, [60.0, 32.0, 96.0, 0.0]);
    assert_eq!(styl.flags[2], 0);

    let phys = build_env_uniforms(&scene, &cfg, true, None);
    assert_eq!(phys.ranges, [PHYSICAL_PRIMARY_RANGE, 32.0, 96.0, 0.0]);
    assert_eq!(phys.ranges[0], 160.0);
    assert_eq!(phys.flags[2] & 1, 1);

    let Some(ctx) = physical_context_or_skip("env_uniforms_report_physical_range_and_far_field_flag") else {
        return;
    };
    let (world, yard) = open_sky_corridor(4, 3, 10.0);
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let cam = Camera { cell: yard.at(0, 1), pos: [0.5, 0.5, EYE], ..Camera::default() };
    let frame_scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky: world.meta.sky,
        post: manual_exposure(12.0),
        reset_history: true,
        ..FrameScene::default()
    };

    for (shading, want_range, want_flag_z) in [
        (ShadingModel::Stylised, 60.0f32, 0u32),
        (ShadingModel::Physical, PHYSICAL_PRIMARY_RANGE, 1u32),
    ] {
        let rcfg = RenderConfig {
            output_size: (64, 36),
            upscale_mode: UpscaleMode::Bilinear,
            quality: RayQuality::Low,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, rcfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene);
        let env = read_env_uniforms(&ctx, &r);
        assert_eq!(env.ranges[0], want_range, "{shading:?}: ranges.x");
        assert_eq!(env.ranges[1], 32.0, "{shading:?}: ranges.y");
        assert_eq!(env.ranges[2], 96.0, "{shading:?}: ranges.z");
        assert_eq!(env.flags[2] & 1, want_flag_z, "{shading:?}: flags.z bit 0");
    }
}

#[test]
fn cpu_march_physical_runout_rules() {
    // 1. 120-cell corridor: stylised misses past 60, physical hits the far wall at ~119.44.
    let (w120, y120) = open_sky_corridor(120, 3, 40.0);
    let h_styl = march(&w120, y120.at(0, 1), [0.5, 0.5, 1.0], [1.0, 0.0, 0.0], PARITY_RANGE, PARITY_MAX_STEPS);
    assert_eq!(h_styl.surf, Surf::Miss);

    let h_phys = march_physical(
        &w120,
        y120.at(0, 1),
        [0.5, 0.5, 1.0],
        [1.0, 0.0, 0.0],
        PHYSICAL_PRIMARY_RANGE,
        PHYSICAL_MAX_RAY_STEPS,
    );
    assert_eq!(h_phys.surf, Surf::Wall);
    assert_eq!(h_phys.cell, y120.at(119, 1));
    assert!((h_phys.t - 119.44).abs() < 0.1, "unexpected far wall t={}", h_phys.t);
    assert_eq!(h_phys.steps, 119);

    // 2. 200-cell open-sky yard: rising & horizontal run-out -> Surf::Sky; downward run-out -> Surf::Miss.
    let (w200, y200) = open_sky_corridor(200, 3, 60.0);
    let rise_d = {
        let v = [1.0f32, 0.0, 0.05];
        let l = (v[0] * v[0] + v[2] * v[2]).sqrt();
        [v[0] / l, 0.0, v[2] / l]
    };
    let h_rise =
        march_physical(&w200, y200.at(0, 1), [0.5, 0.5, 2.0], rise_d, PHYSICAL_PRIMARY_RANGE, PHYSICAL_MAX_RAY_STEPS);
    assert_eq!(h_rise.surf, Surf::Sky, "rising open-sky run-out must classify as Surf::Sky");
    assert!(h_rise.t > 158.0 && h_rise.t <= PHYSICAL_PRIMARY_RANGE, "unexpected rising sky t={}", h_rise.t);

    let h_horiz = march_physical(
        &w200,
        y200.at(0, 1),
        [0.5, 0.5, 2.0],
        [1.0, 0.0, 0.0],
        PHYSICAL_PRIMARY_RANGE,
        PHYSICAL_MAX_RAY_STEPS,
    );
    assert_eq!(h_horiz.surf, Surf::Sky, "horizontal (d.z == 0) open-sky run-out must classify as Surf::Sky");

    let down_d = {
        let v = [1.0f32, 0.0, -0.005];
        let l = (v[0] * v[0] + v[2] * v[2]).sqrt();
        [v[0] / l, 0.0, v[2] / l]
    };
    let h_down =
        march_physical(&w200, y200.at(0, 1), [0.5, 0.5, 2.0], down_d, PHYSICAL_PRIMARY_RANGE, PHYSICAL_MAX_RAY_STEPS);
    assert_eq!(h_down.surf, Surf::Miss, "downward open-sky run-out must classify as Surf::Miss");
    assert_eq!(h_down.t, PHYSICAL_PRIMARY_RANGE);

    // 3. 200-cell roofed corridor: rising run-out is NOT open sky -> Surf::Miss.
    let (r200, h200) = roofed_corridor(200, 3, 60.0);
    let h_roofed =
        march_physical(&r200, h200.at(0, 1), [0.5, 0.5, 2.0], rise_d, PHYSICAL_PRIMARY_RANGE, PHYSICAL_MAX_RAY_STEPS);
    assert_eq!(h_roofed.surf, Surf::Miss, "rising roofed run-out must remain Surf::Miss");
    assert_eq!(h_roofed.t, PHYSICAL_PRIMARY_RANGE);

    // 4. Step-limit run-out follows the same rule.
    let h_step_rise = march_physical(&w120, y120.at(0, 1), [0.5, 0.5, 2.0], rise_d, PHYSICAL_PRIMARY_RANGE, 10);
    assert_eq!(h_step_rise.surf, Surf::Sky);
    assert_eq!(h_step_rise.steps, 10);

    let h_step_down = march_physical(&w120, y120.at(0, 1), [0.5, 0.5, 2.0], down_d, PHYSICAL_PRIMARY_RANGE, 10);
    assert_eq!(h_step_down.surf, Surf::Miss);
    assert_eq!(h_step_down.t, PHYSICAL_PRIMARY_RANGE);
}

#[test]
fn physical_hits_120_cell_wall_and_mesh_with_full_cpu_parity() {
    let Some(ctx) = physical_context_or_skip("physical_hits_120_cell_wall_and_mesh_with_full_cpu_parity") else {
        return;
    };

    let (world, yard) = open_sky_corridor(120, 5, 30.0);
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.6));

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_asset("far_pillar", 0.45, 2.2), false).expect("add far_pillar");
    let placements = [MeshPlacement {
        mesh_id: "far_pillar",
        pose: Pose::new(yard.at(110, 2), 0.5, 0.5, 0.0),
        ..Default::default()
    }];
    let frame = reg.build_gpu_frame(&world, &placements);
    let meshes = ParityMeshes { frame: &frame, textures: &reg.mesh_textures, large_textures: &reg.large_mesh_textures };

    let cam = Camera {
        cell: yard.at(0, 2),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 40.0_f32.to_radians(),
        ..Camera::default()
    };

    // Stylised mode: rays beyond 60 cells miss the 110-cell mesh and 120-cell wall.
    let styl_cfg = RenderConfig {
        output_size: (192, 108),
        upscale_mode: UpscaleMode::Bilinear,
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r_styl = renderer_for(&ctx, styl_cfg);
    r_styl.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    let rep_styl_world = r_styl.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    assert!(
        rep_styl_world.agreement_ratio >= 0.995 && rep_styl_world.mismatches.surface == 0,
        "stylised world parity {:.4}% ({:?})",
        rep_styl_world.agreement_ratio * 100.0,
        rep_styl_world.mismatches
    );
    let g_styl = r_styl.read_gbuffer(&ctx.device, &ctx.queue).expect("styl gbuffer");
    // Past 60 cells a stylised ray runs out: a falling one misses, and since #93 a level or rising
    // one under open sky is SURF_SKY at the distance walked (at most 60 cells).
    let styl_misses = g_styl.samples.iter().filter(|s| s.surf == GBufferSample::SURF_MISS).count();
    let styl_sky_runouts = g_styl.samples.iter().filter(|s| s.surf == 12 && s.t > 55.0 && s.t <= 60.0).count();
    let styl_far_wall = g_styl.samples.iter().filter(|s| s.surf == GBufferSample::SURF_WALL && s.t > 100.0).count();
    assert!(
        styl_misses > 0 && styl_sky_runouts > 0 && styl_misses + styl_sky_runouts > 100,
        "stylised mode should run out past 60 cells, got {styl_misses} misses and {styl_sky_runouts} sky run-outs"
    );
    assert_eq!(styl_far_wall, 0, "stylised mode must not hit wall past 60 cells");

    // Physical mode: hits both the 120-cell far wall and the 110-cell mesh, saturates portal_steps
    // at 63 (no modulo-64 wrap), and agrees 100% with the physical CPU twins.
    let phys_cfg = RenderConfig { shading: ShadingModel::Physical, ..styl_cfg };
    let mut r_phys = renderer_for(&ctx, phys_cfg);
    r_phys.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let rep_phys_world = r_phys.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    assert!(
        rep_phys_world.agreement_ratio >= 0.995 && rep_phys_world.mismatches.surface == 0,
        "physical world parity {:.4}% ({:?})",
        rep_phys_world.agreement_ratio * 100.0,
        rep_phys_world.mismatches
    );
    let g_phys_world = r_phys.read_gbuffer(&ctx.device, &ctx.queue).expect("phys world gbuffer");
    let far_wall_samples: Vec<&GBufferSample> = g_phys_world
        .samples
        .iter()
        .filter(|s| s.surf == GBufferSample::SURF_WALL && s.cell == yard.at(119, 2))
        .collect();
    assert!(
        far_wall_samples.len() >= 10,
        "physical mode should hit far wall at cell 119, got {}",
        far_wall_samples.len()
    );
    for s in &far_wall_samples {
        assert!(s.t > 118.0 && s.t < 130.0, "unexpected far wall t={}", s.t);
        assert_eq!(s.portal_steps, 63, "portal_steps > 63 must saturate at 63 (got {})", s.portal_steps);
    }

    let rep_phys_mesh =
        r_phys.check_cpu_gpu_parity_with_meshes(&ctx.device, &ctx.queue, &world, cam, &meshes, PHYSICAL_PRIMARY_RANGE);
    assert!(
        rep_phys_mesh.agreement_ratio >= 0.995 && rep_phys_mesh.mismatches.gpu_miss == 0,
        "physical mesh parity {:.4}% ({:?})",
        rep_phys_mesh.agreement_ratio * 100.0,
        rep_phys_mesh.mismatches
    );
    let g_phys_mesh = r_phys.read_gbuffer(&ctx.device, &ctx.queue).expect("phys mesh gbuffer");
    let far_mesh_hits = g_phys_mesh
        .samples
        .iter()
        .filter(|s| s.surf == GBufferSample::SURF_MESH && s.cell == yard.at(110, 2) && s.t > 108.0)
        .count();
    assert!(far_mesh_hits >= 5, "physical mode should hit far mesh at cell 110, got {far_mesh_hits}");
}

#[test]
fn physical_runout_open_sky_and_roofed_agree_with_cpu() {
    let Some(ctx) = physical_context_or_skip("physical_runout_open_sky_and_roofed_agree_with_cpu") else {
        return;
    };

    // 1. 200-cell open-sky yard with high ceiling (60 cells) and narrow vertical FOV so upper
    // pixels rise slowly (running out at 160 -> SURF_SKY) and just-below-horizon pixels descend
    // slowly (running out at 160 before hitting floor -> SURF_MISS).
    let (open_world, open_yard) = open_sky_corridor(200, 5, 60.0);
    let open_cells = pack_cells(&open_world, &LightBake::flat(open_world.len(), 0.5));
    let cam = Camera {
        cell: open_yard.at(0, 2),
        pos: [0.5, 0.5, 2.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 8.0_f32.to_radians(),
        ..Camera::default()
    };

    let cfg = RenderConfig {
        output_size: (160, 90),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &open_cells);

    let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &open_world, cam);
    assert!(
        rep.agreement_ratio >= 0.999 && rep.mismatches.surface == 0 && rep.mismatches.distance == 0,
        "open-sky run-out parity {:.4}% ({:?})",
        rep.agreement_ratio * 100.0,
        rep.mismatches
    );

    let empty_frame = manifold_assets::MeshGpuFrame::new();
    let empty_tex: [&[u8]; 0] = [];
    let empty_meshes = ParityMeshes { frame: &empty_frame, textures: &empty_tex, large_textures: &empty_tex };
    let rep_m = r.check_cpu_gpu_parity_with_meshes(
        &ctx.device,
        &ctx.queue,
        &open_world,
        cam,
        &empty_meshes,
        PHYSICAL_PRIMARY_RANGE,
    );
    assert!(
        rep_m.agreement_ratio >= 0.999 && rep_m.mismatches.surface == 0 && rep_m.mismatches.distance == 0,
        "open-sky run-out mesh-twin parity {:.4}% ({:?})",
        rep_m.agreement_ratio * 100.0,
        rep_m.mismatches
    );

    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let aspect = g.width as f32 / g.height as f32;
    let mut runout_sky = 0usize;
    let mut runout_miss = 0usize;
    for py in 0..g.height {
        let ny = 1.0 - ((py as f32 + 0.5) / g.height as f32) * 2.0;
        for px in 0..g.width {
            let nx = ((px as f32 + 0.5) / g.width as f32) * 2.0 - 1.0;
            let d = cam.ray(nx, ny, aspect);
            let s = g.at(px, py);
            if s.surf == 12 && s.t > 155.0 {
                assert!(d[2] >= 0.0, "run-out SURF_SKY pixel ({px},{py}) had d.z={}", d[2]);
                runout_sky += 1;
            } else if s.surf == GBufferSample::SURF_MISS {
                assert!(d[2] < 0.0, "open-sky SURF_MISS pixel ({px},{py}) had d.z={}", d[2]);
                assert!((s.t - PHYSICAL_PRIMARY_RANGE).abs() < 1.0e-3, "far-field miss t={}", s.t);
                runout_miss += 1;
            }
        }
    }
    assert!(runout_sky > 200, "expected >200 rising run-out SURF_SKY pixels, got {runout_sky}");
    assert!(runout_miss > 100, "expected >100 downward run-out SURF_MISS pixels, got {runout_miss}");

    // 2. 200-cell roofed corridor: rising run-out pixels must classify as SURF_MISS, never SURF_SKY.
    let (roof_world, roof_hall) = roofed_corridor(200, 5, 60.0);
    let roof_cells = pack_cells(&roof_world, &LightBake::flat(roof_world.len(), 0.5));
    let roof_cam = Camera { cell: roof_hall.at(0, 2), ..cam };
    let mut r_roof = renderer_for(&ctx, cfg);
    r_roof.upload_cells(&ctx.device, &ctx.queue, &roof_cells);
    let rep_roof = r_roof.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &roof_world, roof_cam);
    assert!(
        rep_roof.agreement_ratio >= 0.999 && rep_roof.mismatches.surface == 0 && rep_roof.mismatches.distance == 0,
        "roofed run-out parity {:.4}% ({:?})",
        rep_roof.agreement_ratio * 100.0,
        rep_roof.mismatches
    );
    let g_roof = r_roof.read_gbuffer(&ctx.device, &ctx.queue).expect("roof gbuffer");
    let roof_sky = g_roof.samples.iter().filter(|s| s.surf == 12).count();
    let roof_miss = g_roof.samples.iter().filter(|s| s.surf == GBufferSample::SURF_MISS).count();
    assert_eq!(roof_sky, 0, "roofed corridor must never classify run-out as SURF_SKY");
    assert!(roof_miss > 300, "roofed corridor should produce SURF_MISS run-outs, got {roof_miss}");
}

#[test]
fn physical_diagonal_walk_exceeds_192_portal_steps() {
    let Some(ctx) = physical_context_or_skip("physical_diagonal_walk_exceeds_192_portal_steps") else {
        return;
    };
    let Some(_) = gpu_context_or_skip("physical_diagonal_walk_exceeds_192_portal_steps(gpu)") else {
        return;
    };

    // Diagonal staircase of 108 (east, north) steps: straight 45-degree ray crosses 215 portals
    // (> stylised 192 step limit) over ~152 cells (< physical 160 range) to reach the end wall.
    const N: usize = 108;
    let mut b = WorldBuilder::new();
    let mut grid = Vec::with_capacity(2 * N + 1);
    for _ in 0..=(2 * N) {
        let p = b.euclidean_room(1, 1, 0.0, 20.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        grid.push(p.at(0, 0));
    }
    for k in 0..N {
        let a = grid[2 * k];
        let mid = grid[2 * k + 1];
        let next = grid[2 * k + 2];
        b.link(a, 0, mid, 2, EdgeKind::Open);
        b.link(mid, 1, next, 3, EdgeKind::Open);
    }
    let world = b.finish(LevelMeta {
        name: "r50a_diagonal_215_steps".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(grid[0], 0.5, 0.5, std::f32::consts::FRAC_PI_4),
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    // Start at (0.65, 0.35) so a 45-degree ray exits east at y=0.70, then north at x=0.30,
    // staying 0.30 cells clear of every WALL_T=0.06 side wall slab for all 216 crossings.
    let cam = Camera {
        cell: grid[0],
        pos: [0.65, 0.35, 1.5],
        yaw: std::f32::consts::FRAC_PI_4,
        pitch: 0.0,
        fov_y: 4.0_f32.to_radians(),
        ..Camera::default()
    };

    // Verify CPU reaches the final cell (`grid[2*N]`) in > 192 steps.
    let center_hit = march_physical(
        &world,
        cam.cell,
        cam.pos,
        cam.ray(0.0, 0.0, 1.0),
        PHYSICAL_PRIMARY_RANGE,
        PHYSICAL_MAX_RAY_STEPS,
    );
    assert_eq!(center_hit.surf, Surf::Wall);
    assert_eq!(center_hit.cell, grid[2 * N]);
    assert!(center_hit.steps > PARITY_MAX_STEPS, "expected > 192 steps, got {}", center_hit.steps);

    let cfg = RenderConfig {
        output_size: (96, 54),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    assert!(
        rep.agreement_ratio >= 0.995 && rep.mismatches.gpu_miss == 0,
        "diagonal >192-step parity {:.4}% ({:?})",
        rep.agreement_ratio * 100.0,
        rep.mismatches
    );

    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let end_wall_hits =
        g.samples.iter().filter(|s| s.surf == GBufferSample::SURF_WALL && s.cell == grid[2 * N]).count();
    assert!(end_wall_hits >= 1, "GPU physical walk must reach the end wall past 192 portal steps");
}
