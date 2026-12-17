//! R33a tests: 96-byte `GpuDynamicLight` records, cell-sorted lower-bound lookup, 4096-record cap,
//! intensity-derived reach (> 3 portal hops), portal transforms of spot & area axes, overflow
//! reporting, and GPU verification through rotated and mirrored portals.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Plane, SkySettings};
use manifold_render::test_support::{
    manual_exposure, mean_luminance, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DynamicLightInput, FrameScene, GPU_DYNAMIC_LIGHT_BYTES, LIGHT_FLAG_CASTS_SHADOW,
    LIGHT_FLAG_PHYSICAL_CD, LIGHT_FLAG_PROFILE_MASK, LIGHT_FLAG_PROFILE_SHIFT, LIGHT_FLAG_REACTIVE,
    LIGHT_FLAG_SAMPLED_EMITTER, LIGHT_FLAG_SHAPE_MASK, LIGHT_FLAG_TWO_SIDED, LightShape, LightUnits,
    MAX_GPU_DYN_LIGHTS, RayQuality, RenderConfig, ShadingModel, UpscaleMode, derived_light_reach,
    light_shader_source_for, pack_dynamic_lights_summary, probe_shader_source,
};

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

/// Build a 6-cell corridor (cells 0..=5) where:
/// - 0 -> 1: East (0) -> West (2), normal
/// - 1 -> 2: East (0) -> West (2), normal
/// - 2 -> 3: East (0) -> South (3), 90-degree CCW portal (corridor turns North/+Y in cell 3)
/// - 3 -> 4: North (1) -> South (3), mirrored portal (`flip = true`, corridor continues North/+Y)
/// - 4 -> 5: North (1) -> South (3), normal (cell 5's far wall is North edge 1, at y = 1)
fn six_cell_portal_corridor() -> manifold_core::world::World {
    let mut wb = WorldBuilder::new();
    let mut ids = Vec::with_capacity(6);
    for _ in 0..6 {
        let c = wb.add_cell();
        let cell = wb.cell_mut(c);
        cell.floor = Plane::flat(0.0);
        cell.ceil = Plane::flat(CEIL);
        cell.floor_mat = mat::WHITE_TILE;
        cell.wall_mat = mat::WHITE_TILE;
        cell.ceil_mat = mat::CEIL_TILE;
        ids.push(c);
    }
    wb.link(ids[0], 0, ids[1], 2, EdgeKind::Open);
    wb.link(ids[1], 0, ids[2], 2, EdgeKind::Open);
    // 90-degree rotated portal: East (0) of cell 2 -> South (3) of cell 3.
    wb.link(ids[2], 0, ids[3], 3, EdgeKind::Open);
    // Mirrored portal: North (1) of cell 3 -> South (3) of cell 4 with flip = true.
    wb.link_ex(ids[3], 1, ids[4], 3, EdgeKind::Open, true, 0.0);
    wb.link(ids[4], 1, ids[5], 3, EdgeKind::Open);

    wb.finish(LevelMeta {
        name: "r33a_portal_corridor".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    })
}

#[test]
fn gpu_dynamic_light_layout_and_constants_match_wgsl() {
    assert_eq!(GPU_DYNAMIC_LIGHT_BYTES, 96);
    assert_eq!(MAX_GPU_DYN_LIGHTS, 4096);

    for (label, src) in [
        ("light:stylised", light_shader_source_for(ShadingModel::Stylised)),
        ("light:physical", light_shader_source_for(ShadingModel::Physical)),
        ("probe", probe_shader_source()),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {label}: {e}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (h, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("GpuDynamicLight"))
            .unwrap_or_else(|| panic!("{label}: missing GpuDynamicLight"));
        assert_eq!(layouter[h].size as usize, 96, "{label}: GpuDynamicLight WGSL size must be 96 B");
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            panic!("{label}: GpuDynamicLight is not a struct");
        };
        let offsets: Vec<u32> = members.iter().map(|m| m.offset).collect();
        assert_eq!(offsets, vec![0, 16, 32, 48, 64, 80], "{label}: GpuDynamicLight field offsets");

        let wgsl_u32 = |name: &str| -> u32 {
            module
                .constants
                .iter()
                .find(|(_, c)| c.name.as_deref() == Some(name))
                .map(|(_, c)| match module.global_expressions[c.init] {
                    naga::Expression::Literal(naga::Literal::U32(v)) => v,
                    ref other => panic!("{label}: unexpected init for {name}: {other:?}"),
                })
                .unwrap_or_else(|| panic!("{label}: missing constant {name}"))
        };
        assert_eq!(wgsl_u32("MAX_GPU_DYN_LIGHTS"), MAX_GPU_DYN_LIGHTS as u32);
        assert_eq!(wgsl_u32("LIGHT_SHAPE_POINT"), LightShape::Point as u32);
        assert_eq!(wgsl_u32("LIGHT_SHAPE_SPHERE"), LightShape::Sphere as u32);
        assert_eq!(wgsl_u32("LIGHT_SHAPE_RECT"), LightShape::Rect as u32);
        assert_eq!(wgsl_u32("LIGHT_SHAPE_DISC"), LightShape::Disc as u32);
        assert_eq!(wgsl_u32("LIGHT_FLAG_SHAPE_MASK"), LIGHT_FLAG_SHAPE_MASK);
        assert_eq!(wgsl_u32("LIGHT_FLAG_TWO_SIDED"), LIGHT_FLAG_TWO_SIDED);
        assert_eq!(wgsl_u32("LIGHT_FLAG_CASTS_SHADOW"), LIGHT_FLAG_CASTS_SHADOW);
        assert_eq!(wgsl_u32("LIGHT_FLAG_SAMPLED_EMITTER"), LIGHT_FLAG_SAMPLED_EMITTER);
        assert_eq!(wgsl_u32("LIGHT_FLAG_PHYSICAL_CD"), LIGHT_FLAG_PHYSICAL_CD);
        assert_eq!(wgsl_u32("LIGHT_FLAG_REACTIVE"), LIGHT_FLAG_REACTIVE);
        assert_eq!(wgsl_u32("LIGHT_FLAG_PROFILE_SHIFT"), LIGHT_FLAG_PROFILE_SHIFT);
        assert_eq!(wgsl_u32("LIGHT_FLAG_PROFILE_MASK"), LIGHT_FLAG_PROFILE_MASK);
    }
}

#[test]
fn intensity_derived_reach_unfolds_five_hops_and_transforms_portal_axes() {
    let world = six_cell_portal_corridor();
    // Bright rect light in cell 0 facing East (+X) with auto-derived reach (radius = 0.0).
    let rect = DynamicLightInput {
        cell: 0,
        pos: [0.5, 0.5, 0.9],
        color: [1.0, 0.9, 0.8],
        intensity: 8000.0,
        radius: 0.0,
        spot_dir: [1.0, 0.0, 0.0],
        spot_cos: 0.75,
        shape: LightShape::Rect,
        units: LightUnits::Candela,
        half_size: [0.3, 0.2],
        axis_u: [0.0, 1.0, 0.0],
        axis_v: [0.0, 0.0, 1.0],
        two_sided: false,
        casts_shadow: true,
        sampled_emitter: false,
        profile_id: 3,
        stylised_intensity: 0.0,
    };
    let reach = derived_light_reach(&rect);
    assert!(reach > 10.0, "expected auto-derived reach > 10 cells for 8000 cd light, got {reach}");

    let (rows, dropped) = pack_dynamic_lights_summary(Some(&world), Some(0), &[rect]);
    assert_eq!(dropped, 0);
    // All 6 cells (0..=5, 5 portal hops) must receive an image, sorted ascending by cell id.
    let cells: Vec<u32> = rows.iter().map(|r| r.cell_flags[0]).collect();
    assert_eq!(cells, vec![0, 1, 2, 3, 4, 5], "light must unfold all 5 portal hops");

    // Inspect cell 5's transformed frame: corridor ran +X in cells 0..2, turned 90 deg CCW to +Y in
    // cell 3, and mirrored across the North-South portal into cell 4 (flipping X, preserving +Y).
    let row5 = rows[5];
    let pos5 = [row5.pos_radius[0], row5.pos_radius[1], row5.pos_radius[2]];
    let dir5 = [row5.spot_dir_cos[0], row5.spot_dir_cos[1], row5.spot_dir_cos[2]];
    let u5 = [row5.axis_u_half[0], row5.axis_u_half[1], row5.axis_u_half[2]];
    let v5 = [row5.axis_v_half[0], row5.axis_v_half[1], row5.axis_v_half[2]];

    // Light sits 5 cells behind cell 5 along -Y (y = -4.5 in cell 5's chart).
    assert!((pos5[0] - 0.5).abs() < 1e-4, "pos5.x={}", pos5[0]);
    assert!((pos5[1] - (-4.5)).abs() < 1e-4, "pos5.y={}", pos5[1]);
    assert!((pos5[2] - 0.9).abs() < 1e-4, "pos5.z={}", pos5[2]);
    // Spot direction must now point +Y down cell 5 toward its far North wall.
    assert!((dir5[0]).abs() < 1e-4 && (dir5[1] - 1.0).abs() < 1e-4 && (dir5[2]).abs() < 1e-4, "dir5={dir5:?}");
    // Orthonormal tangent axes survive both rotated and mirrored portals.
    assert!((len3(u5) - 1.0).abs() < 1e-4, "u5 not unit: {u5:?}");
    assert!((len3(v5) - 1.0).abs() < 1e-4, "v5 not unit: {v5:?}");
    assert!(dot3(dir5, u5).abs() < 1e-4, "dir5 not orthogonal to u5");
    assert!(dot3(dir5, v5).abs() < 1e-4, "dir5 not orthogonal to v5");
    assert!(dot3(u5, v5).abs() < 1e-4, "u5 not orthogonal to v5");
    assert!((row5.axis_u_half[3] - 0.3).abs() < 1e-6 && (row5.axis_v_half[3] - 0.2).abs() < 1e-6);
    assert_eq!(row5.cell_flags[1] & LIGHT_FLAG_SHAPE_MASK, LightShape::Rect as u32);
    assert_eq!((row5.cell_flags[1] >> LIGHT_FLAG_PROFILE_SHIFT) & LIGHT_FLAG_PROFILE_MASK, 3);
    assert_ne!(row5.cell_flags[1] & LIGHT_FLAG_PHYSICAL_CD, 0);
    assert_ne!(row5.cell_flags[1] & LIGHT_FLAG_CASTS_SHADOW, 0);
}

#[test]
fn sorted_runs_exceed_256_records_and_report_overflow() {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(20, 1, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta::default());

    // 100 lights x ~5 cells = ~500 records (> 256, <= 4096): zero dropped, sorted ascending.
    let lights_500: Vec<DynamicLightInput> = (0..100u32)
        .rev()
        .map(|k| DynamicLightInput {
            cell: room.at(k % 20, 0),
            pos: [0.5, 0.5, 0.9],
            color: [1.0, 1.0, 1.0],
            intensity: 200.0,
            radius: 2.2,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        })
        .collect();
    let (rows, dropped) = pack_dynamic_lights_summary(Some(&world), Some(room.at(0, 0)), &lights_500);
    assert_eq!(dropped, 0);
    assert!(rows.len() > 256 && rows.len() <= MAX_GPU_DYN_LIGHTS, "got {} rows", rows.len());
    assert!(
        rows.windows(2).all(|w| w[0].cell_flags[0] <= w[1].cell_flags[0]),
        "records must be sorted by cell_flags.x"
    );

    // Overflow beyond 4096 records: 1200 lights x ~5 cells = ~6000 > 4096.
    let lights_overflow: Vec<DynamicLightInput> = (0..1200u32)
        .map(|k| DynamicLightInput {
            cell: room.at(k % 20, 0),
            pos: [0.5, 0.5, 0.9],
            color: [1.0, 1.0, 1.0],
            intensity: 200.0,
            radius: 2.2,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        })
        .collect();
    let (rows_ov, dropped_ov) = pack_dynamic_lights_summary(Some(&world), Some(room.at(0, 0)), &lights_overflow);
    assert!(rows_ov.len() <= MAX_GPU_DYN_LIGHTS);
    assert!(dropped_ov > 0, "expected overflow drops > 0");
    assert!(rows_ov.windows(2).all(|w| w[0].cell_flags[0] <= w[1].cell_flags[0]));
}

#[test]
fn spot_light_in_cell_0_lights_cell_5_through_rotated_and_mirrored_portals_gpu() {
    let Some(ctx) = physical_context_or_skip("r33a_spot_five_hops_gpu") else { return };
    let world = six_cell_portal_corridor();
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    // Camera inside cell 5 looking North (+Y, yaw = PI/2) at cell 5's far wall (5 portal hops from cell 0).
    let camera =
        Camera { cell: 5, pos: [0.5, 0.35, EYE], yaw: std::f32::consts::FRAC_PI_2, pitch: 0.0, ..Camera::default() };

    let render_with = |shading: ShadingModel, lights: &[DynamicLightInput]| -> (f32, usize) {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
        let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
            world: Some(&world),
            camera,
            dynamic_lights: lights,
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        (mean_luminance(&lin), r.dropped_dynamic_lights())
    };

    // Physical Candela spotlight in cell 0 pointing East (+X), auto-derived reach (radius = 0.0).
    let spot_forward = DynamicLightInput {
        cell: 0,
        pos: [0.5, 0.5, 0.9],
        color: [1.0, 0.95, 0.9],
        intensity: 20_000.0,
        radius: 0.0,
        spot_dir: [1.0, 0.0, 0.0],
        spot_cos: 0.85,
        units: LightUnits::Candela,
        ..DynamicLightInput::default()
    };
    let spot_backward = DynamicLightInput { spot_dir: [-1.0, 0.0, 0.0], ..spot_forward };

    let (lum_off, _) = render_with(ShadingModel::Physical, &[]);
    let (lum_fwd, dropped_fwd) = render_with(ShadingModel::Physical, &[spot_forward]);
    let (lum_back, _) = render_with(ShadingModel::Physical, &[spot_backward]);
    assert_eq!(dropped_fwd, 0);
    assert!(
        lum_fwd > lum_off * 10.0 + 0.01,
        "physical spotlight 5 hops away must illuminate cell 5: fwd={lum_fwd:.5}, off={lum_off:.5}"
    );
    assert!(
        lum_back < lum_fwd * 0.05 + 1e-4,
        "reversed spotlight must not light cell 5: back={lum_back:.5}, fwd={lum_fwd:.5}"
    );

    // Also verify stylised mode with explicit radius = 8.0 (> old 3-hop clamp!).
    let styl_spot = DynamicLightInput {
        cell: 0,
        pos: [0.5, 0.5, 0.9],
        color: [1.0, 0.95, 0.9],
        intensity: 12.0,
        radius: 8.0,
        spot_dir: [1.0, 0.0, 0.0],
        spot_cos: 0.85,
        units: LightUnits::Stylised,
        ..DynamicLightInput::default()
    };
    let (styl_off, _) = render_with(ShadingModel::Stylised, &[]);
    let (styl_on, _) = render_with(ShadingModel::Stylised, &[styl_spot]);
    assert!(
        styl_on > styl_off * 2.0 + 0.01,
        "stylised spotlight 5 hops away must illuminate cell 5: on={styl_on:.5}, off={styl_off:.5}"
    );
}

#[test]
fn over_256_records_render_and_overflow_reports_dropped_count_gpu() {
    let Some(ctx) = physical_context_or_skip("r33a_over_256_and_dropped_gpu") else { return };
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(40, 1, 0.0, CEIL, mat::WHITE_TILE, mat::WHITE_TILE, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        name: "r33a_many_lights".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    // Place 100 dim filler lights across cells 0..38 (producing > 300 sorted records before cell 39)
    // and one bright target light inside cell 39 (whose records sit past index 256!).
    let mut lights: Vec<DynamicLightInput> = (0..100u32)
        .map(|k| DynamicLightInput {
            cell: room.at(k % 35, 0),
            pos: [0.5, 0.5, 0.9],
            color: [0.1, 0.1, 0.1],
            intensity: 10.0,
            radius: 2.2,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        })
        .collect();
    let target_cell = room.at(39, 0);
    lights.push(DynamicLightInput {
        cell: target_cell,
        pos: [0.5, 0.5, 0.9],
        color: [1.0, 1.0, 1.0],
        intensity: 8000.0,
        radius: 1.5,
        units: LightUnits::Candela,
        ..DynamicLightInput::default()
    });

    let (rows, dropped_cpu) = pack_dynamic_lights_summary(Some(&world), Some(target_cell), &lights);
    assert_eq!(dropped_cpu, 0);
    let target_first = rows.iter().position(|r| r.cell_flags[0] == target_cell).expect("target cell image present");
    assert!(target_first > 256, "target cell record must sit past index 256, got {target_first}");

    let camera = Camera { cell: target_cell, pos: [0.3, 0.5, EYE], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
    let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
        world: Some(&world),
        camera,
        dynamic_lights: &lights,
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.dropped_dynamic_lights(), 0);
    let lum_on = mean_luminance(&read_resolved_linear(&ctx, &r));
    assert!(lum_on > 0.05, "light past index 256 must illuminate cell 39, got lum={lum_on:.5}");

    // Now overflow the 4096 table and verify Renderer::dropped_dynamic_lights() reports > 0.
    let overflow_lights: Vec<DynamicLightInput> = (0..1200u32)
        .map(|k| DynamicLightInput {
            cell: room.at(k % 40, 0),
            pos: [0.5, 0.5, 0.9],
            color: [1.0, 1.0, 1.0],
            intensity: 100.0,
            radius: 2.2,
            units: LightUnits::Candela,
            ..DynamicLightInput::default()
        })
        .collect();
    let _ = render_frames(&ctx, &mut r, 1, |_| FrameScene {
        world: Some(&world),
        camera,
        dynamic_lights: &overflow_lights,
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    });
    assert!(r.dropped_dynamic_lights() > 0, "expected dropped_dynamic_lights() > 0 on >4096 records");
}
