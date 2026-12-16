//! Walk-cost counters, heat map, shader variants, and readback tests (R1c).
//!
//! Set `MANIFOLD_R1C_OUT=<dir>` to also save walk-cost heat-map PNGs for visual inspection.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, AtlasImage, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, LOOK_SIZE, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{
    gpu_context_or_skip, physical_context_or_skip, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBUFFER_LOOP_BOUND, PHYSICAL_GBUFFER_LOOP_BOUND, PHYSICAL_LIGHT_LOOP_BOUND, QualityPreset,
    RayQuality, RenderConfig, STYLISED_LIGHT_LOOP_BOUND, ShadingModel, UpscaleMode, WALK_COST_JOBS, WalkCostPixel,
    WalkCostPixels, WalkCostReport, decode_walk_cost_pixel, gbuffer_shader_source_for, gbuffer_shader_source_with,
    light_shader_source_for, light_shader_source_with, probe_shader_source, resolve_shader_source_for,
};
use serde::Deserialize;

fn f16_bits_for_int(n: u32) -> [u8; 2] {
    assert!(n <= 2048, "exact integer f16 range is 0..=2048, got {n}");
    if n == 0 {
        return 0u16.to_le_bytes();
    }
    let e = 31 - n.leading_zeros();
    let exp = (e + 15) as u16;
    let man = if e <= 10 { ((n - (1u32 << e)) << (10 - e)) as u16 } else { 0u16 };
    ((exp << 10) | man).to_le_bytes()
}

fn pack_rgba16f_ints(vals: [u32; 4]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (i, v) in vals.into_iter().enumerate() {
        let b = f16_bits_for_int(v);
        out[i * 2] = b[0];
        out[i * 2 + 1] = b[1];
    }
    out
}

fn save_if_requested(name: &str, rgba: &[u8], width: u32, height: u32) {
    let Some(dir) = std::env::var_os("MANIFOLD_R1C_OUT") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("create MANIFOLD_R1C_OUT dir");
    let img = AtlasImage { width, height, rgba: rgba.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().expect("encode png")).expect("write png");
}

#[test]
fn walk_cost_texels_decode() {
    let norm_mot = pack_rgba16f_ints([0, 0, 200, 50]);
    let diff = pack_rgba16f_ints([1, 2, 3, 4]);
    let spec = pack_rgba16f_ints([5, 6, 7, 8]);
    let aux = pack_rgba16f_ints([9, 10, 0, 0]);
    let cut: u16 = (1 << 0) | (1 << 2) | (1 << 9);
    let total: u32 = 300;
    let albedo = [
        (cut & 0xFF) as u8,
        (((cut >> 8) & 3) as u8) | 4u8, // exhausted bit
        (total & 0xFF) as u8,
        ((total >> 8) & 0xFF) as u8,
    ];

    let styl = decode_walk_cost_pixel(norm_mot, diff, spec, albedo, None);
    assert_eq!(styl.gbuffer_iterations, 200);
    assert_eq!(styl.gbuffer_mesh_iterations, 50);
    assert_eq!(styl.light_iterations, 300);
    assert_eq!(styl.job_iterations, [1, 2, 3, 4, 5, 6, 7, 8, 0, 0]);
    assert_eq!(styl.cut_short, cut);
    assert!(styl.light_exhausted);
    assert!(styl.job_cut_short(0));
    assert!(!styl.job_cut_short(1));
    assert!(styl.job_cut_short(2));
    assert!(styl.job_cut_short(9));
    assert!(!styl.gbuffer_exhausted());

    let phys = decode_walk_cost_pixel(norm_mot, diff, spec, albedo, Some(aux));
    assert_eq!(phys.job_iterations, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

    let mut exh = phys;
    exh.gbuffer_iterations = GBUFFER_LOOP_BOUND;
    assert!(exh.gbuffer_exhausted());

    // Report aggregation over a 2x1 frame, empty rectangle, and pixel-weighted mean_of.
    let p0 = WalkCostPixel {
        gbuffer_iterations: 10,
        gbuffer_mesh_iterations: 2,
        light_iterations: 40,
        job_iterations: [10, 0, 0, 0, 20, 0, 0, 0, 0, 0],
        cut_short: 0,
        light_exhausted: false,
    };
    let p1 = WalkCostPixel {
        gbuffer_iterations: GBUFFER_LOOP_BOUND,
        gbuffer_mesh_iterations: 100,
        light_iterations: 420,
        job_iterations: [0, 0, 0, 0, 0, 400, 0, 0, 0, 0],
        cut_short: 1 << 5,
        light_exhausted: true,
    };
    let frame = WalkCostPixels { width: 2, height: 1, shading: ShadingModel::Stylised, pixels: vec![p0, p1] };
    assert_eq!(frame.at(0, 0), &p0);
    assert_eq!(frame.at(1, 0), &p1);
    let rep = frame.report();
    assert_eq!(rep.pixels, 2);
    assert_eq!(rep.shading, ShadingModel::Stylised);
    assert!((rep.gbuffer_iterations - 197.0).abs() < 1e-12);
    assert!((rep.gbuffer_mesh_iterations - 51.0).abs() < 1e-12);
    assert!((rep.gbuffer_exhausted - 0.5).abs() < 1e-12);
    assert!((rep.light_iterations - 230.0).abs() < 1e-12);
    assert!((rep.job_iterations[0] - 5.0).abs() < 1e-12);
    assert!((rep.job_iterations[4] - 10.0).abs() < 1e-12);
    assert!((rep.job_iterations[5] - 200.0).abs() < 1e-12);
    assert!((rep.jobs_cut_short[5] - 0.5).abs() < 1e-12);
    assert!((rep.any_cut_short - 0.5).abs() < 1e-12);
    assert!((rep.light_exhausted - 0.5).abs() < 1e-12);
    assert_eq!(rep.max_gbuffer_iterations, GBUFFER_LOOP_BOUND);
    assert_eq!(rep.max_light_iterations, 420);

    let sub = frame.report_in(0, 0, 1, 1);
    assert_eq!(sub.pixels, 1);
    assert!((sub.gbuffer_iterations - 10.0).abs() < 1e-12);
    assert!((sub.any_cut_short - 0.0).abs() < 1e-12);

    let empty = frame.report_in(5, 0, 2, 2);
    assert_eq!(empty.pixels, 0);
    assert_eq!(empty.gbuffer_iterations, 0.0);
    assert_eq!(empty.light_iterations, 0.0);
    assert!(!empty.gbuffer_iterations.is_nan());
    assert!(!empty.any_cut_short.is_nan());

    // Pixel-weighted mean: weight 1 (sub, gbuf=10, max=10) + weight 2 (rep, gbuf=197, max=384) -> 404/3.
    let combined = WalkCostReport::mean_of(&[sub, rep]);
    assert_eq!(combined.pixels, 3);
    assert!((combined.gbuffer_iterations - (10.0 + 2.0 * 197.0) / 3.0).abs() < 1e-9);
    assert_eq!(combined.max_gbuffer_iterations, GBUFFER_LOOP_BOUND);
    assert_eq!(combined.max_light_iterations, 420);
}

#[test]
fn walk_cost_modules_validate() {
    let validate = |name: &str, src: &str| {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    };

    for m in [ShadingModel::Stylised, ShadingModel::Physical] {
        let tag = m.name();
        assert_eq!(gbuffer_shader_source_with(m, false), gbuffer_shader_source_for(m));
        assert_eq!(light_shader_source_with(m, false), light_shader_source_for(m));

        for walk_cost in [false, true] {
            let expected_second =
                if walk_cost { "const WALK_COST: bool = true;" } else { "const WALK_COST: bool = false;" };
            let gbuf = gbuffer_shader_source_with(m, walk_cost);
            let light = light_shader_source_with(m, walk_cost);
            validate(&format!("gbuffer:{tag}:walk_cost={walk_cost}"), &gbuf);
            validate(&format!("light:{tag}:walk_cost={walk_cost}"), &light);

            let gbuf_second = gbuf.lines().filter(|l| !l.trim().is_empty()).nth(1).expect("second line");
            let light_second = light.lines().filter(|l| !l.trim().is_empty()).nth(1).expect("second line");
            assert_eq!(gbuf_second, expected_second);
            assert_eq!(light_second, expected_second);
        }

        let res = resolve_shader_source_for(m);
        validate(&format!("resolve:{tag}"), &res);
        assert!(!res.contains("WALK_COST"), "resolve:{tag} must not reference WALK_COST");
    }

    let probe = probe_shader_source();
    validate("probe", &probe);
    assert!(!probe.contains("WALK_COST"), "probe must not reference WALK_COST");

    let gbuf = gbuffer_shader_source_for(ShadingModel::Stylised);
    assert!(
        gbuf.contains(&format!("select({GBUFFER_LOOP_BOUND}, GBUFFER_PHYS_LOOP_BOUND, PHYSICAL)")),
        "gbuffer loop bound mismatch against GBUFFER_LOOP_BOUND"
    );
    let gbuf_phys = gbuffer_shader_source_for(ShadingModel::Physical);
    assert!(
        gbuf_phys.contains(&format!("const GBUFFER_PHYS_LOOP_BOUND: i32 = {PHYSICAL_GBUFFER_LOOP_BOUND};")),
        "physical gbuffer loop bound mismatch against PHYSICAL_GBUFFER_LOOP_BOUND"
    );
    let light = light_shader_source_for(ShadingModel::Stylised);
    assert!(
        light.contains(&format!("select({STYLISED_LIGHT_LOOP_BOUND}, PHYS_LOOP_BOUND, PHYSICAL)")),
        "light loop header mismatch against STYLISED_LIGHT_LOOP_BOUND"
    );
}

#[test]
fn debug_view_names() {
    assert_eq!(DebugView::from_name("walk_cost"), Some(DebugView::WalkCost));
    assert_eq!(DebugView::from_name("walkcost"), Some(DebugView::WalkCost));
    assert_eq!(DebugView::from_name("cost"), Some(DebugView::WalkCost));
    assert_eq!(DebugView::WalkCost.as_u32(), 10);
    let de = DebugView::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new("walk_cost"))
        .expect("deserialize walk_cost");
    assert_eq!(de, DebugView::WalkCost);
}

#[test]
fn jobs_follow_the_quality() {
    let Some(ctx) = gpu_context_or_skip("jobs_follow_the_quality") else {
        return;
    };
    let f = fixture(FixtureId::RoomLights);
    let base_cfg = RenderConfig {
        output_size: (160, 90),
        upscale_mode: UpscaleMode::Bilinear,
        debug_view: DebugView::WalkCost,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut renderer = renderer_for(&ctx, base_cfg);
    upload_fixture(&ctx, &mut renderer, &f);

    for quality in [RayQuality::Off, RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
        renderer.config.quality = quality;
        let _ = render_fixture_with(&ctx, &mut renderer, &f, 1);
        let px = renderer.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost pixels");
        let rep = px.report();

        for p in &px.pixels {
            let sum_jobs: u32 = p.job_iterations.iter().sum();
            assert!(
                p.light_iterations >= sum_jobs,
                "{quality:?}: light_iterations {} < sum(job_iterations) {sum_jobs}",
                p.light_iterations
            );
            assert_eq!(&p.job_iterations[7..], &[0, 0, 0], "stylised jobs 7..9 must be 0");
        }

        match quality {
            RayQuality::Off => {
                assert!(px.pixels.iter().all(|p| p.light_iterations == 0 && p.job_iterations == [0; WALK_COST_JOBS]));
                assert!(rep.gbuffer_iterations >= 1.0, "Off mean gbuffer_iterations {}", rep.gbuffer_iterations);
            }
            RayQuality::Low => {
                let lum_mean: f64 = rep.job_iterations[0..4].iter().sum();
                assert!(lum_mean > 0.0, "Low luminaire mean should be > 0, got {lum_mean}");
                assert!(
                    px.pixels
                        .iter()
                        .all(|p| p.job_iterations[4] == 0 && p.job_iterations[5] == 0 && p.job_iterations[6] == 0)
                );
            }
            RayQuality::High => {
                assert!(rep.job_iterations[5] > 0.0, "High reflection mean should be > 0");
                assert!(px.pixels.iter().all(|p| p.job_iterations[6] == 0));
            }
            RayQuality::Ultra => {
                assert!(rep.job_iterations[6] > 0.0, "Ultra GI mean should be > 0");
            }
        }
    }
}

#[test]
fn sky_and_misses_do_no_light_work() {
    let run_model = |shading: ShadingModel| {
        let ctx = match shading {
            ShadingModel::Stylised => gpu_context_or_skip("sky_and_misses_do_no_light_work"),
            ShadingModel::Physical => physical_context_or_skip("sky_and_misses_do_no_light_work(physical)"),
        };
        let Some(ctx) = ctx else {
            return;
        };
        let f = fixture(FixtureId::CourtyardSun);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: (160, 90),
            upscale_mode: UpscaleMode::Bilinear,
            debug_view: DebugView::WalkCost,
            shading,
            ..RenderConfig::default()
        };
        let mut renderer = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut renderer, &f);
        let _ = render_fixture_with(&ctx, &mut renderer, &f, 1);

        let wc = renderer.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost");
        let gb = renderer.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let rep = wc.report();
        assert!(rep.job_iterations[4] > 0.0, "{shading:?}: job 4 (sun) mean should be > 0");

        let mut sky_count = 0usize;
        for (p, s) in wc.pixels.iter().zip(gb.samples.iter()) {
            if s.surf == 12 {
                sky_count += 1;
            }
            if s.surf == 12 || s.surf == 0 {
                assert_eq!(
                    p.light_iterations, 0,
                    "{shading:?}: surf={} had light_iterations={}",
                    s.surf, p.light_iterations
                );
            }
        }
        let sky_frac = sky_count as f64 / wc.pixels.len() as f64;
        assert!(sky_frac >= 0.05, "{shading:?}: expected >= 5% sky pixels, got {:.2}%", sky_frac * 100.0);
    };

    run_model(ShadingModel::Stylised);
    run_model(ShadingModel::Physical);
}

#[test]
fn crowded_rays_are_cut_short() {
    // 1x24 mirrored-floor corridor with 64 sparse-corner-box instances per cell (1,536 instances total;
    // increased from 32/cell so reflections at pitch -0.3 comfortably exceed the 1% cut-short threshold).
    // Each instance's AABB covers almost the whole cell while its two 0.02-cell corner cubes rarely
    // block rays, forcing every passing primary and reflection ray through many BVH iterations.
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(1, 24, 0.0, 1.5, mat::MIRROR, mat::WALLPAPER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        name: "r1c crowded corridor".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(p.at(0, 0), 0.5, 0.15, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.45, -0.45, 0.0], [-0.43, -0.43, 0.02], [0.7, 0.7, 0.7, 1.0], 0.8, 0.0);
    pb.add_box([0.43, 0.43, 1.38], [0.45, 0.45, 1.40], [0.7, 0.7, 0.7, 1.0], 0.8, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full(
        "crowded_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        1.4,
    );
    reg.add_mesh(asset, false).expect("add crowded mesh");

    let mut placements = Vec::with_capacity(24 * 64);
    for y in 0..24 {
        for _ in 0..64 {
            placements.push(MeshPlacement {
                mesh_id: "crowded_box",
                pose: Pose::new(p.at(0, y), 0.5, 0.5, 0.0),
                ..Default::default()
            });
        }
    }
    let meshes = reg.build_gpu_frame(&world, &placements);
    let camera = Camera {
        cell: p.at(0, 0),
        pos: [0.5, 0.15, 0.85],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.3,
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&meshes),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: PostEffectsState::default(),
        reset_history: true,
        ..FrameScene::default()
    };

    if let Some(ctx) = gpu_context_or_skip("crowded_rays_are_cut_short(stylised)") {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: (160, 90),
            upscale_mode: UpscaleMode::Bilinear,
            debug_view: DebugView::WalkCost,
            shading: ShadingModel::Stylised,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        save_if_requested("crowded_corridor_stylised.png", &rgba, w, h);

        let wc = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost");
        let rep = wc.report();
        assert!(
            rep.light_exhausted > 0.01,
            "stylised light_exhausted {:.4} <= 0.01 (gbuf_exh={:.4}, any_cut={:.4})",
            rep.light_exhausted,
            rep.gbuffer_exhausted,
            rep.any_cut_short
        );
        assert!(rep.any_cut_short > 0.01, "stylised any_cut_short {:.4} <= 0.01", rep.any_cut_short);
        for px in &wc.pixels {
            if px.light_exhausted {
                assert_eq!(px.light_iterations, STYLISED_LIGHT_LOOP_BOUND);
            }
        }
        assert!(
            wc.pixels.iter().any(|px| px.gbuffer_exhausted()),
            "stylised corridor should have at least one gbuffer-exhausted pixel (max={})",
            rep.max_gbuffer_iterations
        );
    }

    if let Some(ctx) = physical_context_or_skip("crowded_rays_are_cut_short(physical)") {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: (160, 90),
            upscale_mode: UpscaleMode::Bilinear,
            debug_view: DebugView::WalkCost,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        save_if_requested("crowded_corridor_physical.png", &rgba, w, h);

        let wc = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost");
        let rep = wc.report();
        assert!(
            rep.jobs_cut_short[5] > 0.01,
            "physical jobs_cut_short[5] {:.4} <= 0.01 (any_cut={:.4})",
            rep.jobs_cut_short[5],
            rep.any_cut_short
        );
        for px in &wc.pixels {
            for &j in &px.job_iterations {
                assert!(
                    j <= PHYSICAL_LIGHT_LOOP_BOUND,
                    "physical job iterations {j} exceeded PHYSICAL_LIGHT_LOOP_BOUND"
                );
            }
        }
    }
}

#[test]
fn heat_map_shows_the_counters() {
    let run_model = |shading: ShadingModel| {
        let ctx = match shading {
            ShadingModel::Stylised => gpu_context_or_skip("heat_map_shows_the_counters"),
            ShadingModel::Physical => physical_context_or_skip("heat_map_shows_the_counters(physical)"),
        };
        let Some(ctx) = ctx else {
            return;
        };
        let f = fixture(FixtureId::Meshes);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: (160, 90),
            upscale_mode: UpscaleMode::Bilinear,
            debug_view: DebugView::WalkCost,
            shading,
            ..RenderConfig::default()
        };
        let mut renderer = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut renderer, &f);
        let frame = render_fixture_with(&ctx, &mut renderer, &f, 1);
        save_if_requested(&format!("meshes_{}.png", shading.name()), &frame.rgba, frame.width, frame.height);

        let wc = renderer.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost");
        let resolved = read_resolved_linear(&ctx, &renderer);
        assert_eq!(resolved.len(), wc.pixels.len());

        for (idx, (p, px)) in wc.pixels.iter().zip(resolved.iter()).enumerate() {
            let exp_r = ((p.light_iterations as f32 / 512.0).clamp(0.0, 1.0)).sqrt();
            let exp_g = ((p.gbuffer_iterations as f32 / 384.0).clamp(0.0, 1.0)).sqrt();
            let exp_b = if p.cut_short != 0 || p.light_exhausted { 1.0 } else { 0.0 };
            assert!(
                (px[0] - exp_r).abs() <= 2e-3,
                "{shading:?} px {idx}: r={} expected {exp_r} (light={})",
                px[0],
                p.light_iterations
            );
            assert!(
                (px[1] - exp_g).abs() <= 2e-3,
                "{shading:?} px {idx}: g={} expected {exp_g} (gbuf={})",
                px[1],
                p.gbuffer_iterations
            );
            assert!(
                (px[2] - exp_b).abs() <= 1e-3,
                "{shading:?} px {idx}: b={} expected {exp_b} (cut={}, exh={})",
                px[2],
                p.cut_short,
                p.light_exhausted
            );
        }

        // When MANIFOLD_R1C_OUT is set, also dump all six fixtures in stylised mode for visual inspection.
        if shading == ShadingModel::Stylised && std::env::var_os("MANIFOLD_R1C_OUT").is_some() {
            for id in ALL_FIXTURES {
                let fx = fixture(id);
                let c = RenderConfig {
                    quality: RayQuality::High,
                    output_size: (320, 180),
                    upscale_mode: UpscaleMode::Bilinear,
                    debug_view: DebugView::WalkCost,
                    shading: ShadingModel::Stylised,
                    ..RenderConfig::default()
                };
                let mut r = renderer_for(&ctx, c);
                upload_fixture(&ctx, &mut r, &fx);
                let out = render_fixture_with(&ctx, &mut r, &fx, 1);
                save_if_requested(&format!("fixture_{}.png", id.name()), &out.rgba, out.width, out.height);
            }
        }
    };

    run_model(ShadingModel::Stylised);
    run_model(ShadingModel::Physical);
}

#[test]
fn walk_cost_is_reproducible() {
    let run_model = |shading: ShadingModel| {
        let ctx = match shading {
            ShadingModel::Stylised => gpu_context_or_skip("walk_cost_is_reproducible"),
            ShadingModel::Physical => physical_context_or_skip("walk_cost_is_reproducible(physical)"),
        };
        let Some(ctx) = ctx else {
            return;
        };
        let f = fixture(FixtureId::Portals);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: (160, 90),
            upscale_mode: UpscaleMode::Bilinear,
            debug_view: DebugView::WalkCost,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let _ = render_fixture_with(&ctx, &mut r, &f, 1);
        let a = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("run 1");
        let _ = render_fixture_with(&ctx, &mut r, &f, 1);
        let b = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("run 2");
        assert_eq!(a, b, "{shading:?}: WalkCostPixels differed between identical runs");
    };

    run_model(ShadingModel::Stylised);
    run_model(ShadingModel::Physical);
}

#[test]
fn normal_frames_are_unaffected() {
    let run_model = |shading: ShadingModel| {
        let ctx = match shading {
            ShadingModel::Stylised => gpu_context_or_skip("normal_frames_are_unaffected"),
            ShadingModel::Physical => physical_context_or_skip("normal_frames_are_unaffected(physical)"),
        };
        let Some(ctx) = ctx else {
            return;
        };
        let f = fixture(FixtureId::Meshes);
        let normal_cfg = RenderConfig {
            quality: RayQuality::High,
            output_size: LOOK_SIZE,
            upscale_mode: UpscaleMode::TsrRcas,
            quality_preset: QualityPreset::Quality,
            debug_view: DebugView::None,
            shading,
            ..RenderConfig::default()
        };
        let mut r_a = renderer_for(&ctx, RenderConfig { debug_view: DebugView::WalkCost, ..normal_cfg });
        upload_fixture(&ctx, &mut r_a, &f);
        let _ = render_fixture_with(&ctx, &mut r_a, &f, 1);
        r_a.config = normal_cfg;
        let out_a = render_fixture_with(&ctx, &mut r_a, &f, 4);

        let mut r_b = renderer_for(&ctx, normal_cfg);
        upload_fixture(&ctx, &mut r_b, &f);
        let out_b = render_fixture_with(&ctx, &mut r_b, &f, 4);

        assert_eq!(out_a.rgba, out_b.rgba, "{shading:?}: RGBA8 differed after a WalkCost frame");
        assert_eq!(out_a.resolved, out_b.resolved, "{shading:?}: resolved HDR differed after a WalkCost frame");
    };

    run_model(ShadingModel::Stylised);
    run_model(ShadingModel::Physical);
}

#[test]
fn nothing_to_read_without_a_walk_cost_frame() {
    let Some(ctx) = gpu_context_or_skip("nothing_to_read_without_a_walk_cost_frame") else {
        return;
    };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        output_size: (128, 72),
        upscale_mode: UpscaleMode::Bilinear,
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);

    assert!(r.read_walk_cost_pixels(&ctx.device, &ctx.queue).is_none());
    assert_eq!(r.read_walk_cost(&ctx.device, &ctx.queue).pixels, 0);

    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    assert!(r.read_walk_cost_pixels(&ctx.device, &ctx.queue).is_none());
    assert_eq!(r.read_walk_cost(&ctx.device, &ctx.queue).pixels, 0);

    r.config.debug_view = DebugView::WalkCost;
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    let rep = r.read_walk_cost(&ctx.device, &ctx.queue);
    assert_eq!(rep.pixels, 128 * 72);
}
