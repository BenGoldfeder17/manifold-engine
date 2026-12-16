//! Walk-cost tuning, cap partition invariants, shader validation, and cut-short proofs (R78).
//!
//! Covers:
//! 1. Cap partition & loop-bound invariants (`PHYS_LOOP_BOUND`, `sun_cap` bounds, Naga validation
//!    under baseline `Capabilities::empty()`).
//! 2. Walk-cost cut-short (`<= 0.1%`, target `0.000%`) across all six physical fixtures at High
//!    and Ultra.
//! 3. Low 10° sun under a 15-cell open-sky lid with meshes (L2 stress scene) at High and Ultra.
//! 4. Dense 20-tree alpha-cut card foliage courtyard built with `WorldBuilder` and
//!    `manifold_assets::realism_kit::trees` (real alpha-cut card shadows, no proxies) at High
//!    and Ultra.

use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::realism_kit::trees::{TreeParams, grow_tree, tree_scene};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder, load_gltf_bytes_with_options,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{ALL_FIXTURES, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    DebugView, FrameScene, PHYSICAL_LIGHT_LOOP_BOUND, QualityPreset, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, WalkCostReport, light_shader_source_for, light_shader_source_with, probe_shader_source,
};
use std::f32::consts::FRAC_PI_2;

fn parse_wgsl_u32(src: &str, name: &str) -> u32 {
    let prefix = format!("const {name}: u32 = ");
    let line = src
        .lines()
        .find(|l| l.trim_start().starts_with(&prefix))
        .unwrap_or_else(|| panic!("missing `{prefix}` in light shader"));
    let rest = line.trim_start().strip_prefix(&prefix).unwrap();
    let num = rest.split('u').next().unwrap().trim();
    num.parse::<u32>().unwrap_or_else(|e| panic!("bad u32 `{num}` for {name}: {e}"))
}

fn parse_wgsl_i32(src: &str, name: &str) -> i32 {
    let prefix = format!("const {name}: i32 = ");
    let line = src
        .lines()
        .find(|l| l.trim_start().starts_with(&prefix))
        .unwrap_or_else(|| panic!("missing `{prefix}` in light shader"));
    let rest = line.trim_start().strip_prefix(&prefix).unwrap();
    let num = rest.split(';').next().unwrap().trim();
    num.parse::<i32>().unwrap_or_else(|e| panic!("bad i32 `{num}` for {name}: {e}"))
}

fn print_report(label: &str, rep: &WalkCostReport) {
    eprintln!(
        "R78 {label}: light={:.2} (max {}) gbuf={:.2} (max {}) any_cut={:.4}% exh={:.4}% | jobs=[0:{:.2} 1:{:.2} 4:{:.2} 5:{:.2} 6:{:.2} 7:{:.2} 8:{:.2} 9:{:.2}] | cuts=[0:{:.3}% 1:{:.3}% 4:{:.3}% 5:{:.3}% 6:{:.3}% 7:{:.3}% 8:{:.3}% 9:{:.3}%]",
        rep.light_iterations,
        rep.max_light_iterations,
        rep.gbuffer_iterations,
        rep.max_gbuffer_iterations,
        rep.any_cut_short * 100.0,
        rep.light_exhausted * 100.0,
        rep.job_iterations[0],
        rep.job_iterations[1],
        rep.job_iterations[4],
        rep.job_iterations[5],
        rep.job_iterations[6],
        rep.job_iterations[7],
        rep.job_iterations[8],
        rep.job_iterations[9],
        rep.jobs_cut_short[0] * 100.0,
        rep.jobs_cut_short[1] * 100.0,
        rep.jobs_cut_short[4] * 100.0,
        rep.jobs_cut_short[5] * 100.0,
        rep.jobs_cut_short[6] * 100.0,
        rep.jobs_cut_short[7] * 100.0,
        rep.jobs_cut_short[8] * 100.0,
        rep.jobs_cut_short[9] * 100.0,
    );
}

#[test]
fn cap_invariants_sun_cap_bounds_and_shader_validation() {
    let validate = |name: &str, src: &str| {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    };

    let phys_light = light_shader_source_for(ShadingModel::Physical);
    let phys_wc = light_shader_source_with(ShadingModel::Physical, true);
    let probe = probe_shader_source();
    validate("light:physical", &phys_light);
    validate("light:physical:walk_cost", &phys_wc);
    validate("probe", &probe);

    let cap_sun = parse_wgsl_u32(&phys_light, "CAP_SUN");
    let cap_light = parse_wgsl_u32(&phys_light, "CAP_LIGHT");
    let cap_refl = parse_wgsl_u32(&phys_light, "CAP_REFL");
    let cap_slot_b = parse_wgsl_u32(&phys_light, "CAP_SLOT_B");
    let cap_slot_sun = parse_wgsl_u32(&phys_light, "CAP_SLOT_SUN");
    let sun_cap_bvh = parse_wgsl_u32(&phys_light, "SUN_CAP_BVH");
    let bound = parse_wgsl_i32(&phys_light, "PHYS_LOOP_BOUND");

    let sum = cap_sun + 2 * cap_light + cap_refl + cap_slot_b + 2 * cap_slot_sun;
    assert_eq!(bound as u32, sum, "PHYS_LOOP_BOUND ({bound}) != cap partition sum ({sum})");
    assert_eq!(bound as u32, PHYSICAL_LIGHT_LOOP_BOUND, "PHYS_LOOP_BOUND != PHYSICAL_LIGHT_LOOP_BOUND");

    // Sanity bounds on individual job caps and `sun_cap` base BVH allowance.
    assert!((256..=512).contains(&cap_sun), "CAP_SUN out of sane range: {cap_sun}");
    assert!((32..=128).contains(&cap_light), "CAP_LIGHT out of sane range: {cap_light}");
    assert!((64..=256).contains(&cap_refl), "CAP_REFL out of sane range: {cap_refl}");
    assert!((64..=192).contains(&cap_slot_b), "CAP_SLOT_B out of sane range: {cap_slot_b}");
    assert!((128..=256).contains(&cap_slot_sun), "CAP_SLOT_SUN out of sane range: {cap_slot_sun}");
    assert!((48..=cap_sun).contains(&sun_cap_bvh), "SUN_CAP_BVH out of sane range: {sun_cap_bvh}");

    // CPU check of `sun_cap` formula across grazing 10° / 15-cell lid, dense foliage 25° / 7-cell
    // lid with meshes, and steep 60° mesh-free sky: always bounded in [17, CAP_SUN].
    let reach = 96.0_f32;
    let eval_sun_cap = |h: f32, elev_deg: f32, azim_deg: f32, has_meshes: bool| -> u32 {
        let elev = elev_deg.to_radians();
        let az = azim_deg.to_radians();
        let dz = elev.sin();
        let dx = elev.cos() * az.cos();
        let dy = elev.cos() * az.sin();
        let run = (h / dz.max(1.0e-3)).min(reach);
        let crossed = (run * (dx.abs() + dy.abs())).ceil() as u32 + 1;
        let bvh_base = if has_meshes { sun_cap_bvh } else { 16 };
        let per_cell = if has_meshes { 4 } else { 1 };
        cap_sun.min(bvh_base + per_cell * crossed)
    };
    let low_sun_mesh_cap = eval_sun_cap(15.0, 10.0, 45.0, true);
    assert!(
        (192..=cap_sun).contains(&low_sun_mesh_cap),
        "10° diagonal sun under 15-cell lid with meshes cap {low_sun_mesh_cap} out of [192, {cap_sun}]"
    );
    let low_sun_nomesh_cap = eval_sun_cap(15.0, 10.0, 45.0, false);
    assert!(
        (120..=cap_sun).contains(&low_sun_nomesh_cap),
        "10° diagonal sun under 15-cell lid mesh-free cap {low_sun_nomesh_cap} out of [120, {cap_sun}]"
    );
    let foliage_cap = eval_sun_cap(7.0, 25.0, 32.0, true);
    assert!(
        ((sun_cap_bvh + 40)..=cap_sun).contains(&foliage_cap),
        "25° foliage sun cap {foliage_cap} out of [{}, {cap_sun}]",
        sun_cap_bvh + 40
    );
    let steep_sun_cap = eval_sun_cap(6.0, 60.0, 0.0, false);
    assert!((17..=cap_sun).contains(&steep_sun_cap), "60° mesh-free sun cap {steep_sun_cap} out of [17, {cap_sun}]");
    assert!(
        phys_light.contains("return select(2.0, 6.0, quality >= 3u);"),
        "expected default near_field_reach (2.0 High / 6.0 Ultra)"
    );
    eprintln!(
        "R78 caps: SUN={cap_sun} LIGHT={cap_light} REFL={cap_refl} SLOT_B={cap_slot_b} SLOT_SUN={cap_slot_sun} BVH={sun_cap_bvh} BOUND={bound}"
    );
}

#[test]
fn fixtures_walk_cost_under_cut_short_budget() {
    let Some(ctx) = physical_context_or_skip("fixtures_walk_cost_under_cut_short_budget") else {
        return;
    };
    for quality in [RayQuality::High, RayQuality::Ultra] {
        for id in ALL_FIXTURES {
            let fx = fixture(id);
            let cfg = RenderConfig {
                quality,
                output_size: (320, 180),
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                debug_view: DebugView::WalkCost,
                shading: ShadingModel::Physical,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r, &fx);
            let _ = render_fixture_with(&ctx, &mut r, &fx, 1);
            let rep = r.read_walk_cost(&ctx.device, &ctx.queue);
            print_report(&format!("fixture:{}:{quality:?}", id.name()), &rep);
            assert!(
                rep.any_cut_short <= 0.001,
                "fixture {} ({quality:?}) cut-short {:.4}% > 0.1%",
                id.name(),
                rep.any_cut_short * 100.0
            );
            assert_eq!(
                rep.light_exhausted,
                0.0,
                "fixture {} ({quality:?}) had exhausted light loops: {:.4}%",
                id.name(),
                rep.light_exhausted * 100.0
            );
        }
    }
}

#[test]
fn low_sun_15_cell_lid_with_meshes_under_cut_short_budget() {
    let Some(ctx) = physical_context_or_skip("low_sun_15_cell_lid_with_meshes_under_cut_short_budget") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // 100 x 8 open-sky courtyard, lid at z = 15, matching the L2 low-sun stress case.
    let p = b.euclidean_room(100, 8, 0.0, 15.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    // Partial occluder wall at x = 65 across y = 0..4 to create both lit and shadowed ground.
    for y in 0..4 {
        b.set_kind(p.at(64, y), 0, EdgeKind::Wall);
    }
    let elev = 10.0f32.to_radians();
    let az = 20.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r78_low_sun_l2".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    // Scatter 12 prop meshes across the foreground & mid-yard so BVH traversal is active along sun rays.
    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.24, -0.24, 0.0], [0.24, 0.24, 0.72], [0.65, 0.42, 0.30, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full(
        "r78_crate",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.72,
    );
    reg.add_mesh(asset, false).expect("add crate");
    let mut placements = Vec::new();
    for i in 0..12u32 {
        let cx = 6 + i * 5;
        let cy = 1 + (i * 3) % 6;
        placements.push(MeshPlacement {
            mesh_id: "r78_crate",
            pose: Pose::new(p.at(cx, cy), 0.5, 0.5, (i as f32) * 0.4),
            ..Default::default()
        });
    }
    let mesh_gpu = reg.build_gpu_frame(&world, &placements);

    let views = [
        (
            "overhead",
            Camera { cell: p.at(5, 4), pos: [0.5, 0.05, 4.0], yaw: 0.0, pitch: -FRAC_PI_2, ..Camera::default() },
        ),
        ("horizon", Camera { cell: p.at(2, 4), pos: [0.5, 0.5, 0.85], yaw: 0.0, pitch: -0.15, ..Camera::default() }),
    ];

    for quality in [RayQuality::High, RayQuality::Ultra] {
        let cfg = RenderConfig {
            quality,
            output_size: (320, 180),
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            debug_view: DebugView::WalkCost,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        for (vname, cam) in views {
            let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&mesh_gpu),
                sky,
                fog_density: 0.0,
                post: manual_exposure(14.0),
                reset_history: reset,
                ..FrameScene::default()
            });
            let rep = r.read_walk_cost(&ctx.device, &ctx.queue);
            print_report(&format!("l2_low_sun:{vname}:{quality:?}"), &rep);
            assert!(
                rep.any_cut_short <= 0.001,
                "L2 low-sun {vname} ({quality:?}) cut-short {:.4}% > 0.1%",
                rep.any_cut_short * 100.0
            );
            assert_eq!(
                rep.light_exhausted,
                0.0,
                "L2 low-sun {vname} ({quality:?}) exhausted {:.4}%",
                rep.light_exhausted * 100.0
            );
        }
    }
}

#[test]
fn dense_20_tree_foliage_courtyard_under_cut_short_budget() {
    let Some(ctx) = physical_context_or_skip("dense_20_tree_foliage_courtyard_under_cut_short_budget") else {
        return;
    };

    // Build two real alpha-cut card trees from `realism_kit::trees`:
    // 1. Standard `KitProfile::Quick` kit tree generated via `generate_into`.
    // 2. Dense crown variant (higher branch/card count) with 256px alpha-cut leaf atlas so BVH
    //    traversal under overlapping multi-tree canopies stresses sun/reflection/GI caps realistically.
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 7, profile: KitProfile::Quick, groups: vec![KitGroup::Trees] };
    let _manifest = generate_into(&opts, &mut sink).expect("generate realism kit trees");

    let dense_params = TreeParams {
        name: "kit_tree_dense".into(),
        seed: 78_001,
        height_m: 9.5,
        trunk_radius_m: 0.18,
        children: [5, 4, 2],
        card_spacing_m: 0.25,
        radial_segments: [8, 5, 4, 3],
        leaf_atlas_px: 256,
        bark_px: 128,
    };
    let dense_tree = grow_tree(&dense_params);
    let dense_glb = write_glb(&tree_scene(&dense_tree).expect("dense tree scene")).expect("dense glb");
    eprintln!(
        "R78 foliage tree: dense branches={} cards={} glb={} KiB",
        dense_tree.branches.len(),
        dense_tree.cards.len(),
        dense_glb.len() / 1024
    );

    let import_opts = MeshImportOptions::real_scale().keep_origin();
    let mut reg = AssetRegistry::empty();
    let quick0 = sink.files.get("meshes/kit_tree_00.glb").expect("kit_tree_00.glb");
    let asset_quick = load_gltf_bytes_with_options("kit_tree_00", quick0, &import_opts).expect("load kit_tree_00");
    let asset_dense =
        load_gltf_bytes_with_options("kit_tree_dense", &dense_glb, &import_opts).expect("load kit_tree_dense");
    eprintln!(
        "R78 foliage imported: quick_tris={} dense_tris={}",
        asset_quick.parts.iter().map(|p| p.tris.len()).sum::<usize>(),
        asset_dense.parts.iter().map(|p| p.tris.len()).sum::<usize>()
    );
    reg.add_mesh(asset_quick, false).expect("add kit_tree_00");
    reg.add_mesh(asset_dense, false).expect("add kit_tree_dense");

    // 18 x 16 open-sky courtyard, lid at 7 cells (14 m, above 9.5 m trees), 25° grazing sun
    // shining obliquely through the 5 x 4 grove of 20 alpha-cut card trees (real card shadows).
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(18, 16, 0.0, 7.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.open_boundary(&p);
    let elev = 25.0f32.to_radians();
    let az = 32.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()],
        sun_color: [1.0, 0.96, 0.90],
        sun_illuminance_lux: 90_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r78_foliage_20_trees".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    // 20 trees arranged in a dense 5 x 4 grove (2-cell spacing so crowns overlap heavily!).
    let mut placements = Vec::with_capacity(20);
    for gy in 0..4u32 {
        for gx in 0..5u32 {
            let k = gy * 5 + gx;
            let cx = 4 + gx * 2;
            let cy = 4 + gy * 2;
            let mesh_id = if k % 2 == 0 { "kit_tree_dense" } else { "kit_tree_00" };
            placements.push(MeshPlacement {
                mesh_id,
                pose: Pose::new(
                    p.at(cx, cy),
                    0.3 + 0.4 * ((k as f32 * 0.37).fract()),
                    0.3 + 0.4 * ((k as f32 * 0.61).fract()),
                    (k as f32) * 1.1,
                ),
                casts_shadow: true,
                ..Default::default()
            });
        }
    }
    let mesh_gpu = reg.build_gpu_frame(&world, &placements);
    eprintln!("R78 foliage grove: 20 trees -> {} unfolded GPU instances", mesh_gpu.instances.len());

    // Camera inside/edge of the grove looking right across the dense canopy and its cast shadows.
    let views = [
        (
            "edge_across",
            Camera { cell: p.at(1, 7), pos: [0.5, 0.5, 0.95], yaw: 0.05, pitch: -0.05, ..Camera::default() },
        ),
        (
            "under_canopy",
            Camera { cell: p.at(6, 6), pos: [0.5, 0.5, 0.85], yaw: 0.35, pitch: 0.15, ..Camera::default() },
        ),
    ];

    let mut worst_cut = 0.0_f64;
    let mut worst_label = String::new();
    let mut worst_exh = 0.0_f64;
    for quality in [RayQuality::High, RayQuality::Ultra] {
        let cfg = RenderConfig {
            quality,
            output_size: (320, 180),
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            debug_view: DebugView::WalkCost,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        for (vname, cam) in views {
            let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&mesh_gpu),
                sky,
                fog_density: 0.0,
                post: manual_exposure(14.0),
                reset_history: reset,
                ..FrameScene::default()
            });
            let rep = r.read_walk_cost(&ctx.device, &ctx.queue);
            let label = format!("foliage20:{vname}:{quality:?}");
            print_report(&label, &rep);
            if rep.any_cut_short > worst_cut {
                worst_cut = rep.any_cut_short;
                worst_label = label;
            }
            worst_exh = worst_exh.max(rep.light_exhausted);
        }
    }
    assert!(worst_cut <= 0.001, "20-tree foliage worst cut-short {worst_label}: {:.4}% > 0.1%", worst_cut * 100.0);
    assert_eq!(worst_exh, 0.0, "20-tree foliage had exhausted light loops: {:.4}%", worst_exh * 100.0);
}
