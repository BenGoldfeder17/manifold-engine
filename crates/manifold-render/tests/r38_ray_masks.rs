//! R38: GPU tests for ray masks, shadow proxies, and the shadow cell-geometry early exit.

mod foliage_scene;

use foliage_scene::{card_tree_mesh, open_yard, registry_with, sun_sky};
use manifold_assets::bvh::RayMask;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::builder::Patch;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::march;
use manifold_core::view::Camera;
use manifold_core::view::PostEffectsState;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

fn no_bloom() -> PostEffectsState {
    PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() }
}

fn solid_box(id: &str, half_xy: f32, height: f32, rgba: [f32; 4], emit: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half_xy, -half_xy, 0.0], [half_xy, half_xy, height], rgba, 0.6, emit);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], height)
}

/// Opaque trunk + blocky crown proxy matching the 3-cell-tall card tree footprint.
fn blob_proxy_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.5], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);
    pb.add_box([-0.75, -0.75, 1.15], [0.75, 0.75, 2.95], [0.22, 0.48, 0.20, 1.0], 0.85, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 3.0)
}

fn srgb_luma(rgba: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    0.2126 * (rgba[o] as f32 / 255.0) + 0.7152 * (rgba[o + 1] as f32 / 255.0) + 0.0722 * (rgba[o + 2] as f32 / 255.0)
}

fn glossy_yard(w: u32, h: u32, lid: f32, sky: SkySettings) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(w, h, 0.0, lid, mat::MARBLE_WHITE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta { name: "glossy yard".into(), sky, fog_density: 0.0, ..LevelMeta::default() });
    (world, patch)
}

#[test]
fn shadow_only_proxy_casts_but_is_not_seen() {
    let Some(ctx) = gpu_context_or_skip("shadow_only_proxy_casts_but_is_not_seen") else { return };
    let (world, patch) = open_yard(12, 12, 10.0);
    let reg = registry_with(vec![solid_box("caster", 0.55, 0.8, [0.85, 0.2, 0.2, 1.0], 0.0)]);
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.6],
        yaw: 0.0,
        pitch: -0.22,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);

    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let render_shot = |placements: &[MeshPlacement<'_>]| -> (Vec<u8>, manifold_render::GBufferReadback) {
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let f = reg.build_gpu_frame(&world, placements);
        let img = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&f),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: no_bloom(),
            reset_history: reset,
            ..FrameScene::default()
        });
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        (img, gb)
    };

    let (img_none, _) = render_shot(&[]);
    let (img_all, gb_all) = render_shot(&[MeshPlacement {
        mesh_id: "caster",
        pose,
        z_offset: 1.4,
        ray_mask: RayMask::ALL,
        ..Default::default()
    }]);
    let (img_so, gb_so) = render_shot(&[MeshPlacement {
        mesh_id: "caster",
        pose,
        z_offset: 1.4,
        ray_mask: RayMask::SHADOW_ONLY,
        ..Default::default()
    }]);

    assert!(
        gb_so.samples.iter().all(|s| s.mesh_hit().is_none()),
        "SHADOW_ONLY placement must produce zero G-buffer mesh hits"
    );

    // Floor shadow region: floor pixels (in gb_all) darkened by >15% relative to empty yard.
    let mut sum_all = 0.0_f64;
    let mut sum_so = 0.0_f64;
    let mut sum_none = 0.0_f64;
    let mut count = 0usize;
    let n_pix = (gb_all.width * gb_all.height) as usize;
    for (i, sample) in gb_all.samples.iter().enumerate().take(n_pix) {
        if sample.surf != manifold_render::GBufferSample::SURF_FLOOR {
            continue;
        }
        let ln = srgb_luma(&img_none, i);
        let la = srgb_luma(&img_all, i);
        if ln > 0.08 && (ln - la) / ln > 0.15 {
            sum_none += ln as f64;
            sum_all += la as f64;
            sum_so += srgb_luma(&img_so, i) as f64;
            count += 1;
        }
    }
    assert!(count >= 50, "expected >= 50 floor shadow pixels, found {count}");
    let mean_all = sum_all / count as f64;
    let mean_so = sum_so / count as f64;
    let mean_none = sum_none / count as f64;
    let rel_diff = (mean_so - mean_all).abs() / mean_all.max(1e-4);
    println!(
        "R38 shadow_only: count={count}, mean_none={mean_none:.4}, mean_all={mean_all:.4}, mean_so={mean_so:.4}, rel_diff={:.2}%",
        rel_diff * 100.0
    );
    assert!(rel_diff <= 0.03, "SHADOW_ONLY shadow region differed from ALL by {:.2}% (> 3%)", rel_diff * 100.0);
}

#[test]
fn no_secondary_mesh_is_not_reflected() {
    let Some(ctx) = gpu_context_or_skip("no_secondary_mesh_is_not_reflected") else { return };
    // Sun from +Y, +Z casts the box's shadow toward -Y (off the camera's sightline), while the
    // glossy mirror floor directly under/in front of the bright box reflects it cleanly.
    let el = 55.0_f32.to_radians();
    let sky = SkySettings {
        sun_dir: [0.0, el.cos(), el.sin()],
        zenith_color: [0.06, 0.08, 0.12],
        horizon_color: [0.10, 0.12, 0.16],
        ..sun_sky()
    };
    let (world, patch) = glossy_yard(12, 12, 10.0, sky);
    let reg = registry_with(vec![solid_box("bright_box", 0.60, 0.9, [1.0, 0.95, 0.55, 1.0], 8.0)]);
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.4],
        yaw: 0.0,
        pitch: -0.26,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);

    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let empty = reg.build_gpu_frame(&world, &[]);
    let img_none = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&empty),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });

    let f_all = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "bright_box", pose, z_offset: 0.7, ray_mask: RayMask::ALL, ..Default::default() }],
    );
    let img_all = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_all),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });
    let gb_all = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer ALL");

    let f_nsec = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "bright_box",
            pose,
            z_offset: 0.7,
            ray_mask: RayMask::NO_SECONDARY,
            ..Default::default()
        }],
    );
    let img_nsec = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_nsec),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });

    // Reflection region on the mirror floor: pixels brightened by >10% (bright emissive box
    // reflected in the floor, not hitting the box itself in G-buffer).
    let mut refl_none = 0.0_f64;
    let mut refl_nsec = 0.0_f64;
    let mut refl_count = 0usize;
    let mut shad_all = 0.0_f64;
    let mut shad_nsec = 0.0_f64;
    let mut shad_count = 0usize;
    for (i, sample) in gb_all.samples.iter().enumerate() {
        if sample.surf != manifold_render::GBufferSample::SURF_FLOOR {
            continue;
        }
        let ln = srgb_luma(&img_none, i);
        let la = srgb_luma(&img_all, i);
        let ls = srgb_luma(&img_nsec, i);
        if la > ln + 0.10 * ln.max(0.1) {
            refl_none += ln as f64;
            refl_nsec += ls as f64;
            refl_count += 1;
        } else if ln > 0.08 && (ln - la) / ln > 0.15 {
            shad_all += la as f64;
            shad_nsec += ls as f64;
            shad_count += 1;
        }
    }
    assert!(refl_count >= 40, "expected >= 40 floor reflection pixels, found {refl_count}");
    assert!(shad_count >= 25, "expected >= 25 floor shadow pixels, found {shad_count}");
    let refl_rel = (refl_nsec - refl_none).abs() / refl_none.max(1e-4);
    let shad_rel = (shad_nsec - shad_all).abs() / shad_all.max(1e-4);
    println!(
        "R38 no_secondary: refl_count={refl_count} rel_diff_vs_none={:.2}%, shad_count={shad_count} rel_diff_vs_all={:.2}%",
        refl_rel * 100.0,
        shad_rel * 100.0
    );
    assert!(refl_rel <= 0.02, "NO_SECONDARY reflection region differed from no-box by {:.2}% (> 2%)", refl_rel * 100.0);
    assert!(shad_rel <= 0.03, "NO_SECONDARY shadow region differed from ALL by {:.2}% (> 3%)", shad_rel * 100.0);
}

#[test]
fn proxied_tree_casts_the_proxy_shadow() {
    let Some(ctx) = gpu_context_or_skip("proxied_tree_casts_the_proxy_shadow") else { return };
    let (world, patch) = open_yard(12, 12, 10.0);
    let mut reg = AssetRegistry::empty();
    let tree_mesh_id = reg.add_mesh(card_tree_mesh("tree", 8, 0x38_7EE5), false).unwrap() as u32;
    let _blob_mesh_id = reg.add_mesh(blob_proxy_mesh("blob"), false).unwrap() as u32;

    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.7],
        yaw: 0.0,
        pitch: -0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);

    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let empty = reg.build_gpu_frame(&world, &[]);
    let img_none = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&empty),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });

    // Plain blob placement (reference shadow).
    let f_blob = reg.build_gpu_frame(&world, &[MeshPlacement { mesh_id: "blob", pose, ..Default::default() }]);
    let img_blob = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_blob),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });
    let gb_blob = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer blob");

    // Proxied tree placement.
    reg.set_shadow_proxy("tree", Some("blob")).unwrap();
    let f_proxied = reg.build_gpu_frame(&world, &[MeshPlacement { mesh_id: "tree", pose, ..Default::default() }]);
    let img_proxied = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_proxied),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: no_bloom(),
        reset_history: reset,
        ..FrameScene::default()
    });
    let gb_proxied = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer proxied");

    let mut tree_hits = 0usize;
    for s in &gb_proxied.samples {
        if let Some((inst_i, _)) = s.mesh_hit() {
            assert_eq!(
                gb_proxied.instances[inst_i as usize].meta[0], tree_mesh_id,
                "G-buffer hits must name the tree's instances, not the shadow proxy"
            );
            tree_hits += 1;
        }
    }
    assert!(tree_hits >= 100, "expected >= 100 G-buffer tree hits, got {tree_hits}");

    // Floor pixels shadowed by the plain blob (and also floor in the proxied frame).
    let mut sum_blob = 0.0_f64;
    let mut sum_proxied = 0.0_f64;
    let mut count = 0usize;
    for i in 0..(gb_blob.width * gb_blob.height) as usize {
        if gb_blob.samples[i].surf != manifold_render::GBufferSample::SURF_FLOOR
            || gb_proxied.samples[i].surf != manifold_render::GBufferSample::SURF_FLOOR
        {
            continue;
        }
        let ln = srgb_luma(&img_none, i);
        let lb = srgb_luma(&img_blob, i);
        if ln > 0.08 && (ln - lb) / ln > 0.15 {
            sum_blob += lb as f64;
            sum_proxied += srgb_luma(&img_proxied, i) as f64;
            count += 1;
        }
    }
    assert!(count >= 40, "expected >= 40 blob-shadow floor pixels, got {count}");
    let rel_diff = (sum_proxied - sum_blob).abs() / sum_blob.max(1e-4);
    println!(
        "R38 proxied_tree: tree_hits={tree_hits}, shadow_pixels={count}, mean_blob={:.4}, mean_proxied={:.4}, rel_diff={:.2}%",
        sum_blob / count as f64,
        sum_proxied / count as f64,
        rel_diff * 100.0
    );
    assert!(rel_diff <= 0.03, "proxied tree shadow differed from plain blob shadow by {:.2}% (> 3%)", rel_diff * 100.0);
}

#[test]
fn blocked_shadow_rays_skip_the_instances() {
    let Some(ctx) = physical_context_or_skip("blocked_shadow_rays_skip_the_instances") else { return };

    // 12 x 8 yard bounded on the north (+Y wall of row y=7) by a closed 12-cell-tall concrete face.
    // Sun from the north (+Y) at 35 deg elevation so the north face casts a shadow onto the floor
    // strip in rows y=5..7 at its foot.
    let el = 35.0_f32.to_radians();
    let sky = SkySettings { sun_dir: [0.0, el.cos(), el.sin()], ..sun_sky() };
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(12, 8, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    let world =
        b.finish(LevelMeta { name: "blocked shadow yard".into(), sky, fog_density: 0.0, ..LevelMeta::default() });

    // 40 small 0.05-cell boxes in each cell of row y=7 (along the north face's foot), positioned at
    // x = 0.05..0.15 and 0.85..0.95 and heights up to z=1.5 so rays crossing the center of each cell
    // stay below max_z (defeating R40's above-canopy reject) while never hitting any box.
    let reg = registry_with(vec![solid_box("pebble", 0.025, 0.05, [0.5, 0.5, 0.5, 1.0], 0.0)]);
    let mut placements = Vec::with_capacity(12 * 40);
    for gx in 0..12u32 {
        let cell = patch.at(gx, 7);
        for k in 0..40u32 {
            let side_x =
                if k.is_multiple_of(2) { 0.06 + (k / 20) as f32 * 0.04 } else { 0.90 + (k / 20) as f32 * 0.04 };
            let fy = 0.08 + ((k % 10) as f32) * 0.085;
            let z = ((k / 10) as f32) * 0.45;
            placements.push(MeshPlacement {
                mesh_id: "pebble",
                pose: Pose::new(cell, side_x, fy, 0.0),
                z_offset: z,
                scale: 1.0,
                ..Default::default()
            });
        }
    }
    let frame = reg.build_gpu_frame(&world, &placements);

    // Camera looks straight along +X down the floor strip at the foot of the north wall (row y=7,
    // centered at y=7.45, pitched slightly downward onto the shadowed floor strip of row y=7).
    let cam = Camera {
        cell: patch.at(1, 7),
        pos: [0.5, 0.35, 0.85],
        yaw: 0.0,
        pitch: -0.22,
        fov_y: 42.0_f32.to_radians(),
        ..Camera::default()
    };

    let (w, h) = (256u32, 144u32);
    let rx = 80u32;
    let ry = 92u32;
    let rw = 96u32;
    let rh = 28u32;

    // Expected cell-step count `k` along the sun ray from each floor pixel in the rectangle before
    // hitting the north wall face (every pixel on row y=7 hits the north wall inside its own cell,
    // k = 1, plus 1 for the start iteration if not already included; march::march counts crossings).
    let mut k_sum = 0.0_f64;
    let mut floor_n = 0usize;
    let sun_d = sky.sun_dir;
    let aspect = w as f32 / h as f32;
    for py in ry..(ry + rh) {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in rx..(rx + rw) {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let ray = cam.ray(nx, ny, aspect);
            let p_hit = march(&world, cam.cell, cam.pos, ray, 24.0, 64);
            if p_hit.surf == manifold_core::march::Surf::Floor {
                let s_o = [p_hit.pos[0], p_hit.pos[1], p_hit.pos[2] + 0.005];
                let s_hit = march(&world, p_hit.cell, s_o, sun_d, 24.0, 64);
                assert_eq!(s_hit.surf, manifold_core::march::Surf::Wall, "sun ray must be blocked by north wall");
                k_sum += (s_hit.steps + 1) as f64;
                floor_n += 1;
            }
        }
    }
    assert!(floor_n >= (rw * rh) as usize / 2, "expected shadowed floor pixels in strip, got {floor_n}");
    let mean_k = k_sum / floor_n as f64;

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            debug_view: DebugView::WalkCost,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (w, h),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(EV100_UNITY),
            reset_history: reset,
            ..FrameScene::default()
        });
        let wc = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost pixels");
        let rep = wc.report_in(rx, ry, rw, rh);
        let j4 = rep.job_iterations[4];
        println!("R38 blocked_shadow_rays ({shading:?}): cpu mean k={mean_k:.3}, gpu job_iterations[4]={j4:.3}");
        assert!(
            j4 <= mean_k + 1.5,
            "{shading:?}: blocked shadow rays scanned instances: job_iterations[4]={j4:.3} > k + 1.5 ({:.3})",
            mean_k + 1.5
        );
    }
}

#[test]
#[ignore]
fn proxied_tree_side_by_side_shots() {
    let Some(ctx) = gpu_context_or_skip("proxied_tree_side_by_side_shots") else { return };
    let (world, patch) = open_yard(12, 12, 10.0);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(card_tree_mesh("tree", 8, 0x38_7EE5), false).unwrap();
    reg.add_mesh(blob_proxy_mesh("blob"), false).unwrap();
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.8],
        yaw: 0.0,
        pitch: -0.22,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);
    let (w, h) = (640u32, 360u32);
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (w, h),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let out_dir = std::env::var("R38_SHOT_DIR").unwrap_or_else(|_| ".".into());
    let f_direct = reg.build_gpu_frame(&world, &[MeshPlacement { mesh_id: "tree", pose, ..Default::default() }]);
    let img_direct = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_direct),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    let img = manifold_assets::AtlasImage { width: w, height: h, rgba: img_direct };
    std::fs::write(format!("{out_dir}/r38_tree_direct.png"), img.encode_png().unwrap()).unwrap();

    reg.set_shadow_proxy("tree", Some("blob")).unwrap();
    let f_proxied = reg.build_gpu_frame(&world, &[MeshPlacement { mesh_id: "tree", pose, ..Default::default() }]);
    let img_proxied = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&f_proxied),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    let img = manifold_assets::AtlasImage { width: w, height: h, rgba: img_proxied };
    std::fs::write(format!("{out_dir}/r38_tree_proxied.png"), img.encode_png().unwrap()).unwrap();
}
