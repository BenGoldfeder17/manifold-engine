//! R72b: per-instance physical cut-out mip levels, portal distance, CPU twin parity, flicker, and shadows.

mod foliage_scene;

use foliage_scene::{card_tree_mesh, open_yard, registry_with, sun_sky, thirty_tree_yard};
use manifold_assets::bvh::{MeshGpuFrame, RayKind, cpu_ray_mesh_in_cell_cutout, inst_cutout_level};
use manifold_assets::mesh_texture::CutoutAlpha;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::march;
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    Denoise, EV100_UNITY, FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};
use std::time::Instant;

/// High-frequency lacy foliage layer (~36% coverage of fine 2-3 texel leaves) so level 0 shimmers
/// strongly at distance and coarse levels differ clearly from level 0 while preserving coverage.
fn fine_leaf_layer(size: u32, seed: u64) -> Vec<u8> {
    let mut rng = manifold_core::Rng::new(seed);
    let grid = 48usize;
    let mut cells = vec![([0.5f32, 0.5f32], 0.34f32, [48u8, 130, 42]); grid * grid];
    for c in &mut cells {
        let jx = 0.25 + rng.f32() * 0.50;
        let jy = 0.25 + rng.f32() * 0.50;
        let r = 0.28 + rng.f32() * 0.14;
        let g = (110.0 + rng.f32() * 70.0) as u8;
        *c = ([jx, jy], r, [46, g, 38]);
    }
    let side = size as usize;
    let inv = 1.0 / size as f32;
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        let fy = (y as f32 + 0.5) * inv;
        let uy = fy * 2.0 - 1.0;
        for x in 0..side {
            let fx = (x as f32 + 0.5) * inv;
            let ux = fx * 2.0 - 1.0;
            let rc = (ux * ux + uy * uy).sqrt();
            let (a, rgb) = if rc <= 0.90 {
                let gx = (fx * grid as f32).floor() as usize;
                let gy = (fy * grid as f32).floor() as usize;
                let lx = fx * grid as f32 - gx as f32;
                let ly = fy * grid as f32 - gy as f32;
                let (pt, rad, col) = cells[(gy % grid) * grid + (gx % grid)];
                let d = ((lx - pt[0]).powi(2) + (ly - pt[1]).powi(2)).sqrt();
                let alpha = ((rad * 1.15 - d) / (rad * 0.25)).clamp(0.0, 1.0);
                (alpha, col)
            } else {
                (0.0, [48, 128, 42])
            };
            let o = (y * side + x) * 4;
            out[o] = rgb[0];
            out[o + 1] = rgb[1];
            out[o + 2] = rgb[2];
            out[o + 3] = (a * 255.0).round() as u8;
        }
    }
    out
}

fn fine_cutout_card(id: &str, width: f32, height: f32, seed: u64) -> MeshAsset {
    let layer = fine_leaf_layer(MESH_TEX_SIZE, seed);
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    let hw = width * 0.5;
    pb.add_quad_uv(
        [[0.0, hw, 0.0], [0.0, -hw, 0.0], [0.0, -hw, height], [0.0, hw, height]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.75,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "foliage",
        "fine card",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![layer],
        height,
    )
}

fn fine_card_tree(id: &str, seed: u64) -> MeshAsset {
    let mut rng = manifold_core::Rng::new(seed);
    let layer = fine_leaf_layer(MESH_TEX_SIZE, seed ^ 0x72B0_1234);
    let mut pb = PartBuilder::new(0);
    pb.set_alpha_cutoff(0.0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.4], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    for i in 0..6usize {
        let ang = (i as f32 / 6.0) * std::f32::consts::PI;
        let (sa, ca) = ang.sin_cos();
        let rad = 0.85;
        let z0 = 1.05 + (rng.f32() - 0.5) * 0.12;
        let z1 = z0 + 1.80;
        let p0 = [-ca * rad, -sa * rad, z0];
        let p1 = [ca * rad, sa * rad, z0];
        let p2 = [ca * rad, sa * rad, z1];
        let p3 = [-ca * rad, -sa * rad, z1];
        pb.add_quad_uv(
            [p0, p1, p2, p3],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            [-sa, ca, 0.0],
            [1.0; 4],
            0.75,
            0.0,
        );
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "foliage",
        "fine tree",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![layer],
        3.0,
    )
}

fn srgb_luma(rgba: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    0.2126 * (rgba[o] as f32 / 255.0) + 0.7152 * (rgba[o + 1] as f32 / 255.0) + 0.0722 * (rgba[o + 2] as f32 / 255.0)
}

#[test]
fn far_cutout_instances_get_a_coarser_level() {
    let Some(ctx) = physical_context_or_skip("far_cutout_instances_get_a_coarser_level") else { return };
    let (world, patch) = open_yard(64, 6, 12.0);
    let mut reg = AssetRegistry::empty();
    let near_id = reg.add_mesh(card_tree_mesh("tree_near", 6, 0x72B0_0001), false).unwrap() as u32;
    let far_id = reg.add_mesh(card_tree_mesh("tree_far", 6, 0x72B0_0002), false).unwrap() as u32;

    let frame = reg.build_gpu_frame(
        &world,
        &[
            MeshPlacement {
                mesh_id: "tree_near",
                pose: Pose::new(patch.at(4, 3), 0.5, 0.5, 0.0),
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "tree_far",
                pose: Pose::new(patch.at(42, 3), 0.5, 0.5, 0.0),
                ..Default::default()
            },
        ],
    );
    let cam = Camera {
        cell: patch.at(2, 3),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    // Physical mode: near tree gets level 0 or 1; far tree (40 cells away) gets >= 3.
    let cfg_phys = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (1280, 720),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg_phys);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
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
    let prepared = r.prepared_mesh_instances();
    let near_lvls: Vec<u32> =
        prepared.iter().filter(|i| i.meta[0] == near_id).map(|i| inst_cutout_level(i.meta[2])).collect();
    let far_lvls: Vec<u32> =
        prepared.iter().filter(|i| i.meta[0] == far_id).map(|i| inst_cutout_level(i.meta[2])).collect();
    assert!(!near_lvls.is_empty() && !far_lvls.is_empty());
    println!("R72b far_cutout_instances (physical): near={near_lvls:?}, far={far_lvls:?}");
    assert!(near_lvls.iter().all(|&l| l <= 1), "near tree expected level 0 or 1, got {near_lvls:?}");
    assert!(far_lvls.iter().all(|&l| l >= 3), "far tree expected level >= 3, got {far_lvls:?}");

    // Stylised mode: every instance keeps level 0.
    let mut r_styl = renderer_for(&ctx, RenderConfig { shading: ShadingModel::Stylised, ..cfg_phys });
    r_styl.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r_styl.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let _ = render_frames(&ctx, &mut r_styl, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    assert!(
        r_styl.prepared_mesh_instances().iter().all(|i| inst_cutout_level(i.meta[2]) == 0),
        "stylised mode must keep cutout level 0 on every instance"
    );
}

#[test]
fn levels_through_a_rotated_and_a_mirrored_doorway() {
    let Some(ctx) = physical_context_or_skip("levels_through_a_rotated_and_a_mirrored_doorway") else { return };

    let measure_far_level = |mode: &str| -> u32 {
        let mut b = WorldBuilder::new();
        let meta = LevelMeta { name: mode.into(), sky: sun_sky(), fog_density: 0.0, ..LevelMeta::default() };
        let (world, cam_cell, tree_cell) = match mode {
            "straight" => {
                let p = b.euclidean_room(44, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
                (b.finish(meta), p.at(2, 1), p.at(42, 1))
            }
            "quarter_turn" => {
                // Room A (12 x 3 along +X) linked through a 90-degree doorway into Room B (3 x 32 along +Y).
                let a = b.euclidean_room(12, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
                let c = b.euclidean_room(3, 32, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
                b.link_ex(a.at(11, 1), 0, c.at(1, 0), 3, EdgeKind::Open, false, 0.0);
                (b.finish(meta), a.at(2, 1), c.at(1, 30))
            }
            "mirrored" => {
                // Room A (12 x 3) linked through a mirrored doorway (`flip = true`) into Room B (32 x 3).
                let a = b.euclidean_room(12, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
                let c = b.euclidean_room(32, 3, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
                b.link_ex(a.at(11, 1), 0, c.at(0, 1), 2, EdgeKind::Open, true, 0.0);
                (b.finish(meta), a.at(2, 1), c.at(30, 1))
            }
            _ => unreachable!(),
        };

        let reg = registry_with(vec![card_tree_mesh("tree", 6, 0x72B0_0007)]);
        let frame = reg.build_gpu_frame(
            &world,
            &[MeshPlacement { mesh_id: "tree", pose: Pose::new(tree_cell, 0.5, 0.5, 0.0), ..Default::default() }],
        );
        let cam = Camera {
            cell: cam_cell,
            pos: [0.5, 0.5, 1.5],
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 65.0_f32.to_radians(),
            ..Camera::default()
        };
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (1280, 720),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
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
        let inst = r.prepared_mesh_instances().iter().find(|i| i.cell == tree_cell).expect("tree instance");
        inst_cutout_level(inst.meta[2])
    };

    let l_straight = measure_far_level("straight");
    let l_turn = measure_far_level("quarter_turn");
    let l_mirror = measure_far_level("mirrored");
    println!("R72b doorway levels: straight={l_straight}, quarter_turn={l_turn}, mirrored={l_mirror}");
    assert!(l_straight >= 3, "expected straight far tree level >= 3, got {l_straight}");
    assert!(l_turn.abs_diff(l_straight) <= 1, "quarter-turn level {l_turn} differed from straight {l_straight}");
    assert!(l_mirror.abs_diff(l_straight) <= 1, "mirrored level {l_mirror} differed from straight {l_straight}");
}

#[test]
fn gpu_matches_the_cpu_twin_at_a_stamped_level() {
    let Some(ctx) = physical_context_or_skip("gpu_matches_the_cpu_twin_at_a_stamped_level") else { return };
    let (world, patch) = open_yard(24, 3, 12.0);
    let reg = registry_with(vec![fine_cutout_card("card", 2.0, 2.0, 0x72B0_CAFE)]);
    let card_cell = patch.at(20, 1);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "card",
            pose: Pose::new(card_cell, 0.5, 0.5, 0.0),
            z_offset: 0.2,
            ..Default::default()
        }],
    );
    let cam = Camera {
        cell: patch.at(1, 1),
        pos: [0.5, 0.5, 1.2],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 22.0_f32.to_radians(),
        ..Camera::default()
    };

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let alpha = CutoutAlpha::build(&reg.mesh_textures, &reg.large_mesh_textures, r.large_mesh_texture_size());
    let mut hits_by_level: Vec<Vec<bool>> = Vec::new();
    let aspect = w as f32 / h as f32;

    for lvl in [0u32, 2, 4] {
        r.set_cutout_level_override(Some(lvl));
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
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let stamped_frame = MeshGpuFrame { instances: r.prepared_mesh_instances().to_vec(), ..frame.clone() };

        let mut tested = 0usize;
        let mut matched = 0usize;
        let mut hit_mask = Vec::new();
        for py in 0..h {
            let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            for px in 0..w {
                let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let dir = cam.ray(nx, ny, aspect);
                if dir[0] <= 0.1 {
                    continue;
                }
                // Check that the ray crosses cell (20, 1) over open floor before hitting anything else.
                let t_card = (19.5 - 0.5) / dir[0];
                let y_at = 0.5 + dir[1] * t_card;
                let z_at = cam.pos[2] + dir[2] * t_card;
                if y_at <= -0.9 || y_at >= 1.9 || z_at <= 0.05 || z_at >= 11.5 {
                    continue;
                }
                let cell_hit = march(&world, cam.cell, cam.pos, dir, t_card, 64);
                if cell_hit.t < t_card - 0.05 {
                    continue;
                }
                // In cell (20, 1)'s chart, the Euclidean camera origin is shifted by -19 in x.
                let o_in_card_cell = [cam.pos[0] - 19.0, cam.pos[1], cam.pos[2]];
                let cpu_hit = cpu_ray_mesh_in_cell_cutout(
                    &stamped_frame,
                    &alpha,
                    card_cell,
                    o_in_card_cell,
                    dir,
                    t_card + 2.0,
                    RayKind::Primary,
                )
                .is_some();
                let gpu_hit = gb.at(px, py).mesh_hit().is_some();
                tested += 1;
                if cpu_hit == gpu_hit {
                    matched += 1;
                }
                hit_mask.push(gpu_hit);
            }
        }
        let pct = matched as f64 / tested.max(1) as f64;
        let gpu_hits = hit_mask.iter().filter(|&&b| b).count();
        println!("R72b twin parity L={lvl}: {matched}/{tested} ({:.3}%), gpu_hits={gpu_hits}", pct * 100.0);
        assert!(tested >= 1000, "expected >= 1000 pixels reaching card cell, got {tested}");
        assert!(gpu_hits >= 100, "expected >= 100 card hits at L={lvl}, got {gpu_hits}");
        assert!(pct >= 0.999, "L={lvl}: GPU/CPU cutout parity {:.4}% < 99.9%", pct * 100.0);
        hits_by_level.push(hit_mask);
    }

    let diff_0_4 = hits_by_level[0].iter().zip(&hits_by_level[2]).filter(|(a, b)| a != b).count();
    println!("R72b hit-set pixel diff between L=0 and L=4: {diff_0_4}");
    assert!(diff_0_4 >= 50, "expected L=0 and L=4 hit sets to differ clearly, got {diff_0_4} pixels");
}

/// Cohesive fine-leaf foliage layer (~40% coverage): a broad crown lobe made of fine 2-texel
/// leaves whose density tapers smoothly from the inner canopy (~80%) to lacy outer tips (~15%).
/// At level 0, fine inter-leaf gaps flicker across the whole crown under TSR jitter; at coarse
/// coverage-preserving mip levels, the canopy interior coalesces into a solid mass so only the
/// outer silhouette edge flickers.
fn clustered_leaf_layer(size: u32, seed: u64) -> Vec<u8> {
    let mut rng = manifold_core::Rng::new(seed);
    let grid = 128usize;
    let mut cells = vec![([0.5f32, 0.5f32], 0.38f32, [46u8, 132, 40]); grid * grid];
    for c in &mut cells {
        *c = (
            [0.35 + rng.f32() * 0.30, 0.35 + rng.f32() * 0.30],
            0.90 + rng.f32() * 0.20,
            [44, (110.0 + rng.f32() * 70.0) as u8, 38],
        );
    }
    let side = size as usize;
    let inv = 1.0 / size as f32;
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        let fy = (y as f32 + 0.5) * inv;
        let uy = fy * 2.0 - 1.0;
        for x in 0..side {
            let fx = (x as f32 + 0.5) * inv;
            let ux = fx * 2.0 - 1.0;
            let r = (ux * ux + uy * uy).sqrt();
            let density = ((0.92 - r) / 0.92).clamp(0.0, 1.0);
            let (a, rgb) = if density > 0.0 {
                let gx = (fx * grid as f32).floor() as usize;
                let gy = (fy * grid as f32).floor() as usize;
                let lx = fx * grid as f32 - gx as f32;
                let ly = fy * grid as f32 - gy as f32;
                let (pt, jitter, col) = cells[(gy % grid) * grid + (gx % grid)];
                // Leaf radius tapers smoothly with canopy depth while keeping sub-texel/2-texel
                // gaps at level 0 across the entire crown.
                let rad = (0.14 + 0.32 * density) * jitter;
                let d = ((lx - pt[0]).powi(2) + (ly - pt[1]).powi(2)).sqrt();
                let alpha = ((rad * 1.15 - d) / (rad * 0.25)).clamp(0.0, 1.0);
                (alpha, col)
            } else {
                (0.0, [46, 128, 40])
            };
            let o = (y * side + x) * 4;
            out[o] = rgb[0];
            out[o + 1] = rgb[1];
            out[o + 2] = rgb[2];
            out[o + 3] = (a * 255.0).round() as u8;
        }
    }
    out
}

fn clustered_card_tree(id: &str, seed: u64) -> MeshAsset {
    let layer = clustered_leaf_layer(MESH_TEX_SIZE, seed ^ 0x72B0_C105);
    let mut pb = PartBuilder::new(0);
    pb.set_alpha_cutoff(0.0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.4], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    for i in 0..2usize {
        let ang = (i as f32 / 2.0) * std::f32::consts::PI + 0.35;
        let (sa, ca) = ang.sin_cos();
        let rad = 1.2;
        let p0 = [-ca * rad, -sa * rad, 1.0];
        let p1 = [ca * rad, sa * rad, 1.0];
        let p2 = [ca * rad, sa * rad, 3.2];
        let p3 = [-ca * rad, -sa * rad, 3.2];
        pb.add_quad_uv(
            [p0, p1, p2, p3],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            [-sa, ca, 0.0],
            [1.0; 4],
            0.75,
            0.0,
        );
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "foliage",
        "clustered tree",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![layer],
        3.2,
    )
}

#[test]
fn distant_canopy_flickers_less() {
    let Some(ctx) = physical_context_or_skip("distant_canopy_flickers_less") else { return };
    let (world, patch) = open_yard(56, 8, 12.0);
    let reg = registry_with(vec![clustered_card_tree("tree", 0x72B0_F11C)]);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "tree",
            pose: Pose::new(patch.at(38, 4), 0.5, 0.5, 0.0),
            scale: 1.0,
            ..Default::default()
        }],
    );
    let cam = Camera {
        cell: patch.at(2, 4),
        pos: [0.5, 0.5, 1.9],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };

    let capture_masks = |override_lvl: Option<u32>| -> (Vec<Vec<bool>>, u32) {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            upscale_mode: UpscaleMode::TsrRcas,
            quality_preset: QualityPreset::Quality,
            output_size: (1280, 720),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_cutout_level_override(override_lvl);

        let mut masks: Vec<Vec<bool>> = Vec::with_capacity(8);
        let mut stamped = 0u32;
        for f_idx in 0..8u32 {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(EV100_UNITY),
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if f_idx == 0 {
                stamped = r.prepared_mesh_instances().first().map_or(0, |i| inst_cutout_level(i.meta[2]));
            }
            let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            masks.push(gb.samples.iter().map(|s| s.mesh_hit().is_some()).collect());
        }
        (masks, stamped)
    };

    let (masks_l0, lvl0) = capture_masks(Some(0));
    let (masks_auto, lvl_auto) = capture_masks(None);
    let n_pix = masks_l0[0].len();
    let mut crown = vec![false; n_pix];
    for m in masks_l0.iter().chain(&masks_auto) {
        for (c, &h) in crown.iter_mut().zip(m) {
            *c |= h;
        }
    }
    let crown_pix = crown.iter().filter(|&&c| c).count();
    let count_flips = |masks: &[Vec<bool>]| -> usize {
        masks.windows(2).map(|pair| (0..n_pix).filter(|&i| crown[i] && pair[0][i] != pair[1][i]).count()).sum()
    };
    let flicker_l0 = count_flips(&masks_l0) as f64 / (7 * crown_pix.max(1)) as f64;
    let flicker_auto = count_flips(&masks_auto) as f64 / (7 * crown_pix.max(1)) as f64;
    let reduction = (flicker_l0 - flicker_auto) / flicker_l0.max(1e-6);
    println!(
        "R72b flicker (crown={crown_pix} px): L={lvl0} {:.4} vs auto L={lvl_auto} {:.4}, reduction={:.1}%",
        flicker_l0,
        flicker_auto,
        reduction * 100.0
    );
    assert!(crown_pix >= 100, "expected >= 100 crown pixels, got {crown_pix}");
    assert!(lvl_auto >= 2, "expected auto level >= 2 at 36 cells, got {lvl_auto}");
    assert!(
        reduction >= 0.30,
        "expected >= 30% flicker reduction with chosen level vs L=0, got {:.1}%",
        reduction * 100.0
    );
}

#[test]
fn shadows_use_the_same_level() {
    let Some(ctx) = physical_context_or_skip("shadows_use_the_same_level") else { return };
    // 45-degree sun from +X, +Z casts the tree's shadow onto the floor toward -X (between camera and tree).
    let el = 45.0_f32.to_radians();
    let sky = SkySettings { sun_dir: [el.cos(), 0.0, el.sin()], ..sun_sky() };
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(40, 8, 0.0, 12.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta { name: "shadow cutout".into(), sky, fog_density: 0.0, ..LevelMeta::default() });

    let reg = registry_with(vec![fine_card_tree("tree", 0x72B0_54AD)]);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(patch.at(32, 4), 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let empty = reg.build_gpu_frame(&world, &[]);
    // Camera overlooks the floor shadow strip at x = 28..32 (looking down toward the shadow).
    let cam = Camera {
        cell: patch.at(26, 4),
        pos: [0.5, 0.5, 2.8],
        yaw: 0.0,
        pitch: -0.52,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };

    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        denoise: Denoise::Raw,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let post = PostEffectsState { bloom_intensity: 0.0, ..manual_exposure(14.0) };

    let render_case = |f: &MeshGpuFrame, ov: Option<u32>| -> (Vec<u8>, manifold_render::GBufferReadback) {
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_cutout_level_override(ov);
        let img = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(f),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        (img, gb)
    };

    let (img_none, gb_none) = render_case(&empty, Some(0));
    let (img_l0, gb_l0) = render_case(&frame, Some(0));
    let (img_l4, gb_l4) = render_case(&frame, Some(4));

    let mut mask_l0 = Vec::new();
    let mut mask_l4 = Vec::new();
    for i in 0..gb_none.samples.len() {
        if gb_none.samples[i].surf != manifold_render::GBufferSample::SURF_FLOOR
            || gb_l0.samples[i].surf != manifold_render::GBufferSample::SURF_FLOOR
            || gb_l4.samples[i].surf != manifold_render::GBufferSample::SURF_FLOOR
        {
            continue;
        }
        let ln = srgb_luma(&img_none, i);
        if ln <= 0.05 {
            continue;
        }
        let s0 = (ln - srgb_luma(&img_l0, i)) / ln > 0.15;
        let s4 = (ln - srgb_luma(&img_l4, i)) / ln > 0.15;
        mask_l0.push(s0);
        mask_l4.push(s4);
    }
    let cov0 = mask_l0.iter().filter(|&&b| b).count();
    let cov4 = mask_l4.iter().filter(|&&b| b).count();
    let diff = mask_l0.iter().zip(&mask_l4).filter(|(a, b)| a != b).count();
    let rel_cov = (cov4 as f64 - cov0 as f64).abs() / cov0.max(1) as f64;
    println!("R72b shadow levels: cov0={cov0}, cov4={cov4}, diff_pixels={diff}, rel_cov_diff={:.2}%", rel_cov * 100.0);
    assert!(cov0 >= 150, "expected >= 150 shadowed floor pixels at L=0, got {cov0}");
    assert!(diff >= 30, "expected shadow pattern to change between L=0 and L=4, got {diff} changed pixels");
    assert!(
        rel_cov <= 0.15,
        "expected L=4 shadow coverage ({cov4}) within 15% of L=0 ({cov0}), got {:.2}%",
        rel_cov * 100.0
    );
}

#[test]
fn stylised_ignores_stamped_levels() {
    let Some(ctx) = physical_context_or_skip("stylised_ignores_stamped_levels") else { return };
    let (world, patch) = open_yard(32, 6, 12.0);
    let reg = registry_with(vec![fine_card_tree("tree", 0x72B0_5711)]);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(patch.at(24, 3), 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let cam = Camera {
        cell: patch.at(2, 3),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let render_with = |ov: Option<u32>| -> Vec<u8> {
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_cutout_level_override(ov);
        render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            reset_history: reset,
            ..FrameScene::default()
        })
    };
    assert_eq!(render_with(None), render_with(Some(4)), "stylised mode must ignore cutout level overrides");
}

#[test]
#[ignore = "R72b CPU prepare timing (30-tree yard & 64x64 2000-instance yard); run in --release"]
fn r72b_prepare_cpu_timing() {
    let Some(ctx) = physical_context_or_skip("r72b_prepare_cpu_timing") else { return };

    // 1. 30-tree yard (24x24).
    let (w30, _p30, reg30, pl30, cam30) = thirty_tree_yard();
    let f30 = reg30.build_gpu_frame(&w30, &pl30);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        quality: RayQuality::Off,
        ..RenderConfig::default()
    };
    let mut r30 = renderer_for(&ctx, cfg);
    r30.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w30, &LightBake::flat(w30.len(), 0.5)));
    r30.upload_mesh_assets(&ctx.device, &ctx.queue, &reg30);
    // Warm up density cache.
    let _ = render_frames(&ctx, &mut r30, 2, |reset| FrameScene {
        world: Some(&w30),
        camera: cam30,
        meshes: Some(&f30),
        sky: w30.meta.sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: reset,
        ..FrameScene::default()
    });
    let unfold_30 = r30.last_cutout_unfold_cells();

    // 2. 64x64 open yard with 2,000 cut-out instances.
    let (w64, p64) = open_yard(64, 64, 12.0);
    let reg64 = registry_with(vec![fine_cutout_card("leaf_card", 1.0, 1.0, 0x72B0_2000)]);
    let mut pl64 = Vec::with_capacity(2000);
    let mut rng = manifold_core::Rng::new(0x72B0_6464);
    for i in 0..2000u32 {
        let gx = (i * 13) % 64;
        let gy = (i * 29) % 64;
        pl64.push(MeshPlacement {
            mesh_id: "leaf_card",
            pose: Pose::new(
                p64.at(gx, gy),
                0.2 + rng.f32() * 0.6,
                0.2 + rng.f32() * 0.6,
                rng.f32() * std::f32::consts::TAU,
            ),
            ..Default::default()
        });
    }
    let f64 = reg64.build_gpu_frame(&w64, &pl64);
    let cam64 =
        Camera { cell: p64.at(32, 32), pos: [0.5, 0.5, 1.5], fov_y: 65.0_f32.to_radians(), ..Camera::default() };
    let mut r64 = renderer_for(&ctx, cfg);
    r64.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w64, &LightBake::flat(w64.len(), 0.5)));
    r64.upload_mesh_assets(&ctx.device, &ctx.queue, &reg64);
    // Warm up, then time 100 render_frame calls (with Quality::Off at 128x72, measuring CPU encode + prepare).
    let mut times_30 = Vec::with_capacity(100);
    let mut times_64 = Vec::with_capacity(100);
    let _ = render_frames(&ctx, &mut r64, 2, |reset| FrameScene {
        world: Some(&w64),
        camera: cam64,
        meshes: Some(&f64),
        sky: w64.meta.sky,
        post: manual_exposure(EV100_UNITY),
        reset_history: reset,
        ..FrameScene::default()
    });
    let unfold_64 = r64.last_cutout_unfold_cells();

    for _ in 0..100 {
        let t0 = Instant::now();
        let _ = render_frames(&ctx, &mut r30, 1, |_| FrameScene {
            world: Some(&w30),
            camera: cam30,
            meshes: Some(&f30),
            sky: w30.meta.sky,
            post: manual_exposure(EV100_UNITY),
            ..FrameScene::default()
        });
        times_30.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    for _ in 0..100 {
        let t0 = Instant::now();
        let _ = render_frames(&ctx, &mut r64, 1, |_| FrameScene {
            world: Some(&w64),
            camera: cam64,
            meshes: Some(&f64),
            sky: w64.meta.sky,
            post: manual_exposure(EV100_UNITY),
            ..FrameScene::default()
        });
        times_64.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_30.sort_by(f64::total_cmp);
    times_64.sort_by(f64::total_cmp);
    println!(
        "R72b prepare+frame (100 calls, 128x72 Off): 30-tree yard median={:.3} ms (unfold_cells={unfold_30}) | \
         64x64 2000-inst median={:.3} ms (unfold_cells={unfold_64}, insts={})",
        times_30[50],
        times_64[50],
        r64.prepared_mesh_instances().len()
    );
}

#[test]
#[ignore = "R72b visual shots: physical far-canopy level 0 vs chosen across jittered frames"]
fn r72b_distant_canopy_shots() {
    let Some(ctx) = physical_context_or_skip("r72b_distant_canopy_shots") else { return };
    let (world, patch) = open_yard(56, 8, 12.0);
    let reg = registry_with(vec![clustered_card_tree("tree", 0x72B0_F11C)]);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(patch.at(40, 4), 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let cam = Camera {
        cell: patch.at(2, 4),
        pos: [0.5, 0.5, 1.8],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 45.0_f32.to_radians(),
        ..Camera::default()
    };
    let out_dir = std::env::var("R72B_SHOT_DIR").unwrap_or_else(|_| ".".into());
    let (w, h) = (640u32, 360u32);
    for (tag, ov) in [("l0", Some(0)), ("auto", None)] {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            upscale_mode: UpscaleMode::TsrRcas,
            quality_preset: QualityPreset::Quality,
            output_size: (w, h),
            quality: RayQuality::High,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_cutout_level_override(ov);
        for f_idx in 0..4u32 {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(EV100_UNITY),
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if f_idx == 0 || f_idx == 3 {
                let img = manifold_assets::AtlasImage { width: w, height: h, rgba };
                std::fs::write(format!("{out_dir}/r72b_canopy_{tag}_f{f_idx}.png"), img.encode_png().unwrap()).unwrap();
            }
        }
    }
}
