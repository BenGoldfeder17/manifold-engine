//! R15a: GPU pool upload tracking, incremental appends, buffer growth, split-screen sharing, and
//! over-cap trimming tests.

use std::sync::Arc;

use bytemuck::Zeroable;
use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, BuiltBvh, ChannelValues, CoordSpace, GpuMeshTri, MeshAsset,
    MeshGpuFrame, MeshNode, MeshPool, NO_MESH_TEX, PartBuilder, append_bvh_to_frame, build_bvh, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context_with_storage_limit, test_support,
};

const W: u32 = 256;
const H: u32 = 144;
const DEFAULT_BINDING: u64 = 128 << 20;

fn test_world() -> (World, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cam_cell = room.at(1, 0);
    let mid_cell = room.at(1, 1);
    (b.finish(LevelMeta::default()), cam_cell, mid_cell)
}

fn test_camera(cell: CellId) -> Camera {
    Camera {
        cell,
        pos: [0.5, 0.2, 0.55],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.05,
        fov_y: 70.0_f32.to_radians(),
        ..Camera::default()
    }
}

fn test_cfg() -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    }
}

fn static_box(id: &str, rgba: [f32; 4], height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 1.0], rgba, 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

fn static_sphere(id: &str, rings: usize, sectors: usize, rgba: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, rgba, 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.65)
}

fn animated_sphere(id: &str, rings: usize, sectors: usize, rgba: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, rgba, 0.45, 0.0);
    let rot = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], rot, [1.0; 3]),
        MeshNode::from_trs("bob", Some(0), [0.0; 3], rot, [1.0; 3]),
    ];
    let clip = AnimationClip::named(
        "lift",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.15], [0.0, 0.0, 0.35]]),
        )],
    );
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![clip],
        vec![],
        0.65,
    )
}

fn scene<'a>(world: &'a World, camera: Camera, meshes: &'a MeshGpuFrame, reset_history: bool) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(meshes),
        fog_density: 0.0,
        reset_history,
        ..FrameScene::default()
    }
}

#[test]
fn pooled_frame_renders_like_its_flat_copy() {
    let Some(ctx) = test_support::gpu_context_or_skip("pooled_frame_renders_like_its_flat_copy") else {
        return;
    };
    let (world, cam_cell, mid_cell) = test_world();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let cam = test_camera(cam_cell);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("box_a", [0.85, 0.25, 0.2, 1.0], 0.6), false).unwrap();
    reg.add_mesh(static_sphere("sphere_b", 12, 16, [0.2, 0.75, 0.4, 1.0]), false).unwrap();
    reg.add_mesh(animated_sphere("anim_c", 10, 14, [0.25, 0.4, 0.9, 1.0]), false).unwrap();

    let placements = [
        MeshPlacement { mesh_id: "box_a", pose: Pose::new(mid_cell, 0.25, 0.55, 0.3), ..Default::default() },
        MeshPlacement { mesh_id: "sphere_b", pose: Pose::new(mid_cell, 0.75, 0.55, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "anim_c",
            pose: Pose::new(mid_cell, 0.5, 0.75, 0.2),
            anim_time: 0.4,
            ..Default::default()
        },
    ];
    let pooled = reg.build_gpu_frame(&world, &placements);
    let flat = pooled.to_flat();
    assert!(pooled.pool.is_some() && flat.pool.is_none());

    let mut r_pooled = test_support::renderer_for(&ctx, test_cfg());
    r_pooled.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img_pooled = r_pooled.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &pooled, true)).0;

    let mut r_flat = test_support::renderer_for(&ctx, test_cfg());
    r_flat.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img_flat = r_flat.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &flat, true)).0;

    assert_eq!(img_pooled, img_flat, "pooled frame must render byte-identically to its flat copy");
}

#[test]
fn pool_uploads_only_when_it_changes() {
    let Some(ctx) = test_support::gpu_context_or_skip("pool_uploads_only_when_it_changes") else {
        return;
    };
    let (world, cam_cell, mid_cell) = test_world();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let cam = test_camera(cam_cell);

    let mut reg = AssetRegistry::empty();
    let left_mesh = static_sphere("left_sphere", 5, 8, [0.85, 0.3, 0.2, 1.0]);
    let right_mesh = {
        let mut pb = PartBuilder::new(0);
        pb.add_tri(
            [[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0], [0.22, 0.0, 0.65]],
            [0.0, -1.0, 0.0],
            [0.2, 0.8, 0.4, 1.0],
            0.5,
            0.0,
        );
        pb.add_tri(
            [[-0.22, 0.0, 0.0], [0.22, 0.0, 0.65], [-0.22, 0.0, 0.65]],
            [0.0, -1.0, 0.0],
            [0.2, 0.8, 0.4, 1.0],
            0.5,
            0.0,
        );
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
        MeshAsset::finish("right_quad", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.65)
    };
    assert!(
        left_mesh.rest_bvh.tris.len() + right_mesh.rest_bvh.tris.len()
            <= left_mesh.rest_bvh.tris.len().next_power_of_two(),
        "second static mesh must fit inside frame 1's triangle buffer capacity"
    );
    assert!(
        left_mesh.rest_bvh.nodes.len() + right_mesh.rest_bvh.nodes.len()
            <= left_mesh.rest_bvh.nodes.len().next_power_of_two(),
        "second static mesh must fit inside frame 1's node buffer capacity"
    );
    let m1_idx = reg.add_mesh(left_mesh, false).unwrap();
    let m2_idx = reg.add_mesh(right_mesh, false).unwrap();

    let mut r = test_support::renderer_for(&ctx, test_cfg());
    r.upload_cells(&ctx.device, &ctx.queue, &cells);

    // Frames 1-3: identical placements -> one full pool upload, zero appends.
    let p1 =
        [MeshPlacement { mesh_id: "left_sphere", pose: Pose::new(mid_cell, 0.25, 0.55, 0.0), ..Default::default() }];
    let f1 = reg.build_gpu_frame(&world, &p1);
    for step in 0..3 {
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f1, step == 0));
    }
    let st3 = r.mesh_upload_stats();
    assert_eq!(st3.pool_full_uploads, 1);
    assert_eq!(st3.pool_append_uploads, 0);
    assert_eq!(st3.tail_bytes_last_frame, 0);
    drop(f1);

    // Frame 4: place a second static mesh -> incremental append upload (not full), and the new mesh is hit.
    let p4 = [
        MeshPlacement { mesh_id: "left_sphere", pose: Pose::new(mid_cell, 0.25, 0.55, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "right_quad", pose: Pose::new(mid_cell, 0.72, 0.55, 0.0), ..Default::default() },
    ];
    let f4 = reg.build_gpu_frame(&world, &p4);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f4, true));
    let st4 = r.mesh_upload_stats();
    assert_eq!(st4.pool_full_uploads, 1, "append must not trigger a full re-upload when capacity fits");
    assert_eq!(st4.pool_append_uploads, 1);

    let g4 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer frame 4");
    let saw_left = g4
        .samples
        .iter()
        .any(|s| s.mesh_hit().is_some_and(|(inst, _)| g4.instances[inst as usize].meta[0] == m1_idx as u32));
    let saw_right = g4
        .samples
        .iter()
        .any(|s| s.mesh_hit().is_some_and(|(inst, _)| g4.instances[inst as usize].meta[0] == m2_idx as u32));
    assert!(saw_left && saw_right, "both original and appended meshes must be hit in G-buffer");

    // Frame 5: hand-built frame (no pool) overwrites the pool region.
    let hand_mesh = static_sphere("hand_s", 6, 8, [0.9, 0.8, 0.2, 1.0]);
    let mut hand = MeshGpuFrame::new();
    let ft = hand.tri_count() as u32;
    let (root, count) = append_bvh_to_frame(&mut hand, &hand_mesh.rest_bvh);
    hand.instances.push(make_gpu_mesh_inst(
        mid_cell,
        [0.5, 0.55, 0.0],
        0.0,
        1.0,
        false,
        root,
        count,
        ft,
        hand_mesh.rest_bvh.aabb_min,
        hand_mesh.rest_bvh.aabb_max,
        0,
        0,
    ));
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &hand, true));

    // Frame 6: pooled frame of frame 4 again -> full upload #2, byte-identical to a fresh renderer.
    let img6 = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f4, true)).0;
    let st6 = r.mesh_upload_stats();
    assert_eq!(st6.pool_full_uploads, 2);

    let mut fresh = test_support::renderer_for(&ctx, test_cfg());
    fresh.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img_fresh = fresh.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f4, true)).0;
    assert_eq!(img6, img_fresh, "frame 6 after pool-less frame must match a fresh renderer");
}

#[test]
fn buffer_growth_reuploads_the_pool() {
    let Some(ctx) = test_support::gpu_context_or_skip("buffer_growth_reuploads_the_pool") else {
        return;
    };
    let (world, cam_cell, mid_cell) = test_world();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let cam = test_camera(cam_cell);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("small_box", [0.85, 0.3, 0.2, 1.0], 0.6), false).unwrap();
    reg.add_mesh(animated_sphere("big_anim", 32, 48, [0.2, 0.65, 0.9, 1.0]), false).unwrap();

    let mut r = test_support::renderer_for(&ctx, test_cfg());
    r.upload_cells(&ctx.device, &ctx.queue, &cells);

    // Frame 1: small pool only (12 triangles -> small buffer capacity).
    let p1 = [MeshPlacement { mesh_id: "small_box", pose: Pose::new(mid_cell, 0.3, 0.55, 0.0), ..Default::default() }];
    let f1 = reg.build_gpu_frame(&world, &p1);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f1, true));
    let before = r.mesh_upload_stats().pool_full_uploads;
    assert_eq!(before, 1);
    drop(f1);

    // Frame 2: adds a 3,072-triangle animated mesh so both node and tri buffers must grow.
    let p2 = [
        MeshPlacement { mesh_id: "small_box", pose: Pose::new(mid_cell, 0.3, 0.55, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "big_anim",
            pose: Pose::new(mid_cell, 0.7, 0.6, 0.0),
            anim_time: 0.3,
            ..Default::default()
        },
    ];
    let f2 = reg.build_gpu_frame(&world, &p2);
    let img2 = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f2, true)).0;
    let after = r.mesh_upload_stats().pool_full_uploads;
    assert_eq!(after, before + 1, "buffer growth must re-upload the pool from index 0");

    let mut fresh = test_support::renderer_for(&ctx, test_cfg());
    fresh.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img_fresh = fresh.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &f2, true)).0;
    assert_eq!(img2, img_fresh, "post-growth frame must match a fresh renderer");
}

#[test]
fn split_screen_renderers_share_a_registry() {
    let Some(ctx) = test_support::gpu_context_or_skip("split_screen_renderers_share_a_registry") else {
        return;
    };
    let (world, cam_cell, mid_cell) = test_world();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let cam_a = test_camera(cam_cell);
    let cam_b = Camera { pos: [0.35, 0.25, 0.6], yaw: std::f32::consts::FRAC_PI_2 - 0.15, ..cam_a };

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("s_box", [0.8, 0.3, 0.25, 1.0], 0.6), false).unwrap();
    reg.add_mesh(static_sphere("s_sphere", 10, 14, [0.25, 0.7, 0.85, 1.0]), false).unwrap();

    let placements = [
        MeshPlacement { mesh_id: "s_box", pose: Pose::new(mid_cell, 0.3, 0.55, 0.2), ..Default::default() },
        MeshPlacement { mesh_id: "s_sphere", pose: Pose::new(mid_cell, 0.7, 0.6, 0.0), ..Default::default() },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);

    let mut r_a = test_support::renderer_for(&ctx, test_cfg());
    let mut r_b = test_support::renderer_for(&ctx, test_cfg());
    r_a.upload_cells(&ctx.device, &ctx.queue, &cells);
    r_b.upload_cells(&ctx.device, &ctx.queue, &cells);

    let mut last_a = Vec::new();
    let mut last_b = Vec::new();
    for step in 0..3 {
        let reset = step == 0;
        last_a = r_a.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam_a, &frame, reset)).0;
        last_b = r_b.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam_b, &frame, reset)).0;
    }
    assert_eq!(r_a.mesh_upload_stats().pool_full_uploads, 1);
    assert_eq!(r_b.mesh_upload_stats().pool_full_uploads, 1);

    let mut solo_a = test_support::renderer_for(&ctx, test_cfg());
    let mut solo_b = test_support::renderer_for(&ctx, test_cfg());
    solo_a.upload_cells(&ctx.device, &ctx.queue, &cells);
    solo_b.upload_cells(&ctx.device, &ctx.queue, &cells);
    let mut exp_a = Vec::new();
    let mut exp_b = Vec::new();
    for step in 0..3 {
        let reset = step == 0;
        exp_a = solo_a.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam_a, &frame, reset)).0;
        exp_b = solo_b.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam_b, &frame, reset)).0;
    }
    assert_eq!(last_a, exp_a);
    assert_eq!(last_b, exp_b);
}

/// Synthetic `side * side` panel BVH (matches `issue_69_big_frame`).
fn panel_bvh(side: usize) -> BuiltBvh {
    let d = 0.5 / side as f32;
    let mut tris = Vec::with_capacity(side * side);
    for iz in 0..side {
        for ix in 0..side {
            tris.push(GpuMeshTri {
                v0: [-0.25 + ix as f32 * d, 0.0, 0.2 + iz as f32 * d],
                tex_layer: NO_MESH_TEX,
                e1: [d, 0.0, 0.0],
                rgba: 0xFF30_80E0,
                e2: [0.0, 0.0, d],
                ..GpuMeshTri::zeroed()
            });
        }
    }
    build_bvh(&tris)
}

#[test]
fn frame_over_the_cap_still_trims() {
    let ctx = match create_headless_context_with_storage_limit(BackendPreference::Auto, DEFAULT_BINDING) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    assert_eq!(ctx.device.limits().max_storage_buffer_binding_size, DEFAULT_BINDING);

    let (world, cam_cell, mid_cell) = test_world();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let cam = test_camera(cam_cell);

    let small_mesh = static_box("small_kept", [0.9, 0.3, 0.2, 1.0], 0.65);
    // 128 MiB / 96 B = 1,398,101 triangles fit. Build a 1,440,000-tri BVH (1200 * 1200) so the
    // pool's second entry exceeds the 128 MiB cap while staying well within MAX_FRAME_TRIS (16 M).
    let big_bvh = panel_bvh(1200);
    assert_eq!(big_bvh.tris.len(), 1_440_000);

    let mut pool = MeshPool::new();
    let e_small = pool.insert(0, &small_mesh.rest_bvh).expect("insert small mesh");
    let e_big = pool.insert(1, &big_bvh).expect("insert big mesh");

    let mut frame = MeshGpuFrame { pool: Some(Arc::new(pool)), ..MeshGpuFrame::new() };
    frame.instances.push(make_gpu_mesh_inst(
        mid_cell,
        [0.5, 0.55, 0.0],
        0.0,
        1.0,
        false,
        e_small.root,
        e_small.node_count,
        e_small.first_tri,
        e_small.aabb_min,
        e_small.aabb_max,
        0,
        0,
    ));
    frame.instances.push(make_gpu_mesh_inst(
        mid_cell,
        [0.8, 0.7, 0.0],
        0.0,
        0.5,
        false,
        e_big.root,
        e_big.node_count,
        e_big.first_tri,
        e_big.aabb_min,
        e_big.aabb_max,
        1,
        0,
    ));

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, test_cfg());
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, &frame, true));
    let dropped = r.dropped_mesh_instances();
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let err = pollster::block_on(scope.pop());

    assert!(err.is_none(), "wgpu validation error: {}", err.map(|e| e.to_string()).unwrap_or_default());
    assert_eq!(dropped, 1, "big mesh over the cap must be dropped");
    let small_px = g
        .samples
        .iter()
        .filter(|s| s.mesh_hit().is_some_and(|(inst, _)| g.instances[inst as usize].meta[0] == 0))
        .count();
    assert!(small_px > 50, "small mesh inside the cap must still be drawn, got {small_px} px");
}
