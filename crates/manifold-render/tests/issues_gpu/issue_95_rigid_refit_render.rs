//! Issue 95: node-animated (rigid) meshes are refit against a topology built from an earlier pose
//! of their clip instead of being rebuilt with the SAH for every pose. A refit frame must look the
//! same as a rebuilt one; `rigid_refit_traversal_cost` (ignored) times both on the GPU at the
//! poses where the CPU walk in `manifold-assets/tests/issues/issue_95_rigid_refit_traversal.rs` found a
//! refit costliest.

use std::path::Path;
use std::time::Instant;

use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::math::quat_from_axis_angle;
use manifold_assets::{
    AnimChannel, AnimationClip, BuiltBvh, ChannelValues, CoordSpace, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder,
    append_bvh_to_frame, build_bvh, load_gltf_path, refit_bvh_from,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, LevelMeta, World};
use manifold_render::{DebugView, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode, test_support};

/// Six box limbs of 108 triangles on their own nodes, swinging by up to 1.5 rad (clip 0, 2 s).
fn swinging_figure() -> MeshAsset {
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let mut nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], q_id, [1.0; 3])];
    let mut parts = Vec::new();
    let mut swing = Vec::new();
    for l in 0..6usize {
        let a = l as f32 / 6.0 * std::f32::consts::TAU;
        let home = [0.3 * a.cos(), 0.3 * a.sin(), 0.2 + 0.1 * l as f32];
        nodes.push(MeshNode::from_trs(format!("limb{l}"), Some(0), home, q_id, [1.0; 3]));
        let mut pb = PartBuilder::new(l + 1);
        for i in 0..3 {
            for j in 0..3 {
                let lo = [-0.1 + i as f32 * 0.2 / 3.0, -0.1 + j as f32 * 0.2 / 3.0, 0.0];
                pb.add_box(lo, [lo[0] + 0.2 / 3.0, lo[1] + 0.2 / 3.0, 0.3], [0.8, 0.6, 0.5, 1.0], 0.6, 0.0);
            }
        }
        parts.push(pb.finish());
        let axis = if l % 2 == 0 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        swing.push(AnimChannel::linear(
            l + 1,
            vec![0.0, 0.5, 1.5, 2.0],
            ChannelValues::Rotation(vec![
                q_id,
                quat_from_axis_angle(axis, 1.5),
                quat_from_axis_angle(axis, -1.5),
                q_id,
            ]),
        ));
    }
    MeshAsset::finish_full(
        "swinging_figure",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        vec![AnimationClip::named("swing", 2.0, swing)],
        vec![],
        1.0,
    )
}

fn starter_mesh(id: &str) -> MeshAsset {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../assets/meshes/{id}.glb"));
    load_gltf_path(id, &path, 1.0).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// What the frame builder holds for clip 0 at `time`: its topology was the SAH build of the pose
/// at `topology_time`, refit to this pose.
fn refit_and_rebuilt(mesh: &MeshAsset, topology_time: f32, time: f32) -> (BuiltBvh, BuiltBvh) {
    let topology = build_bvh(&mesh.posed_triangles(0, topology_time));
    let posed = mesh.posed_triangles(0, time);
    let refit = refit_bvh_from(&topology, &posed, f32::INFINITY).expect("refit the pose");
    (refit, build_bvh(&posed))
}

fn room() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let mid = room.at(1, 1);
    (b.finish(LevelMeta::default()), mid)
}

/// A camera half a cell in front of the figure, which then fills most of the view.
fn close_camera(cell: CellId) -> Camera {
    Camera {
        cell,
        pos: [0.5, 0.05, 0.45],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.05,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    }
}

fn frame_with_bvh(cell: CellId, bvh: &BuiltBvh) -> MeshGpuFrame {
    let mut f = MeshGpuFrame::new();
    let ft = f.tri_count() as u32;
    let (root, count) = append_bvh_to_frame(&mut f, bvh);
    f.instances.push(make_gpu_mesh_inst(
        cell,
        [0.5, 0.55, 0.05],
        std::f32::consts::FRAC_PI_2,
        0.8,
        false,
        root,
        count,
        ft,
        bvh.aabb_min,
        bvh.aabb_max,
        0,
        0,
    ));
    f
}

#[test]
fn a_refit_rigid_figure_looks_like_a_rebuilt_one() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = test_support::gpu_context_or_skip("a_refit_rigid_figure_looks_like_a_rebuilt_one") else {
        return;
    };
    let (world, mid) = room();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let (refit, rebuilt) = refit_and_rebuilt(&swinging_figure(), 0.5, 0.98);
    assert_ne!(refit.nodes, rebuilt.nodes, "the two trees differ");
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let render = |frame: &MeshGpuFrame| {
        let mut r = test_support::renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        let scene = FrameScene {
            world: Some(&world),
            camera: close_camera(mid),
            meshes: Some(frame),
            fog_density: 0.0,
            reset_history: true,
            ..Default::default()
        };
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
    };
    let a = render(&frame_with_bvh(mid, &refit));
    let b = render(&frame_with_bvh(mid, &rebuilt));
    let px = a.len() / 4;
    let equal = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x == y).count();
    let abs_sum: u64 = a.iter().zip(&b).map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64).sum();
    let mad = abs_sum as f64 / (px * 4) as f64 / 255.0;
    assert!(equal as f64 >= 0.999 * px as f64, "equal pixels {equal}/{px}");
    assert!(mad < 0.5 / 255.0, "MAD {mad:.6}");
}

/// `cargo test -p manifold-render --release --test issues_gpu issue_95_rigid_refit_render -- --ignored --nocapture`
#[test]
#[ignore = "GPU traversal timing benchmark; run with --release -- --ignored --nocapture"]
fn rigid_refit_traversal_cost() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = test_support::gpu_context_or_skip("rigid_refit_traversal_cost") else {
        return;
    };
    let (world, mid) = room();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    // (figure, topology time, pose time): the costliest refits the CPU walk found.
    let cases = [
        ("swinging figure, 1.5 rad", swinging_figure(), 0.5, 0.98),
        ("npc_guard", starter_mesh("npc_guard"), 0.5, 0.75),
        ("mech_walker", starter_mesh("mech_walker"), 3.0, 5.0),
    ];
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            shading,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (1280, 720),
            debug_view: DebugView::None,
            ..RenderConfig::default()
        };
        let mut r = test_support::renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        let mut measure = |frame: &MeshGpuFrame| -> f64 {
            let scene = FrameScene {
                world: Some(&world),
                camera: close_camera(mid),
                meshes: Some(frame),
                fog_density: 0.0,
                reset_history: true,
                ..Default::default()
            };
            for _ in 0..10 {
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            }
            let mut ms: Vec<f64> = (0..60)
                .map(|_| {
                    let t0 = Instant::now();
                    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                    t0.elapsed().as_secs_f64() * 1000.0
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        };
        for (label, mesh, topology_time, time) in &cases {
            let (refit, rebuilt) = refit_and_rebuilt(mesh, *topology_time, *time);
            // Interleaved, so drift on a shared GPU hits both alike.
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for _ in 0..3 {
                b.push(measure(&frame_with_bvh(mid, &rebuilt)));
                a.push(measure(&frame_with_bvh(mid, &refit)));
            }
            a.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            eprintln!(
                "issue 95 rigid refit traversal cost (1280x720 High, {}), {label}: rebuilt={:.3} ms, refit={:.3} ms, \
                 ratio={:.3}x",
                shading.name(),
                b[1],
                a[1],
                a[1] / b[1]
            );
        }
    }
}
