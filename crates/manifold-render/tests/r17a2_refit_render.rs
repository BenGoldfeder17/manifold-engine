//! R17a2: GPU visual equivalence and traversal-cost comparison between refit and SAH-rebuilt BVHs.

use std::time::Instant;

use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{MAT4_IDENTITY, pack_rgba_f32, pack_rough_emit, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, BuiltBvh, ChannelValues, CoordSpace, MAX_SKIN_INFLUENCES, MeshAsset, MeshGpuFrame,
    MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, PartSkin, Skin, append_bvh_to_frame, build_bvh, refit_bvh_from,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, LevelMeta, World};
use manifold_render::{DebugView, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode, test_support};

fn skinned_tube() -> MeshAsset {
    let rings = 100usize;
    let sectors = 150usize;
    let n_joints = 24usize;
    let length = 4.0f32;
    let radius = 0.2f32;

    let mut vertices = Vec::with_capacity(rings * sectors);
    let mut tris = Vec::with_capacity((rings - 1) * sectors * 2);
    let mut joints_attr: Vec<[u16; MAX_SKIN_INFLUENCES]> = Vec::with_capacity(rings * sectors);
    let mut weights_attr: Vec<[f32; MAX_SKIN_INFLUENCES]> = Vec::with_capacity(rings * sectors);
    let color = [0.65, 0.72, 0.85, 1.0];
    let rgba = pack_rgba_f32(color);
    let rough_emit = pack_rough_emit(0.45, 0.0);

    for r in 0..rings {
        let frac = r as f32 / (rings - 1) as f32;
        let z = frac * length;
        let jf = frac * (n_joints - 1) as f32;
        let j0 = (jf.floor() as usize).min(n_joints - 1);
        let j1 = (j0 + 1).min(n_joints - 1);
        let w1 = jf - j0 as f32;
        let w0 = 1.0 - w1;
        for s in 0..sectors {
            let ang = (s as f32 / sectors as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            vertices.push(MeshVertex {
                pos: [radius * ca, radius * sa, z],
                normal: [ca, sa, 0.0],
                uv: [s as f32 / sectors as f32, frac],
                color,
            });
            joints_attr.push([j0 as u16, j1 as u16, 0, 0]);
            weights_attr.push([w0, w1, 0.0, 0.0]);
        }
    }
    for r in 0..(rings - 1) {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = (r * sectors + s) as u32;
            let b = (r * sectors + s1) as u32;
            let c = ((r + 1) * sectors + s1) as u32;
            let d = ((r + 1) * sectors + s) as u32;
            tris.push(StaticTri {
                indices: [a, b, c],
                tex_layer: NO_MESH_TEX,
                rgba,
                rough_emit,
                metallic: 0.0,
                alpha_cutoff: 0.0,
            });
            tris.push(StaticTri {
                indices: [a, c, d],
                tex_layer: NO_MESH_TEX,
                rgba,
                rough_emit,
                metallic: 0.0,
                alpha_cutoff: 0.0,
            });
        }
    }
    let part = MeshPart { node_idx: 0, vertices, tris, surface: PartSurface::default() };

    let dz = length / (n_joints - 1) as f32;
    let q_step = quat_from_axis_angle([1.0, 0.0, 0.0], 3.75_f32.to_radians());
    let mut nodes = Vec::with_capacity(n_joints);
    let mut ibms = Vec::with_capacity(n_joints);
    let mut channels = Vec::with_capacity(n_joints);
    for j in 0..n_joints {
        let parent = if j == 0 { None } else { Some(j - 1) };
        let tr = if j == 0 { [0.0; 3] } else { [0.0, 0.0, dz] };
        nodes.push(MeshNode::from_trs(format!("j{j}"), parent, tr, [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        let mut ibm = MAT4_IDENTITY;
        ibm[3][2] = -(j as f32 * dz);
        ibms.push(ibm);
        channels.push(AnimChannel::linear(
            j,
            vec![0.0, 1.0, 2.0],
            ChannelValues::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q_step, [0.0, 0.0, 0.0, 1.0]]),
        ));
    }
    let clip = AnimationClip::named("curl", 2.0, channels);
    MeshAsset::finish_full_with_options(
        "curl_tube",
        "bench",
        "bench",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![clip],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_skin(MeshSkin {
        skins: vec![Skin { name: "tube_skin".into(), joints: (0..n_joints).collect(), inverse_bind: ibms }],
        parts: vec![Some(PartSkin { skin: 0, joints: joints_attr, weights: weights_attr })],
        notes: vec![],
    })
    .expect("attach tube skin")
}

fn room_and_camera() -> (World, CellId, Camera) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let mid = room.at(1, 1);
    let cam = Camera {
        cell: room.at(1, 0),
        pos: [0.5, 0.15, 0.65],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    (b.finish(LevelMeta::default()), mid, cam)
}

fn frame_with_bvh(cell: CellId, bvh: &BuiltBvh) -> MeshGpuFrame {
    let mut f = MeshGpuFrame::new();
    let ft = f.tri_count() as u32;
    let (root, count) = append_bvh_to_frame(&mut f, bvh);
    f.instances.push(make_gpu_mesh_inst(
        cell,
        [0.5, 0.55, 0.05],
        std::f32::consts::FRAC_PI_2,
        0.28,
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
fn refit_and_rebuilt_frames_look_the_same() {
    let Some(ctx) = test_support::gpu_context_or_skip("refit_and_rebuilt_frames_look_the_same") else {
        return;
    };
    let (world, mid, cam) = room_and_camera();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    let tube = skinned_tube();
    let posed = tube.posed_triangles(0, 0.8);
    let refit_bvh = refit_bvh_from(&tube.rest_bvh, &posed, f32::INFINITY).expect("refit tube");
    let rebuilt_bvh = build_bvh(&posed);

    let f_refit = frame_with_bvh(mid, &refit_bvh);
    let f_rebuilt = frame_with_bvh(mid, &rebuilt_bvh);

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r1 = test_support::renderer_for(&ctx, cfg);
    r1.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img1 = r1
        .render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&f_refit),
                fog_density: 0.0,
                reset_history: true,
                ..Default::default()
            },
        )
        .0;

    let mut r2 = test_support::renderer_for(&ctx, cfg);
    r2.upload_cells(&ctx.device, &ctx.queue, &cells);
    let img2 = r2
        .render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&f_rebuilt),
                fog_density: 0.0,
                reset_history: true,
                ..Default::default()
            },
        )
        .0;

    let px_count = (256 * 144) as usize;
    let mut equal_px = 0usize;
    let mut abs_sum = 0u64;
    for (a, b) in img1.as_chunks::<4>().0.iter().zip(img2.as_chunks::<4>().0) {
        if a == b {
            equal_px += 1;
        }
        for c in 0..3 {
            abs_sum += (a[c] as i32 - b[c] as i32).unsigned_abs() as u64;
        }
    }
    let eq_frac = equal_px as f64 / px_count as f64;
    let mad = abs_sum as f64 / (px_count * 3) as f64 / 255.0;
    assert!(eq_frac >= 0.999, "equal pixels {equal_px}/{px_count} ({:.4}% < 99.9%)", eq_frac * 100.0);
    assert!(mad < 0.5 / 255.0, "MAD {mad:.6} >= 0.5/255");
}

#[test]
#[ignore = "GPU traversal timing benchmark; run with --release -- --ignored --nocapture"]
fn refit_traversal_cost() {
    let Some(ctx) = test_support::gpu_context_or_skip("refit_traversal_cost") else {
        return;
    };
    let (world, mid, _cam) = room_and_camera();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
    // Close camera so the curled tube fills the viewport.
    let cam = Camera {
        cell: mid,
        pos: [0.5, 0.05, 0.55],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.05,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };
    let tube = skinned_tube();
    let posed = tube.posed_triangles(0, 1.0);
    let refit_bvh = refit_bvh_from(&tube.rest_bvh, &posed, f32::INFINITY).expect("refit extreme pose");
    let rebuilt_bvh = build_bvh(&posed);
    let f_refit = frame_with_bvh(mid, &refit_bvh);
    let f_rebuilt = frame_with_bvh(mid, &rebuilt_bvh);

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
        if shading == ShadingModel::Physical {
            let _ = r.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags);
        }
        r.upload_cells(&ctx.device, &ctx.queue, &cells);

        let measure = |r: &mut manifold_render::Renderer, frame: &MeshGpuFrame| -> f64 {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(frame),
                fog_density: 0.0,
                reset_history: true,
                ..Default::default()
            };
            for _ in 0..10 {
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            }
            let mut ms = Vec::with_capacity(60);
            for _ in 0..60 {
                let t0 = Instant::now();
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        };

        let ms_rebuilt = measure(&mut r, &f_rebuilt);
        let ms_refit = measure(&mut r, &f_refit);
        eprintln!(
            "R17a2 refit_traversal_cost (1280x720 High, {}): rebuilt={ms_rebuilt:.3} ms, refit={ms_refit:.3} ms, ratio={:.3}x",
            shading.name(),
            ms_refit / ms_rebuilt
        );
    }
}
