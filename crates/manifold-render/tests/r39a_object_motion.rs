//! GPU tests for R39a: rigid mesh object motion vectors across same-cell, rotated-portal,
//! mirrored-portal, reset/untracked fallback, physical TSR ghosting reduction, and memory reporting.

use manifold_assets::math::MAT4_IDENTITY;
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder, invert_c2l, starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::EYE;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::topo::{Xf, find_relative_xf};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, DynamicLightInput, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer,
    ShadingModel, UpscaleMode,
};
use std::f32::consts::FRAC_PI_2;

const W: u32 = 192;
const H: u32 = 108;

/// 3-room non-Euclidean world:
/// - `a` (3x3, cells 0..9)
/// - `b` (3x3, cells 9..18): `a` east (offset 1) -> `b` south (offset 1) => 90-degree rotated portal
/// - `c` (3x3, cells 18..27): `a` north (offset 1) -> `c` south (offset 1), `flip = true` => mirrored portal
const PORTAL_WORLD_TOML: &str = r#"
name = "r39a_portals"
geometry_mode = "non_euclidean"
fog_density = 0.0

[spawn]
room = "a"
x = 1.5
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "a"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[rooms]]
id = "b"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[rooms]]
id = "c"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
light_every = 1

[[connections]]
from_room = "a"
from_side = "east"
from_offset = 1
to_room = "b"
to_side = "south"
to_offset = 1
kind = "open"

[[connections]]
from_room = "a"
from_side = "north"
from_offset = 1
to_room = "c"
to_side = "south"
to_offset = 1
kind = "open"
flip = true
"#;

const DARK_ROOM_TOML: &str = r#"
name = "r39a_dark_room"
geometry_mode = "euclidean"
fog_density = 0.0

[spawn]
room = "a"
x = 1.5
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "a"
width = 4
depth = 4
floor_mat = "slate"
wall_mat = "slate"
ceil_mat = "slate"
light_every = 0
"#;

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode {
        name: "root".into(),
        parent: None,
        children: Vec::new(),
        translation: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        base_matrix: Some(MAT4_IDENTITY),
    }]
}

fn make_box_registry(id: &str, half: f32, height: f32, emit: f32) -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    // Two-tone box so interior motion and edges both have high contrast.
    pb.add_box([-half, -half, 0.0], [half, 0.0, height], [0.95, 0.85, 0.20, 1.0], 0.5, emit);
    pb.add_box([-half, 0.0, 0.0], [half, half, height], [0.15, 0.55, 0.98, 1.0], 0.5, emit);
    let asset = MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        height,
    );
    reg.add_mesh(asset, false).expect("add test box");
    reg
}

fn portal_world() -> World {
    LevelBlueprint::from_toml_str(PORTAL_WORLD_TOML).and_then(|b| b.compile()).expect("portal world compiles")
}

fn dark_room_world() -> World {
    LevelBlueprint::from_toml_str(DARK_ROOM_TOML).and_then(|b| b.compile()).expect("dark room compiles")
}

fn make_renderer(ctx: &GpuContext, world: &World, shading: ShadingModel, upscale_mode: UpscaleMode) -> Renderer {
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Low,
        upscale_mode,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.45)));
    r
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn xformed_prev_cam(world: &World, prev: Camera, cur: Camera) -> Camera {
    let xf = if prev.cell == cur.cell {
        Xf::IDENTITY
    } else {
        find_relative_xf(world, prev.cell, cur.cell, 4).expect("prev->cur relative xf")
    };
    Camera { cell: cur.cell, pos: xf.point3(prev.pos), yaw: xf.yaw(prev.yaw), mirror: prev.mirror ^ xf.mirror, ..prev }
}

fn cur_primary_dir(cam: &Camera, x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let aspect = w as f32 / h as f32;
    let ndc_x = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
    cam.ray(ndc_x, ndc_y, aspect)
}

/// Apply `delta_cell` from `hit_cell`'s chart into `cam_cell`'s chart using `xf_hit_to_cam`,
/// then project `unfolded_hit + delta_cam` into `prev_cam` to obtain analytic `prev_uv - cur_uv`.
#[allow(clippy::too_many_arguments)]
fn analytic_mesh_motion(
    world: &World,
    prev_cam: Camera,
    cur_cam: Camera,
    x: u32,
    y: u32,
    s: &GBufferSample,
    cur_inst: &manifold_assets::GpuMeshInst,
    prev_inst: &manifold_assets::GpuMeshInst,
    xf_hit_to_cam: Xf,
) -> Option<[f32; 2]> {
    let p_local = [
        cur_inst.c2l_row0[0] * s.pos[0]
            + cur_inst.c2l_row0[1] * s.pos[1]
            + cur_inst.c2l_row0[2] * s.pos[2]
            + cur_inst.c2l_row0[3],
        cur_inst.c2l_row1[0] * s.pos[0]
            + cur_inst.c2l_row1[1] * s.pos[1]
            + cur_inst.c2l_row1[2] * s.pos[2]
            + cur_inst.c2l_row1[3],
        cur_inst.c2l_row2[0] * s.pos[0]
            + cur_inst.c2l_row2[1] * s.pos[1]
            + cur_inst.c2l_row2[2] * s.pos[2]
            + cur_inst.c2l_row2[3],
    ];
    let prev_l2c = invert_c2l(prev_inst)?;
    let prev_cell_pos = [
        prev_l2c[0][0] * p_local[0] + prev_l2c[0][1] * p_local[1] + prev_l2c[0][2] * p_local[2] + prev_l2c[0][3],
        prev_l2c[1][0] * p_local[0] + prev_l2c[1][1] * p_local[1] + prev_l2c[1][2] * p_local[2] + prev_l2c[1][3],
        prev_l2c[2][0] * p_local[0] + prev_l2c[2][1] * p_local[1] + prev_l2c[2][2] * p_local[2] + prev_l2c[2][3],
    ];
    let cur_in_cam = xf_hit_to_cam.point3(s.pos);
    let prev_in_cam = xf_hit_to_cam.point3(prev_cell_pos);
    let delta_cam = [
        prev_in_cam[0] - cur_in_cam[0],
        prev_in_cam[1] - cur_in_cam[1],
        prev_in_cam[2] - cur_in_cam[2],
    ];

    let dir = cur_primary_dir(&cur_cam, x, y, W, H);
    let unfolded_prev = [
        cur_cam.pos[0] + dir[0] * s.t + delta_cam[0],
        cur_cam.pos[1] + dir[1] * s.t + delta_cam[1],
        cur_cam.pos[2] + dir[2] * s.t + delta_cam[2],
    ];
    let pcam = xformed_prev_cam(world, prev_cam, cur_cam);
    let (pf, pr, pu) = pcam.basis();
    let rel = [
        unfolded_prev[0] - pcam.pos[0],
        unfolded_prev[1] - pcam.pos[1],
        unfolded_prev[2] - pcam.pos[2],
    ];
    let pz = dot3(rel, pf);
    if pz <= 1.0e-3 {
        return None;
    }
    let tan_half = (pcam.fov_y * 0.5).tan().max(1.0e-4);
    let aspect = (W as f32 / H as f32).max(1.0e-4);
    let ndc_x = dot3(rel, pr) / (pz * tan_half * aspect);
    let ndc_y = dot3(rel, pu) / (pz * tan_half);
    let prev_uv = [0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y)];
    let cur_uv = [(x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32];
    Some([prev_uv[0] - cur_uv[0], prev_uv[1] - cur_uv[1]])
}

fn run_rigid_motion_suite(ctx: &GpuContext, shading: ShadingModel) {
    let world = portal_world();
    let reg = make_box_registry("mv_box", 0.14, 0.34, 0.0);

    // Four scenarios:
    // 1. Literally same cell (portal_steps == 0): camera and box both in cell 4.
    // 2. Rotated portal (90 deg): camera at a(2, 1) = cell 5 looking east (+X) through portal into b(1, 0) = cell 10.
    // 3. Mirrored portal (flip = true): camera at a(1, 2) = cell 7 looking north (+Y) through mirrored portal into c(1, 0) = cell 19.
    // 4. Simultaneous moving camera + translating & rotating box through rotated portal.
    let scenarios = [
        (
            "same_cell",
            Camera {
                cell: 4,
                pos: [0.06, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.25,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Camera {
                cell: 4,
                pos: [0.06, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.25,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(4, 0.72, 0.56, 0.10),
            Pose::new(4, 0.70, 0.44, 0.42),
            0.08f32,
            0.12f32,
        ),
        (
            "rotated_portal",
            Camera {
                cell: 5,
                pos: [0.40, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.15,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Camera {
                cell: 5,
                pos: [0.40, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.15,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(10, 0.45, 0.55, 0.20),
            Pose::new(10, 0.57, 0.52, 0.58),
            0.10f32,
            0.14f32,
        ),
        (
            "mirrored_portal",
            Camera {
                cell: 7,
                pos: [0.50, 0.40, EYE],
                yaw: FRAC_PI_2,
                pitch: -0.15,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Camera {
                cell: 7,
                pos: [0.50, 0.40, EYE],
                yaw: FRAC_PI_2,
                pitch: -0.15,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(19, 0.45, 0.55, -0.15),
            Pose::new(19, 0.58, 0.50, 0.30),
            0.10f32,
            0.15f32,
        ),
        (
            "moving_cam_plus_rotated_portal",
            Camera {
                cell: 5,
                pos: [0.38, 0.48, EYE],
                yaw: 0.0,
                pitch: -0.15,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Camera {
                cell: 5,
                pos: [0.43, 0.53, EYE],
                yaw: 0.04,
                pitch: -0.14,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(10, 0.46, 0.55, 0.15),
            Pose::new(10, 0.56, 0.51, 0.50),
            0.10f32,
            0.13f32,
        ),
    ];

    for (label, cam0, cam1, pose0, pose1, z0, z1) in scenarios {
        let mut r = make_renderer(ctx, &world, shading, UpscaleMode::Bilinear);
        let f0 = reg.build_gpu_frame(
            &world,
            &[MeshPlacement { mesh_id: "mv_box", pose: pose0, z_offset: z0, motion_key: 77, ..Default::default() }],
        );
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam0,
                meshes: Some(&f0),
                fog_density: 0.0,
                post: manual_exposure(9.0),
                reset_history: true,
                ..FrameScene::default()
            },
        );
        let g0 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer 0");

        let f1 = reg.build_gpu_frame(
            &world,
            &[MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: z1, motion_key: 77, ..Default::default() }],
        );
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam1,
                meshes: Some(&f1),
                fog_density: 0.0,
                post: manual_exposure(9.0),
                reset_history: false,
                ..FrameScene::default()
            },
        );
        let g1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer 1");

        let mut checked = 0usize;
        let mut portal_hits = 0usize;
        let mut max_err_px = 0.0f32;
        let mut max_mag_px = 0.0f32;

        for y in 0..H {
            for x in 0..W {
                let s = g1.at(x, y);
                let Some((inst_idx, _)) = s.mesh_hit() else {
                    continue;
                };
                let cur_inst = &g1.instances[inst_idx as usize];
                let prev_inst = g0
                    .instances
                    .iter()
                    .find(|pi| pi.cell == cur_inst.cell && pi.meta[0] == cur_inst.meta[0])
                    .expect("previous copy in hit cell");
                let xf = if s.cell == cam1.cell {
                    Xf::IDENTITY
                } else {
                    find_relative_xf(&world, s.cell, cam1.cell, 4).expect("hit->cam relative xf")
                };
                let Some(expected) = analytic_mesh_motion(&world, cam0, cam1, x, y, s, cur_inst, prev_inst, xf) else {
                    continue;
                };
                let ex = (s.motion[0] - expected[0]) * W as f32;
                let ey = (s.motion[1] - expected[1]) * H as f32;
                let err_px = ex.hypot(ey);
                let mag_px = (s.motion[0] * W as f32).hypot(s.motion[1] * H as f32);
                max_err_px = max_err_px.max(err_px);
                max_mag_px = max_mag_px.max(mag_px);
                if s.portal_steps >= 1 {
                    portal_hits += 1;
                }
                checked += 1;
            }
        }
        assert!(checked >= 100, "{shading:?}/{label}: expected at least 100 mesh hits, got {checked}");
        if label.contains("portal") {
            assert!(portal_hits >= 50, "{shading:?}/{label}: expected portal mesh hits, got {portal_hits}");
        }
        assert!(
            max_mag_px >= 4.0,
            "{shading:?}/{label}: expected non-trivial object motion >= 4 px, got {max_mag_px:.2}"
        );
        assert!(
            max_err_px < 1.0,
            "{shading:?}/{label}: object motion max error {max_err_px:.4} px >= 1.0 px (checked={checked})"
        );
        eprintln!(
            "r39a {shading:?}/{label}: checked={checked} portal_hits={portal_hits} max_mag={max_mag_px:.2}px max_err={max_err_px:.4}px"
        );
    }
}

#[test]
fn rigid_motion_matches_analytic_in_stylised_and_physical() {
    if let Some(ctx) = gpu_context_or_skip("r39a_rigid_motion_stylised") {
        run_rigid_motion_suite(&ctx, ShadingModel::Stylised);
    }
    if let Some(ctx) = physical_context_or_skip("r39a_rigid_motion_physical") {
        run_rigid_motion_suite(&ctx, ShadingModel::Physical);
    }
}

#[test]
fn untracked_static_reset_and_cell_jump_match_camera_motion_bit_for_bit() {
    let Some(ctx) = gpu_context_or_skip("r39a_fallback_bit_exact") else {
        return;
    };
    let world = portal_world();
    let reg = make_box_registry("mv_box", 0.14, 0.34, 0.0);

    let cam0 = Camera {
        cell: 3,
        pos: [0.30, 0.50, EYE],
        yaw: 0.0,
        pitch: -0.15,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam1 = Camera {
        cell: 3,
        pos: [0.35, 0.54, EYE],
        yaw: 0.03,
        pitch: -0.15,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose0 = Pose::new(4, 0.55, 0.55, 0.10);
    let pose1 = Pose::new(4, 0.50, 0.42, 0.45);

    let render_pair = |p0: MeshPlacement<'_>, p1: MeshPlacement<'_>, reset1: bool| -> Vec<[u32; 2]> {
        let mut r = make_renderer(&ctx, &world, ShadingModel::Stylised, UpscaleMode::Bilinear);
        let f0 = reg.build_gpu_frame(&world, &[p0]);
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam0,
                meshes: Some(&f0),
                fog_density: 0.0,
                reset_history: true,
                ..FrameScene::default()
            },
        );
        let f1 = reg.build_gpu_frame(&world, &[p1]);
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam1,
                meshes: Some(&f1),
                fog_density: 0.0,
                reset_history: reset1,
                ..FrameScene::default()
            },
        );
        let g1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer 1");
        let mesh_hits = g1.samples.iter().filter(|s| s.surf == GBufferSample::SURF_MESH).count();
        assert!(mesh_hits >= 100, "expected >= 100 mesh hits, got {mesh_hits}");
        g1.samples.iter().map(|s| [s.motion[0].to_bits(), s.motion[1].to_bits()]).collect()
    };

    // Baseline: moving box with motion_key == 0 (pure camera motion).
    let baseline = render_pair(
        MeshPlacement { mesh_id: "mv_box", pose: pose0, z_offset: 0.10, motion_key: 0, ..Default::default() },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 0, ..Default::default() },
        false,
    );

    // 1. Stationary mesh with motion_key != 0 vs motion_key == 0 (same pose1 on both frames).
    let static_untracked = render_pair(
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 0, ..Default::default() },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 0, ..Default::default() },
        false,
    );
    let static_tracked = render_pair(
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 55, ..Default::default() },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 55, ..Default::default() },
        false,
    );
    assert_eq!(static_tracked, static_untracked, "stationary tracked mesh must match static camera motion bit-for-bit");

    // 2. Moving tracked mesh with reset_history == true: on frame 1 reset_history disables history,
    //    matching reset_history == true with motion_key == 0 bit-for-bit.
    let reset_untracked = render_pair(
        MeshPlacement { mesh_id: "mv_box", pose: pose0, z_offset: 0.10, motion_key: 0, ..Default::default() },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 0, ..Default::default() },
        true,
    );
    let reset_tracked = render_pair(
        MeshPlacement { mesh_id: "mv_box", pose: pose0, z_offset: 0.10, motion_key: 55, ..Default::default() },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 55, ..Default::default() },
        true,
    );
    assert_eq!(reset_tracked, reset_untracked, "reset_history tracked mesh must match untracked bit-for-bit");

    // 3. Tracked mesh that jumped from a distant cell (cell 20, no copy in cell 4) into cell 4:
    //    must fall back to camera motion bit-for-bit.
    let jumped_tracked = render_pair(
        MeshPlacement {
            mesh_id: "mv_box",
            pose: Pose::new(20, 0.5, 0.5, 0.0),
            z_offset: 0.10,
            motion_key: 55,
            ..Default::default()
        },
        MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 55, ..Default::default() },
        false,
    );
    assert_eq!(jumped_tracked, baseline, "cell-jumped tracked mesh must fall back to camera motion bit-for-bit");

    // 4. Stale-buffer guard: a renderer that drew a moving tracked mesh on frame 1 and then
    //    switches to untracked (`motion_key == 0`) on frame 2 must clear `mesh_prev` and match
    //    static camera motion bit-for-bit!
    let mut r = make_renderer(&ctx, &world, ShadingModel::Stylised, UpscaleMode::Bilinear);
    let f0 = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "mv_box", pose: pose0, z_offset: 0.10, motion_key: 55, ..Default::default() }],
    );
    let f1_moved = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 55, ..Default::default() }],
    );
    let f2_untracked = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "mv_box", pose: pose1, z_offset: 0.12, motion_key: 0, ..Default::default() }],
    );
    for (i, (cam, frame, reset)) in
        [(cam0, &f0, true), (cam0, &f1_moved, false), (cam1, &f2_untracked, false)].into_iter().enumerate()
    {
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(frame),
                fog_density: 0.0,
                reset_history: reset,
                ..FrameScene::default()
            },
        );
        if i == 1 {
            let mem = r.memory_report();
            let prev_bytes = mem.entries.iter().find(|e| e.label == "manifold-mesh-prev").map(|e| e.bytes).unwrap_or(0);
            assert!(
                prev_bytes >= 64,
                "expected manifold-mesh-prev to grow for tracked moving mesh, got {prev_bytes} B"
            );
        }
    }
    let g2 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer 2");
    let got_after_clear: Vec<[u32; 2]> =
        g2.samples.iter().map(|s| [s.motion[0].to_bits(), s.motion[1].to_bits()]).collect();
    assert_eq!(got_after_clear, baseline, "switching from tracked to untracked must not leak stale mesh_prev data");
}

#[test]
fn physical_tsr_clears_ghosting_with_motion_key() {
    let Some(ctx) = physical_context_or_skip("r39a_physical_tsr_ghosting") else {
        return;
    };
    let world = dark_room_world();
    // Bright two-tone non-emissive box lit by a local point light moving horizontally across a dark
    // slate room (non-emissive so R54a's emissive reactive mask stays 0 and TSR relies on motion_key).
    let reg = make_box_registry("bright_box", 0.18, 0.44, 0.0);
    let lights = [DynamicLightInput {
        cell: 4,
        pos: [0.85, 0.50, 0.75],
        radius: 4.0,
        color: [1.0, 1.0, 1.0],
        intensity: 3.0,
        spot_dir: [0.0; 3],
        spot_cos: 0.0,
        ..DynamicLightInput::default()
    }];
    let cam = Camera {
        cell: 4, // (0, 1)
        pos: [0.30, 0.50, EYE],
        yaw: 0.0,
        pitch: -0.15,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };

    // Translate the box along -Y (rightward on screen) in cell 5 (1, 1) over 8 frames so TSR
    // builds temporal history on the moving box and its vacated trail.
    let steps = 8usize;
    let poses: Vec<Pose> = (0..steps).map(|k| Pose::new(5, 0.65, 0.84 - 0.06 * k as f32, 0.0)).collect();

    let render_sequence = |motion_key: u64, reset_last: bool| -> (Vec<u8>, Vec<bool>) {
        let mut r = make_renderer(&ctx, &world, ShadingModel::Physical, UpscaleMode::TsrRcas);
        let mut out = Vec::new();
        let mut prev_mesh = vec![false; (W * H) as usize];
        let mut cur_mesh = vec![false; (W * H) as usize];
        for (k, &pose) in poses.iter().enumerate() {
            let f = reg.build_gpu_frame(
                &world,
                &[MeshPlacement { mesh_id: "bright_box", pose, z_offset: 0.10, motion_key, ..Default::default() }],
            );
            out = r
                .render_to_rgba8(
                    &ctx.device,
                    &ctx.queue,
                    &FrameScene {
                        world: Some(&world),
                        camera: cam,
                        meshes: Some(&f),
                        dynamic_lights: &lights,
                        fog_density: 0.0,
                        post: manual_exposure(9.0),
                        reset_history: k == 0 || (reset_last && k + 1 == steps),
                        ..FrameScene::default()
                    },
                )
                .0;
            if k + 2 >= steps {
                let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
                let dst = if k + 1 == steps { &mut cur_mesh } else { &mut prev_mesh };
                for (i, s) in gb.samples.iter().enumerate() {
                    dst[i] = s.surf == GBufferSample::SURF_MESH;
                }
            }
        }
        let roi: Vec<bool> = prev_mesh.iter().zip(cur_mesh.iter()).map(|(&a, &b)| a || b).collect();
        (out, roi)
    };

    let (reference, roi) = render_sequence(0, true);
    let (untracked, _) = render_sequence(0, false);
    let (tracked, _) = render_sequence(9001, false);

    let roi_count = roi.iter().filter(|&&b| b).count();
    assert!(roi_count >= 200, "expected >= 200 box+trail pixels, got {roi_count}");

    let roi_mean_abs_err = |img: &[u8]| -> f64 {
        let mut sum = 0.0f64;
        for ((a, b), &in_roi) in img.as_chunks::<4>().0.iter().zip(reference.as_chunks::<4>().0.iter()).zip(&roi) {
            if !in_roi {
                continue;
            }
            for ch in 0..3 {
                sum += (a[ch] as f64 - b[ch] as f64).abs();
            }
        }
        sum / ((roi_count * 3) as f64)
    };
    let err_untracked = roi_mean_abs_err(&untracked);
    let err_tracked = roi_mean_abs_err(&tracked);
    eprintln!(
        "r39a physical_tsr_ghosting: roi_px={roi_count} err_untracked={err_untracked:.3} err_tracked={err_tracked:.3} ratio={:.3}",
        err_tracked / err_untracked.max(1e-6)
    );
    assert!(
        err_untracked > 5.0,
        "test setup should exhibit clear ghosting without motion_key (err_untracked={err_untracked:.3})"
    );
    assert!(
        err_tracked < err_untracked * 0.50,
        "expected motion_key to cut physical TSR ghosting significantly: tracked={err_tracked:.3} vs untracked={err_untracked:.3}"
    );
}

#[test]
fn static_scene_keeps_mesh_prev_at_dummy_size() {
    let Some(ctx) = gpu_context_or_skip("r39a_mesh_prev_dummy_size") else {
        return;
    };
    let world = portal_world();
    let reg = make_box_registry("mv_box", 0.14, 0.34, 0.0);
    let mut r = make_renderer(&ctx, &world, ShadingModel::Stylised, UpscaleMode::Bilinear);
    let f = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "mv_box", pose: Pose::new(4, 0.5, 0.5, 0.0), z_offset: 0.1, ..Default::default() }],
    );
    let cam = Camera { cell: 3, pos: [0.35, 0.5, EYE], yaw: 0.0, ..Camera::default() };
    let _ = r.render_to_rgba8(
        &ctx.device,
        &ctx.queue,
        &FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&f),
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        },
    );
    let mem = r.memory_report();
    let prev_bytes = mem.entries.iter().find(|e| e.label == "manifold-mesh-prev").map(|e| e.bytes).unwrap_or(0);
    assert_eq!(prev_bytes, 16, "untracked static scene must keep manifold-mesh-prev at 16 B dummy");
}
