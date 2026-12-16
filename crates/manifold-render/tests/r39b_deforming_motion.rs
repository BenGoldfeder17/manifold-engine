//! GPU tests for R39b: deforming skinned mesh motion vectors (direct, across rotated/mirrored
//! portals, and across SAH topology rebuilds) and physical TSR linear view depth beyond 10 m.

use manifold_assets::math::{MAT4_IDENTITY, quat_from_axis_angle};
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder, TOPOLOGY_MAX_AGE_BUILDS,
    invert_c2l, load_gltf_bytes_with_options, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::topo::{Xf, find_relative_xf};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use std::f32::consts::FRAC_PI_2;

const W: u32 = 192;
const H: u32 = 108;

const PORTAL_WORLD_TOML: &str = r#"
name = "r39b_portals"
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

fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut j = json.as_bytes().to_vec();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::new();
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Procedural 2-bone skinned flexing strip (wide in X, rising in glTF Y = Manifold Z) whose
/// upper joint rotates +90 degrees about +Z (glTF +Z = Manifold +X, so the upper half swings
/// sideways across the camera's view!) between `t = 0` and `t = 1`.
fn flexing_strip_glb() -> Vec<u8> {
    // glTF Y-up -> Manifold Z-up maps (x, y, z)_glTF -> (z, x, y)_Manifold.
    // Build a vertical panel facing -X_Manifold (normal -Z_glTF) spanning X_glTF in [-0.28, 0.28]
    // (= Y_Manifold), Y_glTF in [0.0, 1.4] (= Z_Manifold), with 4 vertical segments so both base
    // (static) and upper (deforming) vertices are clearly visible.
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut jnt = Vec::new();
    let mut wgt = Vec::new();
    let rows = 5usize;
    for r in 0..rows {
        let y = r as f32 * 0.35; // 0.0, 0.35, 0.70, 1.05, 1.40 m -> 0..0.70 cells in real_scale
        let w1 = match r {
            0 | 1 => 0.0f32,
            2 => 0.5f32,
            _ => 1.0f32,
        };
        let w0 = 1.0 - w1;
        for &x in &[-0.28f32, 0.28f32] {
            pos.extend_from_slice(&[x, y, 0.0]);
            nrm.extend_from_slice(&[0.0, 0.0, -1.0]);
            jnt.extend_from_slice(&[0u16, 1, 0, 0]);
            wgt.extend_from_slice(&[w0, w1, 0.0, 0.0]);
        }
    }
    let mut idx = Vec::new();
    for r in 0..(rows - 1) {
        let a = (r * 2) as u16;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        idx.extend_from_slice(&[a, b, d, a, d, c]);
    }

    let positions = floats(&pos);
    let normals = floats(&nrm);
    let indices = u16s(&idx);
    let joints = u16s(&jnt);
    let weights = floats(&wgt);

    let ibm0 = MAT4_IDENTITY;
    let ibm1 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -0.70, 0.0, 1.0],
    ];
    let ibms = floats(&ibm0.iter().flatten().chain(ibm1.iter().flatten()).copied().collect::<Vec<_>>());
    let times = floats(&[0.0, 1.0, 2.0]);
    // Rotate joint 1 about +Z_glTF (which swings the strip laterally in X_glTF = Y_Manifold).
    let q_bend = quat_from_axis_angle([0.0, 0.0, 1.0], 0.9);
    let rots = floats(&[
        0.0, 0.0, 0.0, 1.0, q_bend[0], q_bend[1], q_bend[2], q_bend[3], 0.0, 0.0, 0.0, 1.0,
    ]);

    let mut bin = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut push_view = |data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let vi = views.len();
        views.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{}}}"#, data.len()));
        vi
    };
    let bv_pos = push_view(&positions);
    let bv_nrm = push_view(&normals);
    let bv_idx = push_view(&indices);
    let bv_j = push_view(&joints);
    let bv_w = push_view(&weights);
    let bv_ibm = push_view(&ibms);
    let bv_time = push_view(&times);
    let bv_rot = push_view(&rots);

    let vcount = rows * 2;
    let icount = (rows - 1) * 6;
    let doc = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "scene": 0,
            "scenes": [{{"nodes": [0, 2]}}],
            "nodes": [
                {{"name": "j0", "children": [1]}},
                {{"name": "j1", "translation": [0.0, 0.70, 0.0]}},
                {{"name": "strip_node", "mesh": 0, "skin": 0}}
            ],
            "meshes": [{{
                "name": "strip",
                "primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4}}, "indices": 2}}]
            }}],
            "skins": [{{"name": "strip_skin", "joints": [0, 1], "inverseBindMatrices": 5}}],
            "animations": [{{
                "name": "flex",
                "channels": [{{"sampler": 0, "target": {{"node": 1, "path": "rotation"}}}}],
                "samplers": [{{"input": 6, "output": 7, "interpolation": "LINEAR"}}]
            }}],
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [{}],
            "accessors": [
                {{"bufferView": {bv_pos}, "componentType": 5126, "count": {vcount}, "type": "VEC3", "min": [-0.28, 0.0, 0.0], "max": [0.28, 1.40, 0.0]}},
                {{"bufferView": {bv_nrm}, "componentType": 5126, "count": {vcount}, "type": "VEC3"}},
                {{"bufferView": {bv_idx}, "componentType": 5123, "count": {icount}, "type": "SCALAR"}},
                {{"bufferView": {bv_j}, "componentType": 5123, "count": {vcount}, "type": "VEC4"}},
                {{"bufferView": {bv_w}, "componentType": 5126, "count": {vcount}, "type": "VEC4"}},
                {{"bufferView": {bv_ibm}, "componentType": 5126, "count": 2, "type": "MAT4"}},
                {{"bufferView": {bv_time}, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0]}},
                {{"bufferView": {bv_rot}, "componentType": 5126, "count": 3, "type": "VEC4"}}
            ]
        }}"#,
        bin.len(),
        views.join(",")
    );
    glb(&doc, &bin)
}

fn portal_world() -> World {
    LevelBlueprint::from_toml_str(PORTAL_WORLD_TOML).and_then(|b| b.compile()).expect("portal world compiles")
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
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.50)));
    r
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn tri_bary(v0: [f32; 3], e1: [f32; 3], e2: [f32; 3], p: [f32; 3]) -> [f32; 2] {
    let r = [p[0] - v0[0], p[1] - v0[1], p[2] - v0[2]];
    let d00 = dot3(e1, e1);
    let d01 = dot3(e1, e2);
    let d11 = dot3(e2, e2);
    let d20 = dot3(r, e1);
    let d21 = dot3(r, e2);
    let den = (d00 * d11 - d01 * d01).max(1.0e-20);
    [
        ((d11 * d20 - d01 * d21) / den).clamp(0.0, 1.0),
        ((d00 * d21 - d01 * d20) / den).clamp(0.0, 1.0),
    ]
}

fn cur_primary_dir(cam: &Camera, x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let aspect = w as f32 / h as f32;
    let ndc_x = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
    cam.ray(ndc_x, ndc_y, aspect)
}

#[allow(clippy::too_many_arguments)]
fn analytic_deforming_motion(
    cur_cam: Camera,
    prev_cam: Camera,
    x: u32,
    y: u32,
    s: &GBufferSample,
    cur_inst: &manifold_assets::GpuMeshInst,
    prev_inst: &manifold_assets::GpuMeshInst,
    cur_tri: &manifold_assets::GpuMeshTri,
    prev_mesh_tri: &manifold_assets::GpuMeshTri,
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
    let [bu, bv] = tri_bary(cur_tri.v0, cur_tri.e1, cur_tri.e2, p_local);
    let p_prev_local = [
        prev_mesh_tri.v0[0] + prev_mesh_tri.e1[0] * bu + prev_mesh_tri.e2[0] * bv,
        prev_mesh_tri.v0[1] + prev_mesh_tri.e1[1] * bu + prev_mesh_tri.e2[1] * bv,
        prev_mesh_tri.v0[2] + prev_mesh_tri.e1[2] * bu + prev_mesh_tri.e2[2] * bv,
    ];
    let prev_l2c = invert_c2l(prev_inst)?;
    let prev_cell_pos = [
        prev_l2c[0][0] * p_prev_local[0]
            + prev_l2c[0][1] * p_prev_local[1]
            + prev_l2c[0][2] * p_prev_local[2]
            + prev_l2c[0][3],
        prev_l2c[1][0] * p_prev_local[0]
            + prev_l2c[1][1] * p_prev_local[1]
            + prev_l2c[1][2] * p_prev_local[2]
            + prev_l2c[1][3],
        prev_l2c[2][0] * p_prev_local[0]
            + prev_l2c[2][1] * p_prev_local[1]
            + prev_l2c[2][2] * p_prev_local[2]
            + prev_l2c[2][3],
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
    let (pf, pr, pu) = prev_cam.basis();
    let rel = [
        unfolded_prev[0] - prev_cam.pos[0],
        unfolded_prev[1] - prev_cam.pos[1],
        unfolded_prev[2] - prev_cam.pos[2],
    ];
    let pz = dot3(rel, pf);
    if pz <= 1.0e-3 {
        return None;
    }
    let tan_half = (prev_cam.fov_y * 0.5).tan().max(1.0e-4);
    let aspect = (W as f32 / H as f32).max(1.0e-4);
    let ndc_x = dot3(rel, pr) / (pz * tan_half * aspect);
    let ndc_y = dot3(rel, pu) / (pz * tan_half);
    let prev_uv = [0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y)];
    let cur_uv = [(x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32];
    Some([prev_uv[0] - cur_uv[0], prev_uv[1] - cur_uv[1]])
}

fn run_deforming_suite(ctx: &GpuContext, shading: ShadingModel) {
    let world = portal_world();
    let strip = load_gltf_bytes_with_options(
        "flex_strip",
        &flexing_strip_glb(),
        &MeshImportOptions::real_scale().keep_origin(),
    )
    .expect("import flexing strip");
    assert!(strip.is_skinned(), "flex_strip must be skinned");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(strip.clone(), false).unwrap();

    // Scenarios:
    // 1. Direct stationary root + bending skin (pure vertex deformation; rigid root delta == 0!).
    // 2. Combined root translation/rotation + bending skin through 90-degree rotated portal.
    // 3. Combined root translation/rotation + bending skin through mirrored portal (`flip = true`).
    let scenarios = [
        (
            "stationary_root_bend",
            Camera {
                cell: 3,
                pos: [0.30, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.05,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(4, 0.55, 0.50, 0.0),
            Pose::new(4, 0.55, 0.50, 0.0),
            0.00f32,
            0.40f32,
        ),
        (
            "rotated_portal_root_plus_bend",
            Camera {
                cell: 5,
                pos: [0.38, 0.50, EYE],
                yaw: 0.0,
                pitch: -0.05,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(10, 0.48, 0.55, FRAC_PI_2),
            Pose::new(10, 0.54, 0.52, FRAC_PI_2 + 0.18),
            0.05f32,
            0.45f32,
        ),
        (
            "mirrored_portal_root_plus_bend",
            Camera {
                cell: 7,
                pos: [0.50, 0.38, EYE],
                yaw: FRAC_PI_2,
                pitch: -0.05,
                fov_y: 64.0_f32.to_radians(),
                ..Camera::default()
            },
            Pose::new(19, 0.48, 0.55, FRAC_PI_2),
            Pose::new(19, 0.54, 0.52, FRAC_PI_2 - 0.15),
            0.05f32,
            0.45f32,
        ),
    ];

    for (label, cam, pose0, pose1, t0, t1) in scenarios {
        let mut r = make_renderer(ctx, &world, shading, UpscaleMode::Bilinear);
        let prev_mesh_tris = strip.posed_triangles(0, t0);

        let f0 = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "flex_strip",
                pose: pose0,
                z_offset: 0.05,
                anim_time: t0,
                motion_key: 505,
                ..Default::default()
            }],
        );
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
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
            &[MeshPlacement {
                mesh_id: "flex_strip",
                pose: pose1,
                z_offset: 0.05,
                anim_time: t1,
                motion_key: 505,
                ..Default::default()
            }],
        );
        assert!(!f1.deform_bvhs.is_empty(), "{label}: expected deform_bvhs metadata for tracked skinned mesh");

        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&f1),
                fog_density: 0.0,
                post: manual_exposure(9.0),
                reset_history: false,
                ..FrameScene::default()
            },
        );
        let g1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer 1");

        let mut checked = 0usize;
        let mut deforming_px = 0usize;
        let mut static_base_px = 0usize;
        let mut max_err_px = 0.0f32;
        let mut max_deform_mag_px = 0.0f32;

        for y in 0..H {
            for x in 0..W {
                let s = g1.at(x, y);
                let Some((inst_idx, rel_tri)) = s.mesh_hit() else {
                    continue;
                };
                let cur_inst = &g1.instances[inst_idx as usize];
                let prev_inst = g0
                    .instances
                    .iter()
                    .find(|pi| pi.cell == cur_inst.cell && pi.meta[0] == cur_inst.meta[0])
                    .expect("previous copy in hit cell");
                let cur_tri = f1.tri(cur_inst.meta[3] + rel_tri).expect("current triangle");
                let deform_meta = f1
                    .deform_bvhs
                    .iter()
                    .find(|d| d.first_tri == cur_inst.meta[3])
                    .expect("deform metadata for instance");
                let orig_tri = deform_meta.order[rel_tri as usize] as usize;
                let prev_tri = &prev_mesh_tris[orig_tri];
                let xf = if s.cell == cam.cell {
                    Xf::IDENTITY
                } else {
                    find_relative_xf(&world, s.cell, cam.cell, 4).expect("hit->cam relative xf")
                };
                let Some(expected) =
                    analytic_deforming_motion(cam, cam, x, y, s, cur_inst, prev_inst, cur_tri, prev_tri, xf)
                else {
                    continue;
                };
                let err_px = ((s.motion[0] - expected[0]) * W as f32).hypot((s.motion[1] - expected[1]) * H as f32);
                let mag_px = (s.motion[0] * W as f32).hypot(s.motion[1] * H as f32);
                max_err_px = max_err_px.max(err_px);
                if mag_px >= 3.0 {
                    deforming_px += 1;
                    max_deform_mag_px = max_deform_mag_px.max(mag_px);
                } else if mag_px < 0.05 {
                    static_base_px += 1;
                }
                checked += 1;
            }
        }
        eprintln!(
            "r39b {shading:?}/{label}: checked={checked} deforming_px={deforming_px} static_base_px={static_base_px} max_mag={max_deform_mag_px:.2}px max_err={max_err_px:.4}px"
        );
        assert!(checked >= 150, "{shading:?}/{label}: expected >= 150 mesh hits, got {checked}");
        assert!(deforming_px >= 40, "{shading:?}/{label}: expected >= 40 moving deforming pixels, got {deforming_px}");
        if label == "stationary_root_bend" {
            assert!(
                static_base_px >= 20,
                "{shading:?}/{label}: expected stationary base pixels near 0 motion, got {static_base_px}"
            );
        }
        assert!(max_err_px < 1.0, "{shading:?}/{label}: deforming motion max error {max_err_px:.4} px >= 1.0 px");
    }

    // Also verify motion stays exact across a periodic SAH topology rebuild (`TOPOLOGY_MAX_AGE_BUILDS`).
    if shading == ShadingModel::Physical {
        let mut r = make_renderer(ctx, &world, shading, UpscaleMode::Bilinear);
        let cam = Camera {
            cell: 3,
            pos: [0.30, 0.50, EYE],
            yaw: 0.0,
            pitch: -0.05,
            fov_y: 64.0_f32.to_radians(),
            ..Camera::default()
        };
        let pose = Pose::new(4, 0.55, 0.50, 0.0);
        // Advance `TOPOLOGY_MAX_AGE_BUILDS` builds so the next build triggers a fresh SAH rebuild.
        let t_prev = 0.20f32;
        let t_cur = 0.65f32;
        for _ in 0..TOPOLOGY_MAX_AGE_BUILDS {
            let _ = reg.build_gpu_frame(
                &world,
                &[MeshPlacement {
                    mesh_id: "flex_strip",
                    pose,
                    z_offset: 0.05,
                    anim_time: t_prev,
                    motion_key: 777,
                    ..Default::default()
                }],
            );
        }
        let f_prev = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "flex_strip",
                pose,
                z_offset: 0.05,
                anim_time: t_prev,
                motion_key: 777,
                ..Default::default()
            }],
        );
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&f_prev),
                fog_density: 0.0,
                post: manual_exposure(9.0),
                reset_history: true,
                ..FrameScene::default()
            },
        );
        let g_prev = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer prev");

        let f_cur = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "flex_strip",
                pose,
                z_offset: 0.05,
                anim_time: t_cur,
                motion_key: 777,
                ..Default::default()
            }],
        );
        let _ = r.render_to_rgba8(
            &ctx.device,
            &ctx.queue,
            &FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&f_cur),
                fog_density: 0.0,
                post: manual_exposure(9.0),
                reset_history: false,
                ..FrameScene::default()
            },
        );
        let g_cur = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer cur");
        let prev_mesh_tris = strip.posed_triangles(0, t_prev);
        let mut max_err_px = 0.0f32;
        let mut checked = 0usize;
        for y in 0..H {
            for x in 0..W {
                let s = g_cur.at(x, y);
                let Some((inst_idx, rel_tri)) = s.mesh_hit() else {
                    continue;
                };
                let cur_inst = &g_cur.instances[inst_idx as usize];
                let prev_inst = g_prev
                    .instances
                    .iter()
                    .find(|pi| pi.cell == cur_inst.cell && pi.meta[0] == cur_inst.meta[0])
                    .unwrap();
                let cur_tri = f_cur.tri(cur_inst.meta[3] + rel_tri).unwrap();
                let deform_meta = f_cur.deform_bvhs.iter().find(|d| d.first_tri == cur_inst.meta[3]).unwrap();
                let prev_tri = &prev_mesh_tris[deform_meta.order[rel_tri as usize] as usize];
                let xf = find_relative_xf(&world, s.cell, cam.cell, 4).unwrap();
                if let Some(expected) =
                    analytic_deforming_motion(cam, cam, x, y, s, cur_inst, prev_inst, cur_tri, prev_tri, xf)
                {
                    let err_px = ((s.motion[0] - expected[0]) * W as f32).hypot((s.motion[1] - expected[1]) * H as f32);
                    max_err_px = max_err_px.max(err_px);
                    checked += 1;
                }
            }
        }
        eprintln!("r39b topology_rebuild_motion: checked={checked} max_err={max_err_px:.4}px");
        assert!(checked >= 150);
        assert!(max_err_px < 1.0, "motion across SAH topology rebuild failed: max_err={max_err_px:.4}px");
    }
}

#[test]
fn skinned_deformation_tracks_vertex_displacement() {
    if let Some(ctx) = gpu_context_or_skip("r39b_deforming_stylised") {
        run_deforming_suite(&ctx, ShadingModel::Stylised);
    }
    if let Some(ctx) = physical_context_or_skip("r39b_deforming_physical") {
        run_deforming_suite(&ctx, ShadingModel::Physical);
    }
}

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

#[test]
fn physical_resolve_outputs_linear_view_depth_beyond_10m() {
    let Some(ctx) = physical_context_or_skip("r39b_physical_linear_depth") else {
        return;
    };

    // 26-cell-long open-sky corridor (52 m along +X, 3 cells wide) with two vertical panels at
    // 25 m (12.5 cells) and 45 m (22.5 cells), plus a first-person view model and open sky.
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(26, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::SKY, false, 0);
    let world = wb.finish(LevelMeta::default());

    let mut reg = AssetRegistry::empty();
    let mut pb_panel = PartBuilder::new(0);
    pb_panel.add_box([-0.15, -0.45, 0.0], [0.15, 0.45, 1.2], [0.75, 0.75, 0.78, 1.0], 0.7, 0.0);
    let panel = MeshAsset::finish_full(
        "depth_panel",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb_panel.finish()],
        Vec::new(),
        Vec::new(),
        1.2,
    );
    reg.add_mesh(panel, false).unwrap();

    let mut pb_vm = PartBuilder::new(0);
    pb_vm.add_box([-0.08, -0.05, 0.0], [0.22, 0.05, 0.08], [0.5, 0.55, 0.6, 1.0], 0.4, 0.0);
    let vm_mesh = MeshAsset::finish_full(
        "depth_vm",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb_vm.finish()],
        Vec::new(),
        Vec::new(),
        0.08,
    );
    reg.add_mesh(vm_mesh, false).unwrap();

    // Camera at x = 0.5 in cell (0, 1) looking east (+X), pitched slightly up so sky is visible.
    let cam = Camera {
        cell: room.at(0, 1),
        pos: [0.50, 0.50, EYE],
        yaw: 0.0,
        pitch: 0.08,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let (fwd, right, up) = cam.basis();
    let vm_pos = [0, 1, 2].map(|k| cam.pos[k] + fwd[k] * 0.25 + right[k] * 0.14 - up[k] * 0.10);

    // Panel A at x = 13.0 -> 12.5 cells (25 m) ahead, placed in row y = 2 (left of view).
    // Panel B at x = 23.0 -> 22.5 cells (45 m) ahead, placed in row y = 0 (right of view).
    let frame = reg.build_gpu_frame(
        &world,
        &[
            MeshPlacement {
                mesh_id: "depth_panel",
                pose: Pose::new(room.at(13, 2), 0.15, 0.45, 0.0),
                z_offset: 0.0,
                scale: 1.4,
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "depth_panel",
                pose: Pose::new(room.at(23, 0), 0.15, 0.55, 0.0),
                z_offset: 0.0,
                scale: 1.8,
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "depth_vm",
                pose: Pose::new(cam.cell, vm_pos[0], vm_pos[1], cam.yaw),
                z_offset: vm_pos[2],
                view_model: true,
                ..Default::default()
            },
        ],
    );

    let sky = SkySettings { enabled: true, ..SkySettings::default() };

    // 1. Physical mode (Bilinear for exact unjittered pixel correspondence):
    let mut r_phys = make_renderer(&ctx, &world, ShadingModel::Physical, UpscaleMode::Bilinear);
    let _ = r_phys.render_to_rgba8(
        &ctx.device,
        &ctx.queue,
        &FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            post: manual_exposure(9.0),
            reset_history: true,
            ..FrameScene::default()
        },
    );
    let gb_phys = r_phys.read_gbuffer(&ctx.device, &ctx.queue).expect("phys gbuffer");
    let res_phys = r_phys.read_resolved(&ctx.device, &ctx.queue).expect("phys resolved");

    let mut near_depths = Vec::new();
    let mut far_depths = Vec::new();
    let mut vm_px = 0usize;
    let mut sky_px = 0usize;
    let mut max_linear_err = 0.0f32;
    let far_z = manifold_render::PHYSICAL_PRIMARY_RANGE + 4.0;

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) as usize;
            let s = gb_phys.at(x, y);
            let d = res_phys.depth[idx];
            if s.motion[0] == -16.0 {
                assert_eq!(d, 0.0, "view model pixel ({x},{y}) must have depth 0.0, got {d}");
                vm_px += 1;
                continue;
            }
            if s.surf == 12 || s.surf == 0 {
                assert_eq!(d, 1.0, "sky/miss pixel ({x},{y}) must have depth 1.0, got {d}");
                sky_px += 1;
                continue;
            }
            let dir = cur_primary_dir(&cam, x, y, W, H);
            let view_z = (s.t * dot3(dir, fwd).max(0.1)).max(0.05);
            let expected = (view_z / far_z).clamp(1.0e-5, 1.0);
            max_linear_err = max_linear_err.max((d - expected).abs());
            if s.surf == GBufferSample::SURF_MESH {
                if s.cell == room.at(13, 2) || (11.5..=13.5).contains(&view_z) {
                    near_depths.push(d);
                } else if s.cell == room.at(23, 0) || (21.5..=23.5).contains(&view_z) {
                    far_depths.push(d);
                }
            }
        }
    }

    assert!(vm_px >= 20, "expected >= 20 view-model pixels, got {vm_px}");
    assert!(sky_px >= 200, "expected >= 200 sky pixels, got {sky_px}");
    assert!(near_depths.len() >= 20, "expected >= 20 hits on 25 m panel, got {}", near_depths.len());
    assert!(far_depths.len() >= 10, "expected >= 10 hits on 45 m panel, got {}", far_depths.len());

    let near_mean = near_depths.iter().sum::<f32>() / near_depths.len() as f32;
    let far_mean = far_depths.iter().sum::<f32>() / far_depths.len() as f32;
    let near_max = near_depths.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let far_min = far_depths.iter().copied().fold(f32::INFINITY, f32::min);
    let separation = far_mean - near_mean;
    eprintln!(
        "r39b physical linear depth: 25m_mean={near_mean:.5} ({} px), 45m_mean={far_mean:.5} ({} px), sep={separation:.5}, max_err={max_linear_err:.6}, vm_px={vm_px}, sky_px={sky_px}",
        near_depths.len(),
        far_depths.len()
    );
    assert!(max_linear_err < 1.0e-4, "physical linear depth mismatch: max_err={max_linear_err}");
    assert!(near_max < far_min, "25 m and 45 m depth bands must be strictly monotonic ({near_max} vs {far_min})");
    assert!(
        separation > 0.05,
        "expected clear linear depth separation (> 0.05) between 25 m and 45 m, got {separation:.5}"
    );

    // 2. Verify stylised mode keeps hyperbolic depth unchanged.
    let mut r_styl = make_renderer(&ctx, &world, ShadingModel::Stylised, UpscaleMode::Bilinear);
    let _ = r_styl.render_to_rgba8(
        &ctx.device,
        &ctx.queue,
        &FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        },
    );
    let res_styl = r_styl.read_resolved(&ctx.device, &ctx.queue).expect("stylised resolved");
    let mut styl_near_sum = 0.0f32;
    let mut styl_near_cnt = 0usize;
    for y in 0..H {
        for x in 0..W {
            let s = gb_phys.at(x, y);
            if s.surf == GBufferSample::SURF_MESH && s.motion[0] != -16.0 {
                let dir = cur_primary_dir(&cam, x, y, W, H);
                let view_z = (s.t * dot3(dir, fwd).max(0.1)).max(0.05);
                if (11.5..=13.5).contains(&view_z) {
                    styl_near_sum += res_styl.depth[(y * W + x) as usize];
                    styl_near_cnt += 1;
                }
            }
        }
    }
    assert!(styl_near_cnt >= 20, "expected >= 20 stylised 25 m hits, got {styl_near_cnt}");
    let styl_near_mean = styl_near_sum / styl_near_cnt as f32;
    assert!(
        styl_near_mean > 0.99,
        "stylised mode must retain hyperbolic depth (> 0.99 at 25 m), got {styl_near_mean:.5}"
    );

    // 3. Verify physical TSR (`UpscaleMode::TsrRcas`) runs cleanly across multiple frames with linear depth.
    let mut r_tsr = make_renderer(&ctx, &world, ShadingModel::Physical, UpscaleMode::TsrRcas);
    let mut last_rgba = Vec::new();
    for k in 0..4u32 {
        let shifted_cam = Camera { pos: [cam.pos[0] + 0.02 * k as f32, cam.pos[1], cam.pos[2]], ..cam };
        last_rgba = r_tsr
            .render_to_rgba8(
                &ctx.device,
                &ctx.queue,
                &FrameScene {
                    world: Some(&world),
                    camera: shifted_cam,
                    meshes: Some(&frame),
                    sky,
                    fog_density: 0.0,
                    post: manual_exposure(9.0),
                    reset_history: k == 0,
                    ..FrameScene::default()
                },
            )
            .0;
    }
    let nonzero_px = last_rgba.as_chunks::<4>().0.iter().filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    assert!(nonzero_px > (W * H / 2) as usize, "physical TSR with linear depth produced dark/corrupt output");
}
