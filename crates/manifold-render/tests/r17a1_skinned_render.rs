//! R17a1: GPU render test verifying a skinned arm renders bent in G-buffer at `anim_time = 1.0`
//! and straight at `anim_time = 0.0`.

use manifold_assets::math::{MAT4_IDENTITY, quat_from_axis_angle};
use manifold_assets::{AssetRegistry, MeshImportOptions, load_gltf_bytes_with_options, starter::MeshPlacement};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_render::{DebugView, FrameScene, RayQuality, RenderConfig, UpscaleMode, test_support};

const W: u32 = 256;
const H: u32 = 144;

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

/// Wide two-bone arm (x in [-0.25, 0.25], y in {0, 1, 2}) bending +90 deg about +x at t=1.
fn arm_glb() -> Vec<u8> {
    let positions = floats(&[
        -0.25, 0.0, 0.0, // v0
        0.25, 0.0, 0.0, // v1
        -0.25, 1.0, 0.0, // v2
        0.25, 1.0, 0.0, // v3
        -0.25, 2.0, 0.0, // v4
        0.25, 2.0, 0.0, // v5
    ]);
    let normals = floats(&[
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0,
    ]);
    let indices = u16s(&[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
    let joints = u16s(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    let weights = floats(&[
        1.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        0.5, 0.5, 0.0, 0.0, //
        0.5, 0.5, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0,
    ]);
    let ibm0 = MAT4_IDENTITY;
    let ibm1 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 1.0],
    ];
    let ibms = floats(&ibm0.iter().flatten().chain(ibm1.iter().flatten()).copied().collect::<Vec<_>>());
    let times = floats(&[0.0, 1.0, 2.0]);
    let q90 = quat_from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
    let rots = floats(&[0.0, 0.0, 0.0, 1.0, q90[0], q90[1], q90[2], q90[3], 0.0, 0.0, 0.0, 1.0]);

    let mut bin = Vec::new();
    let mut views: Vec<String> = Vec::new();
    let mut push_view = |data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let idx = views.len();
        views.push(format!(r#"{{"buffer":0,"byteOffset":{off},"byteLength":{}}}"#, data.len()));
        idx
    };
    let bv_pos = push_view(&positions);
    let bv_nrm = push_view(&normals);
    let bv_idx = push_view(&indices);
    let bv_j = push_view(&joints);
    let bv_w = push_view(&weights);
    let bv_ibm = push_view(&ibms);
    let bv_time = push_view(&times);
    let bv_rot = push_view(&rots);

    let doc = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "scene": 0,
            "scenes": [{{"nodes": [0, 2]}}],
            "nodes": [
                {{"name": "j0", "children": [1]}},
                {{"name": "j1", "translation": [0.0, 1.0, 0.0]}},
                {{"name": "arm_node", "mesh": 0, "skin": 0}}
            ],
            "meshes": [{{
                "name": "arm",
                "primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4}}, "indices": 2}}]
            }}],
            "skins": [{{"name": "arm_skin", "joints": [0, 1], "inverseBindMatrices": 5}}],
            "animations": [{{
                "name": "bend",
                "channels": [{{"sampler": 0, "target": {{"node": 1, "path": "rotation"}}}}],
                "samplers": [{{"input": 6, "output": 7, "interpolation": "LINEAR"}}]
            }}],
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [{}],
            "accessors": [
                {{"bufferView": {bv_pos}, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.25, 0.0, 0.0], "max": [0.25, 2.0, 0.0]}},
                {{"bufferView": {bv_nrm}, "componentType": 5126, "count": 6, "type": "VEC3"}},
                {{"bufferView": {bv_idx}, "componentType": 5123, "count": 12, "type": "SCALAR"}},
                {{"bufferView": {bv_j}, "componentType": 5123, "count": 6, "type": "VEC4"}},
                {{"bufferView": {bv_w}, "componentType": 5126, "count": 6, "type": "VEC4"}},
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

#[test]
fn bent_arm_is_drawn_bent() {
    let Some(ctx) = test_support::gpu_context_or_skip("bent_arm_is_drawn_bent") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let mid = room.at(1, 1);

    let arm = load_gltf_bytes_with_options("arm", &arm_glb(), &MeshImportOptions::real_scale().keep_origin())
        .expect("import arm");
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(arm, false).unwrap();

    // Camera elevated in the room, looking obliquely down at the arm placed at (0.35, 0.5, 0.0).
    // Straight tip (t=0) sits at (0.35, 0.5, 1.0); bent tip (t=1) sits at (0.85, 0.5, 0.5).
    // From camera at (0.55, 0.05, 1.25) looking toward (0.55, 0.5, 0.7) (north +Y, slightly down):
    //   - Straight tip projects near the left/upper part of the frame.
    //   - Bent tip projects near the right/lower part of the frame.
    let cam = Camera {
        cell: room.at(1, 0),
        pos: [0.55, 0.65, 1.25],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.60,
        fov_y: 70.0_f32.to_radians(),
        ..Camera::default()
    };

    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = test_support::renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.7)));

    let f0 =
        reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "arm",
                pose: Pose::new(mid, 0.35, 0.5, 0.0),
                anim_time: 0.0,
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
            reset_history: true,
            ..Default::default()
        },
    );
    let g0 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer t=0");

    let f1 =
        reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "arm",
                pose: Pose::new(mid, 0.35, 0.5, 0.0),
                anim_time: 1.0,
                ..Default::default()
            }],
        );
    let _ = r.render_to_rgba8(
        &ctx.device,
        &ctx.queue,
        &FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&f1),
            fog_density: 0.0,
            reset_history: true,
            ..Default::default()
        },
    );
    let g1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer t=1");

    // Project a point in `mid`'s chart into the G-buffer pixel grid by picking pixels that hit ONLY
    // in frame 0 (straight tip) and pixels that hit ONLY in frame 1 (bent tip), plus verify exact
    // straight-tip and bent-tip projected pixels.
    let project = |world_pt: [f32; 3]| -> (u32, u32) {
        // mid = room.at(1, 1) is +1 in Y from camera cell room.at(1, 0).
        let rel = [
            world_pt[0] - cam.pos[0],
            (world_pt[1] + 1.0) - cam.pos[1],
            world_pt[2] - cam.pos[2],
        ];
        let fwd = [
            cam.pitch.cos() * cam.yaw.cos(),
            cam.pitch.cos() * cam.yaw.sin(),
            cam.pitch.sin(),
        ];
        let right = [cam.yaw.sin(), -cam.yaw.cos(), 0.0];
        let up = [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ];
        let z = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
        let x = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
        let y = rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2];
        let half_h = (0.5 * cam.fov_y).tan();
        let aspect = g0.width as f32 / g0.height as f32;
        let nx = x / (z * half_h * aspect);
        let ny = y / (z * half_h);
        let px = (((nx + 1.0) * 0.5) * g0.width as f32).floor().clamp(0.0, (g0.width - 1) as f32) as u32;
        let py = (((1.0 - ny) * 0.5) * g0.height as f32).floor().clamp(0.0, (g0.height - 1) as f32) as u32;
        (px, py)
    };

    // Straight upper segment midpoint (local x=0, y=0, z=0.85 -> mid cell [0.35, 0.5, 0.85]).
    let (sx, sy) = project([0.35, 0.5, 0.85]);
    // Bent upper segment midpoint (local x=0.35, y=0, z=0.5 -> mid cell [0.70, 0.5, 0.5]).
    let (bx, by) = project([0.70, 0.5, 0.5]);

    assert!(g0.at(sx, sy).mesh_hit().is_some(), "straight tip pixel ({sx}, {sy}) must hit mesh at t=0");
    assert!(g1.at(sx, sy).mesh_hit().is_none(), "straight tip pixel ({sx}, {sy}) must miss mesh at t=1");
    assert!(g0.at(bx, by).mesh_hit().is_none(), "bent tip pixel ({bx}, {by}) must miss mesh at t=0");
    assert!(g1.at(bx, by).mesh_hit().is_some(), "bent tip pixel ({bx}, {by}) must hit mesh at t=1");
}
