//! Shared walk filters (`inst_passes_filter`, `leaf_accept`) and G-buffer `hit_motion` seam (R2c).

use std::path::PathBuf;

use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshImportOptions, MeshNode, MeshTilt, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, SkySettings, World};
use manifold_render::{
    BackendPreference, FrameScene, GBufferReadback, GBufferSample, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, gbuffer_shader_source, light_shader_source,
};

const W: u32 = 320;
const H: u32 = 180;

fn strip_line_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        out.push_str(line.split("//").next().unwrap_or(""));
        out.push('\n');
    }
    out
}

#[test]
fn walk_rules_live_in_march() {
    let gbuf = gbuffer_shader_source();
    let light = light_shader_source();

    for (name, src) in [("gbuffer", &gbuf), ("light", &light)] {
        assert!(
            src.contains("fn inst_passes_filter(inst: GpuMeshInst, job_kind: u32) -> bool"),
            "{name} missing inst_passes_filter definition"
        );
        assert!(
            src.contains("fn leaf_accept(tri: GpuMeshTri, bary: vec2<f32>, job_kind: u32) -> bool"),
            "{name} missing leaf_accept definition"
        );
        assert!(src.contains("const JOB_KIND_PRIMARY: u32 = 0u;"), "{name} missing JOB_KIND_PRIMARY");
        assert!(src.contains("const JOB_KIND_SHADOW: u32 = 1u;"), "{name} missing JOB_KIND_SHADOW");
        assert!(src.contains("const JOB_KIND_SECONDARY: u32 = 2u;"), "{name} missing JOB_KIND_SECONDARY");

        let stripped = strip_line_comments(src);
        assert_eq!(
            stripped.matches("inst_passes_filter(").count(),
            2,
            "{name} should have definition + one call to inst_passes_filter"
        );
        assert_eq!(
            stripped.matches("leaf_accept(").count(),
            2,
            "{name} should have definition + one call to leaf_accept"
        );
        assert!(
            !stripped.contains("!mesh_tri_cut_out(tri, th.y, th.z)"),
            "{name} still calls !mesh_tri_cut_out(tri, th.y, th.z) directly"
        );
    }

    assert!(gbuf.contains("fn hit_motion(h: MotionHit,"), "gbuffer missing hit_motion definition");
    let stripped_gbuf = strip_line_comments(&gbuf);
    assert_eq!(
        stripped_gbuf.matches("hit_motion(").count(),
        2,
        "gbuffer should have definition + one call to hit_motion"
    );
    let (_, fs_body) = stripped_gbuf.split_once("fn fs_gbuffer").expect("gbuffer missing fn fs_gbuffer");
    assert!(!fs_body.contains("var mv = select("), "fs_gbuffer still computes motion inline instead of via hit_motion");
}

#[test]
fn walk_sources_validate_with_naga() {
    for (name, src) in [("gbuffer", gbuffer_shader_source()), ("light", light_shader_source())] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    }
}

fn box_asset(id: &str, half: f32, height: f32, color: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, height], color, 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        height,
    )
}

fn cut_card_asset(id: &str) -> MeshAsset {
    let side = MESH_TEX_SIZE as usize;
    let mut checker = Vec::with_capacity(side * side * 4);
    for y in 0..side {
        for x in 0..side {
            let opaque = ((x / 32) + (y / 32)).is_multiple_of(2);
            checker.extend_from_slice(&[210, 190, 130, if opaque { 255 } else { 0 }]);
        }
    }
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![checker],
        MeshImportOptions::target_height(1.0).with_texture_size(MESH_TEX_SIZE),
    )
}

struct QualityRun {
    label: &'static str,
    frames: [GBufferReadback; 3],
    final_rgba: Vec<u8>,
}

struct ThreeFrameCapture {
    cameras: [Camera; 3],
    runs: [QualityRun; 2],
}

fn build_world_and_render_three_frames(ctx: &GpuContext) -> ThreeFrameCapture {
    let mut b = WorldBuilder::new();
    let room_a = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let room_b = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::SKY, true, 0);
    let room_c = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 1);
    // Quarter-turn doorway from Room A east edge (0) to Room B south edge (3).
    b.link_ex(room_a.at(2, 1), 0, room_b.at(1, 0), 3, EdgeKind::Open, false, 0.0);
    // Mirrored doorway from Room A north edge (1) to Room C south edge (3).
    b.link_ex(room_a.at(1, 2), 1, room_c.at(1, 0), 3, EdgeKind::Open, true, 0.0);

    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.12, 0.28, 0.62],
        horizon_color: [0.58, 0.72, 0.88],
        sun_dir: [0.35, -0.45, 0.82],
        sun_color: [1.0, 0.96, 0.88],
        sun_intensity: 2.4,
        ..SkySettings::default()
    };
    let world: World = b.finish(LevelMeta {
        name: "r2c walk seams".into(),
        spawn: Pose::new(room_a.at(1, 1), 0.35, 0.45, 0.25),
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_asset("crate_box", 0.22, 0.7, [0.85, 0.35, 0.2, 1.0]), false).unwrap();
    reg.add_mesh(cut_card_asset("cut_card"), false).unwrap();
    reg.add_mesh(box_asset("vm_gun", 0.04, 0.08, [0.32, 0.34, 0.38, 1.0]), false).unwrap();

    let cam_a = Camera {
        cell: room_a.at(1, 1),
        pos: [0.35, 0.45, EYE],
        yaw: 0.25,
        pitch: -0.08,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam_b = Camera {
        cell: room_a.at(1, 1),
        pos: [0.55, 0.45, EYE],
        yaw: 0.35,
        pitch: -0.08,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam_c = Camera {
        cell: room_b.at(1, 0),
        pos: [0.5, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.05,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };
    let cameras = [cam_a, cam_b, cam_c];

    let build_frame_for = |cam: &Camera| {
        let (fwd, right, up) = cam.basis();
        let vm_pos = [0, 1, 2].map(|k| cam.pos[k] + fwd[k] * 0.28 + right[k] * 0.13 - up[k] * 0.11);
        let placements = [
            MeshPlacement {
                mesh_id: "crate_box",
                pose: Pose::new(room_a.at(2, 1), 0.35, 0.72, 0.3),
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "crate_box",
                pose: Pose::new(room_b.at(1, 1), 0.5, 0.5, 0.2),
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "crate_box",
                pose: Pose::new(room_c.at(1, 1), 0.5, 0.5, 0.4),
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "cut_card",
                pose: Pose::new(room_a.at(2, 2), 0.35, 0.35, 0.4),
                ..Default::default()
            },
            MeshPlacement {
                mesh_id: "vm_gun",
                pose: Pose { cell: cam.cell, x: vm_pos[0], y: vm_pos[1], yaw: cam.yaw, mirror: cam.mirror },
                z_offset: vm_pos[2],
                tilt: MeshTilt::new(cam.pitch, cam.roll),
                view_model: true,
                ..Default::default()
            },
        ];
        reg.build_gpu_frame(&world, &placements)
    };
    let mesh_frames = [build_frame_for(&cam_a), build_frame_for(&cam_b), build_frame_for(&cam_c)];
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.55));

    let run_quality = |label: &'static str, quality: RayQuality| -> QualityRun {
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);

        let mut gbufs = Vec::with_capacity(3);
        let mut final_rgba = Vec::new();
        for i in 0..3 {
            let scene = FrameScene {
                world: Some(&world),
                camera: cameras[i],
                meshes: Some(&mesh_frames[i]),
                sky: world.meta.sky,
                fog_density: 0.0,
                reset_history: i == 0,
                ..FrameScene::default()
            };
            let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer readback");
            gbufs.push(g);
            if i == 2 {
                final_rgba = rgba;
            }
        }
        let [f1, f2, f3]: [GBufferReadback; 3] = gbufs.try_into().expect("three frames");
        QualityRun { label, frames: [f1, f2, f3], final_rgba }
    };

    let runs = [run_quality("ultra", RayQuality::Ultra), run_quality("low", RayQuality::Low)];
    ThreeFrameCapture { cameras, runs }
}

fn serialize_gbuffer(g: &GBufferReadback) -> Vec<u8> {
    let mut out = Vec::with_capacity(g.samples.len() * 61);
    for s in &g.samples {
        for c in s.pos {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&s.t.to_le_bytes());
        out.extend_from_slice(&s.cell.to_le_bytes());
        out.extend_from_slice(&s.portal_steps.to_le_bytes());
        out.extend_from_slice(&s.surf.to_le_bytes());
        out.extend_from_slice(&s.index.to_le_bytes());
        out.extend_from_slice(&s.part.to_le_bytes());
        out.extend_from_slice(&s.extra.to_le_bytes());
        out.push(u8::from(s.mirrored));
        for n in s.normal {
            out.extend_from_slice(&n.to_le_bytes());
        }
        for m in s.motion {
            out.extend_from_slice(&m.to_le_bytes());
        }
    }
    out
}

#[test]
fn gbuffer_dump_for_comparison() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("gbuffer_dump_for_comparison", &e);
            return;
        }
    };
    let cap = build_world_and_render_three_frames(&ctx);

    let out_dir = std::env::var_os("MANIFOLD_R2C_OUT").map(PathBuf::from);
    if let Some(dir) = &out_dir {
        std::fs::create_dir_all(dir).expect("create MANIFOLD_R2C_OUT");
    }

    for run in &cap.runs {
        if let Some(dir) = &out_dir {
            for (k, g) in run.frames.iter().enumerate() {
                let path = dir.join(format!("{}_frame{}.bin", run.label, k + 1));
                std::fs::write(&path, serialize_gbuffer(g)).expect("write gbuffer dump");
            }
            let rgba_path = dir.join(format!("{}.rgba", run.label));
            std::fs::write(&rgba_path, &run.final_rgba).expect("write rgba dump");
        }

        let f2 = &run.frames[1];
        let mesh_px = f2.samples.iter().filter(|s| s.surf == GBufferSample::SURF_MESH).count();
        let vm_px = f2
            .samples
            .iter()
            .filter(|s| (s.motion[0] + 16.0).abs() < 1e-2 && (s.motion[1] + 16.0).abs() < 1e-2)
            .count();
        let moving_floor_px = f2
            .samples
            .iter()
            .filter(|s| s.surf == GBufferSample::SURF_FLOOR && (s.motion[0].abs() > 1e-4 || s.motion[1].abs() > 1e-4))
            .count();
        assert!(mesh_px > 0, "{}: expected SURF_MESH samples", run.label);
        assert!(vm_px > 0, "{}: expected view-model motion (-16, -16) samples", run.label);
        assert!(moving_floor_px > 0, "{}: expected frame-2 static floor pixels with non-zero motion", run.label);
    }
}

#[test]
fn motion_matches_cpu_reprojection() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("motion_matches_cpu_reprojection", &e);
            return;
        }
    };
    let cap = build_world_and_render_three_frames(&ctx);
    let cam_a = cap.cameras[0];
    let cam_b = cap.cameras[1];
    let (a_fwd, a_right, a_up) = cam_a.basis();
    let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];

    for run in &cap.runs {
        let g = &run.frames[1];
        let (w, h) = (g.width as f32, g.height as f32);
        let aspect = w / h;
        let ptan = (cam_a.fov_y * 0.5).tan().max(1.0e-4);
        let pasp = aspect.max(1.0e-4);

        let mut checked = 0usize;
        let mut matched = 0usize;
        for py in 0..g.height {
            let ny = 1.0 - ((py as f32 + 0.5) / h) * 2.0;
            let cur_v = (py as f32 + 0.5) / h;
            for px in 0..g.width {
                let s = g.at(px, py);
                // View models carry sentinel motion (-16, -16) rather than static reprojection.
                if (s.motion[0] + 16.0).abs() < 0.5 && (s.motion[1] + 16.0).abs() < 0.5 {
                    continue;
                }
                checked += 1;
                let nx = ((px as f32 + 0.5) / w) * 2.0 - 1.0;
                let cur_u = (px as f32 + 0.5) / w;
                let dir_b = cam_b.ray(nx, ny, aspect);
                let unfolded = [
                    cam_b.pos[0] + dir_b[0] * s.t,
                    cam_b.pos[1] + dir_b[1] * s.t,
                    cam_b.pos[2] + dir_b[2] * s.t,
                ];
                let rel = [
                    unfolded[0] - cam_a.pos[0],
                    unfolded[1] - cam_a.pos[1],
                    unfolded[2] - cam_a.pos[2],
                ];
                let pz = dot(rel, a_fwd);
                if pz > 1.0e-3 {
                    let p_ndc_x = dot(rel, a_right) / (pz * ptan * pasp);
                    let p_ndc_y = dot(rel, a_up) / (pz * ptan);
                    let prev_u = 0.5 * (p_ndc_x + 1.0);
                    let prev_v = 0.5 * (1.0 - p_ndc_y);
                    let cpu_mv = [prev_u - cur_u, prev_v - cur_v];
                    if (s.motion[0] - cpu_mv[0]).abs() <= 2.0e-3 && (s.motion[1] - cpu_mv[1]).abs() <= 2.0e-3 {
                        matched += 1;
                    }
                } else {
                    assert!(
                        (s.motion[0] - 16.0).abs() < 0.1 && (s.motion[1] - 16.0).abs() < 0.1,
                        "{} ({px},{py}): behind camera A (pz={pz}) must read 16, got {:?}",
                        run.label,
                        s.motion
                    );
                    matched += 1;
                }
            }
        }
        assert!(checked > 0);
        let ratio = matched as f64 / checked as f64;
        assert!(
            ratio >= 0.99,
            "{}: motion reprojection matched only {matched}/{checked} ({:.2}%)",
            run.label,
            ratio * 100.0
        );
    }
}
