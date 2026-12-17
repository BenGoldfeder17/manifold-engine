//! Pitch and roll of mesh instances (issue #21): a clearly asymmetric mesh at non-trivial yaw,
//! pitch and roll, in a plain and in a mirrored chart, is drawn by the GPU exactly where the CPU
//! reference tracer puts it (same pixels, same triangles, same distances and normals).
//! Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_R1_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshNode, MeshTilt, PartBuilder, starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context, trace_primary_with_meshes,
};

const W: u32 = 480;
const H: u32 = 270;

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "tilt"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 1.5
y = 0.5
[[rooms]]
id = "hall"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

fn cell_at(world: &World, x: u32, y: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    let x0 = 1; // spawn is in column 1, row 0
    for _ in 0..y {
        c = world.cell(c).edges[1].to;
    }
    for _ in x0..x {
        c = world.cell(c).edges[0].to;
    }
    for _ in x..x0 {
        c = world.cell(c).edges[2].to;
    }
    c
}

/// A body with an arm on its left (+y) side and a nose on its front (+x), so every rotation
/// and mirror shows.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.3, -0.15, 0.0], [0.3, 0.15, 0.4], [0.8, 0.8, 0.8, 1.0], 0.6, 0.0);
    pb.add_box([-0.05, 0.15, 0.2], [0.05, 0.6, 0.3], [0.2, 0.8, 0.3, 1.0], 0.6, 0.0);
    pb.add_box([0.3, -0.05, 0.3], [0.7, 0.05, 0.4], [0.9, 0.2, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let m = MeshAsset::finish_full(
        "lopsided",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.22,
    );
    reg.add_mesh(m, false).unwrap();
    reg
}

fn placement(pose: Pose, z: f32, tilt: MeshTilt) -> MeshPlacement<'static> {
    MeshPlacement { mesh_id: "lopsided", pose, z_offset: z, tilt, ..Default::default() }
}

fn frame_scene<'a>(world: &'a World, camera: Camera, meshes: &'a MeshGpuFrame) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(meshes),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_R1_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

/// Render one placement and compare every pixel with the CPU tracer. Returns the number of
/// mesh pixels.
fn compare(
    ctx: &GpuContext,
    name: &str,
    world: &World,
    reg: &AssetRegistry,
    p: MeshPlacement,
    camera: Camera,
) -> usize {
    let frame = reg.build_gpu_frame(world, &[p]);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.5)));
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, camera, &frame)).0;
    save(&format!("{name}.png"), &img);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    let aspect = W as f32 / H as f32;
    let (mut agree, mut mesh_px, mut normal_ok) = (0usize, 0usize, 0usize);
    for py in 0..H {
        let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
        for px in 0..W {
            let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let s = g.at(px, py);
            let cpu = trace_primary_with_meshes::<&[u8]>(
                world,
                &frame,
                &[],
                camera.cell,
                camera.pos,
                camera.ray(nx, ny, aspect),
                60.0,
            );
            // GPU (instance, triangle relative to it) against the CPU hit, compared by the
            // instance's first triangle so the upload order does not matter.
            let gpu_tri = s.mesh_hit().map(|(i, t)| g.instances[i as usize].meta[3] + t);
            let cpu_tri = cpu.mesh.map(|m| m.tri_idx);
            if gpu_tri.is_some() {
                mesh_px += 1;
            }
            if cpu.surf == s.surf && gpu_tri == cpu_tri && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.01) {
                agree += 1;
                if let Some(m) = cpu.mesh {
                    let d = m.normal[0] * s.normal[0] + m.normal[1] * s.normal[1] + m.normal[2] * s.normal[2];
                    normal_ok += (d > 0.995) as usize;
                }
            }
        }
    }
    let total = (W * H) as usize;
    eprintln!("{name}: {agree}/{total} pixels agree, {mesh_px} mesh pixels, {normal_ok} with matching normals");
    assert!(agree as f64 >= total as f64 * 0.998, "{name}: CPU and GPU disagree on {} pixels", total - agree);
    assert!(normal_ok as f64 >= mesh_px as f64 * 0.99, "{name}: normals differ on {} mesh pixels", mesh_px - normal_ok);
    mesh_px
}

#[test]
fn tilted_asymmetric_mesh_matches_the_cpu_tracer_in_plain_and_mirrored_charts() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let world = world();
    let reg = registry();
    let cell = cell_at(&world, 1, 1);
    let camera = Camera {
        cell: cell_at(&world, 1, 0),
        pos: [0.5, 0.35, 0.6],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.1,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };
    let tilt = MeshTilt::new(0.5, -0.6);
    let yaw = 0.7;
    let upright = compare(
        &ctx,
        "tilt_upright",
        &world,
        &reg,
        placement(Pose::new(cell, 0.5, 0.5, yaw), 0.35, MeshTilt::NONE),
        camera,
    );
    let tilted =
        compare(&ctx, "tilt_plain", &world, &reg, placement(Pose::new(cell, 0.5, 0.5, yaw), 0.35, tilt), camera);
    let mirrored = compare(
        &ctx,
        "tilt_mirrored",
        &world,
        &reg,
        placement(Pose { mirror: true, ..Pose::new(cell, 0.5, 0.5, yaw) }, 0.3, tilt),
        camera,
    );
    for n in [upright, tilted, mirrored] {
        assert!(n > 1500, "the mesh covers only {n} pixels");
    }
    // Near the cell edge, a tilted mesh is copied into the neighbour and drawn from both cells.
    let edge = compare(
        &ctx,
        "tilt_edge",
        &world,
        &reg,
        placement(Pose::new(cell, 0.9, 0.5, 0.0), 0.3, MeshTilt::new(-1.2, 0.3)),
        camera,
    );
    assert!(edge > 800);
}
