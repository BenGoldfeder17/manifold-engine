//! Issue 71: thin meshes lying on the floor along a road (kart kerbs) are expensive to trace,
//! because every ray step in a cell tests each instance listed in that cell. This ignored timing
//! run renders a 60 x 20 open-sky road with 480 flat kerb pieces along its two edges, from a low
//! camera looking down the road at 1920x1080, and prints ms per frame and the instance counts,
//! with the same view without meshes for reference:
//! `cargo test -p manifold-render --test issue_71_kerb_cost -- --ignored --nocapture`.
//! Skips when no hardware GPU is available.

use std::time::Instant;

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, Pose, World};
use manifold_render::{BackendPreference, FrameScene, RenderConfig, Renderer, create_headless_context};

const LEN: u32 = 60;
const WIDTH: u32 = 20;
const SIZE: (u32, u32) = (1920, 1080);
const WARM_UP: usize = 10;
const TIMED: usize = 60;

fn world() -> World {
    let toml = format!(
        r#"
name = "kerb road"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.8, 0.25, 0.5]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "road"
x = 0.5
y = 0.5
[[rooms]]
id = "road"
width = {LEN}
depth = {WIDTH}
floor_mat = "white_tile"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#
    );
    LevelBlueprint::from_toml_str(&toml).and_then(|b| b.compile()).expect("test world")
}

/// Cells of the road room, `cells[y][x]`, walking east and north from the spawn cell.
fn cells(world: &World) -> Vec<Vec<CellId>> {
    let mut rows = Vec::new();
    let mut start = world.meta.spawn.cell;
    for _ in 0..WIDTH {
        let mut row = Vec::new();
        let mut c = start;
        for _ in 0..LEN {
            row.push(c);
            c = world.cell(c).edges[0].to;
        }
        rows.push(row);
        start = world.cell(start).edges[1].to;
    }
    rows
}

/// A kerb piece: 2 cells long (local x), 0.3 wide, 0.035 tall, a red and a white half
/// (24 triangles), lying on the floor.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-1.0, -0.15, 0.0], [0.0, 0.15, 0.035], [0.85, 0.1, 0.1, 1.0], 0.7, 0.0);
    pb.add_box([0.0, -0.15, 0.0], [1.0, 0.15, 0.035], [0.95, 0.95, 0.95, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let kerb = MeshAsset::finish_full_with_options(
        "test_kerb",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::scale(1.0),
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(kerb, false).unwrap();
    reg
}

/// 240 kerb pieces along each road edge (rows 6 and 13), one every quarter cell.
fn kerbs(cells: &[Vec<CellId>]) -> Vec<MeshPlacement<'static>> {
    let mut out = Vec::new();
    for row in [6usize, 13] {
        for k in 0..240 {
            let x = 0.125 + 0.25 * k as f32;
            let cx = x.floor() as usize;
            out.push(MeshPlacement {
                mesh_id: "test_kerb",
                pose: Pose::new(cells[row][cx], x - cx as f32, 0.5, 0.0),
                ..Default::default()
            });
        }
    }
    out
}

/// Low camera at the west end of the road, between the kerbs, looking east down the road.
fn camera(cells: &[Vec<CellId>]) -> Camera {
    Camera {
        cell: cells[10][1],
        pos: [0.5, 0.0, 0.3],
        yaw: 0.0,
        pitch: -0.08,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    }
}

/// Milliseconds per frame of `TIMED` frames after `WARM_UP`, each submitted and waited for.
fn time_frames(
    ctx: &manifold_render::GpuContext,
    r: &mut Renderer,
    world: &World,
    camera: Camera,
    meshes: Option<&MeshGpuFrame>,
) -> Vec<f64> {
    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("issue71-target"),
        size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut ms = Vec::new();
    for f in 0..WARM_UP + TIMED {
        let scene = FrameScene {
            world: Some(world),
            camera,
            meshes,
            sky: world.meta.sky,
            fog_density: 0.0,
            time_secs: f as f32 / 60.0,
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let t0 = Instant::now();
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("issue71-enc") });
        r.render_frame(&ctx.device, &ctx.queue, &mut enc, &view, &scene);
        ctx.queue.submit([enc.finish()]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU frame");
        if f >= WARM_UP {
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    ms
}

fn summary(ms: &mut [f64]) -> String {
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    format!(
        "mean {:.2}, median {:.2}, min {:.2}, max {:.2} ms/frame over {} frames",
        mean,
        ms[ms.len() / 2],
        ms[0],
        ms[ms.len() - 1],
        ms.len()
    )
}

#[test]
#[ignore = "timing; run with --ignored --nocapture"]
fn kerb_scene_frame_time() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let world = world();
    let cells = cells(&world);
    let placements = kerbs(&cells);
    let frame = registry().build_gpu_frame(&world, &placements);
    assert_eq!(placements.len(), 480);
    assert!(frame.limit_warnings().is_empty());

    // Instances per cell: the kerb rows themselves and the road rows next to them.
    let per_cell = |row: usize| -> String {
        let n: usize =
            (0..LEN as usize).map(|x| frame.instances.iter().filter(|i| i.cell == cells[row][x]).count()).sum();
        format!("{:.1}", n as f64 / LEN as f64)
    };
    let busiest =
        cells.iter().flatten().map(|&c| frame.instances.iter().filter(|i| i.cell == c).count()).max().unwrap_or(0);

    let cfg = RenderConfig { output_size: SIZE, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));
    let cam = camera(&cells);
    let mut with = time_frames(&ctx, &mut r, &world, cam, Some(&frame));
    let mut without = time_frames(&ctx, &mut r, &world, cam, None);
    eprintln!(
        "issue 71 kerb scene ({}x{}, {} on {} [{}]): {} placements, {} instances (mean per cell: kerb rows {} / {}, rows next to them {} / {} / {} / {}; busiest cell {}), {} triangles",
        SIZE.0,
        SIZE.1,
        r.active_upscaler().as_str(),
        ctx.report.name,
        ctx.report.backend,
        placements.len(),
        frame.instances.len(),
        per_cell(6),
        per_cell(13),
        per_cell(5),
        per_cell(7),
        per_cell(12),
        per_cell(14),
        busiest,
        frame.tri_count()
    );
    eprintln!("  with kerbs   : {}", summary(&mut with));
    eprintln!("  without meshes: {}", summary(&mut without));

    // `MANIFOLD_ISSUE71_OUT=<dir>`: also write one frame of the kerb scene, to compare builds.
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE71_OUT") {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = manifold_assets::AtlasImage { width: w, height: h, rgba };
        std::fs::write(dir.join("kerb_scene.png"), img.encode_png().unwrap()).unwrap();
    }
}
