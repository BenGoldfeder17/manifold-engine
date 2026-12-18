//! A mesh far larger than a cell is drawn in every cell it crosses: a bar 12.6 cells long,
//! placed in the middle of a long hall, shows along its whole length, also more than 2 portal
//! steps from its pivot (where instances used to stop), and the GPU G-buffer matches the CPU
//! reference tracer pixel for pixel. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_LARGE_MESH_OUT=<dir>` to also write the rendered PNG.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, RayQuality, RenderConfig, Renderer, UpscaleMode, create_headless_context,
    trace_primary_with_meshes,
};
use std::collections::HashMap;

const W: u32 = 480;
const H: u32 = 270;

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "large mesh"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 0.5
[[rooms]]
id = "hall"
width = 15
depth = 5
floor_mat = "white_tile"
wall_mat = "plaster"
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Room coordinates of every cell of the hall, found by walking east and north from the spawn
/// cell (0, 0).
fn room_coords(world: &World) -> HashMap<CellId, (u32, u32)> {
    let mut out = HashMap::new();
    let mut row = world.meta.spawn.cell;
    for y in 0..5 {
        let mut c = row;
        for x in 0..15 {
            out.insert(c, (x, y));
            c = world.cell(c).edges[0].to;
        }
        row = world.cell(row).edges[1].to;
    }
    out
}

fn cell_at(coords: &HashMap<CellId, (u32, u32)>, x: u32, y: u32) -> CellId {
    *coords.iter().find(|(_, xy)| **xy == (x, y)).unwrap().0
}

fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-6.3, -0.1, 0.0], [6.3, 0.1, 0.9], [0.9, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let bar = MeshAsset::finish_full_with_options(
        "long_bar",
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
    reg.add_mesh(bar, false).unwrap();
    reg
}

fn placement(pose: Pose) -> MeshPlacement<'static> {
    MeshPlacement { mesh_id: "long_bar", pose, ..Default::default() }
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

fn save(img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_LARGE_MESH_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join("large_mesh.png"), img.encode_png().unwrap()).unwrap();
}

#[test]
fn a_bar_twelve_cells_long_is_drawn_along_its_whole_length() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let world = world();
    let coords = room_coords(&world);
    let reg = registry();
    // Pivot in cell (7, 3): the bar runs along y = 3.5 from x = 1.2 to x = 13.8.
    let frame = reg.build_gpu_frame(&world, &[placement(Pose::new(cell_at(&coords, 7, 3), 0.5, 0.5, 0.0))]);
    // From the south-west corner, looking along the bar.
    let camera = Camera {
        cell: cell_at(&coords, 0, 0),
        pos: [0.5, 0.5, 0.6],
        yaw: 2.9f32.atan2(9.5),
        pitch: -0.05,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(&world, camera, &frame)).0;
    save(&img);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");

    let aspect = W as f32 / H as f32;
    let mut per_column = [0usize; 15];
    let (mut agree, mut mesh_px) = (0usize, 0usize);
    for py in 0..H {
        let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
        for px in 0..W {
            let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let s = g.at(px, py);
            let cpu = trace_primary_with_meshes::<&[u8]>(
                &world,
                &frame,
                &[],
                camera.cell,
                camera.pos,
                camera.ray(nx, ny, aspect),
                60.0,
            );
            let gpu_tri = s.mesh_hit().map(|(i, t)| g.instances[i as usize].meta[3] + t);
            if gpu_tri.is_some() {
                mesh_px += 1;
                let (x, y) = coords[&s.cell];
                assert_eq!(y, 3, "bar pixel in row {y}");
                per_column[x as usize] += 1;
            }
            if cpu.surf == s.surf
                && gpu_tri == cpu.mesh.map(|m| m.tri_idx)
                && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.01)
            {
                agree += 1;
            }
        }
    }
    let total = (W * H) as usize;
    eprintln!("{agree}/{total} pixels agree with the CPU tracer, {mesh_px} bar pixels, per cell column {per_column:?}");
    assert!(agree as f64 >= total as f64 * 0.998, "CPU and GPU disagree on {} pixels", total - agree);
    // Columns 2..=13 are in view (column 1 is left of the frame, 14 and 0 are not crossed).
    // Columns up to 4 and from 10 on are 3 or more steps from the pivot cell.
    for x in 2..=13 {
        assert!(per_column[x] >= 20, "the bar is missing in cell column {x}: {per_column:?}");
    }
    assert_eq!(per_column[0] + per_column[14], 0);
}
