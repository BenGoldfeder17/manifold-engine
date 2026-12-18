//! Many mesh instances per cell (issues #19 and #20): every instance is drawn and casts a
//! shadow, also past the 16th and 32nd instance of a cell (the shaders scan a cell's run 16 at a
//! time), and instances placed in any cell order reach the shaders sorted so the per-cell binary
//! search finds them. The GPU G-buffer is compared with the CPU reference tracer pixel by pixel.
//! Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_R1_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshInst, INST_FLAG_PORTAL_DUP, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GBufferSample, GpuContext, RayQuality, RenderConfig,
    Renderer, UpscaleMode, create_headless_context, trace_primary_with_meshes,
};

const W: u32 = 640;
const H: u32 = 360;
const SUN: [f32; 3] = [0.0, -0.6, 0.8];

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "many instances"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [0.0, -0.6, 0.8]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "yard"
x = 0.5
y = 0.5
[[rooms]]
id = "yard"
width = 5
depth = 5
floor_mat = "white_tile"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell at yard coordinates (x, y), walking east/north from the spawn cell (0, 0).
fn cell_at(world: &World, x: u32, y: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..y {
        c = world.cell(c).edges[1].to;
    }
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

/// A peg 0.06 cells wide and 0.1 tall.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.3, -0.3, 0.0], [0.3, 0.3, 1.0], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let peg = MeshAsset::finish_full(
        "peg",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.1,
    );
    reg.add_mesh(peg, false).unwrap();
    reg
}

fn placement(cell: u32, x: f32, y: f32) -> MeshPlacement<'static> {
    MeshPlacement { mesh_id: "peg", pose: Pose::new(cell, x, y, 0.3), ..Default::default() }
}

fn frame_scene<'a>(world: &'a World, camera: Camera, meshes: Option<&'a MeshGpuFrame>) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes,
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

fn renderer(ctx: &GpuContext, world: &World) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_R1_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

fn brightness(img: &[u8], i: usize) -> i32 {
    img[i * 4] as i32 + img[i * 4 + 1] as i32 + img[i * 4 + 2] as i32
}

/// Placement index of every instance of `frame`, in frame order. All pegs share one posed BVH
/// (issue 68), so the BVH or first triangle does not tell placements apart; the frame lists each
/// placement's instance in its own cell first, then its portal copies (`INST_FLAG_PORTAL_DUP`).
fn placement_index(frame: &MeshGpuFrame) -> Vec<usize> {
    let mut placed = 0;
    frame
        .instances
        .iter()
        .map(|i| {
            placed += usize::from(i.meta[2] & INST_FLAG_PORTAL_DUP == 0);
            placed - 1
        })
        .collect()
}

/// Index in `frame.instances` of every uploaded instance (the renderer sorts them by cell).
fn frame_index(frame: &MeshGpuFrame, uploaded: &[GpuMeshInst]) -> Vec<usize> {
    uploaded
        .iter()
        .map(|u| {
            let mut same = frame.instances.iter().enumerate().filter(|(_, f)| *f == u).map(|(j, _)| j);
            let j = same.next().expect("uploaded instance not in the frame");
            assert!(same.next().is_none(), "two identical instances in the frame");
            j
        })
        .collect()
}

/// Render `placements` seen from `camera` and check every placement: visible in the G-buffer,
/// identical to the CPU reference tracer, and casting a sun shadow on the floor.
fn check(ctx: &GpuContext, name: &str, world: &World, placements: &[MeshPlacement], camera: Camera) {
    let reg = registry();
    let frame = reg.build_gpu_frame(world, placements);
    let n = placements.len();
    assert!(frame.instances.iter().all(|i| i.bvh_root == frame.instances[0].bvh_root), "pegs do not share one BVH");
    let owners = placement_index(&frame);
    assert_eq!(owners.last().map(|k| k + 1), Some(n));
    let mut r = renderer(ctx, world);
    let bare = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, camera, None)).0;
    let lit = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, camera, Some(&frame))).0;
    save(&format!("{name}_bare.png"), &bare);
    save(&format!("{name}_lit.png"), &lit);
    let g: GBufferReadback = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    assert_eq!((g.width, g.height), (W, H));
    // What reached the GPU is sorted by cell.
    assert!(g.instances.windows(2).all(|w| w[0].cell <= w[1].cell), "instances uploaded unsorted");
    assert_eq!(g.instances.len(), frame.instances.len());
    let uploaded = frame_index(&frame, &g.instances);

    let aspect = W as f32 / H as f32;
    let sun = {
        let l = (SUN[0] * SUN[0] + SUN[1] * SUN[1] + SUN[2] * SUN[2]).sqrt();
        SUN.map(|v| v / l)
    };
    let mut visible = vec![0usize; n];
    let (mut agree, mut total) = (0usize, 0usize);
    let mut shadow_px = vec![0usize; n];
    let mut darkened = vec![0usize; n];
    for py in 0..H {
        let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
        for px in 0..W {
            let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
            let s: &GBufferSample = g.at(px, py);
            let gpu_owner = s.mesh_hit().map(|(inst, _)| owners[uploaded[inst as usize]]);
            if let Some(k) = gpu_owner {
                visible[k] += 1;
            }
            let cpu = trace_primary_with_meshes::<&[u8]>(
                world,
                &frame,
                &[],
                camera.cell,
                camera.pos,
                camera.ray(nx, ny, aspect),
                60.0,
            );
            let cpu_owner = cpu.mesh.map(|m| owners[m.inst_idx as usize]);
            total += 1;
            if cpu.surf == s.surf && cpu_owner == gpu_owner && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.02) {
                agree += 1;
            }
            // Sunlit floor points whose sun rays (centre and the shader's jitter extremes) are all
            // blocked by one and the same peg are in that peg's shadow.
            if s.surf == GBufferSample::SURF_FLOOR {
                let o = [s.pos[0], s.pos[1], s.pos[2] + 0.005];
                let mut owner = None;
                let mut all_same = true;
                for (jx, jy) in [(0.0, 0.0), (0.01, 0.01), (-0.01, -0.01), (0.01, -0.01), (-0.01, 0.01)] {
                    let d = [sun[0] + jx, sun[1] + jy, sun[2]];
                    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let d = d.map(|v| v / l);
                    let sky = trace_primary_with_meshes::<&[u8]>(world, &MeshGpuFrame::new(), &[], s.cell, o, d, 24.0);
                    let h = trace_primary_with_meshes::<&[u8]>(world, &frame, &[], s.cell, o, d, 24.0);
                    let who = h.mesh.map(|m| owners[m.inst_idx as usize]);
                    if owner.is_none() && who.is_some() {
                        owner = who;
                    }
                    all_same &= sky.surf == 12 && who.is_some() && who == owner;
                }
                if let (Some(k), true) = (owner, all_same) {
                    shadow_px[k] += 1;
                    let i = (py * W + px) as usize;
                    if brightness(&lit, i) + 60 < brightness(&bare, i) {
                        darkened[k] += 1;
                    }
                }
            }
        }
    }
    let ratio = agree as f64 / total as f64;
    eprintln!("{name}: CPU/GPU agree on {agree}/{total} pixels ({:.3}%)", ratio * 100.0);
    eprintln!("{name}: visible px per placement {visible:?}");
    eprintln!("{name}: shadow px per placement {shadow_px:?}, darkened {darkened:?}");
    assert!(ratio >= 0.995, "{name}: CPU and GPU disagree on {} pixels", total - agree);
    for k in 0..n {
        assert!(visible[k] >= 20, "{name}: placement {k} is not drawn ({} px)", visible[k]);
        assert!(shadow_px[k] >= 10, "{name}: placement {k} has no unshared shadow to test ({} px)", shadow_px[k]);
        assert!(
            darkened[k] * 10 >= shadow_px[k] * 9,
            "{name}: placement {k} casts no shadow: {} of {} shadowed floor px are darker",
            darkened[k],
            shadow_px[k]
        );
    }
}

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// Camera above the point `(x, y)` of the yard, looking almost straight down.
fn camera_above(world: &World, x: f32, y: f32, z: f32) -> Camera {
    let (cx, cy) = (x.floor() as u32, y.floor() as u32);
    Camera {
        cell: cell_at(world, cx, cy),
        pos: [x - cx as f32, y - cy as f32, z],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.5,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    }
}

#[test]
fn forty_instances_in_one_cell_are_all_drawn_and_all_cast_shadows() {
    let Some(ctx) = gpu() else { return };
    let world = world();
    let cell = cell_at(&world, 2, 2);
    // 8 columns x 5 rows, all inside the middle cell; row spacing leaves room for the shadows
    // (the sun is to the south, so each shadow falls 0.075 cells north of its peg).
    let placements: Vec<_> =
        (0..40).map(|k| placement(cell, 0.08 + 0.12 * (k % 8) as f32, 0.1 + 0.2 * (k / 8) as f32)).collect();
    check(&ctx, "one_cell", &world, &placements, camera_above(&world, 2.5, 2.5, 1.4));
}

#[test]
fn forty_instances_listed_out_of_cell_order_are_all_drawn_and_all_cast_shadows() {
    let Some(ctx) = gpu() else { return };
    let world = world();
    // Four cells around the yard's centre, listed round-robin so consecutive placements are in
    // different cells; the pegs nearest the shared edges overlap them and are copied across.
    let cells = [
        cell_at(&world, 2, 2),
        cell_at(&world, 3, 2),
        cell_at(&world, 2, 3),
        cell_at(&world, 3, 3),
    ];
    let placements: Vec<_> = (0..40)
        .map(|k| {
            let i = k / 4;
            placement(
                cells[k % 4],
                0.1 + 0.2 * (i % 5) as f32 - 0.08 * (k % 2) as f32 + 0.07,
                0.3 + 0.4 * (i / 5) as f32,
            )
        })
        .collect();
    let frame = registry().build_gpu_frame(&world, &placements);
    assert!(frame.instances.len() > 40, "no instance crosses a cell edge");
    assert!(frame.instances.windows(2).any(|w| w[0].cell > w[1].cell));
    check(&ctx, "four_cells", &world, &placements, camera_above(&world, 3.02, 3.03, 1.6));
}
