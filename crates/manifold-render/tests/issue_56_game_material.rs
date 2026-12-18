//! Game-owned material ids (`128..=254`) render with the override the game set from code, and
//! `Renderer::sync_material_overrides` uploads a change by writing only the changed layers,
//! growing the GPU array by a copy when it needs more. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_ISSUE56_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::World;
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 640;
const H: u32 = 480;
const FOV_Y_DEG: f32 = 50.0;
/// Eye height above the floor, cells.
const EYE: f32 = 0.3;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn solid(c: [u8; 3]) -> MaterialOverride {
    MaterialOverride::new(AtlasImage { width: 8, height: 8, rgba: [c[0], c[1], c[2], 255].repeat(64) })
}

/// A corridor 4 cells east, 1 wide, built-in materials everywhere.
fn corridor() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "issue56"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 4
depth = 1
ceil_z = 2.0
floor_mat = "white_tile"
wall_mat = "brick"
ceil_mat = "ceil_tile"
light_every = 1
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell `x` cells east of the spawn cell.
fn cell_at(world: &World, x: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

fn albedo_renderer(ctx: &GpuContext, world: &World) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r
}

/// Albedo view looking east along the corridor from the middle of its first cell.
fn frame(ctx: &GpuContext, r: &mut Renderer, reg: &AssetRegistry, world: &World, name: &str) -> Vec<u8> {
    let camera = Camera {
        cell: world.meta.spawn.cell,
        pos: [0.5, 0.5, EYE],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let meshes = reg.build_gpu_frame(world, &[]);
    let scene = FrameScene {
        world: Some(world),
        camera,
        meshes: Some(&meshes),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE56_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let png = AtlasImage { width: W, height: H, rgba: img.clone() }.encode_png().unwrap();
        std::fs::write(dir.join(format!("{name}.png")), png).unwrap();
    }
    img
}

/// Mean colour of the 5x5 pixels on the screen's middle column where the floor `depth` cells
/// ahead of the eye shows (the view is level).
fn floor_colour(img: &[u8], depth: f32) -> [f32; 3] {
    let tan = (FOV_Y_DEG.to_radians() * 0.5).tan();
    let row = (H as f32 * 0.5 * (1.0 + EYE / depth / tan)).round() as u32;
    let mut sum = [0.0f32; 3];
    for k in 0..25u32 {
        let (x, y) = (W / 2 + k % 5 - 2, row + k / 5 - 2);
        let i = ((y * W + x) * 4) as usize;
        for c in 0..3 {
            sum[c] += img[i + c] as f32 / 25.0;
        }
    }
    sum
}

/// Floor of the corridor's second cell (1.0 cell ahead) and third cell (2.0 cells ahead).
const NEAR: f32 = 1.0;
const FAR: f32 = 2.0;

fn is_near(c: [f32; 3], want: [u8; 3], tol: f32) -> bool {
    same(c, want.map(f32::from), tol)
}

fn same(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

#[test]
fn game_material_renders_and_updates_layer_by_layer() {
    let Some(ctx) = gpu() else { return };
    let mut world = corridor();
    let (near, far) = (cell_at(&world, 1), cell_at(&world, 2));
    world.cell_mut(near).floor_mat = 200;
    world.cell_mut(far).floor_mat = 208;

    // Eight game materials (24 layers) before the first upload: the GPU array holds exactly 24.
    const RED: [u8; 3] = [230, 20, 20];
    const BLUE: [u8; 3] = [20, 30, 230];
    const YELLOW: [u8; 3] = [230, 210, 20];
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(200, solid(RED)).unwrap();
    for k in 1..8u8 {
        reg.set_material_override(200 + k, solid([30 * k, 40, 40])).unwrap();
    }
    assert_eq!(reg.custom_pbr_layers.len(), 24);

    let mut r = albedo_renderer(&ctx, &world);
    assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 8);
    assert_eq!(r.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 0, "nothing changed since the upload");
    let img = frame(&ctx, &mut r, &reg, &world, "red");
    let (c_near, c_far_plain) = (floor_colour(&img, NEAR), floor_colour(&img, FAR));
    eprintln!("floor 200 with a red override: {c_near:?}; floor 208 without an override: {c_far_plain:?}");
    assert!(is_near(c_near, RED, 12.0), "material 200 does not show its override: {c_near:?}");

    // Without an override, a game id looks like built-in material 127 (its colours; the noise
    // of that material is seeded by the id, so texels differ a little).
    world.cell_mut(far).floor_mat = 127;
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));
    let c_127 = floor_colour(&frame(&ctx, &mut r, &reg, &world, "mat127"), FAR);
    eprintln!("the same floor as material 127: {c_127:?}");
    assert!(
        same(c_far_plain, c_127, 10.0),
        "material 208 without an override: {c_far_plain:?}, material 127: {c_127:?}"
    );
    world.cell_mut(far).floor_mat = 208;
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));

    // A change from code: only that slot's three layers are written, on the next sync.
    reg.set_material_override(200, solid(BLUE)).unwrap();
    assert_eq!(r.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 3);
    let c_near = floor_colour(&frame(&ctx, &mut r, &reg, &world, "blue"), NEAR);
    eprintln!("floor 200 after the blue re-set: {c_near:?}");
    assert!(is_near(c_near, BLUE, 12.0), "the re-set override did not reach the GPU: {c_near:?}");
    assert_eq!(r.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 0, "the next frame writes nothing");

    // A ninth slot needs layers 24..27: the array grows (old layers copied on the GPU) and only
    // the new layers are written.
    reg.set_material_override(208, solid(YELLOW)).unwrap();
    assert_eq!(r.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 3);
    let img = frame(&ctx, &mut r, &reg, &world, "grown");
    let (c_near, c_far) = (floor_colour(&img, NEAR), floor_colour(&img, FAR));
    eprintln!("after growing: floor 200 {c_near:?}, floor 208 {c_far:?}");
    assert!(is_near(c_near, BLUE, 12.0), "the grown array lost slot 200's layers: {c_near:?}");
    assert!(is_near(c_far, YELLOW, 12.0), "material 208 does not show its override: {c_far:?}");

    // Clearing rewrites no layer and brings the procedural look back.
    assert!(reg.clear_material_override(208));
    assert_eq!(r.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 0);
    let c_far = floor_colour(&frame(&ctx, &mut r, &reg, &world, "cleared"), FAR);
    assert!(
        same(c_far, c_far_plain, 1.0),
        "material 208 after its override was cleared: {c_far:?}, before it was set: {c_far_plain:?}"
    );
}
