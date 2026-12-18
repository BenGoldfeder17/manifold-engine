//! Material texture overrides (`assets/textures/custom/`) are filtered on primary hits: a
//! distant floor averages its texels through mips instead of aliasing, a wall seen up close is
//! magnified bilinearly, `scale` repeats the image across a cell, and the ORM layer's mips do not
//! rewrite occlusion from its alpha (the emission mask). Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_ISSUE55_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::consts::WALL_T;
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
const FLOOR: &str = "white_tile";
const WALL: &str = "brick";

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// A `256x256` RGBA8 layer with texel `(x, y)` = `f(x, y)`.
fn layer(f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    (0..256 * 256u32).flat_map(|i| f(i % 256, i / 256)).collect()
}

fn grey(v: u8) -> [u8; 4] {
    [v, v, v, 255]
}

/// ORM texel: no occlusion, mid roughness, dielectric, no emission.
const ORM_PLAIN: [u8; 4] = [255, 200, 0, 0];

/// Override the built-in material `slug` (only it) with `albedo` and `orm` at `scale`.
fn override_material(reg: &mut AssetRegistry, slug: &str, albedo: Vec<u8>, orm: Vec<u8>, scale: f32) {
    let slot = reg.materials.iter().find(|m| m.slug == slug).expect("built-in material").id as usize;
    reg.custom_pbr_layers = vec![albedo, layer(|_, _| [128, 128, 255, 255]), orm];
    reg.custom_pbr_slots = [u32::MAX; 256];
    reg.custom_pbr_slots[slot] = 0;
    reg.custom_pbr_emissive[slot] = [0.0, 0.0, 0.0, 1.0]; // overridden, no emission
    reg.custom_pbr_scale[slot] = scale;
}

/// One room `width` cells east-west by `depth` north-south, floor `FLOOR`, walls `WALL`.
fn room(width: u32, depth: u32) -> World {
    LevelBlueprint::from_toml_str(&format!(
        r#"
name = "issue55"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = {width}
depth = {depth}
ceil_z = 2.0
floor_mat = "{FLOOR}"
wall_mat = "{WALL}"
ceil_mat = "ceil_tile"
light_every = 1
"#
    ))
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell at room coordinates `(x, y)` (east, north of the spawn cell `(0, 0)`).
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

/// Camera in room cell `(cx, cy)` at local `pos`, looking east (`yaw` 0), level.
fn camera(world: &World, cx: u32, cy: u32, pos: [f32; 3]) -> Camera {
    Camera {
        cell: cell_at(world, cx, cy),
        pos,
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    }
}

/// Renderer for the albedo view of `world`.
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

/// Albedo view of `world` from `camera` with `reg`'s overrides.
fn render(ctx: &GpuContext, reg: &AssetRegistry, world: &World, camera: Camera, name: &str) -> Vec<u8> {
    let mut r = albedo_renderer(ctx, world);
    assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, reg), 1, "one overridden material slot");
    frame(ctx, &mut r, reg, world, camera, name)
}

/// One frame of `r` (overrides already uploaded) from `camera`.
fn frame(
    ctx: &GpuContext,
    r: &mut Renderer,
    reg: &AssetRegistry,
    world: &World,
    camera: Camera,
    name: &str,
) -> Vec<u8> {
    let frame = reg.build_gpu_frame(world, &[]);
    let scene = FrameScene {
        world: Some(world),
        camera,
        meshes: Some(&frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE55_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let png = manifold_assets::AtlasImage { width: W, height: H, rgba: img.clone() }.encode_png().unwrap();
        std::fs::write(dir.join(format!("{name}.png")), png).unwrap();
    }
    img
}

/// Mean of r, g, b of pixel `(x, y)`, `0..255`.
fn luma(img: &[u8], x: u32, y: u32) -> f32 {
    let i = ((y * W + x) * 4) as usize;
    (img[i] as f32 + img[i + 1] as f32 + img[i + 2] as f32) / 3.0
}

/// Mean luma of the 3x3 pixels around `(x, y)`.
fn luma3(img: &[u8], x: u32, y: u32) -> f32 {
    (0..9).map(|k| luma(img, x + k % 3 - 1, y + k / 3 - 1)).sum::<f32>() / 9.0
}

/// Screen column of a point `lateral` cells to the left (+) of the view axis at `depth` cells.
fn column(lateral: f32, depth: f32) -> u32 {
    let tan = (FOV_Y_DEG.to_radians() * 0.5).tan();
    let ndc = -lateral / (depth * tan * W as f32 / H as f32);
    ((ndc + 1.0) * 0.5 * W as f32).round() as u32
}

#[test]
fn distant_floor_is_averaged_not_aliased() {
    let Some(ctx) = gpu() else { return };
    // 24 cells east-west, 3 north-south; one-texel black / white checker on the floor.
    let w = room(24, 3);
    let mut reg = AssetRegistry::builtin_starter();
    override_material(
        &mut reg,
        FLOOR,
        layer(|x, y| grey(if (x + y) % 2 == 0 { 0 } else { 255 })),
        layer(|_, _| ORM_PLAIN),
        1.0,
    );
    // Eye 0.3 cells above the floor in the middle row, looking along the room.
    let (eye, depth) = (0.3f32, 12.0f32);
    let img = render(&ctx, &reg, &w, camera(&w, 0, 1, [0.5, 0.5, eye]), "distant_floor");
    // The floor `depth` cells ahead is on this row (the view is level); its middle 80 pixels
    // (the floor there is about 130 pixels wide).
    let tan = (FOV_Y_DEG.to_radians() * 0.5).tan();
    let row = (H as f32 * 0.5 * (1.0 + eye / depth / tan)).round() as u32;
    let lum: Vec<f32> = (W / 2 - 40..W / 2 + 40).map(|x| luma(&img, x, row) / 255.0).collect();
    let mean = lum.iter().sum::<f32>() / lum.len() as f32;
    let sd = (lum.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / lum.len() as f32).sqrt();
    eprintln!("distant floor, row {row}: mean {mean:.3}, sd {sd:.3}");
    assert!(sd < 0.1, "the distant checker floor aliases: luminance sd {sd:.3} (mean {mean:.3}) on row {row}");
    // Averaged, not just dark or bright: the albedo mips average in linear light (sRGB ~0.73),
    // the bilinear blend of the two texels is 0.5.
    assert!((0.4..0.85).contains(&mean), "the distant floor is not mid-grey: mean {mean:.3}");
}

#[test]
fn close_up_is_bilinear() {
    let Some(ctx) = gpu() else { return };
    // One cell; the east wall (its face WALL_T inside the cell edge) carries a checker of
    // 8x8-texel squares; eye 0.1 cells from it.
    let w = room(1, 1);
    let mut reg = AssetRegistry::builtin_starter();
    override_material(
        &mut reg,
        WALL,
        layer(|x, y| grey(if (x / 8 + y / 8) % 2 == 0 { 0 } else { 255 })),
        layer(|_, _| ORM_PLAIN),
        1.0,
    );
    let img = render(&ctx, &reg, &w, camera(&w, 0, 0, [0.9 - WALL_T, 0.5, 0.6]), "close_up");
    // About 32 texels (4 squares) across the 640-pixel row: every square edge is a ramp of
    // about 20 pixels with filtering, a step without.
    let row: Vec<f32> = (0..W).map(|x| luma(&img, x, H / 2)).collect();
    let (lo, hi) = row.iter().fold((255f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let between = row.iter().filter(|&&v| v > lo + 0.1 * (hi - lo) && v < lo + 0.9 * (hi - lo)).count();
    let edges = row.windows(2).filter(|p| (p[0] < (lo + hi) * 0.5) != (p[1] < (lo + hi) * 0.5)).count();
    eprintln!("close-up: range {lo:.0}..{hi:.0}, {edges} edges, {between} pixels between the two colours");
    assert!(hi - lo > 150.0, "the close-up checker lost its contrast: {lo:.0}..{hi:.0}");
    assert!(edges >= 2, "the scanline crosses only {edges} square edges");
    assert!(
        between >= 12,
        "square edges are not filtered: {between} pixels between the two colours over {edges} edges"
    );
}

/// Distance from the eye at x = 0.5 of the corridor's first cell to its end wall's face.
const END_WALL: f32 = 3.5 - WALL_T;

/// Black / white stripes across the end wall of a corridor at `scale`: how many stripes a
/// scanline crosses within the wall's one cell, from 0.1 to 0.9 across it (the side walls stand
/// WALL_T inside the cell's edges).
fn stripes_across_a_cell(ctx: &GpuContext, scale: f32, name: &str) -> usize {
    // Corridor 4 cells east, 1 wide.
    let w = room(4, 1);
    let mut reg = AssetRegistry::builtin_starter();
    override_material(
        &mut reg,
        WALL,
        layer(|x, _| grey(if x < 128 { 0 } else { 255 })),
        layer(|_, _| ORM_PLAIN),
        scale,
    );
    let img = render(ctx, &reg, &w, camera(&w, 0, 0, [0.5, 0.5, 0.6]), name);
    let (left, right) = (column(0.4, END_WALL), column(-0.4, END_WALL));
    let row: Vec<bool> = (left..=right).map(|x| luma(&img, x, H / 2) > 127.5).collect();
    row.windows(2).filter(|p| p[0] != p[1]).count() + 1
}

#[test]
fn scale_halves_the_pattern() {
    let Some(ctx) = gpu() else { return };
    let one = stripes_across_a_cell(&ctx, 1.0, "scale_1");
    let half = stripes_across_a_cell(&ctx, 0.5, "scale_0_5");
    eprintln!("stripes across one cell: scale 1.0 -> {one}, scale 0.5 -> {half}");
    assert_eq!(one, 2, "scale 1.0: one image (a black and a white stripe) per cell");
    assert_eq!(half, 2 * one, "scale 0.5: the image repeats twice across the cell");
    // A scale written straight into the registry outside [0.001, 1] is used as 1.0.
    assert_eq!(stripes_across_a_cell(&ctx, 7.0, "scale_7"), one);
    assert_eq!(stripes_across_a_cell(&ctx, f32::NAN, "scale_nan"), one);
    assert_eq!(stripes_across_a_cell(&ctx, 0.0005, "scale_0_0005"), one);
}

/// The smallest scale the loaders accept is the one the shader clamps to, so no accepted scale
/// is drawn larger than asked.
#[test]
fn smallest_scale_is_the_shaders() {
    use manifold_assets::starter::{MIN_OVERRIDE_SCALE, checked_override_scale};
    let src = manifold_render::light_shader_source();
    let line = src.lines().find(|l| l.contains("fn custom_pbr_scale(")).expect("custom_pbr_scale in light.wgsl");
    let lit = line.split("params[m].x,").nth(1).and_then(|r| r.split(')').next()).expect("max(params[m].x, <min>)");
    assert_eq!(lit.trim().parse::<f32>().unwrap(), MIN_OVERRIDE_SCALE, "{line}");
    assert_eq!(checked_override_scale(MIN_OVERRIDE_SCALE), Ok(MIN_OVERRIDE_SCALE));
    assert!(checked_override_scale(MIN_OVERRIDE_SCALE * 0.99).is_err());
}

/// Frame time (High quality, 1280x720, 240 frames) of a 12 x 12 room whose floor, walls and
/// ceiling are all overridden, and of the same room without overrides. Timing only; run with
/// `cargo test -p manifold-render --test issue_55_filtered_overrides -- --ignored --nocapture`.
/// Uses `upload_custom_pbr_materials` (scale 1.0), which every renderer version has, so the
/// numbers can be compared across versions.
#[test]
#[ignore]
fn override_frame_time() {
    let Some(ctx) = gpu() else { return };
    let w = room(12, 12);
    let size = (1280u32, 720u32);
    let frames = 240u32;
    let time = |overrides: bool| -> f64 {
        let mut reg = AssetRegistry::builtin_starter();
        if overrides {
            let detail = |x: u32, y: u32| grey(((x * 7 + y * 13) % 256) as u8);
            reg.custom_pbr_layers.clear();
            for slug in [FLOOR, WALL, "ceil_tile"] {
                let slot = reg.materials.iter().find(|m| m.slug == slug).unwrap().id as usize;
                reg.custom_pbr_slots[slot] = reg.custom_pbr_layers.len() as u32;
                reg.custom_pbr_layers.extend([
                    layer(detail),
                    layer(|_, _| [128, 128, 255, 255]),
                    layer(|_, _| ORM_PLAIN),
                ]);
                reg.custom_pbr_emissive[slot] = [0.0, 0.0, 0.0, 1.0];
            }
        }
        let cfg = RenderConfig { quality: RayQuality::High, output_size: size, ..RenderConfig::default() };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w, &LightBake::flat(w.len(), 0.35)));
        r.upload_custom_pbr_materials(
            &ctx.device,
            &ctx.queue,
            &reg.custom_pbr_layers,
            &reg.custom_pbr_slots,
            &reg.custom_pbr_emissive,
        );
        let frame = reg.build_gpu_frame(&w, &[]);
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("issue55-timing"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut run = |n: u32| {
            let t0 = std::time::Instant::now();
            for f in 0..n {
                // Turn slowly so every frame sees floor, walls and ceiling from a new angle.
                let cam = Camera { yaw: f as f32 * 0.01, pitch: -0.2, ..camera(&w, 5, 5, [0.5, 0.5, 0.6]) };
                let scene = FrameScene {
                    world: Some(&w),
                    camera: cam,
                    meshes: Some(&frame),
                    fog_density: 0.0,
                    reset_history: f == 0,
                    ..FrameScene::default()
                };
                let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                r.render_frame(&ctx.device, &ctx.queue, &mut enc, &view, &scene);
                ctx.queue.submit([enc.finish()]);
            }
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            t0.elapsed().as_secs_f64() * 1000.0 / n as f64
        };
        run(16); // warm-up
        run(frames)
    };
    for round in 0..3 {
        let (with, without) = if round % 2 == 0 {
            (time(true), time(false))
        } else {
            let n = time(false);
            (time(true), n)
        };
        eprintln!("round {round}: overridden {with:.2} ms/frame, procedural {without:.2} ms/frame");
    }
}

/// A registry without overrides, uploaded after one with them (the next level of a game), clears
/// them: the floor shows its procedural material again.
#[test]
fn an_upload_without_overrides_clears_them() {
    let Some(ctx) = gpu() else { return };
    let w = room(4, 1);
    let mut reg = AssetRegistry::builtin_starter();
    override_material(&mut reg, FLOOR, layer(|_, _| [230, 20, 20, 255]), layer(|_, _| ORM_PLAIN), 1.0);
    let mut r = albedo_renderer(&ctx, &w);
    let cam = Camera { pitch: -0.6, ..camera(&w, 0, 0, [0.5, 0.5, 0.6]) };
    let floor_px = |img: &[u8]| {
        let i = (((H * 3 / 4) * W + W / 2) * 4) as usize;
        [img[i], img[i + 1], img[i + 2]]
    };
    assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 1);
    let red = floor_px(&frame(&ctx, &mut r, &reg, &w, cam, "clear_before"));
    let plain = AssetRegistry::builtin_starter();
    assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &plain), 0);
    let tile = floor_px(&frame(&ctx, &mut r, &plain, &w, cam, "clear_after"));
    eprintln!("floor with the override {red:?}, after clearing {tile:?}");
    assert!(red[0] > 200 && red[1] < 50 && red[2] < 50, "the override is not on the floor: {red:?}");
    // The procedural white tile is a nearly neutral grey (about [112, 117, 125] here), not red.
    assert!(
        tile[0].abs_diff(tile[1]) < 40 && tile[1] > 60 && tile[2] > 60,
        "the override stayed after clearing: {tile:?}"
    );
}

#[test]
fn orm_mask_does_not_rewrite_occlusion() {
    let Some(ctx) = gpu() else { return };
    // Flat albedo 200; ORM: left half no occlusion and no emission (alpha 0), right half full
    // occlusion and emissive (alpha 255). Emission is off for the slot.
    let w = room(4, 1);
    let mut reg = AssetRegistry::builtin_starter();
    let orm = layer(|x, _| if x < 128 { ORM_PLAIN } else { [0, 200, 0, 255] });
    override_material(&mut reg, WALL, layer(|_, _| grey(200)), orm, 1.0);
    let img = render(&ctx, &reg, &w, camera(&w, 0, 0, [0.5, 0.5, 0.6]), "orm_mask");
    let a = luma3(&img, column(0.25, END_WALL), H / 2);
    let b = luma3(&img, column(-0.25, END_WALL), H / 2);
    let (full, occluded) = (a.max(b), a.min(b));
    eprintln!("orm mask: quarter points {a:.1} and {b:.1}");
    // Unoccluded half: the full albedo; occluded half: 0.6 of it (the shader's occlusion floor).
    assert!((full - 200.0).abs() <= 6.0, "the unoccluded half is not the full albedo: {full:.1}");
    assert!((occluded - 120.0).abs() <= 8.0, "the occluded half is not 0.6 x the albedo: {occluded:.1}");
}
