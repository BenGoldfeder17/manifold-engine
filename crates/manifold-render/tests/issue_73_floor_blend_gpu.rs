//! Floor blends on the GPU (issue #73): a cell's second floor material shows on its side of the
//! blend line, a soft band mixes the two materials by the blend weight, reflections show each
//! side's own material, and what rays hit is unchanged (CPU/GPU parity). Skips without a hardware
//! GPU.
//!
//! The ignored `road_screenshot` renders a curved road on a hill built with
//! `WorldBuilder::set_floor_heights` and `paint_floor_band` to `out/issue73_road.png` (and the
//! same road without blends, one material per cell, to `out/issue73_road_stairs.png`).

use manifold_assets::AtlasImage;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, WALL_T, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{FloorBlend, LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 320;
const H: u32 = 240;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// One closed cell with a concrete floor and the given blend.
fn one_cell(floor_mat: u8, blend: Option<FloorBlend>) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 1, 0.0, CEIL, floor_mat, mat::PLASTER, mat::CEIL_TILE, false, 1);
    b.cell_mut(r.at(0, 0)).floor_blend = blend;
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Above the cell's centre, looking north and almost straight down: east is to the right.
fn top_camera() -> Camera {
    Camera {
        cell: 0,
        pos: [0.5, 0.5, 1.2],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.45,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    }
}

/// The only place this file builds a `FrameScene`.
fn scene(world: &World, camera: Camera) -> FrameScene<'_> {
    FrameScene { world: Some(world), camera, fog_density: 0.0, reset_history: true, ..FrameScene::default() }
}

fn render_sized(ctx: &GpuContext, world: &World, camera: Camera, view: DebugView, size: (u32, u32)) -> Vec<u8> {
    let cfg = RenderConfig {
        quality: if view == DebugView::None { RayQuality::High } else { RayQuality::Off },
        upscale_mode: UpscaleMode::Bilinear,
        output_size: size,
        debug_view: view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(world, camera)).0
}

fn albedo(ctx: &GpuContext, world: &World) -> Vec<u8> {
    render_sized(ctx, world, top_camera(), DebugView::Albedo, (W, H))
}

fn px(img: &[u8], x: u32, y: u32) -> [f32; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i] as f32, img[i + 1] as f32, img[i + 2] as f32]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// Where the centre ray of pixel `(x, y)` meets the floor (`z = 0`) of the top camera's cell.
fn floor_point(x: u32, y: u32) -> Option<[f32; 2]> {
    let cam = top_camera();
    let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    let d = cam.ray(ndc.0, ndc.1, W as f32 / H as f32);
    (d[2] < -1.0e-3).then(|| {
        let t = -cam.pos[2] / d[2];
        [cam.pos[0] + d[0] * t, cam.pos[1] + d[1] * t]
    })
}

/// Pixels whose floor point lies inside the cell, `margin` away from its edges (the walls stand
/// 0.06 inside them), with the floor point.
fn floor_pixels(margin: f32) -> Vec<(u32, u32, [f32; 2])> {
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            if let Some(p) = floor_point(x, y)
                && p.iter().all(|&v| v > margin && v < 1.0 - margin)
            {
                out.push((x, y, p));
            }
        }
    }
    out
}

/// Albedo views of the cell with an all-concrete and an all-grass floor.
fn references(ctx: &GpuContext) -> (Vec<u8>, Vec<u8>) {
    (albedo(ctx, &one_cell(mat::CONCRETE, None)), albedo(ctx, &one_cell(mat::GRASS_TURF, None)))
}

/// With `MANIFOLD_TEST_IMAGES=<dir>` set, write `img` there as `<name>.png` for a visual check.
fn save(name: &str, img: &[u8], size: (u32, u32)) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = AtlasImage { width: size.0, height: size.1, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}

#[test]
fn two_materials_meet_along_the_line() {
    let Some(ctx) = gpu() else { return };
    let (conc, grass) = references(&ctx);
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.0, offset: 0.0, width: 0.0 };
    let img = albedo(&ctx, &one_cell(mat::CONCRETE, Some(blend)));
    save("issue73_sharp", &img, (W, H));
    save("issue73_ref_concrete", &conc, (W, H));
    save("issue73_ref_grass", &grass, (W, H));
    // The line x = 0.5 runs through the camera's position along its view: the centre column.
    let mid = W / 2;
    let (mut left, mut right) = (0, 0);
    for (x, y, _) in floor_pixels(0.12) {
        let (p, c, g) = (px(&img, x, y), px(&conc, x, y), px(&grass, x, y));
        if len(sub(g, c)) < 30.0 {
            continue; // the two materials look alike at this pixel
        }
        if x + 3 <= mid {
            left += 1;
            assert!(
                len(sub(p, c)) <= 6.0,
                "pixel ({x},{y}) left of the line is {p:?}, concrete there is {c:?}, grass {g:?}"
            );
        } else if x >= mid + 2 {
            right += 1;
            assert!(
                len(sub(p, g)) <= 6.0,
                "pixel ({x},{y}) right of the line is {p:?}, grass there is {g:?}, concrete {c:?}"
            );
        }
    }
    assert!(left > 2000 && right > 2000, "judged pixels: left {left}, right {right}");
}

#[test]
fn soft_band_blends() {
    let Some(ctx) = gpu() else { return };
    let (conc, grass) = references(&ctx);
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.0, offset: 0.0, width: 0.4 };
    let img = albedo(&ctx, &one_cell(mat::CONCRETE, Some(blend)));
    save("issue73_soft", &img, (W, H));
    let mid = W / 2;
    let mut on_line = 0;
    let mut in_band = 0;
    let mut worst = 0.0f32;
    for (x, y, p) in floor_pixels(0.12) {
        let (v, c, g) = (px(&img, x, y), px(&conc, x, y), px(&grass, x, y));
        let span = len(sub(g, c));
        if span < 30.0 {
            continue;
        }
        // On the centre line the weight is 0.5: neither colour, but between them.
        if x + 1 == mid || x == mid {
            on_line += 1;
            assert!(
                len(sub(v, c)) > 0.2 * span && len(sub(v, g)) > 0.2 * span,
                "pixel ({x},{y}) on the line is {v:?}: concrete {c:?}, grass {g:?}"
            );
        }
        // Everywhere the mix follows the blend weight of the pixel's floor point.
        let d = p[0] - 0.5;
        let t = ((d + 0.2) / 0.4).clamp(0.0, 1.0);
        let want = t * t * (3.0 - 2.0 * t);
        let got = dot(sub(v, c), sub(g, c)) / (span * span);
        if want > 0.0 && want < 1.0 {
            in_band += 1;
        }
        worst = worst.max((got - want).abs());
        assert!(
            (got - want).abs() <= 0.15,
            "pixel ({x},{y}) at floor x {:.3}: mix {got:.3}, blend weight {want:.3}",
            p[0]
        );
    }
    assert!(on_line > 60 && in_band > 3000, "on the line {on_line}, in the band {in_band}");
    eprintln!("largest difference between mix and weight: {worst:.3}");
}

/// One closed cell with mirror walls and the given floor and blend.
fn mirror_cell(floor_mat: u8, blend: Option<FloorBlend>) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 1, 0.0, CEIL, floor_mat, mat::MIRROR, mat::CEIL_TILE, false, 1);
    b.cell_mut(r.at(0, 0)).floor_blend = blend;
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// In the south half of the cell, looking north and down at the north wall.
fn mirror_camera() -> Camera {
    Camera {
        cell: 0,
        pos: [0.5, 0.2, 0.75],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.5,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    }
}

/// For pixel `(x, y)` of the mirror camera: where its ray, after the north wall reflects it,
/// meets the floor, when the primary ray hits that wall and the reflected one reaches the floor
/// `margin` inside the walls without touching another wall first.
fn reflected_floor_point(x: u32, y: u32, margin: f32) -> Option<[f32; 2]> {
    let cam = mirror_camera();
    let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    let d = cam.ray(ndc.0, ndc.1, W as f32 / H as f32);
    let (lo, hi) = (WALL_T, 1.0 - WALL_T);
    if d[1] <= 1.0e-3 || d[2] >= -1.0e-3 {
        return None;
    }
    let t = (hi - cam.pos[1]) / d[1];
    let p = [cam.pos[0] + d[0] * t, hi, cam.pos[2] + d[2] * t];
    // The wall itself, away from its corners, floor and ceiling.
    if !(p[0] > lo + 0.05 && p[0] < hi - 0.05 && p[2] > 0.05 && p[2] < CEIL - 0.05) {
        return None;
    }
    let t2 = -p[2] / d[2];
    let q = [p[0] + d[0] * t2, p[1] - d[1] * t2];
    q.iter().all(|&v| v > lo + margin && v < hi - margin).then_some(q)
}

#[test]
fn reflections_take_the_side_material() {
    let Some(ctx) = gpu() else { return };
    // Reflections run at High quality (`render_sized` uses it for the final image).
    let shot = |floor: u8, blend: Option<FloorBlend>| {
        render_sized(&ctx, &mirror_cell(floor, blend), mirror_camera(), DebugView::None, (W, H))
    };
    let (conc, grass) = (shot(mat::CONCRETE, None), shot(mat::GRASS_TURF, None));
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.0, offset: 0.0, width: 0.0 };
    let img = shot(mat::CONCRETE, Some(blend));
    save("issue73_mirror_sharp", &img, (W, H));
    save("issue73_mirror_concrete", &conc, (W, H));
    save("issue73_mirror_grass", &grass, (W, H));
    // The blend line x = 0.5 is reflected onto itself: the reflected floor's west part is
    // concrete, its east part grass.
    let (mut west, mut east, mut worst) = (0, 0, 0.0f32);
    for y in 0..H {
        for x in 0..W {
            let Some(q) = reflected_floor_point(x, y, 0.08) else { continue };
            let (p, c, g) = (px(&img, x, y), px(&conc, x, y), px(&grass, x, y));
            let span = len(sub(g, c));
            if span < 12.0 || (q[0] - 0.5).abs() < 0.06 {
                continue; // the two floors look alike here, or the line is near
            }
            let (want, other, side) = if q[0] < 0.5 { (c, g, "concrete") } else { (g, c, "grass") };
            if q[0] < 0.5 {
                west += 1;
            } else {
                east += 1;
            }
            worst = worst.max(len(sub(p, want)) / span);
            assert!(
                len(sub(p, want)) <= 0.25 * span,
                "pixel ({x},{y}) reflects floor point {q:?} ({side} side) as {p:?}: {side} alone gives {want:?}, the other {other:?}"
            );
        }
    }
    eprintln!(
        "judged mirror pixels: west {west}, east {east}; largest difference {worst:.3} of the two floors' contrast"
    );
    assert!(west > 300 && east > 300, "judged mirror pixels: west {west}, east {east}");
}

#[test]
fn agree_is_unchanged() {
    let Some(ctx) = gpu() else { return };
    // A sloped 6x6 yard with a band painted across it, seen from one corner.
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(6, 6, 0.0, 2.0, mat::GRASS_TURF, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let heights: Vec<f32> = (0..49).map(|k| 0.04 * ((k % 7) as f32) + 0.02 * ((k / 7) as f32)).collect();
    b.set_floor_heights(&p, &heights).unwrap();
    let line = [[0.0, 1.0], [3.0, 2.5], [6.0, 5.2]];
    assert!(b.paint_floor_band(&p, &line, 1.1, mat::ASPHALT) > 6);
    assert!(b.cells.iter().any(|c| c.floor_blend.is_some()));
    let world = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let cfg = RenderConfig { output_size: (W, H), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));
    let cam = Camera { cell: p.at(0, 0), pos: [0.3, 0.3, 0.9], yaw: 0.78, pitch: -0.35, ..Camera::default() };
    let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    assert_eq!(rep.matching_pixels, rep.total_pixels, "{rep:?}");
}

/// A curved road on a hill, built with the helpers, written to `out/issue73_road.png` (the
/// blended road) and `out/issue73_road_stairs.png` (the same road with one material per cell).
#[test]
#[ignore = "writes screenshots for a visual check"]
fn road_screenshot() {
    let Some(ctx) = gpu() else { return };
    let build = |blend: bool| {
        let mut b = WorldBuilder::new();
        let n = 20u32;
        let p = b.euclidean_room(n, n, 0.0, 4.0, mat::GRASS_TURF, mat::PLASTER, mat::CEIL_TILE, true, 0);
        let heights: Vec<f32> = (0..(n + 1) * (n + 1))
            .map(|k| {
                let (i, j) = ((k % (n + 1)) as f32, (k / (n + 1)) as f32);
                0.35 * (i * 0.25).sin() * (j * 0.2).cos() + 0.02 * i
            })
            .collect();
        b.set_floor_heights(&p, &heights).unwrap();
        // An S-curve across the yard.
        let line: Vec<[f32; 2]> = (0..=80)
            .map(|k| {
                let s = k as f32 / 80.0;
                [1.0 + 18.0 * s, 10.0 + 6.0 * (s * std::f32::consts::TAU).sin()]
            })
            .collect();
        let changed = b.paint_floor_band(&p, &line, 1.3, mat::ASPHALT);
        assert!(changed > 40, "{changed} cells painted");
        if !blend {
            // One material per cell: every cell the band reaches past its middle becomes road.
            for c in b.cells.iter_mut() {
                if let Some(fb) = c.floor_blend.take()
                    && fb.offset < 0.0
                {
                    c.floor_mat = fb.mat;
                }
            }
        }
        let world = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
        assert!(manifold_core::validate(&world).ok());
        (world, p)
    };
    let size = (960, 540);
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out");
    std::fs::create_dir_all(&out).unwrap();
    for (blend, name) in [(true, "issue73_road"), (false, "issue73_road_stairs")] {
        let (world, p) = build(blend);
        let cam = Camera {
            cell: p.at(4, 2),
            pos: [0.5, 0.5, 3.2],
            yaw: 0.9,
            pitch: -0.72,
            fov_y: 75.0_f32.to_radians(),
            ..Camera::default()
        };
        let img = render_sized(&ctx, &world, cam, DebugView::None, size);
        let png = AtlasImage { width: size.0, height: size.1, rgba: img }.encode_png().unwrap();
        std::fs::write(out.join(format!("{name}.png")), png).unwrap();
    }
}
