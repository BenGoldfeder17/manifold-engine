//! Water surfaces on the GPU (issue #131): a cell's water plane tints what lies below it by the
//! length of the view ray's path under the surface, so the waterline follows the intersection of
//! the plane with the terrain (inside a cell, not on a cell edge), the bank fades in softly,
//! depth deepens the colour, neighbouring cells join without a step, dry ground and worlds
//! without water are untouched, and the surface is glossy in the lit image. Skips without a
//! hardware GPU.

use manifold_assets::AtlasImage;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cell, pack_cells, unpack_water};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::water::water_cover;
use manifold_core::world::{LevelMeta, Pose, SkySettings, WaterSurface, World};
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, render_frames, renderer_for};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 320;
const H: u32 = 240;
/// The beach: floor height at the patch's x = 0, 1, 2 (it falls 0.4 per cell to the east).
const BEACH: [f32; 3] = [0.3, -0.1, -0.5];
/// Patch x of the waterline of a level surface at height 0.
const SHORE_X: f32 = 0.75;

/// A 2x1 open-sky beach with `water` over both cells.
fn beach(water: Option<WaterSurface>) -> World {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 6.0, mat::DESERT_SAND, mat::DESERT_SAND, mat::SKY, true, 1);
    let heights: Vec<f32> = BEACH.iter().chain(&BEACH).copied().collect();
    b.set_floor_heights(&p, &heights).unwrap();
    b.set_water(&p, water);
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Above the west cell, looking north and steeply down: east is to the right.
fn camera() -> Camera {
    Camera {
        cell: 0,
        pos: [0.95, 0.5, 2.0],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.45,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    }
}

fn render(ctx: &GpuContext, world: &World, shading: ShadingModel, view: DebugView) -> Vec<u8> {
    let cfg = RenderConfig {
        shading,
        quality: if view == DebugView::None { RayQuality::High } else { RayQuality::Off },
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: view,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    let camera = camera();
    // The sun these bounds were measured under (the default before #102 lowered it to 2.0; in
    // physical shading it scales the sun's glow in the gradient sky the water reflects).
    let sky = SkySettings { enabled: true, sun_intensity: 2.6, ..SkySettings::default() };
    // Physical shading is exposed for daylight; the stylised model has no exposure.
    let post = manual_exposure(if shading == ShadingModel::Physical { 13.0 } else { EV100_UNITY });
    render_frames(ctx, &mut r, if view == DebugView::None { 16 } else { 1 }, |first| FrameScene {
        world: Some(world),
        camera,
        sky,
        post,
        fog_density: 0.0,
        reset_history: first,
        ..FrameScene::default()
    })
}

fn save(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}

fn px(img: &[u8], x: u32, y: u32) -> [f32; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i] as f32, img[i + 1] as f32, img[i + 2] as f32]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

struct FloorPx {
    x: u32,
    y: u32,
    /// Patch x of the hit.
    px: f32,
    /// Length of the view ray's path below a level surface at height 0 (0 on dry ground).
    path: f32,
    /// Depth of the hit below that surface (negative on dry ground).
    depth: f32,
}

/// The floor pixels clear of the walls, with the water path of each pixel's centre ray.
fn floor_pixels(world: &World) -> Vec<FloorPx> {
    let cam = camera();
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
            let d = cam.ray(ndc.0, ndc.1, W as f32 / H as f32);
            let hit = march(world, cam.cell, cam.pos, d, 20.0, 8);
            let p = hit.pos;
            let px = hit.cell as f32 + p[0];
            if hit.surf != Surf::Floor || !(0.12..=1.88).contains(&px) || !(0.12..=0.88).contains(&p[1]) {
                continue;
            }
            // The patch is laid out along x without a turn, so the ray's direction is the same in both charts.
            let depth = -p[2];
            let path = if depth > 0.0 { depth / -d[2] } else { 0.0 };
            out.push(FloorPx { x, y, px, path, depth });
        }
    }
    out
}

#[test]
fn the_waterline_follows_the_terrain() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_waterline_follows_the_terrain") else { return };
    let water = WaterSurface::flat(0.0).with_look(0.25, 0.0);
    let clarity = unpack_water(&pack_cell(&beach(Some(water)), &LightBake::flat(2, 0.0), 0)).unwrap().clarity;
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let dry = render(&ctx, &beach(None), shading, DebugView::Albedo);
        let wet = render(&ctx, &beach(Some(water)), shading, DebugView::Albedo);
        // The water colour itself: the same beach under 200 cells of water.
        let deep =
            render(&ctx, &beach(Some(WaterSurface::flat(200.0).with_look(0.25, 0.0))), shading, DebugView::Albedo);
        save(&format!("issue131_{shading:?}_albedo"), &wet);
        let world = beach(Some(water));
        let pixels = floor_pixels(&world);
        let colour = px(&deep, W / 2, H / 2);
        assert!(pixels.iter().all(|p| dist(px(&deep, p.x, p.y), colour) <= 2.0), "deep water is one colour");
        assert!(colour[2] > colour[0] + 40.0, "{shading:?}: the water colour {colour:?} is not blue");

        let (mut dry_n, mut wet_n, mut worst, mut err_sum) = (0u32, 0u32, 0.0f32, 0.0f32);
        let mut by_depth: Vec<(f32, f32)> = Vec::new();
        for p in &pixels {
            let (d, v) = (px(&dry, p.x, p.y), px(&wet, p.x, p.y));
            if p.depth < -0.004 {
                // Above the waterline nothing changes, right up to it.
                dry_n += 1;
                assert!(
                    dist(d, v) == 0.0,
                    "{shading:?}: dry pixel ({}, {}) at x {:.3} changed: {d:?} -> {v:?}",
                    p.x,
                    p.y,
                    p.px
                );
            } else if p.depth > 0.004 {
                // Below it: the bed (darkened where the surface covers it) mixed with the water
                // colour by the path under water.
                wet_n += 1;
                let cover = water_cover(p.path, clarity);
                let surface = (p.depth / 0.015).clamp(0.0, 1.0);
                let want = [0, 1, 2].map(|k| d[k] * (1.0 - 0.2 * surface) * (1.0 - cover) + colour[k] * cover);
                let e = dist(v, want);
                worst = worst.max(e);
                err_sum += e;
                by_depth.push((p.depth, dist(v, colour)));
            }
        }
        let mean = err_sum / wet_n.max(1) as f32;
        println!(
            "{shading:?}: {dry_n} dry pixels unchanged, {wet_n} under water: worst error {worst:.1}, mean {mean:.2}"
        );
        assert!(dry_n > 5000 && wet_n > 5000, "{shading:?}: {dry_n} dry, {wet_n} wet pixels");
        assert!(
            worst <= 10.0 && mean <= 3.0,
            "{shading:?}: the tint differs from the path rule (worst {worst}, mean {mean})"
        );

        // Depth colour: the deeper, the closer to the water colour (binned by depth).
        by_depth.sort_by(|a, b| a.0.total_cmp(&b.0));
        let bins: Vec<f32> = by_depth
            .chunks(by_depth.len() / 8)
            .take(8)
            .map(|c| c.iter().map(|e| e.1).sum::<f32>() / c.len() as f32)
            .collect();
        println!("{shading:?}: distance from the water colour by depth: {bins:.1?}");
        assert!(bins.windows(2).all(|w| w[1] < w[0]), "{shading:?}: not monotonic: {bins:?}");
        assert!(bins[0] > 4.0 * bins[7].max(1.0), "{shading:?}: shallow {} against deep {}", bins[0], bins[7]);

        // The waterline is inside the west cell (x = 0.75), not on the cell edge at x = 1: the
        // strip between them is already water, and the bank is soft (no jump at the line).
        let strip: Vec<&FloorPx> = pixels.iter().filter(|p| p.px > SHORE_X + 0.05 && p.px < 0.97).collect();
        assert!(strip.len() > 800, "{}", strip.len());
        assert!(
            strip.iter().all(|p| dist(px(&dry, p.x, p.y), px(&wet, p.x, p.y)) > 3.0),
            "{shading:?}: the strip between the waterline and the cell edge is dry"
        );
        let bank = pixels.iter().filter(|p| (p.px - SHORE_X).abs() < 0.015);
        let bank_step = bank.map(|p| dist(px(&dry, p.x, p.y), px(&wet, p.x, p.y))).fold(0.0f32, f32::max);
        assert!(bank_step < 40.0, "{shading:?}: a hard step of {bank_step} at the waterline");

        // No step at the shared edge of the two cells either: the pixels just west and east of
        // x = 1 follow the same rule (checked above) and differ no more than neighbours do.
        let row = H / 2;
        let edge = pixels.iter().filter(|p| p.y == row && p.px >= 1.0).map(|p| p.x).min().unwrap();
        let step = |x: u32| dist(px(&wet, x, row), px(&wet, x - 1, row));
        assert!(
            step(edge) <= step(edge - 3).max(step(edge + 3)) + 4.0,
            "{shading:?}: step {} at the shared edge",
            step(edge)
        );
    }
}

#[test]
fn worlds_without_water_are_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("worlds_without_water_are_unchanged") else { return };
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let dry = render(&ctx, &beach(None), shading, DebugView::Albedo);
        // A surface below the whole beach covers nothing.
        let below = render(&ctx, &beach(Some(WaterSurface::flat(-2.0))), shading, DebugView::Albedo);
        assert!(dry == below, "{shading:?}: water below the ground changed the picture");
        // A surface that fails its check is drawn as none.
        let bad = render(&ctx, &beach(Some(WaterSurface::flat(0.0).with_look(-1.0, 0.0))), shading, DebugView::Albedo);
        assert!(dry == bad, "{shading:?}: an invalid water surface was drawn");
    }
}

#[test]
fn the_surface_is_glossy_and_rippled() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_surface_is_glossy_and_rippled") else { return };
    let rippled = beach(Some(WaterSurface::flat(0.0).with_look(0.25, 1.0)));
    let still = beach(Some(WaterSurface::flat(0.0).with_look(0.25, 0.0)));
    let pixels = floor_pixels(&rippled);
    let mean_diff = |a: &[u8], b: &[u8], sel: &dyn Fn(&FloorPx) -> bool| {
        let v: Vec<f32> = pixels.iter().filter(|p| sel(p)).map(|p| dist(px(a, p.x, p.y), px(b, p.x, p.y))).collect();
        v.iter().sum::<f32>() / v.len().max(1) as f32
    };
    let beach_px = |p: &FloorPx| p.px < SHORE_X - 0.2;
    let water_px = |p: &FloorPx| p.depth > 0.2;
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let dry = render(&ctx, &beach(None), shading, DebugView::None);
        let lit = render(&ctx, &still, shading, DebugView::None);
        let lit_rippled = render(&ctx, &rippled, shading, DebugView::None);
        save(&format!("issue131_{shading:?}_dry"), &dry);
        save(&format!("issue131_{shading:?}_lit"), &lit);
        save(&format!("issue131_{shading:?}_lit_rippled"), &lit_rippled);
        // The lit picture changes under water and not on the dry beach (beyond denoiser noise).
        let (on_beach, in_water) = (mean_diff(&dry, &lit, &beach_px), mean_diff(&dry, &lit, &water_px));
        println!("{shading:?}: lit difference {on_beach:.1} on the beach, {in_water:.1} in the water");
        assert!(in_water > 8.0 && in_water > 4.0 * on_beach + 2.0, "{shading:?}: beach {on_beach}, water {in_water}");
        // Ripples bend the surface's shading normal: the lit water changes, the beach does not,
        // and the albedo (the tint) is the same as on still water.
        let (rb, rw) = (mean_diff(&lit, &lit_rippled, &beach_px), mean_diff(&lit, &lit_rippled, &water_px));
        println!("{shading:?}: ripples change the lit picture by {rb:.2} on the beach, {rw:.2} in the water");
        assert!(rw > 0.3 && rw > 3.0 * rb + 0.2, "{shading:?}: ripples: beach {rb}, water {rw}");
        let (a_still, a_rip) =
            (render(&ctx, &still, shading, DebugView::Albedo), render(&ctx, &rippled, shading, DebugView::Albedo));
        assert!(a_still == a_rip, "{shading:?}: ripples changed the albedo");
    }
}

/// Writes `out/issue131_pond_<shading>.png`: a pond in rolling open-sky terrain, for a visual check.
#[test]
#[ignore = "writes screenshots for a visual check"]
fn pond_screenshot() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("pond_screenshot") else { return };
    let n = 14u32;
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(n, n, 0.0, 9.0, mat::GRASS_TURF, mat::GRASS_TURF, mat::SKY, true, 3);
    b.open_boundary(&p);
    // A bowl around (8, 8) with a creek running out of it to the south-west.
    let height = |x: f32, y: f32| {
        let r = ((x - 8.0).powi(2) + (y - 8.0).powi(2)).sqrt();
        let bowl = 0.9 - 1.3 * (-(r * r) / 9.0).exp();
        let creek = 0.5 * (-((x - y).powi(2)) / 0.5).exp() * if x < 8.0 { 1.0 } else { 0.0 };
        bowl - creek + 0.12 * (x * 1.3).sin() * (y * 0.9).cos()
    };
    let heights: Vec<f32> = (0..=n).flat_map(|j| (0..=n).map(move |i| height(i as f32, j as f32))).collect();
    b.set_floor_heights(&p, &heights).unwrap();
    b.set_water(&p, Some(WaterSurface::flat(0.25).with_look(0.6, 0.6)));
    let world = b.finish(LevelMeta { spawn: Pose::new(p.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let cam_cell = p.at(2, 3);
    let camera = Camera {
        cell: cam_cell,
        pos: [0.5, 0.5, world.cell(cam_cell).floor.at(0.5, 0.5) + 1.1],
        yaw: 0.72,
        pitch: -0.32,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    let size = (960u32, 540u32);
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: size,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));
        let sky = SkySettings { enabled: true, ..SkySettings::default() };
        let post = manual_exposure(if shading == ShadingModel::Physical { 13.0 } else { EV100_UNITY });
        let img = render_frames(&ctx, &mut r, 24, |first| FrameScene {
            world: Some(&world),
            camera,
            sky,
            post,
            fog_density: 0.0,
            reset_history: first,
            ..FrameScene::default()
        });
        let png = AtlasImage { width: size.0, height: size.1, rgba: img }.encode_png().unwrap();
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../out");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("issue131_pond_{shading:?}.png")), png).unwrap();
    }
}
