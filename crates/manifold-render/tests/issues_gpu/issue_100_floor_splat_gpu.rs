//! Floor splats on the GPU (issue #100): primary rays mix a cell's floor materials by the
//! weights `World::floor_material_weights` reports (so the material query answers what is on
//! screen), borders cross cells without following the cell grid and without a jump at shared
//! edges, a second layer lies on top, and a splat whose layers have no weight changes no pixel.
//! Skips without a hardware GPU.

use manifold_assets::AtlasImage;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::world::{FloorSplat, LevelMeta, Pose, World};
use manifold_render::test_support::{gpu_context_or_skip, render_frames, renderer_for};
use manifold_render::{DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const W: u32 = 320;
const H: u32 = 240;

/// A closed 2x1 room with floor material `floor`; `paint` may edit the builder.
fn room(floor: u8, paint: impl FnOnce(&mut WorldBuilder, &Patch)) -> World {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, CEIL, floor, mat::PLASTER, mat::CEIL_TILE, false, 1);
    paint(&mut b, &p);
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// Above the shared edge of the two cells, looking north and almost straight down.
fn camera() -> Camera {
    Camera {
        cell: 0,
        pos: [0.995, 0.5, 1.25],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.5,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    }
}

fn albedo(ctx: &GpuContext, world: &World, shading: ShadingModel) -> Vec<u8> {
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Off,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    let camera = camera();
    render_frames(ctx, &mut r, 1, |_| FrameScene {
        world: Some(world),
        camera,
        fog_density: 0.0,
        reset_history: true,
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

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Floor pixels: `(x, y, cell, cell-local floor point)`, `margin` clear of the walls.
fn floor_pixels(world: &World, margin: f32) -> Vec<(u32, u32, u32, [f32; 2])> {
    let cam = camera();
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
            let hit = march(world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, W as f32 / H as f32), 20.0, 8);
            let p = [hit.pos[0], hit.pos[1]];
            // The walls stand 0.06 inside the room's outer edges; the shared edge has none.
            let wall_x = if hit.cell == 0 { p[0] < margin } else { p[0] > 1.0 - margin };
            if hit.surf == Surf::Floor && !wall_x && p[1] > margin && p[1] < 1.0 - margin {
                out.push((x, y, hit.cell, p));
            }
        }
    }
    out
}

/// Grass rising from the west wall to the east wall across both cells: corner weights 0, 0.6, 1.
fn splat_world(sharpness: f32, noise: f32) -> World {
    room(mat::CONCRETE, |b, p| {
        b.paint_floor_splat(p, mat::GRASS_TURF, &[0.0, 0.6, 1.0, 0.0, 0.6, 1.0]).unwrap();
        for x in 0..2 {
            let c = b.cell_mut(p.at(x, 0));
            c.floor_splat = c.floor_splat.map(|s| s.with_border(sharpness, noise));
        }
    })
}

#[test]
fn the_screen_shows_what_the_query_reports() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_screen_shows_what_the_query_reports") else { return };
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let conc = albedo(&ctx, &room(mat::CONCRETE, |_, _| {}), shading);
        let grass = albedo(&ctx, &room(mat::GRASS_TURF, |_, _| {}), shading);
        for (name, sharpness, noise) in [("soft", 0.0, 0.0), ("noisy", 0.6, 1.0), ("default", 0.8, 0.6)] {
            let world = splat_world(sharpness, noise);
            let img = albedo(&ctx, &world, shading);
            save(&format!("issue100_{shading:?}_{name}"), &img);
            let (mut n, mut close, mut err_sum, mut partial) = (0u32, 0u32, 0.0f32, 0u32);
            let (mut grass_px, mut conc_px) = (0u32, 0u32);
            for (x, y, cell, p) in floor_pixels(&world, 0.12) {
                let (v, c, g) = (px(&img, x, y), px(&conc, x, y), px(&grass, x, y));
                let span2 = dot(sub(g, c), sub(g, c));
                if span2 < 30.0 * 30.0 {
                    continue; // the two materials look alike at this pixel
                }
                let lw = world.floor_material_weights(cell, p).unwrap();
                assert_eq!((lw[0].0, lw[1].0), (mat::CONCRETE, mat::GRASS_TURF));
                let want = lw[1].1;
                let got = dot(sub(v, c), sub(g, c)) / span2;
                n += 1;
                close += ((got - want).abs() <= 0.15) as u32;
                err_sum += (got - want).abs();
                partial += (want > 0.05 && want < 0.95) as u32;
                // The answer of `floor_material_at` is the material on screen.
                if (want - 0.5).abs() > 0.3 {
                    let is_grass = world.floor_material_at(cell, p) == Some(mat::GRASS_TURF);
                    assert_eq!(is_grass, want > 0.5);
                    grass_px += (is_grass && got > 0.5) as u32;
                    conc_px += (!is_grass && got < 0.5) as u32;
                }
            }
            let (share, mean) = (close as f32 / n as f32, err_sum / n as f32);
            println!(
                "{shading:?} {name}: {n} pixels, {share:.3} within 0.15 of the query, mean error {mean:.3}, \
                 {partial} in the mix, {grass_px} grass, {conc_px} concrete"
            );
            assert!(n > 20_000 && partial > 500, "{shading:?} {name}: {n} pixels judged, {partial} in the mix");
            // A sharp noisy border moves by a fraction of a pixel between the pixel centre the
            // query is asked at and the pixel's area, so a few border pixels differ.
            let need = if noise > 0.0 { 0.95 } else { 0.995 };
            assert!(share >= need && mean < 0.03, "{shading:?} {name}: {share} within 0.15, mean error {mean}");
            assert!(grass_px > 3000 && conc_px > 3000, "{shading:?} {name}: {grass_px} grass, {conc_px} concrete");
        }
    }
}

#[test]
fn the_border_ignores_the_cell_grid() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_border_ignores_the_cell_grid") else { return };
    let conc = albedo(&ctx, &room(mat::CONCRETE, |_, _| {}), ShadingModel::Stylised);
    let grass = albedo(&ctx, &room(mat::GRASS_TURF, |_, _| {}), ShadingModel::Stylised);
    // Corner weights 0 / 0.6 / 1 put the half crossing at x = 0.833 of the west cell: inside
    // the cell, not on its edge at x = 1. With the default noise it wanders around that line,
    // into the east cell in places.
    let world = splat_world(FloorSplat::DEFAULT_SHARPNESS, FloorSplat::DEFAULT_NOISE);
    let img = albedo(&ctx, &world, ShadingModel::Stylised);
    // Per screen row: the floor x (in patch coordinates) where the mix crosses one half.
    let mut rows: std::collections::BTreeMap<u32, Vec<(f32, f32)>> = Default::default();
    for (x, y, cell, p) in floor_pixels(&world, 0.12) {
        let (v, c, g) = (px(&img, x, y), px(&conc, x, y), px(&grass, x, y));
        let span2 = dot(sub(g, c), sub(g, c));
        if span2 >= 30.0 * 30.0 {
            rows.entry(y).or_default().push((cell as f32 + p[0], dot(sub(v, c), sub(g, c)) / span2));
        }
    }
    let mut crossings = Vec::new();
    for pts in rows.values() {
        // Smooth over 5 pixels so single noisy pixels do not count as the border.
        let avg = |i: usize| pts[i - 2..=i + 2].iter().map(|p| p.1).sum::<f32>() / 5.0;
        if pts.len() > 40
            && let Some(i) = (2..pts.len() - 2).find(|&i| avg(i) > 0.5)
        {
            crossings.push(pts[i].0);
        }
    }
    let n = crossings.len() as f32;
    let mean = crossings.iter().sum::<f32>() / n;
    let (lo, hi) = crossings.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    println!("border: {} rows, x from {lo:.3} to {hi:.3}, mean {mean:.3}", crossings.len());
    assert!(crossings.len() > 100, "{} rows show the border", crossings.len());
    assert!((mean - 0.833).abs() < 0.12, "the border lies at x = {mean}, not near 0.833");
    let on_edge = crossings.iter().filter(|&&x| (x - 1.0).abs() < 0.02).count();
    assert!(on_edge * 5 < crossings.len(), "{on_edge} of {} rows have the border on the cell edge", crossings.len());
    assert!(lo < 0.9, "the border never leaves the cell edge at x = 1 (x from {lo} to {hi})");
    assert!(hi - lo > 0.05, "the border is a straight line (x from {lo} to {hi})");

    // Across the shared edge (x = 1) the picture has no step: the columns on either side of it
    // differ no more than neighbouring columns do elsewhere in the grass.
    let cam = camera();
    let edge_col = (0..W)
        .find(|&x| {
            let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 0.0);
            let hit = march(&world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, W as f32 / H as f32), 20.0, 8);
            hit.cell == 1
        })
        .expect("the east cell is in view");
    let col_diff = |x: u32| {
        (40..H - 40).map(|y| dot(sub(px(&img, x, y), px(&img, x - 1, y)), [1.0; 3]).abs() / 3.0).sum::<f32>()
            / (H - 80) as f32
    };
    let (at_edge, inside) = (col_diff(edge_col), col_diff(edge_col + 12));
    println!("mean column step: {at_edge:.2} at the shared edge, {inside:.2} inside the east cell");
    assert!(at_edge < inside * 2.0 + 6.0, "a step of {at_edge} at the shared edge ({inside} inside)");
}

#[test]
fn a_second_layer_lies_on_top_and_unused_splats_change_nothing() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("a_second_layer_lies_on_top") else { return };
    let shading = ShadingModel::Stylised;
    let conc = albedo(&ctx, &room(mat::CONCRETE, |_, _| {}), shading);
    let asphalt = albedo(&ctx, &room(mat::ASPHALT, |_, _| {}), shading);
    // Grass over everything but the west wall's corners, then asphalt wholly over the east cell's
    // east half (weights 0 / 0 / 1 along x), on top of the grass.
    let world = room(mat::CONCRETE, |b, p| {
        b.paint_floor_splat(p, mat::GRASS_TURF, &[0.0, 0.9, 0.9, 0.0, 0.9, 0.9]).unwrap();
        b.paint_floor_splat(p, mat::ASPHALT, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
        let c = b.cell_mut(p.at(1, 0));
        c.floor_splat = c.floor_splat.map(|s| s.with_border(1.0, 0.0));
    });
    let s = world.cells[1].floor_splat.unwrap();
    assert_eq!(s.mats, [mat::GRASS_TURF, mat::ASPHALT]);
    let img = albedo(&ctx, &world, shading);
    save("issue100_two_layers", &img);
    let (mut top, mut worst) = (0u32, 0.0f32);
    for (x, y, cell, p) in floor_pixels(&world, 0.12) {
        if cell == 1 && p[0] > 0.56 {
            assert_eq!(world.floor_material_at(cell, p), Some(mat::ASPHALT));
            let d = sub(px(&img, x, y), px(&asphalt, x, y));
            worst = worst.max(dot(d, d).sqrt());
            top += 1;
        }
    }
    println!("asphalt on top: {top} pixels, largest difference from plain asphalt {worst:.1}");
    assert!(top > 3000 && worst <= 6.0, "{top} pixels, largest difference {worst}");

    // A splat changes only its own cell, and one whose layers have no weight changes nothing:
    // with an unused splat on the west cell and a grass splat on the east cell, the west cell's
    // pixels are exactly the plain room's.
    let mixed = room(mat::CONCRETE, |b, p| {
        b.cell_mut(p.at(0, 0)).floor_splat = Some(FloorSplat::new(mat::GRASS_TURF, [0; 4]));
        b.cell_mut(p.at(1, 0)).floor_splat = Some(FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0]));
    });
    let img = albedo(&ctx, &mixed, shading);
    let (mut west, mut east_changed) = (0u32, 0u32);
    for (x, y, cell, p) in floor_pixels(&mixed, 0.12) {
        // (Pixels right at the shared edge may be filtered with the east cell's.)
        if cell == 0 && p[0] < 0.9 {
            assert_eq!(px(&img, x, y), px(&conc, x, y), "an unused splat changed pixel ({x}, {y})");
            west += 1;
        } else if cell == 1 {
            east_changed += (px(&img, x, y) != px(&conc, x, y)) as u32;
        }
    }
    assert!(west > 8000 && east_changed > 3000, "{west} west pixels, {east_changed} changed east pixels");
}
