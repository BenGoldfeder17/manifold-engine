//! Line layers of floor splats on the GPU (issue #100): a strip narrower than a cell
//! (`WorldBuilder::paint_floor_strip`) and a road's edge painted over splat terrain
//! (`paint_floor_band`) are drawn with the weights `World::floor_material_weights` reports, in
//! both shading models: every floor pixel is the query's mix of the plain materials. Skips
//! without a hardware GPU.

use manifold_assets::AtlasImage;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, World};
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

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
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
            let wall_x = if hit.cell == 0 { p[0] < margin } else { p[0] > 1.0 - margin };
            if hit.surf == Surf::Floor && !wall_x && p[1] > margin && p[1] < 1.0 - margin {
                out.push((x, y, hit.cell, p));
            }
        }
    }
    out
}

/// Grass rising from the west wall to the east wall across both cells: corner weights 0, 0.6, 1.
fn grass(b: &mut WorldBuilder, p: &Patch) {
    b.paint_floor_splat(p, mat::GRASS_TURF, &[0.0, 0.6, 1.0, 0.0, 0.6, 1.0]).unwrap();
}

/// Every floor pixel against the query's mix of the plain materials' pixels: the share within
/// 15 % of the spread of the materials' colours there, the mean error (as a share of that
/// spread), and how many pixels are mostly `top`.
fn compare(world: &World, img: &[u8], plain: &[(u8, Vec<u8>)], top: u8) -> (f32, f32, u32, u32) {
    let (mut n, mut close, mut err_sum, mut top_px) = (0u32, 0u32, 0.0f32, 0u32);
    for (x, y, cell, p) in floor_pixels(world, 0.12) {
        let lw = world.floor_material_weights(cell, p).unwrap();
        let colour = |m: u8| px(&plain.iter().find(|e| e.0 == m).expect("a plain render of the material").1, x, y);
        let mut pred = [0.0f32; 3];
        for (m, w) in lw {
            if w > 0.0 {
                let c = colour(m);
                for k in 0..3 {
                    pred[k] += c[k] * w;
                }
            }
        }
        let mut spread = 0.0f32;
        for a in plain {
            for b in plain {
                spread = spread.max(dist(px(&a.1, x, y), px(&b.1, x, y)));
            }
        }
        if spread < 30.0 {
            continue;
        }
        let err = dist(px(img, x, y), pred) / spread;
        n += 1;
        close += (err <= 0.15) as u32;
        err_sum += err;
        top_px += lw.iter().any(|e| e.0 == top && e.1 > 0.95) as u32;
    }
    (close as f32 / n.max(1) as f32, err_sum / n.max(1) as f32, n, top_px)
}

#[test]
fn strips_and_road_edges_over_splats_match_the_query() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("strips_and_road_edges_over_splats_match_the_query") else { return };
    // A diagonal trail across both cells, 0.24 cells wide with 0.08-cell soft edges: both of its
    // edges cross each cell.
    let strip = room(mat::CONCRETE, |b, p| {
        grass(b, p);
        b.paint_floor_strip(p, &[[-0.2, 0.2], [2.2, 0.8]], 0.12, 0.08, mat::ASPHALT).unwrap();
    });
    assert!(strip.cells.iter().all(|c| c.floor_splat.is_some_and(|s| s.line.is_some())));
    // A road 0.7 cells wide along the shared edge, painted after the grass: its edges cross both
    // cells, which keep their grass layer under it.
    let road = room(mat::CONCRETE, |b, p| {
        grass(b, p);
        b.paint_floor_band(p, &[[1.0, -1.0], [1.0, 2.0]], 0.35, mat::ASPHALT);
    });
    for c in &road.cells {
        let s = c.floor_splat.expect("the splat stays");
        assert_eq!((s.mats, s.line.is_some()), ([mat::GRASS_TURF, mat::ASPHALT], true));
    }
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let plain: Vec<(u8, Vec<u8>)> = [mat::CONCRETE, mat::GRASS_TURF, mat::ASPHALT]
            .into_iter()
            .map(|m| (m, albedo(&ctx, &room(m, |_, _| {}), shading)))
            .collect();
        for (name, world) in [("strip", &strip), ("road", &road)] {
            let img = albedo(&ctx, world, shading);
            save(&format!("issue100_lines_{shading:?}_{name}"), &img);
            let (share, mean, n, top) = compare(world, &img, &plain, mat::ASPHALT);
            println!(
                "{shading:?} {name}: {n} pixels, {share:.4} within 0.15 of the query's mix, mean error {mean:.4}, {top} asphalt"
            );
            assert!(n > 20_000 && top > 2000, "{shading:?} {name}: {n} pixels judged, {top} asphalt");
            assert!(share >= 0.98 && mean < 0.03, "{shading:?} {name}: {share} within 0.15, mean error {mean}");
        }
    }
}
