//! Height-based blending of floor splats on the GPU (issue #100): with
//! `FloorSplat::height_blend` set, primary rays mix a cell's floor materials by the weights
//! `World::floor_material_weights` reports (the CPU twin of the shader's material heights), so
//! the material query still answers what is on screen, and the heights visibly move the border
//! away from where the splat without them draws it. Skips without a hardware GPU.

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
        let png = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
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

/// Grass rising from the west wall to the east wall across both cells (corner weights 0, 0.6,
/// 1, the default border), with height blending of strength `strength`.
fn splat_world(strength: f32) -> World {
    room(mat::CONCRETE, |b, p| {
        b.paint_floor_splat(p, mat::GRASS_TURF, &[0.0, 0.6, 1.0, 0.0, 0.6, 1.0]).unwrap();
        assert_eq!(b.set_floor_height_blend(p, strength).unwrap(), if strength > 0.0 { 2 } else { 0 });
    })
}

#[test]
fn the_screen_shows_the_height_blended_query() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_screen_shows_the_height_blended_query") else { return };
    let (flat, world) = (splat_world(0.0), splat_world(1.0));
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let conc = albedo(&ctx, &room(mat::CONCRETE, |_, _| {}), shading);
        let grass = albedo(&ctx, &room(mat::GRASS_TURF, |_, _| {}), shading);
        let img = albedo(&ctx, &world, shading);
        save(&format!("issue100_height_{shading:?}"), &img);
        save(&format!("issue100_height_{shading:?}_off"), &albedo(&ctx, &flat, shading));
        let (mut n, mut close, mut err_sum, mut partial) = (0u32, 0u32, 0.0f32, 0u32);
        let (mut agree, mut moved) = (0u32, 0u32);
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
            if (want - 0.5).abs() > 0.3 {
                // The answer of `floor_material_at` is the material on screen ...
                let is_grass = world.floor_material_at(cell, p) == Some(mat::GRASS_TURF);
                assert_eq!(is_grass, want > 0.5);
                agree += (is_grass == (got > 0.5)) as u32;
                // ... including where the heights changed it from the splat without them.
                let was = flat.floor_material_weights(cell, p).unwrap()[1].1;
                if (was - 0.5).abs() > 0.3 && (was > 0.5) != is_grass && (got > 0.5) == is_grass {
                    moved += 1;
                }
            }
        }
        let (share, mean) = (close as f32 / n as f32, err_sum / n as f32);
        println!(
            "{shading:?}: {n} pixels, {share:.3} within 0.15 of the query, mean error {mean:.3}, {partial} in the mix, \
             {agree} clear pixels agree, {moved} moved by the heights"
        );
        assert!(n > 20_000 && partial > 300, "{shading:?}: {n} pixels judged, {partial} in the mix");
        // A sharp, finely broken border moves by a fraction of a pixel between the pixel centre
        // the query is asked at and the pixel's area, so a few border pixels differ.
        assert!(share >= 0.95 && mean < 0.03, "{shading:?}: {share} within 0.15, mean error {mean}");
        assert!(moved > 1000, "{shading:?}: the heights changed the material at only {moved} pixels");
    }
}

#[test]
fn zero_strength_draws_the_splat_as_before() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("zero_strength_draws_the_splat_as_before") else { return };
    // A splat with height_blend 0 packs the same record as one that never had it set, and the
    // world packs nothing else differently: the pictures are identical.
    let plain = room(mat::CONCRETE, |b, p| {
        b.paint_floor_splat(p, mat::GRASS_TURF, &[0.0, 0.6, 1.0, 0.0, 0.6, 1.0]).unwrap();
    });
    let zero = splat_world(0.0);
    assert_eq!(
        pack_cells(&plain, &LightBake::flat(plain.len(), 0.35)),
        pack_cells(&zero, &LightBake::flat(zero.len(), 0.35))
    );
    let on = splat_world(1.0);
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let (a, b) = (albedo(&ctx, &plain, shading), albedo(&ctx, &zero, shading));
        assert!(a == b, "{shading:?}: strength 0 changed the picture");
        let c = albedo(&ctx, &on, shading);
        let differ = a.chunks(4).zip(c.chunks(4)).filter(|(p, q)| p != q).count();
        assert!(differ > 2000, "{shading:?}: height blending changed only {differ} pixels");
    }
}
