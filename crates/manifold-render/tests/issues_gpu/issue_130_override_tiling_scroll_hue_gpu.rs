//! Issue #130: material overrides had no anti-tiling and no animation (the reserved `params2`
//! floats were unused), and macro variation changed brightness only. On the GPU, in both shading
//! models: `scroll` moves the image over time and wraps cleanly, `anti_tiling` breaks the exact
//! repeat from one image to the next while matching its CPU twin, and `macro_hue` shifts red
//! against blue across a large floor. Slots that use none of them render as before.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, UvOrigin, World};
use manifold_render::reference::{override_macro_tint, override_slot_tiles};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, metered_ev100, physical_context_or_skip, read_resolved_linear, render_frames,
    renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 144;
const SLOT: u8 = mat::CONCRETE;

/// A `w x h` room with a `SLOT` floor whose texture space starts at its south-west corner.
fn room(w: u32, h: u32) -> (World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(w, h, 0.0, 2.0, SLOT, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.set_uv_origin(&patch, UvOrigin::ZERO).unwrap();
    (b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() }), patch)
}

/// Looking straight down from 1.2 cells above room point `(x, y)`, north up (right = +x).
fn camera_over(patch: &manifold_core::builder::Patch, x: f32, y: f32) -> Camera {
    let (cx, cy) = (x.floor() as u32, y.floor() as u32);
    Camera {
        cell: patch.at(cx, cy),
        pos: [x - cx as f32, y - cy as f32, 1.2],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    }
}

/// Pixel of floor point `p` (room coordinates) seen by a camera placed with `camera_over(.., x, y)`.
fn pixel_of(cam: &Camera, cam_xy: [f32; 2], p: [f32; 2]) -> (u32, u32) {
    let (f, r, u) = cam.basis();
    let v = [p[0] - cam_xy[0], p[1] - cam_xy[1], -cam.pos[2]];
    let dot = |a: [f32; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    let z = dot(f);
    assert!(z > 1.0e-3, "point {p:?} is behind the camera");
    let t = (cam.fov_y * 0.5).tan();
    let (nx, ny) = (dot(r) / (z * t * W as f32 / H as f32), dot(u) / (z * t));
    let (x, y) = ((nx + 1.0) * 0.5 * W as f32, (1.0 - ny) * 0.5 * H as f32);
    assert!((2.0..W as f32 - 2.0).contains(&x) && (2.0..H as f32 - 2.0).contains(&y), "point {p:?} is off screen");
    (x as u32, y as u32)
}

fn px(rgba: &[u8], (x, y): (u32, u32)) -> [i32; 3] {
    let i = ((y * W + x) * 4) as usize;
    [rgba[i] as i32, rgba[i + 1] as i32, rgba[i + 2] as i32]
}

/// Red rises with the column and green with the row (`value = 4 * index`), blue 0.
fn ramp_rg() -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for r in 0..64usize {
        for c in 0..64usize {
            rgba[(r * 64 + c) * 4..][..4].copy_from_slice(&[(c * 4) as u8, (r * 4) as u8, 0, 255]);
        }
    }
    AtlasImage { width: 64, height: 64, rgba }
}

/// One smooth period per image: red = `128 + 100 sin(2 pi u)`, green the same along `v`.
fn waves() -> AtlasImage {
    let side = 256usize;
    let wave =
        |i: usize| (128.0 + 100.0 * (std::f32::consts::TAU * (i as f32 + 0.5) / side as f32).sin()).round() as u8;
    let mut rgba = vec![0u8; side * side * 4];
    for r in 0..side {
        for c in 0..side {
            rgba[(r * side + c) * 4..][..4].copy_from_slice(&[wave(c), wave(r), 0, 255]);
        }
    }
    AtlasImage { width: side as u32, height: side as u32, rgba }
}

fn solid(rgb: [u8; 3]) -> AtlasImage {
    AtlasImage { width: 8, height: 8, rgba: [rgb[0], rgb[1], rgb[2], 255].repeat(64) }
}

fn registry(o: MaterialOverride) -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(SLOT, o).unwrap();
    reg
}

fn renderer(ctx: &GpuContext, world: &World, reg: &AssetRegistry, shading: ShadingModel) -> Renderer {
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.0)));
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    r
}

/// The albedo view at `time` seconds.
fn shot(ctx: &GpuContext, r: &mut Renderer, world: &World, camera: Camera, time: f32) -> Vec<u8> {
    render_frames(ctx, r, 3, |_| FrameScene {
        world: Some(world),
        camera,
        time_secs: time,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    })
}

fn contexts(name: &str) -> Vec<(GpuContext, ShadingModel)> {
    let mut out = Vec::new();
    if let Some(ctx) = gpu_context_or_skip(name) {
        out.push((ctx, ShadingModel::Stylised));
    }
    if let Some(ctx) = physical_context_or_skip(name) {
        out.push((ctx, ShadingModel::Physical));
    }
    out
}

/// Name, override, floor point, expected `[red, green]` there at t = 0 and at t = 1 s, and the
/// seconds one repeat takes.
type ScrollCase = (&'static str, MaterialOverride, [f32; 2], [i32; 2], [i32; 2], f32);

#[test]
fn scroll_moves_the_image_and_wraps_after_one_repeat() {
    let _gpu = crate::gpu_lock();
    let (world, patch) = room(2, 1);
    for (ctx, shading) in contexts("scroll_moves_the_image_and_wraps_after_one_repeat") {
        let cases: Vec<ScrollCase> = vec![
            // Cell-local, one image per cell, drifting a quarter cell per second east: the centre
            // shows at t = 1 what lay a quarter cell west of it.
            (
                "local +u",
                MaterialOverride::new(ramp_rg()).with_scroll([0.25, 0.0]),
                [0.5, 0.5],
                [128, 128],
                [64, 128],
                4.0,
            ),
            // ... and north.
            (
                "local +v",
                MaterialOverride::new(ramp_rg()).with_scroll([0.0, 0.25]),
                [0.5, 0.5],
                [128, 128],
                [128, 64],
                4.0,
            ),
            // Negative speeds drift the other way.
            (
                "local -u",
                MaterialOverride::new(ramp_rg()).with_scroll([-0.25, 0.0]),
                [0.5, 0.5],
                [128, 128],
                [192, 128],
                4.0,
            ),
            // Upright layout: rows run top-down from the north, and the image still moves north.
            (
                "upright +v",
                MaterialOverride::new(ramp_rg()).with_conventions(Default::default(), true).with_scroll([0.0, 0.25]),
                [0.5, 0.5],
                [128, 128],
                [128, 192],
                4.0,
            ),
            // World UV, one image over two cells, half a cell per second: a quarter image per second.
            (
                "world +u",
                MaterialOverride::new(ramp_rg()).with_world_uv(2.0).with_scroll([0.5, 0.0]),
                [1.2, 0.5],
                [154, 64],
                [90, 64],
                4.0,
            ),
        ];
        for (name, o, p, at0, at1, period) in cases {
            let reg = registry(o);
            let mut r = renderer(&ctx, &world, &reg, shading);
            let cam = camera_over(&patch, 1.0, 0.5);
            let at = pixel_of(&cam, [1.0, 0.5], p);
            let read = |r: &mut Renderer, t: f32| {
                let c = px(&shot(&ctx, r, &world, cam, t), at);
                [c[0], c[1]]
            };
            let (c0, c1, c_wrap) = (read(&mut r, 0.0), read(&mut r, 1.0), read(&mut r, period));
            eprintln!("{shading:?} {name}: t=0 {c0:?}, t=1 {c1:?}, t={period} {c_wrap:?}");
            for k in 0..2 {
                assert!((c0[k] - at0[k]).abs() <= 10, "{shading:?} {name}: t=0 {c0:?}, expected {at0:?}");
                assert!((c1[k] - at1[k]).abs() <= 10, "{shading:?} {name}: t=1 {c1:?}, expected {at1:?}");
                assert!((c_wrap[k] - c0[k]).abs() <= 2, "{shading:?} {name}: after one repeat {c_wrap:?} vs {c0:?}");
            }
        }

        // A slot that does not scroll is the same picture at any time.
        let reg = registry(MaterialOverride::new(ramp_rg()));
        let mut r = renderer(&ctx, &world, &reg, shading);
        let cam = camera_over(&patch, 1.0, 0.5);
        let (a, b) = (shot(&ctx, &mut r, &world, cam, 0.0), shot(&ctx, &mut r, &world, cam, 7.3));
        for p in [[0.5, 0.5], [0.3, 0.7], [1.4, 0.4]] {
            let at = pixel_of(&cam, [1.0, 0.5], p);
            assert_eq!(px(&a, at), px(&b, at), "{shading:?}: a still slot changed with time at {p:?}");
        }
    }
}

#[test]
fn anti_tiling_breaks_the_repeat_and_matches_its_cpu_twin() {
    let _gpu = crate::gpu_lock();
    let (world, patch) = room(6, 6);
    let cam_xy = [3.0, 3.0];
    let cam = camera_over(&patch, cam_xy[0], cam_xy[1]);
    // Floor points and their neighbours exactly one image (one cell) to the east.
    let points: Vec<[f32; 2]> =
        (0..5).flat_map(|i| (0..4).map(move |j| [2.17 + 0.17 * i as f32, 2.72 + 0.17 * j as f32])).collect();
    for (ctx, shading) in contexts("anti_tiling_breaks_the_repeat_and_matches_its_cpu_twin") {
        let render = |o: MaterialOverride| {
            let reg = registry(o);
            let mut r = renderer(&ctx, &world, &reg, shading);
            shot(&ctx, &mut r, &world, cam, 0.0)
        };
        let repeat_error = |img: &[u8]| {
            let mut sum = 0;
            for p in &points {
                let (a, b) = (px(img, pixel_of(&cam, cam_xy, *p)), px(img, pixel_of(&cam, cam_xy, [p[0] + 1.0, p[1]])));
                sum += (a[0] - b[0]).abs() + (a[1] - b[1]).abs();
            }
            sum as f32 / points.len() as f32
        };

        let plain = render(MaterialOverride::new(waves()).with_world_uv(1.0));
        let tiled = render(MaterialOverride::new(waves()).with_world_uv(1.0).with_anti_tiling(1.0));
        let (e_plain, e_tiled) = (repeat_error(&plain), repeat_error(&tiled));
        eprintln!("{shading:?}: difference one image apart: plain {e_plain:.1}, anti-tiling {e_tiled:.1}");
        assert!(e_plain <= 8.0, "{shading:?}: plain tiling should repeat exactly, got {e_plain:.1}");
        assert!(e_tiled >= 40.0, "{shading:?}: anti-tiling still repeats: {e_tiled:.1}");

        // The GPU blend is the CPU twin's: three shifted copies with the twin's offsets and weights.
        let mut worst = 0.0f32;
        for p in points.iter().flat_map(|p| [*p, [p[0] + 1.0, p[1]]]) {
            let (offsets, weights) = override_slot_tiles(p, 1.0, 1.0, SLOT as u32);
            let mut want = [0.0f32; 2];
            for (o, wt) in offsets.iter().zip(weights) {
                want[0] += wt * (128.0 + 100.0 * (std::f32::consts::TAU * (p[0] + o[0])).sin());
                want[1] += wt * (128.0 + 100.0 * (std::f32::consts::TAU * (p[1] + o[1])).sin());
            }
            let got = px(&tiled, pixel_of(&cam, cam_xy, p));
            worst = worst.max((got[0] as f32 - want[0]).abs()).max((got[1] as f32 - want[1]).abs());
        }
        eprintln!("{shading:?}: worst difference from the CPU twin {worst:.1}");
        assert!(worst <= 14.0, "{shading:?}: GPU and CPU stochastic tiling disagree by {worst:.1}");

        // The weights sum to one: a flat image stays flat, and a strength of zero is plain tiling.
        let flat = render(MaterialOverride::new(solid([90, 140, 200])).with_world_uv(1.0));
        let flat_tiled = render(MaterialOverride::new(solid([90, 140, 200])).with_world_uv(1.0).with_anti_tiling(1.0));
        let zero = render(MaterialOverride::new(waves()).with_world_uv(1.0).with_anti_tiling(0.0));
        for p in &points {
            let at = pixel_of(&cam, cam_xy, *p);
            let (a, b) = (px(&flat, at), px(&flat_tiled, at));
            assert!((0..3).all(|k| (a[k] - b[k]).abs() <= 1), "{shading:?}: flat image changed at {p:?}: {a:?} {b:?}");
            assert_eq!(px(&zero, at), px(&plain, at), "{shading:?}: strength 0 differs from plain at {p:?}");
        }
    }
}

/// With `scroll` and `anti_tiling` together the whole stochastically tiled image drifts as one
/// piece: the triangle grid, its offsets and its blend move with the image, so a camera moved by
/// the drift sees the same picture as before (before the fix the grid stayed still and the
/// drifting image faded between copies at fixed triangle borders). Also across the 256-cell wrap
/// of the drift.
#[test]
fn stochastic_tiling_drifts_with_the_image() {
    let _gpu = crate::gpu_lock();
    let (world, patch) = room(6, 6);
    let start = [3.1f32, 2.9];
    // Image one cell wide (grid spacing 1); (scroll, seconds): the drift is scroll * seconds.
    let cases: [([f32; 2], f32); 3] = [([0.5, 0.25], 1.0), ([-0.75, 0.5], 1.0), ([8.0, 0.0], 32.0625)];
    for (ctx, shading) in contexts("stochastic_tiling_drifts_with_the_image") {
        for (scroll, t) in cases {
            for anti in [0.0f32, 1.0] {
                let o = MaterialOverride::new(waves()).with_world_uv(1.0).with_anti_tiling(anti).with_scroll(scroll);
                let reg = registry(o);
                let mut r = renderer(&ctx, &world, &reg, shading);
                let before = shot(&ctx, &mut r, &world, camera_over(&patch, start[0], start[1]), 0.0);
                // The drift modulo 256 cells (texture space repeats every 256 cells).
                let wrap = |c: f32| c - 256.0 * (c / 256.0).round();
                let d = [wrap(scroll[0] * t), wrap(scroll[1] * t)];
                let moved = [start[0] + d[0], start[1] + d[1]];
                let after = shot(&ctx, &mut r, &world, camera_over(&patch, moved[0], moved[1]), t);
                // Mean and worst channel difference over the middle of the frame (all floor).
                let (mut sum, mut worst, mut n) = (0i64, 0i32, 0i64);
                for y in H / 4..3 * H / 4 {
                    for x in W / 4..3 * W / 4 {
                        let (a, b) = (px(&before, (x, y)), px(&after, (x, y)));
                        for k in 0..2 {
                            let e = (a[k] - b[k]).abs();
                            sum += i64::from(e);
                            worst = worst.max(e);
                            n += 1;
                        }
                    }
                }
                let mean = sum as f32 / n as f32;
                eprintln!("{shading:?} anti {anti} scroll {scroll:?} t {t}: mean {mean:.2}, worst {worst}");
                assert!(
                    mean <= 1.5 && worst <= 24,
                    "{shading:?} anti {anti} scroll {scroll:?} t {t}: the drifted picture is not the same one \
                     moved (mean difference {mean:.2}, worst {worst})"
                );
            }
        }
    }
}

#[test]
fn macro_hue_shifts_red_against_blue_across_a_large_floor() {
    let _gpu = crate::gpu_lock();
    let (world, patch) = room(48, 2);
    let stops: Vec<f32> = (0..16).map(|i| 1.5 + 3.0 * i as f32).collect();
    for (ctx, shading) in contexts("macro_hue_shifts_red_against_blue_across_a_large_floor") {
        let sample = |o: MaterialOverride| -> Vec<[i32; 3]> {
            let reg = registry(o);
            let mut r = renderer(&ctx, &world, &reg, shading);
            stops
                .iter()
                .map(|&x| {
                    let cam = camera_over(&patch, x, 1.0);
                    px(&shot(&ctx, &mut r, &world, cam, 0.0), pixel_of(&cam, [x, 1.0], [x, 1.0]))
                })
                .collect()
        };
        let grey = MaterialOverride::new(solid([128, 128, 128])).with_world_uv(1.0);
        let base = sample(grey.clone());
        let b0 = base[0];
        assert!(base.iter().all(|c| *c == b0), "{shading:?}: without macro variation the floor is flat: {base:?}");

        // Brightness-only variation (what there was before) keeps the three channels together.
        let bright = sample(grey.clone().with_macro_strength(1.0));
        let spread = |v: &[[i32; 3]]| {
            v.iter().map(|c| c[0] - c[2]).max().unwrap() - v.iter().map(|c| c[0] - c[2]).min().unwrap()
        };
        assert!(spread(&bright) <= 3, "{shading:?}: macro_strength alone changed the hue: {bright:?}");
        assert!(
            bright.iter().any(|c| (c[1] - b0[1]).abs() >= 8),
            "{shading:?}: macro_strength did nothing: {bright:?}"
        );

        let hue = sample(grey.with_macro_hue(1.0));
        eprintln!("{shading:?}: base {b0:?}, hue {hue:?}");
        assert!(spread(&hue) >= 24, "{shading:?}: macro_hue does not vary the hue enough: {hue:?}");
        for (c, &x) in hue.iter().zip(&stops) {
            // Red and blue move in opposite directions, green hardly at all, as the CPU twin says.
            let tint = override_macro_tint([x, 1.0], 1.0);
            for k in 0..3 {
                let want = (b0[k] as f32 * tint[k]).clamp(0.02 * 255.0, 0.98 * 255.0);
                assert!(
                    (c[k] as f32 - want).abs() <= 4.0,
                    "{shading:?}: x = {x}: got {c:?}, twin tint {tint:?} on {b0:?}"
                );
            }
            assert!((c[0] - b0[0]) * (c[2] - b0[2]) <= 0, "{shading:?}: red and blue moved together at x = {x}: {c:?}");
        }
    }
}

/// Vertical black / white bars, four pairs per image.
fn bars() -> AtlasImage {
    let rgba = (0..64 * 64usize)
        .flat_map(|i| {
            let v = if (i % 64) / 8 % 2 == 0 { 235 } else { 20 };
            [v, v, v, 255]
        })
        .collect();
    AtlasImage { width: 64, height: 64, rgba }
}

/// The final lit image (default view, temporal accumulation on) of a drifting floor keeps the
/// contrast of a still one: the history does not smear the moving image into grey.
#[test]
fn a_drifting_image_stays_sharp_under_temporal_accumulation() {
    let _gpu = crate::gpu_lock();
    // A lit room: this test looks at the final image, not the albedo view.
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 2, 0.0, 2.0, SLOT, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cam = camera_over(&patch, 1.0, 1.0);
    for (ctx, shading) in contexts("a_drifting_image_stays_sharp_under_temporal_accumulation") {
        let contrast = |scroll: [f32; 2]| {
            let reg = registry(MaterialOverride::new(bars()).with_scroll(scroll));
            let cfg =
                RenderConfig { shading, quality: RayQuality::Low, output_size: (W, H), ..RenderConfig::default() };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
            r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
            // Meter one frame at unit exposure, then expose the sequence for middle grey.
            let frame = |f: u32, post| FrameScene {
                world: Some(&world),
                camera: cam,
                time_secs: f as f32 / 60.0,
                fog_density: 0.0,
                post,
                reset_history: f == 0,
                ..FrameScene::default()
            };
            r.render_to_rgba8(&ctx.device, &ctx.queue, &frame(0, manual_exposure(EV100_UNITY)));
            let post = manual_exposure(metered_ev100(&read_resolved_linear(&ctx, &r)));
            let mut rgba = Vec::new();
            for f in 0..24u32 {
                rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame(f, post)).0;
            }
            // Brightest minus darkest along the middle row, inside the floor.
            let row: Vec<i32> = (W / 4..3 * W / 4).map(|x| px(&rgba, (x, H / 2)).iter().sum::<i32>() / 3).collect();
            row.iter().max().unwrap() - row.iter().min().unwrap()
        };
        let (still, moving) = (contrast([0.0, 0.0]), contrast([0.5, 0.0]));
        eprintln!("{shading:?}: bar contrast still {still}, drifting {moving}");
        assert!(still >= 40, "{shading:?}: the still bars are not resolved: {still}");
        assert!(moving * 10 >= still * 7, "{shading:?}: drifting bars lost their contrast: {moving} vs {still}");
    }
}
