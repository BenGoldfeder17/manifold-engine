//! Triplanar cliffs meet terrain steps without a mirror (issue #129): the side projection of a
//! steep triplanar floor runs its `u` the way a riser facing the same way does, so where a
//! cliff rises from the top of a step face the image continues across the line instead of
//! flipping, in both shading models. With issue #130's stochastic tiling and drift the side
//! projection is tiled on its own coordinates and drifts as the riser does, so the line stays
//! continuous. Skips without a hardware GPU.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Plane, UvOrigin, World};
use manifold_render::test_support::{gpu_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 192;

/// 64 x 64 image whose red rises along u (columns), one image per cell.
fn registry() -> AssetRegistry {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        px.copy_from_slice(&[((i % 64) * 4) as u8, 128, 0, 255]);
    }
    slot_registry(AtlasImage { width: 64, height: 64, rgba }, |o| o)
}

/// 64 x 64 image whose red is one smooth wave along u (`128 + 100 sin(2 pi u)`), so it has no
/// edge where the image repeats.
fn wave() -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        let u = ((i % 64) as f32 + 0.5) / 64.0;
        px.copy_from_slice(&[(128.0 + 100.0 * (std::f32::consts::TAU * u).sin()).round() as u8, 128, 0, 255]);
    }
    AtlasImage { width: 64, height: 64, rgba }
}

/// A world-UV triplanar override of `mat::CONCRETE` with `albedo`, one image per cell, and more
/// fields set by `more`.
fn slot_registry(albedo: AtlasImage, more: impl FnOnce(MaterialOverride) -> MaterialOverride) -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(albedo);
    o.world_uv = true;
    o.triplanar = true;
    reg.set_material_override(mat::CONCRETE, more(o)).unwrap();
    reg
}

/// Level ground (cell 0) and a west-facing cliff of gradient 3 (cell 1) whose foot stands 0.4
/// cells above the ground: a riser 0.4 high on cell 1's west edge, the cliff rising from its top.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 12.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    b.set_uv_origin(&p, UvOrigin::ZERO).unwrap();
    b.cell_mut(p.at(1, 0)).floor = Plane::sloped(0.4 + 1.5, 3.0, 0.0);
    // The riser takes the higher cell's wall material: the same overridden slot.
    b.match_wall_mats_to_floor(&p);
    b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() })
}

/// In the level cell at the height of the step's top, looking east at the line where the cliff
/// meets the riser.
fn camera() -> Camera {
    Camera { cell: 0, pos: [0.2, 0.5, 0.4], yaw: 0.0, pitch: 0.0, fov_y: 70.0_f32.to_radians(), ..Camera::default() }
}

fn albedo(ctx: &GpuContext, world: &World, reg: &AssetRegistry, shading: ShadingModel) -> Vec<u8> {
    albedo_at(ctx, world, reg, shading, 0.0)
}

fn albedo_at(ctx: &GpuContext, world: &World, reg: &AssetRegistry, shading: ShadingModel, time: f32) -> Vec<u8> {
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
    let camera = camera();
    render_frames(ctx, &mut r, 2, |_| FrameScene {
        world: Some(world),
        camera,
        fog_density: 0.0,
        reset_history: true,
        time_secs: time,
        ..FrameScene::default()
    })
}

fn save(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}

fn red(img: &[u8], x: u32, y: u32) -> f32 {
    img[((y * W + x) * 4) as usize] as f32
}

/// What the centre ray of pixel `(x, y)` hits: the surface and the cell-local point.
fn hit(world: &World, x: u32, y: u32) -> (Surf, u32, [f32; 3]) {
    let cam = camera();
    let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    let h = march(world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, W as f32 / H as f32), 40.0, 16);
    (h.surf, h.cell, h.pos)
}

#[test]
fn a_cliff_continues_the_riser_below_it() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("a_cliff_continues_the_riser_below_it") else { return };
    let world = world();
    let reg = registry();
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let img = albedo(&ctx, &world, &reg, shading);
        save(&format!("issue129_riser_{shading:?}"), &img);
        let (mut cols, mut worst, mut sum) = (0u32, 0.0f32, 0.0f32);
        let (mut judged, mut predicted) = (0u32, 0u32);
        for x in 0..W {
            // The rows of this column: the riser below the meeting line, the cliff above it.
            let rows: Vec<(u32, Surf, [f32; 3])> = (0..H)
                .filter_map(|y| {
                    let (s, c, p) = hit(&world, x, y);
                    (c == 1 && (s == Surf::Riser || s == Surf::Floor)).then_some((y, s, p))
                })
                .collect();
            for &(y, _, p) in &rows {
                // Away from the walls and from where u wraps (plan y 0 and 1), red is 4 per
                // texel of u = -y: 255 (1 - y) up to the texel steps.
                if p[1] > 0.12 && p[1] < 0.88 {
                    judged += 1;
                    predicted += ((red(&img, x, y) - 255.0 * (1.0 - p[1])).abs() <= 12.0) as u32;
                }
            }
            let top_riser = rows.iter().filter(|r| r.1 == Surf::Riser).map(|r| r.0).min();
            let low_cliff = rows.iter().filter(|r| r.1 == Surf::Floor).map(|r| r.0).max();
            let (Some(r), Some(f)) = (top_riser, low_cliff) else { continue };
            let py = hit(&world, x, r).2[1];
            if f + 1 != r || py < 0.15 || py > 0.85 || r + 2 >= H || f < 2 {
                continue;
            }
            // Two rows below and above the line: the same u on both sides.
            let (below, above) = (red(&img, x, r + 2), red(&img, x, f - 2));
            worst = worst.max((below - above).abs());
            sum += (below - above).abs();
            cols += 1;
        }
        let share = predicted as f32 / judged.max(1) as f32;
        println!(
            "{shading:?}: {cols} columns cross the line, mean jump {:.1}, worst {worst:.1}; {share:.3} of {judged} pixels at u = -y",
            sum / cols.max(1) as f32
        );
        assert!(cols > 80 && judged > 5000, "{shading:?}: {cols} columns, {judged} pixels");
        assert!(share > 0.97, "{shading:?}: only {share} of the riser and cliff pixels run u = -y");
        // A mirrored image would jump by 255 |1 - 2y|: about 120 on average over these columns.
        assert!(sum / (cols as f32) < 6.0 && worst <= 16.0, "{shading:?}: the image jumps at the line ({worst})");
    }
}

/// Means over the columns that cross the line where the cliff meets the riser (`cols`): the
/// change of red across the line (two rows below it against two rows above it, `line`) and, as
/// controls, the change over the same five rows inside the riser and inside the cliff. `pixels`
/// are the cliff and riser pixels away from the walls (`(x, y)`).
struct LineJumps {
    cols: u32,
    line: f32,
    in_riser: f32,
    in_cliff: f32,
    pixels: Vec<(u32, u32)>,
}

fn line_jumps(world: &World, img: &[u8]) -> LineJumps {
    let (mut cols, mut line, mut in_riser, mut in_cliff) = (0u32, 0.0f32, 0.0f32, 0.0f32);
    let mut pixels = Vec::new();
    for x in 0..W {
        let rows: Vec<(u32, Surf, [f32; 3])> = (0..H)
            .filter_map(|y| {
                let (s, c, p) = hit(world, x, y);
                (c == 1 && (s == Surf::Riser || s == Surf::Floor)).then_some((y, s, p))
            })
            .collect();
        pixels.extend(rows.iter().filter(|r| r.2[1] > 0.12 && r.2[1] < 0.88).map(|r| (x, r.0)));
        let top_riser = rows.iter().filter(|r| r.1 == Surf::Riser).map(|r| r.0).min();
        let low_cliff = rows.iter().filter(|r| r.1 == Surf::Floor).map(|r| r.0).max();
        let (Some(r), Some(f)) = (top_riser, low_cliff) else { continue };
        let on = |y: u32, s: Surf| rows.iter().any(|q| q.0 == y && q.1 == s);
        let py = hit(world, x, r).2[1];
        if f + 1 != r || py < 0.15 || py > 0.85 || f < 7 || !on(r + 7, Surf::Riser) || !on(f - 7, Surf::Floor) {
            continue;
        }
        line += (red(img, x, r + 2) - red(img, x, f - 2)).abs();
        in_riser += (red(img, x, r + 2) - red(img, x, r + 7)).abs();
        in_cliff += (red(img, x, f - 2) - red(img, x, f - 7)).abs();
        cols += 1;
    }
    let n = cols.max(1) as f32;
    LineJumps { cols, line: line / n, in_riser: in_riser / n, in_cliff: in_cliff / n, pixels }
}

#[test]
fn a_tiled_drifting_cliff_continues_the_riser_below_it() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("a_tiled_drifting_cliff_continues_the_riser_below_it") else { return };
    let world = world();
    let plain = slot_registry(wave(), |o| o);
    let tiled = slot_registry(wave(), |o| o.with_anti_tiling(1.0));
    let drifting = slot_registry(wave(), |o| o.with_anti_tiling(1.0).with_scroll([0.3, 0.2]));
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let base = albedo(&ctx, &world, &plain, shading);
        for (name, reg, time) in [("tiled", &tiled, 0.0), ("drifting", &drifting, 1.7)] {
            let img = albedo_at(&ctx, &world, reg, shading, time);
            save(&format!("issue129_riser_{name}_{shading:?}"), &img);
            let LineJumps { cols, line, in_riser, in_cliff, pixels } = line_jumps(&world, &img);
            // The tiling (and the drift) do change the riser and the cliff.
            let changed = pixels.iter().map(|&(x, y)| (red(&img, x, y) - red(&base, x, y)).abs()).sum::<f32>()
                / pixels.len().max(1) as f32;
            println!(
                "{shading:?} {name}: {cols} columns; change of red across the line {line:.1}, inside the riser \
                 {in_riser:.1}, inside the cliff {in_cliff:.1}; mean change from the plain slot {changed:.1} over {} pixels",
                pixels.len()
            );
            assert!(cols > 60 && pixels.len() > 5000, "{shading:?} {name}: {cols} columns, {} pixels", pixels.len());
            assert!(changed > 10.0, "{shading:?} {name}: the slot looks untiled ({changed})");
            // Across the line red changes about as much as over the same rows inside either
            // surface. An untiled or still side projection over a tiled, drifting riser would
            // change it by tens of levels.
            let control = in_riser.max(in_cliff);
            assert!(
                line <= 1.5 * control + 3.0,
                "{shading:?} {name}: the image jumps at the line ({line} against {control})"
            );
        }
    }
}
