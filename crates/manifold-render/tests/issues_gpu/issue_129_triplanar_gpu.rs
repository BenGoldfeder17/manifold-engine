//! Triplanar projection of world-UV override slots (issue #129): a steep floor is textured from
//! the side instead of stretching the from-above projection down the slope; level floors are
//! unchanged; without the flag the old (stretched) mapping is kept; and in physical shading the
//! projection weights follow the smoothed floor normal, so two cells of different slope show no
//! seam. Skips without a hardware GPU.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, UvOrigin, World};
use manifold_render::test_support::{gpu_context_or_skip, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 144;
/// Gradient of the test cliff: its floor rises 3 cells per cell.
const G: f32 = 3.0;

/// 64 x 64 image of 8-texel light and dark bands: across the columns (`by_rows = false`, the
/// colour depends on u only) or across the rows (the colour depends on v only). Four band pairs
/// per image.
fn bands(by_rows: bool) -> AtlasImage {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for r in 0..64usize {
        for c in 0..64usize {
            let k = if by_rows { r } else { c };
            let px = if (k / 8) % 2 == 0 { [235u8, 235, 235, 255] } else { [30u8, 30, 30, 255] };
            rgba[(r * 64 + c) * 4..][..4].copy_from_slice(&px);
        }
    }
    AtlasImage { width: 64, height: 64, rgba }
}

/// True where a band image is light at texture coordinate `t`, and how far `t` is from the
/// nearest band edge (in bands, 0..0.5).
fn band(t: f32) -> (bool, f32) {
    let b = t.rem_euclid(1.0) * 8.0;
    let f = b - b.floor();
    ((b.floor() as u32).is_multiple_of(2), f.min(1.0 - f))
}

fn registry(img: AtlasImage, scale: f32, triplanar: bool) -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(img);
    o.world_uv = true;
    o.scale = scale;
    o.triplanar = triplanar;
    reg.set_material_override(mat::CONCRETE, o).unwrap();
    reg
}

/// A row of open-sky cells whose floors follow `heights` (one per corner along x).
fn terrain(heights: &[f32]) -> World {
    let n = heights.len() as u32 - 1;
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(n, 1, 0.0, 12.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    b.set_uv_origin(&p, UvOrigin::ZERO).unwrap();
    let corners: Vec<f32> = heights.iter().chain(heights).copied().collect();
    b.set_floor_heights(&p, &corners).unwrap();
    b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() })
}

fn albedo(ctx: &GpuContext, world: &World, reg: &AssetRegistry, camera: Camera, shading: ShadingModel) -> Vec<u8> {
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
    render_frames(ctx, &mut r, 2, |_| FrameScene {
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

fn red(img: &[u8], x: u32, y: u32) -> f32 {
    img[((y * W + x) * 4) as usize] as f32
}

/// The floor point of cell `cell` that the centre ray of pixel `(x, y)` hits, in that cell's chart.
fn floor_hit(world: &World, cam: &Camera, cell: u32, x: u32, y: u32) -> Option<[f32; 3]> {
    let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    let hit = march(world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, W as f32 / H as f32), 60.0, 32);
    (hit.surf == Surf::Floor && hit.cell == cell).then_some(hit.pos)
}

/// Share of the cliff's pixels whose light/dark band is the one `coord` predicts from the hit
/// point (pixels near a band edge are skipped), and the number of pixels judged.
fn agreement(world: &World, cam: &Camera, img: &[u8], coord: impl Fn([f32; 3]) -> f32) -> (f32, u32) {
    let (mut ok, mut n) = (0u32, 0u32);
    for y in 0..H {
        for x in 0..W {
            let Some(p) = floor_hit(world, cam, 1, x, y) else { continue };
            // Keep clear of the walls (0.06 inside the cell's edges) and their pixels.
            if p[0] < 0.05 || p[0] > 0.9 || p[1] < 0.12 || p[1] > 0.88 {
                continue;
            }
            let (light, edge_dist) = band(coord(p));
            if edge_dist < 0.25 {
                continue;
            }
            n += 1;
            ok += ((red(img, x, y) > 128.0) == light) as u32;
        }
    }
    (ok as f32 / n.max(1) as f32, n)
}

/// A level cell (0) and a cliff of gradient `G` (cell 1), seen square-on from the level cell.
fn cliff() -> (World, Camera) {
    let world = terrain(&[0.0, 0.0, G]);
    let pitch = -(1.0f32 / G).atan();
    // Looking along the cliff's inward normal at its centre (1.5, 0.5, 1.5) from x = 0.2.
    let t = 1.3 / pitch.cos();
    let cam = Camera { cell: 0, pos: [0.2, 0.5, 1.5 - t * pitch.sin()], yaw: 0.0, pitch, ..Camera::default() };
    (world, cam)
}

#[test]
fn a_cliff_is_textured_from_the_side() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("a_cliff_is_textured_from_the_side") else { return };
    let (world, cam) = cliff();
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        // Without the flag the image is projected from above: u is the plan position, so bands
        // across u are `sqrt(1 + G^2)` = 3.16 times too long down the slope.
        let off_u = albedo(&ctx, &world, &registry(bands(false), 1.0, false), cam, shading);
        save(&format!("issue129_{shading:?}_off"), &off_u);
        let (share, n) = agreement(&world, &cam, &off_u, |p| 1.0 + p[0]);
        println!("{shading:?} off, bands across u: {share:.3} of {n} pixels follow the plan position");
        assert!(n > 1500 && share > 0.97, "{shading:?}: from-above projection, {share} of {n}");

        // With the flag the cliff is projected from the side: v is the height, so bands across v
        // are `sqrt(1 + 1 / G^2)` = 1.05 times their size on a wall (5 % instead of 216 % long).
        let on_v = albedo(&ctx, &world, &registry(bands(true), 1.0, true), cam, shading);
        save(&format!("issue129_{shading:?}_on_v"), &on_v);
        let (share, n) = agreement(&world, &cam, &on_v, |p| p[2]);
        println!("{shading:?} on, bands across v: {share:.3} of {n} pixels follow the height");
        assert!(n > 1500 && share > 0.97, "{shading:?}: side projection v, {share} of {n}");

        // Its u runs along the cliff, as on a riser facing the same way (west here, so u is
        // minus the plan y; issue_129_triplanar_riser_gpu.rs checks the meeting).
        let on_u = albedo(&ctx, &world, &registry(bands(false), 1.0, true), cam, shading);
        save(&format!("issue129_{shading:?}_on_u"), &on_u);
        let (share, n) = agreement(&world, &cam, &on_u, |p| -p[1]);
        println!("{shading:?} on, bands across u: {share:.3} of {n} pixels follow minus the plan y");
        assert!(n > 1500 && share > 0.97, "{shading:?}: side projection u, {share} of {n}");

        // The flag changes what the cliff shows: the from-above prediction no longer holds.
        let (share, _) = agreement(&world, &cam, &on_u, |p| 1.0 + p[0]);
        assert!(share < 0.8, "{shading:?}: the flag left the from-above projection in place ({share})");
    }
}

#[test]
fn level_floors_are_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("level_floors_are_unchanged") else { return };
    // Level ground and a gentle slope (gradient 0.3, below the 0.48 where the side projection starts).
    let world = terrain(&[0.0, 0.0, 0.3]);
    let cam = Camera { cell: 0, pos: [0.3, 0.5, 1.1], yaw: 0.0, pitch: -0.75, ..Camera::default() };
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let off = albedo(&ctx, &world, &registry(bands(false), 0.5, false), cam, shading);
        let on = albedo(&ctx, &world, &registry(bands(false), 0.5, true), cam, shading);
        save(&format!("issue129_{shading:?}_level"), &on);
        assert!(off.chunks(4).any(|p| p[0] > 200) && off.chunks(4).any(|p| p[0] < 60), "the bands are in view");
        let differing = off.chunks(4).zip(on.chunks(4)).filter(|(a, b)| a != b).count();
        let max_diff = off.iter().zip(&on).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        assert!(
            off == on,
            "{shading:?}: the flag changed a level or gently sloped floor ({differing} of {} pixels differ, by up to {max_diff})",
            off.len() / 4
        );
    }
}

#[test]
fn slopes_of_different_steepness_meet_without_a_seam() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("slopes_of_different_steepness_meet_without_a_seam") else { return };
    // Gradients 0.8 and 1.3 meet at x = 2: their own normals give the side projection weights
    // 0.27 and 0.77. The image (red rises along u, 4 cells per image) is red 128 there from above
    // and red 224 from the side (u = minus the plan y), so per-cell weights would jump by about 48 at
    // the edge.
    let world = terrain(&[0.0, 0.0, 0.8, 2.1]);
    let mut ramp = vec![0u8; 64 * 64 * 4];
    for (i, px) in ramp.chunks_mut(4).enumerate() {
        px.copy_from_slice(&[((i % 64) * 4) as u8, 128, 0, 255]);
    }
    let reg = registry(AtlasImage { width: 64, height: 64, rgba: ramp }, 4.0, true);
    let cam = Camera {
        cell: 0,
        pos: [0.3, 0.5, 1.5],
        yaw: 0.0,
        pitch: (-0.7f32).atan2(1.7),
        fov_y: 40.0_f32.to_radians(),
        ..Camera::default()
    };
    let img = albedo(&ctx, &world, &reg, cam, ShadingModel::Physical);
    save("issue129_seam", &img);
    // The pixel rows of the centre column on either side of the shared edge.
    let x = W / 2;
    let rows: Vec<(u32, u32)> = (0..H)
        .filter_map(|y| [1, 2].into_iter().find(|&c| floor_hit(&world, &cam, c, x, y).is_some()).map(|c| (y, c)))
        .collect();
    let below = rows.iter().filter(|r| r.1 == 1).map(|r| r.0).min().expect("the lower slope is in view");
    let above = rows.iter().filter(|r| r.1 == 2).map(|r| r.0).max().expect("the upper slope is in view");
    assert!(above < below && below - above <= 2, "rows {above} and {below} are not at the edge");
    let (lo, hi) = (red(&img, x, below + 1), red(&img, x, above - 1));
    let far = (red(&img, x, below + 25), red(&img, x, above - 25));
    println!("seam: red {lo} below and {hi} above the edge; 25 rows away {far:?}");
    assert!((lo - hi).abs() <= 8.0, "a seam of {} at the shared edge ({lo} below, {hi} above)", (lo - hi).abs());
    // Both projections contribute there: neither the from-above 128 nor the side's 224.
    assert!(lo > 141.0 && lo < 211.0, "red {lo} at the edge is one projection only");
}
