//! Triplanar cliffs meet terrain steps without a mirror (issue #129): the side projection of a
//! steep triplanar floor runs its `u` the way a riser facing the same way does, so where a
//! cliff rises from the top of a step face the image continues across the line instead of
//! flipping, in both shading models. Skips without a hardware GPU.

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
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(AtlasImage { width: 64, height: 64, rgba });
    o.world_uv = true;
    o.triplanar = true;
    reg.set_material_override(mat::CONCRETE, o).unwrap();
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
