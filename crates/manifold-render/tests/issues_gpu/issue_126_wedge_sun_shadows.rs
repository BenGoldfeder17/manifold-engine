//! Issue #126 on the GPU, with a low sun in front of the camera: a twist wedge drawn as floor is
//! not shadowed by the terrain right behind it. A wedge hit lies on the entry edge up to
//! `TWIST_RISER_MAX` below its cell's floor plane, so a sun ray started there could leave the cell
//! still under the floor and stop on the next wedge or riser (dark specks along the wedges). The
//! light passes start secondary rays of such hits on the floor plane (`wedge_ray_base`, the twin
//! of `manifold_core::march::secondary_ray_base`). This test predicts every floor pixel's sun
//! visibility on the CPU from that base and checks the light pass's raw output against it, in
//! both shading models. Skips without a hardware GPU.

use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march, secondary_ray_base};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::shading::physical_mode_support;
use manifold_render::test_support::{gpu_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{DebugView, Denoise, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};
use std::collections::BTreeMap;

const W: u32 = 480;
const H: u32 = 270;
const N: u32 = 16;
const SURF_FLOOR: u32 = 2;

/// The terrain of `issue_126_twist_risers.rs`: every quad twisted, no wedge above the limit.
fn height(i: u32, j: u32) -> f32 {
    let mut h = i.wrapping_mul(0x9E37_79B1) ^ j.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0 * 0.24
}

fn terrain() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(N, N, 0.0, 6.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let heights: Vec<f32> = (0..=N).flat_map(|j| (0..=N).map(move |i| height(i, j))).collect();
    b.set_floor_heights(&p, &heights).unwrap();
    assert_eq!(b.open_boundary(&p), (N * N) as usize);
    let spawn = Pose::new(p.at(1, 1), 0.5, 0.5, 0.8);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), p)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Whether a sun ray from `base` (offset along `n`) is blocked. Every chart of the patch is
/// aligned with the camera's, and the patch is open sky with an open edge, so a ray that is not
/// blocked ends in sky or runs out in an open-sky cell: lit in both shading models.
fn blocked(world: &World, cell: u32, base: [f32; 3], n: [f32; 3], sun: [f32; 3]) -> bool {
    let o = [base[0] + n[0] * 0.005, base[1] + n[1] * 0.005, base[2] + n[2] * 0.005];
    !matches!(march(world, cell, o, sun, 96.0, 256).surf, Surf::Sky | Surf::Miss)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    if v.is_empty() { f32::NAN } else { v[v.len() / 2] }
}

/// A floor pixel facing the sun.
struct Px {
    cell: u32,
    /// Stylised: luminance of the raw diffuse light. Physical: the raw sun visibility.
    value: f32,
    /// The CPU's sun ray from the lifted base is blocked.
    shadow: bool,
    wedge: bool,
    /// A wedge whose sun ray, traced from the hit itself, is blocked.
    shadow_from_hit: bool,
}

#[test]
fn wedges_are_not_shadowed_by_the_terrain_behind_them() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("wedges_are_not_shadowed_by_the_terrain_behind_them") else { return };
    let (world, p) = terrain();
    let cell = p.at(1, 1);
    let cam = Camera {
        cell,
        pos: [0.4, 0.45, world.cell(cell).floor.at(0.4, 0.45) + EYE],
        yaw: 0.8,
        pitch: -0.12,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    // A 12-degree sun straight ahead: the light along every wedge comes over the cell it enters.
    let fwd = cam.ray(0.0, 0.0, W as f32 / H as f32);
    let e = 12.0_f32.to_radians();
    let horiz = (fwd[0] * fwd[0] + fwd[1] * fwd[1]).sqrt();
    let sun = [fwd[0] / horiz * e.cos(), fwd[1] / horiz * e.cos(), e.sin()];

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        if shading == ShadingModel::Physical
            && let Err(e) = physical_mode_support(&ctx.adapter)
        {
            eprintln!("skipping physical shading: {e}");
            continue;
        }
        // One raw frame; physical shading without probe updates.
        let cfg = RenderConfig {
            quality: RayQuality::Low,
            shading,
            denoise: Denoise::Raw,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            debug_view: DebugView::None,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        let sky = SkySettings { enabled: true, sun_dir: sun, ..SkySettings::default() };
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
        let light = read_light_targets(&ctx, &r);
        assert_eq!((light.width, light.height), (W, H), "{shading:?}: traced size");
        let value = |i: usize| match &light.sun_term {
            Some(sun_term) => sun_term[i][3],
            None => {
                let [r, g, b, _] = light.diff[i];
                0.2126 * r + 0.7152 * g + 0.0722 * b
            }
        };

        let mut px = Vec::new();
        for y in 0..H {
            for x in 0..W {
                let s = g.at(x, y);
                if s.surf != SURF_FLOOR || !p.contains(s.cell) || dot(s.normal, sun) < 0.1 {
                    continue;
                }
                let c = world.cell(s.cell);
                let wedge = c.floor.at(s.pos[0], s.pos[1]) - s.pos[2] > 2.0e-3;
                let base = secondary_ray_base(c, Surf::Floor, s.pos);
                px.push(Px {
                    cell: s.cell,
                    value: value((y * W + x) as usize),
                    shadow: blocked(&world, s.cell, base, s.normal, sun),
                    wedge,
                    shadow_from_hit: wedge && blocked(&world, s.cell, s.pos, s.normal, sun),
                });
            }
        }

        // Physical: the raw sun visibility is 0 or 1 (one sample of the sun's disc). Stylised: the
        // diffuse light is the ambient term in shadow and more in the sun. A cell's floor is one
        // plane, so its pixels share one sun angle: a pixel is dark when its light is nearer the
        // shadowed level than its cell's sunlit level (cells with too little sunlit floor, or too
        // little sun, are not judged).
        let dark_below: BTreeMap<u32, f32> = if shading == ShadingModel::Physical {
            px.iter().map(|q| (q.cell, 0.5)).collect()
        } else {
            let shadowed = median(px.iter().filter(|q| !q.wedge && q.shadow).map(|q| q.value).collect());
            let mut cells = BTreeMap::new();
            for q in &px {
                cells.entry(q.cell).or_insert_with(Vec::new).push(q);
            }
            cells
                .into_iter()
                .filter_map(|(cell, qs)| {
                    let v: Vec<f32> = qs.iter().filter(|q| !q.wedge && !q.shadow).map(|q| q.value).collect();
                    let sunlit = if v.len() >= 20 { median(v) } else { f32::NAN };
                    (sunlit > 1.5 * shadowed).then_some((cell, 0.5 * (sunlit + shadowed)))
                })
                .collect()
        };
        let judged: Vec<(&Px, bool)> =
            px.iter().filter_map(|q| dark_below.get(&q.cell).map(|&limit| (q, q.value < limit))).collect();
        let plain: Vec<_> = judged.iter().filter(|(q, _)| !q.wedge).collect();
        let plain_agree = plain.iter().filter(|(q, dark)| *dark == q.shadow).count();
        // Wedges the CPU sees lit from the lifted base, the ones among them that a ray from the hit
        // itself finds shadowed (the self-shadowing this guards against), and those drawn dark.
        let lit_wedges: Vec<_> = judged.iter().filter(|(q, _)| q.wedge && !q.shadow).collect();
        let from_hit = lit_wedges.iter().filter(|(q, _)| q.shadow_from_hit).count();
        let dark_wedges = lit_wedges.iter().filter(|(_, dark)| *dark).count();
        eprintln!(
            "{shading:?}: {} cells judged; {plain_agree}/{} plain floor px agree with the CPU; {} sunlit wedge px, {dark_wedges} drawn dark; {from_hit} of them shadowed when traced from the hit itself",
            dark_below.len(),
            plain.len(),
            lit_wedges.len()
        );
        assert!(dark_below.len() >= 30 && plain.len() > 5000, "{shading:?}: too little sunlit floor to judge");
        assert!(
            plain_agree as f64 >= 0.98 * plain.len() as f64,
            "{shading:?}: the CPU sun model does not match the GPU"
        );
        assert!(lit_wedges.len() > 300, "{shading:?}: too few sunlit wedge pixels: {}", lit_wedges.len());
        assert!(from_hit >= 20, "{shading:?}: the view tests too few self-shadowing wedges: {from_hit}");
        assert!(
            dark_wedges as f64 <= 0.02 * lit_wedges.len() as f64,
            "{shading:?}: {dark_wedges} of {} sunlit wedge pixels are drawn in shadow",
            lit_wedges.len()
        );
    }
}
