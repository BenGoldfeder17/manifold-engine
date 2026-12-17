//! Issue #126 on the GPU: a terrain built by `set_floor_heights` from non-planar corner heights
//! shows no riser slivers between its twisted cells (the wedges are drawn as floor and lit as
//! floor), and the G-buffer agrees with the CPU twin. Skips without a hardware GPU.

use manifold_assets::MeshGpuFrame;
use manifold_core::consts::{EYE, FLOOR_CONTINUES_MAX_STEP, TWIST_RISER_MAX, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::shading::gbuffer_shader_source_with;
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode, create_headless_context, trace_primary_with_meshes,
};

const W: u32 = 480;
const H: u32 = 270;
const N: u32 = 16;
const SURF_FLOOR: u32 = 2;
const SURF_RISER: u32 = 6;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// Corner heights in `0..0.24` cells from a hash: every quad is twisted, and no wedge between two
/// cells is taller than `TWIST_RISER_MAX` (at most half the sum of two twists of up to 0.48 / 2).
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
    // No boundary walls: the sun reaches the whole patch.
    assert_eq!(b.open_boundary(&p), (N * N) as usize);
    let spawn = Pose::new(p.at(1, 1), 0.5, 0.5, 0.8);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), p)
}

fn pixel_ray(cam: &Camera, px: u32, py: u32) -> [f32; 3] {
    let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
    let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
    cam.ray(nx, ny, W as f32 / H as f32)
}

#[test]
fn shader_constants_match_the_core() {
    let _gpu = crate::gpu_lock();
    let src = gbuffer_shader_source_with(ShadingModel::Stylised, false);
    assert!(src.contains(&format!("const TWIST_RISER_MAX: f32 = {TWIST_RISER_MAX:?};")));
    assert!(src.contains(&format!("const FLOOR_CONTINUES_MAX_STEP: f32 = {FLOOR_CONTINUES_MAX_STEP:?};")));
}

#[test]
fn twisted_terrain_shows_no_riser_slivers() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu() else { return };
    let (world, p) = terrain();
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    let cell = p.at(1, 1);
    let eye = world.cell(cell).floor.at(0.4, 0.45) + EYE;
    // Grazing view across the patch's diagonal, a high sun behind the camera.
    let cam = Camera {
        cell,
        pos: [0.4, 0.45, eye],
        yaw: 0.8,
        pitch: -0.12,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let e = 60.0_f32.to_radians();
    let sky =
        SkySettings { enabled: true, sun_dir: [-0.5 * e.cos(), -0.866 * e.cos(), e.sin()], ..SkySettings::default() };
    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    if let Some(dir) = std::env::var_os("MANIFOLD_ISSUE126_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = manifold_assets::AtlasImage { width: W, height: H, rgba: rgba.clone() };
        std::fs::write(dir.join("twisted_terrain.png"), img.encode_png().unwrap()).unwrap();
    }

    let no_meshes = MeshGpuFrame::default();
    let lum = |i: usize| rgba[i * 4] as f64 + rgba[i * 4 + 1] as f64 + rgba[i * 4 + 2] as f64;
    let (mut agree, mut risers) = (0usize, 0usize);
    let (mut wedge_n, mut wedge_lum, mut floor_n, mut floor_lum) = (0usize, 0.0f64, 0usize, 0.0f64);
    for py in 0..H {
        for px in 0..W {
            let s = g.at(px, py);
            let cpu = trace_primary_with_meshes::<&[u8]>(
                &world,
                &no_meshes,
                &[],
                cam.cell,
                cam.pos,
                pixel_ray(&cam, px, py),
                60.0,
            );
            if cpu.surf == s.surf && cpu.cell == s.cell && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.02) {
                agree += 1;
            }
            if s.surf == SURF_RISER {
                risers += 1;
            }
            if s.surf == SURF_FLOOR && p.contains(s.cell) {
                let below = world.cell(s.cell).floor.at(s.pos[0], s.pos[1]) - s.pos[2];
                let i = (py * W + px) as usize;
                if below > 2.0e-3 {
                    // A wedge hit: on the entry edge, below the entered cell's plane.
                    assert!(below <= TWIST_RISER_MAX + 1.0e-3, "pixel ({px}, {py}): {below} below the floor");
                    wedge_n += 1;
                    wedge_lum += lum(i);
                } else {
                    floor_n += 1;
                    floor_lum += lum(i);
                }
            }
        }
    }
    let total = (W * H) as usize;
    let (wedge_mean, floor_mean) = (wedge_lum / wedge_n.max(1) as f64, floor_lum / floor_n.max(1) as f64);
    eprintln!(
        "{agree}/{total} pixels agree with the CPU twin; {risers} riser px; {wedge_n} wedge px (mean {wedge_mean:.1}), {floor_n} floor px (mean {floor_mean:.1})"
    );
    assert_eq!(risers, 0, "riser slivers are left on the terrain");
    assert!(wedge_n > 300, "the view shows too few twist wedges to test: {wedge_n}");
    assert!(agree as f64 >= 0.995 * total as f64, "CPU and GPU agree on only {agree}/{total} pixels");
    assert!(
        wedge_mean >= 0.6 * floor_mean,
        "wedges are drawn dark: mean {wedge_mean:.1} against {floor_mean:.1} for the floor"
    );
}
