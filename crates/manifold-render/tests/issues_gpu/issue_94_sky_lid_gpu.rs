//! Issue #94 on the GPU: a rising primary ray that enters a sky-ceiling cell above that cell's lid
//! becomes sky on the entry (it used to fly on above every lower lid), and the G-buffer agrees
//! with the CPU twin. Skips without a hardware GPU.

use manifold_assets::MeshGpuFrame;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Plane, Pose, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context, trace_primary_with_meshes,
};

const W: u32 = 320;
const H: u32 = 180;
const NORTH: f32 = std::f32::consts::FRAC_PI_2;
const SURF_SKY: u32 = 12;
/// Rows `0..TALL_ROWS` have a 12-cell lid, the rows beyond a `LOW_LID` one.
const TALL_ROWS: u32 = 6;
const LOW_LID: f32 = 1.6;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// A 5 x 40 open-sky strip whose lid steps down from 12 cells to `LOW_LID` after `TALL_ROWS` rows.
fn stepped_lid_strip() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(5, 40, 0.0, 12.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    for y in TALL_ROWS..40 {
        for x in 0..5 {
            b.cell_mut(room.at(x, y)).ceil = Plane::flat(LOW_LID);
        }
    }
    let spawn = Pose::new(room.at(2, 1), 0.5, 0.5, NORTH);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), room)
}

fn pixel_ray(cam: &Camera, px: u32, py: u32) -> [f32; 3] {
    let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
    let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
    cam.ray(nx, ny, W as f32 / H as f32)
}

#[test]
fn rays_rising_over_a_lower_lid_end_in_sky_on_the_gpu() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu() else { return };
    let (world, room) = stepped_lid_strip();
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    let cam = Camera {
        cell: room.at(2, 1),
        pos: [0.37, 0.41, EYE],
        yaw: NORTH,
        pitch: 0.35,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let scene =
        FrameScene { world: Some(&world), camera: cam, fog_density: 0.0, reset_history: true, ..FrameScene::default() };
    r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");

    let no_meshes = MeshGpuFrame::default();
    let (mut checked, mut on_low_lid) = (0usize, 0usize);
    for py in 0..H {
        for px in 0..W {
            let d = pixel_ray(&cam, px, py);
            let s = g.at(px, py);
            let cpu = trace_primary_with_meshes::<&[u8]>(&world, &no_meshes, &[], cam.cell, cam.pos, d, 60.0);
            let on_side = [s.pos[0], 1.0 - s.pos[0], s.pos[1], 1.0 - s.pos[1]].iter().any(|v| v.abs() < 1.0e-3);
            assert!(
                cpu.surf == s.surf && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.02) && (cpu.cell == s.cell || on_side),
                "pixel ({px}, {py}): CPU twin surf {} cell {} t {}, G-buffer surf {} cell {} t {}",
                cpu.surf,
                cpu.cell,
                cpu.t,
                s.surf,
                s.cell,
                s.t
            );
            // Rays heading north and rising at least 0.2 per cell: above LOW_LID before the far
            // wall whichever lid they meet, and clear of the side walls for 12 cells.
            if d[2] > 0.2 && d[1] > 0.7 && d[0].abs() < 0.15 {
                checked += 1;
                assert_eq!(s.surf, SURF_SKY, "pixel ({px}, {py}) dir {d:?}: {s:?}");
                assert!(s.t < 12.0, "pixel ({px}, {py}): the ray flew on for {} cells", s.t);
                if room.xy(s.cell).1 >= TALL_ROWS {
                    on_low_lid += 1;
                    if room.xy(s.cell).1 > TALL_ROWS || s.pos[2] > LOW_LID + 1.0e-3 {
                        // Entered above the lid: sky right on the entry edge of the first low row.
                        assert_eq!(room.xy(s.cell).1, TALL_ROWS, "pixel ({px}, {py}): {s:?}");
                        assert!(s.pos[1].abs() < 1.0e-3, "pixel ({px}, {py}): not on the entry edge: {s:?}");
                    }
                }
            }
        }
    }
    eprintln!("{checked} rising pixels checked, {on_low_lid} ended by the low lid");
    assert!(checked > 2000 && on_low_lid > 500, "the view tests too little: {checked} / {on_low_lid}");
}
