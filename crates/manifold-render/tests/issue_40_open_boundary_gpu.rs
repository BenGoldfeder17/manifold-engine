//! Open-sky world boundaries on the GPU (`flag::OPEN_BOUNDARY`): the CPU and GPU walks agree on a
//! flagged world, the far edge of an open-sky room is sky in the G-buffer, the face a portal
//! leaves behind inside it stays a wall, the floor is not darkened along the world's edge, and sun
//! shadow rays that leave through the boundary or run out of range in a flagged cell are lit.
//! Skips without a hardware GPU.
//!
//! Set `MANIFOLD_ISSUE40_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{AtlasImage, MeshGpuFrame};
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{EdgeKind, Patch, WorldBuilder};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GpuContext, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, trace_primary_with_meshes,
};

const W: u32 = 480;
const H: u32 = 270;
const NORTH: f32 = std::f32::consts::FRAC_PI_2;
const SURF_VOID: u32 = 1;
const SURF_FLOOR: u32 = 2;
const SURF_WALL: u32 = 4;
const SURF_SKY: u32 = 12;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// An open-sky `w x h` room with a 30-cell sky ceiling, with or without `open_boundary` on it.
fn sky_room(w: u32, h: u32, flagged: bool) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(w, h, 0.0, 30.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    if flagged {
        assert_eq!(b.open_boundary(&room), (w * h) as usize);
    }
    let spawn = Pose::new(room.at(w / 2, 1), 0.5, 0.5, NORTH);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), room)
}

fn camera(cell: u32, pos: [f32; 3], yaw: f32, pitch: f32) -> Camera {
    Camera { cell, pos, yaw, pitch, fov_y: 60.0_f32.to_radians(), ..Camera::default() }
}

/// Sky on, sun toward -y at `elevation_deg` above the horizon.
fn sun_toward_south(elevation_deg: f32) -> SkySettings {
    let e = elevation_deg.to_radians();
    SkySettings { enabled: true, sun_dir: [0.0, -e.cos(), e.sin()], ..SkySettings::default() }
}

fn renderer(ctx: &GpuContext, world: &World, quality: RayQuality, size: (u32, u32)) -> Renderer {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: size,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.5)));
    r
}

fn scene(world: &World, camera: Camera, sky: SkySettings) -> FrameScene<'_> {
    FrameScene { world: Some(world), camera, sky, fog_density: 0.0, reset_history: true, ..FrameScene::default() }
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_ISSUE40_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

/// Render one `W x H` frame; returns the RGBA image and the G-buffer.
fn shoot(
    ctx: &GpuContext,
    world: &World,
    quality: RayQuality,
    cam: Camera,
    sky: SkySettings,
    name: &str,
) -> (Vec<u8>, GBufferReadback) {
    let mut r = renderer(ctx, world, quality, (W, H));
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(world, cam, sky)).0;
    save(&format!("{name}.png"), &rgba);
    (rgba, r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer"))
}

/// The primary ray of pixel `(px, py)`, as the G-buffer pass casts it (no jitter with `Bilinear`).
fn pixel_ray(cam: &Camera, px: u32, py: u32) -> [f32; 3] {
    let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
    let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
    cam.ray(nx, ny, W as f32 / H as f32)
}

/// Mean brightness (r + g + b) over `px` in `img`.
fn mean_lum(img: &[u8], px: &[usize]) -> f64 {
    let sum: u64 = px.iter().map(|&i| img[i * 4] as u64 + img[i * 4 + 1] as u64 + img[i * 4 + 2] as u64).sum();
    sum as f64 / px.len().max(1) as f64
}

/// Pixels that are floor in both G-buffers, in a cell of `room` whose row is in `rows`.
fn floor_px(room: &Patch, a: &GBufferReadback, b: &GBufferReadback, rows: std::ops::RangeInclusive<u32>) -> Vec<usize> {
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let (sa, sb) = (a.at(x, y), b.at(x, y));
            if sa.surf == SURF_FLOOR
                && sb.surf == SURF_FLOOR
                && sa.cell == sb.cell
                && room.contains(sa.cell)
                && rows.contains(&room.xy(sa.cell).1)
            {
                out.push((y * W + x) as usize);
            }
        }
    }
    out
}

/// Pixels of `g` that are sky on a boundary edge (index 0..3; a sky ceiling has index 255).
fn edge_sky_px(g: &GBufferReadback) -> usize {
    g.samples.iter().filter(|s| s.surf == SURF_SKY && s.index < 4).count()
}

/// Cameras (off the cell centres, so few hits land exactly on a cell side) looking at the north
/// edge, up past it, along the west boundary from inside its left-out slab (x < WALL_T: grazing
/// entries), and into the north-west corner.
fn boundary_cameras(room: &Patch) -> [(&'static str, Camera); 4] {
    [
        ("looking at the edge", camera(room.at(6, 15), [0.37, 0.41, EYE], NORTH + 0.07, 0.02)),
        ("looking up past the edge", camera(room.at(6, 18), [0.61, 0.33, EYE], NORTH - 0.05, 0.6)),
        ("along the boundary", camera(room.at(0, 3), [0.03, 0.47, EYE], NORTH + 0.03, -0.05)),
        (
            "into the north-west corner",
            camera(room.at(2, 16), [0.43, 0.58, EYE], 0.75 * std::f32::consts::PI + 0.02, 0.1),
        ),
    ]
}

#[test]
fn agree_on_a_flagged_world() {
    let Some(ctx) = gpu() else { return };
    let (world, room) = sky_room(12, 20, true);
    let mut r = renderer(&ctx, &world, RayQuality::High, (320, 180));
    for (name, cam) in boundary_cameras(&room) {
        let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
        let edge_px = edge_sky_px(&r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer"));
        eprintln!(
            "{name}: {}/{} pixels agree ({:.2}%), max distance delta {:.5}, {edge_px} boundary-sky pixels",
            rep.matching_pixels,
            rep.total_pixels,
            rep.agreement_ratio * 100.0,
            rep.max_matched_distance_error
        );
        assert!(edge_px > 500, "{name}: the view shows too little of the boundary ({edge_px} px)");
        // A hit exactly on a cell side may be given to either cell (CPU and GPU round differently;
        // unflagged worlds have such pixels too): allow a few of those, not a disagreement of a
        // whole boundary (thousands of pixels).
        let off = rep.total_pixels - rep.matching_pixels;
        assert!(off <= rep.total_pixels / 5000, "{name}: CPU and GPU disagree on {off} pixels");
    }
}

#[test]
fn cpu_twin_reports_sky_at_the_edge() {
    let Some(ctx) = gpu() else { return };
    let no_meshes = MeshGpuFrame::default();
    for flagged in [true, false] {
        let (world, room) = sky_room(12, 20, flagged);
        for (name, cam) in boundary_cameras(&room) {
            let (_, g) = shoot(
                &ctx,
                &world,
                RayQuality::High,
                cam,
                SkySettings::default(),
                &format!("twin_{}_{flagged}", name.replace(' ', "_")),
            );
            // Every pixel: the same surface at the same distance; the cell too, unless the hit lies
            // exactly on a cell side (then either cell is right).
            let (mut same_cell, mut tie) = (0usize, 0usize);
            for py in 0..H {
                for px in 0..W {
                    let cpu = trace_primary_with_meshes::<&[u8]>(
                        &world,
                        &no_meshes,
                        &[],
                        cam.cell,
                        cam.pos,
                        pixel_ray(&cam, px, py),
                        60.0,
                    );
                    let s = g.at(px, py);
                    let on_side = [s.pos[0], 1.0 - s.pos[0], s.pos[1], 1.0 - s.pos[1]].iter().any(|v| v.abs() < 1.0e-3);
                    assert!(
                        cpu.surf == s.surf
                            && (cpu.surf == 0 || (cpu.t - s.t).abs() < 0.02)
                            && (cpu.cell == s.cell || on_side),
                        "flagged {flagged}, {name}, pixel ({px}, {py}): CPU twin surf {} cell {} t {}, G-buffer surf {} cell {} t {}",
                        cpu.surf,
                        cpu.cell,
                        cpu.t,
                        s.surf,
                        s.cell,
                        s.t
                    );
                    if cpu.cell == s.cell { same_cell += 1 } else { tie += 1 }
                }
            }
            eprintln!(
                "flagged {flagged}, {name}: {same_cell}/{} pixels agree with the CPU twin, {tie} cell-side ties",
                W * H
            );
        }

        // The centre ray looking at the north edge ends there: sky with the flag, wall without.
        let cam = camera(room.at(6, 15), [0.5, 0.5, EYE], NORTH, 0.0);
        let (_, g) = shoot(&ctx, &world, RayQuality::High, cam, SkySettings::default(), "twin_centre");
        let cpu = trace_primary_with_meshes::<&[u8]>(
            &world,
            &no_meshes,
            &[],
            cam.cell,
            cam.pos,
            pixel_ray(&cam, W / 2, H / 2),
            60.0,
        );
        let s = g.at(W / 2, H / 2);
        let want = if flagged { SURF_SKY } else { SURF_WALL };
        assert_eq!((cpu.surf, s.surf), (want, want), "flagged {flagged}");
        assert_eq!(cpu.cell, room.at(6, 19));
        assert_eq!(s.index, 1, "the north edge");
    }
}

#[test]
fn far_edge_is_sky_in_the_gbuffer() {
    let Some(ctx) = gpu() else { return };
    let sky = sun_toward_south(35.0);
    let (plain_world, room) = sky_room(12, 20, false);
    let (flagged_world, _) = sky_room(12, 20, true);
    let cam = camera(room.at(6, 1), [0.5, 0.5, EYE], NORTH, -0.05);
    let (_, plain) = shoot(&ctx, &plain_world, RayQuality::High, cam, sky, "far_edge_plain");
    let (_, flagged) = shoot(&ctx, &flagged_world, RayQuality::High, cam, sky, "far_edge_flagged");

    // Pixels whose ray reaches the far (north) edge: the wall there without the flag.
    let far_row = |s: &manifold_render::GBufferSample| room.contains(s.cell) && room.xy(s.cell).1 == 19;
    let far: Vec<(u32, u32)> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let s = plain.at(x, y);
            s.surf == SURF_WALL && s.index == 1 && far_row(s)
        })
        .collect();
    eprintln!("{} of {} pixels reach the far edge", far.len(), W * H);
    assert!(far.len() > (W * H / 10) as usize, "too few pixels reach the far edge: {}", far.len());
    for &(x, y) in &far {
        // Sky on the edge plane (y = 1) of a far-row cell; the slab face was WALL_T nearer, so a
        // ray may cross into the neighbouring cell of the row in between.
        let s = flagged.at(x, y);
        assert_eq!((s.surf, s.index), (SURF_SKY, 1), "pixel ({x}, {y})");
        assert!(far_row(s) && (s.pos[1] - 1.0).abs() < 1.0e-4, "pixel ({x}, {y}): {s:?}");
    }
    // With the flag no boundary wall and no void is left anywhere in the frame.
    let walls = flagged.samples.iter().filter(|s| s.surf == SURF_WALL || s.surf == SURF_VOID).count();
    assert_eq!(walls, 0, "{walls} pixels still show a boundary wall or the void");
}

#[test]
fn low_sun_lights_the_ground() {
    let Some(ctx) = gpu() else { return };
    // Quality Low: shadow rays only (no reflections), so the difference is the sun term.
    let sky = sun_toward_south(20.0);
    let (plain_world, room) = sky_room(12, 20, false);
    let (flagged_world, _) = sky_room(12, 20, true);
    let cam = camera(room.at(6, 1), [0.5, 0.5, EYE], NORTH, -0.05);
    let (plain_img, plain) = shoot(&ctx, &plain_world, RayQuality::Low, cam, sky, "low_sun_plain");
    let (flagged_img, flagged) = shoot(&ctx, &flagged_world, RayQuality::Low, cam, sky, "low_sun_flagged");
    let px = floor_px(&room, &plain, &flagged, 2..=6);
    let (l_plain, l_flagged) = (mean_lum(&plain_img, &px), mean_lum(&flagged_img, &px));
    eprintln!("{} floor px in rows 2-6: unflagged {l_plain:.1}, flagged {l_flagged:.1}", px.len());
    assert!(px.len() > 5000, "too little floor near the camera: {}", px.len());
    assert!(
        l_flagged >= 1.5 * l_plain,
        "the floor near the sun-side edge is not sunlit: flagged {l_flagged:.1}, unflagged {l_plain:.1}"
    );
}

#[test]
fn sun_rule_lights_floor_beyond_24_cells() {
    let Some(ctx) = gpu() else { return };
    // Rows 30+ are more than 24 cells of sun ray (20.8 cells across at 30 degrees) from the -y edge
    // and the ray stays far below the 30-cell sky ceiling: it runs out of range.
    let sky = sun_toward_south(30.0);
    let (plain_world, room) = sky_room(12, 40, false);
    let (flagged_world, _) = sky_room(12, 40, true);
    let cam = camera(room.at(6, 28), [0.5, 0.5, EYE], NORTH, -0.3);
    let (plain_img, plain) = shoot(&ctx, &plain_world, RayQuality::Low, cam, sky, "sun_range_plain");
    let (flagged_img, flagged) = shoot(&ctx, &flagged_world, RayQuality::Low, cam, sky, "sun_range_flagged");
    let px = floor_px(&room, &plain, &flagged, 30..=39);
    let (l_plain, l_flagged) = (mean_lum(&plain_img, &px), mean_lum(&flagged_img, &px));
    eprintln!("{} floor px in rows 30-39: unflagged {l_plain:.1}, flagged {l_flagged:.1}", px.len());
    assert!(px.len() > 5000, "too little floor 30+ rows from the edge: {}", px.len());
    assert!(l_flagged >= 1.5 * l_plain, "the far floor is not sunlit: flagged {l_flagged:.1}, unflagged {l_plain:.1}");
}

/// The face a portal leaves behind inside a flagged area (the old neighbour's face, which gluing
/// unlinks) is a wall on the GPU and in the CPU twin, not a floor-to-sky strip of the world's edge.
#[test]
fn portal_back_face_stays_a_wall_on_the_gpu() {
    let Some(ctx) = gpu() else { return };
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(6, 6, 0.0, 30.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    b.set_kind(room.at(2, 2), 0, EdgeKind::Wall);
    assert_eq!(b.open_boundary(&room), 36);
    let spawn = Pose::new(room.at(4, 2), 0.5, 0.5, NORTH);
    let mut world = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    world.glue_runtime((room.at(2, 2), 0), (room.at(1, 4), 1), EdgeKind::Door).expect("glue");
    let back = room.at(3, 2);

    // Looking west from (4,2) at the back of the portal wall: (3,2) edge 2.
    let cam = camera(room.at(4, 2), [0.43, 0.47, EYE], std::f32::consts::PI + 0.02, 0.02);
    let (_, g) = shoot(&ctx, &world, RayQuality::High, cam, SkySettings::default(), "portal_back_face");
    let s = g.at(W / 2, H / 2);
    assert_eq!((s.surf, s.cell, s.index), (SURF_WALL, back, 2), "{s:?}");
    let cpu = trace_primary_with_meshes::<&[u8]>(
        &world,
        &MeshGpuFrame::default(),
        &[],
        cam.cell,
        cam.pos,
        pixel_ray(&cam, W / 2, H / 2),
        60.0,
    );
    assert_eq!((cpu.surf, cpu.cell), (SURF_WALL, back), "{cpu:?}");
    let holes = g.samples.iter().filter(|s| s.surf == SURF_SKY && s.cell == back && s.index == 2).count();
    assert_eq!(holes, 0, "{holes} pixels see sky through the back of the portal wall");

    let mut r = renderer(&ctx, &world, RayQuality::High, (320, 180));
    let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    let off = rep.total_pixels - rep.matching_pixels;
    assert!(off <= rep.total_pixels / 5000, "CPU and GPU disagree on {off} pixels");
}

/// The floor's wall-seam darkening is left out along the world's edge, where there is no wall,
/// and kept along an ordinary boundary wall.
#[test]
fn no_seam_darkening_along_the_world_edge() {
    let Some(ctx) = gpu() else { return };
    for flagged in [true, false] {
        let (world, room) = sky_room(10, 10, flagged);
        // Down at the floor of the west ring column. Quality Off and the sky off: no shadow rays,
        // so the floor's diffuse light is the ambient term the seam darkening scales.
        let cam = camera(room.at(1, 5), [0.62, 0.47, EYE], std::f32::consts::PI + 0.02, -0.75);
        let mut r = renderer(&ctx, &world, RayQuality::Off, (W, H));
        r.config.debug_view = DebugView::DiffuseIrradiance;
        let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, cam, SkySettings::default())).0;
        save(&format!("seam_{flagged}.png"), &img);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
        let band = |lo: f32, hi: f32| -> Vec<usize> {
            (0..H)
                .flat_map(|y| (0..W).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let s = g.at(x, y);
                    s.surf == SURF_FLOOR
                        && room.contains(s.cell)
                        && room.xy(s.cell).0 == 0
                        && s.pos[0] >= lo
                        && s.pos[0] <= hi
                })
                .map(|(x, y)| (y * W + x) as usize)
                .collect()
        };
        // Within 0.14 cell of the edge (beyond the slab's WALL_T) against the middle of the cells.
        let (near, mid) = (band(0.07, 0.14), band(0.4, 0.6));
        let (l_near, l_mid) = (mean_lum(&img, &near), mean_lum(&img, &mid));
        eprintln!(
            "flagged {flagged}: near the edge {} px at {l_near:.1}, mid-cell {} px at {l_mid:.1}",
            near.len(),
            mid.len()
        );
        assert!(near.len() > 300 && mid.len() > 300, "too little floor in view: {} / {}", near.len(), mid.len());
        if flagged {
            assert!(l_near >= 0.95 * l_mid, "the floor is darkened along the world's edge: {l_near:.1} vs {l_mid:.1}");
        } else {
            assert!(l_near <= 0.9 * l_mid, "no seam darkening along a boundary wall: {l_near:.1} vs {l_mid:.1}");
        }
    }
}

/// Frame time of the open-sky repro, flagged and not (`cargo test -p manifold-render --test
/// issue_40_open_boundary_gpu -- --ignored --nocapture`). Timing only; asserts nothing.
#[test]
#[ignore]
fn bench_open_sky_repro() {
    let Some(ctx) = gpu() else { return };
    const FRAMES: u32 = 48;
    let size = (1920u32, 1080u32);
    for flagged in [false, true] {
        let (world, room) = sky_room(12, 20, flagged);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Auto,
            output_size: size,
            debug_view: DebugView::None,
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("issue-40-bench"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut frame = |f: u32| {
            let cam = camera(room.at(6, 1), [0.5, 0.5, EYE], NORTH + 0.01 * f as f32, -0.05);
            let sc = FrameScene { reset_history: f == 0, ..scene(&world, cam, sun_toward_south(20.0)) };
            let mut enc =
                ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("issue-40-bench") });
            r.render_frame(&ctx.device, &ctx.queue, &mut enc, &view, &sc);
            ctx.queue.submit([enc.finish()]);
        };
        for f in 0..4 {
            frame(f);
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let t0 = std::time::Instant::now();
        for f in 4..4 + FRAMES {
            frame(f);
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        eprintln!(
            "open-sky repro 1920x1080 High, flagged {flagged}: shader compile {:.1} ms, avg frame {ms:.2} ms",
            r.shader_compile_ms
        );
    }
}
