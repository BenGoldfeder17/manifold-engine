//! Issue 82 (casts shadow): a mesh placed with `casts_shadow: false` (`INST_FLAG_NO_SHADOW`) is
//! skipped by the shadow rays of area lights and the sun, while camera and reflection rays still
//! see it. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_82F_OUT=<dir>` to also write the rendered PNGs. The ignored timing test:
//! `cargo test -p manifold-render --test issue_82f_casts_shadow -- --ignored --nocapture`.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_NO_SHADOW, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GBufferReadback, GBufferSample, GpuContext, QualityPreset, RayQuality,
    RenderConfig, Renderer, UpscaleMode, create_headless_context,
};
use std::time::Instant;

const SIZE: (u32, u32) = (320, 180);

/// Open-sky yard, 4 x 3 cells, white marble floor, sun from -X at 45 degrees; every mesh stands
/// in the spawn cell (room x 2, y 1).
fn yard() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "casts shadow"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.7, 0.0, 0.71]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "yard"
x = 2.5
y = 1.5
[[rooms]]
id = "yard"
width = 4
depth = 3
ceil_z = 2.0
floor_mat = "marble_white"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// A mesh authored in cells (scale 1, centred on X/Y, lowest point at z = 0).
fn mesh(id: &str, parts: Vec<PartBuilder>, textures: Vec<Vec<u8>>) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let parts = parts.into_iter().map(PartBuilder::finish).collect();
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        vec![],
        textures,
        MeshImportOptions::scale(1.0),
    )
}

fn block(id: &str, half: f32, height: f32, color: [f32; 4]) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, height], color, 0.85, 0.0);
    mesh(id, vec![pb], vec![])
}

/// A 0.36 x 1.0 panel in the plane y = 0 facing -Y.
fn panel(id: &str, color: [f32; 4], emit: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_quad(
        [[0.18, 0.0, 0.0], [-0.18, 0.0, 0.0], [-0.18, 0.0, 1.0], [0.18, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        color,
        0.9,
        emit,
    );
    mesh(id, vec![pb], vec![])
}

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block("raised_box", 0.12, 0.2, [0.85, 0.2, 0.15, 1.0]), false).unwrap();
    reg.add_mesh(block("low_block", 0.13, 0.6, [0.5, 0.5, 0.52, 1.0]), false).unwrap();
    reg.add_mesh(panel("bright_panel", [0.1, 1.0, 0.15, 1.0], 2.0), false).unwrap();
    reg.add_mesh(panel("black_panel", [0.0, 0.0, 0.0, 1.0], 0.0), false).unwrap();
    reg
}

/// Placements in the spawn cell: `(mesh, x, y, height above the floor)`, all casting shadows or
/// none.
fn frame(reg: &AssetRegistry, w: &World, meshes: &[(&'static str, f32, f32, f32)], casts_shadow: bool) -> MeshGpuFrame {
    let cell = w.meta.spawn.cell;
    let placements: Vec<MeshPlacement> = meshes
        .iter()
        .map(|&(mesh_id, x, y, z)| MeshPlacement {
            mesh_id,
            pose: Pose::new(cell, x, y, 0.0),
            z_offset: z,
            casts_shadow,
            ..Default::default()
        })
        .collect();
    reg.build_gpu_frame(w, &placements)
}

/// Camera in the spawn cell at `from`, looking at `at` (which lands on the image centre).
fn aimed(w: &World, from: [f32; 3], at: [f32; 3]) -> Camera {
    let d = [at[0] - from[0], at[1] - from[1], at[2] - from[2]];
    Camera {
        cell: w.meta.spawn.cell,
        pos: from,
        yaw: d[1].atan2(d[0]),
        pitch: d[2].atan2(d[0].hypot(d[1])),
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    }
}

struct Shot {
    rgba: Vec<u8>,
    g: GBufferReadback,
}

impl Shot {
    fn px(&self, x: u32, y: u32) -> [f32; 3] {
        let i = ((y * SIZE.0 + x) * 4) as usize;
        [0, 1, 2].map(|c| self.rgba[i + c] as f32)
    }
}

/// Lit image at native resolution, no fog, and its G-buffer.
fn render(
    ctx: &GpuContext,
    reg: &AssetRegistry,
    w: &World,
    f: &MeshGpuFrame,
    quality: RayQuality,
    camera: Camera,
    name: &str,
) -> Shot {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: SIZE,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(w, &LightBake::flat(w.len(), 0.35)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let scene = FrameScene {
        world: Some(w),
        camera,
        meshes: Some(f),
        sky: w.meta.sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    if let Some(dir) = std::env::var_os("MANIFOLD_82F_OUT") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = manifold_assets::AtlasImage { width: SIZE.0, height: SIZE.1, rgba: rgba.clone() };
        std::fs::write(dir.join(format!("{name}.png")), img.encode_png().unwrap()).unwrap();
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    assert_eq!((g.width, g.height), SIZE, "native resolution");
    Shot { rgba, g }
}

fn luma(p: [f32; 3]) -> f32 {
    (p[0] + p[1] + p[2]) / 3.0
}

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

fn pixels() -> impl Iterator<Item = (u32, u32)> {
    (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| (x, y)))
}

/// The box: 0.24 x 0.24 x 0.2 cells, its base 0.3 above the floor at (0.3, 0.5). The sun (from
/// -X, rising 1:1) throws its shadow onto the floor east of it, at about x 0.48..0.92,
/// y 0.38..0.62, which the camera sees from above the east side of the cell. RayQuality::Low:
/// primary rays and shadow jobs only, so the box reaches the floor through its shadow alone.
const BOX: (&str, f32, f32, f32) = ("raised_box", 0.3, 0.5, 0.3);

#[test]
fn no_shadow_placement_leaves_the_floor_lit() {
    let Some(ctx) = gpu() else { return };
    let w = yard();
    let reg = registry();
    let cam = aimed(&w, [0.97, 0.5, 1.5], [0.55, 0.5, 0.0]);
    let casting = frame(&reg, &w, &[BOX], true);
    let silent = frame(&reg, &w, &[BOX], false);
    assert!(silent.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW != 0));
    let bare = render(&ctx, &reg, &w, &frame(&reg, &w, &[], true), RayQuality::Low, cam, "no_box");
    let on = render(&ctx, &reg, &w, &casting, RayQuality::Low, cam, "box_casts_shadow");
    let off = render(&ctx, &reg, &w, &silent, RayQuality::Low, cam, "box_casts_no_shadow");

    // The shadow region: floor pixels clearly darker with the shadow-casting box than without it.
    // Pixels within 2 px of the box's own image are left out: the resolve filter blends them with
    // the box, with or without its shadow.
    let near_mesh = |x: u32, y: u32| {
        (x.saturating_sub(2)..=(x + 2).min(SIZE.0 - 1)).any(|nx| {
            (y.saturating_sub(2)..=(y + 2).min(SIZE.1 - 1)).any(|ny| on.g.at(nx, ny).surf == GBufferSample::SURF_MESH)
        })
    };
    let region: Vec<(u32, u32)> = pixels()
        .filter(|&(x, y)| {
            on.g.at(x, y).surf == GBufferSample::SURF_FLOOR
                && !near_mesh(x, y)
                && luma(on.px(x, y)) + 40.0 < luma(bare.px(x, y))
        })
        .collect();
    let diffs: Vec<f32> = region
        .iter()
        .map(|&(x, y)| (0..3).map(|c| (off.px(x, y)[c] - bare.px(x, y)[c]).abs()).fold(0.0, f32::max))
        .collect();
    let worst = diffs.iter().copied().fold(0.0, f32::max);
    let mean = diffs.iter().sum::<f32>() / diffs.len().max(1) as f32;
    eprintln!(
        "shadow region {} px; casts_shadow false vs no box there: max channel diff {worst}, mean {mean:.3}",
        region.len()
    );
    assert!(region.len() > 200, "the box casts a visible shadow on the floor: {} px", region.len());
    assert!(worst <= 3.0 && mean <= 0.5, "the no-shadow box still darkens the floor: max {worst}, mean {mean:.3}");

    // The box itself is still drawn, by its own (flagged) instance, exactly as the shadow caster.
    let box_px = |s: &Shot| -> Vec<(u32, u32)> {
        pixels()
            .filter(|&(x, y)| {
                s.g.at(x, y)
                    .mesh_hit()
                    .is_some_and(|(i, _)| reg.meshes()[s.g.instances[i as usize].meta[0] as usize].id == "raised_box")
            })
            .collect()
    };
    let (seen_on, seen_off) = (box_px(&on), box_px(&off));
    eprintln!("box pixels: {} casting, {} not casting", seen_on.len(), seen_off.len());
    assert!(seen_off.len() > 100, "the no-shadow box is drawn: {} px", seen_off.len());
    assert_eq!(seen_on, seen_off, "primary rays see the box the same either way");
    let (x, y) = seen_off[seen_off.len() / 2];
    let (i, _) = off.g.at(x, y).mesh_hit().unwrap();
    assert_ne!(off.g.instances[i as usize].meta[2] & INST_FLAG_NO_SHADOW, 0, "the drawn instance is the flagged one");
}

/// Glossy floor point R = (0.8, 0.3) seen from the south reflects an emissive green panel standing
/// at y = 0.85 (RayQuality::High adds the reflection job; GI stays off). A low block west of R
/// (x 0.3..0.56, height 0.6) takes R's sun. The panel casts no shadow and is still in the
/// reflection, as bright as when it casts one.
#[test]
fn still_seen_in_reflections() {
    let Some(ctx) = gpu() else { return };
    let w = yard();
    let reg = registry();
    const R: [f32; 3] = [0.8, 0.3, 0.0];
    let cam = aimed(&w, [0.8, 0.02, 0.4], R);
    let centre = |s: &Shot| {
        let (cx, cy) = (SIZE.0 / 2, SIZE.1 / 2);
        let mut m = [0.0f32; 3];
        for y in cy - 2..=cy + 2 {
            for x in cx - 2..=cx + 2 {
                let p = s.px(x, y);
                (0..3).for_each(|c| m[c] += p[c] / 25.0);
            }
        }
        assert_eq!(s.g.at(cx, cy).surf, GBufferSample::SURF_FLOOR, "R is on the floor");
        m
    };
    // The low block (casting) keeps R in shade, so the sunlit floor does not saturate R.
    let shot = |panel: &'static str, casts: bool, name: &str| {
        let cell = w.meta.spawn.cell;
        let placements = [
            MeshPlacement { mesh_id: "low_block", pose: Pose::new(cell, 0.425, 0.3, 0.0), ..Default::default() },
            MeshPlacement {
                mesh_id: panel,
                pose: Pose::new(cell, 0.8, 0.85, 0.0),
                casts_shadow: casts,
                ..Default::default()
            },
        ];
        centre(&render(&ctx, &reg, &w, &reg.build_gpu_frame(&w, &placements), RayQuality::High, cam, name))
    };
    let bright_off = shot("bright_panel", false, "r_bright_no_shadow");
    let black_off = shot("black_panel", false, "r_black_no_shadow");
    let bright_on = shot("bright_panel", true, "r_bright_casts_shadow");
    eprintln!(
        "R: bright panel without shadow {bright_off:?}, black panel {black_off:?}, bright panel casting {bright_on:?}"
    );
    let dg = bright_off[1] - black_off[1];
    assert!(
        dg > 25.0 && dg > 2.0 * (bright_off[0] - black_off[0]).abs() && dg > 2.0 * (bright_off[2] - black_off[2]).abs(),
        "R's reflection does not show the no-shadow green panel: {bright_off:?} with it, {black_off:?} with the panel black"
    );
    assert!(
        (0..3).all(|c| (bright_off[c] - bright_on[c]).abs() <= 3.0),
        "{bright_off:?} vs {bright_on:?} when the panel casts shadows"
    );
}

// ---------------------------------------------------------------------------------------------
// Timing: 20 alpha-cut card trees in a sunlit park, casting shadows or not.

const PARK_SIZE: (u32, u32) = (1920, 1080);
const WARM_UP: u32 = 10;
const TIMED: u32 = 60;

/// Open-sky park, 8 x 6 cells, sun from the south-west, ceiling high enough for the trees.
fn park() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "card trees"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.45, -0.35, 0.82]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "park"
x = 0.5
y = 3.5
[[rooms]]
id = "park"
width = 8
depth = 6
ceil_z = 4.0
floor_mat = "white_tile"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("park")
}

/// Leaf texture: green blobs on a fully transparent background (about half the texels cut out).
fn leaves() -> Vec<u8> {
    (0..256u32 * 256)
        .flat_map(|i| {
            let (x, y) = ((i % 256) as f32, (i / 256) as f32);
            let v = (x * 0.21).sin() * (y * 0.17).cos() + (x * 0.05 + y * 0.09).sin() * 0.6;
            [40, 120 + (v * 40.0).abs() as u8, 35, if v > 0.0 { 255 } else { 0 }]
        })
        .collect()
}

/// A tree: a 1.4-cell trunk and 16 vertical 0.7-cell leaf cards around a crown from 0.9 to 2.2
/// cells (alpha cut-out at 0.5), as in the card trees of issue 82's park.
fn card_tree() -> MeshAsset {
    let mut trunk = PartBuilder::new(0);
    trunk.add_box([-0.05, -0.05, 0.0], [0.05, 0.05, 1.4], [0.35, 0.25, 0.18, 1.0], 0.9, 0.0);
    let mut crown = PartBuilder::new(0);
    crown.set_texture(0);
    crown.set_alpha_cutoff(0.5);
    for k in 0..16 {
        let a = k as f32 * 2.399; // golden angle
        let r = 0.12 + 0.18 * ((k * 7 % 5) as f32 / 4.0);
        let (cx, cy, z0) = (r * a.cos(), r * a.sin(), 0.9 + 0.6 * ((k * 3 % 8) as f32 / 7.0));
        // The card spans 0.7 along (-sin a, cos a) and faces (cos a, sin a).
        let (tx, ty) = (-a.sin() * 0.35, a.cos() * 0.35);
        crown.add_quad_uv(
            [
                [cx - tx, cy - ty, z0],
                [cx + tx, cy + ty, z0],
                [cx + tx, cy + ty, z0 + 0.7],
                [cx - tx, cy - ty, z0 + 0.7],
            ],
            [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            [a.cos(), a.sin(), 0.0],
            [1.0; 4],
            0.92,
            0.0,
        );
    }
    mesh("card_tree", vec![trunk, crown], vec![leaves()])
}

/// 20 trees, 5 x 4, one per cell from x 2 to 6 and y 1 to 4, at varied spots and yaws.
fn trees(w: &World, casts_shadow: bool) -> Vec<MeshPlacement<'static>> {
    let spawn = w.meta.spawn.cell;
    // Cells of the park by (x, y): walk east and north through the open portals.
    let step = |c: CellId, edge: usize| w.cell(c).edges[edge].to;
    let mut out = Vec::new();
    let mut row = step(step(spawn, 3), 3); // the spawn is at y 3; go down to y 1
    for y in 0..4 {
        let mut c = step(row, 0); // x 1
        for x in 0..5 {
            c = step(c, 0);
            let k = (y * 5 + x) as f32;
            out.push(MeshPlacement {
                mesh_id: "card_tree",
                pose: Pose::new(c, 0.35 + 0.3 * ((k * 0.37).fract()), 0.35 + 0.3 * ((k * 0.61).fract()), k * 0.9),
                casts_shadow,
                ..Default::default()
            });
        }
        row = step(row, 1);
    }
    out
}

/// Milliseconds per frame of `TIMED` frames after `WARM_UP`, each submitted and waited for.
fn time_frames(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &World,
    camera: Camera,
    meshes: Option<&MeshGpuFrame>,
) -> Vec<f64> {
    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("issue82f-target"),
        size: wgpu::Extent3d { width: PARK_SIZE.0, height: PARK_SIZE.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut ms = Vec::new();
    for f in 0..WARM_UP + TIMED {
        let scene = FrameScene {
            world: Some(world),
            camera,
            meshes,
            sky: world.meta.sky,
            fog_density: 0.0,
            time_secs: f as f32 / 60.0,
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let t0 = Instant::now();
        let mut enc =
            ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("issue82f-enc") });
        r.render_frame(&ctx.device, &ctx.queue, &mut enc, &view, &scene);
        ctx.queue.submit([enc.finish()]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU frame");
        if f >= WARM_UP {
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    ms
}

fn summary(ms: &mut [f64]) -> String {
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    format!(
        "mean {:.2}, median {:.2}, min {:.2}, max {:.2} ms/frame over {} frames",
        mean,
        ms[ms.len() / 2],
        ms[0],
        ms[ms.len() - 1],
        ms.len()
    )
}

#[test]
#[ignore = "timing; run with --ignored --nocapture"]
fn card_trees_shadow_cost() {
    let Some(ctx) = gpu() else { return };
    let w = park();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(card_tree(), false).unwrap();
    let on = reg.build_gpu_frame(&w, &trees(&w, true));
    let off = reg.build_gpu_frame(&w, &trees(&w, false));
    assert!(on.limit_warnings().is_empty());
    assert_eq!(on.instances.len(), off.instances.len());
    // Low camera at the park's west end, looking east across the trees.
    let cam = Camera {
        cell: w.meta.spawn.cell,
        pos: [0.5, 0.5, 0.8],
        yaw: 0.0,
        pitch: 0.05,
        fov_y: 60f32.to_radians(),
        ..Camera::default()
    };
    for quality in [RayQuality::Low, RayQuality::High] {
        let cfg = RenderConfig { quality, output_size: PARK_SIZE, ..RenderConfig::default() };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w, &LightBake::flat(w.len(), 0.35)));
        r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
        // Interleaved twice, so drift on a busy machine hits both sides.
        let (mut t_on, mut t_off, mut t_none) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..2 {
            t_on.extend(time_frames(&ctx, &mut r, &w, cam, Some(&on)));
            t_off.extend(time_frames(&ctx, &mut r, &w, cam, Some(&off)));
            t_none.extend(time_frames(&ctx, &mut r, &w, cam, None));
        }
        eprintln!(
            "issue 82 card trees ({}x{}, {:?}, {} on {} [{}]): 20 trees, {} instances, {} triangles",
            PARK_SIZE.0,
            PARK_SIZE.1,
            quality,
            r.active_upscaler().as_str(),
            ctx.report.name,
            ctx.report.backend,
            on.instances.len(),
            on.tri_count()
        );
        eprintln!("  casts_shadow true : {}", summary(&mut t_on));
        eprintln!("  casts_shadow false: {}", summary(&mut t_off));
        eprintln!("  no trees          : {}", summary(&mut t_none));
        if let Some(dir) = std::env::var_os("MANIFOLD_82F_OUT") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, f) in [("on", &on), ("off", &off)] {
                let scene = FrameScene {
                    world: Some(&w),
                    camera: cam,
                    meshes: Some(f),
                    sky: w.meta.sky,
                    fog_density: 0.0,
                    reset_history: true,
                    ..FrameScene::default()
                };
                let (rgba, iw, ih) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                let img = manifold_assets::AtlasImage { width: iw, height: ih, rgba };
                std::fs::write(dir.join(format!("park_{quality:?}_{name}.png")), img.encode_png().unwrap()).unwrap();
            }
        }
    }
}
