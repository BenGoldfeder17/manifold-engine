//! Large (`1024x1024`) mesh texture layers on the GPU: a picture imported with
//! `texture_size = 1024` shows detail that the `256x256` path loses, a device limited to the
//! 256-layer baseline stores large layers at 256 with a warning (textured, never missing), and a
//! single large textured triangle shows far more than the 64 texels per edge the old 6-bit
//! G-buffer barycentrics allowed. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_LARGE_TEX_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_LARGE_BIT, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    export_glb, load_gltf_bytes_with_options, starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, create_headless_context_with_texture_layers,
};

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "large textures"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 7.5
[[rooms]]
id = "hall"
width = 13
depth = 15
ceil_z = 3.0
floor_mat = "white_tile"
light_every = 2
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell at room coordinates (x, 7): east of the spawn cell (0, 7).
fn cell_east(world: &World, x: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

fn placement(world: &World, id: &'static str, x: f32) -> MeshPlacement<'static> {
    let cx = x.floor() as u32;
    MeshPlacement {
        mesh_id: id,
        pose: Pose::new(cell_east(world, cx), x - cx as f32, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        anim_time: 0.0,
        highlighted: false,
        ..Default::default()
    }
}

fn frame_scene<'a>(world: &'a World, frame: &'a MeshGpuFrame, camera: Camera) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

struct Shot {
    rgba: Vec<u8>,
    w: u32,
    large_warning: Option<String>,
    large_size: u32,
}

impl Shot {
    fn luma(&self, x: u32, y: u32) -> f32 {
        let i = ((y * self.w + x) * 4) as usize;
        (self.rgba[i] as f32 + self.rgba[i + 1] as f32 + self.rgba[i + 2] as f32) / 3.0
    }

    fn px(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * self.w + x) * 4) as usize;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]]
    }

    fn save(&self, name: &str) {
        let Some(dir) = std::env::var_os("MANIFOLD_LARGE_TEX_OUT") else { return };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let h = self.rgba.len() as u32 / 4 / self.w;
        let img = manifold_assets::AtlasImage { width: self.w, height: h, rgba: self.rgba.clone() };
        std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
    }
}

/// Albedo view at native resolution of `id` placed at room x = `mesh_x`, seen from `cam_x`
/// (camera height `cam_z`, looking +X along the row y = 7.5).
#[allow(clippy::too_many_arguments)]
fn render(
    ctx: &GpuContext,
    reg: &AssetRegistry,
    world: &World,
    id: &'static str,
    mesh_x: f32,
    cam_x: f32,
    cam_z: f32,
    size: (u32, u32),
) -> Shot {
    let frame = reg.build_gpu_frame(world, &[placement(world, id, mesh_x)]);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let large_warning = r.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures);
    let cx = cam_x.floor() as u32;
    let camera = Camera {
        cell: cell_east(world, cx),
        pos: [cam_x - cx as f32, 0.5, cam_z],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, &frame, camera)).0;
    Shot { rgba, w: size.0, large_warning, large_size: r.large_mesh_texture_size() }
}

/// `1024x1024` picture of one-texel vertical black / white stripes: a 256 layer can only hold
/// its average (mid-grey).
fn stripes_1024() -> Vec<u8> {
    (0..1024 * 1024)
        .flat_map(|i| {
            let v = if i % 2 == 0 { 0 } else { 255 };
            [v, v, v, 255]
        })
        .collect()
}

/// A 1.6-cell square poster facing -X with `stripes_1024`, imported through a real `.glb` with
/// `texture_size` 1024 (`large`) or the default 256.
fn poster(id: &str, large: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let opts = MeshImportOptions::target_height(1.6).with_texture_size(1024);
    let authored = MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        opts,
    )
    .with_large_textures(vec![stripes_1024()]);
    let import = if large { opts } else { MeshImportOptions::target_height(1.6) };
    load_gltf_bytes_with_options(id, &export_glb(&authored), &import).expect("poster round trip")
}

/// Dark / light flips along the rows through the image centre (the most of 20 rows), and the
/// mean and standard deviation of the central 40x40 pixels.
fn stripe_stats(s: &Shot, h: u32) -> (usize, f32, f32) {
    let w = s.w;
    let flips = (h / 2 - 10..h / 2 + 10)
        .map(|y| {
            let row: Vec<f32> = (0..w).map(|x| s.luma(x, y)).collect();
            let m = row.iter().sum::<f32>() / w as f32;
            row.windows(2).filter(|p| (p[0] < m) != (p[1] < m)).count()
        })
        .max()
        .unwrap();
    let mid: Vec<f32> =
        (h / 2 - 20..h / 2 + 20).flat_map(|y| (w / 2 - 20..w / 2 + 20).map(move |x| s.luma(x, y))).collect();
    let mean = mid.iter().sum::<f32>() / mid.len() as f32;
    let sd = (mid.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / mid.len() as f32).sqrt();
    (flips, mean, sd)
}

#[test]
fn a_1024_picture_keeps_detail_the_256_path_loses_and_a_baseline_device_degrades_cleanly() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(poster("poster_large", true), false).unwrap();
    reg.add_mesh(poster("poster_small", false), false).unwrap();
    assert_eq!(reg.large_mesh_textures.len(), 1);
    let (size, sh) = ((640, 360), 360u32);

    // 0.12 cells from the poster about 130 of its 1024 texel columns fill the 640-pixel row.
    let large = render(&ctx, &reg, &w, "poster_large", 2.5, 2.38, 0.8, size);
    large.save("poster_large.png");
    assert_eq!(large.large_size, 1024);
    assert!(large.large_warning.is_none(), "{:?}", large.large_warning);
    let (flips, mean, sd) = stripe_stats(&large, sh);
    eprintln!("large: {flips} flips, mean {mean:.1}, sd {sd:.1}");
    assert!(flips > 80 && sd > 40.0, "1024 layer does not resolve its stripes: {flips} flips, sd {sd:.1}");

    let small = render(&ctx, &reg, &w, "poster_small", 2.5, 2.38, 0.8, size);
    small.save("poster_small.png");
    let (flips, mean, sd) = stripe_stats(&small, sh);
    eprintln!("256: {flips} flips, mean {mean:.1}, sd {sd:.1}");
    assert!(
        sd < 15.0 && (mean - 188.0).abs() < 25.0,
        "256 layer should hold only the average grey: mean {mean:.1}, sd {sd:.1}"
    );

    // A device limited to the 256-layer baseline keeps large layers at 256x256: still textured
    // (the average grey, not white or missing), with a warning.
    let baseline = create_headless_context_with_texture_layers(BackendPreference::Auto, 256).unwrap();
    let shot = render(&baseline, &reg, &w, "poster_large", 2.5, 2.38, 0.8, size);
    shot.save("poster_large_baseline.png");
    assert_eq!(shot.large_size, 256);
    let warning = shot.large_warning.clone().expect("a warning when large layers are reduced");
    assert!(warning.contains("256"), "{warning}");
    let (flips, mean, sd) = stripe_stats(&shot, sh);
    eprintln!("baseline: {flips} flips, mean {mean:.1}, sd {sd:.1}");
    assert!(sd < 15.0 && (mean - 188.0).abs() < 25.0, "baseline large layer: mean {mean:.1}, sd {sd:.1}");
}

#[test]
fn one_large_triangle_shows_far_more_than_64_texels_along_an_edge() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    // 256-texel ramp along u: red rises as green falls (R = x, G = 255 - x). The albedo's micro
    // grain scales both channels alike, so the texel position x = 255 R / (R + G) survives it.
    let ramp: Vec<u8> = (0..256 * 256)
        .flat_map(|i| {
            let x = (i % 256) as u8;
            [x, 255 - x, 0, 255]
        })
        .collect();
    // One triangle in the plane x = 0 facing -X: a 4.5-cell bottom edge (u 0 -> 1, left to right
    // as seen from -X) and a 2-cell height, authored in cells.
    let mut part = PartBuilder::new(0);
    part.set_texture(0);
    part.add_tri_uv(
        [[0.0, 2.25, 0.0], [0.0, -2.25, 0.0], [0.0, 2.25, 2.0]],
        [[0.0, 0.5], [1.0, 0.5], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let tri = MeshAsset::finish_full_with_options(
        "big_tri",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part.finish()],
        vec![],
        vec![ramp],
        MeshImportOptions::scale(1.0),
    );
    assert_eq!(tri.rest_bvh.tris.len(), 1);
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(tri, false).unwrap();
    let w = world();

    // 3.5 cells away the bottom edge spans about 250 of the 320 pixels.
    let (ww, hh) = (320u32, 180u32);
    let shot = render(&ctx, &reg, &w, "big_tri", 6.5, 3.0, 0.6, (ww, hh));
    shot.save("big_triangle.png");
    let on_tri = |p: [u8; 3]| p[2] < 20 && p[0] as u32 + p[1] as u32 > 150;
    // The row with the most triangle pixels is just above the bottom edge.
    let (row, count) =
        (hh / 2..hh).map(|y| (y, (0..ww).filter(|&x| on_tri(shot.px(x, y))).count())).max_by_key(|&(_, n)| n).unwrap();
    // Texel positions along that row, away from the clamped ends of the ramp.
    let xs: Vec<f32> = (0..ww)
        .map(|x| shot.px(x, row))
        .filter(|&p| on_tri(p) && (12..240).contains(&p[0]) && (12..240).contains(&p[1]))
        .map(|p| 255.0 * p[0] as f32 / (p[0] as f32 + p[1] as f32))
        .collect();
    let increasing = xs.windows(2).filter(|p| p[1] >= p[0] - 0.75).count();
    let mut distinct: Vec<i32> = xs.iter().map(|x| x.round() as i32).collect();
    distinct.dedup();
    eprintln!(
        "row {row}: {count} triangle pixels, {} usable, {} distinct texel positions, {increasing} non-decreasing steps",
        xs.len(),
        distinct.len()
    );
    assert!(xs.len() > 150, "the triangle covers only {} usable pixels of row {row}", xs.len());
    assert!(
        distinct.len() > 150,
        "only {} distinct texel positions along the edge (6-bit barycentrics gave at most 64)",
        distinct.len()
    );
    assert!(increasing * 20 >= (xs.len() - 1) * 19, "the ramp is not monotonic along the edge");
}

/// Open-sky yard lit by a low sun from -X (for cutout shadows).
fn sunny_world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "large cutouts"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.5, 0.35, 0.79]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "yard"
x = 0.5
y = 7.5
[[rooms]]
id = "yard"
width = 6
depth = 15
floor_mat = "white_tile"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("sunny world")
}

/// A 0.8-cell card facing -X whose large layer is magenta, its left half fully transparent;
/// `cutoff` 0 makes it opaque.
fn large_card(id: &str, cutoff: f32) -> MeshAsset {
    let tex: Vec<u8> = (0..1024 * 1024).flat_map(|i| [230, 40, 200, if i % 1024 < 512 { 0 } else { 255 }]).collect();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.set_alpha_cutoff(cutoff);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(0.8).with_texture_size(1024),
    )
    .with_large_textures(vec![tex])
}

#[test]
fn large_layer_cutouts_hold_in_the_gbuffer_and_in_shadows() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = sunny_world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(large_card("cut_card", 0.5), false).unwrap();
    reg.add_mesh(large_card("solid_card", 0.0), false).unwrap();
    let size = (320, 180);
    let shot = |id: &'static str, cam: Camera, debug: DebugView| -> Vec<u8> {
        let placements: Vec<MeshPlacement> = if id.is_empty() { vec![] } else { vec![placement(&w, id, 3.5)] };
        let frame = reg.build_gpu_frame(&w, &placements);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: size,
            debug_view: debug,
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w, &LightBake::flat(w.len(), 0.35)));
        r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
        assert!(r.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures).is_none());
        let scene = FrameScene { sky: w.meta.sky, ..frame_scene(&w, &frame, cam) };
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
    };
    let cam_at = |x: f32, z: f32, pitch: f32, yaw: f32| {
        let cx = x.floor() as u32;
        Camera {
            cell: cell_east(&w, cx),
            pos: [x - cx as f32, 0.5, z],
            yaw,
            pitch,
            fov_y: 50f32.to_radians(),
            ..Camera::default()
        }
    };
    let px = |img: &[u8], x: u32, y: u32| {
        let i = ((y * size.0 + x) * 4) as usize;
        [img[i], img[i + 1], img[i + 2]]
    };
    let is_card = |p: [u8; 3]| p[0].abs_diff(230) < 25 && p[1].abs_diff(40) < 25 && p[2].abs_diff(200) < 25;

    // G-buffer: the transparent half is not hit, the opaque half is.
    let img = shot("cut_card", cam_at(2.75, 0.4, 0.0, 0.0), DebugView::Albedo);
    Shot { rgba: img.clone(), w: size.0, large_warning: None, large_size: 1024 }.save("large_cutout_albedo.png");
    let (cx, cy) = (size.0 / 2, size.1 / 2);
    assert!(is_card(px(&img, cx + 25, cy)), "opaque half {:?}", px(&img, cx + 25, cy));
    assert!(!is_card(px(&img, cx - 25, cy)), "transparent half was hit: {:?}", px(&img, cx - 25, cy));

    // Lighting pass: the cut-out card casts about half the shadow of the solid one.
    let top = cam_at(4.6, 1.2, -0.75, std::f32::consts::PI);
    let bare = shot("", top, DebugView::None);
    let darkened = |id: &'static str| {
        let lit = shot(id, top, DebugView::None);
        Shot { rgba: lit.clone(), w: size.0, large_warning: None, large_size: 1024 }.save(&format!("{id}_shadow.png"));
        (size.0 * (size.1 * 3 / 5)..size.0 * size.1)
            .filter(|&i| {
                let (a, b) = (px(&lit, i % size.0, i / size.0), px(&bare, i % size.0, i / size.0));
                (a[0] as i32 + a[1] as i32 + a[2] as i32) + 60 < (b[0] as i32 + b[1] as i32 + b[2] as i32)
            })
            .count()
    };
    let (cut, solid) = (darkened("cut_card"), darkened("solid_card"));
    eprintln!("shadow pixels: cut {cut}, solid {solid}");
    assert!(solid > 500, "the solid card casts no visible shadow ({solid} px)");
    assert!(cut * 10 < solid * 8 && cut * 10 > solid * 2, "cut-out card darkens {cut} px vs solid {solid}");
}

#[test]
fn large_layers_added_at_runtime_are_appended() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(poster("poster_large", true), false).unwrap();
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (320, 180),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w, &LightBake::flat(w.len(), 0.35)));
    assert_eq!(r.large_mesh_texture_layers(), (0, 0));
    assert!(r.append_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures).is_none());
    assert_eq!(r.large_mesh_texture_layers(), (1, 1));

    // A second mesh brings a flat orange large layer: the array grows and keeps the first.
    let orange: Vec<u8> = (0..1024 * 1024).flat_map(|_| [240, 140, 20, 255]).collect();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.add_quad(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let sign = MeshAsset::finish_full_with_options(
        "orange_sign",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    )
    .with_large_textures(vec![orange]);
    reg.add_mesh(sign, false).unwrap();
    assert!(r.append_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures).is_none());
    let (uploaded, capacity) = r.large_mesh_texture_layers();
    assert_eq!(uploaded, 2);
    assert!(capacity >= 2);

    let frame = reg.build_gpu_frame(&w, &[placement(&w, "orange_sign", 2.5)]);
    let cx = 1u32;
    let camera =
        Camera { cell: cell_east(&w, cx), pos: [0.9, 0.5, 0.5], fov_y: 50f32.to_radians(), ..Camera::default() };
    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(&w, &frame, camera)).0;
    let i = ((90 * 320 + 160) * 4) as usize;
    let p = [img[i], img[i + 1], img[i + 2]];
    assert!(p[0].abs_diff(240) < 20 && p[1].abs_diff(140) < 20 && p[2].abs_diff(20) < 20, "appended layer shows {p:?}");
}
