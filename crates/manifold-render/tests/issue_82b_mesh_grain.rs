//! The procedural micro-grain of the lighting pass (issue #82): untextured mesh triangles get it,
//! textured ones do not. Two quads of the same sRGB colour stand side by side in front of the
//! camera, one with a single-colour texture of that colour, one untextured with the colour as its
//! factor; the albedo view (the lighting pass's albedo, after the grain) must be flat on the
//! first and vary on the second. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_82B_OUT=<dir>` to also write the rendered PNG.

use manifold_assets::gltf_mesh::MESH_TEX_BYTES;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder, starter::MeshPlacement};
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 320;
const H: u32 = 180;
/// The base colour of both quads, sRGB.
const COLOUR: [u8; 3] = [150, 170, 120];
/// Side of the square patch measured inside each quad, in pixels.
const PATCH: u32 = 40;
/// Quad size in cells (0.3 cells = 60 cm), its distance from the camera and its sideways offset.
const QUAD: f32 = 0.3;
const DIST: f32 = 0.55;
const SIDE: f32 = 0.18;
const FOV_Y_DEG: f32 = 50.0;
const Z_OFFSET: f32 = 0.2;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// Upright unit quad facing -X (toward a camera looking +X), scaled to `QUAD` cells.
fn quad(id: &str, textured: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    let colour = if textured {
        // White factor: the texture alone gives the colour.
        pb.set_texture(0);
        [1.0; 4]
    } else {
        [
            COLOUR[0] as f32 / 255.0,
            COLOUR[1] as f32 / 255.0,
            COLOUR[2] as f32 / 255.0,
            1.0,
        ]
    };
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        colour,
        0.6,
        0.0,
    );
    let textures = if textured {
        let mut t = Vec::with_capacity(MESH_TEX_BYTES);
        for _ in 0..MESH_TEX_BYTES / 4 {
            t.extend_from_slice(&[COLOUR[0], COLOUR[1], COLOUR[2], 255]);
        }
        vec![t]
    } else {
        vec![]
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        textures,
        QUAD,
    )
}

/// Rendered albedo view and the two patches' top-left corners (textured, untextured).
struct Shot {
    rgba: Vec<u8>,
    textured_at: (u32, u32),
    untextured_at: (u32, u32),
}

/// One closed cell; the textured quad stands left of the view axis, the untextured one right.
fn render(ctx: &GpuContext) -> Shot {
    let mut b = manifold_core::WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cell = room.at(0, 0);
    let world: World = b.finish(LevelMeta::default());

    // The starter registry is only the container: its layers come first, ours is appended.
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(quad("grain_textured", true), false).unwrap();
    reg.add_mesh(quad("grain_flat", false), false).unwrap();
    let max_layers = ctx.device.limits().max_texture_array_layers as usize;
    assert!(
        reg.mesh_textures.len() <= max_layers,
        "{} mesh texture layers exceed the device's {max_layers}: the test texture would be dropped",
        reg.mesh_textures.len()
    );

    let cam_x = 0.6 - DIST;
    let place = |id: &'static str, y: f32| MeshPlacement {
        mesh_id: id,
        pose: Pose::new(cell, 0.6, y, 0.0),
        z_offset: Z_OFFSET,
        scale: 1.0,
        ..Default::default()
    };
    let placements = [place("grain_textured", 0.5 + SIDE), place("grain_flat", 0.5 - SIDE)];
    let frame = reg.build_gpu_frame(&world, &placements);

    let cfg = RenderConfig {
        debug_view: DebugView::Albedo,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let camera = Camera {
        cell,
        pos: [cam_x, 0.5, Z_OFFSET + QUAD * 0.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: FOV_Y_DEG.to_radians(),
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    save("issue_82b_mesh_grain_albedo.png", &rgba);

    // Quad centres in pixels: +Y is to the left of a camera looking +X.
    let px_per_tan = (H as f32 * 0.5) / (FOV_Y_DEG.to_radians() * 0.5).tan();
    let dx = ((SIDE / DIST) * px_per_tan).round() as u32;
    let corner = |cx: u32| (cx - PATCH / 2, H / 2 - PATCH / 2);
    Shot { rgba, textured_at: corner(W / 2 - dx), untextured_at: corner(W / 2 + dx) }
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_82B_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

/// Per channel: (min, max, mean, standard deviation) over the `PATCH` x `PATCH` square at `at`.
fn patch_stats(img: &[u8], at: (u32, u32)) -> [(u8, u8, f32, f32); 3] {
    let mut out = [(0u8, 0u8, 0.0f32, 0.0f32); 3];
    for (c, o) in out.iter_mut().enumerate() {
        let vals: Vec<u8> = (at.1..at.1 + PATCH)
            .flat_map(|y| (at.0..at.0 + PATCH).map(move |x| (x, y)))
            .map(|(x, y)| img[((y * W + x) * 4) as usize + c])
            .collect();
        let n = vals.len() as f32;
        let mean = vals.iter().map(|&v| v as f32).sum::<f32>() / n;
        let var = vals.iter().map(|&v| (v as f32 - mean).powi(2)).sum::<f32>() / n;
        *o = (*vals.iter().min().unwrap(), *vals.iter().max().unwrap(), mean, var.sqrt());
    }
    out
}

/// The patch shows the quad: its mean colour is the base colour.
fn assert_on_quad(stats: &[(u8, u8, f32, f32); 3], what: &str) {
    for c in 0..3 {
        assert!(
            (stats[c].2 - COLOUR[c] as f32).abs() <= 4.0,
            "{what} patch mean {:?} is not the quad colour {COLOUR:?}",
            stats.map(|s| s.2)
        );
    }
}

#[test]
fn textured_mesh_has_no_grain() {
    let Some(ctx) = gpu() else { return };
    let shot = render(&ctx);
    let stats = patch_stats(&shot.rgba, shot.textured_at);
    eprintln!("textured patch (min, max, mean, sd) per channel: {stats:?}");
    // A dropped texture layer would draw the white factor instead of the texture's colour.
    assert_on_quad(&stats, "textured");
    for (c, s) in stats.iter().enumerate() {
        assert!(s.1 - s.0 <= 1, "textured quad channel {c} spreads {}..{}: the micro-grain is back", s.0, s.1);
    }
}

#[test]
fn untextured_mesh_keeps_its_grain() {
    let Some(ctx) = gpu() else { return };
    let shot = render(&ctx);
    let stats = patch_stats(&shot.rgba, shot.untextured_at);
    eprintln!("untextured patch (min, max, mean, sd) per channel: {stats:?}");
    assert_on_quad(&stats, "untextured");
    // Measured at 1.9 levels (the green channel) with the grain on; half of that is the bar.
    let sd = stats.iter().map(|s| s.3).fold(0.0f32, f32::max);
    assert!(sd > 0.9, "untextured quad has lost its micro-grain (largest channel sd {sd:.2}): {stats:?}");
}
