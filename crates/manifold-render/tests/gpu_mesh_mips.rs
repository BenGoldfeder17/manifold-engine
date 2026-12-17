//! Mesh textures are mipmapped: a far-away quad with a one-texel black/white checker renders as
//! an even mid-grey instead of an aliased pattern, while the same quad up close still resolves
//! single texels. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_MIPS_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

const W: u32 = 320;
const H: u32 = 180;

/// 256x256 checker of single black and white texels.
fn checker() -> Vec<u8> {
    let mut t = Vec::with_capacity(256 * 256 * 4);
    for y in 0..256 {
        for x in 0..256 {
            let v = if (x + y) % 2 == 0 { 0 } else { 255 };
            t.extend_from_slice(&[v, v, v, 255]);
        }
    }
    t
}

/// Upright square quad in the plane x = 0 facing -X, UVs 0..1, scaled to 1.2 cells.
fn checker_quad() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        "checker_quad",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![checker()],
        1.2,
    )
}

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "mips"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 2.5
[[rooms]]
id = "hall"
width = 7
depth = 5
ceil_z = 2.0
floor_mat = "white_tile"
light_every = 1
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell at room coordinates (x, 2): east of the spawn cell (0, 2).
fn cell_east(world: &World, x: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

fn placement(world: &World, x: f32) -> MeshPlacement<'static> {
    let cx = x.floor() as u32;
    MeshPlacement {
        mesh_id: "checker_quad",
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

/// Albedo view of the quad at room x = 6.5 seen from `cam_x` (all on the row y = 2.5).
fn render(ctx: &GpuContext, reg: &AssetRegistry, world: &World, cam_x: f32) -> Vec<u8> {
    let frame = reg.build_gpu_frame(world, &[placement(world, 6.5)]);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let cx = cam_x.floor() as u32;
    let camera = Camera {
        cell: cell_east(world, cx),
        pos: [cam_x - cx as f32, 0.5, 0.6],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, &frame, camera)).0
}

fn luma(img: &[u8], x: u32, y: u32) -> f32 {
    let i = ((y * W + x) * 4) as usize;
    (img[i] as f32 + img[i + 1] as f32 + img[i + 2] as f32) / 3.0
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_MIPS_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

#[test]
fn a_far_checker_turns_grey_and_a_near_one_keeps_its_texels() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(checker_quad(), false).unwrap();

    // Far: the 1.2-cell quad 6 cells away covers about 40 pixels for 256 texels. The middle
    // 16x16 pixels must be an even grey close to linear 0.5 (sRGB 188 in the albedo view).
    let far = render(&ctx, &reg, &w, 0.5);
    save("checker_far.png", &far);
    let patch: Vec<f32> = (H / 2 - 8..H / 2 + 8)
        .flat_map(|y| (W / 2 - 8..W / 2 + 8).map(move |x| (x, y)))
        .map(|(x, y)| luma(&far, x, y))
        .collect();
    let mean = patch.iter().sum::<f32>() / patch.len() as f32;
    let sd = (patch.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / patch.len() as f32).sqrt();
    assert!(sd < 20.0, "far checker is not even: mean {mean:.1}, sd {sd:.1}");
    assert!((mean - 188.0).abs() < 25.0, "far checker is not mid-grey: mean {mean:.1}, sd {sd:.1}");

    // Near: 0.25 cells away about 90 texels span the 320-pixel row, so the (bilinearly
    // magnified) checker is still there: rows through texel centres alternate dark / light at
    // nearly every texel, and the middle of the image keeps a strong contrast.
    let near = render(&ctx, &reg, &w, 6.25);
    save("checker_near.png", &near);
    let flips = (H / 2 - 10..H / 2 + 10)
        .map(|y| {
            let row: Vec<f32> = (0..W).map(|x| luma(&near, x, y)).collect();
            let m = row.iter().sum::<f32>() / W as f32;
            row.windows(2).filter(|p| (p[0] < m) != (p[1] < m)).count()
        })
        .max()
        .unwrap();
    let mid: Vec<f32> = (H / 2 - 30..H / 2 + 30)
        .flat_map(|y| (W / 2 - 30..W / 2 + 30).map(move |x| (x, y)))
        .map(|(x, y)| luma(&near, x, y))
        .collect();
    let m = mid.iter().sum::<f32>() / mid.len() as f32;
    let near_sd = (mid.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / mid.len() as f32).sqrt();
    let (lo, hi) = mid.iter().fold((255f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    eprintln!("near: {flips} flips, sd {near_sd:.1}, range {lo:.0}..{hi:.0}; far: mean {mean:.1}, sd {sd:.1}");
    assert!(flips > 70, "near checker resolves only {flips} texel edges along a row");
    assert!(near_sd > 25.0 && hi - lo > 100.0, "near checker is washed out: sd {near_sd:.1}, range {lo:.0}..{hi:.0}");
}
