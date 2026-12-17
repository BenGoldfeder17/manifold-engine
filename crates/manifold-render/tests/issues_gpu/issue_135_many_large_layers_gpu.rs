//! Issue #135 on the GPU: with the default capacity (256 layers) a `1024x1024` layer past the old
//! 64-layer cap is uploaded and sampled at its native detail. Skips when no hardware GPU is
//! available; on a device that only has the 256-texel fallback for large layers it prints a
//! `skipping` line, and a second test checks that fallback on a device capped at 256 layers.

use manifold_assets::{
    AssetRegistry, CoordSpace, LARGE_MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MeshAsset, MeshImportOptions, MeshNode,
    PartBuilder, is_large_layer, starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, create_headless_context_with_texture_layers,
};

/// Layers added before the poster: its picture lands on layer 70, past the old cap of 64.
const FILLERS: usize = 70;

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "many large layers"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 2.5
[[rooms]]
id = "hall"
width = 5
depth = 5
ceil_z = 3.0
floor_mat = "white_tile"
light_every = 2
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

fn cell_east(world: &World, x: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

/// One-texel vertical black / white stripes: a `256x256` layer can only hold their average.
fn stripes_1024() -> Vec<u8> {
    (0..1024 * 1024)
        .flat_map(|i| {
            let v = if i % 2 == 0 { 0 } else { 255 };
            [v, v, v, 255]
        })
        .collect()
}

/// A 1.6-cell square poster facing -X whose only texture is large layer 0 of the mesh.
fn poster() -> MeshAsset {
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
    MeshAsset::finish_full_with_options(
        "poster",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.6).with_texture_size(1024),
    )
    .with_large_textures(vec![stripes_1024()])
}

/// What one render of the poster showed.
struct PosterShot {
    /// Side the renderer stores large layers at.
    stored_size: u32,
    warning: Option<String>,
    /// Most black/white changes along a pixel row of the poster.
    flips: usize,
    /// Standard deviation of the luminance at the poster's centre.
    sd: f32,
}

/// Fill `FILLERS` flat large layers, add the striped poster after them (layer `FILLERS`, past the
/// old 64-layer cap), render it face on and measure how well its one-texel stripes resolve.
fn render_poster(ctx: &GpuContext) -> PosterShot {
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    for k in 0..FILLERS {
        // Flat red: if the poster sampled a filler layer it would show no stripes.
        let rgba: Vec<u8> = [255, k as u8, 0, 255].repeat(LARGE_MESH_TEX_BYTES / 4);
        assert!(is_large_layer(reg.add_large_texture_layer(rgba).unwrap()), "filler {k} was demoted");
    }
    reg.add_mesh(poster(), false).unwrap();
    assert_eq!(reg.large_mesh_textures.len(), FILLERS + 1);
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);

    let (sw, sh) = (640u32, 360u32);
    let placements =
        [MeshPlacement { mesh_id: "poster", pose: Pose::new(cell_east(&w, 2), 0.5, 0.5, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&w, &placements);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (sw, sh),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w, &LightBake::flat(w.len(), 0.35)));
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    let warning = r.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures);
    // 0.12 cells from the poster about 130 of its 1024 texel columns fill the 640-pixel row.
    let camera = Camera {
        cell: cell_east(&w, 2),
        pos: [0.38, 0.5, 0.8],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&w),
        camera,
        meshes: Some(&frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    let luma = |x: u32, y: u32| {
        let i = ((y * sw + x) * 4) as usize;
        (rgba[i] as f32 + rgba[i + 1] as f32 + rgba[i + 2] as f32) / 3.0
    };
    let flips = (sh / 2 - 10..sh / 2 + 10)
        .map(|y| {
            let row: Vec<f32> = (0..sw).map(|x| luma(x, y)).collect();
            let m = row.iter().sum::<f32>() / sw as f32;
            row.windows(2).filter(|p| (p[0] < m) != (p[1] < m)).count()
        })
        .max()
        .unwrap();
    let mid: Vec<f32> = (sh / 2 - 20..sh / 2 + 20)
        .flat_map(|y| (sw / 2 - 20..sw / 2 + 20).map(move |x| (x, y)))
        .map(|(x, y)| luma(x, y))
        .collect();
    let mean = mid.iter().sum::<f32>() / mid.len() as f32;
    let sd = (mid.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / mid.len() as f32).sqrt();
    eprintln!("layer {FILLERS}: {flips} flips, mean {mean:.1}, sd {sd:.1}");
    PosterShot { stored_size: r.large_mesh_texture_size(), warning, flips, sd }
}

#[test]
fn a_large_layer_past_the_old_64_cap_keeps_its_1024_detail() {
    let _gpu = crate::gpu_lock();
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let shot = render_poster(&ctx);
    if shot.stored_size != 1024 {
        // The detail check below cannot run here; the 256-layer test covers this device class.
        manifold_render::test_support::skip_unsupported(
            "a_large_layer_past_the_old_64_cap_keeps_its_1024_detail",
            &format!("this device stores large layers at {} texels, not 1024", shot.stored_size),
        );
        return;
    }
    assert!(shot.warning.is_none(), "{:?}", shot.warning);
    assert!(
        shot.flips > 80 && shot.sd > 40.0,
        "layer {FILLERS} does not resolve its stripes: {} flips, sd {:.1}",
        shot.flips,
        shot.sd
    );
}

/// The same scene on a device limited to the 256-layer baseline: large layers are stored at the
/// standard 256 texels, the upload and render still work, and a one-texel stripe pattern shows
/// only its average, which is what the fallback promises.
#[test]
fn a_256_layer_device_stores_large_layers_at_256_texels() {
    let _gpu = crate::gpu_lock();
    let ctx = match create_headless_context_with_texture_layers(
        BackendPreference::Auto,
        manifold_assets::BASELINE_TEXTURE_LAYERS as u32,
    ) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("a_256_layer_device_stores_large_layers_at_256_texels", &e);
            return;
        }
    };
    assert_eq!(ctx.device.limits().max_texture_array_layers, manifold_assets::BASELINE_TEXTURE_LAYERS as u32);
    let shot = render_poster(&ctx);
    assert_eq!(shot.stored_size, manifold_assets::MESH_TEX_SIZE, "large layers must fall back to the 256-texel size");
    assert!(
        shot.flips < 80,
        "a 256-texel layer cannot hold one-texel stripes, yet the poster shows {} flips",
        shot.flips
    );
}
