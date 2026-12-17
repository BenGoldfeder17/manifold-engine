//! Issue 69: a frame with more mesh triangles than one storage binding of the device holds used to
//! abort inside wgpu (`create_bind_group`: binding range exceeds `max_storage_buffer_binding_size`).
//! Now the renderer drops the last instances with a warning, and the device asks the adapter for
//! its full storage limits. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_ISSUE69_OUT=<dir>` to also write the big frame's image.

use bytemuck::Zeroable;
use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::{BuiltBvh, GpuMeshTri, MeshGpuFrame, NO_MESH_TEX, append_bvh_to_frame, build_bvh};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::World;
use manifold_render::{
    BackendPreference, DebugView, FrameScene, RayQuality, RenderConfig, Renderer, UpscaleMode, create_headless_context,
    create_headless_context_with_storage_limit, required_limits,
};

const W: u32 = 160;
const H: u32 = 90;
/// wgpu's default `max_storage_buffer_binding_size`.
const DEFAULT_BINDING: u64 = 128 << 20;
/// Bytes of one `GpuMeshTri`.
const TRI_BYTES: u64 = 96;

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "big frame"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 0.5
[[rooms]]
id = "hall"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// A 0.5 x 0.5 panel standing in the local x-z plane, made of `side * side` tiny triangles.
fn panel(side: usize) -> BuiltBvh {
    let d = 0.5 / side as f32;
    let mut tris = Vec::with_capacity(side * side);
    for iz in 0..side {
        for ix in 0..side {
            tris.push(GpuMeshTri {
                v0: [-0.25 + ix as f32 * d, 0.0, 0.2 + iz as f32 * d],
                tex_layer: NO_MESH_TEX,
                e1: [d, 0.0, 0.0],
                rgba: 0xFF30_80E0,
                e2: [0.0, 0.0, d],
                ..GpuMeshTri::zeroed()
            });
        }
    }
    build_bvh(&tris)
}

/// `copies` instances in the spawn cell, each with its own copy of `bvh` appended to the frame (so
/// the triangle count grows with every instance), placed left to right.
fn frame(world: &World, bvh: &BuiltBvh, copies: usize) -> MeshGpuFrame {
    let mut f = MeshGpuFrame::new();
    for k in 0..copies {
        let first_tri = f.tris.len() as u32;
        let (root, count) = append_bvh_to_frame(&mut f, bvh);
        let x = 0.15 + 0.1 * k as f32;
        f.instances.push(make_gpu_mesh_inst(
            world.meta.spawn.cell,
            [x, 0.9, 0.0],
            0.0,
            0.3,
            false,
            root,
            count,
            first_tri,
            bvh.aabb_min,
            bvh.aabb_max,
            k as u16,
            0,
        ));
    }
    f
}

fn scene<'a>(world: &'a World, meshes: &'a MeshGpuFrame) -> FrameScene<'a> {
    let camera = Camera {
        cell: world.meta.spawn.cell,
        pos: [0.5, 0.1, 0.4],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        fov_y: 70.0_f32.to_radians(),
        ..Camera::default()
    };
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(meshes),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

/// Writes the big frame's image to `$MANIFOLD_ISSUE69_OUT/big_frame.png` when that is set.
fn save(img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_ISSUE69_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join("big_frame.png"), img.encode_png().unwrap()).unwrap();
}

#[test]
fn frame_over_the_binding_limit_renders_with_drops() {
    let ctx = match create_headless_context_with_storage_limit(BackendPreference::Auto, DEFAULT_BINDING) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    assert_eq!(ctx.device.limits().max_storage_buffer_binding_size, DEFAULT_BINDING);

    let world = world();
    // 512 * 512 = 2^18 triangles per copy; 8 copies = 2^21 = 1.5 * (128 MiB / 96 B) triangles.
    let bvh = panel(512);
    let big = frame(&world, &bvh, 8);
    let fit = (DEFAULT_BINDING / TRI_BYTES) as usize;
    assert_eq!(big.tris.len(), fit * 3 / 2 + 1);
    assert!(big.limit_warnings().is_empty(), "the frame is within the G-buffer limits");

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));

    let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &big)).0;
    save(&img);
    let dropped = r.dropped_mesh_instances();
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    let mesh_px =
        (0..H).flat_map(|y| (0..W).map(move |x| (x, y))).filter(|&(x, y)| g.at(x, y).mesh_hit().is_some()).count();
    let kept = g.instances.len();

    // A frame under the limit, on the same renderer: nothing is dropped.
    let small = frame(&world, &bvh, 2);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &small));
    let dropped_small = r.dropped_mesh_instances();
    let kept_small = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer").instances.len();

    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "wgpu validation error: {}", error.map(|e| e.to_string()).unwrap_or_default());

    // Copies 0..5 end at 5 * 2^18 = 1,310,720 triangles, under the 1,398,101 that fit; the
    // sixth would end at 1,572,864.
    eprintln!("big frame: {dropped} instance(s) dropped, {kept} kept, {mesh_px} mesh pixels");
    assert_eq!(dropped, 3);
    assert_eq!(kept, 5);
    assert!(mesh_px > 100, "the kept panels are drawn: {mesh_px} mesh pixels");
    assert_eq!(dropped_small, 0);
    assert_eq!(kept_small, 2);
}

#[test]
fn required_limits_raise_storage_limits() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let adapter = ctx.adapter.limits();
    let device = ctx.device.limits();
    eprintln!(
        "adapter: storage binding {} B, buffer {} B",
        adapter.max_storage_buffer_binding_size, adapter.max_buffer_size
    );
    assert_eq!(device.max_storage_buffer_binding_size, adapter.max_storage_buffer_binding_size);
    assert_eq!(device.max_buffer_size, adapter.max_buffer_size);
    let req = required_limits(&ctx.adapter);
    let defaults = wgpu::Limits::default();
    assert!(req.max_storage_buffer_binding_size >= defaults.max_storage_buffer_binding_size);
    assert!(req.max_buffer_size >= defaults.max_buffer_size);
}
