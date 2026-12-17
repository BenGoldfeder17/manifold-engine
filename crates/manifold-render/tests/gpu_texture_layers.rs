//! More than 256 texture-array layers where the device allows it (up to 2,048), and a clean
//! fallback with a warning on a 256-layer device. Needs a GPU with more than 256 layers for the
//! first half; skips when no hardware GPU is available.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder, starter::MeshPlacement};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context_with_texture_layers,
};

const W: u32 = 640;
const H: u32 = 480;
const QUADS: usize = 300;
const COLS: usize = 20;

fn colour(k: usize) -> [u8; 3] {
    [20 + (k % 20) as u8 * 11, 20 + (k / 20) as u8 * 14, ((k * 97) % 200) as u8 + 30]
}

fn flat(c: [u8; 3]) -> Vec<u8> {
    (0..256 * 256).flat_map(|_| [c[0], c[1], c[2], 255]).collect()
}

/// 300 quads on a 20x15 grid in the plane x = 0 facing -X, quad k using its own texture layer.
fn wall_of_quads() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    for k in 0..QUADS {
        let (c, r) = ((k % COLS) as f32, (k / COLS) as f32);
        let (y0, z0) = (-(c - 10.0), r);
        pb.set_texture(k as u32);
        pb.add_quad(
            [
                [0.0, y0 - 0.05, z0 + 0.05],
                [0.0, y0 - 0.95, z0 + 0.05],
                [0.0, y0 - 0.95, z0 + 0.95],
                [0.0, y0 - 0.05, z0 + 0.95],
            ],
            [-1.0, 0.0, 0.0],
            [1.0; 4],
            0.9,
            0.0,
        );
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let textures = (0..QUADS).map(|k| flat(colour(k))).collect();
    MeshAsset::finish_full(
        "quad_wall",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        textures,
        1.3,
    )
}

fn world(floor: &str) -> World {
    LevelBlueprint::from_toml_str(&format!(
        r#"
name = "layers"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "r"
x = 0.5
y = 2.5
[[rooms]]
id = "r"
width = 6
depth = 5
ceil_z = 2.0
floor_mat = "{floor}"
light_every = 1
"#
    ))
    .and_then(|b| b.compile())
    .expect("world")
}

fn cell_at(world: &World, x: u32, y: u32) -> u32 {
    let mut c = world.meta.spawn.cell; // (0, 2)
    for _ in 2..y {
        c = world.cell(c).edges[1].to;
    }
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

struct Shot {
    rgba: Vec<u8>,
    overridden_slots: usize,
}

fn render(ctx: &GpuContext, reg: &AssetRegistry, world: &World, with_wall: bool, camera: Camera) -> Shot {
    let placements: Vec<MeshPlacement> = if with_wall {
        vec![MeshPlacement {
            mesh_id: "quad_wall",
            pose: Pose::new(cell_at(world, 3, 2), 0.5, 0.5, 0.0),
            z_offset: 0.1,
            scale: 1.0,
            anim_time: 0.0,
            highlighted: false,
            ..Default::default()
        }]
    } else {
        vec![]
    };
    let frame = reg.build_gpu_frame(world, &placements);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    if with_wall {
        r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    }
    let overridden_slots = r.upload_custom_pbr_materials(
        &ctx.device,
        &ctx.queue,
        &reg.custom_pbr_layers,
        &reg.custom_pbr_slots,
        &reg.custom_pbr_emissive,
    );
    let scene = FrameScene {
        world: Some(world),
        camera,
        meshes: Some(&frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    Shot { rgba: r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0, overridden_slots }
}

fn px(img: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

/// Screen position of quad `k`'s centre.
fn quad_centre(reg: &AssetRegistry, world: &World, cam: &Camera, k: usize) -> (u32, u32) {
    let m = reg.mesh("quad_wall").unwrap();
    let (c, r) = ((k % COLS) as f32, (k / COLS) as f32);
    let local = [0.0, -(c - 10.0) - 0.5, r + 0.5];
    let s = m.norm_scale;
    let p = [
        (local[0] + m.norm_offset[0]) * s,
        (local[1] + m.norm_offset[1]) * s,
        (local[2] + m.norm_offset[2]) * s,
    ];
    // Instance at room cell (3, 2) local (0.5, 0.5), floor 0, z offset 0.1; camera in cell (0, 2).
    let world_p = [p[0] + 3.5, p[1] + 0.5, p[2] + 0.1];
    let _ = world;
    let rel = [world_p[0] - cam.pos[0], world_p[1] - cam.pos[1], world_p[2] - cam.pos[2]];
    let (f, rt, up) = cam.basis();
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let z = dot(rel, f);
    let tan = (cam.fov_y * 0.5).tan();
    let nx = dot(rel, rt) / (z * tan * W as f32 / H as f32);
    let ny = dot(rel, up) / (z * tan);
    (((nx + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ny) * 0.5 * H as f32) as u32)
}

/// How many quads show their own colour (3x3 average within tolerance) and how many are white
/// (untextured: their layer did not fit the device).
fn count_quads(reg: &AssetRegistry, world: &World, cam: &Camera, img: &[u8]) -> (usize, usize, Vec<usize>) {
    let (mut own, mut white, mut wrong) = (0, 0, Vec::new());
    for k in 0..QUADS {
        let (x, y) = quad_centre(reg, world, cam, k);
        let mut sum = [0f32; 3];
        for dy in 0..3 {
            for dx in 0..3 {
                let p = px(img, x + dx - 1, y + dy - 1);
                (0..3).for_each(|c| sum[c] += p[c] as f32 / 9.0);
            }
        }
        let want = colour(k);
        if (0..3).all(|c| (sum[c] - want[c] as f32).abs() <= 0.08 * want[c] as f32 + 5.0) {
            own += 1;
        } else if sum.iter().all(|&v| v > 225.0) {
            white += 1;
        } else {
            wrong.push(k);
        }
    }
    (own, white, wrong)
}

/// All 128 material slots overridden by flat-colour maps (384 layers).
fn override_every_slot(reg: &mut AssetRegistry) {
    reg.custom_pbr_layers.clear();
    for slot in 0..128usize {
        reg.custom_pbr_slots[slot] = reg.custom_pbr_layers.len() as u32;
        reg.custom_pbr_layers.push(flat([200, (slot as u8).wrapping_mul(2), 40]));
        reg.custom_pbr_layers.push(flat([128, 128, 255]));
        reg.custom_pbr_layers.push(flat([255, 200, 0])); // ORM: no occlusion, rough, dielectric
    }
}

#[test]
fn texture_arrays_go_past_256_layers_and_degrade_cleanly_on_a_256_layer_device() {
    let full = match create_headless_context_with_texture_layers(BackendPreference::Auto, u32::MAX) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let device_layers = full.device.limits().max_texture_array_layers;
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(wall_of_quads(), false).expect("300 texture layers fit the registry");
    assert!(reg.mesh_textures.len() >= QUADS);
    override_every_slot(&mut reg);
    // Floor material 127 (moss_velvet): only overridable when all 128 slots fit.
    let w = world("moss_velvet");
    let cam = Camera {
        cell: w.meta.spawn.cell,
        pos: [0.3, 0.5, 0.75],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    let floor_cam = Camera { pitch: -1.2, ..cam };
    let slot127 = [200, 254, 40];
    let floor_px = |img: &[u8]| px(img, W / 2, H * 3 / 4);
    let near = |a: [u8; 3], b: [u8; 3]| (0..3).all(|c| a[c].abs_diff(b[c]) <= 20);

    if device_layers as usize >= reg.mesh_textures.len() && device_layers >= 384 {
        let shot = render(&full, &reg, &w, true, cam);
        let (own, white, wrong) = count_quads(&reg, &w, &cam, &shot.rgba);
        assert_eq!((own, white), (QUADS, 0), "quads with the wrong texture: {wrong:?}");
        let floor = render(&full, &reg, &w, false, floor_cam);
        assert_eq!(floor.overridden_slots, 128);
        assert!(near(floor_px(&floor.rgba), slot127), "slot 127 override: {:?}", floor_px(&floor.rgba));
    } else {
        eprintln!("device has only {device_layers} texture-array layers; skipping the >256 half");
    }

    // The same content on a 256-layer device: layers 256.. are dropped with a warning and those
    // quads render untextured (white); only 85 material slots stay overridden.
    let small = create_headless_context_with_texture_layers(BackendPreference::Auto, 256).unwrap();
    assert_eq!(small.device.limits().max_texture_array_layers, 256);
    let shot = render(&small, &reg, &w, true, cam);
    let (own, white, wrong) = count_quads(&reg, &w, &cam, &shot.rgba);
    let fit = 256 - (reg.mesh_textures.len() - QUADS); // starter layers come first
    assert_eq!((own, white), (fit, QUADS - fit), "quads with the wrong texture: {wrong:?}");
    let floor = render(&small, &reg, &w, false, floor_cam);
    assert_eq!(floor.overridden_slots, 85);
    assert!(!near(floor_px(&floor.rgba), slot127), "slot 127 cannot fit 256 layers");
}
