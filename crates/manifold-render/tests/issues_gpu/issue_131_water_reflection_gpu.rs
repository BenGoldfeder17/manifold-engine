//! Water surfaces and secondary rays (issue #131): reflection rays see a submerged mesh tinted
//! by the water above it, as they see submerged cell surfaces. A red box stands under water in
//! front of a mirror wall; the mirror is looked at above the waterline, so its own pixels are
//! dry and only the reflected box can change. Skips without a hardware GPU.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MeshAsset, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::{Surf, march};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, WaterSurface, World};
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, render_frames, renderer_for};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

const W: u32 = 320;
const H: u32 = 240;
const LEVEL: f32 = 0.5;

/// An open-sky 2x1 room with mirror walls, under water `LEVEL` deep or dry.
fn room(water: bool) -> World {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 6.0, mat::DESERT_SAND, mat::MIRROR, mat::SKY, true, 1);
    if water {
        // Murky (63 % hidden after 0.1 cells) and still, so the tint is strong and steady.
        b.set_water(&p, Some(WaterSurface::flat(LEVEL).with_look(0.1, 0.0)));
    }
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// A red box 0.3 cells tall, wholly under water.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.3, -0.3, 0.0], [0.3, 0.3, 0.6], [0.9, 0.08, 0.06, 1.0], 0.9, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let m = MeshAsset::finish_full(
        "red_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.3,
    );
    reg.add_mesh(m, false).unwrap();
    reg
}

/// In the west cell, high above the water, looking east and down at the east mirror wall.
fn camera() -> Camera {
    Camera {
        cell: 0,
        pos: [0.25, 0.5, 1.75],
        yaw: 0.0,
        pitch: -0.55,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    }
}

fn render(ctx: &GpuContext, world: &World, reg: &AssetRegistry, boxed: bool, shading: ShadingModel) -> Vec<u8> {
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let placements: Vec<MeshPlacement> = if boxed {
        vec![MeshPlacement { mesh_id: "red_box", pose: Pose::new(1, 0.4, 0.5, 0.0), ..Default::default() }]
    } else {
        Vec::new()
    };
    let frame = reg.build_gpu_frame(world, &placements);
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    let camera = camera();
    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    // The mirror walls of an open-sky room have no top, so the floor is in their shadow: expose
    // the physical image for shade.
    let post = manual_exposure(if shading == ShadingModel::Physical { 11.0 } else { EV100_UNITY });
    render_frames(ctx, &mut r, 16, |first| FrameScene {
        world: Some(world),
        camera,
        sky,
        post,
        meshes: Some(&frame),
        fog_density: 0.0,
        reset_history: first,
        ..FrameScene::default()
    })
}

fn save(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("MANIFOLD_TEST_IMAGES") {
        let png = AtlasImage { width: W, height: H, rgba: img.to_vec() }.encode_png().unwrap();
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), png).unwrap();
    }
}

fn px(img: &[u8], x: u32, y: u32) -> [f32; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i] as f32, img[i + 1] as f32, img[i + 2] as f32]
}

/// Pixels whose centre ray meets the east mirror wall `margin` above the water.
fn dry_mirror_pixels(world: &World, margin: f32) -> Vec<(u32, u32)> {
    let cam = camera();
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let ndc = ((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
            let hit = march(world, cam.cell, cam.pos, cam.ray(ndc.0, ndc.1, W as f32 / H as f32), 20.0, 8);
            if hit.surf == Surf::Wall && hit.cell == 1 && hit.pos[0] > 0.9 && hit.pos[2] > LEVEL + margin {
                out.push((x, y));
            }
        }
    }
    out
}

#[test]
fn reflections_see_submerged_meshes_through_the_water() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("reflections_see_submerged_meshes_through_the_water") else { return };
    let reg = registry();
    let (dry, wet) = (room(false), room(true));
    let mirror = dry_mirror_pixels(&wet, 0.03);
    assert!(mirror.len() > 3000, "{} mirror pixels above the water", mirror.len());
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let empty = render(&ctx, &dry, &reg, false, shading);
        let boxed = render(&ctx, &dry, &reg, true, shading);
        let flooded = render(&ctx, &wet, &reg, true, shading);
        save(&format!("issue131_reflect_{shading:?}_dry"), &boxed);
        save(&format!("issue131_reflect_{shading:?}_wet"), &flooded);
        // The mirror pixels that show the box: they change when the box is taken away.
        let (mut n, mut shift, mut red_drop) = (0u32, 0.0f32, 0.0f32);
        for &(x, y) in &mirror {
            let (e, b, f) = (px(&empty, x, y), px(&boxed, x, y), px(&flooded, x, y));
            let shows_box = (b[0] - e[0]) > 25.0 && b[0] > b[2] + 20.0;
            if !shows_box {
                continue;
            }
            n += 1;
            // Toward the water: less red, relatively more blue.
            shift += (f[2] - f[0]) - (b[2] - b[0]);
            red_drop += b[0] - f[0];
        }
        let (shift, red_drop) = (shift / n.max(1) as f32, red_drop / n.max(1) as f32);
        println!(
            "{shading:?}: {n} mirror pixels show the box; flooding moves blue - red by {shift:.1}, red by -{red_drop:.1}"
        );
        assert!(n > 150, "{shading:?}: the box shows in {n} mirror pixels");
        // Untinted, the reflected box would keep its colour (shift about 0).
        assert!(
            shift > 40.0 && red_drop > 25.0,
            "{shading:?}: the reflected box is not seen through the water ({shift}, {red_drop})"
        );
    }
}
