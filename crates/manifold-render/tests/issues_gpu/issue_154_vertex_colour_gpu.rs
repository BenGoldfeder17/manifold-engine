//! Issue #154: per-vertex colour is drawn by the GPU and by the CPU reference integrator.
//!
//! A quad with a different colour at each corner faces the camera. The albedo the light pass
//! writes, and the radiance the reference integrator returns for the same quad made emissive, must
//! follow `GpuMeshTri::color_at` across the face.

use manifold_assets::math::srgb_to_linear;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, GpuMeshTri, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_render::reference::{
    EngineUnits, RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, ref_scene_from_pose, render_reference,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, render_frames, renderer_for,
};
use manifold_render::{DEFAULT_PHYSICAL_EV100, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const W: u32 = 320;
const H: u32 = 180;
const FOV_Y_DEG: f32 = 50.0;
const QUAD_SIZE: f32 = 0.5;
const QUAD_Z: f32 = 0.45;
const QUAD_X: f32 = 0.72;
const CAM_X: f32 = 0.14;
const CAM_Z: f32 = QUAD_Z + QUAD_SIZE * 0.5;

// Corner colours (sRGB-encoded), in the quad's vertex order: (+y, low), (-y, low), (-y, high), (+y, high).
const CORNERS: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
];

fn world() -> (World, u32) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cell = room.at(0, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    (world, cell)
}

/// An upright quad facing -x with one colour per corner; `emit` > 0 makes it glow in its colour.
fn registry(emit: f32) -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_quad_colors(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        CORNERS,
        0.9,
        emit,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full(
        "gradient",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        QUAD_SIZE,
    );
    assert!(asset.rest_bvh.tris.iter().all(GpuMeshTri::has_vertex_colors));
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).unwrap();
    reg
}

fn placement(cell: u32) -> MeshPlacement<'static> {
    MeshPlacement {
        mesh_id: "gradient",
        pose: Pose::new(cell, QUAD_X, 0.5, 0.0),
        z_offset: QUAD_Z,
        scale: 1.0,
        ..Default::default()
    }
}

fn camera(cell: u32) -> Camera {
    Camera { cell, pos: [CAM_X, 0.5, CAM_Z], yaw: 0.0, pitch: 0.0, fov_y: FOV_Y_DEG.to_radians(), ..Camera::default() }
}

/// sRGB-encoded colour `color_at` gives at the point of the quad a pixel's centre ray meets.
/// `side` is +1 when screen-right is the quad's -y side and -1 when it is +y. `None` near the
/// quad's edge or its diagonal, where a pixel covers more than one colour ramp.
fn expected(px: u32, py: u32, w: u32, h: u32, side: f32) -> Option<[f32; 3]> {
    let tan = (FOV_Y_DEG.to_radians() * 0.5).tan();
    let dist = QUAD_X - CAM_X;
    let ndc_x = (px as f32 + 0.5) / w as f32 * 2.0 - 1.0;
    let ndc_y = 1.0 - (py as f32 + 0.5) / h as f32 * 2.0;
    // Quad coordinates: s in 0..1 from the +y edge to the -y edge, t in 0..1 from bottom to top.
    let s = 0.5 + side * ndc_x * tan * (w as f32 / h as f32) * dist / QUAD_SIZE;
    let t = 0.5 + ndc_y * tan * dist / QUAD_SIZE;
    let margin = 0.06;
    if !(margin..=1.0 - margin).contains(&s) || !(margin..=1.0 - margin).contains(&t) || (s - t).abs() < margin {
        return None;
    }
    // Triangles (0,1,2) below the diagonal s = t and (0,2,3) above it; vertex 0 = (s 0, t 0),
    // 1 = (1, 0), 2 = (1, 1), 3 = (0, 1). Colours as stored: 7 bits per channel.
    let q = |c: [f32; 4]| [0, 1, 2].map(|k| (c[k] * 127.0).round() / 127.0);
    let (a, b, c, wa, wb, wc) = if s > t {
        (q(CORNERS[0]), q(CORNERS[1]), q(CORNERS[2]), 1.0 - s, s - t, t)
    } else {
        (q(CORNERS[0]), q(CORNERS[2]), q(CORNERS[3]), 1.0 - t, s, t - s)
    };
    Some([0, 1, 2].map(|k| a[k] * wa + b[k] * wb + c[k] * wc))
}

/// Largest channel error over the quad's pixels for the better of the two screen orientations,
/// and how many pixels were compared.
fn gradient_error(image: &[[f32; 3]], w: u32, h: u32) -> (f32, usize) {
    let mut best = (f32::MAX, 0usize);
    for side in [1.0f32, -1.0] {
        let (mut worst, mut n) = (0.0f32, 0usize);
        for py in 0..h {
            for px in 0..w {
                let Some(want) = expected(px, py, w, h, side) else { continue };
                let got = image[(py * w + px) as usize];
                worst = (0..3).map(|k| (got[k] - want[k]).abs()).fold(worst, f32::max);
                n += 1;
            }
        }
        if worst < best.0 {
            best = (worst, n);
        }
    }
    best
}

#[test]
fn the_gpu_draws_the_vertex_colour_gradient() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("the_gpu_draws_the_vertex_colour_gradient") else { return };
    let (world, cell) = world();
    let reg = registry(0.0);
    let placements = [placement(cell)];
    let frame = reg.build_gpu_frame(&world, &placements);
    for shading in [ShadingModel::Physical, ShadingModel::Stylised] {
        let cfg = RenderConfig {
            shading,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: camera(cell),
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let targets = read_light_targets(&ctx, &r);
        let albedo: Vec<[f32; 3]> = targets.albedo_rough.iter().map(|p| [p[0], p[1], p[2]]).collect();
        let (err, n) = gradient_error(&albedo, targets.width, targets.height);
        println!("#154 {shading:?}: {n} quad pixels, worst albedo error {err:.4}");
        assert!(n > 5000, "the quad must cover a good part of the view, got {n} pixels");
        // Stylised shading adds its grain (up to about 4.4 %) and clamps albedo to 0.02..0.96.
        let tol = if shading == ShadingModel::Physical { 0.02 } else { 0.09 };
        assert!(
            err < tol,
            "{shading:?}: albedo is {err} off the per-vertex gradient (flat colour would be about 0.5 off)"
        );
    }
}

#[test]
fn the_reference_integrator_draws_the_same_gradient() {
    let _gpu = crate::gpu_lock();
    let (world, cell) = world();
    // An emissive quad and no light: the radiance is the linear base colour times a constant.
    let reg = registry(1.0);
    let placements = [placement(cell)];
    let frame = reg.build_gpu_frame(&world, &placements);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let cam = camera(cell);
    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: Some(&frame),
        registry: &reg,
        camera: cam,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let units = EngineUnits::default();
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    let (w, h) = (96u32, 54u32);
    let img = render_reference(
        &tr.scene,
        &RefCamera::new(cam, w, h),
        RefCrop::full(w, h),
        &RefConfig { spp: 1, max_bounces: 0, threads: 2, ..RefConfig::default() },
    )
    .expect("render");
    // Radiance of a white texel: the brightest channel anywhere on the quad is close to it.
    let peak = img.radiance.iter().flat_map(|c| c.iter().copied()).fold(0.0f32, f32::max);
    assert!(peak > 0.0, "the emissive quad must be visible");
    let mut best = f32::MAX;
    for side in [1.0f32, -1.0] {
        let (mut worst, mut n) = (0.0f32, 0usize);
        for py in 0..h {
            for px in 0..w {
                let Some(want) = expected(px, py, w, h, side) else { continue };
                let got = img.radiance[(py * w + px) as usize];
                for k in 0..3 {
                    worst = worst.max((got[k] / peak - srgb_to_linear(want[k])).abs());
                }
                n += 1;
            }
        }
        assert!(n > 400, "the quad must cover a good part of the view, got {n} pixels");
        best = best.min(worst);
    }
    println!("#154 reference: worst linear colour error {best:.4} (of the white level)");
    assert!(best < 0.06, "reference radiance is {best} off the per-vertex gradient");
}
