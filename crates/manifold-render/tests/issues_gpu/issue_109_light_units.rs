//! Issue #109: dynamic lights in physical units and with a source size, reachable from a
//! `DynamicLightDef`. Here: a candela / lumen light in a stylised frame is the equivalent
//! stylised light (not thousands of stylised units), and in a physical frame a sphere source
//! gives a wider penumbra than a point source of the same candela.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode, MeshOrigin,
    NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, mean_luminance, physical_context_or_skip, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DYN_CD_PER_UNIT, Denoise, DynamicLightInput, FrameScene, LIGHT_FLAG_PHYSICAL_CD,
    LightShape, LightUnits, RayQuality, RenderConfig, ShadingModel, UpscaleMode, derived_light_reach,
    pack_dynamic_lights_summary, stylised_dynamic_light,
};

const FLOOR_MAT: u8 = 201;
const DARK_MAT: u8 = 202;

fn matte(albedo_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

#[test]
fn physical_units_convert_to_the_equivalent_stylised_light() {
    let _gpu = crate::gpu_lock();
    let stylised = DynamicLightInput {
        cell: 0,
        pos: [0.5, 0.5, 0.9],
        color: [1.0, 0.5, 0.25],
        intensity: 2.0,
        radius: 4.0,
        ..DynamicLightInput::default()
    };
    // Already stylised: unchanged.
    assert_eq!(stylised_dynamic_light(&stylised), stylised);

    let linear = stylised.color.map(|c| c.powf(2.2));
    let candela = DynamicLightInput {
        color: linear,
        intensity: 2.0 * DYN_CD_PER_UNIT,
        units: LightUnits::Candela,
        shape: LightShape::Sphere,
        half_size: [0.1, 0.0],
        casts_shadow: false,
        ..stylised
    };
    let conv = stylised_dynamic_light(&candela);
    assert_eq!(conv.units, LightUnits::Stylised);
    assert!((conv.intensity - 2.0).abs() < 1.0e-4, "intensity {}", conv.intensity);
    for k in 0..3 {
        assert!((conv.color[k] - stylised.color[k]).abs() < 1.0e-4, "colour {:?}", conv.color);
    }
    assert_eq!(conv.radius, 4.0);
    assert_eq!((conv.shape, conv.half_size, conv.casts_shadow), (LightShape::Sphere, [0.1, 0.0], false));

    // Lumens go through the shape's flux divisor (4 pi for a point), and a derived reach is
    // fixed at the physical light's own reach.
    let lumens = DynamicLightInput {
        color: [1.0; 3],
        intensity: 4.0 * std::f32::consts::PI * 1_800.0,
        radius: 0.0,
        units: LightUnits::Lumens,
        ..stylised
    };
    let conv = stylised_dynamic_light(&lumens);
    assert!((conv.intensity - 1_800.0 / DYN_CD_PER_UNIT).abs() < 1.0e-5);
    assert!((conv.radius - derived_light_reach(&lumens)).abs() < 1.0e-4);
    assert!(conv.radius > 1.0);

    // Packed for the GPU, the converted light carries no physical flag and a sane intensity.
    let (rows, dropped) = pack_dynamic_lights_summary(None, None, &[conv]);
    assert_eq!(dropped, 0);
    assert_eq!(rows[0].cell_flags[1] & LIGHT_FLAG_PHYSICAL_CD, 0);
    assert!(rows[0].color_intensity[3] < 1.0);
}

fn room() -> (manifold_core::world::World, u32) {
    let mut wb = WorldBuilder::new();
    let r = wb.euclidean_room(1, 1, 0.0, 2.0, FLOOR_MAT, DARK_MAT, DARK_MAT, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    (world, r.at(0, 0))
}

#[test]
fn candela_light_in_a_stylised_frame_matches_the_stylised_light_gpu() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("issue_109_stylised_units") else { return };
    let (world, c0) = room();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let camera = Camera { cell: c0, pos: [0.2, 0.5, 0.8], yaw: 0.0, pitch: -0.4, ..Camera::default() };

    let render = |lights: &[DynamicLightInput]| -> f32 {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (96, 96),
                shading: ShadingModel::Stylised,
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        for f in 0..2 {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                dynamic_lights: lights,
                sky: world.meta.sky,
                fog_density: 0.0,
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        mean_luminance(&read_resolved_linear(&ctx, &r))
    };

    let stylised = DynamicLightInput {
        cell: c0,
        pos: [0.6, 0.5, 0.9],
        color: [1.0, 0.6, 0.3],
        intensity: 1.5,
        radius: 3.0,
        ..DynamicLightInput::default()
    };
    let candela = DynamicLightInput {
        color: stylised.color.map(|c| c.powf(2.2)),
        intensity: 1.5 * DYN_CD_PER_UNIT,
        units: LightUnits::Candela,
        ..stylised
    };
    let off = render(&[]);
    let a = render(&[stylised]);
    let b = render(&[candela]);
    eprintln!("issue 109 stylised frame: off {off:.5}, stylised light {a:.5}, candela light {b:.5}");
    assert!(a > off + 0.01, "the stylised light must light the room ({a} vs {off})");
    assert!((b / a - 1.0).abs() < 0.01, "a candela light must render as its stylised equivalent ({b} vs {a})");
}

/// A 0.8-cell-wide, 0.45-cell-tall opaque slab, 0.04 thick, standing on the floor.
fn slab() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-0.02, -0.4, 0.0], [0.02, 0.4, 0.45], [0.05, 0.05, 0.05, 1.0], 0.95, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        "slab",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
}

#[test]
fn sphere_source_gives_a_wider_penumbra_than_a_point_of_equal_candela_gpu() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_109_sphere_penumbra") else { return };
    let (world, c0) = room();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, matte(188)).unwrap();
    reg.set_material_override(DARK_MAT, matte(5)).unwrap();
    reg.add_mesh(slab(), false).unwrap();
    let with_slab = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "slab", pose: Pose::new(c0, 0.4, 0.5, 0.0), ..Default::default() }],
    );
    let without_slab = reg.build_gpu_frame(&world, &[]);

    // Looking almost straight down at the floor east of the slab; image rows run along x.
    const SIZE: u32 = 96;
    let camera = Camera {
        cell: c0,
        pos: [0.72, 0.5, 1.6],
        yaw: 0.0,
        pitch: -1.5,
        fov_y: 20.0_f32.to_radians(),
        ..Camera::default()
    };

    // Mean luminance of each image row over the centre columns, averaged over `frames` frames.
    let rows = |light: DynamicLightInput, frame: &manifold_assets::MeshGpuFrame, frames: u32| -> Vec<f32> {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality: RayQuality::High,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (SIZE, SIZE),
                ..RenderConfig::default()
            },
        );
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let mut acc = vec![0.0f64; SIZE as usize];
        for f in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                meshes: Some(frame),
                dynamic_lights: std::slice::from_ref(&light),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            for y in 0..SIZE {
                let mut s = 0.0f64;
                for x in 36..60 {
                    let p = lin[(y * SIZE + x) as usize];
                    s += f64::from(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
                }
                acc[y as usize] += s / 24.0;
            }
        }
        acc.into_iter().map(|v| (v / f64::from(frames)) as f32).collect()
    };

    let point = DynamicLightInput {
        cell: c0,
        pos: [0.15, 0.5, 0.9],
        color: [1.0, 1.0, 1.0],
        intensity: 600.0,
        radius: 0.0,
        units: LightUnits::Candela,
        ..DynamicLightInput::default()
    };
    let sphere = DynamicLightInput { shape: LightShape::Sphere, half_size: [0.15, 0.0], ..point };

    // Rows whose light is partly blocked: visibility (shadowed / unoccluded) strictly between
    // 10 % and 90 %, over the rows that show the open floor (not the slab or the far wall).
    let penumbra_rows = |light: DynamicLightInput| -> (usize, f32) {
        let open = rows(light, &without_slab, 24);
        let shadowed = rows(light, &with_slab, 48);
        let band = 10..82usize;
        let n = band.clone().filter(|&y| open[y] > 1.0e-4 && (0.1..0.9).contains(&(shadowed[y] / open[y]))).count();
        let mean_open = band.clone().map(|y| open[y]).sum::<f32>() / band.len() as f32;
        (n, mean_open)
    };
    let (point_rows, point_open) = penumbra_rows(point);
    let (sphere_rows, sphere_open) = penumbra_rows(sphere);
    eprintln!(
        "issue 109 penumbra rows: point {point_rows}, sphere {sphere_rows}; open floor {point_open:.4} / {sphere_open:.4}"
    );
    assert!(point_open > 0.01, "the candela light must light the floor ({point_open})");
    assert!(
        (sphere_open / point_open - 1.0).abs() < 0.1,
        "equal candela must give equal light on the open floor ({sphere_open} vs {point_open})"
    );
    assert!(point_rows <= 6, "a point source casts a hard shadow edge ({point_rows} penumbra rows)");
    assert!(
        sphere_rows >= point_rows + 12,
        "a 0.15-cell sphere source must cast a soft shadow ({sphere_rows} vs {point_rows} penumbra rows)"
    );
}
