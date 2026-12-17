//! Issue #151: a material that is in the material table replaces the per-triangle roughness,
//! metallic and emission, on primary hits and (since this issue) on secondary hits too.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshMaterial, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Plane, Pose};
use manifold_render::probes::{PROBE_RAYS, PROBES_PER_CELL};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DynamicLightInput, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode,
};

const W: u32 = 64;
const H: u32 = 36;

struct Shot {
    /// Roughness the primary hit at the screen centre was shaded with.
    centre_rough: f32,
    /// Radiance of every probe ray of the cell.
    rays: Vec<[f32; 3]>,
}

/// A box in a one-cell room under a point light; `tri` = per-triangle `(roughness, metallic)`.
fn shoot(ctx: &GpuContext, tri: (f32, f32), material: Option<MeshMaterial>) -> Shot {
    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(1, 0.5));

    let mut pb = PartBuilder::new(0);
    pb.set_metallic(tri.1);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.6], [0.85, 0.25, 0.2, 1.0], tri.0, 0.0);
    let mut part = pb.finish();
    if material.is_some() {
        part.surface.material = 1;
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut asset = MeshAsset::finish_full(
        "box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        0.6,
    );
    if let Some(m) = material {
        asset = asset.with_materials(vec![m]);
    }
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).expect("add box");
    let placement =
        MeshPlacement { mesh_id: "box", pose: Pose::new(0, 0.6, 0.5, 0.0), z_offset: 0.2, ..Default::default() };
    let frame = reg.build_gpu_frame(&world, &[placement]);

    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let lights = [DynamicLightInput {
        cell: 0,
        pos: [0.2, 0.5, 1.2],
        color: [1.0, 1.0, 1.0],
        intensity: 4.0,
        radius: 6.0,
        casts_shadow: false,
        ..DynamicLightInput::default()
    }];
    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: 0, pos: [0.12, 0.5, 0.5], ..Camera::default() },
        meshes: Some(&frame),
        dynamic_lights: &lights,
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let targets = read_light_targets(ctx, &r);
    let centre = targets.albedo_rough[((targets.height / 2) * targets.width + targets.width / 2) as usize];
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
    let bi = rb.batch_index(0).expect("cell 0 in batch");
    let rays = (0..PROBES_PER_CELL)
        .flat_map(|p| (0..PROBE_RAYS).map(move |ray| (p, ray)))
        .map(|(p, ray)| {
            let v = rb.ray(bi, p, ray);
            [v[0], v[1], v[2]]
        })
        .collect();
    Shot { centre_rough: centre[3], rays }
}

fn max_rel_diff(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs() / x[k].abs().max(y[k].abs()).max(1.0e-3)))
        .fold(0.0, f32::max)
}

#[test]
fn a_table_material_replaces_the_triangle_values_on_primary_and_secondary_hits() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_table_material_replaces_the_triangle_values") else { return };
    // `authored` puts the material in the table; its factors are a rough dielectric.
    let mat =
        || MeshMaterial { name: "paint".into(), authored: true, ..MeshMaterial::default() }.with_surface(0.9, 0.0);

    // The same material over polished-metal triangles and over rough dielectric triangles.
    let over_metal = shoot(&ctx, (0.2, 1.0), Some(mat()));
    let over_matte = shoot(&ctx, (0.9, 0.0), Some(mat()));
    // The polished-metal triangles alone, and under a material that is NOT in the table.
    let bare_metal = shoot(&ctx, (0.2, 1.0), None);
    let unused = MeshMaterial { name: "unused".into(), ..MeshMaterial::default() }.with_surface(0.9, 0.0);
    assert!(!unused.needs_table_entry());
    let under_unused = shoot(&ctx, (0.2, 1.0), Some(unused));

    println!(
        "#151 centre roughness: material over metal {:.3}, over matte {:.3}, bare metal {:.3}, unused material {:.3}",
        over_metal.centre_rough, over_matte.centre_rough, bare_metal.centre_rough, under_unused.centre_rough
    );
    // Primary hit: the material's roughness wins over the triangle's 0.2.
    assert!((over_metal.centre_rough - 0.9).abs() < 0.02, "{}", over_metal.centre_rough);
    assert!((bare_metal.centre_rough - 0.2).abs() < 0.02, "{}", bare_metal.centre_rough);
    // A material without a table entry is not used: the triangle values are drawn.
    assert!((under_unused.centre_rough - 0.2).abs() < 0.02, "{}", under_unused.centre_rough);

    // Secondary hits (the probe rays that land on the box): with the material in the table the
    // triangle values no longer matter, so both meshes give the same radiance...
    let same = max_rel_diff(&over_metal.rays, &over_matte.rays);
    // ...while the bare metal box, shaded from its triangles, reflects differently.
    let differs = max_rel_diff(&over_metal.rays, &bare_metal.rays);
    println!("#151 probe-ray radiance: material over metal vs over matte {same:.5}, vs bare metal {differs:.5}");
    assert!(same < 1.0e-4, "secondary hits must take roughness and metallic from the table material, diff {same}");
    assert!(differs > 0.01, "the test must be able to see a metallic change on secondary hits, diff {differs}");
    assert!(max_rel_diff(&bare_metal.rays, &under_unused.rays) < 1.0e-4, "an unused material changes nothing");
}
