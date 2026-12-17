//! Issue #144: a procedural sheet marked two-sided is not "inside geometry" for light probes.
//!
//! A single quad stands in the middle of a one-cell room. Probe rays that reach it from behind
//! report a back face (a negative distance) unless its part is double-sided.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshMaterial, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Plane, Pose};
use manifold_render::probes::{PROBE_RAYS, PROBES_PER_CELL};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, FrameScene, GpuContext, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

#[derive(Clone, Copy)]
enum Sheet {
    Plain,
    PartFlag,
    MaterialFlag,
}

/// Number of probe rays in the cell that ended on a mesh back face.
fn back_face_rays(ctx: &GpuContext, sheet: Sheet) -> usize {
    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(1, 0.5));

    // A wall-to-wall sheet across the middle of the cell, facing -x: every probe on the +x side
    // sees only its back.
    let mut pb = PartBuilder::new(0);
    pb.set_double_sided(matches!(sheet, Sheet::PartFlag));
    pb.add_quad(
        [[0.0, 0.4, 0.0], [0.0, -0.4, 0.0], [0.0, -0.4, 1.3], [0.0, 0.4, 1.3]],
        [-1.0, 0.0, 0.0],
        [0.7, 0.7, 0.7, 1.0],
        0.9,
        0.0,
    );
    let mut part = pb.finish();
    if matches!(sheet, Sheet::MaterialFlag) {
        part.surface.material = 1;
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut asset = MeshAsset::finish_full(
        "sheet",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        1.3,
    );
    if matches!(sheet, Sheet::MaterialFlag) {
        asset = asset.with_materials(vec![MeshMaterial {
            name: "cloth".into(),
            double_sided: true,
            ..MeshMaterial::default()
        }]);
    }
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).expect("add sheet");
    let placement =
        MeshPlacement { mesh_id: "sheet", pose: Pose::new(0, 0.5, 0.5, 0.0), z_offset: 0.05, ..Default::default() };
    let frame = reg.build_gpu_frame(&world, &[placement]);

    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: 0, pos: [0.2, 0.5, 0.8], ..Camera::default() },
        meshes: Some(&frame),
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
    let bi = rb.batch_index(0).expect("cell 0 in batch");
    (0..PROBES_PER_CELL)
        .flat_map(|p| (0..PROBE_RAYS).map(move |ray| (p, ray)))
        .filter(|&(p, ray)| {
            // A back-face hit is stored as a negative distance (unknown is far below).
            let a = rb.ray(bi, p, ray)[3];
            a > -60_000.0 && a < 0.0
        })
        .count()
}

#[test]
fn a_two_sided_sheet_is_not_inside_geometry_for_probes() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_two_sided_sheet_is_not_inside_geometry_for_probes") else { return };
    let plain = back_face_rays(&ctx, Sheet::Plain);
    let part = back_face_rays(&ctx, Sheet::PartFlag);
    let material = back_face_rays(&ctx, Sheet::MaterialFlag);
    println!("#144 back-face probe rays: plain {plain}, part flag {part}, material flag {material}");
    assert!(plain >= 4, "a one-sided sheet must show its back to the probes behind it, got {plain} rays");
    assert_eq!(part, 0, "PartBuilder::set_double_sided: no probe ray may count the sheet's back as inside");
    assert_eq!(material, 0, "MeshMaterial::double_sided keeps working");
}
