//! Issue #154 (review follow-up): a pane of coloured glass tints the sunlight it lets through with
//! the colour it is drawn with, per vertex where its triangles have vertex colours. Before, the
//! physical shadow step used the triangle's single flat colour.
//!
//! A horizontal thin glass pane, red along one edge and green along the other, over a white floor
//! under a nearly overhead sun and a black sky; the camera, between pane and floor, looks straight
//! down at the pane's shadow. One half of the shadow must be red, the other green.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};

const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;

fn flat_override(lin: f32) -> MaterialOverride {
    let b = (linear_to_srgb(lin) * 255.0).round() as u8;
    let mut ov = MaterialOverride::new(AtlasImage { width: 4, height: 4, rgba: [b, b, b, 255].repeat(16) });
    ov.orm = Some(AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) });
    ov
}

/// A thin glass pane over `[-0.48, 0.48]^2` at local `z = 0`, red (linear 0.8, 0.1, 0.1) at
/// `y = -0.48` and green (0.1, 0.8, 0.1) at `y = +0.48`.
fn two_colour_pane() -> MeshAsset {
    let srgb = |c: [f32; 3]| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]), 1.0];
    let red = srgb([0.8, 0.1, 0.1]);
    let green = srgb([0.1, 0.8, 0.1]);
    let h = 0.48f32;
    let mut pb = PartBuilder::new(0);
    pb.add_quad_colors(
        [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        [0.0, 0.0, 1.0],
        [red, red, green, green],
        0.05,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let glass = MeshMaterial {
        name: "glass".into(),
        roughness: 0.05,
        metallic: 0.0,
        double_sided: true,
        transmission: 1.0,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        "two_colour_pane",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![glass])
}

#[test]
fn coloured_glass_shadows_follow_the_vertex_colours() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("coloured_glass_shadows_follow_the_vertex_colours") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(5, 5, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    let s = [-0.08f32, 0.0, 0.9968];
    let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [s[0] / l, s[1] / l, s[2] / l],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue154_glass_shadow".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, flat_override(0.5)).expect("floor");
    reg.set_material_override(MAT_WALL, flat_override(0.5)).expect("wall");
    reg.add_mesh(two_colour_pane(), false).expect("pane");
    let mid = patch.at(2, 2);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "two_colour_pane",
            pose: Pose::new(mid, 0.5, 0.5, 0.0),
            z_offset: 0.80,
            ..Default::default()
        }],
    );
    assert!(frame.tris.iter().all(|t| t.has_vertex_colors()), "the pane keeps its vertex colours");

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (160, 160),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 14.0;
    // Just under the pane, so the picture spans most of its shadow (about 0.43 cells each way).
    let cam = Camera { cell: mid, pos: [0.5, 0.5, 0.75], yaw: 0.0, pitch: -1.5, ..Camera::default() };
    let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(&ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(ev100);
    // Mean floor colour of a band along each edge of the picture (its outer eighth, the middle half
    // of the edge): near the pane's red and green edges along one axis.
    let band = |x0: u32, x1: u32, y0: u32, y1: u32| -> [f64; 3] {
        let mut sum = [0.0f64; 3];
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * rw + x) as usize;
                if g.samples[i].surf == GBufferSample::SURF_FLOOR && g.samples[i].cell == mid {
                    for k in 0..3 {
                        sum[k] += f64::from(lin[i][k]) / f64::from(p_exp);
                    }
                    n += 1;
                }
            }
        }
        assert!(n >= 100, "too few floor pixels ({n})");
        sum.map(|s| s / n as f64)
    };
    let (e, q) = (rw / 8, rw / 4);
    let (eh, qh) = (rh / 8, rh / 4);
    let left = band(e / 2, e + e / 2, qh, rh - qh);
    let right = band(rw - e - e / 2, rw - e / 2, qh, rh - qh);
    let top = band(q, rw - q, eh / 2, eh + eh / 2);
    let bottom = band(q, rw - q, rh - eh - eh / 2, rh - eh / 2);
    let rg = |v: [f64; 3]| v[0] / v[1].max(1.0e-6);
    let contrast = |a: [f64; 3], b: [f64; 3]| {
        let k = rg(a) / rg(b);
        k.max(1.0 / k)
    };
    let across_columns = contrast(left, right);
    let across_rows = contrast(top, bottom);
    println!(
        "#154 glass shadow: left {left:.0?} right {right:.0?} top {top:.0?} bottom {bottom:.0?} cd/m2; red/green contrast {across_columns:.2} (columns), {across_rows:.2} (rows)"
    );
    // The pane runs from red (linear 0.8 / 0.1) to green. Near its edges the colours drawn are
    // within an eighth of pure red and pure green, so the red/green ratio of the shadow differs by
    // about 20 times between the two edges. One flat colour per triangle (each the mean of its
    // corners, red-red-green and red-green-green) gives at most about 3.7.
    assert!(
        across_columns.max(across_rows) > 8.0,
        "one side of the shadow is red and the other green (contrast {across_columns:.2} / {across_rows:.2})"
    );
}
