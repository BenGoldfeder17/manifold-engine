//! Issue #158: the line primitive on the GPU. A line a third of a traced pixel wide, built with
//! `LineBuilder`, is a continuous line in a default shot in both shading models (where the same
//! wire built as a tube is dotted), and in physical shading it is drawn fainter than a line one
//! pixel wide, as its coverage says; its shadow is its true size, not its proxy's.

use manifold_assets::gltf_mesh::{MeshImportOptions, MeshOrigin};
use manifold_assets::{
    AssetRegistry, CoordSpace, LINE_PROXY_FIT, LineBuilder, MeshAsset, MeshNode, MeshPart, MeshPlacement, PartBuilder,
    TRI_FLAG_LINE,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode, ev100_to_exposure,
    light_shader_source_for, pixel_footprint,
};

const W: u32 = 640;
const H: u32 = 360;
const FOV_Y: f32 = std::f32::consts::FRAC_PI_3;
/// Distance from the camera to the wire, in cells (4 m).
const DIST: f32 = 2.0;
const ENDS: [[f32; 3]; 2] = [[0.5, 0.1, 0.62], [0.5, 0.9, 0.70]];

enum Kind {
    Tube,
    Line,
}

fn asset(id: &str, part: MeshPart) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
}

struct Shot {
    /// Share of the wire's columns in which it is missing (under a quarter of its usual contrast).
    gaps: f32,
    /// Its usual (90th percentile) contrast over the background, 0..1 in the 8-bit output.
    contrast: f32,
}

/// A slightly slanted, glowing wire of `radius` across a dark room, 2 cells from the camera, in a
/// default shot (the `quality` preset, TSR and RCAS, 4 frames), as in `issue_158_thin_wire.rs`.
fn shoot(ctx: &GpuContext, kind: Kind, radius: f32, shading: ShadingModel) -> Shot {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let (cam_cell, wire_cell) = (room.at(0, 0), room.at(2, 0));
    let colour = [0.6, 0.6, 0.6, 1.0];
    let part = match kind {
        Kind::Tube => {
            let mut pb = PartBuilder::new(0);
            pb.add_wire(&ENDS, radius, colour, 0.9, 0.5);
            pb.finish()
        }
        Kind::Line => {
            let mut lb = LineBuilder::new(0);
            assert_eq!(lb.add_line(&ENDS, radius, colour, 0.9, 0.5), 8);
            lb.finish()
        }
    };
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset("wire", part), false).unwrap();
    let placements =
        [MeshPlacement { mesh_id: "wire", pose: Pose::new(wire_cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &placements);
    let cfg = RenderConfig {
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::Quality,
        output_size: (W, H),
        shading,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.05)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let camera =
        Camera { cell: cam_cell, pos: [0.5, 0.5, 0.66], yaw: 0.0, pitch: 0.0, fov_y: FOV_Y, ..Camera::default() };
    let rgba = render_frames(ctx, &mut r, 4, |reset| FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    let luma = |x: u32, y: u32| {
        let o = ((y * W + x) * 4) as usize;
        (0.2126 * rgba[o] as f32 + 0.7152 * rgba[o + 1] as f32 + 0.0722 * rgba[o + 2] as f32) / 255.0
    };
    let half_span = 0.36 / (DIST * (FOV_Y * 0.5).tan() * (W as f32 / H as f32));
    let (x0, x1) = (((0.5 - half_span * 0.5) * W as f32) as u32, ((0.5 + half_span * 0.5) * W as f32) as u32);
    let mut signal: Vec<f32> = Vec::new();
    for x in x0..x1 {
        let mut band: Vec<f32> = (H * 2 / 5..H * 3 / 5).map(|y| luma(x, y)).collect();
        band.sort_by(f32::total_cmp);
        signal.push(band[band.len() - 1] - band[band.len() / 2]);
    }
    let mut sorted = signal.clone();
    sorted.sort_by(f32::total_cmp);
    let usual = sorted[sorted.len() * 9 / 10];
    assert!(usual > 0.02, "the wire must be visible somewhere (contrast {usual})");
    let gaps = signal.iter().filter(|s| **s < usual * 0.25).count() as f32 / signal.len() as f32;
    Shot { gaps, contrast: usual }
}

#[test]
fn the_shader_constants_are_the_rust_ones() {
    let _gpu = crate::gpu_lock();
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let init = |name: &str| {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("WGSL constant {name} missing"));
        module.global_expressions[c.init].clone()
    };
    assert!(matches!(init("TRI_FLAG_LINE"), naga::Expression::Literal(naga::Literal::U32(v)) if v == TRI_FLAG_LINE));
    assert!(matches!(init("LINE_PROXY_FIT"), naga::Expression::Literal(naga::Literal::F32(v)) if v == LINE_PROXY_FIT));
}

#[test]
fn a_sub_pixel_line_is_continuous_and_as_faint_as_its_coverage() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_sub_pixel_line_is_continuous") else { return };
    let traced_rows = (H as f32 * QualityPreset::Quality.render_scale()).round() as u32;
    let pixel = pixel_footprint(DIST, FOV_Y, traced_rows);
    // A third of a traced pixel across, as the dotted wire of `issue_158_thin_wire.rs`.
    let thin = pixel / 6.0;
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let tube = shoot(&ctx, Kind::Tube, thin, shading);
        let line = shoot(&ctx, Kind::Line, thin, shading);
        let full = shoot(&ctx, Kind::Line, pixel, shading);
        println!(
            "#158 {shading:?}, default shot, wire {DIST} cells away, a third of a traced pixel across: tube {:.0} % of columns missing (contrast {:.3}); line {:.0} % (contrast {:.3}); a line one pixel across {:.0} % (contrast {:.3})",
            tube.gaps * 100.0,
            tube.contrast,
            line.gaps * 100.0,
            line.contrast,
            full.gaps * 100.0,
            full.contrast,
        );
        assert!(tube.gaps > 0.15, "{shading:?}: the tube is dotted ({})", tube.gaps);
        assert!(line.gaps < 0.05, "{shading:?}: the line is continuous ({})", line.gaps);
        assert!(full.gaps < 0.05, "{shading:?}: a pixel-wide line is continuous ({})", full.gaps);
        if shading == ShadingModel::Physical {
            assert!(
                line.contrast < 0.75 * full.contrast && line.contrast > 0.1 * full.contrast,
                "physical: the thin line is drawn by its coverage, fainter than a pixel-wide one ({} vs {})",
                line.contrast,
                full.contrast
            );
        }
    }
}

/// Mean linear luminance (cd/m2) of a strip of the floor beside the line's true shadow but under
/// its proxy prism, with the sun straight above; `with_line` false renders the floor alone.
fn floor_beside_line(ctx: &GpuContext, with_line: bool) -> f32 {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, false, 0);
    wb.open_boundary(&room);
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [0.0, 0.0, 1.0],
        sun_color: [1.0; 3],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue158_line_shadow".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cell = room.at(1, 1);
    // A 2 mm line 0.3 cells above the floor whose proxy is half a cell wide.
    let mut lb = LineBuilder::new(0);
    lb.set_max_width(0.5);
    lb.add_line(&[[0.0, 0.5, 0.3], [1.0, 0.5, 0.3]], 0.001, [0.5, 0.5, 0.5, 1.0], 0.9, 0.0);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset("line", lb.finish()), false).unwrap();
    let placements = [MeshPlacement { mesh_id: "line", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, if with_line { &placements[..] } else { &[] });
    let (w, h) = (128u32, 72u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 14.0;
    // Looking straight down at the floor 0.15 cells to the side of the line.
    let camera = Camera { cell, pos: [0.5, 0.65, 0.9], yaw: 0.0, pitch: -1.5, ..Camera::default() };
    let _ = render_frames(ctx, &mut r, 4, |reset| FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&frame),
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(ctx, &r);
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(ev100);
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (rh / 2 - 4)..(rh / 2 + 4) {
        for x in (rw / 2 - 4)..(rw / 2 + 4) {
            let c = lin[(y * rw + x) as usize];
            sum += f64::from(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / f64::from(p_exp);
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

#[test]
fn a_line_casts_its_true_shadow_not_its_proxys() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_line_casts_its_true_shadow_not_its_proxys") else { return };
    let bare = floor_beside_line(&ctx, false);
    let beside = floor_beside_line(&ctx, true);
    println!(
        "#158 floor 0.15 cells beside a 2 mm line under a half-cell-wide proxy: {beside:.1} cd/m2, bare floor {bare:.1}"
    );
    assert!(bare > 0.0);
    assert!((beside / bare - 1.0).abs() < 0.03, "the proxy casts no shadow ({beside} vs {bare})");
}
