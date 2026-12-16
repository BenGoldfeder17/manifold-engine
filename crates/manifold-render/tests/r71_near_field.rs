//! GPU and CPU tests for R71: near-field indirect ray at High/Ultra with probe L1 SH control
//! variate (`E_probe(n) + pi * (L_hit - L_probe(w))`), contact shadows vs the CPU path-traced
//! reference, noise-free far-field sky floor, and quality gating.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshNode, MeshPlacement, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Plane, Pose, SkySettings};
use manifold_render::reference::{
    CAPTURE_FACE_SIZE, EngineUnits, GPU_PRIMARY_RANGE, PixelFilter, RefCamera, RefConfig, RefCrop, RefEnvironment,
    RefPose, capture_sky_gpu, ref_scene_from_pose, render_reference,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, EV100_UNITY, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, light_shader_source_for, probe_shader_source,
};
use std::f32::consts::TAU;

const FLOOR_MAT: u8 = 200;
const WALL_MAT: u8 = 201;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_byte(lin: f32) -> u8 {
    (srgb_oetf(lin) * 255.0).round() as u8
}

fn flat_override(lin_alb: f32, rough: f32) -> MaterialOverride {
    let b = srgb_byte(lin_alb);
    let rb = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [b, b, b, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rb, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn phys_cfg(quality: RayQuality, size: (u32, u32), denoise: Denoise) -> RenderConfig {
    RenderConfig {
        quality,
        denoise,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

/// Test 1: `probe_radiance_dir` and `probe_sh_radiance_ch` validate in light & probe modules,
/// and L1 SH radiance integrates over the cosine hemisphere to exact `E_probe(n)`.
#[test]
fn probe_sh_radiance_integrates_to_irradiance() {
    for (name, src) in [
        ("light:physical", light_shader_source_for(ShadingModel::Physical)),
        ("probe", probe_shader_source()),
    ] {
        assert!(src.contains("fn probe_radiance_dir("), "{name} missing probe_radiance_dir");
        assert!(src.contains("fn probe_sh_radiance_ch("), "{name} missing probe_sh_radiance_ch");
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("validate {name}: {e:?}"));
    }

    // Verify exact identity: integral_{n.w > 0} L_probe(w) * (n.w) dw == E_probe(n)
    // for non-negative L1 SH fields using the exact shader constants.
    const Y0: f64 = 0.282_095;
    const Y1: f64 = 0.488_603;
    const SCALE: f64 = 0.015_625;

    let sh_irradiance = |sh: [f64; 4], n: [f64; 3]| -> f64 {
        let dot = sh[1] * n[0] + sh[2] * n[1] + sh[3] * n[2];
        ((std::f64::consts::PI * Y0 * sh[0] + (2.0 * std::f64::consts::PI / 3.0) * Y1 * dot) / SCALE).max(0.0)
    };
    let sh_radiance = |sh: [f64; 4], w: [f64; 3]| -> f64 {
        let dot = sh[1] * w[0] + sh[2] * w[1] + sh[3] * w[2];
        ((Y0 * sh[0] + Y1 * dot) / SCALE).max(0.0)
    };

    // Case A: Uniform sky L = 120 cd/m2; Case B: Upper-hemisphere sky L = 100 for z > 0, 0 below;
    // Case C: Tilted non-negative L1 lobe L(w) = 50 + 30 * w.x + 20 * w.z.
    let cases = [
        ("uniform", [SCALE * 4.0 * std::f64::consts::PI * Y0 * 120.0, 0.0, 0.0, 0.0]),
        (
            "upper_hemi",
            [
                SCALE * 2.0 * std::f64::consts::PI * Y0 * 100.0,
                0.0,
                0.0,
                SCALE * std::f64::consts::PI * Y1 * 100.0,
            ],
        ),
        (
            "tilted_l1",
            [
                SCALE * 4.0 * std::f64::consts::PI * Y0 * 50.0,
                SCALE * (4.0 * std::f64::consts::PI / 3.0) * Y1 * 30.0,
                0.0,
                SCALE * (4.0 * std::f64::consts::PI / 3.0) * Y1 * 20.0,
            ],
        ),
    ];

    let n = [0.0f64, 0.0, 1.0];
    let n_theta = 256usize;
    let n_phi = 256usize;
    let d_cos = 1.0 / n_theta as f64;
    let d_phi = f64::from(TAU) / n_phi as f64;

    for (label, sh) in cases {
        let e_exact = sh_irradiance(sh, n);
        let mut e_quad = 0.0f64;
        for it in 0..n_theta {
            let cos_t = (it as f64 + 0.5) * d_cos;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            for ip in 0..n_phi {
                let phi = (ip as f64 + 0.5) * d_phi;
                let w = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
                e_quad += sh_radiance(sh, w) * cos_t * d_cos * d_phi;
            }
        }
        let rel = (e_quad - e_exact).abs() / e_exact.max(1.0e-9);
        assert!(rel < 1.0e-3, "{label}: quad={e_quad:.6} != exact={e_exact:.6} (rel={rel:.6})");
    }
}

/// Test 2: A 0.15-cell box resting on an open-sky floor casts a crisp contact shadow at
/// `RayQuality::High` whose contact-to-open luminance ratio matches the R74 CPU path-traced
/// reference within 15%.
#[test]
fn contact_shadow_box_at_high_matches_reference() {
    let Some(ctx) = physical_context_or_skip("contact_shadow_box_at_high_matches_reference") else { return };

    // 7x7 open-sky courtyard with a solid wall on the east boundary (x = 7, height 10 cells)
    // blocking a 35-deg sun so the centre cell (3, 3) sits in pure sky shade while > 3 cells
    // from every wall (outside High's 2-cell near-field reach).
    let mut wb = WorldBuilder::new();
    let patch = wb.grid(7, 7);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).floor_mat = FLOOR_MAT;
        wb.cell_mut(c).wall_mat = WALL_MAT;
        wb.cell_mut(c).ceil_mat = mat::SKY;
    }
    wb.open_boundary(&patch);
    // Keep the east edge (x = 6, edge 0) as a solid wall blocking direct sun from +x.
    for y in 0..7u32 {
        let c = patch.at(6, y);
        wb.cell_mut(c).flags &= !manifold_core::consts::flag::OPEN_BOUNDARY_EDGE0;
        wb.set_kind(c, 0, EdgeKind::Wall);
    }
    let elev = 35.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "r71_contact_box".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    // 0.15-cell dark matte cube sitting on the floor in the centre cell (3, 3), slightly lifted
    // by 0.03 cells so the floor directly underneath and immediately beside it is visible to
    // the oblique camera and receives strong contact occlusion from the box.
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, flat_override(0.5, 1.0)).expect("floor override");
    reg.set_material_override(WALL_MAT, flat_override(0.4, 1.0)).expect("wall override");

    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.075, -0.075, 0.03], [0.075, 0.075, 0.18], [0.15, 0.15, 0.15, 1.0], 0.95, 0.0);
    let asset = MeshAsset::finish_full(
        "r71_contact_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.18,
    );
    reg.add_mesh(asset, false).expect("add contact box");
    let centre = patch.at(3, 3);
    let placements =
        [MeshPlacement { mesh_id: "r71_contact_box", pose: Pose::new(centre, 0.5, 0.5, 0.0), ..Default::default() }];
    let mesh_frame = reg.build_gpu_frame(&world, &placements);

    // Oblique view looking down at the box and its surrounding open floor in cell (3, 3).
    let cam = Camera {
        cell: centre,
        pos: [0.10, 0.50, 0.36],
        yaw: 0.0,
        pitch: -36.0f32.to_radians(),
        fov_y: 55.0f32.to_radians(),
        ..Camera::default()
    };
    let size = (160u32, 90u32);
    let post = manual_exposure(11.0);

    // 1. Render GPU at High (near-field control variate) and Low (probes only) after warmup.
    let measure_gpu = |quality: RayQuality| -> (Vec<[f32; 3]>, manifold_render::GBufferReadback) {
        let mut r = renderer_for(&ctx, phys_cfg(quality, size, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

        let warm_scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&mesh_frame),
            sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &warm_scene, 48), 48);

        let frames = 48usize;
        let (rw, rh) = r.render_size();
        let mut acc = vec![[0.0f64; 3]; (rw * rh) as usize];
        for f in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&mesh_frame),
                sky,
                fog_density: 0.0,
                post,
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            for (s, px) in acc.iter_mut().zip(&lin) {
                s[0] += f64::from(px[0]);
                s[1] += f64::from(px[1]);
                s[2] += f64::from(px[2]);
            }
        }
        let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mean: Vec<[f32; 3]> = acc
            .into_iter()
            .map(|s| {
                [
                    (s[0] / frames as f64) as f32,
                    (s[1] / frames as f64) as f32,
                    (s[2] / frames as f64) as f32,
                ]
            })
            .collect();
        (mean, gbuf)
    };

    let (gpu_high, gbuf) = measure_gpu(RayQuality::High);
    let (gpu_low, _) = measure_gpu(RayQuality::Low);

    // 2. Render R74 CPU path-traced reference on the exact same scene and captured GPU sky dome.
    let eq = capture_sky_gpu(&ctx, &sky, 0.0, CAPTURE_FACE_SIZE).expect("capture sky");
    let mut pose = RefPose::from_world(&world, &packed, &reg, cam);
    pose.sky = sky;
    pose.meshes = Some(&mesh_frame);
    let units = EngineUnits::default();
    let translated = ref_scene_from_pose(&pose, RefEnvironment::Equirect(eq), &units).expect("translate");
    let ref_cam = RefCamera::new(cam, size.0, size.1);
    let crop = RefCrop { x: 0, y: 0, w: size.0, h: size.1 };
    let ref_cfg = RefConfig {
        spp: 64,
        max_bounces: 3,
        primary_range: GPU_PRIMARY_RANGE,
        pixel_filter: PixelFilter::Centre,
        threads: 4,
        ..RefConfig::default()
    };
    let ref_img = render_reference(&translated.scene, &ref_cam, crop, &ref_cfg).expect("render_reference");

    // Partition floor pixels in centre cell into:
    // - contact zone: directly under or within 0.04 cells of the 0.15-cell box footprint
    //   (x in [0.385, 0.615], y in [0.385, 0.615])
    // - open floor: same cell (3, 3) at distance >= 0.25 cells from the box centre
    let (mut contact_high, mut open_high) = (0.0f64, 0.0f64);
    let (mut contact_low, mut open_low) = (0.0f64, 0.0f64);
    let (mut contact_ref, mut open_ref) = (0.0f64, 0.0f64);
    let (mut contact_n, mut open_n) = (0usize, 0usize);

    for (i, gs) in gbuf.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_FLOOR || gs.cell != centre {
            continue;
        }
        let dx = (gs.pos[0] - 0.5).abs();
        let dy = (gs.pos[1] - 0.5).abs();
        let d_inf = dx.max(dy);
        let l_h = f64::from(luma(gpu_high[i]));
        let l_l = f64::from(luma(gpu_low[i]));
        let l_r = f64::from(luma(ref_img.radiance[i]));
        assert!(l_h.is_finite() && l_h >= 0.0, "bad high px {i}: {l_h}");
        if d_inf <= 0.11 {
            contact_high += l_h;
            contact_low += l_l;
            contact_ref += l_r;
            contact_n += 1;
        } else if d_inf >= 0.28 && gs.pos[0] >= 0.12 && gs.pos[0] <= 0.88 && gs.pos[1] >= 0.12 && gs.pos[1] <= 0.88 {
            open_high += l_h;
            open_low += l_l;
            open_ref += l_r;
            open_n += 1;
        }
    }
    assert!(contact_n >= 40 && open_n >= 100, "too few floor samples: contact={contact_n}, open={open_n}");

    let ratio_high = (contact_high / contact_n as f64) / (open_high / open_n as f64).max(1.0e-12);
    let ratio_low = (contact_low / contact_n as f64) / (open_low / open_n as f64).max(1.0e-12);
    let ratio_ref = (contact_ref / contact_n as f64) / (open_ref / open_n as f64).max(1.0e-12);
    let rel_err = (ratio_high - ratio_ref).abs() / ratio_ref.max(1.0e-9);

    eprintln!(
        "R71 contact shadow (n_contact={contact_n}, n_open={open_n}): \
         ratio_high={ratio_high:.4}, ratio_ref={ratio_ref:.4} (rel={:.2}%), ratio_low={ratio_low:.4}",
        rel_err * 100.0
    );
    assert!(ratio_high < 0.78, "High contact zone not clearly darkened under/next to box: ratio_high={ratio_high:.4}");
    assert!(
        ratio_high < ratio_low - 0.10,
        "High ({ratio_high:.4}) did not add strong contact occlusion over probe-only Low ({ratio_low:.4})"
    );
    assert!(
        rel_err <= 0.15,
        "High contact ratio {ratio_high:.4} differs from CPU reference {ratio_ref:.4} by {:.2}% (> 15%)",
        rel_err * 100.0
    );
}

/// Test 3: Open floor with no nearby occluders stays close to `E_probe(n)` with very low
/// single-frame pixel variance (near-field rays escape and return noise-free probe irradiance).
#[test]
fn open_floor_matches_probe_with_low_variance() {
    let Some(ctx) = physical_context_or_skip("open_floor_matches_probe_with_low_variance") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(7, 7);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).floor_mat = FLOOR_MAT;
        wb.cell_mut(c).wall_mat = WALL_MAT;
        wb.cell_mut(c).ceil_mat = mat::SKY;
    }
    wb.open_boundary(&patch);
    let sky = SkySettings { enabled: true, sun_illuminance_lux: 100_000.0, ..SkySettings::default() };
    let world = wb.finish(LevelMeta {
        name: "r71_open_floor".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, flat_override(0.5, 1.0)).expect("floor");
    reg.set_material_override(WALL_MAT, flat_override(0.4, 1.0)).expect("wall");

    let centre = patch.at(3, 3);
    let cam =
        Camera { cell: centre, pos: [0.5, 0.5, 0.9], yaw: 0.0, pitch: -85.0f32.to_radians(), ..Camera::default() };
    let post = manual_exposure(12.0);
    let size = (128u32, 72u32);

    let capture_single_diff = |quality: RayQuality| -> (f64, f64, usize) {
        let mut r = renderer_for(&ctx, phys_cfg(quality, size, Denoise::Raw));
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post,
            reset_history: true,
            ..FrameScene::default()
        };
        assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 48), 48);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let lt = read_light_targets(&ctx, &r);

        let mut vals = Vec::new();
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf == GBufferSample::SURF_FLOOR
                && gs.cell == centre
                && (0.25..=0.75).contains(&gs.pos[0])
                && (0.25..=0.75).contains(&gs.pos[1])
            {
                vals.push(f64::from(luma([lt.diff[i][0], lt.diff[i][1], lt.diff[i][2]])));
            }
        }
        let n = vals.len();
        let mean = vals.iter().sum::<f64>() / n.max(1) as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n.max(1) as f64;
        let cv = var.sqrt() / mean.max(1.0e-12);
        (mean, cv, n)
    };

    let (mean_low, cv_low, n_low) = capture_single_diff(RayQuality::Low);
    let (mean_high, cv_high, n_high) = capture_single_diff(RayQuality::High);
    assert!(n_low >= 100 && n_high >= 100, "too few centre floor samples: low={n_low}, high={n_high}");
    let rel_diff = (mean_high - mean_low).abs() / mean_low.max(1.0e-12);
    eprintln!(
        "R71 open floor: mean_low={mean_low:.4} (cv={cv_low:.4}), mean_high={mean_high:.4} (cv={cv_high:.4}), rel_diff={rel_diff:.4}"
    );
    assert!(mean_high > 0.0, "open floor diff must be positive");
    assert!(rel_diff <= 0.03, "High open floor drifted from probe E_probe(n): rel_diff={rel_diff:.4}");
    assert!(cv_high <= 0.02, "High open floor single-frame CV too noisy: cv_high={cv_high:.4}");
}

/// Test 4: WalkCost confirms job 6 runs at High and Ultra in physical mode and stays 0 at Low/Medium.
#[test]
fn quality_gating_and_walk_cost() {
    let Some(ctx) = physical_context_or_skip("quality_gating_and_walk_cost") else { return };

    let mut wb = WorldBuilder::new();
    let p = wb.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, false, 0);
    let world = wb.finish(LevelMeta {
        name: "r71_walk_cost".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let cam = Camera { cell: p.at(1, 1), pos: [0.5, 0.5, 1.0], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let measure_job6 = |quality: RayQuality| -> f64 {
        let mut cfg = phys_cfg(quality, (128, 72), Denoise::Raw);
        cfg.debug_view = DebugView::WalkCost;
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(EV100_UNITY),
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        r.read_walk_cost(&ctx.device, &ctx.queue).job_iterations[6]
    };

    let j6_off = measure_job6(RayQuality::Off);
    let j6_low = measure_job6(RayQuality::Low);
    let j6_high = measure_job6(RayQuality::High);
    let j6_ultra = measure_job6(RayQuality::Ultra);
    eprintln!("R71 WalkCost job 6: Off={j6_off:.3}, Low={j6_low:.3}, High={j6_high:.3}, Ultra={j6_ultra:.3}");
    assert_eq!(j6_off, 0.0, "Off should not cast job 6");
    assert_eq!(j6_low, 0.0, "Low should not cast job 6");
    assert!(j6_high > 0.5, "High should cast near-field job 6, got {j6_high}");
    assert!(j6_ultra > 0.5, "Ultra should cast near-field job 6, got {j6_ultra}");
}
