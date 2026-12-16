//! R34 tests: exhaustive single-pass Weighted Reservoir Sampling (RIS) over baked luminaires and
//! dynamic lights (Point / Sphere / Rect / Disc), shadowed dynamic lights in JOB_LIGHT0/JOB_LIGHT1,
//! soft penumbrae for area emitters, and probe-pass dynamic light shadows.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshNode, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, rel_error, renderer_for,
};
use manifold_render::{
    Denoise, DynamicLightInput, FrameScene, LightShape, LightUnits, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};

const OVERRIDE_MAT: u8 = 200;

fn neutral_matte_override(albedo_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn region_mean_rgb(pixels: &[[f32; 4]], w: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let n = f64::from(rw * rh);
    for y in y0..(y0 + rh) {
        for x in x0..(x0 + rw) {
            let p = pixels[(y * w + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
        }
    }
    [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32]
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn build_opaque_box(id: &str, sx: f32, sy: f32, sz: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-sx * 0.5, -sy * 0.5, 0.0], [sx * 0.5, sy * 0.5, sz], [0.5, 0.5, 0.5, 1.0], 0.9, 0.0);
    let root = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        root,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        sz,
    )
}

/// Test 1: RIS sum accuracy — 4 mixed local lights (baked ceiling luminaire + Point + Rect + Spot)
/// rendered together over 64 frames match the sum of individual single-light renders within 3% at
/// both High (1 RIS pick) and Ultra (2 RIS picks).
#[test]
fn ris_four_mixed_lights_match_sum_of_single_renders_within_3_percent() {
    let Some(ctx) = physical_context_or_skip("r34_ris_sum_accuracy") else { return };

    let ev100 = 8.0;
    let p_exp = ev100_to_exposure(ev100);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, neutral_matte_override(188)).unwrap();

    let render_combo = |with_luminaire: bool, dyn_lights: &[DynamicLightInput], quality: RayQuality| -> [f32; 3] {
        let mut wb = WorldBuilder::new();
        let room = wb.euclidean_room(1, 1, 0.0, 2.2, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
        let c0 = room.at(0, 0);
        if with_luminaire {
            wb.cell_mut(c0).light = Light::On;
        }
        let world = wb.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let baked = bake(&world, &BakeConfig::default());
        let gpu_cells = pack_cells(&world, &baked);

        let camera =
            Camera { cell: c0, pos: [0.5, 0.5, 0.5], yaw: 0.0, pitch: -89.0f32.to_radians(), ..Camera::default() };
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            shading: ShadingModel::Physical,
            denoise: Denoise::Raw,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

        let frames = 64u32;
        let post = manual_exposure(ev100);
        let mut sum = [0.0f64; 3];
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                dynamic_lights: dyn_lights,
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            let (rw, rh) = r.render_size();
            let m = region_mean_rgb(&lin, rw, rw / 2 - 12, rh / 2 - 12, 24, 24);
            for ch in 0..3 {
                sum[ch] += f64::from(m[ch]);
            }
        }
        [
            (sum[0] / f64::from(frames)) as f32 / p_exp,
            (sum[1] / f64::from(frames)) as f32 / p_exp,
            (sum[2] / f64::from(frames)) as f32 / p_exp,
        ]
    };

    let d_point = DynamicLightInput {
        cell: 0,
        pos: [0.25, 0.50, 1.5],
        color: [1.0, 0.25, 0.15],
        intensity: 900.0,
        radius: 8.0,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let d_rect = DynamicLightInput {
        cell: 0,
        pos: [0.75, 0.50, 1.7],
        color: [0.20, 1.0, 0.30],
        intensity: 3200.0,
        radius: 8.0,
        spot_dir: [0.0, 0.0, -1.0],
        shape: LightShape::Rect,
        units: LightUnits::Lumens,
        half_size: [0.18, 0.14],
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let d_spot = DynamicLightInput {
        cell: 0,
        pos: [0.50, 0.72, 1.8],
        color: [0.20, 0.45, 1.0],
        intensity: 1400.0,
        radius: 8.0,
        spot_dir: [0.0, -0.12, -0.99277],
        spot_cos: 0.65,
        shape: LightShape::Disc,
        units: LightUnits::Candela,
        half_size: [0.10, 0.10],
        casts_shadow: true,
        ..DynamicLightInput::default()
    };

    // High (1 RIS pick/frame): compare sum of 4 single-light renders against all-4 combined render.
    let s_lum = render_combo(true, &[], RayQuality::High);
    let s_pt = render_combo(false, &[d_point], RayQuality::High);
    let s_rect = render_combo(false, &[d_rect], RayQuality::High);
    let s_spot = render_combo(false, &[d_spot], RayQuality::High);
    let expected_sum = [
        s_lum[0] + s_pt[0] + s_rect[0] + s_spot[0],
        s_lum[1] + s_pt[1] + s_rect[1] + s_spot[1],
        s_lum[2] + s_pt[2] + s_rect[2] + s_spot[2],
    ];
    let combined_high = render_combo(true, &[d_point, d_rect, d_spot], RayQuality::High);

    eprintln!(
        "R34 RIS High: expected_sum={expected_sum:?} (L={:.2}), combined={combined_high:?} (L={:.2}), rel_L={:.4}",
        luma(expected_sum),
        luma(combined_high),
        rel_error(luma(combined_high), luma(expected_sum)),
    );
    assert!(
        rel_error(luma(combined_high), luma(expected_sum)) <= 0.03,
        "High RIS combined luminance differs from sum of singles by > 3%: got={combined_high:?} vs sum={expected_sum:?}"
    );
    for ch in 0..3 {
        assert!(
            rel_error(combined_high[ch], expected_sum[ch]) <= 0.03,
            "High RIS ch {ch} differs by > 3%: got={:.4} vs sum={:.4}",
            combined_high[ch],
            expected_sum[ch]
        );
    }

    // Ultra (2 RIS picks/frame, JOB_LIGHT0 + JOB_LIGHT1, GI disabled via 0-albedo walls? Use Ultra
    // singles too so any 1-bounce GI sums linearly!).
    let u_lum = render_combo(true, &[], RayQuality::Ultra);
    let u_pt = render_combo(false, &[d_point], RayQuality::Ultra);
    let u_rect = render_combo(false, &[d_rect], RayQuality::Ultra);
    let u_spot = render_combo(false, &[d_spot], RayQuality::Ultra);
    let expected_ultra = [
        u_lum[0] + u_pt[0] + u_rect[0] + u_spot[0],
        u_lum[1] + u_pt[1] + u_rect[1] + u_spot[1],
        u_lum[2] + u_pt[2] + u_rect[2] + u_spot[2],
    ];
    let combined_ultra = render_combo(true, &[d_point, d_rect, d_spot], RayQuality::Ultra);
    eprintln!(
        "R34 RIS Ultra: expected_sum={expected_ultra:?} (L={:.2}), combined={combined_ultra:?} (L={:.2}), rel_L={:.4}",
        luma(expected_ultra),
        luma(combined_ultra),
        rel_error(luma(combined_ultra), luma(expected_ultra)),
    );
    assert!(
        rel_error(luma(combined_ultra), luma(expected_ultra)) <= 0.03,
        "Ultra RIS combined luminance differs from sum of singles by > 3%: got={combined_ultra:?} vs sum={expected_ultra:?}"
    );
}

/// Test 2: Dynamic lights with `casts_shadow: true` cast real shadows behind an opaque occluder
/// mesh, `casts_shadow: false` disables shadowing, and sized Rect/Sphere area lights produce a
/// wider soft penumbra than a point light.
#[test]
fn shadowed_dynamic_lights_cast_crisp_point_and_soft_area_shadows() {
    let Some(ctx) = physical_context_or_skip("r34_shadowed_dynamic_lights") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 1, 0.0, 2.2, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, neutral_matte_override(188)).unwrap();
    // Horizontal opaque floating blocker plate above cell 1's left half (`x in [0.05..0.50]` at z = 0.85)
    // so a light at z = 1.8 casts a clean shadow edge across the middle of cell 1's floor (`x = 0.5`).
    reg.add_mesh(build_opaque_box("blocker", 0.45, 0.90, 0.06), false).unwrap();
    let placement = MeshPlacement {
        mesh_id: "blocker",
        pose: Pose::new(room.at(1, 0), 0.275, 0.5, 0.0),
        z_offset: 0.85,
        scale: 1.0,
        ..MeshPlacement::default()
    };
    let mesh_frame = reg.build_gpu_frame(&world, &[placement]);

    // Camera positioned at z = 0.55 (BELOW the blocker!) looking straight down at cell 1's floor
    // so the camera sees the floor across the entire shadow boundary (`x` runs top-to-bottom or left-to-right).
    // With yaw = 0 (+X forward), screen-right is -Y and screen-up is +X when pitched near -90 deg.
    // Use yaw = +PI/2 (+Y forward) so screen-right is +X (lit) and screen-left is -X (shadowed).
    let camera = Camera {
        cell: room.at(1, 0),
        pos: [0.50, 0.50, 0.55],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -89.0f32.to_radians(),
        ..Camera::default()
    };

    let render_floor = |light: DynamicLightInput, frames: u32| -> (Vec<[f32; 4]>, u32, u32) {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (160, 90),
            shading: ShadingModel::Physical,
            denoise: Denoise::Raw,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(7.0);
        let (rw, rh) = r.render_size();
        let mut accum = vec![[0.0f64; 4]; (rw * rh) as usize];
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                meshes: Some(&mesh_frame),
                dynamic_lights: &[light],
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            for (dst, src) in accum.iter_mut().zip(&lin) {
                for ch in 0..3 {
                    dst[ch] += f64::from(src[ch]);
                }
            }
        }
        let avg = accum
            .into_iter()
            .map(|p| {
                [
                    (p[0] / f64::from(frames)) as f32,
                    (p[1] / f64::from(frames)) as f32,
                    (p[2] / f64::from(frames)) as f32,
                    1.0,
                ]
            })
            .collect();
        (avg, rw, rh)
    };

    // 1. Shadowed point light: sharp shadow on left (-X) vs bright lit floor on right (+X).
    let pt_shadowed = DynamicLightInput {
        cell: room.at(1, 0),
        pos: [0.50, 0.50, 1.80],
        color: [1.0, 1.0, 1.0],
        intensity: 1500.0,
        radius: 8.0,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let (img_pt, rw, rh) = render_floor(pt_shadowed, 8);
    let left_pt = luma(region_mean_rgb(&img_pt, rw, 8, rh / 2 - 8, 24, 16));
    let right_pt = luma(region_mean_rgb(&img_pt, rw, rw - 32, rh / 2 - 8, 24, 16));
    assert!(
        right_pt > left_pt * 15.0 + 0.02,
        "shadowed point light must cast deep shadow under blocker: left={left_pt:.5}, right={right_pt:.5}"
    );

    // 2. Unshadowed point light (`casts_shadow: false`): blocker casts NO shadow.
    let pt_unshadowed = DynamicLightInput { casts_shadow: false, ..pt_shadowed };
    let (img_unshad, _, _) = render_floor(pt_unshadowed, 4);
    let left_unshad = luma(region_mean_rgb(&img_unshad, rw, 8, rh / 2 - 8, 24, 16));
    let right_unshad = luma(region_mean_rgb(&img_unshad, rw, rw - 32, rh / 2 - 8, 24, 16));
    assert!(
        rel_error(left_unshad, right_unshad) <= 0.15,
        "casts_shadow=false light must stay unshadowed: left={left_unshad:.5}, right={right_unshad:.5}"
    );

    // 3. Large Rect area light vs Point light: count intermediate penumbra columns along the middle row.
    let rect_shadowed = DynamicLightInput {
        cell: room.at(1, 0),
        pos: [0.50, 0.50, 1.80],
        color: [1.0, 1.0, 1.0],
        intensity: 1500.0,
        radius: 8.0,
        spot_dir: [0.0, 0.0, -1.0],
        shape: LightShape::Rect,
        units: LightUnits::Candela,
        half_size: [0.38, 0.25],
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let (img_rect, _, _) = render_floor(rect_shadowed, 64);

    let count_penumbra_cols = |img: &[[f32; 4]], lit_ref: f32| -> usize {
        let mut cols = 0usize;
        for x in 0..rw {
            let mut col_sum = 0.0f32;
            for y in (rh / 2 - 6)..(rh / 2 + 6) {
                let p = img[(y * rw + x) as usize];
                col_sum += luma([p[0], p[1], p[2]]);
            }
            let mean_col = col_sum / 12.0;
            if mean_col > lit_ref * 0.12 && mean_col < lit_ref * 0.88 {
                cols += 1;
            }
        }
        cols
    };

    let pen_pt = count_penumbra_cols(&img_pt, right_pt);
    let right_rect = luma(region_mean_rgb(&img_rect, rw, rw - 24, rh / 2 - 8, 16, 16));
    let pen_rect = count_penumbra_cols(&img_rect, right_rect);
    eprintln!(
        "R34 penumbra width (cols): point={pen_pt}, rect={pen_rect} (lit_pt={right_pt:.4}, lit_rect={right_rect:.4})"
    );
    assert!(
        pen_rect >= pen_pt + 10,
        "large Rect area light must produce a wider soft penumbra than a point light: rect={pen_rect}, point={pen_pt}"
    );

    // 4. Sphere area light also casts a real shadow with soft penumbra.
    let sphere_shadowed = DynamicLightInput { shape: LightShape::Sphere, half_size: [0.30, 0.0], ..pt_shadowed };
    let (img_sph, _, _) = render_floor(sphere_shadowed, 64);
    let left_sph = luma(region_mean_rgb(&img_sph, rw, 4, rh / 2 - 8, 12, 16));
    let right_sph = luma(region_mean_rgb(&img_sph, rw, rw - 20, rh / 2 - 8, 12, 16));
    let pen_sph = count_penumbra_cols(&img_sph, right_sph);
    assert!(
        right_sph > left_sph * 3.0 && pen_sph >= pen_pt + 6,
        "Sphere light must cast shadow + soft penumbra: left={left_sph:.4}, right={right_sph:.4}, pen={pen_sph} vs pt={pen_pt}"
    );
}

/// Test 3: Probes pick up dynamic spotlights/point lights via `pick_local_light_ris` AND shadow them
/// with the probe pass's chained `PROBE_JOB_LIGHT` shadow ray.
#[test]
fn probes_receive_and_shadow_dynamic_lights() {
    let Some(ctx) = physical_context_or_skip("r34_probes_dynamic_lights") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(1, 1, 0.0, 2.2, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
    let c0 = room.at(0, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, neutral_matte_override(200)).unwrap();
    // Large opaque baffle cutting off the light at z = 1.9 from the lower half of the room when present.
    reg.add_mesh(build_opaque_box("baffle", 0.92, 0.92, 0.08), false).unwrap();
    let baffle_placement = MeshPlacement {
        mesh_id: "baffle",
        pose: Pose::new(c0, 0.5, 0.5, 0.0),
        z_offset: 1.4,
        scale: 1.0,
        ..MeshPlacement::default()
    };
    let baffle_frame = reg.build_gpu_frame(&world, &[baffle_placement]);

    let spot = DynamicLightInput {
        cell: c0,
        pos: [0.5, 0.5, 1.9],
        color: [1.0, 0.9, 0.75],
        intensity: 6000.0,
        radius: 8.0,
        spot_dir: [0.0, 0.0, -1.0],
        spot_cos: 0.3,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };

    let camera = Camera { cell: c0, pos: [0.5, 0.5, 0.5], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let measure_lower_probes = |lights: &[DynamicLightInput], meshes: Option<&manifold_assets::MeshGpuFrame>| -> f32 {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (64, 36),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(8.0);
        for f_idx in 0..24u32 {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                meshes,
                dynamic_lights: lights,
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
        // Average SH DC luminance across the bottom layer of probes (probes 0..4, below z = 1.4 baffle).
        let mut sum = 0.0f32;
        for p in 0..4u32 {
            let data = atlas.probe(c0, p);
            let rgb = [data[0][0].max(0.0), data[1][0].max(0.0), data[2][0].max(0.0)];
            sum += luma(rgb);
        }
        sum / 4.0
    };

    let dc_dark = measure_lower_probes(&[], None);
    let dc_lit = measure_lower_probes(&[spot], None);
    let dc_shadowed = measure_lower_probes(&[spot], Some(&baffle_frame));
    eprintln!("R34 probes SH DC: dark={dc_dark:.5}, lit={dc_lit:.5}, shadowed={dc_shadowed:.5}");

    assert!(dc_dark < 1e-4, "unlit room probes should be dark: {dc_dark}");
    assert!(dc_lit > 0.05, "dynamic light must illuminate probes in dark room: {dc_lit}");
    assert!(
        dc_lit > dc_shadowed * 3.0,
        "opaque baffle between dynamic light and floor must shadow probe illumination: lit={dc_lit:.5} vs shadowed={dc_shadowed:.5}"
    );
}
