//! R33b tests: `Cell::light_profile`, 16-bit profile packing in `light_src[k]` bits 16..31,
//! 4096-B `LightProfiles` uniform (binding 27), lumens-weighted bake, physical-mode refusal of
//! worlds > 65,536 cells, quantitative custom luminaire illumination, and unified falloff.

use bytemuck::Zeroable;
use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{GpuCell, pack_cells, pack_light_src, unpack_light_src};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, NO_CELL, SkySettings};
use manifold_light::{BakeConfig, DEFAULT_LUMINAIRE_LUMENS, bake, bake_with_profiles};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, rel_error, renderer_for,
};
use manifold_render::{
    DEFAULT_PANEL_LUMENS, DynamicLightInput, FrameScene, LIGHT_PROFILE_FLAG_SCENE_TINT, LIGHT_PROFILE_FLAG_TWO_SIDED,
    LIGHT_PROFILES_BYTES, LightProfile, LightShape, LightUnits, MAX_LIGHT_PROFILES, MAX_SHADED_CELLS, RayQuality,
    RenderConfig, ShadingModel, UpscaleMode, check_physical_cell_count, ev100_to_exposure, light_shader_source_for,
    probe_shader_source,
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

#[test]
fn light_profiles_layout_and_light_src_packing() {
    assert_eq!(MAX_LIGHT_PROFILES, 64);
    assert_eq!(LIGHT_PROFILES_BYTES, 4096);

    for (label, src) in [
        ("light:physical", light_shader_source_for(ShadingModel::Physical)),
        ("probe", probe_shader_source()),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {label}: {e}"));
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (p_h, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("GpuLightProfile"))
            .unwrap_or_else(|| panic!("{label}: missing GpuLightProfile"));
        assert_eq!(layouter[p_h].size, 64, "{label}: GpuLightProfile must be 64 B");

        let (lp_h, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("LightProfiles"))
            .unwrap_or_else(|| panic!("{label}: missing LightProfiles"));
        assert_eq!(layouter[lp_h].size as u64, LIGHT_PROFILES_BYTES, "{label}: LightProfiles must be 4096 B");

        let wgsl_u32 = |name: &str| -> u32 {
            module
                .constants
                .iter()
                .find(|(_, c)| c.name.as_deref() == Some(name))
                .map(|(_, c)| match module.global_expressions[c.init] {
                    naga::Expression::Literal(naga::Literal::U32(v)) => v,
                    ref other => panic!("{label}: unexpected init for {name}: {other:?}"),
                })
                .unwrap_or_else(|| panic!("{label}: missing constant {name}"))
        };
        assert_eq!(wgsl_u32("LIGHT_PROFILE_COUNT"), MAX_LIGHT_PROFILES as u32);
        assert_eq!(wgsl_u32("LIGHT_PROFILE_FLAG_TWO_SIDED"), LIGHT_PROFILE_FLAG_TWO_SIDED);
        assert_eq!(wgsl_u32("LIGHT_PROFILE_FLAG_SCENE_TINT"), LIGHT_PROFILE_FLAG_SCENE_TINT);
    }

    // light_src bit packing round-trip, including NO_CELL and cell 65535 (0xFFFF).
    assert_eq!(pack_light_src(NO_CELL, 7), NO_CELL);
    assert_eq!(unpack_light_src(NO_CELL), None);
    for (cell, prof) in [(0u32, 0u16), (42, 3), (65_535, 0), (65_535, 63)] {
        let packed = pack_light_src(cell, prof);
        assert_ne!(packed, NO_CELL);
        assert_eq!(unpack_light_src(packed), Some((cell, prof)));
    }

    // Cell::light_profile defaults to 0 and round-trips through World JSON serde.
    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    let c1 = wb.add_cell();
    wb.cell_mut(c1).light_profile = 5;
    let w = wb.finish(LevelMeta::default());
    assert_eq!(w.cell(c0).light_profile, 0);
    assert_eq!(w.cell(c1).light_profile, 5);
    let json = w.to_json_string().unwrap();
    let rt = manifold_core::world::World::from_json_str(&json).unwrap();
    assert_eq!(rt.cell(c0).light_profile, 0);
    assert_eq!(rt.cell(c1).light_profile, 5);
}

#[test]
fn lumens_bake_ranks_brighter_profile_ahead_of_dim_profiles() {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    // Surround centre cell (1,1) with 5 lit neighbours (4 dim profile 1 + 1 bright profile 2 further away).
    let centre = room.at(1, 1);
    for &(x, y) in &[(0, 1), (2, 1), (1, 0), (1, 2)] {
        let c = wb.cell_mut(room.at(x, y));
        c.light = Light::On;
        c.light_profile = 1; // dim
    }
    let bright = room.at(0, 0);
    wb.cell_mut(bright).light = Light::On;
    wb.cell_mut(bright).light_profile = 2; // 20x brighter than profile 1
    let world = wb.finish(LevelMeta::default());

    let profile_lumens = [DEFAULT_LUMINAIRE_LUMENS, 200.0, 20_000.0];
    let baked = bake_with_profiles(&world, &BakeConfig::default(), &profile_lumens);
    let packed = pack_cells(&world, &baked);
    let centre_slots = packed[centre as usize].light_src;
    assert_eq!(
        unpack_light_src(centre_slots[0]),
        Some((bright, 2)),
        "brighter 20,000 lm luminaire must take slot 0 ahead of closer 200 lm luminaires: {centre_slots:?}"
    );
}

#[test]
fn physical_mode_refuses_worlds_over_65536_cells() {
    assert!(check_physical_cell_count(0).is_ok());
    assert!(check_physical_cell_count(MAX_SHADED_CELLS).is_ok());
    assert!(check_physical_cell_count(MAX_SHADED_CELLS + 1).is_err());

    let Some(ctx) = physical_context_or_skip("r33b_refuse_over_65536_cells") else { return };
    let oversized = vec![GpuCell::zeroed(); MAX_SHADED_CELLS + 1];

    let cfg_phys = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r_phys = renderer_for(&ctx, cfg_phys);
    let before = r_phys.uploaded_cell_count();
    let err = r_phys
        .try_upload_cells(&ctx.device, &ctx.queue, &oversized)
        .expect_err("physical mode must refuse > 65,536 cells");
    assert!(err.contains("65536"), "error should mention 65536 cell limit: {err}");
    assert_eq!(r_phys.uploaded_cell_count(), before, "failed try_upload_cells must not alter uploaded cell count");

    // Void `upload_cells` must also refuse and clear cell_count to 0 (never silently truncate).
    r_phys.upload_cells(&ctx.device, &ctx.queue, &oversized);
    assert_eq!(r_phys.uploaded_cell_count(), 0);

    // Stylised renderer that uploaded > 65,536 cells must refuse `prepare_physical`.
    let cfg_styl = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r_styl = renderer_for(&ctx, cfg_styl);
    r_styl.upload_cells(&ctx.device, &ctx.queue, &oversized);
    assert_eq!(r_styl.uploaded_cell_count() as usize, MAX_SHADED_CELLS + 1);
    let prep_err = r_styl
        .prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)
        .expect_err("prepare_physical must refuse when > 65,536 cells are uploaded");
    assert!(prep_err.contains("65536"), "prepare_physical error should mention 65536: {prep_err}");
}

#[test]
fn custom_luminaire_profile_changes_floor_illumination_quantitatively() {
    let Some(ctx) = physical_context_or_skip("r33b_custom_profile_quant") else { return };

    let ev100 = 5.0;
    let p_exp = ev100_to_exposure(ev100);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, neutral_matte_override(188)).unwrap();

    let render_profile = |profile_id: u16, profiles: &[LightProfile]| -> [f32; 3] {
        let mut wb = WorldBuilder::new();
        let room = wb.euclidean_room(1, 1, 0.0, 2.0, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
        let c0 = room.at(0, 0);
        wb.cell_mut(c0).light = Light::On;
        wb.cell_mut(c0).light_profile = profile_id;
        let world = wb.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let baked = bake(&world, &BakeConfig::default());
        let gpu_cells = pack_cells(&world, &baked);

        let camera =
            Camera { cell: c0, pos: [0.5, 0.5, 0.4], yaw: 0.0, pitch: -89.0f32.to_radians(), ..Camera::default() };
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_light_profiles(&ctx.queue, profiles);

        let frames = 16u32;
        let post = manual_exposure(ev100);
        let mut sum = [0.0f64; 3];
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            let (rw, rh) = r.render_size();
            let m = region_mean_rgb(&lin, rw, rw / 2 - 8, rh / 2 - 8, 16, 16);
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

    let warm_1x = LightProfile {
        color: [1.0, 0.4, 0.15],
        lumens: DEFAULT_PANEL_LUMENS,
        size: [0.70, 0.50],
        spot_cos: 0.0,
        two_sided: false,
    };
    let warm_2x = LightProfile { lumens: 2.0 * DEFAULT_PANEL_LUMENS, ..warm_1x };
    let cool_blue = LightProfile {
        color: [0.15, 0.45, 1.0],
        lumens: 1.5 * DEFAULT_PANEL_LUMENS,
        size: [0.30, 0.30],
        spot_cos: 0.0,
        two_sided: false,
    };
    let profiles = [LightProfile::default(), warm_1x, warm_2x, cool_blue];

    let rgb_1x = render_profile(1, &profiles);
    let rgb_2x = render_profile(2, &profiles);
    let rgb_cool = render_profile(3, &profiles);

    // 2x lumens profile of identical colour and size must produce exactly 2x radiance on every channel.
    for ch in 0..3 {
        let ratio = rgb_2x[ch] / rgb_1x[ch].max(1e-6);
        assert!(
            rel_error(ratio, 2.0) <= 0.03,
            "ch {ch}: 2x lumens profile ratio {ratio:.4} != 2.0 (1x={:.3}, 2x={:.3})",
            rgb_1x[ch],
            rgb_2x[ch]
        );
    }
    // Warm profile is strongly red-dominated matching [1.0, 0.4, 0.15].
    assert!(
        rel_error(rgb_1x[1] / rgb_1x[0], 0.4) <= 0.05 && rel_error(rgb_1x[2] / rgb_1x[0], 0.15) <= 0.05,
        "warm profile chromaticity mismatch: rgb={rgb_1x:?}"
    );
    // Cool profile is strongly blue-dominated matching [0.15, 0.45, 1.0].
    assert!(
        rel_error(rgb_cool[0] / rgb_cool[2], 0.15) <= 0.05 && rel_error(rgb_cool[1] / rgb_cool[2], 0.45) <= 0.05,
        "cool profile chromaticity mismatch: rgb={rgb_cool:?}"
    );
}

#[test]
fn unified_falloff_matches_luminaire_and_dynamic_rect_light() {
    let Some(ctx) = physical_context_or_skip("r33b_unified_falloff") else { return };

    let ev100 = 5.0;
    let p_exp = ev100_to_exposure(ev100);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, neutral_matte_override(188)).unwrap();

    let lumens = 4000.0f32;
    let ceil_h = 2.0f32;
    let panel_z = ceil_h - 0.02;

    let render_case = |use_luminaire: bool| -> f32 {
        let mut wb = WorldBuilder::new();
        let room = wb.euclidean_room(1, 1, 0.0, ceil_h, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
        let c0 = room.at(0, 0);
        if use_luminaire {
            wb.cell_mut(c0).light = Light::On;
            wb.cell_mut(c0).light_profile = 1;
        }
        let world = wb.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let baked = bake(&world, &BakeConfig::default());
        let gpu_cells = pack_cells(&world, &baked);

        let dyn_lights = if use_luminaire {
            Vec::new()
        } else {
            vec![DynamicLightInput {
                cell: c0,
                pos: [0.5, 0.5, panel_z],
                color: [1.0, 1.0, 1.0],
                intensity: lumens,
                radius: 32.0,
                spot_dir: [0.0, 0.0, -1.0],
                spot_cos: 0.0,
                shape: LightShape::Rect,
                units: LightUnits::Lumens,
                half_size: [0.01, 0.01],
                ..DynamicLightInput::default()
            }]
        };
        let profiles = [
            LightProfile::default(),
            LightProfile { color: [1.0, 1.0, 1.0], lumens, size: [0.02, 0.02], spot_cos: 0.0, two_sided: false },
        ];

        let camera =
            Camera { cell: c0, pos: [0.5, 0.5, 0.4], yaw: 0.0, pitch: -89.0f32.to_radians(), ..Camera::default() };
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_light_profiles(&ctx.queue, &profiles);

        let scene = FrameScene {
            world: Some(&world),
            camera,
            dynamic_lights: &dyn_lights,
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(ev100),
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let lin = read_resolved_linear(&ctx, &r);
        let (rw, rh) = r.render_size();
        let rgb = region_mean_rgb(&lin, rw, rw / 2 - 8, rh / 2 - 8, 16, 16);
        (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / p_exp
    };

    let lum_l = render_case(true);
    let dyn_l = render_case(false);
    let err = rel_error(lum_l, dyn_l);
    assert!(
        err <= 0.03,
        "luminaire ({lum_l:.4}) and equivalent Lumens Rect dynamic light ({dyn_l:.4}) must match unified falloff (rel={err:.4})"
    );
}
