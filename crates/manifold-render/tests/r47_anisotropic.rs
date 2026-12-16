//! R47: Anisotropic texture filtering (`s_aniso`, binding 28, `anisotropy_clamp = 16`) with
//! analytic primary ray differentials transferred into the hit chart and projected onto cell
//! override and mesh triangle UV gradients (`textureSampleGrad`) in physical mode.

use manifold_assets::mesh_material::{GrainMode, MeshMaterial};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, LARGE_MESH_TEX_SIZE, MESH_TEX_SIZE, MaterialOverride, MeshAsset,
    MeshImportOptions, MeshNode, PartBuilder, TextureSize,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, light_shader_source_for, probe_shader_source,
};

fn solid_atlas(side: u32, px: [u8; 4]) -> AtlasImage {
    let n = (side as usize) * (side as usize);
    let mut rgba = Vec::with_capacity(n * 4);
    for _ in 0..n {
        rgba.extend_from_slice(&px);
    }
    AtlasImage { width: side, height: side, rgba }
}

fn flat_normal(side: u32) -> AtlasImage {
    solid_atlas(side, [128, 128, 255, 255])
}

fn plain_orm(side: u32, rough: u8) -> AtlasImage {
    solid_atlas(side, [255, rough, 0, 255])
}

/// Stripes alternating along `u` (texture X), constant along `v` (texture Y).
fn u_stripes(side: u32, stripe_px: u32) -> AtlasImage {
    let s = side as usize;
    let sp = stripe_px.max(1) as usize;
    let mut row = Vec::with_capacity(s * 4);
    for x in 0..s {
        let v = if (x / sp).is_multiple_of(2) { 240u8 } else { 15u8 };
        row.extend_from_slice(&[v, v, v, 255]);
    }
    let mut rgba = Vec::with_capacity(s * s * 4);
    for _ in 0..s {
        rgba.extend_from_slice(&row);
    }
    AtlasImage { width: side, height: side, rgba }
}

/// Stripes alternating along `v` (texture Y), constant along `u` (texture X).
fn v_stripes(side: u32, stripe_px: u32) -> AtlasImage {
    let s = side as usize;
    let sp = stripe_px.max(1) as usize;
    let mut rgba = Vec::with_capacity(s * s * 4);
    for y in 0..s {
        let v = if (y / sp).is_multiple_of(2) { 240u8 } else { 15u8 };
        for _ in 0..s {
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

/// 45-degree diagonal stripes constant along `(u + v) = const` (i.e. along direction `(+1, -1)`).
fn diag_sum_stripes(side: u32, stripe_px: u32) -> AtlasImage {
    let s = side as usize;
    let sp = stripe_px.max(1) as usize;
    let mut rgba = Vec::with_capacity(s * s * 4);
    for y in 0..s {
        for x in 0..s {
            let v = if ((x + y) / sp).is_multiple_of(2) { 240u8 } else { 15u8 };
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

fn override_with_albedo(alb: AtlasImage) -> MaterialOverride {
    let side = alb.width;
    let mut ov = MaterialOverride::new(alb);
    ov.normal = Some(flat_normal(side));
    ov.orm = Some(plain_orm(side, 220));
    ov
}

/// Horizontal floor strip mesh in `[0..len_x] x [0..len_y]` at `z = 0.01`, normal `+Z`,
/// with `UV = (x, y)` (1 repeat per cell) and authored PBR material (`grain = Off`).
fn floor_strip_mesh(id: &str, len_x: f32, len_y: f32, base: AtlasImage) -> MeshAsset {
    let side = base.width;
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_metallic(0.0);
    pb.add_quad_uv(
        [[0.0, 0.0, 0.01], [len_x, 0.0, 0.01], [len_x, len_y, 0.01], [0.0, len_y, 0.01]],
        [[0.0, 0.0], [len_x, 0.0], [len_x, len_y], [0.0, len_y]],
        [0.0, 0.0, 1.0],
        [1.0; 4],
        0.85,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mat_rec = MeshMaterial {
        name: id.into(),
        base_layer: 0,
        normal_layer: 1,
        orm_layer: 2,
        roughness: 0.85,
        metallic: 0.0,
        authored: true,
        grain: GrainMode::Off,
        ..MeshMaterial::default()
    };
    let texs = vec![base.rgba, flat_normal(side).rgba, plain_orm(side, 220).rgba];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        texs,
        MeshImportOptions::scale(1.0).keep_origin().with_texture_size(TextureSize::S256),
    )
    .with_materials(vec![mat_rec])
}

/// Mean-removed standard deviation of sRGB luminance over a rectangular pixel window `[x0..x1) x [y0..y1)`.
fn patch_luma_stddev(rgba: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> f32 {
    let mut vals = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = ((y * w + x) * 4) as usize;
            let l = (f32::from(rgba[i]) + f32::from(rgba[i + 1]) + f32::from(rgba[i + 2])) / 3.0;
            vals.push(l);
        }
    }
    assert!(!vals.is_empty());
    let mean = vals.iter().sum::<f32>() / vals.len() as f32;
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
    var.sqrt()
}

/// Horizontal peak-to-peak contrast averaged over rows `[y0..y1)` within columns `[x0..x1)`.
fn mean_row_contrast(rgba: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> f32 {
    let mut total = 0.0f32;
    let rows = (y1 - y0).max(1);
    for y in y0..y1 {
        let (mut lo, mut hi) = (255.0f32, 0.0f32);
        for x in x0..x1 {
            let i = ((y * w + x) * 4) as usize;
            let l = (f32::from(rgba[i]) + f32::from(rgba[i + 1]) + f32::from(rgba[i + 2])) / 3.0;
            lo = lo.min(l);
            hi = hi.max(l);
        }
        total += hi - lo;
    }
    total / rows as f32
}

fn assert_all_finite(label: &str, pixels: &[[f32; 4]]) {
    for (i, p) in pixels.iter().enumerate() {
        assert!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite(),
            "{label}: non-finite pixel at {i}: {p:?}"
        );
    }
}

fn module_uses_sample_grad(module: &naga::Module) -> bool {
    let has_grad = |exprs: &naga::Arena<naga::Expression>| {
        exprs
            .iter()
            .any(|(_, e)| matches!(e, naga::Expression::ImageSample { level: naga::SampleLevel::Gradient { .. }, .. }))
    };
    module.functions.iter().any(|(_, f)| has_grad(&f.expressions))
        || module.entry_points.iter().any(|ep| has_grad(&ep.function.expressions))
}

/// Static WGSL verification: `textureSampleGrad` + binding 28 (`s_aniso`) exist in physical
/// light assembly only; stylised light assembly has neither; probe assembly validates cleanly.
#[test]
fn aniso_sampler_and_sample_grad_only_in_physical() {
    let phys_src = light_shader_source_for(ShadingModel::Physical);
    let styl_src = light_shader_source_for(ShadingModel::Stylised);
    let probe_src = probe_shader_source();

    for (name, src, expect_b28, expect_grad) in [
        ("light:physical", phys_src.as_str(), true, true),
        ("light:stylised", styl_src.as_str(), false, false),
        ("probe", probe_src.as_str(), true, true),
    ] {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("parse {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("validate {name}:\n{e:?}"));
        let has_b28 =
            module.global_variables.iter().any(|(_, gv)| gv.binding.as_ref().is_some_and(|b| b.binding == 28));
        assert_eq!(has_b28, expect_b28, "{name}: unexpected @binding(28) presence");
        assert_eq!(module_uses_sample_grad(&module), expect_grad, "{name}: unexpected textureSampleGrad presence");
    }
}

/// Grazing-angle floor with a cell override (both 256 local UV and 1024 world-UV upright):
/// physical anisotropic sampling retains markedly higher contrast than isotropic `textureSampleLevel`.
#[test]
fn grazing_cell_override_retains_high_frequency_contrast() {
    let Some(ctx) = physical_context_or_skip("grazing_cell_override_retains_high_frequency_contrast") else { return };

    let mut wb = WorldBuilder::new();
    let hall = wb.euclidean_room(10, 1, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world = wb.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));

    let (w, h) = (320u32, 240u32);
    // Eye height 0.22 cells, pitch -0.15 rad (~8.6 deg, cos_view ~ 0.149): center ray hits the
    // floor at t ~ 1.47 cells where minor axis is ~1.09 texels/px (mip ~ 0.12, preserving 1-texel
    // stripes cleanly) while isotropic geometric-mean LOD is ~2.83 texels/px (mip ~ 1.50, where
    // 1-texel stripes average to flat grey).
    let cam = Camera {
        cell: hall.at(0, 0),
        pos: [0.2, 0.5, 0.22],
        yaw: 0.0,
        pitch: -0.15,
        fov_y: 45.0f32.to_radians(),
        ..Camera::default()
    };

    let render_floor = |ctx: &GpuContext, ov: MaterialOverride, shading: ShadingModel| -> (Vec<u8>, f32, f32) {
        let mut reg = AssetRegistry::empty();
        reg.set_material_override(mat::BRICK, ov).unwrap();
        let cfg = RenderConfig {
            shading,
            debug_view: DebugView::Albedo,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (w, h),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 1);
        let frame = reg.build_gpu_frame(&world, &[]);
        let rgba = render_frames(ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let sd = patch_luma_stddev(&rgba, w, 80, 240, 108, 136);
        let rc = mean_row_contrast(&rgba, w, 80, 240, 108, 136);
        (rgba, sd, rc)
    };

    // (a) 256x256 floor override with 1-texel receding stripes (varying along Y / minor axis).
    let ov_256 = override_with_albedo(v_stripes(MESH_TEX_SIZE, 1));
    let (_, sd_phys, rc_phys) = render_floor(&ctx, ov_256.clone(), ShadingModel::Physical);
    let (_, sd_styl, rc_styl) = render_floor(&ctx, ov_256, ShadingModel::Stylised);
    eprintln!(
        "grazing 256 cell override: phys stddev={sd_phys:.2} contrast={rc_phys:.1}, \
         styl stddev={sd_styl:.2} contrast={rc_styl:.1}"
    );
    assert!(rc_phys > 90.0, "physical anisotropic cell override lost grazing stripe contrast: {rc_phys:.1}");
    assert!(
        sd_phys > sd_styl * 3.0,
        "physical anisotropic stddev ({sd_phys:.2}) must exceed stylised isotropic ({sd_styl:.2}) by > 3.0x"
    );

    // (b) 1024x1024 world-UV upright override with 4-texel receding stripes (same spatial frequency,
    // exercising class-2 1024 pool + world_uv + image_upright UV gradient signs).
    let mut ov_1024 = override_with_albedo(v_stripes(LARGE_MESH_TEX_SIZE, 4));
    ov_1024.world_uv = true;
    ov_1024.image_upright = true;
    let (_, sd_phys_1024, rc_phys_1024) = render_floor(&ctx, ov_1024.clone(), ShadingModel::Physical);
    let (_, sd_styl_1024, rc_styl_1024) = render_floor(&ctx, ov_1024, ShadingModel::Stylised);
    eprintln!(
        "grazing 1024 world-UV upright override: phys stddev={sd_phys_1024:.2} contrast={rc_phys_1024:.1}, \
         styl stddev={sd_styl_1024:.2} contrast={rc_styl_1024:.1}"
    );
    assert!(rc_phys_1024 > 90.0, "physical 1024 world-UV override lost grazing contrast: {rc_phys_1024:.1}");
    assert!(
        sd_phys_1024 > sd_styl_1024 * 3.0,
        "physical 1024 world-UV stddev ({sd_phys_1024:.2}) must exceed stylised ({sd_styl_1024:.2}) by > 3.0x"
    );

    // (c) Perpendicular stripes (horizontal bars running across the corridor, varying along X):
    // physical lit HDR must remain cleanly finite and preserve mid-frequency bars.
    let ov_perp = override_with_albedo(u_stripes(MESH_TEX_SIZE, 16));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(mat::BRICK, ov_perp).unwrap();
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        debug_view: DebugView::None,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (w, h),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    let frame = reg.build_gpu_frame(&world, &[]);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(&ctx, &r);
    assert_all_finite("grazing_perp_cell_override_hdr", &lin);
}

/// Grazing-angle floor covered by an authored PBR textured mesh: physical anisotropic sampling
/// retains markedly higher contrast than stylised isotropic `textureSampleLevel`.
#[test]
fn grazing_textured_mesh_retains_high_frequency_contrast() {
    let Some(ctx) = physical_context_or_skip("grazing_textured_mesh_retains_high_frequency_contrast") else { return };

    let mut wb = WorldBuilder::new();
    let hall = wb.euclidean_room(10, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world = wb.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(floor_strip_mesh("floor_stripes", 8.0, 1.0, v_stripes(MESH_TEX_SIZE, 1)), false).unwrap();
    let placement = MeshPlacement {
        mesh_id: "floor_stripes",
        pose: Pose::new(hall.at(0, 0), 0.0, 0.0, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        ..Default::default()
    };
    let frame = reg.build_gpu_frame(&world, &[placement]);

    let (w, h) = (320u32, 240u32);
    let cam = Camera {
        cell: hall.at(0, 0),
        pos: [0.2, 0.5, 0.23],
        yaw: 0.0,
        pitch: -0.15,
        fov_y: 45.0f32.to_radians(),
        ..Camera::default()
    };

    let measure_mesh = |shading: ShadingModel| -> (f32, f32) {
        let cfg = RenderConfig {
            shading,
            debug_view: DebugView::Albedo,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (w, h),
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let sd = patch_luma_stddev(&rgba, w, 80, 240, 108, 136);
        let rc = mean_row_contrast(&rgba, w, 80, 240, 108, 136);
        (sd, rc)
    };

    let (sd_phys, rc_phys) = measure_mesh(ShadingModel::Physical);
    let (sd_styl, rc_styl) = measure_mesh(ShadingModel::Stylised);
    eprintln!(
        "grazing textured mesh: phys stddev={sd_phys:.2} contrast={rc_phys:.1}, \
         styl stddev={sd_styl:.2} contrast={rc_styl:.1}"
    );
    assert!(rc_phys > 90.0, "physical anisotropic mesh lost grazing stripe contrast: {rc_phys:.1}");
    assert!(
        sd_phys > sd_styl * 3.0,
        "physical anisotropic mesh stddev ({sd_phys:.2}) must exceed stylised isotropic ({sd_styl:.2}) by > 3.0x"
    );
}

/// Rotated (90 deg) and mirrored portals transfer ray differentials into the hit chart cleanly
/// without filter-axis distortion or NaN/Inf, for both cell overrides and textured meshes.
#[test]
fn rotated_and_mirrored_portals_transfer_ray_differentials_cleanly() {
    let Some(ctx) = physical_context_or_skip("rotated_and_mirrored_portals_transfer_ray_differentials_cleanly") else {
        return;
    };
    let (w, h) = (320u32, 240u32);

    // (a) 90-degree rotated portal: Room A (1x1) edge 0 (+X) -> Room B (1x8 along +Y) edge 3 (-Y).
    // Rays heading +X in A turn to +Y in B (`rot_code = 1`). Stripes varying along U (B's X) run
    // along B's +Y corridor; wrong differential rotation would blur across them.
    {
        let mut wb = WorldBuilder::new();
        let a = wb.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
        let b = wb.euclidean_room(1, 8, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, false, 1);
        wb.link_ex(a.at(0, 0), 0, b.at(0, 0), 3, EdgeKind::Open, false, 0.0);
        let world = wb.finish(LevelMeta {
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
        let cam = Camera {
            cell: a.at(0, 0),
            pos: [0.2, 0.5, 0.22],
            yaw: 0.0,
            pitch: -0.15,
            fov_y: 45.0f32.to_radians(),
            ..Camera::default()
        };

        // Cell override through 90-degree portal.
        let mut reg_cell = AssetRegistry::empty();
        reg_cell.set_material_override(mat::BRICK, override_with_albedo(u_stripes(MESH_TEX_SIZE, 1))).unwrap();
        let empty_frame = reg_cell.build_gpu_frame(&world, &[]);
        let run_cell = |shading: ShadingModel, debug_view: DebugView| -> (Vec<u8>, Option<Vec<[f32; 4]>>) {
            let cfg = RenderConfig {
                shading,
                debug_view,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (w, h),
                quality: RayQuality::Low,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
            r.upload_material_overrides(&ctx.device, &ctx.queue, &reg_cell);
            let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&empty_frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: reset,
                ..FrameScene::default()
            });
            let lin = (debug_view == DebugView::None).then(|| read_resolved_linear(&ctx, &r));
            (rgba, lin)
        };

        let (phys_alb, _) = run_cell(ShadingModel::Physical, DebugView::Albedo);
        let (styl_alb, _) = run_cell(ShadingModel::Stylised, DebugView::Albedo);
        let (_, phys_hdr) = run_cell(ShadingModel::Physical, DebugView::None);
        assert_all_finite("rotated_portal_cell_hdr", phys_hdr.as_ref().unwrap());

        let sd_phys = patch_luma_stddev(&phys_alb, w, 80, 240, 108, 136);
        let rc_phys = mean_row_contrast(&phys_alb, w, 80, 240, 108, 136);
        let sd_styl = patch_luma_stddev(&styl_alb, w, 80, 240, 108, 136);
        eprintln!(
            "90-deg portal cell override: phys stddev={sd_phys:.2} contrast={rc_phys:.1}, styl stddev={sd_styl:.2}"
        );
        assert!(rc_phys > 90.0, "90-deg portal cell override lost contrast: {rc_phys:.1}");
        assert!(
            sd_phys > sd_styl * 2.5,
            "90-deg portal cell phys stddev ({sd_phys:.2}) must exceed styl ({sd_styl:.2}) by > 2.5x"
        );

        // Textured mesh through the same 90-degree portal.
        let mut reg_mesh = AssetRegistry::empty();
        reg_mesh.add_mesh(floor_strip_mesh("rot_floor", 1.0, 7.0, u_stripes(MESH_TEX_SIZE, 1)), false).unwrap();
        let mesh_frame = reg_mesh.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "rot_floor",
                pose: Pose::new(b.at(0, 0), 0.0, 0.0, 0.0),
                z_offset: 0.0,
                scale: 1.0,
                ..Default::default()
            }],
        );
        let run_mesh = |shading: ShadingModel| -> (f32, f32) {
            let cfg = RenderConfig {
                shading,
                debug_view: DebugView::Albedo,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (w, h),
                quality: RayQuality::Low,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg_mesh);
            let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&mesh_frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: reset,
                ..FrameScene::default()
            });
            (patch_luma_stddev(&rgba, w, 80, 240, 108, 136), mean_row_contrast(&rgba, w, 80, 240, 108, 136))
        };
        let (msd_phys, mrc_phys) = run_mesh(ShadingModel::Physical);
        let (msd_styl, _) = run_mesh(ShadingModel::Stylised);
        eprintln!("90-deg portal mesh: phys stddev={msd_phys:.2} contrast={mrc_phys:.1}, styl stddev={msd_styl:.2}");
        assert!(mrc_phys > 90.0, "90-deg portal mesh lost contrast: {mrc_phys:.1}");
        assert!(
            msd_phys > msd_styl * 2.5,
            "90-deg portal mesh phys stddev ({msd_phys:.2}) must exceed styl ({msd_styl:.2}) by > 2.5x"
        );
    }

    // (b) Mirrored portal (`flip = true`) with 45-degree diagonal stripes:
    // Camera in Room A looks along (+1, +1)/sqrt(2) (`yaw = +45 deg`, `pitch = -0.15`).
    // Across edge 0 (+X) -> edge 2 (-X) with `flip = true`, the ray enters Room B (4x4) heading
    // along (+1, -1)/sqrt(2). Diagonal stripes constant along `u + v = const` (direction (+1, -1))
    // align with the mirrored ray in B and are perpendicular to the un-mirrored ray in A: missing
    // `view_flip` would orient the anisotropic filter perpendicular to the stripes and erase them!
    {
        let mut wb = WorldBuilder::new();
        let a = wb.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
        let b = wb.euclidean_room(4, 4, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, false, 1);
        wb.link_ex(a.at(0, 0), 0, b.at(0, 3), 2, EdgeKind::Open, true, 0.0);
        let world = wb.finish(LevelMeta {
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));
        let cam = Camera {
            cell: a.at(0, 0),
            pos: [0.65, 0.45, 0.22],
            yaw: 45.0f32.to_radians(),
            pitch: -0.15,
            fov_y: 45.0f32.to_radians(),
            ..Camera::default()
        };

        // Diagonal stripes of width 2 texels in 256 (perpendicular width = sqrt(2) ~ 1.41 texels).
        let diag = diag_sum_stripes(MESH_TEX_SIZE, 2);

        // Cell override through mirrored portal.
        let mut reg_cell = AssetRegistry::empty();
        reg_cell.set_material_override(mat::BRICK, override_with_albedo(diag.clone())).unwrap();
        let empty_frame = reg_cell.build_gpu_frame(&world, &[]);
        let run_mir_cell = |shading: ShadingModel, debug_view: DebugView| -> (Vec<u8>, Option<Vec<[f32; 4]>>) {
            let cfg = RenderConfig {
                shading,
                debug_view,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (w, h),
                quality: RayQuality::Low,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
            r.upload_material_overrides(&ctx.device, &ctx.queue, &reg_cell);
            let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&empty_frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: reset,
                ..FrameScene::default()
            });
            let lin = (debug_view == DebugView::None).then(|| read_resolved_linear(&ctx, &r));
            (rgba, lin)
        };
        let (phys_alb, _) = run_mir_cell(ShadingModel::Physical, DebugView::Albedo);
        let (styl_alb, _) = run_mir_cell(ShadingModel::Stylised, DebugView::Albedo);
        let (_, phys_hdr) = run_mir_cell(ShadingModel::Physical, DebugView::None);
        assert_all_finite("mirrored_portal_cell_hdr", phys_hdr.as_ref().unwrap());

        let sd_phys = patch_luma_stddev(&phys_alb, w, 100, 220, 108, 136);
        let rc_phys = mean_row_contrast(&phys_alb, w, 100, 220, 108, 136);
        let sd_styl = patch_luma_stddev(&styl_alb, w, 100, 220, 108, 136);
        eprintln!(
            "mirrored portal diagonal cell override: phys stddev={sd_phys:.2} contrast={rc_phys:.1}, \
             styl stddev={sd_styl:.2}"
        );
        assert!(rc_phys > 80.0, "mirrored portal diagonal cell override lost contrast: {rc_phys:.1}");
        assert!(
            sd_phys > sd_styl * 2.0,
            "mirrored portal diagonal cell phys stddev ({sd_phys:.2}) must exceed styl ({sd_styl:.2}) by > 2.0x"
        );

        // Textured mesh through the same mirrored portal.
        let mut reg_mesh = AssetRegistry::empty();
        reg_mesh.add_mesh(floor_strip_mesh("mir_floor", 4.0, 4.0, diag), false).unwrap();
        let mesh_frame = reg_mesh.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "mir_floor",
                pose: Pose::new(b.at(0, 0), 0.0, 0.0, 0.0),
                z_offset: 0.0,
                scale: 1.0,
                ..Default::default()
            }],
        );
        let run_mir_mesh = |shading: ShadingModel| -> (f32, f32) {
            let cfg = RenderConfig {
                shading,
                debug_view: DebugView::Albedo,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (w, h),
                quality: RayQuality::Low,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg_mesh);
            let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&mesh_frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(DEFAULT_PHYSICAL_EV100),
                reset_history: reset,
                ..FrameScene::default()
            });
            (patch_luma_stddev(&rgba, w, 100, 220, 108, 136), mean_row_contrast(&rgba, w, 100, 220, 108, 136))
        };
        let (msd_phys, mrc_phys) = run_mir_mesh(ShadingModel::Physical);
        let (msd_styl, _) = run_mir_mesh(ShadingModel::Stylised);
        eprintln!(
            "mirrored portal diagonal mesh: phys stddev={msd_phys:.2} contrast={mrc_phys:.1}, \
             styl stddev={msd_styl:.2}"
        );
        assert!(mrc_phys > 80.0, "mirrored portal diagonal mesh lost contrast: {mrc_phys:.1}");
        assert!(
            msd_phys > msd_styl * 2.0,
            "mirrored portal diagonal mesh phys stddev ({msd_phys:.2}) must exceed styl ({msd_styl:.2}) by > 2.0x"
        );
    }
}

/// Output-pixel ray differentials embed the upscaling LOD bias cleanly (`TsrRcas` Performance
/// sharper than matching half-res native), and extreme grazing (`cos_view < 0.02`) clamps without
/// NaN or Inf on both cell overrides and meshes.
#[test]
fn upscaling_output_pixel_differentials_and_extreme_grazing_clamping() {
    let Some(ctx) = physical_context_or_skip("upscaling_output_pixel_differentials_and_extreme_grazing_clamping")
    else {
        return;
    };

    // (a) Upscaling LOD bias via output-pixel differentials on a distant cell override wall:
    // Performance (render 320x180 -> output 640x360) must sample ~1 mip sharper than NativeAA at
    // output 320x180 (same 320x180 light target, half the output resolution).
    let mut wb = WorldBuilder::new();
    let hall = wb.euclidean_room(4, 1, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let world = wb.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.7));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(mat::BRICK, override_with_albedo(u_stripes(MESH_TEX_SIZE, 2))).unwrap();
    let empty_frame = reg.build_gpu_frame(&world, &[]);
    let cam_wall = Camera {
        cell: hall.at(0, 0),
        pos: [0.80, 0.5, 0.9],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50.0f32.to_radians(),
        ..Camera::default()
    };

    let measure_wall_albedo_sd = |out_sz: (u32, u32), preset: QualityPreset| -> f32 {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            upscale_mode: UpscaleMode::TsrRcas,
            quality_preset: preset,
            output_size: out_sz,
            quality: RayQuality::Low,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam_wall,
            meshes: Some(&empty_frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: reset,
            ..FrameScene::default()
        });
        let lt = read_light_targets(&ctx, &r);
        let (cx, cy) = (lt.width / 2, lt.height / 2);
        let half = (lt.height / 10).max(8);
        let mut vals = Vec::new();
        for y in (cy - half)..(cy + half) {
            for x in (cx - half)..(cx + half) {
                let p = lt.albedo_rough[(y * lt.width + x) as usize];
                vals.push((p[0] + p[1] + p[2]) / 3.0);
            }
        }
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        (vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32).sqrt()
    };

    let sd_upscaled = measure_wall_albedo_sd((640, 360), QualityPreset::Performance);
    let sd_half_native = measure_wall_albedo_sd((320, 180), QualityPreset::NativeAA);
    eprintln!("upscaling output-pixel diffs: perf 640x360 sd={sd_upscaled:.4}, native 320x180 sd={sd_half_native:.4}");
    assert!(
        sd_upscaled > sd_half_native * 1.4,
        "Performance upscaled ({sd_upscaled:.4}) must be sharper than half-res native ({sd_half_native:.4})"
    );

    // (b) Extreme grazing (`pitch = -0.01`, `cos_view ~ 0.01 < 0.05` clamp) on both cell override
    // and textured mesh produces 100% finite resolved HDR and light targets (zero NaN/Inf).
    let mut wb_long = WorldBuilder::new();
    let long = wb_long.euclidean_room(14, 1, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let world_long = wb_long.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_long = pack_cells(&world_long, &LightBake::flat(world_long.len(), 0.7));

    let mut reg_graz = AssetRegistry::empty();
    reg_graz.set_material_override(mat::BRICK, override_with_albedo(v_stripes(MESH_TEX_SIZE, 2))).unwrap();
    reg_graz.add_mesh(floor_strip_mesh("graz_mesh", 6.0, 1.0, v_stripes(MESH_TEX_SIZE, 2)), false).unwrap();
    let frame_graz = reg_graz.build_gpu_frame(
        &world_long,
        &[MeshPlacement {
            mesh_id: "graz_mesh",
            pose: Pose::new(long.at(1, 0), 0.0, 0.0, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        }],
    );
    let cam_extreme = Camera {
        cell: long.at(0, 0),
        pos: [0.15, 0.5, 0.08],
        yaw: 0.0,
        pitch: -0.008,
        fov_y: 45.0f32.to_radians(),
        ..Camera::default()
    };
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_long);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg_graz);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg_graz);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world_long),
        camera: cam_extreme,
        meshes: Some(&frame_graz),
        sky: world_long.meta.sky,
        fog_density: 0.0,
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(&ctx, &r);
    assert_all_finite("extreme_grazing_resolved_hdr", &lin);
    let lt = read_light_targets(&ctx, &r);
    assert_all_finite("extreme_grazing_albedo_rough", &lt.albedo_rough);
    assert_all_finite("extreme_grazing_diff", &lt.diff);
    assert_all_finite("extreme_grazing_spec", &lt.spec);
}
