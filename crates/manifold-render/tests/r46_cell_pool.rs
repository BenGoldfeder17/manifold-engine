//! R46: Cell material overrides in the shared 256 / 1024 / 2048 mesh texture pool, binding 16
//! removal, class admission & budget demotion, upload-order coexistence, incremental sync,
//! secondary reflection sampling, and default procedural material means in `Renderer::new`.

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES,
    LARGE_MESH_TEX_SIZE, MESH_TEX_BYTES, MESH_TEX_SIZE, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode,
    MeshTexClass, NO_MESH_TEX, PartBuilder, TextureSize, mesh_tex_class, mesh_tex_index,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose};
use manifold_render::probes::material_means;
use manifold_render::shading::light_layout_entries;
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_light_targets, renderer_for,
};
use manifold_render::{
    BackendPreference, DEFAULT_PHYSICAL_EV100, DebugView, Denoise, FrameScene, GBufferSample, GpuContext, RayQuality,
    RenderConfig, Renderer, ShadingModel, UpscaleMode, create_headless_context_with_texture_layers,
    light_shader_source_for, probe_shader_source,
};

fn solid_atlas(side: u32, px: [u8; 4]) -> AtlasImage {
    let n = (side as usize) * (side as usize);
    let mut rgba = Vec::with_capacity(n * 4);
    for _ in 0..n {
        rgba.extend_from_slice(&px);
    }
    AtlasImage { width: side, height: side, rgba }
}

/// Vertical alternating black/white stripes of width `stripe_px` texels across a `side x side` image.
fn vertical_stripes(side: u32, stripe_px: u32) -> AtlasImage {
    let s = side as usize;
    let sp = stripe_px.max(1) as usize;
    let mut row = Vec::with_capacity(s * 4);
    for x in 0..s {
        let v = if (x / sp).is_multiple_of(2) { 245u8 } else { 10u8 };
        row.extend_from_slice(&[v, v, v, 255]);
    }
    let mut rgba = Vec::with_capacity(s * s * 4);
    for _ in 0..s {
        rgba.extend_from_slice(&row);
    }
    AtlasImage { width: side, height: side, rgba }
}

fn flat_normal_atlas(side: u32) -> AtlasImage {
    solid_atlas(side, [128, 128, 255, 255])
}

fn plain_orm_atlas(side: u32, rough: u8) -> AtlasImage {
    solid_atlas(side, [255, rough, 0, 255])
}

fn solid_override(side: u32, rgb: [u8; 3]) -> MaterialOverride {
    let mut ov = MaterialOverride::new(solid_atlas(side, [rgb[0], rgb[1], rgb[2], 255]));
    ov.normal = Some(flat_normal_atlas(side));
    ov.orm = Some(plain_orm_atlas(side, 230));
    ov
}

fn single_quad_mesh(id: &str, class: MeshTexClass, rgb: [u8; 3]) -> MeshAsset {
    let side = class.side();
    let layer = solid_atlas(side, [rgb[0], rgb[1], rgb[2], 255]).rgba;
    let mut pb = PartBuilder::new(0);
    pb.set_texture(class.word(0));
    // Facing -X so a camera looking +X sees it head-on.
    pb.add_quad(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.85,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let tex_size = match class {
        MeshTexClass::Standard => TextureSize::S256,
        MeshTexClass::Large => TextureSize::S1024,
        MeshTexClass::Huge => TextureSize::S2048,
    };
    let m = MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        if class == MeshTexClass::Standard { vec![layer.clone()] } else { vec![] },
        MeshImportOptions::target_height(0.8).with_texture_size(tex_size),
    );
    match class {
        MeshTexClass::Standard => m,
        MeshTexClass::Large => m.with_large_textures(vec![layer]),
        MeshTexClass::Huge => m.with_huge_textures(vec![layer]),
    }
}

fn px_rgb(img: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * w + x) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

fn mean_patch_rgb(img: &[u8], w: u32, cx: u32, cy: u32, radius: u32) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut n = 0.0f32;
    for y in cy.saturating_sub(radius)..=(cy + radius) {
        for x in cx.saturating_sub(radius)..=(cx + radius) {
            let p = px_rgb(img, w, x, y);
            for ch in 0..3 {
                sum[ch] += f32::from(p[ch]);
            }
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

fn close_rgb(got: [f32; 3], want: [u8; 3], tol: f32) -> bool {
    (0..3).all(|c| (got[c] - f32::from(want[c])).abs() <= tol)
}

#[test]
fn binding_16_is_removed_from_layouts_and_shaders() {
    for m in [ShadingModel::Stylised, ShadingModel::Physical] {
        let entries = light_layout_entries(m);
        assert!(entries.iter().all(|e| e.binding != 16), "light layout for {:?} still declares binding 16", m);
    }
    for (name, src) in [
        ("light:stylised", light_shader_source_for(ShadingModel::Stylised)),
        ("light:physical", light_shader_source_for(ShadingModel::Physical)),
        ("probe", probe_shader_source()),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("validate {name}:\n{e:?}"));
        for (_, gv) in module.global_variables.iter() {
            if let Some(rb) = &gv.binding {
                assert_ne!(rb.binding, 16, "{name}: WGSL still declares @binding(16) ({:?})", gv.name);
            }
        }
    }
}

#[test]
fn override_class_admission_budget_demotion_loader_and_migration() {
    let mut reg = AssetRegistry::empty();
    assert!(!reg.has_material_overrides());
    let base_bytes = reg.texture_bytes();

    // 1. Native 256 / 1024 / 2048 overrides enter their respective pool classes.
    reg.set_material_override(10, solid_override(256, [200, 40, 40])).unwrap();
    reg.set_material_override(11, solid_override(1024, [40, 200, 40])).unwrap();
    reg.set_material_override(12, solid_override(2048, [40, 40, 200])).unwrap();

    assert!(reg.has_material_overrides());
    assert_eq!(mesh_tex_class(reg.custom_pbr_slots[10]), Some(MeshTexClass::Standard));
    assert_eq!(mesh_tex_class(reg.custom_pbr_slots[11]), Some(MeshTexClass::Large));
    assert_eq!(mesh_tex_class(reg.custom_pbr_slots[12]), Some(MeshTexClass::Huge));
    assert_eq!(mesh_tex_index(reg.custom_pbr_slots[10]), 0);
    assert_eq!(mesh_tex_index(reg.custom_pbr_slots[11]), 0);
    assert_eq!(mesh_tex_index(reg.custom_pbr_slots[12]), 0);
    assert_eq!(reg.custom_pbr_layers.len(), 3);
    assert_eq!(reg.custom_pbr_large_layers.len(), 3);
    assert_eq!(reg.custom_pbr_huge_layers.len(), 3);

    let (a256, _, _, s256) = reg.custom_pbr_layer_slices(reg.custom_pbr_slots[10]).unwrap();
    let (a1024, _, _, s1024) = reg.custom_pbr_layer_slices(reg.custom_pbr_slots[11]).unwrap();
    let (a2048, _, _, s2048) = reg.custom_pbr_layer_slices(reg.custom_pbr_slots[12]).unwrap();
    assert_eq!((s256, a256.len()), (MESH_TEX_SIZE, MESH_TEX_BYTES));
    assert_eq!((s1024, a1024.len()), (LARGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES));
    assert_eq!((s2048, a2048.len()), (HUGE_MESH_TEX_SIZE, HUGE_MESH_TEX_BYTES));

    let expected_bytes = base_bytes
        + 3 * MeshTexClass::Standard.bytes_with_mips()
        + 3 * MeshTexClass::Large.bytes_with_mips()
        + 3 * MeshTexClass::Huge.bytes_with_mips();
    assert_eq!(reg.texture_bytes(), expected_bytes);

    // Probe material means see 1024 and 2048 overrides accurately.
    let means = material_means(&reg);
    assert!(means[11][1] > means[11][0] * 4.0, "1024 green override mean: {:?}", means[11]);
    assert!(means[12][2] > means[12][0] * 4.0, "2048 blue override mean: {:?}", means[12]);

    // 2. Budget demotion: allow 3 large layers but not 3 huge layers -> 2048 demotes to 1024 with warning.
    let mut breg = AssetRegistry::empty();
    breg.set_texture_budget(3 * MeshTexClass::Large.bytes_with_mips() + 1024);
    breg.set_material_override(20, solid_override(2048, [180, 120, 60])).unwrap();
    assert_eq!(mesh_tex_class(breg.custom_pbr_slots[20]), Some(MeshTexClass::Large));
    assert!(
        breg.warnings.iter().any(|w| w.contains("2048x2048 stored at 1024x1024")),
        "missing 2048->1024 budget warning: {:?}",
        breg.warnings
    );

    // Next 1024 override exceeds the remaining budget -> demotes to 256 with warning.
    breg.set_material_override(21, solid_override(1024, [60, 120, 180])).unwrap();
    assert_eq!(mesh_tex_class(breg.custom_pbr_slots[21]), Some(MeshTexClass::Standard));
    assert!(
        breg.warnings.iter().any(|w| w.contains("1024x1024 stored at 256x256")),
        "missing 1024->256 budget warning: {:?}",
        breg.warnings
    );

    // 3. `load_from_dir` preserves 1024x1024 PNG overrides in the Large class.
    let tmp_dir = std::env::temp_dir().join(format!("manifold-r46-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("textures/custom")).unwrap();
    let img_1024 = vertical_stripes(1024, 2);
    std::fs::write(tmp_dir.join("textures/custom/concrete_albedo.png"), img_1024.encode_png().unwrap()).unwrap();
    let loaded = AssetRegistry::load_from_dir(&tmp_dir);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let conc_word = loaded.custom_pbr_slots[mat::CONCRETE as usize];
    assert_eq!(mesh_tex_class(conc_word), Some(MeshTexClass::Large), "1024 PNG must load into Large class");
    let (loaded_alb, _, _, loaded_side) = loaded.custom_pbr_layer_slices(conc_word).unwrap();
    assert_eq!(loaded_side, LARGE_MESH_TEX_SIZE);
    assert_eq!(loaded_alb, img_1024.rgba.as_slice(), "1024 PNG bytes must be preserved verbatim");

    // 4. Migration helper (`migrate_legacy_custom_pbr`) promotes oversized legacy triples, keeps
    //    valid 256 triples, and clears dangling slots.
    let mut legacy = AssetRegistry::empty();
    let rev0 = legacy.custom_pbr_revision();
    legacy.custom_pbr_layers.push(solid_atlas(256, [255, 0, 0, 255]).rgba);
    legacy.custom_pbr_layers.push(flat_normal_atlas(256).rgba);
    legacy.custom_pbr_layers.push(plain_orm_atlas(256, 200).rgba);
    legacy.custom_pbr_slots[3] = 0;
    legacy.custom_pbr_emissive[3] = [0.0, 0.0, 0.0, 1.0];

    legacy.custom_pbr_layers.push(solid_atlas(1024, [0, 255, 0, 255]).rgba);
    legacy.custom_pbr_layers.push(flat_normal_atlas(1024).rgba);
    legacy.custom_pbr_layers.push(plain_orm_atlas(1024, 180).rgba);
    legacy.custom_pbr_slots[4] = 3;
    legacy.custom_pbr_emissive[4] = [0.0, 0.0, 0.0, 1.0];

    legacy.custom_pbr_slots[5] = 99; // dangling

    let migrated = legacy.migrate_legacy_custom_pbr();
    assert_eq!(migrated, 2);
    assert_eq!(mesh_tex_class(legacy.custom_pbr_slots[3]), Some(MeshTexClass::Standard));
    assert_eq!(mesh_tex_class(legacy.custom_pbr_slots[4]), Some(MeshTexClass::Large));
    assert_eq!(legacy.custom_pbr_slots[5], NO_MESH_TEX);
    assert_ne!(legacy.custom_pbr_revision(), rev0);
}

#[test]
fn high_res_1024_and_2048_cell_overrides_preserve_detail_on_gpu() {
    let Some(ctx) = physical_context_or_skip("high_res_1024_and_2048_cell_overrides_preserve_detail_on_gpu") else {
        return;
    };

    // Single cell looking closely at the east wall (x = 1.0) so a narrow FOV spans only a small
    // fraction of the cell and resolves individual 2-texel stripes of 1024 and 2048 textures.
    let mut wb = WorldBuilder::new();
    let p = wb.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 1);
    let world = wb.finish(LevelMeta::default());
    let cell = p.at(0, 0);
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    let w = 256u32;
    let h = 64u32;
    // Distance from camera (x = 0.85) to east wall (x = 1.0) is 0.15 cells.
    // With fov_y = 6 deg, aspect = 4.0 -> horizontal span on wall = 2 * 0.15 * tan(3 deg) * 4 = 0.063 cells:
    //   - across 256 pixels -> ~0.000246 cells/px -> 0.25 texels/px at 1024 and 0.50 texels/px at 2048!
    let cam =
        Camera { cell, pos: [0.85, 0.5, 0.8], yaw: 0.0, pitch: 0.0, fov_y: 6.0f32.to_radians(), ..Camera::default() };

    let measure_wall_contrast = |ctx: &GpuContext, ov: MaterialOverride, shading: ShadingModel| -> f32 {
        let mut reg = AssetRegistry::empty();
        reg.set_material_override(mat::BRICK, ov).unwrap();
        let cfg = RenderConfig {
            quality: RayQuality::Low,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (w, h),
            debug_view: DebugView::Albedo,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 1);
        let frame = reg.build_gpu_frame(&world, &[]);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        let row = h / 2;
        let (mut lo, mut hi) = (255.0f32, 0.0f32);
        for x in 16..(w - 16) {
            let p = px_rgb(&rgba, w, x, row);
            let luma = (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / 3.0;
            lo = lo.min(luma);
            hi = hi.max(luma);
        }
        hi - lo
    };

    // 1. 1024x1024 with 2-texel wide stripes (256 cycles/cell): sharp at 1024, flat grey if forced to 256!
    let stripes_1024 = vertical_stripes(1024, 2);
    let c_1024 = measure_wall_contrast(&ctx, MaterialOverride::new(stripes_1024.clone()), ShadingModel::Physical);
    let mut demoted_256 = AssetRegistry::empty();
    demoted_256.set_texture_budget(0); // forces 1024 -> 256 demotion
    demoted_256.set_material_override(mat::BRICK, MaterialOverride::new(stripes_1024)).unwrap();
    let (alb_256, _, _, s_256) =
        demoted_256.custom_pbr_layer_slices(demoted_256.custom_pbr_slots[mat::BRICK as usize]).unwrap();
    assert_eq!(s_256, 256);
    let c_256 = measure_wall_contrast(
        &ctx,
        MaterialOverride::new(AtlasImage { width: 256, height: 256, rgba: alb_256.to_vec() }),
        ShadingModel::Physical,
    );
    eprintln!("1024 stripes contrast: native 1024 = {c_1024:.1}, demoted 256 = {c_256:.1}");
    assert!(c_1024 > 150.0, "1024 override lost high-frequency detail: contrast={c_1024:.1}");
    assert!(c_256 < 30.0, "256 demoted reference unexpectedly high contrast: {c_256:.1}");

    // 2. 2048x2048 with 1-texel wide stripes (1024 cycles/cell, Nyquist at 2048):
    //    sharp at 2048, averaged to flat grey when demoted to 1024!
    let stripes_2048 = vertical_stripes(2048, 1);
    let cam_2048 =
        Camera { cell, pos: [0.92, 0.5, 0.8], yaw: 0.0, pitch: 0.0, fov_y: 4.0f32.to_radians(), ..Camera::default() };
    let measure_wall_contrast_cam =
        |ctx: &GpuContext, ov: MaterialOverride, shading: ShadingModel, camera: Camera| -> f32 {
            let mut reg = AssetRegistry::empty();
            reg.set_material_override(mat::BRICK, ov).unwrap();
            let cfg = RenderConfig {
                quality: RayQuality::Low,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (w, h),
                debug_view: DebugView::Albedo,
                shading,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
            assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 1);
            let frame = reg.build_gpu_frame(&world, &[]);
            let scene = FrameScene {
                world: Some(&world),
                camera,
                meshes: Some(&frame),
                fog_density: 0.0,
                reset_history: true,
                ..FrameScene::default()
            };
            let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
            let row = h / 2;
            let (mut lo, mut hi) = (255.0f32, 0.0f32);
            for x in 16..(w - 16) {
                let p = px_rgb(&rgba, w, x, row);
                let luma = (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / 3.0;
                lo = lo.min(luma);
                hi = hi.max(luma);
            }
            hi - lo
        };
    let c_2048 =
        measure_wall_contrast_cam(&ctx, MaterialOverride::new(stripes_2048.clone()), ShadingModel::Physical, cam_2048);
    let mut demoted_1024 = AssetRegistry::empty();
    demoted_1024.set_texture_budget(3 * MeshTexClass::Large.bytes_with_mips() + 1024); // forces 2048 -> 1024
    demoted_1024.set_material_override(mat::BRICK, MaterialOverride::new(stripes_2048)).unwrap();
    let (alb_1024, _, _, s_1024) =
        demoted_1024.custom_pbr_layer_slices(demoted_1024.custom_pbr_slots[mat::BRICK as usize]).unwrap();
    assert_eq!(s_1024, 1024);
    let c_1024_ref = measure_wall_contrast_cam(
        &ctx,
        MaterialOverride::new(AtlasImage { width: 1024, height: 1024, rgba: alb_1024.to_vec() }),
        ShadingModel::Physical,
        cam_2048,
    );
    eprintln!("2048 stripes contrast: native 2048 = {c_2048:.1}, demoted 1024 = {c_1024_ref:.1}");
    assert!(c_2048 > 140.0, "2048 override lost high-frequency detail: contrast={c_2048:.1}");
    assert!(c_1024_ref < 30.0, "1024 demoted reference unexpectedly high contrast: {c_1024_ref:.1}");

    // 3. Baseline 256-layer device stores 1024 and 2048 cell overrides at 256 cleanly without validation errors.
    let small = create_headless_context_with_texture_layers(BackendPreference::Auto, 256)
        .expect("256-layer baseline headless context");
    let scope = small.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut breg = AssetRegistry::empty();
    breg.set_material_override(mat::BRICK, solid_override(1024, [210, 40, 40])).unwrap();
    breg.set_material_override(mat::CONCRETE, solid_override(2048, [40, 40, 210])).unwrap();
    let bcfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 64),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut br = Renderer::new(&small.device, &small.queue, &small.info, wgpu::TextureFormat::Rgba8Unorm, bcfg);
    br.upload_cells(&small.device, &small.queue, &gpu_cells);
    assert_eq!(br.upload_material_overrides(&small.device, &small.queue, &breg), 2);
    assert_eq!(br.large_mesh_texture_size(), 256);
    assert_eq!(br.huge_mesh_texture_size(), 256);
    let bframe = breg.build_gpu_frame(&world, &[]);
    let bscene = FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&bframe),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let bimg = br.render_to_rgba8(&small.device, &small.queue, &bscene).0;
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "baseline 256-layer device validation error: {err:?}");
    let wall_col = mean_patch_rgb(&bimg, 128, 64, 32, 4);
    assert!(close_rgb(wall_col, [210, 40, 40], 20.0), "baseline 1024 override wrong colour: {wall_col:?}");
}

#[test]
fn mesh_and_override_coexist_in_all_classes_in_either_upload_order() {
    let Some(ctx) = gpu_context_or_skip("mesh_and_override_coexist_in_all_classes_in_either_upload_order") else {
        return;
    };

    // 3-wide corridor looking east (+X) at three textured quads side-by-side (256, 1024, 2048)
    // in front of three cells whose back east walls carry 256, 1024, and 2048 cell overrides!
    let mut wb = WorldBuilder::new();
    let p = wb.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let mut world = wb.finish(LevelMeta::default());

    const MAT_256: u8 = 130;
    const MAT_1024: u8 = 131;
    const MAT_2048: u8 = 132;
    // Assign each east-most column cell its own wall material (y = 0 -> 256, y = 1 -> 1024, y = 2 -> 2048).
    world.cell_mut(p.at(2, 0)).wall_mat = MAT_256;
    world.cell_mut(p.at(2, 1)).wall_mat = MAT_1024;
    world.cell_mut(p.at(2, 2)).wall_mat = MAT_2048;

    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    const MESH_RED: [u8; 3] = [230, 30, 30];
    const MESH_GREEN: [u8; 3] = [30, 230, 30];
    const MESH_BLUE: [u8; 3] = [30, 30, 230];
    const OV_CYAN: [u8; 3] = [30, 220, 220];
    const OV_MAGENTA: [u8; 3] = [220, 30, 220];
    const OV_YELLOW: [u8; 3] = [220, 220, 30];
    const OV_ORANGE: [u8; 3] = [235, 130, 25];
    const MESH_PURPLE: [u8; 3] = [150, 40, 220];

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(single_quad_mesh("m256", MeshTexClass::Standard, MESH_RED), false).unwrap();
    reg.add_mesh(single_quad_mesh("m1024", MeshTexClass::Large, MESH_GREEN), false).unwrap();
    reg.add_mesh(single_quad_mesh("m2048", MeshTexClass::Huge, MESH_BLUE), false).unwrap();
    reg.set_material_override(MAT_256, solid_override(256, OV_CYAN)).unwrap();
    reg.set_material_override(MAT_1024, solid_override(1024, OV_MAGENTA)).unwrap();
    reg.set_material_override(MAT_2048, solid_override(2048, OV_YELLOW)).unwrap();

    // Place the 3 meshes at the bottom half (z = 0.05..0.85) in cells (2, 0), (2, 1), (2, 2) so
    // the upper half of each east wall (z = 1.1..1.8) shows the cell overrides above each mesh!
    let placements = [
        manifold_assets::MeshPlacement {
            mesh_id: "m256",
            pose: Pose::new(p.at(2, 0), 0.7, 0.5, 0.0),
            z_offset: 0.05,
            scale: 1.0,
            ..Default::default()
        },
        manifold_assets::MeshPlacement {
            mesh_id: "m1024",
            pose: Pose::new(p.at(2, 1), 0.7, 0.5, 0.0),
            z_offset: 0.05,
            scale: 1.0,
            ..Default::default()
        },
        manifold_assets::MeshPlacement {
            mesh_id: "m2048",
            pose: Pose::new(p.at(2, 2), 0.7, 0.5, 0.0),
            z_offset: 0.05,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);

    let (w, h) = (320u32, 240u32);
    let cam = Camera {
        cell: p.at(0, 1),
        pos: [0.3, 0.5, 1.0],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 65.0f32.to_radians(),
        ..Camera::default()
    };

    let render_order = |meshes_first: bool| -> (Renderer, Vec<u8>) {
        let cfg = RenderConfig {
            quality: RayQuality::Low,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (w, h),
            debug_view: DebugView::Albedo,
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        if meshes_first {
            let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 3);
        } else {
            assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 3);
            let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        }
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        (r, rgba)
    };

    let (mut r_a, img_a) = render_order(true);
    let (_r_b, img_b) = render_order(false);

    // Order A and Order B must produce identical pixels!
    assert_eq!(img_a, img_b, "upload_mesh_assets vs upload_material_overrides order changed rendered pixels");

    // Verify all 6 distinct colours are present in their expected screen regions:
    // Looking +X from y=1: y=2 (2048) is on the LEFT, y=1 (1024) is CENTER, y=0 (256) is RIGHT.
    // Upper half (y < h/2) shows east walls (overrides); lower half (y > h/2) shows meshes.
    let has_colour_in_box = |img: &[u8], x0: u32, x1: u32, y0: u32, y1: u32, want: [u8; 3]| -> usize {
        let mut hits = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let c = px_rgb(img, w, x, y).map(f32::from);
                if close_rgb(c, want, 22.0) {
                    hits += 1;
                }
            }
        }
        hits
    };

    let left = (0, w / 3);
    let mid = (w / 3, 2 * w / 3);
    let right = (2 * w / 3, w);
    let upper = (h / 6, h / 2);
    let lower = (h / 2, h * 5 / 6);

    assert!(has_colour_in_box(&img_a, right.0, right.1, lower.0, lower.1, MESH_RED) > 50, "missing 256 mesh");
    assert!(has_colour_in_box(&img_a, mid.0, mid.1, lower.0, lower.1, MESH_GREEN) > 50, "missing 1024 mesh");
    assert!(has_colour_in_box(&img_a, left.0, left.1, lower.0, lower.1, MESH_BLUE) > 50, "missing 2048 mesh");
    assert!(has_colour_in_box(&img_a, right.0, right.1, upper.0, upper.1, OV_CYAN) > 50, "missing 256 override");
    assert!(has_colour_in_box(&img_a, mid.0, mid.1, upper.0, upper.1, OV_MAGENTA) > 50, "missing 1024 override");
    assert!(has_colour_in_box(&img_a, left.0, left.1, upper.0, upper.1, OV_YELLOW) > 50, "missing 2048 override");

    // Incremental update: change 1024 override to orange + append a new 1024 mesh!
    reg.set_material_override(MAT_1024, solid_override(1024, OV_ORANGE)).unwrap();
    assert_eq!(r_a.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 3);
    assert_eq!(r_a.sync_material_overrides(&ctx.device, &ctx.queue, &reg), 0);

    reg.add_mesh(single_quad_mesh("m1024_new", MeshTexClass::Large, MESH_PURPLE), false).unwrap();
    let _ = r_a.append_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let placements2 = [
        placements[0].clone(),
        manifold_assets::MeshPlacement { mesh_id: "m1024_new", ..placements[1].clone() },
        placements[2].clone(),
    ];
    let frame2 = reg.build_gpu_frame(&world, &placements2);
    let scene2 = FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame2),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let img2 = r_a.render_to_rgba8(&ctx.device, &ctx.queue, &scene2).0;
    assert!(has_colour_in_box(&img2, mid.0, mid.1, upper.0, upper.1, OV_ORANGE) > 50, "sync 1024 override failed");
    assert!(has_colour_in_box(&img2, mid.0, mid.1, lower.0, lower.1, MESH_PURPLE) > 50, "append 1024 mesh failed");
    assert!(has_colour_in_box(&img2, left.0, left.1, upper.0, upper.1, OV_YELLOW) > 50, "2048 override clobbered");
    assert!(has_colour_in_box(&img2, right.0, right.1, upper.0, upper.1, OV_CYAN) > 50, "256 override clobbered");
}

#[test]
fn secondary_reflection_sees_1024_and_2048_cell_overrides() {
    let Some(ctx) = physical_context_or_skip("secondary_reflection_sees_1024_and_2048_cell_overrides") else {
        return;
    };

    // 2x1 room: east cell (1, 0) has MAT_MIRROR on its east wall; west cell (0, 0) has a
    // bright 1024 red (or 2048 blue) override on its west wall, illuminated by ceiling lights.
    let measure_mirror_spec = |class: MeshTexClass, rgb: [u8; 3]| -> [f32; 3] {
        let mut wb = WorldBuilder::new();
        let p = wb.euclidean_room(2, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
        let mut world = wb.finish(LevelMeta::default());
        const BACK_MAT: u8 = 140;
        world.cell_mut(p.at(0, 0)).wall_mat = BACK_MAT;
        world.cell_mut(p.at(1, 0)).wall_mat = mat::MIRROR;
        let bake = manifold_light::bake(&world, &manifold_light::BakeConfig::default());
        let gpu_cells = pack_cells(&world, &bake);

        let mut reg = AssetRegistry::empty();
        reg.set_material_override(BACK_MAT, solid_override(class.side(), rgb)).unwrap();

        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 96),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            denoise: Denoise::Raw,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        assert_eq!(r.upload_material_overrides(&ctx.device, &ctx.queue, &reg), 1);

        let cam = Camera {
            cell: p.at(1, 0),
            pos: [0.25, 0.5, 0.9],
            yaw: 0.0, // looking straight east at the east mirror wall (edge 0)
            pitch: 0.0,
            fov_y: 35.0f32.to_radians(),
            ..Camera::default()
        };
        let frame = reg.build_gpu_frame(&world, &[]);
        let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            post,
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let lt = read_light_targets(&ctx, &r);
        let mut sum = [0.0f64; 3];
        let mut cnt = 0u64;
        // Sample the central band of the east mirror wall (edge 0) so reflected rays hit the west wall.
        for y in 36..60u32 {
            for x in 48..80u32 {
                let idx = (y * 128 + x) as usize;
                let s = &g.samples[idx];
                if s.surf == GBufferSample::SURF_WALL && s.cell == p.at(1, 0) && s.index == 0 {
                    for ch in 0..3 {
                        sum[ch] += f64::from(lt.spec[idx][ch]);
                    }
                    cnt += 1;
                }
            }
        }
        assert!(cnt > 200, "too few mirror pixels: {cnt}");
        let inv = 1.0 / cnt as f64;
        [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
    };

    let spec_1024_red = measure_mirror_spec(MeshTexClass::Large, [235, 25, 25]);
    let spec_2048_blue = measure_mirror_spec(MeshTexClass::Huge, [25, 25, 235]);
    eprintln!("mirror spec: 1024 red = {spec_1024_red:?}, 2048 blue = {spec_2048_blue:?}");
    assert!(
        spec_1024_red[0] > 0.005 && spec_1024_red[0] > spec_1024_red[2] * 4.0,
        "secondary reflection missed 1024 red override: {spec_1024_red:?}"
    );
    assert!(
        spec_2048_blue[2] > 0.005 && spec_2048_blue[2] > spec_2048_blue[0] * 4.0,
        "secondary reflection missed 2048 blue override: {spec_2048_blue:?}"
    );
}

#[test]
fn default_renderer_initializes_procedural_material_means() {
    let Some(ctx) = physical_context_or_skip("default_renderer_initializes_procedural_material_means") else {
        return;
    };

    // Closed room with built-in materials (white_tile floor, plaster walls, ceiling lights).
    // Deliberately NEVER call `upload_material_overrides` on the renderer.
    let mut wb = WorldBuilder::new();
    let p = wb.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let mut world = wb.finish(LevelMeta::default());
    // Ensure all boundary walls are solid walls.
    for c in &mut world.cells {
        for e in &mut c.edges {
            if e.to == manifold_core::world::NO_CELL {
                e.kind = EdgeKind::Wall;
            }
        }
    }
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let frame = reg.build_gpu_frame(&world, &[]);

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::Probes,
        shading: ShadingModel::Physical,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let cam = Camera {
        cell: p.at(1, 1),
        pos: [0.5, 0.5, 0.9],
        yaw: 0.0,
        pitch: -0.2,
        fov_y: 60.0f32.to_radians(),
        ..Camera::default()
    };
    let post = manual_exposure(DEFAULT_PHYSICAL_EV100);
    for i in 0..8u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            post,
            fog_density: 0.0,
            reset_history: i == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }

    let lt = read_light_targets(&ctx, &r);
    let mean_probe_luma: f64 = lt
        .diff
        .iter()
        .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
        .sum::<f64>()
        / lt.diff.len().max(1) as f64;
    eprintln!("default renderer probe debug mean luma (no upload_material_overrides): {mean_probe_luma:.6}");
    assert!(
        mean_probe_luma > 1.0e-3,
        "probes shaded black on fresh Renderer::new without upload_material_overrides: luma={mean_probe_luma}"
    );
}
