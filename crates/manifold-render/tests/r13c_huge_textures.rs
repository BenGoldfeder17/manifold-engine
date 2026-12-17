//! GPU upload, growth by doubling, baseline-device 256 storage, and placeholder invariance for
//! 2048x2048 mesh texture layers at binding 22 (R13c).

use manifold_assets::mesh_texture::layer_levels;
use manifold_assets::{
    AssetRegistry, CoordSpace, HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, MESH_TEX_SIZE, MeshAsset, MeshImportOptions,
    MeshLayerKind, MeshMaterial, MeshNode, MeshTexClass, PartBuilder, TextureSize, mip_level_count,
    reduce_layer_of_kind,
};
use manifold_render::fixtures::{FixtureId, LOOK_SIZE, fixture, render_fixture_with, upload_fixture};
use manifold_render::{
    BackendPreference, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    create_headless_context_with_texture_layers, huge_mesh_texture_size_for, test_support,
};
use std::time::Instant;

fn make_colour_2048(left: [u8; 4], right: [u8; 4]) -> Vec<u8> {
    let s = HUGE_MESH_TEX_SIZE as usize;
    let mut row = Vec::with_capacity(s * 4);
    for x in 0..s {
        row.extend_from_slice(if x < s / 2 { &left } else { &right });
    }
    let mut out = Vec::with_capacity(HUGE_MESH_TEX_BYTES);
    for _ in 0..s {
        out.extend_from_slice(&row);
    }
    out
}

fn make_striped_normal_2048() -> Vec<u8> {
    let s = HUGE_MESH_TEX_SIZE as usize;
    let a = [190u8, 128, 220, 255];
    let b = [66u8, 128, 220, 255];
    let mut row = Vec::with_capacity(s * 4);
    for x in 0..s {
        row.extend_from_slice(if x % 2 == 0 { &a } else { &b });
    }
    let mut out = Vec::with_capacity(HUGE_MESH_TEX_BYTES);
    for _ in 0..s {
        out.extend_from_slice(&row);
    }
    out
}

fn make_striped_data_2048() -> Vec<u8> {
    let s = HUGE_MESH_TEX_SIZE as usize;
    let mut row = Vec::with_capacity(s * 4);
    for x in 0..s {
        let v = if x % 2 == 0 { 0u8 } else { 255u8 };
        row.extend_from_slice(&[v, v, v, 255]);
    }
    let mut out = Vec::with_capacity(HUGE_MESH_TEX_BYTES);
    for _ in 0..s {
        out.extend_from_slice(&row);
    }
    out
}

fn mesh_with_huge_layers(id: &str, layers: Vec<Vec<u8>>, mat: Option<MeshMaterial>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MeshTexClass::Huge.word(0));
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let mut part = pb.finish();
    let mats = match mat {
        Some(m) => {
            part.surface.material = 1;
            vec![m]
        }
        None => Vec::new(),
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S2048),
    )
    .with_huge_textures(layers)
    .with_materials(mats)
}

fn test_renderer(ctx: &manifold_render::GpuContext) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: LOOK_SIZE,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg)
}

#[test]
fn huge_layers_upload_with_their_kind() {
    let Some(ctx) = test_support::gpu_context_or_skip("huge_layers_upload_with_their_kind") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    let colour = make_colour_2048([220, 40, 40, 255], [40, 60, 220, 255]);
    let normal = make_striped_normal_2048();
    let mat = MeshMaterial {
        name: "huge_pair".into(),
        base_layer: MeshTexClass::Huge.word(0),
        normal_layer: MeshTexClass::Huge.word(1),
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    reg.add_mesh(mesh_with_huge_layers("pair", vec![colour.clone(), normal.clone()], Some(mat)), false).unwrap();

    let mut r = test_renderer(&ctx);
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(r.huge_mesh_texture_layers(), (2, 2));

    let stored_size = r.huge_mesh_texture_size();
    let last_level = mip_level_count(stored_size) - 1;
    let check_levels = [0u32, 1, last_level];

    let expected_colour = if stored_size < HUGE_MESH_TEX_SIZE {
        reduce_layer_of_kind(&colour, HUGE_MESH_TEX_SIZE, stored_size, MeshLayerKind::Colour)
    } else {
        colour
    };
    let colour_chain = layer_levels(&expected_colour, stored_size, MeshLayerKind::Colour, false);
    for &lvl in &check_levels {
        let gpu = r
            .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(0), lvl)
            .expect("read colour huge layer");
        assert_eq!(gpu, colour_chain[lvl as usize], "colour huge layer mip {lvl} mismatch");
    }

    let expected_normal = if stored_size < HUGE_MESH_TEX_SIZE {
        reduce_layer_of_kind(&normal, HUGE_MESH_TEX_SIZE, stored_size, MeshLayerKind::Normal)
    } else {
        normal
    };
    let normal_chain = layer_levels(&expected_normal, stored_size, MeshLayerKind::Normal, false);
    for &lvl in &check_levels {
        let gpu = r
            .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(1), lvl)
            .expect("read normal huge layer");
        assert_eq!(gpu, normal_chain[lvl as usize], "normal huge layer mip {lvl} mismatch");
    }
}

#[test]
fn the_huge_array_grows_by_doubling_and_keeps_old_layers() {
    let Some(ctx) = test_support::gpu_context_or_skip("the_huge_array_grows_by_doubling_and_keeps_old_layers") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    let mut r = test_renderer(&ctx);

    let layer0 = make_colour_2048([240, 120, 30, 255], [30, 200, 180, 255]);
    reg.add_mesh(mesh_with_huge_layers("h0", vec![layer0], None), false).unwrap();
    let w1 = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(r.huge_mesh_texture_layers(), (1, 1));
    assert!(w1.as_deref().is_none_or(|s| !s.contains("growing")), "first upload should not report growth: {w1:?}");
    let l0_mip3_initial =
        r.read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(0), 3).expect("read layer 0 mip 3");

    // Append 2nd layer: capacity 1 -> 2, growth warning returned, layer 0 mip 3 preserved.
    let layer1 = make_colour_2048([50, 220, 50, 255], [220, 50, 220, 255]);
    reg.add_mesh(mesh_with_huge_layers("h1", vec![layer1], None), false).unwrap();
    let w2 = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg).expect("expected growth warning on 1 -> 2");
    assert_eq!(r.huge_mesh_texture_layers(), (2, 2));
    assert!(w2.contains("growing the 2048 mesh texture array") && w2.contains("MiB copied"), "warning: {w2}");
    let l0_mip3_after2 = r
        .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(0), 3)
        .expect("read layer 0 mip 3 after 1->2");
    assert_eq!(l0_mip3_after2, l0_mip3_initial, "layer 0 mip 3 changed after 1 -> 2 growth");

    // Append 3rd layer: capacity 2 -> 4, growth warning returned, layer 0 mip 3 preserved.
    let layer2 = make_colour_2048([80, 80, 250, 255], [250, 240, 60, 255]);
    reg.add_mesh(mesh_with_huge_layers("h2", vec![layer2], None), false).unwrap();
    let w3 = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg).expect("expected growth warning on 2 -> 4");
    assert_eq!(r.huge_mesh_texture_layers(), (3, 4));
    assert!(w3.contains("growing the 2048 mesh texture array") && w3.contains("MiB copied"), "warning: {w3}");
    let l0_mip3_after3 = r
        .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(0), 3)
        .expect("read layer 0 mip 3 after 2->4");
    assert_eq!(l0_mip3_after3, l0_mip3_initial, "layer 0 mip 3 changed after 2 -> 4 growth");
}

#[test]
fn baseline_devices_store_2048_layers_at_256() {
    // Also check pure Limits helper directly for low 2D dimension.
    let mut low_dim = wgpu::Limits::downlevel_defaults();
    low_dim.max_texture_array_layers = 512;
    low_dim.max_texture_dimension_2d = 1024;
    assert_eq!(huge_mesh_texture_size_for(&low_dim), MESH_TEX_SIZE);

    let ctx = match create_headless_context_with_texture_layers(BackendPreference::Auto, 256) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("baseline_devices_store_2048_layers_at_256: skipped ({e})");
            return;
        }
    };
    let mut r = test_renderer(&ctx);
    assert_eq!(r.huge_mesh_texture_size(), MESH_TEX_SIZE);

    let mut reg = AssetRegistry::empty();
    let stripes = make_striped_data_2048();
    let mat = MeshMaterial {
        name: "striped_orm".into(),
        orm_layer: MeshTexClass::Huge.word(0),
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    reg.add_mesh(mesh_with_huge_layers("orm_2048", vec![stripes], Some(mat)), false).unwrap();

    let warn = r
        .upload_mesh_assets(&ctx.device, &ctx.queue, &reg)
        .expect("baseline device should warn about storing 2048 layers at 256");
    assert!(warn.contains("baseline") && warn.contains("256x256"), "unexpected baseline warning: {warn}");

    let level0 = r
        .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Huge.word(0), 0)
        .expect("read reduced data layer level 0");
    assert_eq!(level0.len(), (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize);
    // Alternating 0 / 255 stripes box-filtered as Data average to 128 across every texel.
    for px in level0.as_chunks::<4>().0 {
        assert_eq!(px[0], 128, "expected Data average 128, got {px:?}");
        assert_eq!(px[1], 128);
        assert_eq!(px[2], 128);
        assert_eq!(px[3], 255);
    }
}

#[test]
fn no_huge_layers_keep_the_placeholder() {
    let Some(ctx) = test_support::gpu_context_or_skip("no_huge_layers_keep_the_placeholder") else {
        return;
    };
    let f = fixture(FixtureId::Meshes);
    assert!(f.registry.huge_mesh_textures.is_empty());

    let mut r_plain = test_renderer(&ctx);
    upload_fixture(&ctx, &mut r_plain, &f);
    assert_eq!(r_plain.huge_mesh_texture_layers(), (0, 0));
    let frame_plain = render_fixture_with(&ctx, &mut r_plain, &f, 1);

    let mut r_assets = test_renderer(&ctx);
    upload_fixture(&ctx, &mut r_assets, &f);
    let warn = r_assets.upload_mesh_assets(&ctx.device, &ctx.queue, &f.registry);
    assert!(warn.is_none(), "unexpected warning: {warn:?}");
    assert_eq!(r_assets.huge_mesh_texture_layers(), (0, 0));
    let frame_assets = render_fixture_with(&ctx, &mut r_assets, &f, 1);

    assert_eq!(frame_assets.rgba, frame_plain.rgba, "RGBA output differed with empty huge array");
    assert_eq!(frame_assets.resolved, frame_plain.resolved, "resolved HDR differed with empty huge array");
}

#[test]
#[ignore]
fn bench_huge_memory_and_growth_copy() {
    let Some(ctx) = test_support::gpu_context_or_skip("bench_huge_memory_and_growth_copy") else {
        return;
    };
    let sample = make_colour_2048([210, 140, 80, 255], [70, 130, 200, 255]);

    for count in [1usize, 3, 9] {
        let mut reg = AssetRegistry::empty();
        for i in 0..count {
            reg.add_mesh(mesh_with_huge_layers(&format!("m{i}"), vec![sample.clone()], None), false).unwrap();
        }
        let mut r = test_renderer(&ctx);
        let t0 = Instant::now();
        let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mem = r.memory_report();
        let bytes = mem.bytes_of("manifold-mesh-tex-huge-array").unwrap_or(0);
        println!(
            "huge layers={count} (uploaded/cap={:?}, size={}): memory_report manifold-mesh-tex-huge-array = {:.2} MiB ({bytes} B), upload={dt_ms:.2} ms",
            r.huge_mesh_texture_layers(),
            r.huge_mesh_texture_size(),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }

    // Time growing from 8 to 16 layers via append_mesh_assets (9th layer appended).
    let mut reg = AssetRegistry::empty();
    for i in 0..8 {
        reg.add_mesh(mesh_with_huge_layers(&format!("g{i}"), vec![sample.clone()], None), false).unwrap();
    }
    let mut r = test_renderer(&ctx);
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(r.huge_mesh_texture_layers(), (8, 8));

    // Measure single-layer append without growth (e.g. 9 -> 10) vs 8 -> 16 growth (8 -> 9).
    reg.add_mesh(mesh_with_huge_layers("g8", vec![sample.clone()], None), false).unwrap();
    let t_grow = Instant::now();
    let warn = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let grow_ms = t_grow.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(r.huge_mesh_texture_layers(), (9, 16));

    reg.add_mesh(mesh_with_huge_layers("g9", vec![sample], None), false).unwrap();
    let t_append = Instant::now();
    let _ = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let append_ms = t_append.elapsed().as_secs_f64() * 1000.0;
    println!(
        "8->16 growth append (incl. 1-layer CPU mips + 8-layer GPU copy): {grow_ms:.2} ms (warn={warn:?}); steady 1-layer append (no growth): {append_ms:.2} ms (growth delta={:+.2} ms)",
        grow_ms - append_ms
    );
}
