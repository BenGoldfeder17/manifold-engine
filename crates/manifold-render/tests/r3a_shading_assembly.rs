//! Tests for per-model shader source assembly and on-demand physical pipelines (R3a).

use manifold_render::fixtures::{
    FixtureId, fixture, render_fixture, render_fixture_with, run_look_hashes_for, upload_fixture,
};
use manifold_render::test_support::{gpu_context_or_skip, physical_context_or_skip};
use manifold_render::{
    DebugView, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode, gbuffer_shader_source_for,
    light_shader_source_for, physical_mode_support_for_flags, post_shader_source, resolve_shader_source_for, shading,
};
use serde::Deserialize;
use std::collections::HashSet;

#[test]
fn shading_model_names_and_default() {
    assert_eq!(ShadingModel::default(), ShadingModel::Stylised);
    assert_eq!(ShadingModel::from_name("PHYSICAL"), Some(ShadingModel::Physical));
    assert_eq!(ShadingModel::from_name("stylized"), Some(ShadingModel::Stylised));
    assert_eq!(ShadingModel::from_name("stylised"), Some(ShadingModel::Stylised));
    assert_eq!(ShadingModel::from_name("pbr"), None);
    for m in [ShadingModel::Stylised, ShadingModel::Physical] {
        assert_eq!(ShadingModel::from_name(m.name()), Some(m));
    }
    let de = ShadingModel::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new("physical"))
        .expect("deserialize physical");
    assert_eq!(de, ShadingModel::Physical);
    assert_eq!(RenderConfig::default().shading, ShadingModel::Stylised);
}

#[test]
fn physical_support_names_the_missing_flag() {
    let err = physical_mode_support_for_flags(wgpu::DownlevelFlags::empty()).unwrap_err();
    assert!(err.contains("FRAGMENT_WRITABLE_STORAGE"), "error missing flag name: {err}");
    assert!(physical_mode_support_for_flags(wgpu::DownlevelFlags::all()).is_ok());
}

#[test]
fn every_assembly_starts_with_its_physical_constant() {
    for (model, expect) in [
        (ShadingModel::Stylised, "const PHYSICAL: bool = false;"),
        (ShadingModel::Physical, "const PHYSICAL: bool = true;"),
    ] {
        for (name, src) in [
            ("gbuffer", gbuffer_shader_source_for(model)),
            ("light", light_shader_source_for(model)),
            ("resolve", resolve_shader_source_for(model)),
        ] {
            let first = src.lines().find(|l| !l.trim().is_empty()).expect("non-empty shader source");
            assert_eq!(first, expect, "{name} ({:?}) first line", model);
        }
    }
}

#[test]
fn assemblies_validate_with_naga_in_both_models() {
    let mut modules = Vec::new();
    for m in [ShadingModel::Stylised, ShadingModel::Physical] {
        let tag = m.name();
        modules.push((format!("gbuffer:{tag}"), gbuffer_shader_source_for(m)));
        modules.push((format!("light:{tag}"), light_shader_source_for(m)));
        modules.push((format!("resolve:{tag}"), resolve_shader_source_for(m)));
    }
    modules.push(("post".to_string(), post_shader_source().to_string()));
    for (name, src) in modules {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    }
}

#[test]
fn physical_light_assembly_swaps_only_the_variant_files() {
    let phys_only: HashSet<&str> = [
        "env.wgsl",
        "light_phys_brdf.wgsl",
        "light_phys_sky.wgsl",
        "phys_fog.wgsl",
        "light_phys_probe.wgsl",
        "light_phys_lights.wgsl",
        "cell_sample_light.wgsl",
        "light_phys_secondary.wgsl",
        "light_phys_jobs.wgsl",
    ]
    .into_iter()
    .collect();

    let styl_names: Vec<&str> = shading::light_files(ShadingModel::Stylised).iter().map(|(n, _)| *n).collect();
    let phys_names: Vec<&str> = shading::light_files(ShadingModel::Physical).iter().map(|(n, _)| *n).collect();

    assert_eq!(styl_names.iter().copied().collect::<HashSet<_>>().len(), styl_names.len(), "duplicate stylised file");
    assert_eq!(phys_names.iter().copied().collect::<HashSet<_>>().len(), phys_names.len(), "duplicate physical file");

    let normalized: Vec<&str> = phys_names
        .iter()
        .copied()
        .filter(|name| !phys_only.contains(name))
        .map(|name| match name {
            "light_phys.wgsl" => "light_styl.wgsl",
            "light_mesh_phys.wgsl" => "light_mesh_styl.wgsl",
            "light_cell_phys.wgsl" => "light_cell_styl.wgsl",
            other => other,
        })
        .collect();

    assert_eq!(normalized, styl_names);
}

#[test]
fn prepare_physical_compiles_once_and_times_it() {
    let Some(ctx) = physical_context_or_skip("prepare_physical_compiles_once_and_times_it") else {
        return;
    };
    let cfg = RenderConfig { output_size: (128, 72), shading: ShadingModel::Physical, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    assert!(!r.physical_ready());
    assert!(r.physical_compile_ms().is_none());

    let flags = ctx.adapter.get_downlevel_capabilities().flags;
    let ms = r.prepare_physical(&ctx.device, flags).expect("prepare_physical should succeed");
    assert!(ms > 0.0, "expected positive compile time, got {ms}");
    assert!(r.physical_ready());
    assert!(r.physical_compile_ms().is_some());
    let ct1 = r.compile_times();
    assert!(ct1.physical_naga_ms.is_some());
    assert!(ct1.physical_pipeline_ms.is_some());

    let ms2 = r.prepare_physical(&ctx.device, flags).expect("second prepare_physical should succeed");
    assert_eq!(ms2, 0.0);
    assert_eq!(r.compile_times(), ct1);
}

#[test]
fn refused_physical_renders_stylised() {
    let Some(ctx) = gpu_context_or_skip("refused_physical_renders_stylised") else {
        return;
    };
    let f = fixture(FixtureId::RoomLights);
    let base_cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let styl_frame = render_fixture(&ctx, &f, base_cfg, 1);

    let phys_cfg = RenderConfig { shading: ShadingModel::Physical, ..base_cfg };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, phys_cfg);
    let err1 = r.prepare_physical(&ctx.device, wgpu::DownlevelFlags::empty()).unwrap_err();
    assert!(err1.contains("FRAGMENT_WRITABLE_STORAGE"), "refusal missing flag: {err1}");
    assert!(!r.physical_ready());
    let err2 = r.prepare_physical(&ctx.device, wgpu::DownlevelFlags::empty()).unwrap_err();
    assert_eq!(err1, err2);

    upload_fixture(&ctx, &mut r, &f);
    let fallback_frame = render_fixture_with(&ctx, &mut r, &f, 1);
    assert_eq!(fallback_frame.rgba, styl_frame.rgba, "refused physical must render stylised");
}

#[test]
fn stylised_frames_are_unaffected_by_a_prepared_physical_set() {
    let Some(ctx) = physical_context_or_skip("stylised_frames_are_unaffected_by_a_prepared_physical_set") else {
        return;
    };
    let f = fixture(FixtureId::Meshes);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let ref_frame = render_fixture(&ctx, &f, cfg, 1);

    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags).expect("prepare_physical");
    upload_fixture(&ctx, &mut r, &f);
    let prepared_frame = render_fixture_with(&ctx, &mut r, &f, 1);

    assert_eq!(prepared_frame.rgba, ref_frame.rgba);
    assert_eq!(prepared_frame.resolved, ref_frame.resolved);
}

#[test]
fn physical_look_hashes_are_reproducible() {
    let Some(ctx) = physical_context_or_skip("physical_look_hashes_are_reproducible") else {
        return;
    };
    let a = run_look_hashes_for(&ctx, Some(FixtureId::Portals), ShadingModel::Physical);
    let b = run_look_hashes_for(&ctx, Some(FixtureId::Portals), ShadingModel::Physical);
    assert_eq!(a, b);
    assert_eq!(a.len(), 13);
    for line in &a {
        assert!(line.contains(" physical "), "missing ' physical ' in line: {line}");
    }
}
