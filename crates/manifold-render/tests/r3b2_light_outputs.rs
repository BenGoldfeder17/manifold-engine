//! Tests for the physical 4-target light output contract, `sun_term` binding 31,
//! `PhysicalTargets`, packing helpers, and physical resolve composition (R3b2).

use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::shading::{light_layout_entries, resolve_layout_entries};
use manifold_render::test_support::{
    gpu_context_or_skip, physical_context_or_skip, read_light_targets, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, RayQuality, RenderConfig, ShadingModel, UpscaleMode, light_shader_source_for, pack_aux_alpha,
    pack_diff_alpha, resolve_shader_source_for, unpack_aux_alpha, unpack_diff_alpha,
};
use std::collections::BTreeMap;

fn srgb_eotf_f32(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

#[test]
fn diff_alpha_packing_round_trips() {
    let n = 2000usize;
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..n {
        let z = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * i as f32;
        let v = [r * phi.cos(), r * phi.sin(), z];
        for indirect_valid in [false, true] {
            let a = pack_diff_alpha(v, indirect_valid);
            assert!(a.is_finite() && a == a.trunc() && (0.0..=2047.0).contains(&a), "a={a}");
            let (u, flag) = unpack_diff_alpha(a);
            assert_eq!(flag, indirect_valid);
            let dot = (v[0] * u[0] + v[1] * u[1] + v[2] * u[2]).clamp(-1.0, 1.0);
            let angle = dot.acos();
            // 5-bit (31-interval) octahedral quantization has a theoretical worst-case angular
            // error around 0.126 rad near cell corners around |z| ~ 0.3.
            assert!(angle <= 0.13, "angle {angle} rad exceeded 0.13 for v={v:?} u={u:?}");
        }
    }
    let zero = unpack_diff_alpha(0.0);
    assert_eq!(unpack_diff_alpha(f32::NAN), zero);
    assert_eq!(unpack_diff_alpha(-3.0), zero);
}

#[test]
fn aux_alpha_packing_round_trips() {
    for direct_valid in [false, true] {
        for class in 0..=7u32 {
            let a = pack_aux_alpha(direct_valid, class);
            assert!(a.is_finite() && a == a.trunc() && (0.0..=2047.0).contains(&a));
            assert_eq!(unpack_aux_alpha(a), (direct_valid, class));
        }
    }
    assert_eq!(unpack_aux_alpha(pack_aux_alpha(true, 9)), (true, 1));
    assert_eq!(unpack_aux_alpha(f32::NAN), (false, 0));
    assert_eq!(unpack_aux_alpha(-5.0), (false, 0));
}

#[test]
fn wgsl_packing_helpers_have_the_contract_signatures() {
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let find_fn = |name: &str| {
        module
            .functions
            .iter()
            .find_map(|(_, f)| (f.name.as_deref() == Some(name)).then_some(f))
            .unwrap_or_else(|| panic!("function `{name}` missing"))
    };

    let f32_s = naga::TypeInner::Scalar(naga::Scalar::F32);
    let bool_s = naga::TypeInner::Scalar(naga::Scalar::BOOL);
    let u32_s = naga::TypeInner::Scalar(naga::Scalar::U32);
    let vec3f = naga::TypeInner::Vector { size: naga::VectorSize::Tri, scalar: naga::Scalar::F32 };

    let pd = find_fn("pack_diff_alpha");
    assert_eq!(pd.arguments.len(), 2);
    assert_eq!(module.types[pd.arguments[0].ty].inner, vec3f);
    assert_eq!(module.types[pd.arguments[1].ty].inner, bool_s);
    assert_eq!(module.types[pd.result.as_ref().unwrap().ty].inner, f32_s);

    let ud = find_fn("unpack_diff_alpha");
    assert_eq!(ud.arguments.len(), 1);
    assert_eq!(module.types[ud.arguments[0].ty].inner, f32_s);
    assert_eq!(module.types[ud.result.as_ref().unwrap().ty].name.as_deref(), Some("DiffAlpha"));

    let pa = find_fn("pack_aux_alpha");
    assert_eq!(pa.arguments.len(), 2);
    assert_eq!(module.types[pa.arguments[0].ty].inner, bool_s);
    assert_eq!(module.types[pa.arguments[1].ty].inner, u32_s);
    assert_eq!(module.types[pa.result.as_ref().unwrap().ty].inner, f32_s);

    let ua = find_fn("unpack_aux_alpha");
    assert_eq!(ua.arguments.len(), 1);
    assert_eq!(module.types[ua.arguments[0].ty].inner, f32_s);
    assert_eq!(module.types[ua.result.as_ref().unwrap().ty].name.as_deref(), Some("AuxAlpha"));
}

#[test]
fn physical_light_layout_has_one_storage_texture() {
    let styl = light_layout_entries(ShadingModel::Stylised);
    assert!(
        !styl.iter().any(|e| matches!(e.ty, wgpu::BindingType::StorageTexture { .. })),
        "stylised light layout must not bind a storage texture"
    );

    let phys = light_layout_entries(ShadingModel::Physical);
    let storage_tex: Vec<&wgpu::BindGroupLayoutEntry> =
        phys.iter().filter(|e| matches!(e.ty, wgpu::BindingType::StorageTexture { .. })).collect();
    assert_eq!(storage_tex.len(), 1);
    assert_eq!(storage_tex[0].binding, 31);
    assert_eq!(
        storage_tex[0].ty,
        wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        }
    );
    assert!(storage_tex.len() as u32 <= wgpu::Limits::default().max_storage_textures_per_shader_stage);
}

#[test]
fn physical_resolve_layout_matches_the_contract() {
    let styl = resolve_layout_entries(ShadingModel::Stylised);
    let styl_ids: Vec<u32> = styl.iter().map(|e| e.binding).collect();
    assert_eq!(styl_ids, (0..=7).collect::<Vec<_>>());

    let phys = resolve_layout_entries(ShadingModel::Physical);
    let phys_ids: Vec<u32> = phys.iter().map(|e| e.binding).collect();
    assert_eq!(phys_ids, (0..=14).collect::<Vec<_>>());

    let mut kinds = BTreeMap::new();
    for e in &phys {
        let k = match e.ty {
            wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, .. } => "uniform",
            wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { .. }, .. } => "storage",
            wgpu::BindingType::Texture { .. } => "texture",
            wgpu::BindingType::Sampler(_) => "sampler",
            other => panic!("unexpected resolve binding type: {other:?}"),
        };
        kinds.insert(e.binding, k);
    }
    assert_eq!(kinds[&8], "uniform");
    assert_eq!(kinds[&9], "texture");
    assert_eq!(kinds[&10], "texture");
    assert_eq!(kinds[&11], "texture");
    assert_eq!(kinds[&12], "texture");
    assert_eq!(kinds[&13], "sampler");
    assert_eq!(kinds[&14], "texture");

    let module = naga::front::wgsl::parse_str(&resolve_shader_source_for(ShadingModel::Physical)).expect("parse");
    for (_, gv) in module.global_variables.iter() {
        let Some(rb) = &gv.binding else { continue };
        assert_eq!(rb.group, 0);
        let got = match gv.space {
            naga::AddressSpace::Uniform => "uniform",
            naga::AddressSpace::Storage { .. } => "storage",
            naga::AddressSpace::Handle => match module.types[gv.ty].inner {
                naga::TypeInner::Image { .. } => "texture",
                naga::TypeInner::Sampler { .. } => "sampler",
                ref o => panic!("unexpected handle {o:?}"),
            },
            other => panic!("unexpected space {other:?}"),
        };
        assert_eq!(kinds.get(&rb.binding).copied(), Some(got), "resolve binding {} mismatch", rb.binding);
    }
}

#[test]
fn physical_targets_are_written_and_composed() {
    let Some(ctx) = physical_context_or_skip("physical_targets_are_written_and_composed") else {
        return;
    };
    for id in [FixtureId::RoomLights, FixtureId::CourtyardSun] {
        // Fog in the physical resolve is added in R3c2; keep fog_density = 0.0 so this
        // composition check stays valid after R3c2 and R4.
        let mut f = fixture(id);
        f.fog_density = 0.0;
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            denoise: Denoise::Raw,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let _ = render_fixture_with(&ctx, &mut r, &f, 1);

        let lt = read_light_targets(&ctx, &r);
        let resolved = read_resolved_linear(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux target must exist in physical mode");
        let sun = lt.sun_term.as_ref().expect("sun_term target must exist in physical mode");
        let n = (lt.width * lt.height) as usize;
        assert_eq!(lt.diff.len(), n);
        assert_eq!(lt.spec.len(), n);
        assert_eq!(lt.albedo_rough.len(), n);
        assert_eq!(aux.len(), n);
        assert_eq!(sun.len(), n);
        assert_eq!(resolved.len(), n);

        for i in 0..n {
            let vis = sun[i][3].max(0.0);
            for ch in 0..3 {
                let alb_lin = srgb_eotf_f32(lt.albedo_rough[i][ch]);
                let want = (alb_lin * lt.diff[i][ch] + lt.spec[i][ch] + aux[i][ch] + sun[i][ch] * vis).max(0.0);
                let got = resolved[i][ch];
                let tol = 2.0e-3 + 2.0e-3 * want.abs();
                assert!(
                    (got - want).abs() <= tol,
                    "{id:?} px {i} ch {ch}: got {got}, want {want} (diff={}, spec={}, alb={}, aux={}, sun={}, vis={vis})",
                    lt.diff[i][ch],
                    lt.spec[i][ch],
                    lt.albedo_rough[i][ch],
                    aux[i][ch],
                    sun[i][ch],
                );
            }
        }
    }
}

#[test]
fn stylised_mode_allocates_no_physical_targets() {
    let Some(ctx) = physical_context_or_skip("stylised_mode_allocates_no_physical_targets") else {
        return;
    };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    assert!(read_light_targets(&ctx, &r).aux.is_none());
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    assert!(read_light_targets(&ctx, &r).aux.is_none());

    r.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags).expect("prepare_physical");
    r.config.shading = ShadingModel::Physical;
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    let lt = read_light_targets(&ctx, &r);
    assert!(lt.aux.is_some());
    assert!(lt.sun_term.is_some());
}

#[test]
fn refusal_creates_nothing() {
    let Some(ctx) = gpu_context_or_skip("refusal_creates_nothing") else {
        return;
    };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    assert!(r.prepare_physical(&ctx.device, wgpu::DownlevelFlags::empty()).is_err());
    r.config.shading = ShadingModel::Physical;
    upload_fixture(&ctx, &mut r, &f);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "wgpu validation error on refused physical render: {err:?}");
    assert!(read_light_targets(&ctx, &r).aux.is_none());
}
