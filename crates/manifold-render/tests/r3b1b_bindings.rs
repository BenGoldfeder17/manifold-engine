//! Tests for the stage-0 binding layouts, shared GPU records, spare-bit constants,
//! probe/denoise stubs, and the colour-mip seam (R3b1b).

use manifold_assets::mesh_texture::bleed_transparent_texels;
use manifold_assets::{
    GpuMeshMaterial, INST_CUTOUT_LEVEL_MASK, INST_CUTOUT_LEVEL_SHIFT, INST_FLAG_NO_PRIMARY, INST_FLAG_NO_SECONDARY,
    INST_FLAG_NO_SHADOW, INST_FLAG_SAMPLED_EMITTER, INST_FLAG_SHADOW_ONLY, INST_FLAG_VIEWMODEL,
    MESH_MAT_ALPHA_CUTOFF_SHIFT, MESH_MAT_AUTHORED, MESH_MAT_DOUBLE_SIDED, MESH_MAT_GRAIN_OFF, MESH_MAT_GRAIN_ON,
    MESH_MAT_NORMAL_GREEN_DOWN, MESH_MAT_SAMPLED_EMITTER, MESH_MAT_SUBSURFACE_SHIFT, MESH_MAT_THIN,
    MESH_MAT_TRANSLUCENCY_SHIFT, MESH_MAT_TRANSLUCENT_FOLIAGE, MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE,
    MESH_MATERIAL_COUNT, MESH_TEX_CLASS_MASK, MESH_TEX_HUGE_BITS, MESH_TEX_INDEX_MASK, MESH_TEX_LARGE_BIT,
    NO_MESH_MATERIAL, TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_HASHED_ALPHA, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW,
    TRI_FLAG_TRANSMISSIVE, TRI_FLAG_VERTEX_COLOR, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT, layer_mip_chain, mip_chain,
};
use manifold_render::fixtures::{ALL_FIXTURES, fixture, render_fixture};
use manifold_render::shading::{gbuffer_layout_entries, light_layout_entries};
use manifold_render::test_support::physical_context_or_skip;
use manifold_render::{
    CUSTOM_PBR_UNIFORM_BYTES, DebugView, RayQuality, RenderConfig, ShadingModel, UpscaleMode, denoise_shader_source,
    gbuffer_shader_source_for, light_shader_source_for, probe_shader_source,
};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Uniform,
    Storage,
    SampledTex,
    StorageTex,
    Sampler,
}

fn entry_kind(ty: wgpu::BindingType) -> Kind {
    match ty {
        wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, .. } => Kind::Uniform,
        wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { .. }, .. } => Kind::Storage,
        wgpu::BindingType::Texture { .. } => Kind::SampledTex,
        wgpu::BindingType::StorageTexture { .. } => Kind::StorageTex,
        wgpu::BindingType::Sampler(_) => Kind::Sampler,
        other => panic!("unexpected binding type: {other:?}"),
    }
}

fn global_kind(module: &naga::Module, gv: &naga::GlobalVariable) -> Kind {
    match gv.space {
        naga::AddressSpace::Uniform => Kind::Uniform,
        naga::AddressSpace::Storage { .. } => Kind::Storage,
        naga::AddressSpace::Handle => match module.types[gv.ty].inner {
            naga::TypeInner::Image { class: naga::ImageClass::Storage { .. }, .. } => Kind::StorageTex,
            naga::TypeInner::Image { .. } => Kind::SampledTex,
            naga::TypeInner::Sampler { .. } => Kind::Sampler,
            ref other => panic!("unexpected handle type: {other:?}"),
        },
        other => panic!("unexpected global space: {other:?}"),
    }
}

fn count_layout(entries: &[wgpu::BindGroupLayoutEntry]) -> (u32, u32, u32, u32, u32) {
    let mut seen = HashSet::new();
    let (mut tex, mut storage, mut uniform, mut sampler, mut storage_tex) = (0, 0, 0, 0, 0);
    for e in entries {
        assert!(seen.insert(e.binding), "duplicate binding index {}", e.binding);
        match entry_kind(e.ty) {
            Kind::SampledTex => tex += 1,
            Kind::Storage => storage += 1,
            Kind::Uniform => uniform += 1,
            Kind::Sampler => sampler += 1,
            Kind::StorageTex => storage_tex += 1,
        }
    }
    (tex, storage, uniform, sampler, storage_tex)
}

#[test]
fn layouts_fit_the_default_limits() {
    let limits = wgpu::Limits::default();

    let styl_entries = light_layout_entries(ShadingModel::Stylised);
    assert!(styl_entries.iter().all(|e| e.binding != 16), "binding 16 (t_custom_pbr) must be removed from stylised");
    let (tex, storage, uniform, sampler, storage_tex) = count_layout(&styl_entries);
    assert_eq!((tex, storage, uniform, sampler, storage_tex), (10, 8, 3, 1, 0));
    assert!(tex <= limits.max_sampled_textures_per_shader_stage);
    assert!(storage <= limits.max_storage_buffers_per_shader_stage);
    assert!(uniform <= limits.max_uniform_buffers_per_shader_stage);
    assert!(sampler <= limits.max_samplers_per_shader_stage);

    let phys_entries = light_layout_entries(ShadingModel::Physical);
    assert!(phys_entries.iter().all(|e| e.binding != 16), "binding 16 (t_custom_pbr) must be removed from physical");
    let (tex, storage, uniform, sampler, storage_tex) = count_layout(&phys_entries);
    assert_eq!((tex, storage, uniform, sampler), (14, 8, 5, 3));
    assert!(storage_tex <= limits.max_storage_textures_per_shader_stage);
    assert!(tex <= limits.max_sampled_textures_per_shader_stage);
    assert!(storage <= limits.max_storage_buffers_per_shader_stage);
    assert!(uniform <= limits.max_uniform_buffers_per_shader_stage);
    assert!(sampler <= limits.max_samplers_per_shader_stage);

    let (tex, storage, uniform, sampler, storage_tex) = count_layout(&gbuffer_layout_entries());
    assert_eq!((tex, storage, uniform, sampler, storage_tex), (4, 6, 2, 0, 0));
    assert!(tex <= limits.max_sampled_textures_per_shader_stage);
    assert!(storage <= limits.max_storage_buffers_per_shader_stage);
    assert!(uniform <= limits.max_uniform_buffers_per_shader_stage);
    assert!(sampler <= limits.max_samplers_per_shader_stage);
}

#[test]
fn every_wgsl_binding_is_in_its_layout() {
    let to_map = |entries: &[wgpu::BindGroupLayoutEntry]| -> BTreeMap<u32, Kind> {
        entries.iter().map(|e| (e.binding, entry_kind(e.ty))).collect()
    };
    let gbuf_map = to_map(&gbuffer_layout_entries());
    let light_styl_map = to_map(&light_layout_entries(ShadingModel::Stylised));
    let light_phys_map = to_map(&light_layout_entries(ShadingModel::Physical));

    for (name, src, map) in [
        ("gbuffer:stylised", gbuffer_shader_source_for(ShadingModel::Stylised), &gbuf_map),
        ("gbuffer:physical", gbuffer_shader_source_for(ShadingModel::Physical), &gbuf_map),
        ("light:stylised", light_shader_source_for(ShadingModel::Stylised), &light_styl_map),
        ("light:physical", light_shader_source_for(ShadingModel::Physical), &light_phys_map),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {name}:\n{e}"));
        for (_, gv) in module.global_variables.iter() {
            let Some(rb) = &gv.binding else { continue };
            assert_eq!(rb.group, 0, "{name}: binding {} not in group 0", rb.binding);
            let want = map
                .get(&rb.binding)
                .unwrap_or_else(|| panic!("{name}: WGSL declares binding {} absent from layout", rb.binding));
            let got = global_kind(&module, gv);
            assert_eq!(got, *want, "{name}: binding {} kind mismatch", rb.binding);
        }
    }

    // Probe module: every group-0 binding is either a physical light binding of the same kind or >= 32.
    let probe_mod = naga::front::wgsl::parse_str(&probe_shader_source()).expect("parse probe");
    for (_, gv) in probe_mod.global_variables.iter() {
        let Some(rb) = &gv.binding else { continue };
        assert_eq!(rb.group, 0);
        if rb.binding < 32 {
            let want = light_phys_map
                .get(&rb.binding)
                .unwrap_or_else(|| panic!("probe binding {} missing from physical light layout", rb.binding));
            assert_eq!(global_kind(&probe_mod, gv), *want, "probe binding {} kind mismatch", rb.binding);
        }
    }

    // Denoise module: every declared binding index appears once with a single kind.
    let denoise_mod = naga::front::wgsl::parse_str(&denoise_shader_source()).expect("parse denoise");
    let mut denoise_seen: BTreeMap<(u32, u32), Kind> = BTreeMap::new();
    for (_, gv) in denoise_mod.global_variables.iter() {
        let Some(rb) = &gv.binding else { continue };
        let k = global_kind(&denoise_mod, gv);
        assert!(denoise_seen.insert((rb.group, rb.binding), k).is_none(), "duplicate denoise binding {:?}", rb);
    }
}

#[test]
fn shared_records_match_their_wgsl_layout() {
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    let find_type = |name: &str| {
        module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("{name} missing from physical light WGSL"))
    };

    let (cp_h, _) = find_type("CustomPbrSlots");
    assert_eq!(layouter[cp_h].size as usize, 17_408);
    assert_eq!(CUSTOM_PBR_UNIFORM_BYTES, 17_408);

    let (gm_h, _) = find_type("GpuMeshMaterial");
    assert_eq!(layouter[gm_h].size as usize, 64);
    assert_eq!(std::mem::size_of::<GpuMeshMaterial>(), 64);

    let (mm_h, _) = find_type("MeshMaterials");
    assert_eq!(layouter[mm_h].size as usize, 65_536);
    assert_eq!(wgpu::Limits::default().max_uniform_buffer_binding_size as usize, 65_536);

    let (env_h, env_ty) = find_type("EnvUniforms");
    assert_eq!(layouter[env_h].size as usize, 512);
    let naga::TypeInner::Struct { members, .. } = &env_ty.inner else {
        panic!("EnvUniforms is not a struct");
    };
    let offsets: Vec<u32> = members.iter().map(|m| m.offset).collect();
    assert_eq!(offsets, vec![0, 16, 32, 48, 192, 208, 224, 240, 256, 272, 288, 304]);
}

#[test]
fn bit_constants_agree_between_rust_and_wgsl() {
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let wgsl_u32 = |name: &str| -> u32 {
        module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .map(|(_, c)| match module.global_expressions[c.init] {
                naga::Expression::Literal(naga::Literal::U32(v)) => v,
                ref other => panic!("unexpected init for {name}: {other:?}"),
            })
            .unwrap_or_else(|| panic!("WGSL constant {name} missing"))
    };

    let pairs: &[(&str, u32)] = &[
        ("MESH_TEX_LARGE_BIT", MESH_TEX_LARGE_BIT),
        ("MESH_TEX_CLASS_MASK", MESH_TEX_CLASS_MASK),
        ("MESH_TEX_HUGE_BITS", MESH_TEX_HUGE_BITS),
        ("MESH_TEX_INDEX_MASK", MESH_TEX_INDEX_MASK),
        ("INST_FLAG_VIEWMODEL", INST_FLAG_VIEWMODEL),
        ("INST_FLAG_NO_SHADOW", INST_FLAG_NO_SHADOW),
        ("INST_FLAG_SHADOW_ONLY", INST_FLAG_SHADOW_ONLY),
        ("INST_FLAG_NO_SECONDARY", INST_FLAG_NO_SECONDARY),
        ("INST_FLAG_NO_PRIMARY", INST_FLAG_NO_PRIMARY),
        ("INST_FLAG_ORDERED_BVH", manifold_assets::INST_FLAG_ORDERED_BVH),
        ("INST_FLAG_CLIPPED_BVH", manifold_assets::INST_FLAG_CLIPPED_BVH),
        ("INST_FLAG_SAMPLED_EMITTER", INST_FLAG_SAMPLED_EMITTER),
        ("INST_CUTOUT_LEVEL_SHIFT", INST_CUTOUT_LEVEL_SHIFT),
        ("INST_CUTOUT_LEVEL_MASK", INST_CUTOUT_LEVEL_MASK),
        ("TRI_MATERIAL_SHIFT", TRI_MATERIAL_SHIFT),
        ("TRI_MATERIAL_MASK", TRI_MATERIAL_MASK),
        ("TRI_FLAG_TRANSMISSIVE", TRI_FLAG_TRANSMISSIVE),
        ("TRI_FLAG_HASHED_ALPHA", TRI_FLAG_HASHED_ALPHA),
        ("TRI_FLAG_NO_SHADOW", TRI_FLAG_NO_SHADOW),
        ("TRI_FLAG_NO_SECONDARY", TRI_FLAG_NO_SECONDARY),
        ("TRI_FLAG_DOUBLE_SIDED", TRI_FLAG_DOUBLE_SIDED),
        ("TRI_FLAG_VERTEX_COLOR", TRI_FLAG_VERTEX_COLOR),
        ("MESH_MATERIAL_COUNT", MESH_MATERIAL_COUNT as u32),
        ("NO_MESH_MATERIAL", NO_MESH_MATERIAL),
        ("MESH_MAT_AUTHORED", MESH_MAT_AUTHORED),
        ("MESH_MAT_THIN", MESH_MAT_THIN),
        ("MESH_MAT_DOUBLE_SIDED", MESH_MAT_DOUBLE_SIDED),
        ("MESH_MAT_TRANSMISSIVE", MESH_MAT_TRANSMISSIVE),
        ("MESH_MAT_GRAIN_OFF", MESH_MAT_GRAIN_OFF),
        ("MESH_MAT_GRAIN_ON", MESH_MAT_GRAIN_ON),
        ("MESH_MAT_NORMAL_GREEN_DOWN", MESH_MAT_NORMAL_GREEN_DOWN),
        ("MESH_MAT_SAMPLED_EMITTER", MESH_MAT_SAMPLED_EMITTER),
        ("MESH_MAT_SUBSURFACE_SHIFT", MESH_MAT_SUBSURFACE_SHIFT),
        ("MESH_MAT_TRANSLUCENT_FOLIAGE", MESH_MAT_TRANSLUCENT_FOLIAGE),
        ("MESH_MAT_TRANSMISSION_SHIFT", MESH_MAT_TRANSMISSION_SHIFT),
        ("MESH_MAT_TRANSLUCENCY_SHIFT", MESH_MAT_TRANSLUCENCY_SHIFT),
        ("MESH_MAT_ALPHA_CUTOFF_SHIFT", MESH_MAT_ALPHA_CUTOFF_SHIFT),
    ];
    for &(name, rust_val) in pairs {
        assert_eq!(wgsl_u32(name), rust_val, "constant mismatch for {name}");
    }
}

#[test]
fn probe_module_needs_no_materials_library() {
    let src = probe_shader_source();
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("probe parse error:\n{e}"));
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    validator.validate(&module).unwrap_or_else(|e| panic!("probe validation error:\n{e:?}"));

    for (_, ty) in module.types.iter() {
        let name = ty.name.as_deref().unwrap_or("");
        assert_ne!(name, "MatIn", "probe module must not include materials library (found MatIn)");
        assert_ne!(name, "Surface", "probe module must not include materials library (found Surface)");
    }
    for (_, f) in module.functions.iter() {
        let name = f.name.as_deref().unwrap_or("");
        assert_ne!(name, "evaluate_material", "probe module must not include evaluate_material");
        assert_ne!(name, "eval_material_ext", "probe module must not include eval_material_ext");
    }
}

#[test]
fn layer_mip_chain_is_todays_bytes() {
    for size in [4u32, 16, 256] {
        let n = (size * size) as usize;
        let opaque: Vec<u8> = (0..n).flat_map(|i| [(i * 7) as u8, (i * 13) as u8, (i * 29) as u8, 255]).collect();
        let cutout: Vec<u8> = (0..n)
            .flat_map(|i| {
                let vis = (i / size as usize + i % size as usize).is_multiple_of(2);
                if vis { [200, 120, 60, 255] } else { [0, 0, 0, 0] }
            })
            .collect();
        let all_clear = vec![0u8; n * 4];

        for (idx, data) in [&opaque, &cutout, &all_clear].iter().enumerate() {
            let expected0 = bleed_transparent_texels(data, size).unwrap_or_else(|| (*data).clone());
            let mut expected = vec![expected0.clone()];
            expected.extend(mip_chain(&expected0, size));

            assert_eq!(layer_mip_chain(data, size, false), expected);
            // physical alpha mips of partly transparent layers: R72a (tests/r72a_coverage_mips.rs)
            if idx != 1 {
                assert_eq!(layer_mip_chain(data, size, true), expected);
            }
        }
    }
}

#[test]
fn physical_frames_bind_every_dummy() {
    let Some(ctx) = physical_context_or_skip("physical_frames_bind_every_dummy") else {
        return;
    };
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    for id in ALL_FIXTURES {
        let f = fixture(id);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (128, 72),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let _ = render_fixture(&ctx, &f, cfg, 1);
    }
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "wgpu validation error while rendering physical fixtures: {err:?}");
}
