//! Tests for physical secondary shading, probe-module binding safety, and resolve fog (R3c2).

use manifold_core::consts::mat;
use manifold_render::fixtures::{FixtureId, LOOK_SIZE, fixture, upload_fixture};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DebugView, EV100_UNITY, GBufferSample, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    light_shader_source_for, probe_shader_source, resolve_shader_source_for, shading,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

fn parse_and_validate(name: &str, src: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    module
}

fn collect_calls_in_block(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(inner) => collect_calls_in_block(inner, out),
            naga::Statement::If { accept, reject, .. } => {
                collect_calls_in_block(accept, out);
                collect_calls_in_block(reject, out);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_calls_in_block(&case.body, out);
                }
            }
            naga::Statement::Loop { body, continuing, .. } => {
                collect_calls_in_block(body, out);
                collect_calls_in_block(continuing, out);
            }
            naga::Statement::Call { function, .. } => out.push(*function),
            _ => {}
        }
    }
}

fn call_counts_by_caller(module: &naga::Module, callee_name: &str) -> BTreeMap<String, usize> {
    let target = module
        .functions
        .iter()
        .find_map(|(h, f)| (f.name.as_deref() == Some(callee_name)).then_some(h))
        .unwrap_or_else(|| panic!("function `{callee_name}` not found"));
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (_, f) in module.functions.iter() {
        let mut calls = Vec::new();
        collect_calls_in_block(&f.body, &mut calls);
        let n = calls.iter().filter(|&&h| h == target).count();
        if n > 0 {
            let caller = f.name.clone().unwrap_or_else(|| "<anon>".to_string());
            *counts.entry(caller).or_default() += n;
        }
    }
    for ep in &module.entry_points {
        let mut calls = Vec::new();
        collect_calls_in_block(&ep.function.body, &mut calls);
        let n = calls.iter().filter(|&&h| h == target).count();
        if n > 0 {
            *counts.entry(ep.name.clone()).or_default() += n;
        }
    }
    counts
}

fn extract_wgsl_fn_names(src: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("").trim_start();
        if let Some(rest) = code.strip_prefix("fn ")
            && let Some(paren) = rest.find('(')
        {
            let name = rest[..paren].trim();
            if !name.is_empty() {
                names.push(name.to_string());
            }
        }
    }
    names
}

fn is_allowed_probe_binding(b: u32) -> bool {
    matches!(b, 0..=7 | 15 | 17..=27 | 29) || b >= 32
}

fn srgb_eotf_ch(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn srgb_to_lin_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [rgb[0].max(0.0).powf(2.2), rgb[1].max(0.0).powf(2.2), rgb[2].max(0.0).powf(2.2)]
}

fn mean_luminance(pixels: &[[f32; 4]]) -> f32 {
    assert!(!pixels.is_empty());
    let sum: f64 =
        pixels.iter().map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])).sum();
    (sum / pixels.len() as f64) as f32
}

#[test]
fn one_secondary_site_and_no_material_switch_in_probes() {
    let light_phys = parse_and_validate("light:physical", &light_shader_source_for(ShadingModel::Physical));

    let sec_calls = call_counts_by_caller(&light_phys, "shade_secondary");
    let sec_total: usize = sec_calls.values().sum();
    assert_eq!(sec_total, 1, "expected 1 call site for shade_secondary, got {sec_calls:?}");

    let sample_calls = call_counts_by_caller(&light_phys, "cell_surface_sample");
    let sample_total: usize = sample_calls.values().sum();
    assert_eq!(sample_total, 1, "expected 1 call site for cell_surface_sample, got {sample_calls:?}");
    assert_eq!(
        sample_calls.get("shade_secondary").copied().unwrap_or(0),
        1,
        "cell_surface_sample must be called from shade_secondary: {sample_calls:?}"
    );

    let probe = parse_and_validate("probe", &probe_shader_source());
    let probe_fn_names: BTreeSet<&str> = probe.functions.iter().filter_map(|(_, f)| f.name.as_deref()).collect();
    for req in ["shade_secondary", "cell_surface_sample", "fog_apply"] {
        assert!(probe_fn_names.contains(req), "probe module missing `{req}`");
    }
    for forbidden in ["evaluate_material", "eval_material_ext"] {
        assert!(!probe_fn_names.contains(forbidden), "probe module must not contain `{forbidden}`");
    }

    let resolve_phys = parse_and_validate("resolve:physical", &resolve_shader_source_for(ShadingModel::Physical));
    let fog_calls = call_counts_by_caller(&resolve_phys, "fog_apply");
    assert!(fog_calls.values().sum::<usize>() >= 1, "physical resolve does not call fog_apply");

    // Prove the probe-module binding rule transitively across all physical shared files.
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let shared_files = [
        "light_phys_brdf.wgsl",
        "light_phys_lights.wgsl",
        "light_phys_secondary.wgsl",
        "light_phys_sky.wgsl",
        "phys_fog.wgsl",
        "light_phys_probe.wgsl",
        "cell_sample_probe.wgsl",
    ];
    let mut root_fns = Vec::new();
    for file in shared_files {
        let text = std::fs::read_to_string(src_dir.join(file)).unwrap_or_else(|e| panic!("read {file}: {e}"));
        let names = extract_wgsl_fn_names(&text);
        assert!(!names.is_empty(), "expected at least one fn in {file}");
        for n in names {
            root_fns.push((file, n));
        }
    }

    let fn_by_name: BTreeMap<&str, naga::Handle<naga::Function>> =
        probe.functions.iter().filter_map(|(h, f)| f.name.as_deref().map(|n| (n, h))).collect();

    for (file, fn_name) in root_fns {
        let start =
            *fn_by_name.get(fn_name.as_str()).unwrap_or_else(|| panic!("probe module missing `{fn_name}` from {file}"));
        let mut visited: BTreeSet<naga::Handle<naga::Function>> = BTreeSet::new();
        let mut queue: VecDeque<naga::Handle<naga::Function>> = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);

        while let Some(h) = queue.pop_front() {
            let func = &probe.functions[h];
            for (_, expr) in func.expressions.iter() {
                if let naga::Expression::GlobalVariable(gv) = *expr
                    && let Some(rb) = &probe.global_variables[gv].binding
                {
                    assert!(
                        is_allowed_probe_binding(rb.binding),
                        "probe fn `{fn_name}` ({file}) transitively reaches disallowed binding {} via `{}`",
                        rb.binding,
                        func.name.as_deref().unwrap_or("<anon>"),
                    );
                }
            }
            let mut callees = Vec::new();
            collect_calls_in_block(&func.body, &mut callees);
            for callee in callees {
                if visited.insert(callee) {
                    queue.push_back(callee);
                }
            }
        }
    }
}

#[test]
fn physical_reflections_show_the_scene() {
    let Some(ctx) = physical_context_or_skip("physical_reflections_show_the_scene") else { return };

    let mean_mirror_spec = |shading: ShadingModel| -> f32 {
        let mut f = fixture(FixtureId::Materials);
        if shading == ShadingModel::Physical {
            f.post = manual_exposure(DEFAULT_PHYSICAL_EV100);
        }
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: LOOK_SIZE,
            debug_view: DebugView::None,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let frames = 32u32;
        let mut mirror_mask: Vec<bool> = Vec::new();
        let mut acc: Vec<[f32; 4]> = Vec::new();
        for i in 0..frames {
            let scene = f.scene(i == 0);
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if i == 0 {
                let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
                mirror_mask = g
                    .samples
                    .iter()
                    .map(|s| {
                        s.surf == GBufferSample::SURF_WALL
                            && f.world.cells.get(s.cell as usize).is_some_and(|c| c.wall_mat == mat::MIRROR)
                    })
                    .collect();
                acc = vec![[0.0; 4]; mirror_mask.len()];
            }
            let lt = read_light_targets(&ctx, &r);
            for (sum, px) in acc.iter_mut().zip(&lt.spec) {
                for ch in 0..3 {
                    sum[ch] += px[ch];
                }
            }
        }
        let inv = 1.0 / frames as f32;
        let mirror_px: Vec<[f32; 4]> = acc
            .iter()
            .zip(&mirror_mask)
            .filter(|(_, is_m)| **is_m)
            .map(|(s, _)| [s[0] * inv, s[1] * inv, s[2] * inv, 1.0])
            .collect();
        assert!(mirror_px.len() > 200, "too few mirror pixels: {}", mirror_px.len());
        mean_luminance(&mirror_px)
    };

    let styl = mean_mirror_spec(ShadingModel::Stylised);
    let phys = mean_mirror_spec(ShadingModel::Physical);
    assert!(styl > 0.02, "stylised mirror spec too dark: {styl}");
    // Physical luminaires are 0.52 x 0.32 ceiling-panel area lights with inverse-square falloff,
    // Lambert 1/pi, and no corner-ambient fill, so at EV100 9 the reflected interior reads ~16 cd/m2
    // (~0.026 pre-exposed vs stylised ~0.222); R7b's `reflection_matches_direct_view` is the exact
    // radiometric check.
    let ratio = phys / styl;
    assert!(
        (0.05..=4.0).contains(&ratio),
        "mirror reflection out of [0.05, 4] band: phys={phys} styl={styl} ratio={ratio:.4}"
    );
}

#[test]
fn physical_gi_adds_light_at_ultra() {
    let Some(ctx) = physical_context_or_skip("physical_gi_adds_light_at_ultra") else { return };

    let mean_floor_diff = |quality: RayQuality, shading: ShadingModel| -> f32 {
        let mut f = fixture(FixtureId::RoomLights);
        if shading == ShadingModel::Physical {
            f.post = manual_exposure(DEFAULT_PHYSICAL_EV100);
        }
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: LOOK_SIZE,
            debug_view: DebugView::None,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let frames = 32u32;
        let mut floor_mask: Vec<bool> = Vec::new();
        let mut acc: Vec<[f32; 4]> = Vec::new();
        for i in 0..frames {
            let scene = f.scene(i == 0);
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if i == 0 {
                let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
                floor_mask = g.samples.iter().map(|s| s.surf == GBufferSample::SURF_FLOOR).collect();
                acc = vec![[0.0; 4]; floor_mask.len()];
            }
            let lt = read_light_targets(&ctx, &r);
            for (sum, px) in acc.iter_mut().zip(&lt.diff) {
                for ch in 0..3 {
                    sum[ch] += px[ch];
                }
            }
        }
        let inv = 1.0 / frames as f32;
        let floor_px: Vec<[f32; 4]> = acc
            .iter()
            .zip(&floor_mask)
            .filter(|(_, is_f)| **is_f)
            .map(|(s, _)| [s[0] * inv, s[1] * inv, s[2] * inv, 1.0])
            .collect();
        assert!(floor_px.len() > 200, "too few floor pixels: {}", floor_px.len());
        mean_luminance(&floor_px)
    };

    let high_styl = mean_floor_diff(RayQuality::High, ShadingModel::Stylised);
    let ultra_styl = mean_floor_diff(RayQuality::Ultra, ShadingModel::Stylised);
    let high_phys = mean_floor_diff(RayQuality::High, ShadingModel::Physical);
    let ultra_phys = mean_floor_diff(RayQuality::Ultra, ShadingModel::Physical);

    let d_styl = ultra_styl - high_styl;
    let d_phys = ultra_phys - high_phys;
    assert!(
        d_styl > 0.02 * high_styl,
        "room_lights stylised GI gain too small: high={high_styl} ultra={ultra_styl} d={d_styl}"
    );
    assert!(
        d_phys > 0.02 * high_phys,
        "room_lights physical GI gain too small: high={high_phys} ultra={ultra_phys} d={d_phys}"
    );
}

#[test]
fn physical_resolve_fogs_far_surfaces() {
    let Some(ctx) = physical_context_or_skip("physical_resolve_fogs_far_surfaces") else { return };
    let mut f = fixture(FixtureId::RoomLights);
    f.post = manual_exposure(EV100_UNITY);
    assert!(!f.sky.enabled, "room_lights must have sky disabled");
    assert!((f.fog_density - 0.02).abs() < 1e-6, "room_lights fog_density changed: {}", f.fog_density);
    let fog_lin = srgb_to_lin_rgb(f.fog_color);

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: LOOK_SIZE,
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };

    // Pass 1: fog_density = 0.02
    {
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let scene = f.scene(true);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let sun = lt.sun_term.as_ref().expect("sun_term");
        let resolved = r.read_resolved(&ctx.device, &ctx.queue).expect("resolved");
        assert_eq!((resolved.width, resolved.height), (lt.width, lt.height));

        let mut far_count = 0usize;
        for i in 0..resolved.color.len() {
            let s = &g.samples[i];
            let is_surf = s.surf != 0 && s.surf != 1 && s.surf != 12;
            if is_surf && s.t > 2.0 {
                far_count += 1;
                let fog_t = (1.0 - (-0.02 * s.t).exp()).clamp(0.0, 1.0);
                let vis = sun[i][3].max(0.0);
                for ch in 0..3 {
                    let alb = srgb_eotf_ch(lt.albedo_rough[i][ch]);
                    let comp = alb * lt.diff[i][ch] + lt.spec[i][ch] + aux[i][ch] + sun[i][ch] * vis;
                    let expect = (comp * (1.0 - fog_t) + fog_lin[ch] * fog_t).max(0.0);
                    let got = resolved.color[i][ch];
                    let tol = 2e-3 + 2e-3 * expect.max(got);
                    assert!(
                        (got - expect).abs() <= tol,
                        "fogged pixel {i} ch {ch}: got={got} expect={expect} tol={tol} t={}",
                        s.t
                    );
                }
            }
        }
        assert!(
            far_count * 10 >= resolved.color.len(),
            "too few far surface pixels (t > 2): {far_count} / {}",
            resolved.color.len()
        );
    }

    // Pass 2: fog_density = 0.0 -> resolved equals composition directly.
    {
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let mut scene = f.scene(true);
        scene.fog_density = 0.0;
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let lt = read_light_targets(&ctx, &r);
        let aux = lt.aux.as_ref().expect("aux");
        let sun = lt.sun_term.as_ref().expect("sun_term");
        let resolved = r.read_resolved(&ctx.device, &ctx.queue).expect("resolved");
        for i in 0..resolved.color.len() {
            let vis = sun[i][3].max(0.0);
            for ch in 0..3 {
                let alb = srgb_eotf_ch(lt.albedo_rough[i][ch]);
                let expect = (alb * lt.diff[i][ch] + lt.spec[i][ch] + aux[i][ch] + sun[i][ch] * vis).max(0.0);
                let got = resolved.color[i][ch];
                let tol = 2e-3 + 2e-3 * expect.max(got);
                assert!((got - expect).abs() <= tol, "unfogged pixel {i} ch {ch}: got={got} expect={expect}");
            }
        }
    }
}

#[test]
fn secondary_sky_uses_the_root_direction() {
    for mirrored in [false, true] {
        for code in 0..4u32 {
            let packed = shading::pack_pending_chart(mirrored, code);
            assert_eq!(shading::pending_chart(packed), (u32::from(mirrored), code));
            for cam_mirrored in [false, true] {
                let flip = mirrored != cam_mirrored;
                for v in [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, -0.7, 0.68], [-0.5, 0.4, -0.75]] {
                    let (m_bit, r_code) = shading::pending_chart(packed);
                    let d_hit = shading::dir_in_hit_chart(v, r_code, flip);
                    let d_root = shading::dir_hit_to_root(d_hit, r_code, (m_bit != 0) != cam_mirrored, cam_mirrored);
                    let expect = if cam_mirrored { [-v[0], v[1], v[2]] } else { v };
                    for ch in 0..3 {
                        assert!(
                            (d_root[ch] - expect[ch]).abs() < 1e-6,
                            "mirrored={mirrored} code={code} cam_mirrored={cam_mirrored} v={v:?}: got={d_root:?} expect={expect:?}"
                        );
                    }
                }
            }
        }
    }

    let light_phys = parse_and_validate("light:physical", &light_shader_source_for(ShadingModel::Physical));
    let pc_calls = call_counts_by_caller(&light_phys, "pending_chart");
    assert!(
        pc_calls.get("shade_secondary").copied().unwrap_or(0) >= 1,
        "shade_secondary must call pending_chart: {pc_calls:?}"
    );
    let root_calls = call_counts_by_caller(&light_phys, "dir_hit_to_root");
    assert!(
        root_calls.get("shade_secondary").copied().unwrap_or(0) >= 1,
        "shade_secondary must call dir_hit_to_root: {root_calls:?}"
    );
}
