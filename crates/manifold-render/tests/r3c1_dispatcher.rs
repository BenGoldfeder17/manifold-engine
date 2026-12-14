//! Tests for the physical light-pass job dispatcher, caps, valid bits, pending-hit slots,
//! sun visibility, roughness reflection gate, and 1-pick luminaire estimator (R3c1).

use manifold_assets::INST_FLAG_VIEWMODEL;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, flag, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::march::{Surf, march};
use manifold_core::topo::find_relative_xf;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::shading::{chart_basis, chart_code, dir_hit_to_root, dir_in_hit_chart};
use manifold_render::test_support::{
    manual_exposure, mean_luminance, physical_context_or_skip, read_light_targets, renderer_for,
};
use manifold_render::{
    DebugView, EV100_UNITY, FrameScene, GBufferSample, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    light_shader_source_for, pack_aux_alpha, unpack_aux_alpha,
};

fn naga_const_u32(module: &naga::Module, name: &str) -> u32 {
    module
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some(name))
        .map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => v,
            ref e => panic!("unexpected literal for {name}: {e:?}"),
        })
        .unwrap_or_else(|| panic!("constant {name} missing"))
}

fn naga_const_i32(module: &naga::Module, name: &str) -> i32 {
    module
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some(name))
        .map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::I32(v)) => v,
            ref e => panic!("unexpected literal for {name}: {e:?}"),
        })
        .unwrap_or_else(|| panic!("constant {name} missing"))
}

fn naga_const_f32(module: &naga::Module, name: &str) -> f32 {
    module
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some(name))
        .map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::F32(v)) => v,
            ref e => panic!("unexpected literal for {name}: {e:?}"),
        })
        .unwrap_or_else(|| panic!("constant {name} missing"))
}

fn type_sig(module: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
    let t = &module.types[ty];
    if let Some(name) = &t.name {
        return name.clone();
    }
    match &t.inner {
        naga::TypeInner::Scalar(s) => format!("{:?}", s.kind),
        naga::TypeInner::Vector { size, scalar } => format!("vec{:?}<{:?}>", size, scalar.kind),
        naga::TypeInner::Pointer { base, space } => format!("ptr<{space:?},{}>", type_sig(module, *base)),
        other => format!("{other:?}"),
    }
}

#[test]
fn caps_partition_the_loop_bound() {
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let cap_sun = naga_const_u32(&module, "CAP_SUN");
    let cap_light = naga_const_u32(&module, "CAP_LIGHT");
    let cap_refl = naga_const_u32(&module, "CAP_REFL");
    let cap_slot_b = naga_const_u32(&module, "CAP_SLOT_B");
    let cap_slot_sun = naga_const_u32(&module, "CAP_SLOT_SUN");
    let bound = naga_const_i32(&module, "PHYS_LOOP_BOUND");

    assert_eq!(bound as u32, cap_sun + 2 * cap_light + cap_refl + cap_slot_b + 2 * cap_slot_sun);
    assert_eq!(bound, 1032);
    assert!((naga_const_f32(&module, "REFLECT_MAX_ROUGHNESS") - 0.6).abs() < 1e-6);
    assert!((naga_const_f32(&module, "EMITTER_SPEC_SPLIT") - 0.2).abs() < 1e-6);
    assert!((naga_const_f32(&module, "PROBE_SCALE") - 0.015625).abs() < 1e-9);
}

#[test]
fn stubs_are_one_line_and_match_the_physical_signatures() {
    let styl = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Stylised)).expect("parse styl");
    let phys = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse phys");
    let styl_src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/light_styl.wgsl"))
        .expect("read light_styl.wgsl");

    let stubs = [
        "phys_job_is_shadow",
        "phys_miss_pixel",
        "phys_sky_pixel",
        "phys_begin_pixel",
        "phys_start_job",
        "phys_active_job",
        "phys_tick",
        "phys_abort_job",
        "phys_resolve_step",
        "phys_finish_pixel",
    ];

    fn find_fn<'a>(m: &'a naga::Module, name: &str) -> &'a naga::Function {
        m.functions
            .iter()
            .find_map(|(_, f)| (f.name.as_deref() == Some(name)).then_some(f))
            .unwrap_or_else(|| panic!("function `{name}` missing"))
    }

    for name in stubs {
        let fs = find_fn(&styl, name);
        let fp = find_fn(&phys, name);
        assert_eq!(fs.arguments.len(), fp.arguments.len(), "{name}: arg count mismatch");
        for (i, (a, b)) in fs.arguments.iter().zip(&fp.arguments).enumerate() {
            assert_eq!(type_sig(&styl, a.ty), type_sig(&phys, b.ty), "{name}: arg {i} type mismatch");
        }
        let rs = fs.result.as_ref().map(|r| type_sig(&styl, r.ty));
        let rp = fp.result.as_ref().map(|r| type_sig(&phys, r.ty));
        assert_eq!(rs, rp, "{name}: return type mismatch");

        let needle = format!("fn {name}(");
        let matching_lines: Vec<&str> = styl_src.lines().filter(|l| l.trim_start().starts_with(&needle)).collect();
        assert_eq!(matching_lines.len(), 1, "{name}: expected 1 line in light_styl.wgsl");
        let line = matching_lines[0];
        assert!(line.contains('{') && line.contains('}'), "{name}: stub must be one line: {line}");
    }
}

#[test]
fn chart_helpers_invert_each_other() {
    let mut dirs = Vec::new();
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in -1..=1 {
                if ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                let v = [ix as f32, iy as f32, iz as f32];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                dirs.push([v[0] / len, v[1] / len, v[2] / len]);
            }
        }
    }
    assert_eq!(dirs.len(), 26);

    for r in 0..4u32 {
        for f in [false, true] {
            for &v in &dirs {
                let h = dir_in_hit_chart(v, r, f);
                let back0 = dir_hit_to_root(h, r, f, false);
                let back1 = dir_hit_to_root(h, r, f, true);
                for ch in 0..3 {
                    assert!((back0[ch] - v[ch]).abs() < 1e-5, "r={r} f={f} v={v:?} back0={back0:?}");
                    let want1 = if ch == 0 { -v[0] } else { v[ch] };
                    assert!((back1[ch] - want1).abs() < 1e-5, "r={r} f={f} v={v:?} back1={back1:?}");
                }
            }
        }
    }

    for r in 0..4u32 {
        for m in [false, true] {
            for s in [false, true] {
                let f = m != s;
                assert_eq!(chart_code(chart_basis(r, f), m, s), r);
            }
        }
    }

    // Verify chart_code / dir_in_hit_chart against manifold_core::topo::Xf on `portals` doorways.
    let f = fixture(FixtureId::Portals);
    let root = f.camera.cell;
    for target in [9u32, 13, 18, 22] {
        let xf = find_relative_xf(&f.world, root, target, 8).expect("path through portals");
        let basis_e1 = xf.dir([1.0, 0.0]);
        let code = chart_code(basis_e1, xf.mirror, false);
        for &v in &dirs {
            let expected = xf.dir([v[0], v[1]]);
            let got = dir_in_hit_chart(v, code, xf.mirror);
            assert!((got[0] - expected[0]).abs() < 1e-5 && (got[1] - expected[1]).abs() < 1e-5);
        }
    }
}

#[test]
fn physical_outputs_follow_the_contract() {
    let Some(ctx) = physical_context_or_skip("physical_outputs_follow_the_contract") else {
        return;
    };
    for id in ALL_FIXTURES {
        let f = fixture(id);
        let cell_count = f.world.len() as u32;
        for quality in [RayQuality::Off, RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
            let cfg = RenderConfig {
                quality,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (128, 72),
                debug_view: DebugView::None,
                shading: ShadingModel::Physical,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r, &f);
            let _ = render_fixture_with(&ctx, &mut r, &f, 1);

            let lt = read_light_targets(&ctx, &r);
            let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            let aux = lt.aux.as_ref().expect("aux");
            let sun = lt.sun_term.as_ref().expect("sun_term");
            let n = (lt.width * lt.height) as usize;
            let mut sky_pixels = 0usize;
            let mut sky_lum_sum = 0.0f64;

            for i in 0..n {
                for px in [lt.diff[i], lt.spec[i], lt.albedo_rough[i], aux[i], sun[i]] {
                    assert!(px.iter().all(|v| v.is_finite()), "{id:?} {quality:?} px {i} non-finite: {px:?}");
                }
                let da = lt.diff[i][3];
                let aa = aux[i][3];
                assert!(da == da.trunc() && (0.0..=2047.0).contains(&da), "{id:?} {quality:?} px {i} diff.a={da}");
                assert!(aa == aa.trunc() && (0.0..=2047.0).contains(&aa), "{id:?} {quality:?} px {i} aux.a={aa}");

                let sa = lt.spec[i][3];
                assert!(
                    (sa - (-1.0)).abs() < 1e-3 || (sa - (-2.0)).abs() < 1e-3 || (0.0..=32.0 + 1e-3).contains(&sa),
                    "{id:?} {quality:?} px {i} spec.a={sa}"
                );
                let sva = sun[i][3];
                assert!(
                    (sva - (-1.0)).abs() < 1e-3 || (0.0..=1.0 + 1e-3).contains(&sva),
                    "{id:?} {quality:?} px {i} sun_term.a={sva}"
                );

                let gs = g.samples[i];
                let is_bg = gs.surf == 0 || gs.surf == 1 || gs.surf == 12 || gs.cell >= cell_count;
                if is_bg {
                    assert_eq!(lt.diff[i][0..3], [0.0, 0.0, 0.0], "{id:?} bg diff != 0");
                    assert!((sva - (-1.0)).abs() < 1e-3, "{id:?} bg sun_term.a={sva}");
                    assert!((aa - pack_aux_alpha(false, 0)).abs() < 1e-3, "{id:?} bg aux.a={aa}");
                    if gs.surf == 12 {
                        sky_pixels += 1;
                        sky_lum_sum += f64::from(0.2126 * aux[i][0] + 0.7152 * aux[i][1] + 0.0722 * aux[i][2]);
                    }
                } else {
                    let (direct_valid, _) = unpack_aux_alpha(aa);
                    assert!(direct_valid, "{id:?} {quality:?} surface px {i} had direct_valid == false");
                    if quality == RayQuality::Off {
                        let is_vm = gs
                            .mesh_hit()
                            .is_some_and(|(idx, _)| g.instances[idx as usize].meta[2] & INST_FLAG_VIEWMODEL != 0);
                        if !is_vm {
                            assert!(sva.abs() < 1e-3, "{id:?} Off non-vm px {i} sun_term.a={sva}");
                        } else {
                            assert!(
                                sva.abs() < 1e-3 || (sva - 1.0).abs() < 1e-3,
                                "{id:?} Off vm px {i} sun_term.a={sva}"
                            );
                        }
                    }
                }
            }

            if id == FixtureId::CourtyardSun && quality == RayQuality::High {
                assert!(sky_pixels > 0, "courtyard_sun must show sky pixels");
                assert!(sky_lum_sum / sky_pixels as f64 > 0.0, "courtyard_sun sky aux luminance must be > 0");
            }
        }
    }
}

#[test]
fn sun_visibility_agrees_with_the_cpu_march() {
    let Some(ctx) = physical_context_or_skip("sun_visibility_agrees_with_the_cpu_march") else {
        return;
    };
    let f = fixture(FixtureId::CourtyardSun);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);

    let lt = read_light_targets(&ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let sun = lt.sun_term.as_ref().expect("sun_term");

    let sdir = f.sky.sun_dir;
    let slen = (sdir[0] * sdir[0] + sdir[1] * sdir[1] + sdir[2] * sdir[2]).sqrt();
    let sdir = [sdir[0] / slen, sdir[1] / slen, sdir[2] / slen];

    let mut tested = 0usize;
    let mut agreed = 0usize;
    let mut lit_count = 0usize;
    let mut shadowed_count = 0usize;

    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_FLOOR {
            continue;
        }
        let sun_lum = 0.2126 * sun[i][0] + 0.7152 * sun[i][1] + 0.0722 * sun[i][2];
        if sun_lum <= 0.0 {
            continue;
        }
        tested += 1;
        let orig = [
            gs.pos[0] + gs.normal[0] * 0.005,
            gs.pos[1] + gs.normal[1] * 0.005,
            gs.pos[2] + gs.normal[2] * 0.005,
        ];
        let hit = march(&f.world, gs.cell, orig, sdir, 24.0, 192);
        let cpu_lit = hit.surf == Surf::Sky
            || (hit.surf == Surf::Miss
                && hit.t >= 24.0 - 1.0e-4
                && (hit.cell as usize) < f.world.len()
                && (f.world.cell(hit.cell).flags & flag::OPEN_BOUNDARY) != 0);
        let gpu_lit = sun[i][3] > 0.5;
        if gpu_lit {
            lit_count += 1;
        } else {
            shadowed_count += 1;
        }
        if cpu_lit == gpu_lit {
            agreed += 1;
        }
    }

    assert!(tested > 100, "too few sunlit floor pixels tested: {tested}");
    let ratio = agreed as f64 / tested as f64;
    let lit_ratio = lit_count as f64 / tested as f64;
    let shad_ratio = shadowed_count as f64 / tested as f64;
    assert!(ratio >= 0.95, "sun visibility agreement {ratio:.4} < 0.95 ({agreed}/{tested})");
    assert!(lit_ratio >= 0.10, "lit ratio {lit_ratio:.4} < 0.10");
    assert!(shad_ratio >= 0.05, "shadowed ratio {shad_ratio:.4} < 0.05");
}

#[test]
fn reflection_gate_is_by_roughness() {
    let Some(ctx) = physical_context_or_skip("reflection_gate_is_by_roughness") else {
        return;
    };
    let f = fixture(FixtureId::Meshes);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);

    let lt = read_light_targets(&ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mut gloss_total = 0usize;
    let mut gloss_refl = 0usize;
    let mut matte_total = 0usize;
    let mut matte_refl = 0usize;

    for (i, gs) in g.samples.iter().enumerate() {
        let Some((inst_idx, _)) = gs.mesh_hit() else {
            continue;
        };
        if g.instances[inst_idx as usize].meta[2] & INST_FLAG_VIEWMODEL != 0 {
            continue;
        }
        let rough = lt.albedo_rough[i][3];
        let has_refl = lt.spec[i][3] >= 0.0;
        if rough < 0.2 {
            gloss_total += 1;
            if has_refl {
                gloss_refl += 1;
            }
        } else if rough > 0.85 {
            matte_total += 1;
            if has_refl {
                matte_refl += 1;
            }
        }
    }

    assert!(gloss_total >= 20, "expected >= 20 gloss sphere pixels, got {gloss_total}");
    assert!(matte_total >= 20, "expected >= 20 matte sphere pixels, got {matte_total}");
    let gloss_ratio = gloss_refl as f64 / gloss_total as f64;
    assert!(gloss_ratio >= 0.90, "gloss sphere reflection ratio {gloss_ratio:.4} < 0.90 ({gloss_refl}/{gloss_total})");
    assert_eq!(matte_refl, 0, "0.9-roughness sphere should have 0 reflection rays, got {matte_refl}/{matte_total}");
}

#[test]
fn one_pick_matches_four_luminaires_on_average() {
    let Some(ctx) = physical_context_or_skip("one_pick_matches_four_luminaires_on_average") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(4, 3, 0.0, 1.5, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.cell_mut(p.at(1, 1)).light = Light::On;
    b.cell_mut(p.at(3, 2)).light = Light::On;
    b.cell_mut(p.at(3, 0)).light = Light::On;
    let world = b.finish(LevelMeta {
        name: "r3c1_pick_room".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(p.at(0, 0), 0.35, 0.35, 0.62),
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);
    let camera = Camera { cell: p.at(0, 0), pos: [0.35, 0.35, EYE], yaw: 0.62, pitch: -0.18, ..Camera::default() };

    let mean_floor_diff = |quality: RayQuality, shading: ShadingModel| -> f32 {
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (256, 144),
            debug_view: DebugView::None,
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let frames = 64u32;
        let mut acc: Vec<[f32; 4]> = Vec::new();
        let mut floor_mask: Vec<bool> = Vec::new();
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                sky: world.meta.sky,
                fog_density: 0.0,
                post: if shading == ShadingModel::Physical { manual_exposure(EV100_UNITY) } else { Default::default() },
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if f_idx == 0 {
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

    let styl_low = mean_floor_diff(RayQuality::Low, ShadingModel::Stylised);
    let phys_low = mean_floor_diff(RayQuality::Low, ShadingModel::Physical);
    assert!(styl_low > 0.05, "stylised Low floor diff too dark: {styl_low}");
    let err_low = (phys_low - styl_low).abs() / styl_low;
    assert!(err_low <= 0.10, "Low pick mismatch: phys={phys_low} styl={styl_low} err={err_low:.4}");

    let styl_high = mean_floor_diff(RayQuality::High, ShadingModel::Stylised);
    let phys_high = mean_floor_diff(RayQuality::High, ShadingModel::Physical);
    let err_high = (phys_high - styl_high).abs() / styl_high;
    assert!(err_high <= 0.10, "High pick mismatch: phys={phys_high} styl={styl_high} err={err_high:.4}");

    let styl_ultra = mean_floor_diff(RayQuality::Ultra, ShadingModel::Stylised);
    let phys_ultra = mean_floor_diff(RayQuality::Ultra, ShadingModel::Physical);
    let err_ultra = (phys_ultra - styl_ultra).abs() / styl_ultra;
    assert!(err_ultra <= 0.10, "Ultra pick mismatch: phys={phys_ultra} styl_ultra={styl_ultra} err={err_ultra:.4}");
}
