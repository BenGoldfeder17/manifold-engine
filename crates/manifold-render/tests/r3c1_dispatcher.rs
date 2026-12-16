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
    DEFAULT_PHYSICAL_EV100, DebugView, FrameScene, GBufferSample, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel,
    UpscaleMode, ev100_to_exposure, light_shader_source_for, pack_aux_alpha, unpack_aux_alpha,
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
                        assert!(
                            sva.abs() < 1e-3 || (sva - 1.0).abs() < 1e-3,
                            "{id:?} Off surface px {i} sun_term.a={sva}"
                        );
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
        let hit = march(&f.world, gs.cell, orig, sdir, 96.0, 192);
        let cpu_lit = hit.surf == Surf::Sky
            || (hit.surf == Surf::Miss
                && hit.t >= 96.0 - 1.0e-4
                && (hit.cell as usize) < f.world.len()
                && (f.world.cell(hit.cell).ceil_mat == mat::SKY
                    || (f.world.cell(hit.cell).flags & flag::OPEN_BOUNDARY) != 0));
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

    let ev100 = DEFAULT_PHYSICAL_EV100;
    let p_exp = ev100_to_exposure(ev100);
    // WHITE_TILE has authored metallic 0.05 (R20), so `kd = (1 - F_avg(f0)) * (1 - 0.05)`.
    let tile_metallic = 0.05f32;
    let srgb_eotf_ch = |c: f32| -> f32 {
        let x = c.max(0.0);
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    let kd_for_srgb = |srgb: [f32; 4]| -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let base = srgb_eotf_ch(srgb[ch]);
            let f0 = 0.04 + (base - 0.04) * tile_metallic;
            let f_avg = f0 + (1.0 - f0) / 21.0;
            out[ch] = (1.0 - f_avg) * (1.0 - tile_metallic);
        }
        out
    };
    let lc = FrameScene::default().light_color;
    let lc_lin = [lc[0].powf(2.2), lc[1].powf(2.2), lc[2].powf(2.2)];
    let panel_rad = [
        3.8 * lc_lin[0] * STYL_TO_NITS,
        3.648 * lc_lin[1] * STYL_TO_NITS,
        3.268 * lc_lin[2] * STYL_TO_NITS,
    ];

    let panel_irr_midpoint = |pos: [f32; 3], centre: [f32; 3]| -> [f32; 3] {
        const N: usize = 64;
        let da = (0.52f64 / N as f64) * (0.32f64 / N as f64);
        let mut form = 0.0f64;
        for iy in 0..N {
            let qy = centre[1] as f64 + ((iy as f64 + 0.5) / N as f64 - 0.5) * 0.32;
            for ix in 0..N {
                let qx = centre[0] as f64 + ((ix as f64 + 0.5) / N as f64 - 0.5) * 0.52;
                let lx = qx - pos[0] as f64;
                let ly = qy - pos[1] as f64;
                let lz = centre[2] as f64 - pos[2] as f64;
                let d2 = (lx * lx + ly * ly + lz * lz).max(1.0e-8);
                let d = d2.sqrt();
                let cos_l = (lz / d).max(0.0);
                form += cos_l * cos_l * da / d2; // floor normal +z -> ndl == cos_l
            }
        }
        [
            (panel_rad[0] as f64 * form) as f32,
            (panel_rad[1] as f64 * form) as f32,
            (panel_rad[2] as f64 * form) as f32,
        ]
    };

    struct FloorSample {
        diff: Vec<[f32; 4]>,
        alb: Vec<[f32; 4]>,
        g: Vec<GBufferSample>,
        w: u32,
        h: u32,
    }
    let sample_floor_diff = |quality: RayQuality| -> FloorSample {
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (256, 144),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        let frames = 64u32;
        let mut acc: Vec<[f64; 3]> = Vec::new();
        let mut alb_rough: Vec<[f32; 4]> = Vec::new();
        let mut g_samples = Vec::new();
        let mut dims = (0u32, 0u32);
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(ev100),
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lt = read_light_targets(&ctx, &r);
            if f_idx == 0 {
                dims = (lt.width, lt.height);
                acc = vec![[0.0f64; 3]; lt.diff.len()];
                alb_rough = lt.albedo_rough;
                g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
            }
            for (sum, px) in acc.iter_mut().zip(&lt.diff) {
                sum[0] += f64::from(px[0]);
                sum[1] += f64::from(px[1]);
                sum[2] += f64::from(px[2]);
            }
        }
        let inv = 1.0 / frames as f64;
        let avg: Vec<[f32; 4]> =
            acc.iter().map(|s| [(s[0] * inv) as f32, (s[1] * inv) as f32, (s[2] * inv) as f32, 1.0]).collect();
        FloorSample { diff: avg, alb: alb_rough, g: g_samples, w: dims.0, h: dims.1 }
    };

    let off = sample_floor_diff(RayQuality::Off);
    let low = sample_floor_diff(RayQuality::Low);
    let high = sample_floor_diff(RayQuality::High);
    let (off_diff, low_diff, high_diff, high_alb, g_samples, rw, rh) =
        (off.diff, low.diff, high.diff, high.alb, high.g, high.w, high.h);

    let floor_mean = |buf: &[[f32; 4]]| -> f32 {
        let px: Vec<[f32; 4]> =
            buf.iter().zip(&g_samples).filter(|(_, g)| g.surf == GBufferSample::SURF_FLOOR).map(|(&c, _)| c).collect();
        assert!(px.len() > 200, "too few floor pixels: {}", px.len());
        mean_luminance(&px)
    };
    let m_off = floor_mean(&off_diff);
    let m_low = floor_mean(&low_diff);
    let m_high = floor_mean(&high_diff);
    assert!(m_high > 0.01, "physical High floor diff too dark: {m_high}");
    let err_low_high = (m_low - m_high).abs() / m_high;
    assert!(err_low_high <= 0.05, "Low vs High 1-pick mismatch: low={m_low} high={m_high} err={err_low_high:.4}");
    let err_off_high = (m_high - m_off).abs() / m_off;
    assert!(
        err_off_high <= 0.05,
        "High 1-pick vs Off all-luminaires mismatch: high={m_high} off={m_off} err={err_off_high:.4}"
    );

    // Check three interior floor patches (5x5 pixels around three points at least 0.5 cells from
    // outer room walls) against the exact 64x64 midpoint integral over all usable luminaires listed
    // by each pixel's cell. Using a 5x5 patch keeps Monte Carlo variance from 1-of-3 picks over 64
    // frames well under 8% and averages out procedural tile grout normal perturbation.
    let is_interior_floor = |x: u32, y: u32| -> bool {
        let gs = g_samples[(y * rw + x) as usize];
        if gs.surf != GBufferSample::SURF_FLOOR {
            return false;
        }
        let cx = gs.cell % 4;
        let cy = gs.cell / 4;
        let wx = cx as f32 + gs.pos[0];
        let wy = cy as f32 + gs.pos[1];
        (0.5..=3.5).contains(&wx) && (0.5..=2.5).contains(&wy)
    };
    let mut interior_centres: Vec<(u32, u32)> = Vec::new();
    for y in 2..(rh - 2) {
        for x in 2..(rw - 2) {
            let mut all_ok = true;
            'patch: for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if !is_interior_floor((x as i32 + dx) as u32, (y as i32 + dy) as u32) {
                        all_ok = false;
                        break 'patch;
                    }
                }
            }
            if all_ok {
                interior_centres.push((x, y));
            }
        }
    }
    assert!(
        interior_centres.len() >= 3,
        "need at least 3 interior floor 5x5 patches, found {}",
        interior_centres.len()
    );
    let picks = [
        interior_centres[interior_centres.len() / 6],
        interior_centres[interior_centres.len() / 2],
        interior_centres[interior_centres.len() * 5 / 6],
    ];
    for (cx_px, cy_px) in picks {
        let mut got_sum = 0.0f64;
        let mut exp_sum = 0.0f64;
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let idx = ((cy_px as i32 + dy) as u32 * rw + (cx_px as i32 + dx) as u32) as usize;
                let gs = g_samples[idx];
                let mut exp_irr = [0.0f32; 3];
                for lref in &baked.lights[gs.cell as usize] {
                    if lref.src != u32::MAX && world.cell(lref.src).light.lit() {
                        let irr = panel_irr_midpoint(gs.pos, lref.pos);
                        for ch in 0..3 {
                            exp_irr[ch] += irr[ch];
                        }
                    }
                }
                exp_sum += f64::from(0.2126 * exp_irr[0] + 0.7152 * exp_irr[1] + 0.0722 * exp_irr[2])
                    / f64::from(std::f32::consts::PI);
                let got_rgb = high_diff[idx];
                let kd = kd_for_srgb(high_alb[idx]);
                let g0 = got_rgb[0] / (p_exp * kd[0]);
                let g1 = got_rgb[1] / (p_exp * kd[1]);
                let g2 = got_rgb[2] / (p_exp * kd[2]);
                got_sum += f64::from(0.2126 * g0 + 0.7152 * g1 + 0.0722 * g2);
            }
        }
        let got_l = (got_sum / 25.0) as f32;
        let exp_l = (exp_sum / 25.0) as f32;
        let err = (got_l - exp_l).abs() / exp_l.max(1.0e-6);
        assert!(err <= 0.08, "interior floor patch ({cx_px},{cy_px}): got={got_l:.3} exp={exp_l:.3} err={err:.4}");
    }
}
