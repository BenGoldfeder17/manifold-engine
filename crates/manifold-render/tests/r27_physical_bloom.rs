use manifold_core::view::{BloomMode, PHYSICAL_BLOOM_LEVELS};
use manifold_render::fixtures::{self, Fixture, FixtureId};
use manifold_render::{
    EV100_UNITY, GpuContext, PassId, RayQuality, RenderConfig, ShadingModel, UpscaleMode, test_support,
};

fn phys_config() -> RenderConfig {
    RenderConfig {
        shading: ShadingModel::Physical,
        output_size: (256, 144),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    }
}

fn metered_ev100(ctx: &GpuContext, f: &Fixture) -> f32 {
    let mut r = test_support::renderer_for(ctx, phys_config());
    fixtures::upload_fixture(ctx, &mut r, f);
    let mut s = f.scene(true);
    s.post = test_support::manual_exposure(EV100_UNITY);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
    let resolved = test_support::read_resolved_linear(ctx, &r);
    let m = test_support::mean_luminance(&resolved);
    assert!(m.is_finite() && m >= 1.0e-6, "metered_ev100: fixture luminance invalid ({m})");
    test_support::metered_ev100(&resolved)
}

fn expected_chain_bytes(output: (u32, u32)) -> u64 {
    let w0 = (output.0 / 2).max(1);
    let h0 = (output.1 / 2).max(1);
    let levels = (1 + w0.max(h0).ilog2()).min(PHYSICAL_BLOOM_LEVELS);
    let mut total = 0u64;
    for l in 0..levels {
        let wl = (w0 >> l).max(1);
        let hl = (h0 >> l).max(1);
        total += u64::from(wl) * u64::from(hl) * 8;
    }
    total
}

fn rgba_tv_luma(rgba: &[u8], w: u32, h: u32) -> f64 {
    let luma = |x: u32, y: u32| -> f64 {
        let i = ((y * w + x) * 4) as usize;
        0.2126 * f64::from(rgba[i]) + 0.7152 * f64::from(rgba[i + 1]) + 0.0722 * f64::from(rgba[i + 2])
    };
    let mut sum = 0.0_f64;
    for y in 0..h {
        for x in 0..w {
            let c = luma(x, y);
            if x + 1 < w {
                sum += (c - luma(x + 1, y)).abs();
            }
            if y + 1 < h {
                sum += (c - luma(x, y + 1)).abs();
            }
        }
    }
    sum
}

#[test]
fn physical_bloom_reaches_the_image() {
    let Some(ctx) = test_support::physical_context_or_skip("physical_bloom_reaches_the_image") else { return };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let ev = metered_ev100(&ctx, &f);

    let render_with = |mode: BloomMode, intensity: f32| -> Vec<u8> {
        let mut r = test_support::renderer_for(&ctx, phys_config());
        fixtures::upload_fixture(&ctx, &mut r, &f);
        let mut s = f.scene(true);
        s.post = test_support::manual_exposure(ev);
        s.post.bloom_mode = mode;
        s.post.bloom_intensity = intensity;
        r.render_to_rgba8(&ctx.device, &ctx.queue, &s).0
    };

    let base = render_with(BloomMode::Legacy, 0.0);
    let subtle = render_with(BloomMode::Physical, 0.05);
    let full = render_with(BloomMode::Physical, 1.0);

    let px_count = base.len() / 4;
    let diff_px = base
        .as_chunks::<4>()
        .0
        .iter()
        .zip(subtle.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0] != b[0] || a[1] != b[1] || a[2] != b[2])
        .count();
    let diff_frac = diff_px as f64 / px_count as f64;
    assert!(diff_frac >= 0.05, "Physical 0.05 differed in only {:.1}% pixels", diff_frac * 100.0);

    let tv_base = rgba_tv_luma(&base, 256, 144);
    let tv_full = rgba_tv_luma(&full, 256, 144);
    assert!(
        tv_full <= 0.25 * tv_base,
        "Physical 1.0 TV {tv_full:.1} > 25% of base TV {tv_base:.1} (ratio={:.3})",
        tv_full / tv_base.max(1.0)
    );
}

#[test]
fn legacy_is_unchanged_in_physical_mode() {
    let Some(ctx) = test_support::physical_context_or_skip("legacy_is_unchanged_in_physical_mode") else { return };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let ev = metered_ev100(&ctx, &f);

    let mut r1 = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r1, &f);
    let mut s1 = f.scene(true);
    s1.post = test_support::manual_exposure(ev);
    let a = r1.render_to_rgba8(&ctx.device, &ctx.queue, &s1).0;

    let mut r2 = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r2, &f);
    let mut s2 = f.scene(true);
    s2.post = test_support::manual_exposure(ev);
    s2.post.bloom_mode = BloomMode::Legacy;
    s2.post.bloom_intensity = 0.18;
    let b = r2.render_to_rgba8(&ctx.device, &ctx.queue, &s2).0;

    assert_eq!(a, b);
}

#[test]
fn stylised_mode_ignores_physical_bloom() {
    let Some(ctx) = test_support::gpu_context_or_skip("stylised_mode_ignores_physical_bloom") else { return };
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        output_size: (256, 144),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    };
    let mut f_leg = fixtures::fixture(FixtureId::RoomLights);
    f_leg.post.bloom_mode = BloomMode::Legacy;
    f_leg.post.bloom_intensity = 0.18;
    let mut f_phys = fixtures::fixture(FixtureId::RoomLights);
    f_phys.post.bloom_mode = BloomMode::Physical;
    f_phys.post.bloom_intensity = 0.18;

    let a = fixtures::render_fixture(&ctx, &f_leg, cfg, 1);
    let b = fixtures::render_fixture(&ctx, &f_phys, cfg, 1);
    assert_eq!(a.rgba, b.rgba);
}

#[test]
fn chain_follows_the_output_size() {
    let Some(ctx) = test_support::physical_context_or_skip("chain_follows_the_output_size") else { return };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let ev = metered_ev100(&ctx, &f);
    let mut r = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r, &f);

    assert_eq!(r.memory_report().bytes_of("manifold-bloom-phys-chain"), None);

    let mut s = f.scene(true);
    s.post = test_support::manual_exposure(ev);
    s.post.bloom_mode = BloomMode::Physical;
    s.post.bloom_intensity = 0.04;

    let scope1 = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
    assert!(pollster::block_on(scope1.pop()).is_none());
    assert_eq!(r.memory_report().bytes_of("manifold-bloom-phys-chain"), Some(expected_chain_bytes((256, 144))));

    r.config.output_size = (320, 180);
    let scope2 = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
    assert!(pollster::block_on(scope2.pop()).is_none());
    assert_eq!(r.memory_report().bytes_of("manifold-bloom-phys-chain"), Some(expected_chain_bytes((320, 180))));
}

#[test]
#[ignore]
fn physical_bloom_time() {
    let Some(ctx) = test_support::physical_context_or_skip("physical_bloom_time") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping physical_bloom_time: TIMESTAMP_QUERY unavailable");
        return;
    }
    let f = fixtures::fixture(FixtureId::RoomLights);
    let ev = metered_ev100(&ctx, &f);
    for size in [(2560, 1440), (3840, 2160)] {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            output_size: size,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            ..RenderConfig::default()
        };
        let mut r = test_support::renderer_for(&ctx, cfg);
        fixtures::upload_fixture(&ctx, &mut r, &f);
        r.set_gpu_timing(true);
        for (label, mode, intensity) in [("Legacy", BloomMode::Legacy, 0.18), ("Physical", BloomMode::Physical, 0.04)] {
            let mut bloom_ms = Vec::new();
            let mut post_ms = Vec::new();
            for i in 0..64u32 {
                let mut s = f.scene(i == 0);
                s.post = test_support::manual_exposure(ev);
                s.post.bloom_mode = mode;
                s.post.bloom_intensity = intensity;
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
                if let Some(timings) = r.gpu_pass_ms() {
                    for (id, ms) in &timings.passes {
                        if *id == PassId::Bloom {
                            bloom_ms.push(*ms);
                        } else if *id == PassId::Post {
                            post_ms.push(*ms);
                        }
                    }
                }
            }
            bloom_ms.sort_by(f64::total_cmp);
            post_ms.sort_by(f64::total_cmp);
            let med = |v: &[f64]| v.get(v.len() / 2).copied().unwrap_or(f64::NAN);
            eprintln!(
                "physical_bloom_time {}x{} {label}: Bloom={:.4} ms (n={}), Post={:.4} ms (n={})",
                size.0,
                size.1,
                med(&bloom_ms),
                bloom_ms.len(),
                med(&post_ms),
                post_ms.len()
            );
        }
    }
}
