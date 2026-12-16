//! GPU memory report and texture footprint tests (R1b).

use std::collections::BTreeSet;

use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{gpu_context_or_skip, physical_context_or_skip, renderer_for};
use manifold_render::{RenderConfig, ShadingModel, UpscaleMode, texture_footprint};

const MODULE_DUMMIES: [(&str, u64); 7] = [
    ("manifold-env-uniforms", 512),
    ("manifold-blue-noise", 32_768),
    ("manifold-mesh-materials", 65_536),
    ("manifold-env-map", 8),
    ("manifold-probe-atlas", 8),
    ("manifold-light-profiles", 4_096),
    ("manifold-cell-runs", 16),
];

const TARGETS_256X144: [(&str, u64); 12] = [
    ("manifold-g-pos-t", 589_824),
    ("manifold-g-ids", 294_912),
    ("manifold-g-norm-mot", 294_912),
    ("manifold-diff-irrad", 294_912),
    ("manifold-spec-em", 294_912),
    ("manifold-albedo-rough", 147_456),
    ("manifold-resolved-hdr", 294_912),
    ("manifold-upscale-depth", 147_456),
    ("manifold-upscale-motion", 147_456),
    ("manifold-bloom-quarter", 18_432),
    ("manifold-hud-overlay", 147_456),
    ("manifold-upscale-out-hdr#0", 294_912),
];

#[test]
fn texture_footprints() {
    let ext = |w, h, d| wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d };

    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Rgba8Unorm, ext(256, 256, 3), wgpu::TextureDimension::D2, 9, 1),
        1_048_572
    );
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Rgba16Float, ext(100, 50, 1), wgpu::TextureDimension::D2, 1, 1),
        40_000
    );
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Rgba32Float, ext(7, 3, 1), wgpu::TextureDimension::D2, 1, 1),
        336
    );
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Bc7RgbaUnorm, ext(10, 10, 1), wgpu::TextureDimension::D2, 1, 1),
        144
    );
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Depth32Float, ext(100, 100, 1), wgpu::TextureDimension::D2, 1, 1),
        40_000
    );
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Depth24PlusStencil8, ext(2, 2, 1), wgpu::TextureDimension::D2, 1, 1),
        16
    );
    assert_eq!(texture_footprint(wgpu::TextureFormat::Rgba8Unorm, ext(4, 4, 4), wgpu::TextureDimension::D3, 3, 1), 292);
    assert_eq!(texture_footprint(wgpu::TextureFormat::Rgba8Unorm, ext(4, 4, 4), wgpu::TextureDimension::D2, 3, 1), 336);
    assert_eq!(
        texture_footprint(wgpu::TextureFormat::Rgba8Unorm, ext(8, 8, 1), wgpu::TextureDimension::D2, 1, 4),
        1_024
    );
}

#[test]
fn report_lists_every_target_at_its_size() {
    let Some(ctx) = gpu_context_or_skip("report_lists_every_target_at_its_size") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);

    let rep = r.memory_report();
    let rep2 = r.memory_report();
    assert_eq!(rep, rep2, "two consecutive memory reports must be equal");

    let mut labels = BTreeSet::new();
    let mut sum = 0u64;
    for e in &rep.entries {
        assert!(e.bytes > 0, "entry {} has 0 bytes", e.label);
        assert!(labels.insert(e.label.as_str()), "duplicate label {}", e.label);
        sum += e.bytes;
    }
    assert_eq!(rep.total(), sum);

    for (label, want) in TARGETS_256X144 {
        assert_eq!(rep.bytes_of(label), Some(want), "target {label}");
    }
    for (label, want) in MODULE_DUMMIES {
        assert_eq!(rep.bytes_of(label), Some(want), "module dummy {label}");
    }
}

#[test]
fn targets_scale_with_the_render_size() {
    let Some(ctx) = gpu_context_or_skip("targets_scale_with_the_render_size") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    let rep_small = r.memory_report();

    r.config.output_size = (512, 288);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    let rep_big = r.memory_report();

    for (label, small_bytes) in TARGETS_256X144 {
        assert_eq!(rep_small.bytes_of(label), Some(small_bytes), "small {label}");
        assert_eq!(rep_big.bytes_of(label), Some(small_bytes * 4), "scaled 4x {label}");
    }
    for (label, want) in MODULE_DUMMIES {
        assert_eq!(rep_big.bytes_of(label), Some(want), "module dummy unchanged {label}");
    }
}

#[test]
fn no_targets_before_the_first_frame() {
    let Some(ctx) = gpu_context_or_skip("no_targets_before_the_first_frame") else { return };
    let r = renderer_for(&ctx, RenderConfig::default());
    let rep = r.memory_report();
    assert!(rep.bytes_of("manifold-g-pos-t").is_none());
    for (label, want) in MODULE_DUMMIES {
        assert_eq!(rep.bytes_of(label), Some(want), "fresh renderer dummy {label}");
    }
    let mut labels = BTreeSet::new();
    for e in &rep.entries {
        assert!(labels.insert(e.label.as_str()), "duplicate label on fresh renderer: {}", e.label);
    }
    assert!(rep.bytes_of("manifold-mesh-tex-array").is_some());
    assert!(rep.bytes_of("manifold-custom-pbr").is_none());
    assert!(rep.bytes_of("manifold-custom-pbr-slots").is_some());
}

#[test]
fn physical_targets_are_listed() {
    let Some(ctx) = physical_context_or_skip("physical_targets_are_listed") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        output_size: (256, 144),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);

    let rep = r.memory_report();
    assert_eq!(rep.bytes_of("manifold-aux"), Some(294_912));
    assert_eq!(rep.bytes_of("manifold-sun-term"), Some(294_912));
    for (label, want) in TARGETS_256X144 {
        assert_eq!(rep.bytes_of(label), Some(want), "stylised target in physical frame {label}");
    }
}

#[test]
fn timer_memory_is_listed_once_timing_runs() {
    let Some(ctx) = gpu_context_or_skip("timer_memory_is_listed_once_timing_runs") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping timer_memory_is_listed_once_timing_runs: adapter lacks TIMESTAMP_QUERY");
        return;
    }
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    assert!(r.memory_report().bytes_of("manifold-pass-timer").is_none());

    r.set_gpu_timing(true);
    let _ = render_fixture_with(&ctx, &mut r, &f, 1);
    assert_eq!(r.memory_report().bytes_of("manifold-pass-timer"), Some(25_088));
}
