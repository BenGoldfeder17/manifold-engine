//! Issue #158: game binaries can choose the upscaler, the sharpening and the number of frames of
//! a headless shot, so a still of thin geometry can be traced at native resolution, unsharpened,
//! with enough jittered frames to resolve it.

use manifold_app::{
    APP_FLAGS, AppOptions, DEFAULT_SHOT_FRAMES, MAX_SHOT_FRAMES, MAX_SHOT_SIDE, MAX_SHOT_SUPERSAMPLE, downsample_shot,
    shot_supersample_factor,
};
use manifold_app::{run_scripted_shot_players_with_stats, run_scripted_shot_with_stats};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{GameSession, PlayerInput, StandardGame};
use manifold_render::{QualityPreset, UpscaleMode, create_headless_context, pixel_footprint};

fn parse(a: &[&str]) -> AppOptions {
    AppOptions::from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
}

#[test]
fn the_shot_flags_are_parsed() {
    let _gpu = crate::gpu_lock();
    let d = AppOptions::default();
    assert_eq!(d.shot_frames, DEFAULT_SHOT_FRAMES);
    assert_eq!(DEFAULT_SHOT_FRAMES, 4, "the default shot is unchanged");
    assert_eq!(d.render_config.upscale_mode, UpscaleMode::Auto);

    let o = parse(&[
        "--headless-shot",
        "wire.png",
        "--preset",
        "native",
        "--upscale",
        "tsr",
        "--sharpness",
        "0",
        "--shot-frames",
        "32",
        "--shot-supersample",
        "2",
    ]);
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert_eq!(o.render_config.quality_preset, QualityPreset::NativeAA);
    assert_eq!(o.render_config.upscale_mode, UpscaleMode::TsrRcas);
    assert_eq!(o.render_config.rcas_sharpness, 0.0);
    assert_eq!(o.shot_frames, 32);
    assert_eq!(o.shot_supersample, 2);
    assert_eq!(d.shot_supersample, 1, "supersampling is off by default");

    assert_eq!(parse(&["--upscale", "bilinear"]).render_config.upscale_mode, UpscaleMode::Bilinear);
    assert_eq!(parse(&["--upscale", "Auto"]).render_config.upscale_mode, UpscaleMode::Auto);
    assert_eq!(parse(&["--upscale", "dlss"]).render_config.upscale_mode, UpscaleMode::Dlss);
    assert_eq!(parse(&["--sharpness", "0.8"]).render_config.rcas_sharpness, 0.8);
    assert_eq!(parse(&["--shot-frames", "1"]).shot_frames, 1);
    assert_eq!(parse(&["--shot-frames", &MAX_SHOT_FRAMES.to_string()]).shot_frames, MAX_SHOT_FRAMES);
}

#[test]
fn bad_values_are_ignored_and_the_flags_are_known() {
    let _gpu = crate::gpu_lock();
    let d = AppOptions::default();
    for bad in ["sharp", "nan", "-0.1", "1.5", "inf"] {
        let o = parse(&["--sharpness", bad]);
        assert_eq!(o.render_config.rcas_sharpness, d.render_config.rcas_sharpness, "--sharpness {bad}");
        assert!(o.unknown_flags.is_empty());
    }
    for bad in ["0", "-3", "many", "4097", "2.5"] {
        let o = parse(&["--shot-frames", bad]);
        assert_eq!(o.shot_frames, DEFAULT_SHOT_FRAMES, "--shot-frames {bad}");
        assert!(o.unknown_flags.is_empty());
    }
    for bad in ["0", "5", "-1", "two", "1.5"] {
        let o = parse(&["--shot-supersample", bad]);
        assert_eq!(o.shot_supersample, 1, "--shot-supersample {bad}");
        assert!(o.unknown_flags.is_empty());
    }
    let o = parse(&["--upscale", "fancy"]);
    assert_eq!(o.render_config.upscale_mode, d.render_config.upscale_mode);
    assert!(o.unknown_flags.is_empty());
    for flag in ["--upscale", "--sharpness", "--shot-frames", "--shot-supersample"] {
        assert!(APP_FLAGS.contains(&flag), "{flag} missing from APP_FLAGS");
        // Given last without a value: reported as a missing value, not as an unknown flag.
        let o = parse(&[flag]);
        assert!(o.unknown_flags.is_empty(), "{flag}: {:?}", o.unknown_flags);
        assert_eq!(o.shot_frames, DEFAULT_SHOT_FRAMES);
    }
}

#[test]
fn pixel_footprint_matches_the_shader_expression() {
    let _gpu = crate::gpu_lock();
    let fov = 60.0f32.to_radians();
    // 5 m = 2.5 cells away, 720 traced rows: 2.5 * 2 * tan(30 deg) / 720 cells.
    let f = pixel_footprint(2.5, fov, 720);
    assert!((f - 2.5 * 2.0 * (fov * 0.5).tan() / 720.0).abs() < 1.0e-9);
    assert!((f * 2.0 * 1000.0 - 8.0).abs() < 0.1, "about 8 mm across at 5 m, got {} mm", f * 2000.0);
    // Linear in distance, inverse in the traced height.
    assert!((pixel_footprint(5.0, fov, 720) - 2.0 * f).abs() < 1.0e-7);
    assert!((pixel_footprint(2.5, fov, 1440) - 0.5 * f).abs() < 1.0e-7);
    assert_eq!(pixel_footprint(0.0, fov, 720), 0.0);
    for (d, fv, h) in [
        (f32::NAN, fov, 720),
        (-1.0, fov, 720),
        (1.0, 0.0, 720),
        (1.0, 4.0, 720),
        (1.0, fov, 0),
    ] {
        assert_eq!(pixel_footprint(d, fv, h), 0.0, "{d} {fv} {h}");
    }
}

#[test]
fn the_supersample_factor_is_limited_by_the_picture_size() {
    let _gpu = crate::gpu_lock();
    let opts = |w, h, n| AppOptions { initial_size: (w, h), shot_supersample: n, ..AppOptions::default() };
    assert_eq!(shot_supersample_factor(&opts(1280, 720, 1)), 1);
    assert_eq!(shot_supersample_factor(&opts(1280, 720, 0)), 1, "0 counts as off");
    assert_eq!(shot_supersample_factor(&opts(1280, 720, 4)), 4);
    assert_eq!(shot_supersample_factor(&opts(1280, 720, 99)), MAX_SHOT_SUPERSAMPLE);
    // 3840 * 3 passes the limit; 3840 * 2 fits.
    assert_eq!(shot_supersample_factor(&opts(3840, 2160, 4)), 2);
    assert_eq!(shot_supersample_factor(&opts(MAX_SHOT_SIDE, 100, 4)), 1);
}

#[test]
fn downsampling_averages_in_linear_light() {
    let _gpu = crate::gpu_lock();
    // A 4x2 picture: the left 2x2 block is half black, half white; the right one is mid grey.
    let px = |v: u8| [v, v, v, 255];
    let rows = [[px(0), px(255), px(128), px(128)], [px(255), px(0), px(128), px(128)]];
    let rgba: Vec<u8> = rows.iter().flatten().flatten().copied().collect();
    let (w, h, out) = downsample_shot(4, 2, &rgba, 2);
    assert_eq!((w, h), (2, 1));
    // Half the light of white is sRGB 188, not the byte average 128.
    assert_eq!(&out[..4], &[188, 188, 188, 255]);
    assert_eq!(&out[4..], &[128, 128, 128, 255]);
    // Factor 1 and a buffer of the wrong size are returned unchanged.
    assert_eq!(downsample_shot(4, 2, &rgba, 1), (4, 2, rgba.clone()));
    assert_eq!(downsample_shot(4, 4, &rgba, 2), (4, 4, rgba.clone()));
}

fn game() -> StandardGame {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    StandardGame::new("issue 158", GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern))
}

/// Width and height from a PNG file's `IHDR` chunk.
fn png_size(path: &std::path::Path) -> (u32, u32) {
    let bytes = std::fs::read(path).expect("read png");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let be = |o: usize| u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    (be(16), be(20))
}

#[test]
fn a_supersampled_shot_is_traced_larger_and_saved_at_the_requested_size() {
    let _gpu = crate::gpu_lock();
    let mut o = AppOptions { initial_size: (160, 90), shot_supersample: 2, ..AppOptions::default() };
    o.render_config.quality_preset = QualityPreset::NativeAA;
    o.render_config.upscale_mode = UpscaleMode::TsrRcas;
    if let Err(e) = create_headless_context(o.backend) {
        manifold_render::test_support::gpu_unavailable("GPU test", &e);
        return;
    }
    let dir = std::env::temp_dir().join(format!("manifold-issue158-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let png = dir.join("one.png");
    let stats = run_scripted_shot_with_stats(&mut game(), &o, 2, |_, _| PlayerInput::default(), &png).expect("shot");
    assert_eq!(stats.last_render_size, (320, 180), "traced at twice the size");
    assert_eq!(png_size(&png), (160, 90), "saved at the requested size");

    // Off by default: the same shot without the option is traced at the requested size.
    let plain = AppOptions { shot_supersample: 1, ..o.clone() };
    let stats =
        run_scripted_shot_with_stats(&mut game(), &plain, 2, |_, _| PlayerInput::default(), &png).expect("shot");
    assert_eq!(stats.last_render_size, (160, 90));

    // Split-screen shots take the same option.
    let two = AppOptions { local_players: 2, ..o.clone() };
    let png2 = dir.join("two.png");
    let stats = run_scripted_shot_players_with_stats(&mut game(), &two, 2, |_, _| Vec::new(), &png2).expect("shot");
    assert_eq!(stats.last_render_size, (320, 90), "each of the two views is half of 320x180");
    assert_eq!(png_size(&png2), (160, 90));
    let _ = std::fs::remove_dir_all(&dir);
}
