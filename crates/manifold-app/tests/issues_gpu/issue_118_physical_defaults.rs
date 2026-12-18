//! Issue 118: `--shading physical` starts from usable defaults. A session that never touched
//! its post settings is drawn with automatic exposure and the photographic look instead of
//! blown-out daylight at EV100 9, and the flag writes the physical sharpening default.

use manifold_app::{AppOptions, run_scripted_shot};
use manifold_assets::{AssetRegistry, load_rgba_256};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::{AutoExposure, ExposureMode, PostEffectsState, PostProfile, ToneMapper};
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_gameplay::{GameSession, PlayerInput, StandardGame};
use manifold_render::{
    PHYSICAL_RCAS_SHARPNESS, RayQuality, RenderConfig, STYLISED_RCAS_SHARPNESS, ShadingModel, create_headless_context,
    physical_mode_support,
};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn shading_flag_writes_that_models_sharpening_default() {
    let _gpu = crate::gpu_lock();
    let stylised = AppOptions::from_args(&[]);
    assert_eq!(stylised.render_config.rcas_sharpness, STYLISED_RCAS_SHARPNESS);
    let physical = AppOptions::from_args(&args(&["--shading", "physical"]));
    assert_eq!(physical.render_config.shading, ShadingModel::Physical);
    assert_eq!(physical.render_config.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);
    // The last flag wins, and going back restores the stylised default.
    let back = AppOptions::from_args(&args(&["--shading", "physical", "--shading", "stylised"]));
    assert_eq!(back.render_config.rcas_sharpness, STYLISED_RCAS_SHARPNESS);

    // The same through the renderer's own API.
    assert_eq!(RenderConfig::for_shading(ShadingModel::Physical).rcas_sharpness, 0.15);
    assert_eq!(RenderConfig::for_shading(ShadingModel::Stylised), RenderConfig::default());
    assert_eq!(RenderConfig::default_rcas_sharpness(ShadingModel::Stylised), 0.45);
    // A sharpness set by hand survives a change of model.
    let mut own = RenderConfig { rcas_sharpness: 0.3, ..RenderConfig::default() };
    own.set_shading(ShadingModel::Physical);
    assert_eq!((own.shading, own.rcas_sharpness), (ShadingModel::Physical, 0.3));
    assert_eq!(own.effective_rcas_sharpness(ShadingModel::Physical), 0.3);
}

#[test]
fn quality_medium_is_high_without_near_field_gi() {
    let _gpu = crate::gpu_lock();
    let o = AppOptions::from_args(&args(&["--quality", "medium"]));
    assert_eq!(o.render_config.quality, RayQuality::High);
    assert_eq!(o.render_config.physical.near_field_gi, Some(false));
    assert!(o.render_config.traces_reflections() && !o.render_config.traces_near_field_gi());
    // A later tier name puts the features back on the tier.
    let o = AppOptions::from_args(&args(&["--quality", "medium", "--quality", "high"]));
    assert_eq!(o.render_config.physical.near_field_gi, None);
    assert!(o.render_config.traces_near_field_gi());
    let o = AppOptions::from_args(&args(&["--quality", "MEDIUM", "--quality", "low"]));
    assert_eq!(o.render_config.quality, RayQuality::Low);
    assert!(!o.render_config.traces_reflections() && !o.render_config.traces_near_field_gi());
    // An unknown name still falls back to high.
    let o = AppOptions::from_args(&args(&["--quality", "low", "--quality", "epic"]));
    assert_eq!(o.render_config.quality, RayQuality::High);
    assert!(o.unknown_flags.is_empty());
}

/// A sunlit open-sky yard, the player looking across it.
fn yard() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(8, 8, 0.0, 5.0, mat::COBBLESTONE, mat::BRICK, mat::CEIL_TILE, true, 0);
    b.open_boundary(&r);
    b.finish(LevelMeta {
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.0,
        spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.8),
        ..LevelMeta::default()
    })
}

fn game() -> StandardGame {
    StandardGame::new("issue 118", GameSession::new(yard(), AssetRegistry::builtin_starter(), PostProfile::CleanModern))
}

/// The share of the shot's pixels that are clipped to white, and its mean brightness (0..1).
fn shot_stats(game: &mut StandardGame, opts: &AppOptions, name: &str) -> (f32, f32) {
    let dir = std::env::temp_dir().join(format!("manifold-issue118-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("shot.png");
    run_scripted_shot(game, opts, 12, |_, _| PlayerInput::default(), &path).expect("shot");
    let rgba = load_rgba_256(&path).expect("read the shot");
    let _ = std::fs::remove_dir_all(&dir);
    let px = rgba.len() / 4;
    let clipped = rgba.as_chunks::<4>().0.iter().filter(|p| p[0] >= 250 && p[1] >= 250 && p[2] >= 250).count();
    let sum: f64 =
        rgba.as_chunks::<4>().0.iter().map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 765.0).sum();
    (clipped as f32 / px as f32, (sum / px as f64) as f32)
}

#[test]
fn an_untouched_session_is_not_blown_out_in_physical_daylight() {
    let _gpu = crate::gpu_lock();
    let mut opts = AppOptions::from_args(&args(&["--shading", "physical", "--quality", "low", "--size", "320x180"]));
    opts.render_config.upscale_mode = manifold_render::UpscaleMode::Bilinear;
    let ctx = match create_headless_context(opts.backend) {
        Ok(ctx) => ctx,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    if let Err(e) = physical_mode_support(&ctx.adapter) {
        eprintln!("skipping physical test: {e}");
        return;
    }
    drop(ctx);

    // The session's post state is what `GameSession::new` made: nothing set for physical.
    let mut g = game();
    assert_eq!(g.session.post.exposure_mode, ExposureMode::Fixed);
    assert!(g.session.physical_post_defaults);
    let (clipped, mean) = shot_stats(&mut g, &opts, "defaults");
    // The app did not write into the game's state; it drew the frame with `frame_post()`.
    assert_eq!(g.session.post, PostEffectsState { time: g.session.post.time, ..PostEffectsState::default() });
    assert_eq!(g.session.shading, ShadingModel::Physical);
    let drawn = g.session.frame_post();
    assert_eq!(drawn.exposure_mode, ExposureMode::Auto(AutoExposure::day_night()));
    assert_eq!(drawn.tone_mapper, ToneMapper::Agx);

    // Opting out draws the state exactly as it is: fixed EV100 9 under a 100,000 lux sun.
    let mut raw = game();
    raw.session.physical_post_defaults = false;
    let (raw_clipped, raw_mean) = shot_stats(&mut raw, &opts, "raw");
    assert_eq!(raw.session.frame_post(), raw.session.post);

    eprintln!(
        "issue 118: clipped pixels {:.1} % -> {:.1} %, mean brightness {raw_mean:.2} -> {mean:.2}",
        raw_clipped * 100.0,
        clipped * 100.0
    );
    assert!(raw_clipped > 0.1 && raw_mean > 0.6, "fixed EV100 9 blows daylight out: {raw_clipped}, {raw_mean}");
    assert!(clipped < 0.05, "physical defaults: {:.1} % of the frame is clipped", clipped * 100.0);
    assert!((0.15..0.75).contains(&mean), "physical defaults: mean brightness {mean}");

    // A stylised shot of the same game is untouched by any of this.
    let stylised = AppOptions::from_args(&args(&["--size", "320x180"]));
    let mut s = game();
    let _ = shot_stats(&mut s, &stylised, "stylised");
    assert_eq!(s.session.shading, ShadingModel::Stylised);
    assert_eq!(s.session.frame_post(), s.session.post);
}
