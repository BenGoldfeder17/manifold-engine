//! Resolution control (issue 72): `--preset`, `--max-render-height` and `--target-fps` parse,
//! the dynamic-resolution step (`dynamic_render_height`) shrinks on slow frames, grows when the
//! target is met and stays inside its bounds, and headless shots call
//! `ManifoldGame::adjust_render_config` every frame and render with what it returns. The GPU
//! tests skip when there is no hardware GPU.

use manifold_app::{
    APP_FLAGS, AppOptions, HEADLESS_DT, dynamic_render_height, run_scripted_shot_players_with_stats,
    run_scripted_shot_with_stats,
};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{FrameStats, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{QualityPreset, RayQuality, RenderConfig, UpscaleMode, create_headless_context};
use std::path::PathBuf;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn preset_and_cap_flags_parse() {
    let o =
        AppOptions::from_args(&args(&["--preset", "performance", "--max-render-height", "720", "--target-fps", "60"]));
    assert_eq!(o.render_config.quality_preset, QualityPreset::Performance);
    assert_eq!(o.render_config.max_render_height, 720);
    assert_eq!(o.target_fps, Some(60.0));
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);

    // The defaults: no cap, no target, the Quality preset.
    let d = AppOptions::default();
    assert_eq!(d.render_config.max_render_height, 0);
    assert_eq!(d.target_fps, None);
    assert_eq!(d.render_config.quality_preset, QualityPreset::Quality);

    // Every preset name, in any case.
    for (name, want) in [
        ("native", QualityPreset::NativeAA),
        ("Quality", QualityPreset::Quality),
        ("BALANCED", QualityPreset::Balanced),
        ("ultra", QualityPreset::UltraPerformance),
        ("ultra_performance", QualityPreset::UltraPerformance),
    ] {
        let o = AppOptions::from_args(&args(&["--preset", name]));
        assert_eq!(o.render_config.quality_preset, want, "{name}");
    }

    // Bad values are reported and the default is kept; the flags are still known, and the flags
    // after them still parse.
    let o = AppOptions::from_args(&args(&[
        "--preset",
        "fastest",
        "--max-render-height",
        "tall",
        "--target-fps",
        "0",
        "--quality",
        "low",
    ]));
    assert_eq!(o.render_config.quality_preset, QualityPreset::Quality);
    assert_eq!(o.render_config.max_render_height, 0);
    assert_eq!(o.target_fps, None);
    assert_eq!(o.render_config.quality, RayQuality::Low);
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    for bad in ["-30", "nan", "inf", "abc"] {
        assert_eq!(AppOptions::from_args(&args(&["--target-fps", bad])).target_fps, None, "{bad}");
    }
    assert_eq!(AppOptions::from_args(&args(&["--target-fps", "72.5"])).target_fps, Some(72.5));

    // The three flags are app flags (no unknown-flag warning, a missing value is reported).
    for flag in ["--preset", "--max-render-height", "--target-fps"] {
        assert!(APP_FLAGS.contains(&flag), "{flag} missing from APP_FLAGS");
        let o = AppOptions::from_args(&args(&[flag]));
        assert!(o.unknown_flags.is_empty(), "{flag}: {:?}", o.unknown_flags);
    }
}

#[test]
fn dynamic_height_steps_and_clamps() {
    let target = 60.0;
    let (lo, hi) = (360, 1440);

    // Slow frames (more than 10 % over the target's frame time) shrink by 10 %.
    assert_eq!(dynamic_render_height(1000, 1.0 / 40.0, target, lo, hi), 900);
    assert_eq!(dynamic_render_height(1000, 1.1 / target + 1.0e-4, target, lo, hi), 900);
    // Fast frames grow by 10 %.
    assert_eq!(dynamic_render_height(900, 1.0 / 90.0, target, lo, hi), 990);
    // In the band between the two: unchanged.
    assert_eq!(dynamic_render_height(900, 0.0180, target, lo, hi), 900);
    assert_eq!(dynamic_render_height(900, 1.1 / target, target, lo, hi), 900);

    // A frame time equal to the target's (vsync holds the game there) never shrinks: it grows
    // or holds at the top.
    for current in [360, 500, 1000, 1439, 1440] {
        let next = dynamic_render_height(current, 1.0 / target, target, lo, hi);
        assert!(next >= current, "{current} -> {next} at exactly the target");
    }
    assert_eq!(dynamic_render_height(1000, 1.0 / target, target, lo, hi), 1100);
    assert_eq!(dynamic_render_height(1440, 1.0 / target, target, lo, hi), 1440);
    // A 144 Hz display at a 144 fps target, and a 30 fps target met by a 60 Hz display.
    assert!(dynamic_render_height(700, 1.0 / 144.0, 144.0, lo, hi) > 700);
    assert!(dynamic_render_height(700, 1.0 / 60.0, 30.0, lo, hi) > 700);

    // The bounds hold.
    assert_eq!(dynamic_render_height(1400, 1.0 / 200.0, target, lo, hi), 1440);
    assert_eq!(dynamic_render_height(380, 1.0 / 10.0, target, lo, hi), 360);
    assert_eq!(dynamic_render_height(360, 1.0 / 10.0, target, lo, hi), 360);
    assert_eq!(dynamic_render_height(5000, 0.0180, target, lo, hi), 1440, "a start above the top is brought down");
    assert_eq!(dynamic_render_height(100, 0.0180, target, lo, hi), 360, "a start below the floor is brought up");

    // Repeated slow frames settle on the floor, repeated fast frames on the top.
    let mut h = 1440;
    for _ in 0..40 {
        h = dynamic_render_height(h, 0.05, target, lo, hi);
    }
    assert_eq!(h, lo);
    for _ in 0..40 {
        h = dynamic_render_height(h, 0.005, target, lo, hi);
    }
    assert_eq!(h, hi);

    // A view shorter than the floor (a 240 px split-screen view): the top wins, no panic.
    assert_eq!(dynamic_render_height(300, 0.1, target, 360, 240), 240);
    assert_eq!(dynamic_render_height(200, 0.001, target, 360, 240), 240);
    assert_eq!(dynamic_render_height(200, 0.0180, target, 360, 240), 240);
    // Never 0.
    assert_eq!(dynamic_render_height(0, 0.1, target, 0, 0), 1);
    assert_eq!(dynamic_render_height(1, 0.1, target, 0, 100), 1);

    // Nonsense timing holds the height (clamped).
    assert_eq!(dynamic_render_height(900, f32::NAN, target, lo, hi), 900);
    assert_eq!(dynamic_render_height(900, 0.01, 0.0, lo, hi), 900);
    assert_eq!(dynamic_render_height(900, 0.01, f32::NAN, lo, hi), 900);
}

/// A 4 x 3 room; the player spawns in the west end facing east.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// A game whose hook caps the traced height, turns secondary rays off, and tries to change the
/// output size (which the app ignores). It records what the hook was shown.
struct CapGame {
    session: GameSession,
    cap: u32,
    seen: Vec<FrameStats>,
    seen_configs: Vec<RenderConfig>,
}

impl CapGame {
    fn new(cap: u32) -> Self {
        let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        Self { session, cap, seen: Vec::new(), seen_configs: Vec::new() }
    }
}

impl ManifoldGame for CapGame {
    fn title(&self) -> &str {
        "issue 72"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn adjust_render_config(&mut self, config: &mut RenderConfig, stats: &FrameStats) {
        self.seen.push(*stats);
        self.seen_configs.push(*config);
        config.max_render_height = self.cap;
        config.quality = RayQuality::Off;
        config.output_size = (1, 1);
    }
}

fn opts(w: u32, h: u32) -> AppOptions {
    let mut o = AppOptions { initial_size: (w, h), ..AppOptions::default() };
    o.render_config.quality_preset = QualityPreset::Quality;
    // Not `Auto`: with DLSS available the cap does not act on `Auto` (DLSS keys its feature on
    // exact sizes), and this test must mean the same on every machine.
    o.render_config.upscale_mode = UpscaleMode::TsrRcas;
    o
}

/// True (and a message) when this machine has no GPU to run the test on.
fn no_gpu(o: &AppOptions) -> bool {
    match create_headless_context(o.backend) {
        Ok(_) => false,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            true
        }
    }
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold-issue72-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Width and height from a PNG file's IHDR chunk.
fn png_size(bytes: &[u8]) -> (u32, u32) {
    assert!(bytes.len() > 24 && &bytes[1..4] == b"PNG", "not a PNG");
    let be = |i: usize| u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    (be(16), be(20))
}

#[test]
fn headless_shot_applies_the_game_hook() {
    let o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("single");
    let path = dir.join("shot.png");
    let mut g = CapGame::new(90);
    let stats = run_scripted_shot_with_stats(&mut g, &o, 6, |_, _| PlayerInput::default(), &path).expect("shot");
    let png = std::fs::read(&path).expect("the PNG was written");
    let _ = std::fs::remove_dir_all(&dir);

    // The Quality preset alone traces 213x120; the hook's cap brings it to 90 rows.
    assert!(stats.last_render_size.1 <= 90, "{stats:?}");
    assert_eq!(stats.last_render_size, (160, 90), "{stats:?}");
    // The output keeps the shot's size: the hook's `output_size` is ignored.
    assert_eq!(png_size(&png), (320, 180));

    // The hook ran once per frame, before each frame was rendered, and saw the shot's sizes and
    // the fixed headless step.
    assert_eq!(g.seen.len(), 6);
    for s in &g.seen {
        assert_eq!(s.output_size, (320, 180));
        assert_eq!(s.frame_secs, HEADLESS_DT);
        assert!((s.fps - 60.0).abs() < 1.0e-3, "{s:?}");
    }
    assert_eq!(g.seen[0].render_size, (213, 120), "before the first frame: the uncapped preset size");
    assert!(g.seen[1..].iter().all(|s| s.render_size == (160, 90)), "{:?}", g.seen);
    // What the hook changed stays changed (the next frame shows it), except the output size.
    assert_eq!(g.seen_configs[0].quality, RayQuality::High);
    assert_eq!(g.seen_configs[0].max_render_height, 0);
    for c in &g.seen_configs[1..] {
        assert_eq!(c.quality, RayQuality::Off);
        assert_eq!(c.max_render_height, 90);
        assert_eq!(c.output_size, (320, 180));
    }
}

/// Frame times of a 3840x2160 shot (Quality preset, TSR) with no cap and with the traced height
/// capped at 1080 and 720. Ignored: it measures, it does not check. Run it with
/// `cargo test -p manifold-app --test issue_72_resolution_control -- --ignored --nocapture timing`.
#[test]
#[ignore]
fn timing_4k_render_cap() {
    let o = opts(3840, 2160);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("timing");
    for cap in [0, 1080, 720, 0] {
        let mut o = opts(3840, 2160);
        o.render_config.max_render_height = cap;
        let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        let mut g = manifold_gameplay::StandardGame::new("issue 72 timing", session);
        let stats = run_scripted_shot_with_stats(&mut g, &o, 120, |_, _| PlayerInput::default(), &dir.join("t.png"))
            .expect("shot");
        // The first frames build pipelines and targets: leave them out.
        let steady =
            manifold_app::ScriptedShotStats { frame_secs: stats.frame_secs[20..119].to_vec(), ..stats.clone() };
        println!(
            "cap {cap:>4}: traced {}x{}, median {:.2} ms, p90 {:.2} ms",
            stats.last_render_size.0,
            stats.last_render_size.1,
            steady.median_frame_secs() * 1000.0,
            steady.p90_frame_secs() * 1000.0
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn split_screen_shot_applies_the_game_hook() {
    let mut o = opts(320, 180);
    o.local_players = 2;
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("split");
    let path = dir.join("shot.png");
    let mut g = CapGame::new(30);
    let stats = run_scripted_shot_players_with_stats(&mut g, &o, 4, |_, _| Vec::new(), &path).expect("shot");
    let png = std::fs::read(&path).expect("the PNG was written");
    let _ = std::fs::remove_dir_all(&dir);

    // Each 320x90 view traces 213x60 at Quality; the cap brings player 0's to 30 rows.
    assert_eq!(stats.last_render_size, (107, 30), "{stats:?}");
    assert_eq!(png_size(&png), (320, 180));
    assert_eq!(g.seen.len(), 4, "one call per frame, not per view");
    for s in &g.seen {
        assert_eq!(s.output_size, (320, 180));
    }
    assert_eq!(g.seen[0].render_size, (213, 60));
    for c in &g.seen_configs[1..] {
        assert_eq!(c.max_render_height, 30);
        assert_eq!(c.quality, RayQuality::Off);
    }
}

/// The hook's settings reach the guest's view too, not only player 0's: a split-screen shot whose
/// hook sets the cap and `quality` is the same image, byte for byte, as one whose options give
/// every view those settings from the start. (A guest left at 60 traced rows and full ray
/// quality draws its half differently.)
#[test]
fn split_screen_guests_get_the_hook_settings() {
    let mut o = opts(320, 180);
    o.local_players = 2;
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("split-guests");
    let shot = |o: &AppOptions, name: &str| {
        let path = dir.join(name);
        let mut g = CapGame::new(30);
        let stats = run_scripted_shot_players_with_stats(&mut g, o, 4, |_, _| Vec::new(), &path).expect("shot");
        assert_eq!(stats.last_render_size, (107, 30), "{name}: {stats:?}");
        std::fs::read(&path).expect("the PNG was written")
    };
    // Every view gets the settings from the options; the hook then changes nothing.
    let mut given = o.clone();
    given.render_config.max_render_height = 30;
    given.render_config.quality = RayQuality::Off;
    let from_options = shot(&given, "options.png");
    // Only the hook sets them.
    let from_hook = shot(&o, "hook.png");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(png_size(&from_hook), (320, 180));
    assert!(from_hook == from_options, "a view drew without the hook's settings");
}
