//! Issue 123: a scripted shot reports where each frame's time went (CPU parts, the mesh-frame
//! build and the GPU time of every render pass), and `HeadlessFrameTiming` lets a headless shot
//! report a measured or simulated frame time so dynamic resolution can be tested without a
//! window. The GPU tests skip when there is no hardware GPU.

use manifold_app::{
    AppOptions, DynamicResolution, HEADLESS_DT, HeadlessFrameTiming, ScriptedShotStats, ShotFrameTimings,
    run_scripted_shot_players_with_stats, run_scripted_shot_with_stats,
};
use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{FrameStats, GameSession, ManifoldGame, PlayerInput};
use manifold_render::{PassId, PassTimings, QualityPreset, RenderConfig, UpscaleMode, create_headless_context};
use std::path::PathBuf;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn headless_timing_flag_parses() {
    let _gpu = crate::gpu_lock();
    assert_eq!(AppOptions::default().headless_frame_timing, HeadlessFrameTiming::Fixed);
    let parse = |v: &str| AppOptions::from_args(&args(&["--headless-timing", v])).headless_frame_timing;
    assert_eq!(parse("fixed"), HeadlessFrameTiming::Fixed);
    assert_eq!(parse("measured"), HeadlessFrameTiming::Measured);
    assert_eq!(parse("Measured"), HeadlessFrameTiming::Measured);
    assert_eq!(parse("50"), HeadlessFrameTiming::Simulated(0.05));
    assert_eq!(parse("12.5"), HeadlessFrameTiming::Simulated(0.0125));
    for bad in ["0", "-4", "nan", "inf", "fast", ""] {
        assert_eq!(parse(bad), HeadlessFrameTiming::Fixed, "{bad:?}");
        assert_eq!(HeadlessFrameTiming::from_name(bad), None, "{bad:?}");
    }
    // It is a known flag with a value: neither it nor its value is reported as unknown.
    let o = AppOptions::from_args(&args(&["--headless-timing", "measured", "--target-fps", "60"]));
    assert!(o.unknown_flags.is_empty(), "{:?}", o.unknown_flags);
    assert_eq!(o.target_fps, Some(60.0));
    assert!(manifold_app::is_known_app_flag("--headless-timing"));
}

#[test]
fn timing_report_names_passes_and_cpu_parts() {
    let _gpu = crate::gpu_lock();
    let pass = |frame: u64, gbuffer: f64, post: f64| PassTimings {
        passes: vec![(PassId::Gbuffer, gbuffer), (PassId::Post, post)],
        traced_ms: gbuffer,
        output_ms: post,
        frame,
    };
    let frame = |i: u64, gbuffer: f64| ShotFrameTimings {
        script_tick_secs: 0.001,
        upload_secs: 0.002,
        visual_build_secs: 0.003,
        encode_secs: 0.004,
        gpu_wait_secs: 0.005,
        gpu_passes: vec![pass(i, gbuffer, 0.5)],
        ..ShotFrameTimings::default()
    };
    let stats = ScriptedShotStats {
        frames: 3,
        frame_timings: vec![frame(0, 9.0), frame(1, 2.0), frame(2, 4.0)],
        gpu_timing_supported: true,
        ..ScriptedShotStats::default()
    };
    let summary = stats.gpu_pass_summary();
    assert_eq!(summary.frames, 3);
    assert_eq!(summary.traced.median, 4.0);
    assert_eq!(summary.traced.p90, 9.0);
    assert_eq!(summary.passes.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [PassId::Gbuffer, PassId::Post]);
    assert!((stats.frame_timings[0].accounted_secs() - 0.015).abs() < 1e-6);
    assert_eq!(stats.frame_timings[0].gpu_traced_ms(), 9.0);
    assert_eq!(stats.frame_timings[0].gpu_output_ms(), 0.5);

    let report = stats.timing_report();
    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(lines.len(), 2, "{report}");
    assert!(lines[0].contains("gbuffer 4.00") && lines[0].contains("post 0.50"), "{report}");
    assert!(lines[0].contains("traced 4.00 (p90 9.00)"), "{report}");
    assert!(lines[1].contains("script+tick 1.00") && lines[1].contains("GPU wait 5.00"), "{report}");

    let unsupported = ScriptedShotStats { frame_timings: vec![ShotFrameTimings::default()], ..Default::default() };
    assert_eq!(unsupported.gpu_pass_summary().frames, 0);
    assert!(
        unsupported.timing_report().contains("not measured (no TIMESTAMP_QUERY"),
        "{}",
        unsupported.timing_report()
    );
}

/// A 4 x 3 room; the player spawns in the west end facing east.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// A game that records what its render hook was shown and changes nothing.
struct WatchGame {
    session: GameSession,
    seen: Vec<FrameStats>,
    seen_caps: Vec<u32>,
}

impl WatchGame {
    fn new() -> Self {
        let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        Self { session, seen: Vec::new(), seen_caps: Vec::new() }
    }
}

impl ManifoldGame for WatchGame {
    fn title(&self) -> &str {
        "issue 123"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn adjust_render_config(&mut self, config: &mut RenderConfig, stats: &FrameStats) {
        self.seen.push(*stats);
        self.seen_caps.push(config.max_render_height);
    }
}

fn opts(w: u32, h: u32) -> AppOptions {
    let mut o = AppOptions { initial_size: (w, h), ..AppOptions::default() };
    // Native, and not `Auto` upscaling: the traced height is the output height until the cap
    // lowers it, on every machine (with DLSS the cap does not act on `Auto`).
    o.render_config.quality_preset = QualityPreset::NativeAA;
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
    let dir = std::env::temp_dir().join(format!("manifold-issue123-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn idle(_: &mut WatchGame, _: u32) -> PlayerInput {
    PlayerInput::default()
}

fn check_frame_timings(stats: &ScriptedShotStats, frames: usize, views: usize) {
    assert_eq!(stats.frame_secs.len(), frames);
    assert_eq!(stats.frame_timings.len(), frames, "one entry per frame");
    for (i, (t, &wall)) in stats.frame_timings.iter().zip(&stats.frame_secs).enumerate() {
        let last = i + 1 == frames;
        assert!(t.accounted_secs() <= wall * 1.001 + 1.0e-5, "frame {i}: parts {t:?} exceed the frame's {wall} s");
        assert!(t.accounted_secs() >= wall * 0.5, "frame {i}: most of {wall} s is accounted for: {t:?}");
        assert!(t.encode_secs > 0.0 && t.gpu_wait_secs > 0.0 && t.visual_build_secs > 0.0, "frame {i}: {t:?}");
        assert_eq!(t.hud_secs > 0.0, last, "frame {i}: only the last frame draws the HUD");
        assert_eq!(t.readback_secs > 0.0, last, "frame {i}: only the last frame is read back");
        assert!(t.render_size.0 > 0 && t.render_size.1 > 0);
        assert!(t.frame_build_timings.total_ns > 0, "frame {i}: the mesh frame was built");
        assert!(t.frame_build_timings.total_ns as f32 / 1.0e9 <= t.visual_build_secs + 1.0e-5, "frame {i}: {t:?}");
        if stats.gpu_timing_supported {
            assert_eq!(t.gpu_passes.len(), views, "frame {i}: one sample per view");
            for (v, p) in t.gpu_passes.iter().enumerate() {
                assert_eq!(p.frame, i as u64, "frame {i} view {v}: this frame's timings, not older ones");
                assert!(p.passes.iter().any(|(id, _)| *id == PassId::Gbuffer), "frame {i} view {v}: {p:?}");
                assert!(p.traced_ms > 0.0, "frame {i} view {v}: {p:?}");
            }
            assert!(t.gpu_traced_ms() > 0.0);
        } else {
            assert!(t.gpu_passes.is_empty());
        }
    }
    assert_eq!(stats.frame_timings[frames - 1].render_size, stats.last_render_size);
    if stats.gpu_timing_supported {
        let summary = stats.gpu_pass_summary();
        assert_eq!(summary.frames, frames * views);
        assert!(summary.traced.median > 0.0);
        assert!(stats.timing_report().starts_with("GPU passes (median ms per view"), "{}", stats.timing_report());
    } else {
        eprintln!("no TIMESTAMP_QUERY: only the CPU parts were checked");
    }
}

#[test]
fn every_frame_of_a_shot_is_broken_down() {
    let _gpu = crate::gpu_lock();
    let o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("single");
    let mut g = WatchGame::new();
    // 4 frames is what `--headless-shot` runs: every one of them must be timed.
    let stats = run_scripted_shot_with_stats(&mut g, &o, 4, idle, &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((stats.frames, stats.hud_draws, stats.readbacks), (4, 1, 1));
    check_frame_timings(&stats, 4, 1);
    // The default stays the fixed step: 60 fps on every frame, and no cap from the app.
    assert_eq!(g.seen.len(), 4);
    for s in &g.seen {
        assert_eq!((s.frame_secs, s.fps), (HEADLESS_DT, 1.0 / HEADLESS_DT));
    }
    assert!(g.seen_caps.iter().all(|&c| c == 0), "{:?}", g.seen_caps);
}

#[test]
fn split_screen_shot_is_broken_down_per_view() {
    let _gpu = crate::gpu_lock();
    let mut o = opts(320, 240);
    o.local_players = 2;
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("split");
    let mut g = WatchGame::new();
    let stats =
        run_scripted_shot_players_with_stats(&mut g, &o, 3, |_, _| vec![PlayerInput::default(); 2], &dir.join("s.png"))
            .expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((stats.frames, stats.hud_draws, stats.readbacks), (3, 2, 1));
    check_frame_timings(&stats, 3, 2);
}

/// A view whose player was removed mid-shot is not drawn, so it has no GPU timings for that
/// frame: before the fix it handed back its last drawn frame again on every later frame.
#[test]
fn split_screen_view_without_a_player_is_not_timed() {
    let _gpu = crate::gpu_lock();
    let mut o = opts(320, 240);
    o.local_players = 2;
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("split-removed");
    let mut g = WatchGame::new();
    let script = |g: &mut WatchGame, frame: u32| {
        if frame == 2 {
            assert!(g.session.remove_guest(1).is_some(), "the shot started with a guest");
        }
        vec![PlayerInput::default(); g.session.player_count()]
    };
    let stats = run_scripted_shot_players_with_stats(&mut g, &o, 5, script, &dir.join("s.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((stats.frames, stats.readbacks), (5, 1));
    assert_eq!(stats.hud_draws, 1, "only player 0's view is drawn on the last frame");
    assert_eq!(stats.frame_timings.len(), 5);
    if !stats.gpu_timing_supported {
        eprintln!("no TIMESTAMP_QUERY: nothing to check");
        return;
    }
    let views: Vec<usize> = stats.frame_timings.iter().map(|t| t.gpu_passes.len()).collect();
    assert_eq!(views, [2, 2, 1, 1, 1], "one sample per view drawn that frame");
    for (i, t) in stats.frame_timings.iter().enumerate() {
        // Each renderer counts its own frames: both drew frames 0 and 1, then only view 0 drew.
        let frames: Vec<u64> = t.gpu_passes.iter().map(|p| p.frame).collect();
        let want: Vec<u64> = if i < 2 { vec![i as u64, i as u64] } else { vec![i as u64] };
        assert_eq!(frames, want, "frame {i}: no stale sample of the removed view");
    }
    assert_eq!(stats.gpu_pass_summary().frames, 7, "nothing counted twice");
}

/// The same shot gives the same PNG whether or not anything is simulated about its timing with
/// no target set, and the default mode ignores `target_fps` as before.
#[test]
fn fixed_timing_ignores_target_fps() {
    let _gpu = crate::gpu_lock();
    let mut o = opts(640, 480);
    o.target_fps = Some(240.0);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("fixed");
    let mut g = WatchGame::new();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 70, idle, &dir.join("a.png")).expect("shot");
    let a = std::fs::read(dir.join("a.png")).unwrap();
    assert_eq!(stats.last_render_size, (640, 480));
    assert!(g.seen_caps.iter().all(|&c| c == 0), "the app set a cap in fixed mode");
    assert!(g.seen.iter().all(|s| s.fps == 1.0 / HEADLESS_DT));

    // A simulated frame time with no target changes what the game is told, not the image.
    let mut o2 = o.clone();
    o2.target_fps = None;
    o2.headless_frame_timing = HeadlessFrameTiming::Simulated(0.05);
    let mut g2 = WatchGame::new();
    run_scripted_shot_with_stats(&mut g2, &o2, 70, idle, &dir.join("b.png")).expect("shot");
    let b = std::fs::read(dir.join("b.png")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(g2.seen.iter().all(|s| s.frame_secs == 0.05 && (s.fps - 20.0).abs() < 1e-4), "{:?}", g2.seen[0]);
    assert_eq!(a, b, "the timing mode alone changed the image");
}

/// The reported bug: headless frames always said 60 fps, so dynamic resolution could not be
/// exercised. A simulated 20 fps against a 60 fps target now lowers the traced height, with the
/// window's controller and the options' tunables (`AppOptions::dynamic_resolution`).
#[test]
fn simulated_slow_frames_lower_the_traced_height() {
    let _gpu = crate::gpu_lock();
    let mut o = opts(640, 480);
    o.target_fps = Some(60.0);
    o.headless_frame_timing = HeadlessFrameTiming::Simulated(1.0 / 20.0);
    // A decision every 0.5 s of simulated time (30 frames) instead of the default 1.5 s.
    o.dynamic_resolution = DynamicResolution { interval_secs: 0.5, ..DynamicResolution::default() };
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("slow");
    let mut g = WatchGame::new();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 100, idle, &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(g.seen.len(), 100);
    assert!(g.seen.iter().all(|s| (s.fps - 20.0).abs() < 1e-3 && (s.frame_secs - 0.05).abs() < 1e-6));
    assert_eq!(g.seen[0].render_size.1, 480, "starts at the preset's height");
    // 100 frames are 1.67 s of simulated time: three decisions, each lowering by 15 % to a
    // multiple of 8 px, down to the 360 px floor (480 -> 408 -> 360 -> 360).
    let heights: Vec<u32> = stats.frame_timings.iter().map(|t| t.render_size.1).collect();
    assert!(heights.windows(2).all(|w| w[1] <= w[0]), "the height only goes down: {heights:?}");
    assert_eq!(heights[0], 480);
    assert_eq!(heights[25], 480, "no decision before 0.5 s: {heights:?}");
    assert_eq!(heights[40], 408, "one step after 0.5 s: {heights:?}");
    assert_eq!(stats.last_render_size.1, 360, "{heights:?}");
    assert_eq!(*g.seen_caps.last().unwrap(), 360, "the game's hook sees the cap the app chose");

    // Fast simulated frames never lower it.
    o.headless_frame_timing = HeadlessFrameTiming::Simulated(1.0 / 120.0);
    let dir = scratch_dir("fast");
    let mut g = WatchGame::new();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 70, idle, &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(stats.last_render_size.1, 480);
}

/// Measured mode hands the game the real time of the frame before.
#[test]
fn measured_timing_reports_the_previous_frame() {
    let _gpu = crate::gpu_lock();
    let mut o = opts(320, 180);
    o.headless_frame_timing = HeadlessFrameTiming::Measured;
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("measured");
    let mut g = WatchGame::new();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 6, idle, &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(g.seen[0].frame_secs, HEADLESS_DT, "nothing measured before the first frame");
    for i in 1..6 {
        let want = stats.frame_secs[i - 1].min(0.1);
        assert!((g.seen[i].frame_secs - want).abs() < 1e-6, "frame {i}: {} vs {want}", g.seen[i].frame_secs);
        assert!(g.seen[i].fps.is_finite() && g.seen[i].fps > 0.0);
    }
}
