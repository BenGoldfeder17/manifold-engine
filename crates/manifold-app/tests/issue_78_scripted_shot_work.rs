//! Scripted shots (issue 78) render every frame but draw the HUD and read the frame back only
//! on the last one, and report the work they did (`ScriptedShotStats`). The saved PNG is the
//! same as when every frame drew its HUD and was read back. The GPU tests skip when there is no
//! hardware GPU.

use manifold_app::{
    AppOptions, ScriptedShotStats, drive_scripted_frames, run_scripted_shot,
    run_scripted_shot_players_with_stats, run_scripted_shot_with_stats,
};
use manifold_assets::{AssetRegistry, AtlasImage};
use manifold_audio::AudioEngine;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, ManifoldGame, PlayerInput, StandardGame};
use manifold_render::{DebugView, FrameScene, Renderer, create_headless_context};
use manifold_ui::{UiController, UiSettingsSnapshot};
use std::path::{Path, PathBuf};

/// A 4 x 3 room; the player spawns in the west end facing east. No sprites, decals or meshes
/// are placed in it.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn game() -> StandardGame {
    let session = GameSession::new(world(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    StandardGame::new("issue 78", session)
}

fn opts(w: u32, h: u32) -> AppOptions {
    AppOptions {
        initial_size: (w, h),
        ..AppOptions::default()
    }
}

/// True (and a message) when this machine has no GPU to run the test on.
fn no_gpu(o: &AppOptions) -> bool {
    match create_headless_context(o.backend) {
        Ok(_) => false,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            true
        }
    }
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold-issue78-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn walk_forward(_: &mut StandardGame, frame: u32) -> PlayerInput {
    PlayerInput {
        move_forward: if frame.is_multiple_of(2) { 1.0 } else { 0.0 },
        ..PlayerInput::default()
    }
}

#[test]
fn hud_and_readback_only_on_the_last_frame() {
    let o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("last");
    let mut g = game();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 30, walk_forward, &dir.join("shot.png")).expect("shot");
    let saved = dir.join("shot.png").exists();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(saved, "the PNG was not written");
    assert_eq!(stats.frames, 30);
    assert_eq!(stats.hud_draws, 1, "{stats:?}");
    assert_eq!(stats.readbacks, 1, "{stats:?}");
    assert_eq!(stats.frame_secs.len(), 30);
}

/// The old `run_scripted_shot` loop, built from public API: every frame draws the HUD on the
/// CPU and reads the frame back with `render_to_rgba8`; the last frame is saved.
fn old_scripted_shot<S>(game: &mut StandardGame, o: &AppOptions, frames: u32, script: S, path: &Path)
where
    S: FnMut(&mut StandardGame, u32) -> PlayerInput,
{
    let ctx = create_headless_context(o.backend).expect("gpu");
    let mut cfg = o.render_config;
    cfg.output_size = o.initial_size;
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let upload_all = |r: &mut Renderer, sess: &GameSession| {
        r.upload_cells(&ctx.device, &ctx.queue, &sess.gpu_cells);
        if !sess.assets.mesh_textures.is_empty() {
            r.upload_mesh_textures(&ctx.device, &ctx.queue, &sess.assets.mesh_textures);
        }
        if !sess.assets.large_mesh_textures.is_empty() {
            r.upload_large_mesh_textures(&ctx.device, &ctx.queue, &sess.assets.large_mesh_textures);
        }
        if !sess.assets.custom_pbr_layers.is_empty() {
            r.upload_custom_pbr_materials(
                &ctx.device,
                &ctx.queue,
                &sess.assets.custom_pbr_layers,
                &sess.assets.custom_pbr_slots,
                &sess.assets.custom_pbr_emissive,
            );
        }
        r.upload_vfx_atlases(&ctx.device, &ctx.queue, &sess.assets);
        r.upload_placed_decals(&ctx.device, &ctx.queue, sess.placed_decals());
    };
    upload_all(&mut renderer, game.session());
    let audio = AudioEngine::silent();
    let ui = UiController::new();
    let mut last = (Vec::new(), 0, 0);
    drive_scripted_frames(game, frames, script, |game, frame_i, out, level_changed| {
        game.sync_audio(&audio);
        let sess = game.session();
        if level_changed {
            upload_all(&mut renderer, sess);
        } else {
            for &cid in &out.dirty_cells {
                let i = cid as usize;
                renderer.update_cells_subrange(&ctx.queue, i, &sess.gpu_cells[i..i + 1]);
            }
        }
        renderer.sync_vfx_atlases(&ctx.device, &ctx.queue, &sess.assets);
        renderer.sync_placed_decals(&ctx.device, &ctx.queue, sess.decals_revision(), sess.placed_decals());
        let (meshes, sprites) = sess.build_visual_entities();
        let dyn_lights = sess.build_dynamic_lights();
        let ui_ctx = sess.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        let ui_rgba = ui.render_rgba(&ui_ctx, cfg.output_size.0, cfg.output_size.1);
        let overlay = (cfg.debug_view == DebugView::None).then_some(ui_rgba.as_slice());
        let scene = FrameScene {
            world: Some(&sess.world),
            camera: sess.view_camera(0),
            flashlight: sess.flashlight_state_for(0),
            sprites: &sprites,
            meshes: Some(&meshes),
            dynamic_lights: &dyn_lights,
            sky: sess.world.meta.sky,
            fog_color: sess.world.meta.fog_color,
            fog_density: sess.world.meta.fog_density,
            light_color: sess.world.meta.light_color,
            time_secs: sess.elapsed_secs,
            post: sess.post,
            hud: Some(&sess.hud),
            hud_overlay_rgba: overlay,
            reset_history: frame_i == 0 || level_changed,
            ..FrameScene::default()
        };
        last = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    });
    let (rgba, width, height) = last;
    let png = AtlasImage { width, height, rgba }.encode_png().expect("encode");
    std::fs::write(path, png).expect("write old shot");
}

#[test]
fn same_image_as_before() {
    let o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("same");
    let (new_png, old_png) = (dir.join("new.png"), dir.join("old.png"));
    let mut a = game();
    run_scripted_shot(&mut a, &o, 6, walk_forward, &new_png).expect("new shot");
    let mut b = game();
    old_scripted_shot(&mut b, &o, 6, walk_forward, &old_png);
    let new_bytes = std::fs::read(&new_png).expect("read new");
    let old_bytes = std::fs::read(&old_png).expect("read old");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!new_bytes.is_empty());
    assert!(
        new_bytes == old_bytes,
        "the shot differs from one that drew the HUD and read back every frame ({} vs {} bytes)",
        new_bytes.len(),
        old_bytes.len()
    );
}

#[test]
fn frame_times_are_recorded() {
    let o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("times");
    let mut g = game();
    let stats = run_scripted_shot_with_stats(&mut g, &o, 10, walk_forward, &dir.join("shot.png")).expect("shot");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(stats.frames, 10);
    assert_eq!(stats.frame_secs.len(), 10);
    assert!(stats.frame_secs.iter().all(|&s| s > 0.0), "{:?}", stats.frame_secs);
    assert!(stats.median_frame_secs() > 0.0);
    assert!(stats.median_frame_secs() <= stats.p90_frame_secs(), "{stats:?}");
}

#[test]
fn median_and_p90_of_known_lists() {
    let stats = |v: &[f32]| ScriptedShotStats {
        frame_secs: v.to_vec(),
        ..ScriptedShotStats::default()
    };
    let empty = stats(&[]);
    assert_eq!(empty.median_frame_secs(), 0.0);
    assert_eq!(empty.p90_frame_secs(), 0.0);
    // Unsorted on purpose.
    let odd = stats(&[5.0, 1.0, 3.0]);
    assert_eq!(odd.median_frame_secs(), 3.0);
    assert_eq!(odd.p90_frame_secs(), 5.0);
    let even = stats(&[4.0, 1.0, 3.0, 2.0]);
    assert_eq!(even.median_frame_secs(), 2.5);
    assert_eq!(even.p90_frame_secs(), 4.0);
    // 1..=10: nearest rank ceil(0.9 * 10) = 9.
    let ten = stats(&[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    assert_eq!(ten.median_frame_secs(), 5.5);
    assert_eq!(ten.p90_frame_secs(), 9.0);
    let one = stats(&[0.25]);
    assert_eq!(one.median_frame_secs(), 0.25);
    assert_eq!(one.p90_frame_secs(), 0.25);
}

#[test]
fn split_screen_draws_huds_once() {
    let mut o = opts(320, 180);
    if no_gpu(&o) {
        return;
    }
    o.local_players = 2;
    let dir = scratch_dir("split");
    let mut g = game();
    let stats = run_scripted_shot_players_with_stats(&mut g, &o, 8, |_, _| Vec::new(), &dir.join("shot.png"))
        .expect("split shot");
    let saved = dir.join("shot.png").exists();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(saved, "the PNG was not written");
    assert_eq!(g.session().player_count(), 2);
    assert_eq!(stats.frames, 8);
    assert_eq!(stats.hud_draws, 2, "{stats:?}");
    assert_eq!(stats.readbacks, 1, "{stats:?}");
    assert_eq!(stats.frame_secs.len(), 8);
}

/// 2000 frames at 1280x720 (about 33 s of a race). Prints the wall time; run with
/// `cargo test -p manifold-app --test issue_78_scripted_shot_work -- --ignored --nocapture`.
#[test]
#[ignore]
fn timing_2000_frames() {
    let o = opts(1280, 720);
    if no_gpu(&o) {
        return;
    }
    let dir = scratch_dir("timing");
    let mut g = game();
    let t = std::time::Instant::now();
    run_scripted_shot(&mut g, &o, 2000, walk_forward, &dir.join("shot.png")).expect("shot");
    let secs = t.elapsed().as_secs_f64();
    let _ = std::fs::remove_dir_all(&dir);
    println!("issue 78 timing: 2000 frames at 1280x720 took {secs:.2} s ({:.2} ms/frame)", secs * 1000.0 / 2000.0);
}
