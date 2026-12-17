//! `manifold` — The Headless LLM Developer & Verification CLI for Manifold Engine.
//!
//! Replaces a heavyweight GUI editor with deterministic command-line inspection, validation,
//! Starter Content baking, ray-traced visual verification, CPU/GPU parity checks, and scaffolding.

#![forbid(unsafe_code)]

mod asset_cmd;
mod audio_cmd;
mod demo_cmd;
mod kit_cmd;
mod look_cmd;
mod reference_cmd;

use manifold_assets::{
    AssetRegistry, AtlasImage, bake_starter_content, starter_euclidean_blueprint, starter_non_euclidean_blueprint,
};
use manifold_audio::AudioCenter;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::validate::validate;
use manifold_core::view::PostProfile;
use manifold_core::world::World;
use manifold_gameplay::{GameEvent, GameSession, LevelManager, PlayerInput, ViewMode};
use manifold_procgen::{ComposeConfig, LevelArchetype, compose_level};
use manifold_render::fixtures::{ALL_FIXTURES, Fixture, FixtureId};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, MsStats, PARITY_RANGE, PHYSICAL_PRIMARY_RANGE, ParityMeshes,
    PhysicalOptions, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode, WALK_COST_JOBS,
    WalkCostReport, create_headless_context, enumerate_adapters, fixtures, render_cpu_preview_png,
    render_unfolded_map_png, summarize_pass_timings, walk_cost_job_name,
};
use manifold_ui::{UiController, UiLevelItem, UiScreen, UiSettingsSnapshot};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        print_usage();
        return;
    }

    // `manifold <subcommand> --help` prints that subcommand's usage instead of running it.
    if args[1..].iter().any(|a| a == "--help" || a == "-h") {
        if args[0] == "make" && args.get(1).is_some_and(|a| a == "realism-kit") {
            println!("{}", kit_cmd::realism_kit_usage());
            return;
        }
        if matches!(args[0].as_str(), "asset" | "make") {
            let _ = asset_cmd::cmd_asset(&["--help".to_string()]);
            return;
        }
        match subcommand_usage(&args[0]) {
            Some(text) => {
                println!("{text}");
                return;
            }
            None => {
                eprintln!("ERROR: unknown subcommand '{}'. Run `manifold --help`.", args[0]);
                std::process::exit(1);
            }
        }
    }

    let result = match args[0].as_str() {
        "info" => cmd_info(),
        "make" if args.get(1).is_some_and(|a| a == "realism-kit") => kit_cmd::cmd_realism_kit(&args[2..]),
        "asset" | "make" => asset_cmd::cmd_asset(&args[1..]),
        "bake-assets" => cmd_bake_assets(&args[1..]),
        "audio" => cmd_audio(&args[1..]),
        "levels" => cmd_levels(&args[1..]),
        "validate" => cmd_validate(&args[1..]),
        "shot" => cmd_shot(&args[1..]),
        "playtest" => cmd_playtest(&args[1..]),
        "map" => cmd_map(&args[1..]),
        "agree" => cmd_agree(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "look-hashes" => look_cmd::cmd_look_hashes(&args[1..]),
        "compile-times" => look_cmd::cmd_compile_times(&args[1..]),
        "realism-reference" => reference_cmd::cmd_realism_reference(&args[1..]),
        "realism-demo" => demo_cmd::cmd_realism_demo(&args[1..]),
        "new" => cmd_new(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'. Run `manifold --help`.")),
    };

    if let Err(err) = result {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}

fn print_usage() {
    println!(
        "\
MANIFOLD ENGINE CLI (v{}) — LLM-First Euclidean & Non-Euclidean Ray-Traced Rust Game Engine

USAGE:
  cargo run -p manifold-cli -- <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  info        Enumerate GPUs (NVIDIA, AMD, Apple Silicon, Intel), backends (DX12/Vulkan/Metal) & upscalers
  asset|make  Universal Asset Forge: create ANY new 3D mesh, PBR material, SFX, music, NPC, sky, or level in 1 command, import files, compile TOML recipes, or GPU-preview (`asset --help`)
  make realism-kit  Write the generated realism test kit (glTF + PBR maps + kit.toml) (`make realism-kit --help`)
  bake-assets Materialize the 837-file Starter Content pack (200 .glb models, 128 PBR .toml/.png, 65 .wav SFX & music, 20 skies, 20 NPC templates, 10 levels)
  audio       Audio Center: `list`, `preview <slug>`, `validate`, `score`, `timeline <file>`, `init-score` (`audio --help`)
  levels      Inspect the Level Manager playlist (`levels list`) or validate all campaign levels (`levels validate`)
  validate    Compile & lint topological, Euclidean-embedding, collision, and reachability invariants
  shot        Render a headless GPU ray-traced PNG screenshot (supports --ui-screen, --talk-npc, debug buffers, upscalers & profiles)
  playtest    Execute a deterministic scripted headless LLM playtest (`playtest --script <path.toml>`) with JSON assertions & optional GPU shots
  map         Render a 2D unfolded architectural / overlapping non-Euclidean topology map PNG
  agree       Verify pixel-by-pixel CPU vs GPU primary ray-tracer parity
  bench       Benchmark shader compilation and GPU ray-tracing + upscaling throughput
  realism-reference  CPU path-traced reference crop of a pose, optionally compared with the GPU
  realism-demo       Build the kit-only realism demo, render P1-P9 headlessly, and run section 7 checks 1-16
  new         Scaffold a new standalone game project wired to LevelManager, AudioCenter & Manifold Engine
  look-hashes Render the built-in fixture scenes and print one FNV-1a hash pair per case (stylised/physical look regression)
  compile-times Time shader module parsing and pipeline creation (stylised, and optionally physical)

Run `manifold <SUBCOMMAND> --help` for a subcommand's options.
",
        env!("CARGO_PKG_VERSION")
    );
}

const WORLD_FLAGS: &str = "\
WORLD SOURCE (default: a procedural Euclidean facility):
  --blueprint <file.toml|.ron|.json>   Level blueprint to load
  --world <file.ron|.json>   World saved by game code (World::to_ron_string)
  --archetype <euclidean|backrooms|hybrid>  Procedural archetype (alias --template)
  --seed <u64>  --tier <u32>           Procedural seed and depth tier
  --post <clean|cinematic|camcorder|scifi>  Override the post-process profile";

/// Usage text for `manifold <subcommand> --help`.
fn subcommand_usage(cmd: &str) -> Option<String> {
    let text = match cmd {
        "info" => "manifold info\n  List GPU adapters, backends and upscaler support.".to_string(),
        "bake-assets" => "manifold bake-assets [--dir assets]\n  Write the Starter Content pack into --dir (default ./assets).".to_string(),
        "audio" => "manifold audio list [--dir assets]\n  List the Audio Center catalog and report clips that failed to load.\nmanifold audio preview <slug> [--out out/audio_preview.wav] [--secs 2.5] [--dir assets]\n  Render one asset alone (no ambience hum) to a 16-bit stereo WAV (0.1-30 s).\nmanifold audio validate [--dir assets]\n  Check audio/score.toml, audio/palette.toml, every clip they use (exists and decodes), stem\n  lengths, tempo data, and the audio rule actions and music tracks of every level; exit 1 on errors.\nmanifold audio score [--dir assets]\n  Print the resolved score: parameters, states and layers, transitions, auto rules, stingers,\n  bindings, mix routes, per-level states (and the palette's entries).\nmanifold audio timeline <timeline.toml> [--out out/audio_timeline.wav] [--dir assets]\n  Render a scripted timeline offline (deterministic) and print peak, RMS, clicks and transitions.\n  Keys: seconds, sample_rate, hum, ambience, [[cue]] at, state, state_now, fade, params, stinger,\n  event, music, stop_music, level.\nmanifold audio init-score [--dir assets] [--force]\n  Write commented audio/score.toml and audio/palette.toml templates to start from.\nmanifold audio cut <in.wav|.ogg> [--out-dir out/audio_cuts] [--prefix clip] [--threshold 0.03] [--min-silence 0.15] [--min-clip 0.08] [--pad 0.02] [--fade 0.01]\n  Split a field recording into separate WAV clips by RMS loudness with click-free edge fades.\nmanifold audio loop <in.wav|.ogg> [--out out/audio_loop.wav] [--secs 2.0] [--fade 0.15] [--highpass 0] [--half-rate]\n  Find the steadiest stretch of a recording, optionally high-pass and halve sample rate, and equal-power crossfade a seamless WAV loop.".to_string(),
        "levels" => "manifold levels list [--dir assets]\nmanifold levels validate [--dir assets] [--strict]\n  List or validate every level in level_playlist.toml (exit 1 if any fails; warnings are printed, and --strict also fails on any warning).".to_string(),
        "validate" => format!("manifold validate [WORLD SOURCE]\n  Print the validation report as JSON (errors, warnings, reachability_warnings); exit 1 if the world has errors.\n  --strict  also exit 1 if there are any warnings.\n  --physical  also print (to stderr) the stylised-only sky and fog settings that physical shading would ignore.\n{WORLD_FLAGS}"),
        "shot" => format!("manifold shot [WORLD SOURCE] [OPTIONS]\n  Render a screenshot PNG.\nOPTIONS:\n  --out <file.png>  (default out/shot.png)   --size WxH (default 1280x720)\n  --quality off|low|medium|high|ultra   --shading stylised|physical\n  (medium: physical shading traces reflections but no near-field GI rays; a physical shot\n   starts from automatic exposure and the photographic look)\n  --upscale auto|dlss|tsr|bilinear (metalfx = tsr)\n  --preset native|quality|balanced|performance|ultra   --debug <view>\n  --backend auto|vulkan|dx12|metal   --frames <1-64> (default 4)\n  --sharpness <0-1>  (RCAS sharpening after the upscaler; 0 = none)\n  --showcase <index|name>   --no-hud   --cpu (CPU ray-cast preview, no GPU)\n  --third-person  (player 0's built-in third-person view, snapped fully out)\n  --ui-screen hud|dialogue|pause|codex|codex-npcs|levels|settings|controls\n  --talk-npc <npc_id>   (error if the NPC does not exist)\n{WORLD_FLAGS}"),
        "playtest" => "manifold playtest --script <file.toml> [--out-dir out/playtest] [--size WxH] [--backend ...]\n  Run a scripted playtest; prints a JSON report and exits 1 if an assertion fails.\n  Unknown keys in the script are errors. See the schema in `manifold playtest --schema`.".to_string(),
        "map" => format!("manifold map [WORLD SOURCE] [--out out/map.png] [--size <px>] [--depth <n>]\n  Render the unfolded topology map.\n{WORLD_FLAGS}"),
        "agree" => format!(
            "manifold agree [WORLD SOURCE] [--fixture NAME|all] [--shading stylised|physical] [--meshes] [--backend auto|vulkan|dx12|metal]\n  CPU vs GPU primary-ray parity; exit 1 below 99.5%.\n  --fixture NAME|all  test a built-in fixture scene (room_lights, courtyard_sun, portals, meshes, materials, dynamic) or all six instead of a world source\n  --shading S  stylised (default) or physical (compiles the physical set first)\n  --meshes  also trace the level's placed meshes on both sides (instances and triangles must agree)\n{WORLD_FLAGS}"
        ),
        "bench" => format!(
            "manifold bench [WORLD SOURCE] [--fixture NAME] [--shading stylised|physical] [--memory] [--walk-cost] [--size WxH] [--frames N] [--passes] [--preset P] [--quality Q] [--warmup W] [--sprites N [--sprites-here]] [--decals N] [--backend auto|vulkan|dx12|metal]\n  Time shader compilation and frames; --sprites adds N spark billboards (spread over every cell, or all in the player's cell), --decals places N decals over the cells' floors, walls and ceilings.\n  --fixture NAME  render a built-in fixture scene (room_lights, courtyard_sun, portals, meshes, materials, dynamic) instead of a world source\n  --shading S  stylised (default) or physical (compiles the physical set first; a world's frames then start from the physical post defaults, auto exposure, AgX and physical bloom, as a game's do, so they cost a little more than the fixed-exposure frames benches measured before those defaults)\n  --memory  list the GPU memory of every texture and buffer the renderer holds\n  --walk-cost  after the run, render the scene in the walk-cost view at the traced size and print per-job iteration means and cut-short fractions\n  --passes  per-frame wall, CPU and per-pass GPU times (median, p90); waits for the GPU every frame\n  --warmup W  frames rendered before measuring (default 0; 16 with --passes)\n{WORLD_FLAGS}"
        ),
        "realism-reference" => reference_cmd::USAGE.to_string(),
        "realism-demo" => demo_cmd::USAGE.to_string(),
        "new" => "manifold new <slug> [--mode euclidean|non_euclidean] [--dir <folder>] [--member] [--force]\n  Scaffold a game crate with its own [workspace] and Cargo.lock, so building it never changes\n  the engine's Cargo.lock. Default folder: games/<slug>; run it with `cd games/<slug>` then\n  `cargo run`. Inside this checkout it depends on the engine crates by relative path, starts\n  from a copy of the engine's Cargo.lock and shares the engine's target/ (.cargo/config.toml).\n  With --dir outside this checkout it depends on the engine by absolute path and has its own\n  target/. --member scaffolds the old layout instead: a member of this workspace (folder\n  directly under games/) that you add to `members` in the root Cargo.toml by hand, which\n  changes the engine's Cargo.lock. Refuses a non-empty folder unless --force.".to_string(),
        "look-hashes" => "manifold look-hashes [--fixture NAME] [--shading stylised|physical] [--out FILE] [--backend auto|vulkan|dx12|metal]\n  Render the six built-in fixture scenes (room_lights, courtyard_sun, portals, meshes, materials, dynamic) at every case and print `<case> rgba=<hash> resolved=<hash>` lines; compare two runs with diff.".to_string(),
        "compile-times" => "manifold compile-times [--shading stylised|physical] [--backend auto|vulkan|dx12|metal]\n  Create one renderer (256x144), prepare physical pipelines when asked, and print naga vs pipeline compile milliseconds.".to_string(),
        _ => return None,
    };
    Some(text)
}

/// Parse a `--backend` value; unknown values are an error rather than a silent fallback.
fn parse_backend(v: &str) -> Result<BackendPreference, String> {
    match v.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendPreference::Auto),
        "vulkan" | "vk" => Ok(BackendPreference::Vulkan),
        "dx12" | "d3d12" => Ok(BackendPreference::Dx12),
        "metal" | "mtl" => Ok(BackendPreference::Metal),
        other => Err(format!("unknown --backend '{other}' (expected auto|vulkan|dx12|metal)")),
    }
}

/// Value of `--name <value>` in `args`, if present.
fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].as_str())
}

fn cmd_info() -> Result<(), String> {
    let adapters = enumerate_adapters();
    println!("=== Manifold Engine Hardware RHI Discovery ===");
    println!("Host OS / Arch : {} / {}", std::env::consts::OS, std::env::consts::ARCH);
    println!(
        "DLSS NGX Shim  : {}",
        if manifold_render::GpuAdapterReport::default_ngx_flag() {
            "Linked (Native NGX D3D12 Enabled)"
        } else {
            "Not linked in this build (Cross-Vendor WGSL FSR/TSR + RCAS Active)"
        }
    );
    if adapters.is_empty() {
        println!("Adapters       : (none detected)");
    } else {
        for (i, a) in adapters.iter().enumerate() {
            println!(
                "  [{i}] {} | Vendor: {} (0x{:04X}) | Backend: {} | Type: {} | HW RayQuery: {} | Recommended Upscaler: {}",
                a.name,
                a.vendor.name(),
                a.vendor_id,
                a.backend,
                a.device_type,
                a.supports_hardware_ray_query,
                a.recommended_upscaler
            );
        }
    }
    Ok(())
}

trait NgxFlagHelper {
    fn default_ngx_flag() -> bool;
}
impl NgxFlagHelper for manifold_render::GpuAdapterReport {
    fn default_ngx_flag() -> bool {
        cfg!(feature = "dlss")
    }
}

fn cmd_bake_assets(args: &[String]) -> Result<(), String> {
    let mut dir = PathBuf::from("assets");
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--dir" && i + 1 < args.len() {
            dir = PathBuf::from(&args[i + 1]);
            i += 1;
        }
        i += 1;
    }
    let summary = bake_starter_content(&dir)?;
    println!(
        "Baked Starter Content into '{}' ({} files: {} .glb meshes, {} PBR materials, {} .png PBR maps & atlases, {} .wav SFX/ambience clips, {} .wav music tracks + audio_center.toml, {} .toml sky environments, {} .toml NPC templates, {} .toml level blueprints + level_playlist.toml)",
        dir.display(),
        summary.files_written,
        summary.meshes,
        summary.materials,
        summary.textures,
        summary.audio_wavs,
        summary.music_tracks,
        summary.environments,
        summary.npc_templates,
        summary.blueprints
    );
    Ok(())
}

fn cmd_audio(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let mut dir = PathBuf::from("assets");
    let mut out_path = PathBuf::from(match sub {
        "timeline" => "out/audio_timeline.wav",
        "loop" => "out/audio_loop.wav",
        _ => "out/audio_preview.wav",
    });
    let mut out_dir = PathBuf::from("out/audio_cuts");
    let mut prefix = String::new();
    let mut secs = if sub == "loop" { 2.0f32 } else { 2.5f32 };
    let mut threshold = 0.03f32;
    let mut min_silence = 0.15f32;
    let mut min_clip = 0.08f32;
    let mut pad = 0.02f32;
    let mut fade = if sub == "loop" { 0.15f32 } else { 0.01f32 };
    let mut highpass = 0.0f32;
    let mut half_rate = false;
    let mut force = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--prefix" if i + 1 < args.len() => {
                prefix = args[i + 1].clone();
                i += 1;
            }
            "--secs" if i + 1 < args.len() => {
                secs = args[i + 1].parse::<f32>().unwrap_or(secs).clamp(0.1, 30.0);
                i += 1;
            }
            "--threshold" if i + 1 < args.len() => {
                threshold = args[i + 1].parse::<f32>().unwrap_or(threshold);
                i += 1;
            }
            "--min-silence" if i + 1 < args.len() => {
                min_silence = args[i + 1].parse::<f32>().unwrap_or(min_silence);
                i += 1;
            }
            "--min-clip" if i + 1 < args.len() => {
                min_clip = args[i + 1].parse::<f32>().unwrap_or(min_clip);
                i += 1;
            }
            "--pad" if i + 1 < args.len() => {
                pad = args[i + 1].parse::<f32>().unwrap_or(pad);
                i += 1;
            }
            "--fade" if i + 1 < args.len() => {
                fade = args[i + 1].parse::<f32>().unwrap_or(fade);
                i += 1;
            }
            "--highpass" if i + 1 < args.len() => {
                highpass = args[i + 1].parse::<f32>().unwrap_or(highpass);
                i += 1;
            }
            "--half-rate" => half_rate = true,
            "--force" => force = true,
            _ => {}
        }
        i += 1;
    }

    match sub {
        "validate" => return audio_cmd::validate(&dir),
        "score" => return audio_cmd::print_score(&dir),
        "timeline" => {
            let file = args.get(1).filter(|s| !s.starts_with("--")).ok_or(
                "usage: manifold audio timeline <timeline.toml> [--out out/audio_timeline.wav] [--dir assets]",
            )?;
            return audio_cmd::timeline(&dir, Path::new(file), &out_path);
        }
        "init-score" => return audio_cmd::init_score(&dir, force),
        "cut" => {
            let file = args.get(1).filter(|s| !s.starts_with("--")).ok_or(
                "usage: manifold audio cut <in.wav|.ogg> [--out-dir out/audio_cuts] [--prefix clip] [--threshold 0.03] [--min-silence 0.15] [--min-clip 0.08] [--pad 0.02] [--fade 0.01]",
            )?;
            return audio_cmd::cut(
                Path::new(file),
                &out_dir,
                &prefix,
                manifold_audio::AudioCutOptions {
                    threshold,
                    min_silence_secs: min_silence,
                    min_clip_secs: min_clip,
                    pad_secs: pad,
                    fade_secs: fade,
                },
            );
        }
        "loop" => {
            let file = args.get(1).filter(|s| !s.starts_with("--")).ok_or(
                "usage: manifold audio loop <in.wav|.ogg> [--out out/audio_loop.wav] [--secs 2.0] [--fade 0.15] [--highpass 0] [--half-rate]",
            )?;
            return audio_cmd::make_loop(
                Path::new(file),
                &out_path,
                manifold_audio::AudioLoopOptions {
                    target_secs: secs,
                    fade_secs: fade,
                    highpass_hz: highpass,
                    half_rate,
                },
            );
        }
        _ => {}
    }

    let mut center =
        if dir.is_dir() { AudioCenter::load_from_dir(&dir, 22_050) } else { AudioCenter::builtin_starter(22_050) };

    match sub {
        "list" | "status" => {
            let status = center.inspect();
            println!(
                "=== Manifold Audio Center ({} registered assets, {} loaded PCM clips) ===",
                status.registered_assets, status.loaded_pcm_clips
            );
            for err in center.load_errors() {
                println!("  [LOAD ERROR] {err}");
            }
            for e in center.entries() {
                println!(
                    "  [{:3}] {:<32} | bus={:<8} | cat={:<11} | {:4.2}s | loop={:<5} | {}",
                    e.clip_id,
                    e.id,
                    e.bus.as_str(),
                    e.category,
                    e.duration_secs,
                    e.looping,
                    e.path
                );
            }
            Ok(())
        }
        "preview" => {
            let slug = args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .ok_or("usage: manifold audio preview <slug> [--out out/preview.wav] [--secs 2.5]")?;
            let entry =
                center.entry(slug).cloned().ok_or_else(|| format!("unknown audio asset '{slug}' in Audio Center"))?;
            let wav = center.render_preview_wav(slug, secs)?;
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
            }
            fs::write(&out_path, wav).map_err(|e| format!("write error: {e}"))?;
            println!(
                "Rendered Audio Center stereo preview for '{}' ({:.2}s, bus={}) -> {}",
                slug,
                secs,
                entry.bus.as_str(),
                out_path.display()
            );
            Ok(())
        }
        other => Err(format!(
            "unknown `manifold audio` action '{other}' (expected list, preview <slug>, validate, score, timeline <file>, init-score, cut <file>, loop <file>)"
        )),
    }
}

fn cmd_levels(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let mut dir = PathBuf::from("assets");
    let strict = args.iter().any(|a| a == "--strict");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--dir" && i + 1 < args.len() {
            dir = PathBuf::from(&args[i + 1]);
            i += 1;
        }
        i += 1;
    }

    let mgr = if dir.is_dir() { LevelManager::load_from_dir(&dir)? } else { LevelManager::builtin_starter() };

    match sub {
        "list" => {
            println!("=== Manifold Level Manager: '{}' ({} levels) ===", mgr.campaign_title, mgr.levels().len());
            for (idx, lvl) in mgr.levels().iter().enumerate() {
                println!(
                    "  [{}] {:<26} | mode={:<13?} | music={:<28} | ambience={:<24} -> next={}",
                    idx,
                    lvl.id,
                    lvl.geometry_mode,
                    lvl.music_track.as_deref().unwrap_or("-"),
                    lvl.ambience_track.as_deref().unwrap_or("-"),
                    lvl.next_level.as_deref().unwrap_or("(end)")
                );
            }
            Ok(())
        }
        "validate" | "validate-all" => {
            let results = mgr.validate_all_levels();
            let mut failed = 0usize;
            for (id, res) in &results {
                match res {
                    Ok(rep) if rep.ok() => {
                        let n_warn = rep.warnings.len() + rep.reachability_warnings.len();
                        println!(
                            "  [OK]   {:<26} | cells={:<3} | reachable={:<3} | euclidean={:<5} | exit_steps={}",
                            id,
                            rep.stats.cells,
                            rep.stats.reachable,
                            rep.stats.is_strictly_euclidean,
                            rep.stats.exit_steps
                        );
                        for w in rep.warnings.iter().chain(&rep.reachability_warnings) {
                            println!("         warning: {w}");
                        }
                        if strict && n_warn > 0 {
                            failed += 1;
                        }
                    }
                    Ok(rep) => {
                        failed += 1;
                        println!("  [FAIL] {id}: {:?}", rep.errors);
                    }
                    Err(e) => {
                        failed += 1;
                        println!("  [ERR]  {id}: {e}");
                    }
                }
            }
            if failed > 0 {
                return Err(format!("{failed} level(s) in LevelManager failed validation"));
            }
            println!("All {} registered levels in LevelManager passed validation.", results.len());
            Ok(())
        }
        other => Err(format!("unknown `manifold levels` action '{other}' (expected `list` or `validate`)")),
    }
}

fn load_world_from_flags(args: &[String]) -> Result<(World, PostProfile), String> {
    let mut blueprint_path: Option<PathBuf> = None;
    let mut world_path: Option<PathBuf> = None;
    let mut archetype = LevelArchetype::EuclideanFacility;
    let mut seed = 42u64;
    let mut tier = 1u32;
    let mut post_override: Option<PostProfile> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--blueprint" if i + 1 < args.len() => {
                blueprint_path = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--world" if i + 1 < args.len() => {
                world_path = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            flag @ ("--world" | "--blueprint") => return Err(format!("{flag} needs a file")),
            "--archetype" | "--template" if i + 1 < args.len() => {
                archetype = match args[i + 1].to_ascii_lowercase().as_str() {
                    "euclidean" | "facility" => LevelArchetype::EuclideanFacility,
                    "backrooms" | "non_euclidean" | "liminal" => LevelArchetype::LiminalBackrooms,
                    "hybrid" | "showcase" => LevelArchetype::HybridShowcase,
                    other => return Err(format!("unknown archetype '{other}'")),
                };
                i += 1;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().map_err(|_| "invalid --seed integer")?;
                i += 1;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].parse().map_err(|_| "invalid --tier integer")?;
                i += 1;
            }
            "--post" if i + 1 < args.len() => {
                post_override = Some(parse_post_profile(&args[i + 1])?);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(path) = world_path {
        if blueprint_path.is_some() {
            return Err("use one of --world and --blueprint, not both".into());
        }
        let world = read_world_file(&path)?;
        return Ok((world, post_override.unwrap_or(PostProfile::CleanModern)));
    }

    if let Some(path) = blueprint_path {
        let raw = fs::read_to_string(&path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let bp = if ext == "ron" {
            LevelBlueprint::from_ron_str(&raw)?
        } else if ext == "json" {
            LevelBlueprint::from_json_str(&raw)?
        } else {
            LevelBlueprint::from_toml_str(&raw)?
        };
        let profile = post_override.unwrap_or(bp.post_profile);
        let world = bp.compile()?;
        return Ok((world, profile));
    }

    let default_profile = match archetype {
        LevelArchetype::LiminalBackrooms => PostProfile::RetroCamcorder,
        LevelArchetype::EuclideanFacility => PostProfile::CleanModern,
        LevelArchetype::HybridShowcase => PostProfile::CinematicFilmic,
    };
    let world = compose_level(&ComposeConfig { archetype, depth_tier: tier, seed });
    Ok((world, post_override.unwrap_or(default_profile)))
}

/// Read a world file written by game code: `.ron` ([`World::from_ron_str`]) or `.json`
/// ([`World::from_json_str`]); any other extension is an error naming the two.
fn read_world_file(path: &Path) -> Result<World, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext != "ron" && ext != "json" {
        return Err(format!("world file '{}' must end in .ron or .json", path.display()));
    }
    let raw = fs::read_to_string(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    let parsed = if ext == "ron" { World::from_ron_str(&raw) } else { World::from_json_str(&raw) };
    parsed.map_err(|e| format!("'{}': {e}", path.display()))
}

/// Refuse a world a session cannot host: no cells, or the spawn cell outside it (a world file can
/// hold either; a blueprint cannot). `validate` and `map` still report on such a world.
fn check_world_runnable(world: &World) -> Result<(), String> {
    let name = &world.meta.name;
    if world.is_empty() {
        return Err(format!("world '{name}' has no cells"));
    }
    let spawn = world.meta.spawn.cell;
    if spawn as usize >= world.len() {
        return Err(format!("world '{name}': spawn cell {spawn} is outside the world ({} cells)", world.len()));
    }
    Ok(())
}

fn parse_post_profile(s: &str) -> Result<PostProfile, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "clean" | "modern" | "clean_modern" => Ok(PostProfile::CleanModern),
        "cinematic" | "filmic" => Ok(PostProfile::CinematicFilmic),
        "camcorder" | "vhs" | "retro" => Ok(PostProfile::RetroCamcorder),
        "scifi" | "high_contrast" => Ok(PostProfile::HighContrastSciFi),
        other => Err(format!("unknown --post profile '{other}'")),
    }
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let strict = args.iter().any(|a| a == "--strict");
    let (world, _) = load_world_from_flags(args)?;
    let report = validate(&world);
    let json = serde_json::to_string_pretty(&report).unwrap_or_default();
    println!("{json}");
    if args.iter().any(|a| a == "--physical") {
        let m = &world.meta;
        for note in manifold_core::physical_sky_notes(&m.sky, m.fog_color, m.fog_density) {
            eprintln!("note (physical shading): {note}");
        }
    }
    if !report.ok() {
        return Err(format!("world '{}' failed validation with {} error(s)", world.meta.name, report.errors.len()));
    }
    let n_warn = report.warnings.len() + report.reachability_warnings.len();
    if strict && n_warn > 0 {
        return Err(format!("world '{}' has {n_warn} warning(s) and --strict is set", world.meta.name));
    }
    Ok(())
}

fn cmd_shot(args: &[String]) -> Result<(), String> {
    let (world, post_profile) = load_world_from_flags(args)?;
    check_world_runnable(&world)?;
    let mut out_path = PathBuf::from("out/shot.png");
    let mut size = (1280u32, 720u32);
    let mut quality = RayQuality::High;
    let mut physical_options = PhysicalOptions::default();
    let mut upscale = UpscaleMode::Auto;
    let mut preset = QualityPreset::Quality;
    let mut debug_view = DebugView::None;
    let mut backend = BackendPreference::Auto;
    let mut showcase_sel: Option<String> = None;
    let mut warmup_frames = 4u32;
    let mut sharpness: Option<f32> = None;
    let mut cpu_only = false;
    let mut show_hud = true;
    let mut ui_screen_arg: Option<String> = None;
    let mut talk_npc_arg: Option<String> = None;
    let mut third_person = false;
    let mut shading = ShadingModel::Stylised;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                let (a, b) = args[i + 1].split_once('x').ok_or("expected --size WIDTHxHEIGHT")?;
                size = (a.parse().map_err(|_| "bad width")?, b.parse().map_err(|_| "bad height")?);
                i += 1;
            }
            "--third-person" => {
                third_person = true;
            }
            "--quality" if i + 1 < args.len() => {
                (quality, physical_options) = parse_quality_tier(&args[i + 1])?;
                i += 1;
            }
            "--shading" if i + 1 < args.len() => {
                shading = ShadingModel::from_name(&args[i + 1])
                    .ok_or_else(|| format!("unknown --shading '{}' (expected stylised|physical)", args[i + 1]))?;
                i += 1;
            }
            "--upscale" if i + 1 < args.len() => {
                upscale = match args[i + 1].to_ascii_lowercase().as_str() {
                    "auto" => UpscaleMode::Auto,
                    "dlss" => UpscaleMode::Dlss,
                    "tsr" | "fsr" | "tsr_rcas" => UpscaleMode::TsrRcas,
                    "metalfx" => {
                        // Kept for existing scripts; it never had a MetalFX path of its own.
                        eprintln!("warning: there is no MetalFX path; --upscale metalfx runs TSR+RCAS");
                        UpscaleMode::TsrRcas
                    }
                    "bilinear" => UpscaleMode::Bilinear,
                    other => return Err(format!("unknown --upscale '{other}'")),
                };
                i += 1;
            }
            "--preset" if i + 1 < args.len() => {
                preset = match args[i + 1].to_ascii_lowercase().as_str() {
                    "native" | "dlaa" => QualityPreset::NativeAA,
                    "quality" => QualityPreset::Quality,
                    "balanced" => QualityPreset::Balanced,
                    "performance" => QualityPreset::Performance,
                    "ultra" => QualityPreset::UltraPerformance,
                    other => return Err(format!("unknown --preset '{other}'")),
                };
                i += 1;
            }
            "--debug" if i + 1 < args.len() => {
                debug_view = DebugView::from_name(&args[i + 1])
                    .ok_or_else(|| format!("unknown --debug view '{}'", args[i + 1]))?;
                i += 1;
            }
            "--backend" if i + 1 < args.len() => {
                backend = parse_backend(&args[i + 1])?;
                i += 1;
            }
            "--showcase" if i + 1 < args.len() => {
                showcase_sel = Some(args[i + 1].clone());
                i += 1;
            }
            "--frames" if i + 1 < args.len() => {
                warmup_frames = args[i + 1].parse::<u32>().map_err(|_| "bad --frames")?.clamp(1, 64);
                i += 1;
            }
            "--sharpness" if i + 1 < args.len() => {
                sharpness = match args[i + 1].parse::<f32>() {
                    Ok(s) if s.is_finite() && (0.0..=1.0).contains(&s) => Some(s),
                    _ => return Err(format!("bad --sharpness '{}' (expected a number from 0 to 1)", args[i + 1])),
                };
                i += 1;
            }
            "--no-hud" => {
                show_hud = false;
            }
            "--ui-screen" if i + 1 < args.len() => {
                ui_screen_arg = Some(args[i + 1].clone());
                show_hud = true;
                i += 1;
            }
            "--talk-npc" if i + 1 < args.len() => {
                talk_npc_arg = Some(args[i + 1].clone());
                show_hud = true;
                i += 1;
            }
            "--cpu" => {
                cpu_only = true;
            }
            _ => {}
        }
        i += 1;
    }

    let assets = if Path::new("assets").is_dir() {
        AssetRegistry::load_from_dir(Path::new("assets"))
    } else {
        AssetRegistry::builtin_starter()
    };
    let mut session = GameSession::new(world, assets, post_profile);

    if let Some(sel) = &showcase_sel {
        apply_showcase_pose(&mut session, sel);
    }
    if third_person {
        session.set_view_mode(0, ViewMode::ThirdPerson);
        session.player.snap_view();
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
    }

    if cpu_only {
        let cam = session.view_camera(0);
        let png = render_cpu_preview_png(&session.world, &cam, size.0, size.1)?;
        fs::write(&out_path, png).map_err(|e| format!("write error: {e}"))?;
        println!("Wrote CPU ray-cast preview -> {}", out_path.display());
        return Ok(());
    }

    let ctx = create_headless_context(backend)?;
    let mut cfg = RenderConfig {
        quality,
        upscale_mode: upscale,
        quality_preset: preset,
        output_size: size,
        debug_view,
        shading,
        physical: physical_options,
        ..RenderConfig::default()
    };
    if let Some(s) = sharpness {
        cfg.rcas_sharpness = s;
    }
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    if shading == ShadingModel::Physical {
        renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
    }
    // Physical shots start from physical post defaults (`GameSession::frame_post`).
    session.shading = renderer.active_shading();
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
    let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &session.assets);
    if session.assets.has_material_overrides() {
        renderer.upload_material_overrides(&ctx.device, &ctx.queue, &session.assets);
    }
    renderer.upload_vfx_atlases(&ctx.device, &ctx.queue, &session.assets);
    renderer.upload_placed_decals(&ctx.device, &ctx.queue, session.placed_decals());

    let mut ui = UiController::new();
    if let Some(npc_id) = &talk_npc_arg {
        open_shot_dialogue(&mut session, npc_id)?;
    }
    if let Some(scr) = &ui_screen_arg {
        match scr.to_ascii_lowercase().as_str() {
            "hud" | "ingame" => {
                ui.screen = UiScreen::InGame;
            }
            "dialogue" => {
                ui.screen = UiScreen::InGame;
                if session.active_npc_dialogue.is_none() {
                    let first_id = session.npcs.iter().find(|n| n.alive).map(|n| n.id.clone()).ok_or_else(|| {
                        format!("--ui-screen dialogue: level '{}' has no NPC to talk to", session.world.meta.name)
                    })?;
                    open_shot_dialogue(&mut session, &first_id)?;
                }
            }
            "pause" => {
                ui.screen = UiScreen::PauseMenu;
            }
            "codex" | "quests" => {
                ui.screen = UiScreen::Codex;
                ui.codex_tab = 0;
                if session.quests.is_empty()
                    && let Some(npc) = session.npcs.iter().find(|n| n.quest_id.is_some())
                {
                    session.quests.push(manifold_gameplay::QuestEntry {
                        id: npc.quest_id.clone().unwrap_or_default(),
                        title: npc.quest_title.clone().unwrap_or_else(|| "Active Contract".into()),
                        objective: npc.quest_objective.clone().unwrap_or_else(|| "Complete field mission".into()),
                        status: manifold_gameplay::QuestStatus::Active,
                        reward_item: Some("citadel_passkey".into()),
                    });
                }
            }
            "codex-npcs" | "npcs" => {
                ui.screen = UiScreen::Codex;
                ui.codex_tab = 1;
            }
            "levels" => {
                ui.screen = UiScreen::LevelSelect;
            }
            "settings" => {
                ui.screen = UiScreen::Settings;
            }
            "controls" | "inspector" => {
                ui.screen = UiScreen::Controls;
            }
            other => {
                return Err(format!(
                    "unknown --ui-screen '{other}' (expected hud|dialogue|pause|codex|codex-npcs|levels|settings|controls)"
                ));
            }
        }
    }

    let level_items: Vec<UiLevelItem> = manifold_gameplay::builtin_level_playlist_entries()
        .into_iter()
        .map(|l| UiLevelItem {
            is_current: l.title == session.world.meta.name,
            id: l.id,
            title: l.title,
            mode_label: format!("{:?}", l.geometry_mode),
        })
        .collect();
    let settings_snap = UiSettingsSnapshot {
        ray_quality_label: format!("{quality:?}"),
        upscaler_label: format!("{upscale:?} ({})", renderer.active_upscaler().as_str()),
        preset_label: format!("{preset:?}"),
        debug_view_label: format!("{debug_view:?}"),
        post_profile_label: format!("{post_profile:?}"),
        ..UiSettingsSnapshot::default()
    };
    let active_bgm = manifold_gameplay::builtin_level_playlist_entries()
        .into_iter()
        .find(|l| l.title == session.world.meta.name)
        .and_then(|l| l.music_track);

    let mut rgba = Vec::new();
    let mut w = size.0;
    let mut h = size.1;
    for f in 0..warmup_frames {
        let _ = session.step(&PlayerInput::default(), 1.0 / 60.0);
        let (meshes, sprites) = session.build_visual_entities();
        let dyn_lights = session.build_dynamic_lights();
        let mut ui_ctx = session.build_ui_context(level_items.clone(), settings_snap.clone(), active_bgm.clone());
        ui_ctx.fps = 120.0;
        let ui_rgba = ui.render_rgba(&ui_ctx, size.0, size.1);
        let scene = FrameScene {
            world: Some(&session.world),
            camera: session.view_camera(0),
            flashlight: session.flashlight_state(),
            sprites: &sprites,
            meshes: Some(&meshes),
            dynamic_lights: &dyn_lights,
            sky: session.world.meta.sky,
            fog_color: session.world.meta.fog_color,
            fog_density: session.world.meta.fog_density,
            light_color: session.world.meta.light_color,
            time_secs: session.elapsed_secs,
            post: session.frame_post(),
            hud: if show_hud && debug_view == DebugView::None { Some(&session.hud) } else { None },
            hud_overlay_rgba: if show_hud && debug_view == DebugView::None { Some(&ui_rgba) } else { None },
            hud_overlay_revision: None,
            hud_overlay_dirty: None,
            reset_history: f == 0,
            view_player: 0,
        };
        let res = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        rgba = res.0;
        w = res.1;
        h = res.2;
        session.recycle_visual_entities(meshes);
    }

    let img = AtlasImage { width: w, height: h, rgba };
    fs::write(&out_path, img.encode_png()?).map_err(|e| format!("write error: {e}"))?;
    let phys_str =
        renderer.physical_compile_ms().map_or_else(String::new, |ms| format!(", physical_compile={ms:.1}ms"));
    println!(
        "Rendered '{}' ({w}x{h}, quality={quality:?}, upscaler={}, shading={}, shader_compile={:.1}ms{phys_str}) on {} [{}] -> {}",
        session.world.meta.name,
        renderer.active_upscaler().as_str(),
        shading.name(),
        renderer.shader_compile_ms,
        ctx.report.name,
        ctx.report.backend,
        out_path.display()
    );
    Ok(())
}

/// Move player 0 to the showcase selected by index or name substring, updating `phys.z` to
/// that cell's floor elevation so first- and third-person cameras sit at the right height.
fn apply_showcase_pose(session: &mut GameSession, sel: &str) -> bool {
    let pose = if let Ok(idx) = sel.parse::<usize>() {
        session.world.meta.showcases.get(idx).map(|(_, p)| *p)
    } else {
        let needle = sel.to_ascii_lowercase();
        session
            .world
            .meta
            .showcases
            .iter()
            .find(|(name, _)| name.to_ascii_lowercase().contains(&needle))
            .map(|(_, p)| *p)
    };
    let Some(p) = pose else {
        return false;
    };
    session.player.pose = p;
    if (p.cell as usize) < session.world.len() {
        session.player.phys.z = session.world.cell(p.cell).floor.at(p.x, p.y);
    }
    true
}

/// Open the dialogue with `npc_id` for a screenshot, or fail with the NPCs that do exist.
fn open_shot_dialogue(session: &mut GameSession, npc_id: &str) -> Result<(), String> {
    if session.open_npc_dialogue(npc_id, None) {
        return Ok(());
    }
    let known: Vec<&str> = session.npcs.iter().filter(|n| n.alive).map(|n| n.id.as_str()).collect();
    Err(format!(
        "--talk-npc: no NPC '{npc_id}' in level '{}' (NPCs: {})",
        session.world.meta.name,
        if known.is_empty() { "none".to_string() } else { known.join(", ") }
    ))
}

fn cmd_map(args: &[String]) -> Result<(), String> {
    let (world, _) = load_world_from_flags(args)?;
    let mut out_path = PathBuf::from("out/map.png");
    let mut px = 768u32;
    let mut depth = 10u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                px = args[i + 1].parse().map_err(|_| "bad --size integer")?;
                i += 1;
            }
            "--depth" if i + 1 < args.len() => {
                depth = args[i + 1].parse().map_err(|_| "bad --depth integer")?;
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
    }
    let png = render_unfolded_map_png(&world, world.meta.spawn.cell, depth, px)?;
    fs::write(&out_path, png).map_err(|e| format!("write error: {e}"))?;
    println!("Wrote unfolded topology map for '{}' ({} cells) -> {}", world.meta.name, world.len(), out_path.display());
    Ok(())
}

fn cmd_agree(args: &[String]) -> Result<(), String> {
    let mut fixture_arg: Option<AgreeFixture> = None;
    let mut shading = ShadingModel::Stylised;
    let mut with_meshes = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture" => {
                let val = args.get(i + 1).ok_or("missing value for --fixture")?;
                fixture_arg = Some(if val == "all" {
                    AgreeFixture::All
                } else {
                    let id = FixtureId::from_name(val)
                        .ok_or_else(|| format!("unknown fixture '{val}' (expected {}|all)", fixture_names_pipe()))?;
                    AgreeFixture::One(id)
                });
                i += 1;
            }
            "--shading" => {
                let val = args.get(i + 1).ok_or("missing value for --shading")?;
                shading = ShadingModel::from_name(val)
                    .ok_or_else(|| format!("unknown --shading '{val}' (expected stylised|physical)"))?;
                i += 1;
            }
            "--meshes" => with_meshes = true,
            _ => {}
        }
        i += 1;
    }
    if fixture_arg.is_some() {
        check_fixture_conflicts(args, false)?;
    }
    let backend = flag_value(args, "--backend").map(parse_backend).transpose()?.unwrap_or(BackendPreference::Auto);

    if let Some(sel) = fixture_arg {
        let ctx = create_headless_context(backend)?;
        let ids: Vec<FixtureId> = match sel {
            AgreeFixture::All => ALL_FIXTURES.to_vec(),
            AgreeFixture::One(id) => vec![id],
        };
        let mut failures = Vec::new();
        for id in ids {
            let f = fixtures::fixture(id);
            let cfg = RenderConfig {
                output_size: (320, 180),
                upscale_mode: UpscaleMode::Bilinear,
                shading,
                ..RenderConfig::default()
            };
            let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
            if shading == ShadingModel::Physical {
                renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
            }
            println!("agree: scene {}, shading {}", id.name(), shading.name());
            let parity_range = if shading == ShadingModel::Physical { PHYSICAL_PRIMARY_RANGE } else { PARITY_RANGE };
            let rep = if with_meshes {
                fixtures::upload_fixture(&ctx, &mut renderer, &f);
                let meshes = ParityMeshes {
                    frame: &f.meshes,
                    textures: &f.registry.mesh_textures,
                    large_textures: &f.registry.large_mesh_textures,
                };
                let rep = renderer.check_cpu_gpu_parity_with_meshes(
                    &ctx.device,
                    &ctx.queue,
                    &f.world,
                    f.camera,
                    &meshes,
                    parity_range,
                );
                print_agree_mesh_report(
                    &ctx,
                    &renderer,
                    &f.meshes,
                    f.registry.mesh_textures.len(),
                    f.registry.large_mesh_textures.len(),
                    &rep,
                );
                rep
            } else {
                renderer.upload_cells(&ctx.device, &ctx.queue, &f.gpu_cells);
                let rep = renderer.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &f.world, f.camera);
                print_agree_world_report(&ctx, &rep);
                rep
            };
            if rep.agreement_ratio < 0.995 {
                failures.push(format!(
                    "{}: CPU/GPU parity {:.2}% fell below 99.5% threshold",
                    id.name(),
                    rep.agreement_ratio * 100.0
                ));
            }
        }
        if !failures.is_empty() {
            return Err(failures.join("; "));
        }
        return Ok(());
    }

    let (world, post_profile) = load_world_from_flags(args)?;
    check_world_runnable(&world)?;
    let ctx = create_headless_context(backend)?;
    let assets = AssetRegistry::builtin_starter();
    let session = GameSession::new(world, assets, post_profile);

    let cfg = RenderConfig {
        output_size: (320, 180),
        upscale_mode: UpscaleMode::Bilinear,
        shading,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    if shading == ShadingModel::Physical {
        renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
    }
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);

    println!("agree: scene world, shading {}", shading.name());
    let cam = session.player.camera(&session.world);
    let parity_range = if shading == ShadingModel::Physical { PHYSICAL_PRIMARY_RANGE } else { PARITY_RANGE };
    let rep = if with_meshes {
        let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &session.assets);
        let (frame, _sprites) = session.build_visual_entities();
        let meshes = ParityMeshes {
            frame: &frame,
            textures: &session.assets.mesh_textures,
            large_textures: &session.assets.large_mesh_textures,
        };
        let rep = renderer.check_cpu_gpu_parity_with_meshes(
            &ctx.device,
            &ctx.queue,
            &session.world,
            cam,
            &meshes,
            parity_range,
        );
        print_agree_mesh_report(
            &ctx,
            &renderer,
            &frame,
            session.assets.mesh_textures.len(),
            session.assets.large_mesh_textures.len(),
            &rep,
        );
        rep
    } else {
        let rep = renderer.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &session.world, cam);
        print_agree_world_report(&ctx, &rep);
        rep
    };
    if rep.agreement_ratio < 0.995 {
        return Err(format!("CPU/GPU parity {:.2}% fell below 99.5% threshold", rep.agreement_ratio * 100.0));
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut fixture_id: Option<FixtureId> = None;
    let mut shading = ShadingModel::Stylised;
    let mut show_memory = false;
    let mut show_walk_cost = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture" => {
                let val = args.get(i + 1).ok_or("missing value for --fixture")?;
                fixture_id = Some(
                    FixtureId::from_name(val)
                        .ok_or_else(|| format!("unknown fixture '{val}' (expected {})", fixture_names_pipe()))?,
                );
                i += 1;
            }
            "--shading" => {
                let val = args.get(i + 1).ok_or("missing value for --shading")?;
                shading = ShadingModel::from_name(val)
                    .ok_or_else(|| format!("unknown --shading '{val}' (expected stylised|physical)"))?;
                i += 1;
            }
            "--memory" => show_memory = true,
            "--walk-cost" => show_walk_cost = true,
            _ => {}
        }
        i += 1;
    }
    if fixture_id.is_some() {
        check_fixture_conflicts(args, true)?;
    }

    let mut frames = 24u32;
    let mut size = (1920u32, 1080u32);
    let mut extra_sprites = 0usize;
    let mut placed_decals = 0usize;
    let mut passes_mode = false;
    let mut preset = QualityPreset::Quality;
    let mut quality = RayQuality::High;
    let mut physical_options = PhysicalOptions::default();
    let mut warmup_opt: Option<u32> = None;
    let sprites_here = args.iter().any(|a| a == "--sprites-here");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--passes" => passes_mode = true,
            "--preset" => {
                let val = args.get(i + 1).ok_or("missing value for --preset")?;
                let norm = val.replace('-', "_");
                preset = QualityPreset::from_name(&norm).ok_or_else(|| {
                    format!("unknown --preset '{val}' (expected native|quality|balanced|performance|ultra)")
                })?;
                i += 1;
            }
            "--quality" => {
                let val = args.get(i + 1).ok_or("missing value for --quality")?;
                (quality, physical_options) = parse_quality_tier(val)?;
                i += 1;
            }
            "--warmup" => {
                let val = args.get(i + 1).ok_or("missing value for --warmup")?;
                warmup_opt = Some(val.parse::<u32>().map_err(|_| format!("bad --warmup '{val}'"))?);
                i += 1;
            }
            "--sprites" if i + 1 < args.len() => {
                extra_sprites = args[i + 1].parse::<usize>().map_err(|_| "bad --sprites")?;
                i += 1;
            }
            "--decals" if i + 1 < args.len() => {
                placed_decals = args[i + 1].parse::<usize>().map_err(|_| "bad --decals")?;
                i += 1;
            }
            "--frames" if i + 1 < args.len() => {
                frames = args[i + 1].parse::<u32>().map_err(|_| "bad --frames")?.max(1);
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                if let Some((a, b)) = args[i + 1].split_once('x') {
                    size = (a.parse().unwrap_or(1920), b.parse().unwrap_or(1080));
                }
                i += 1;
            }
            "--fixture" | "--shading" => {
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let warmup = warmup_opt.unwrap_or(if passes_mode { 16 } else { 0 });
    let backend = flag_value(args, "--backend").map(parse_backend).transpose()?.unwrap_or(BackendPreference::Auto);

    let (scene_desc, world_loaded) = if let Some(id) = fixture_id {
        (format!("fixture {}", id.name()), None)
    } else {
        let (world, post_profile) = load_world_from_flags(args)?;
        check_world_runnable(&world)?;
        (describe_world_source(args), Some((world, post_profile)))
    };

    let ctx = create_headless_context(backend)?;
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Auto,
        quality_preset: preset,
        rcas_sharpness: 0.45,
        output_size: size,
        debug_view: DebugView::None,
        shading,
        physical: physical_options,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    if shading == ShadingModel::Physical {
        renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
    }

    let mut source = if let Some(id) = fixture_id {
        let f = fixtures::fixture(id);
        fixtures::upload_fixture(&ctx, &mut renderer, &f);
        BenchSource::Fixture(Box::new(f))
    } else {
        let (world, post_profile) = world_loaded.expect("world loaded");
        let assets = AssetRegistry::builtin_starter();
        let mut session = GameSession::new(world, assets, post_profile);
        session.shading = renderer.active_shading();
        renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
        // `--decals N`: N placed decals over every cell's floor, walls and ceiling in turn.
        for k in 0..placed_decals {
            use manifold_core::view::{DecalSurface, PlacedDecal};
            let cell = (k / 6 % session.world.len().max(1)) as u32;
            let surface = match k % 6 {
                0 => DecalSurface::Floor,
                1 => DecalSurface::Ceiling,
                s => DecalSurface::Wall(s as u8 - 2),
            };
            let h = manifold_core::rng::hash2(k as u32, 0xDE);
            let pos = [
                0.2 + 0.6 * (h & 0xFF) as f32 / 255.0,
                0.2 + 0.6 * ((h >> 8) & 0xFF) as f32 / 255.0,
            ];
            session.place_decal(PlacedDecal { cell, surface, pos, size: [0.3, 0.3], ..PlacedDecal::default() }, None);
        }
        renderer.upload_placed_decals(&ctx.device, &ctx.queue, session.placed_decals());
        BenchSource::World(Box::new(session))
    };

    let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-target"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    if passes_mode {
        run_bench_passes(
            &ctx,
            &mut renderer,
            &mut source,
            &scene_desc,
            shading,
            &out_view,
            size,
            preset,
            quality,
            warmup,
            frames,
            extra_sprites,
            sprites_here,
        )?;
    } else {
        for w in 0..warmup {
            encode_bench_step(&ctx, &mut renderer, &mut source, &out_view, extra_sprites, sprites_here, w == 0);
        }
        if warmup > 0 {
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| format!("GPU did not finish the warm-up frames: {e}"))?;
        }
        let t0 = Instant::now();
        for f in 0..frames {
            let reset = warmup == 0 && f == 0;
            encode_bench_step(&ctx, &mut renderer, &mut source, &out_view, extra_sprites, sprites_here, reset);
        }
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU did not finish the benchmark frames: {e}"))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let avg_ms = elapsed_ms / frames as f64;
        let traced = renderer.render_size();
        println!(
            "Benchmark ({}x{}, {} RT + {}, {frames} frames) on {} [{}]:\n  Scene          : {scene_desc}\n  Shading        : {}\n  Preset/quality : {} / {}, traced {}x{}\n  Shader compile : {:.1} ms\n  {}\n  Avg frame time : {:.2} ms ({:.1} FPS)",
            size.0,
            size.1,
            quality_title(quality),
            renderer.active_upscaler().as_str(),
            ctx.report.name,
            ctx.report.backend,
            shading.name(),
            preset_slug(preset),
            quality_slug(quality),
            traced.0,
            traced.1,
            renderer.shader_compile_ms,
            format_compile_split(&renderer),
            avg_ms,
            1000.0 / avg_ms.max(0.001)
        );
    }
    print_bench_memory(&renderer, show_memory);
    if let BenchSource::World(session) = &source {
        if extra_sprites > 0 {
            println!(
                "  Extra sprites  : {extra_sprites} ({})",
                if sprites_here { "all in the camera's cell" } else { "spread over every cell" }
            );
        }
        if placed_decals > 0 {
            println!("  Placed decals  : {} drawn", session.placed_decals().len() - renderer.dropped_placed_decals());
        }
    }
    if show_walk_cost {
        run_bench_walk_cost(&ctx, &mut renderer, &source, extra_sprites, sprites_here)?;
    }
    Ok(())
}

enum AgreeFixture {
    One(FixtureId),
    All,
}

enum BenchSource {
    World(Box<GameSession>),
    Fixture(Box<Fixture>),
}

fn fixture_names_pipe() -> String {
    ALL_FIXTURES.iter().map(|id| id.name()).collect::<Vec<_>>().join("|")
}

fn check_fixture_conflicts(args: &[String], include_bench_flags: bool) -> Result<(), String> {
    const WORLD_SOURCE_FLAGS: [&str; 7] = [
        "--blueprint",
        "--world",
        "--archetype",
        "--template",
        "--seed",
        "--tier",
        "--post",
    ];
    const BENCH_WORLD_FLAGS: [&str; 3] = ["--sprites", "--sprites-here", "--decals"];
    for arg in args {
        if WORLD_SOURCE_FLAGS.iter().any(|&f| arg == f)
            || (include_bench_flags && BENCH_WORLD_FLAGS.iter().any(|&f| arg == f))
        {
            return Err(format!("--fixture renders a built-in scene; it cannot be combined with {arg}"));
        }
    }
    Ok(())
}

fn describe_world_source(args: &[String]) -> String {
    if let Some(bp) = flag_value(args, "--blueprint") {
        return format!("world {bp}");
    }
    if let Some(wf) = flag_value(args, "--world") {
        return format!("world file {wf}");
    }
    let arch = flag_value(args, "--archetype").or_else(|| flag_value(args, "--template")).unwrap_or("euclidean");
    let seed = flag_value(args, "--seed").unwrap_or("42");
    let tier = flag_value(args, "--tier").unwrap_or("1");
    format!("world procedural {arch} seed {seed} tier {tier}")
}

fn format_compile_split(renderer: &Renderer) -> String {
    let ct = renderer.compile_times();
    let phys = match (ct.physical_naga_ms, ct.physical_pipeline_ms) {
        (Some(n), Some(p)) => format!("physical naga {n:.1} + pipelines {p:.1} ms"),
        _ => "physical not prepared".to_string(),
    };
    format!(
        "Compile split  : stylised naga {:.1} + pipelines {:.1} ms; {phys}",
        ct.stylised_naga_ms, ct.stylised_pipeline_ms
    )
}

fn print_bench_memory(renderer: &Renderer, show_list: bool) {
    let mem = renderer.memory_report();
    println!(
        "  GPU memory     : {:.1} MiB in {} resources (Renderer::memory_report)",
        mem.total() as f64 / 1_048_576.0,
        mem.entries.len()
    );
    if show_list {
        for e in mem.largest_first() {
            println!("    {:<36} {:>12} B  {:>6.2} MiB", e.label, e.bytes, e.bytes as f64 / 1_048_576.0);
        }
    }
}

fn run_bench_walk_cost(
    ctx: &manifold_render::GpuContext,
    renderer: &mut Renderer,
    source: &BenchSource,
    extra_sprites: usize,
    sprites_here: bool,
) -> Result<(), String> {
    const WALK_COST_FRAMES: u32 = 8;
    renderer.set_gpu_timing(false);
    let traced = renderer.render_size();
    renderer.config.debug_view = DebugView::WalkCost;
    renderer.config.output_size = traced;
    renderer.config.upscale_mode = UpscaleMode::Bilinear;

    let mut reports = Vec::with_capacity(WALK_COST_FRAMES as usize);
    match source {
        BenchSource::Fixture(f) => {
            for k in 0..WALK_COST_FRAMES {
                let scene = f.scene(k == 0);
                let _ = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                let rep = renderer.read_walk_cost(&ctx.device, &ctx.queue);
                if rep.pixels == 0 {
                    return Err("walk-cost readback returned 0 pixels".to_string());
                }
                reports.push(rep);
            }
        }
        BenchSource::World(session) => {
            let (meshes, mut sprites) = session.build_visual_entities();
            add_bench_sprites(session, &mut sprites, extra_sprites, sprites_here);
            let dyn_lights = session.build_dynamic_lights();
            for k in 0..WALK_COST_FRAMES {
                let scene = FrameScene {
                    world: Some(&session.world),
                    camera: session.player.camera(&session.world),
                    flashlight: session.flashlight_state(),
                    sprites: &sprites,
                    meshes: Some(&meshes),
                    dynamic_lights: &dyn_lights,
                    sky: session.world.meta.sky,
                    fog_color: session.world.meta.fog_color,
                    fog_density: session.world.meta.fog_density,
                    light_color: session.world.meta.light_color,
                    time_secs: session.elapsed_secs,
                    post: session.frame_post(),
                    hud: None,
                    hud_overlay_rgba: None,
                    hud_overlay_revision: None,
                    hud_overlay_dirty: None,
                    reset_history: k == 0,
                    view_player: 0,
                };
                let _ = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                let rep = renderer.read_walk_cost(&ctx.device, &ctx.queue);
                if rep.pixels == 0 {
                    return Err("walk-cost readback returned 0 pixels".to_string());
                }
                reports.push(rep);
            }
            session.recycle_visual_entities(meshes);
        }
    }

    let mean = WalkCostReport::mean_of(&reports);
    println!(
        "  Walk cost      : {}, traced {}x{}, {WALK_COST_FRAMES} frames, iterations per pixel (GPU-independent)",
        mean.shading.name(),
        traced.0,
        traced.1,
    );
    println!(
        "    gbuffer      : {:.3} iterations (mesh states {:.3}), at its bound {:.3} %",
        mean.gbuffer_iterations,
        mean.gbuffer_mesh_iterations,
        mean.gbuffer_exhausted * 100.0,
    );
    println!(
        "    light loop   : {:.3} iterations, at its bound {:.3} %",
        mean.light_iterations,
        mean.light_exhausted * 100.0,
    );
    for j in 0..WALK_COST_JOBS {
        if let Some(name) = walk_cost_job_name(mean.shading, j) {
            let label = format!("job {j} {name}");
            println!(
                "    {label:<23}: {:.3} iterations, cut short {:.3} %",
                mean.job_iterations[j],
                mean.jobs_cut_short[j] * 100.0,
            );
        }
    }
    println!("    {:<23}: {:.3} %", "any job cut short", mean.any_cut_short * 100.0);
    Ok(())
}

fn print_agree_world_report(ctx: &manifold_render::GpuContext, rep: &manifold_render::ParityReport) {
    println!(
        "CPU/GPU Primary Ray Parity on '{}' [{}]: {}/{} pixels matched ({:.2}%), max matched distance delta = {:.5} cells",
        ctx.report.name,
        ctx.report.backend,
        rep.matching_pixels,
        rep.total_pixels,
        rep.agreement_ratio * 100.0,
        rep.max_matched_distance_error
    );
    let m = rep.mismatches;
    if m.total() > 0 {
        println!(
            "  mismatches: surface {} (GPU miss {}), cell {}, distance {}",
            m.surface, m.gpu_miss, m.cell, m.distance
        );
    }
}

fn print_agree_mesh_report(
    ctx: &manifold_render::GpuContext,
    renderer: &Renderer,
    frame: &manifold_assets::MeshGpuFrame,
    mesh_tex_len: usize,
    large_tex_len: usize,
    rep: &manifold_render::ParityReport,
) {
    if renderer.dropped_mesh_instances() > 0 {
        println!(
            "note: {} mesh instance(s) were trimmed to fit device buffers and will disagree with CPU parity",
            renderer.dropped_mesh_instances()
        );
    }
    if large_tex_len > 0 && renderer.large_mesh_texture_size() < manifold_assets::LARGE_MESH_TEX_SIZE {
        println!(
            "note: large mesh texture layers are stored at {}x{} (CPU twin samples {}x{}); cut-out edges may differ",
            renderer.large_mesh_texture_size(),
            renderer.large_mesh_texture_size(),
            manifold_assets::LARGE_MESH_TEX_SIZE,
            manifold_assets::LARGE_MESH_TEX_SIZE
        );
    }
    if renderer.mesh_texture_layers().0 < mesh_tex_len {
        println!(
            "note: mesh texture array uploaded {}/{} layers; cut-outs on dropped layers will differ",
            renderer.mesh_texture_layers().0,
            mesh_tex_len
        );
    }
    println!(
        "CPU/GPU Primary Ray Parity with meshes on '{}' [{}]: {} instances, {} triangles; {}/{} pixels matched ({:.2}%), max matched distance delta = {:.5} cells",
        ctx.report.name,
        ctx.report.backend,
        frame.instances.len(),
        frame.tri_count(),
        rep.matching_pixels,
        rep.total_pixels,
        rep.agreement_ratio * 100.0,
        rep.max_matched_distance_error
    );
    let m = rep.mismatches;
    println!(
        "  mismatches: surface {} (GPU miss {}), cell {}, distance {}, instance {}, triangle {}",
        m.surface, m.gpu_miss, m.cell, m.distance, m.instance, m.triangle
    );
}

/// A `--quality` value: the ray tier and the physical options its name implies. `medium` is
/// `High` without near-field GI rays (physical shading; stylised draws it as `High`).
fn parse_quality_tier(v: &str) -> Result<(RayQuality, PhysicalOptions), String> {
    let mut cfg = RenderConfig::default();
    if cfg.set_quality_name(v) {
        Ok((cfg.quality, cfg.physical))
    } else {
        Err(format!("unknown --quality '{}' (expected off|low|medium|high|ultra)", v.trim().to_ascii_lowercase()))
    }
}

fn quality_title(q: RayQuality) -> &'static str {
    match q {
        RayQuality::Off => "Off",
        RayQuality::Low => "Low",
        RayQuality::High => "High",
        RayQuality::Ultra => "Ultra",
    }
}

fn quality_slug(q: RayQuality) -> &'static str {
    match q {
        RayQuality::Off => "off",
        RayQuality::Low => "low",
        RayQuality::High => "high",
        RayQuality::Ultra => "ultra",
    }
}

fn preset_slug(p: QualityPreset) -> &'static str {
    match p {
        QualityPreset::NativeAA => "native",
        QualityPreset::Quality => "quality",
        QualityPreset::Balanced => "balanced",
        QualityPreset::Performance => "performance",
        QualityPreset::UltraPerformance => "ultra-performance",
    }
}

fn encode_bench_step(
    ctx: &manifold_render::GpuContext,
    renderer: &mut Renderer,
    source: &mut BenchSource,
    out_view: &wgpu::TextureView,
    extra_sprites: usize,
    sprites_here: bool,
    reset_history: bool,
) {
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench-enc") });
    match source {
        BenchSource::Fixture(f) => {
            let scene = f.scene(reset_history);
            renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, out_view, &scene);
        }
        BenchSource::World(session) => {
            let _ = session.step(&PlayerInput { look_yaw_delta: 0.01, ..PlayerInput::default() }, 1.0 / 60.0);
            let (meshes, mut sprites) = session.build_visual_entities();
            add_bench_sprites(session, &mut sprites, extra_sprites, sprites_here);
            let dyn_lights = session.build_dynamic_lights();
            let scene = FrameScene {
                world: Some(&session.world),
                camera: session.player.camera(&session.world),
                flashlight: session.flashlight_state(),
                sprites: &sprites,
                meshes: Some(&meshes),
                dynamic_lights: &dyn_lights,
                sky: session.world.meta.sky,
                fog_color: session.world.meta.fog_color,
                fog_density: session.world.meta.fog_density,
                light_color: session.world.meta.light_color,
                time_secs: session.elapsed_secs,
                post: session.frame_post(),
                hud: Some(&session.hud),
                hud_overlay_rgba: None,
                hud_overlay_revision: None,
                hud_overlay_dirty: None,
                reset_history,
                view_player: 0,
            };
            renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, out_view, &scene);
            session.recycle_visual_entities(meshes);
        }
    }
    ctx.queue.submit([enc.finish()]);
}

#[allow(clippy::too_many_arguments)]
fn run_bench_passes(
    ctx: &manifold_render::GpuContext,
    renderer: &mut Renderer,
    source: &mut BenchSource,
    scene_desc: &str,
    shading: ShadingModel,
    out_view: &wgpu::TextureView,
    size: (u32, u32),
    preset: QualityPreset,
    quality: RayQuality,
    warmup: u32,
    frames: u32,
    extra_sprites: usize,
    sprites_here: bool,
) -> Result<(), String> {
    renderer.set_gpu_timing(true);
    let mut wall_ms = Vec::with_capacity(frames as usize);
    let mut build_ms = Vec::with_capacity(frames as usize);
    let mut encode_ms = Vec::with_capacity(frames as usize);
    let mut pass_samples = Vec::with_capacity(frames as usize);
    let mut last_gpu_frame: Option<u64> = None;

    let measured_end = warmup + frames;
    let max_total = measured_end + 4;
    let target_last_frame = u64::from(measured_end - 1);

    for k in 0..max_total {
        let t0 = Instant::now();
        let (t1, t2) = match source {
            BenchSource::Fixture(f) => {
                let scene = f.scene(k == 0);
                let t1 = Instant::now();
                let mut enc =
                    ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench-enc") });
                renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, out_view, &scene);
                let t2 = Instant::now();
                ctx.queue.submit([enc.finish()]);
                (t1, t2)
            }
            BenchSource::World(session) => {
                let _ = session.step(&PlayerInput { look_yaw_delta: 0.01, ..PlayerInput::default() }, 1.0 / 60.0);
                let (meshes, mut sprites) = session.build_visual_entities();
                add_bench_sprites(session, &mut sprites, extra_sprites, sprites_here);
                let dyn_lights = session.build_dynamic_lights();
                let scene = FrameScene {
                    world: Some(&session.world),
                    camera: session.player.camera(&session.world),
                    flashlight: session.flashlight_state(),
                    sprites: &sprites,
                    meshes: Some(&meshes),
                    dynamic_lights: &dyn_lights,
                    sky: session.world.meta.sky,
                    fog_color: session.world.meta.fog_color,
                    fog_density: session.world.meta.fog_density,
                    light_color: session.world.meta.light_color,
                    time_secs: session.elapsed_secs,
                    post: session.frame_post(),
                    hud: Some(&session.hud),
                    hud_overlay_rgba: None,
                    hud_overlay_revision: None,
                    hud_overlay_dirty: None,
                    reset_history: k == 0,
                    view_player: 0,
                };
                let t1 = Instant::now();
                let mut enc =
                    ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench-enc") });
                renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, out_view, &scene);
                let t2 = Instant::now();
                ctx.queue.submit([enc.finish()]);
                session.recycle_visual_entities(meshes);
                (t1, t2)
            }
        };
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU did not finish benchmark frame {k}: {e}"))?;
        let t3 = Instant::now();

        if k >= warmup && k < measured_end {
            build_ms.push((t1 - t0).as_secs_f64() * 1000.0);
            encode_ms.push((t2 - t1).as_secs_f64() * 1000.0);
            wall_ms.push((t3 - t0).as_secs_f64() * 1000.0);
        }
        if let Some(p) = renderer.gpu_pass_ms()
            && last_gpu_frame != Some(p.frame)
        {
            last_gpu_frame = Some(p.frame);
            if p.frame >= u64::from(warmup) && p.frame < u64::from(measured_end) {
                pass_samples.push(p);
            }
        }
        if k + 1 >= measured_end && last_gpu_frame.is_some_and(|f| f >= target_last_frame) {
            break;
        }
    }

    let traced = renderer.render_size();
    let wall = MsStats::of(&wall_ms);
    let build = MsStats::of(&build_ms);
    let encode = MsStats::of(&encode_ms);
    println!(
        "Benchmark --passes on {} [{}]: output {}x{}, traced {}x{}, quality {}, preset {}, upscaler {}, {} frames after {} warm-up",
        ctx.report.name,
        ctx.report.backend,
        size.0,
        size.1,
        traced.0,
        traced.1,
        quality_slug(quality),
        preset_slug(preset),
        renderer.active_upscaler().as_str(),
        frames,
        warmup
    );
    println!("  Scene          : {scene_desc}");
    println!("  Shading        : {}", shading.name());
    println!("  Shader compile : {:.1} ms", renderer.shader_compile_ms);
    println!("  {}", format_compile_split(renderer));
    println!(
        "  Wall frame     : median {:.2} ms  p90 {:.2} ms  (CPU + GPU, one frame at a time)",
        wall.median, wall.p90
    );
    println!(
        "  CPU build      : median {:.3} ms  p90 {:.3} ms  (simulation step, visual entities, lights)",
        build.median, build.p90
    );
    println!("  CPU encode     : median {:.3} ms  p90 {:.3} ms  (render_frame)", encode.median, encode.p90);
    if !pass_samples.is_empty() {
        let sum = summarize_pass_timings(&pass_samples);
        println!("  GPU passes     : {} of {} frames sampled", sum.frames, frames);
        for (id, st) in &sum.passes {
            println!("    {:<12} : median {:.3} ms  p90 {:.3} ms", id.name(), st.median, st.p90);
        }
        println!("    traced total : median {:.3} ms  p90 {:.3} ms", sum.traced.median, sum.traced.p90);
        println!("    output total : median {:.3} ms  p90 {:.3} ms", sum.output.median, sum.output.p90);
    } else if !renderer.gpu_timing_supported() {
        println!("  GPU passes     : not measured (the adapter has no TIMESTAMP_QUERY)");
    } else {
        println!(
            "  GPU passes     : not measured (no pass reported a timestamp; the wall time above includes all of them)"
        );
    }
    Ok(())
}

/// `bench --sprites N`: add `N` small spark billboards, one per cell in turn (or all in the
/// player's cell with `--sprites-here`), at fixed pseudo-random spots, to load the sprite path.
fn add_bench_sprites(session: &GameSession, sprites: &mut Vec<manifold_core::view::SpriteInst>, n: usize, here: bool) {
    let cells = session.world.len().max(1);
    for k in 0..n {
        let cell = if here { session.player.pose.cell } else { (k % cells) as u32 };
        let h = manifold_core::rng::hash2(k as u32, 0xB3);
        let (x, y) = (0.15 + 0.7 * (h & 0xFF) as f32 / 255.0, 0.15 + 0.7 * ((h >> 8) & 0xFF) as f32 / 255.0);
        let floor = session.world.cell(cell).floor.at(x, y);
        sprites.push(manifold_core::view::SpriteInst {
            cell,
            pos: [x, y, floor + 0.3 + 0.6 * ((h >> 16) & 0xFF) as f32 / 255.0],
            half_width: 0.08,
            height: 0.16,
            kind: manifold_core::view::sprite_kind::VFX_SPARK,
            frame: (k & 3) as u8,
            owner: manifold_core::view::NO_OWNER,
            yaw: 0.0,
            glow: 1.5,
            alpha: 1.0,
            near_skip: 0.05,
            ..manifold_core::view::SpriteInst::default()
        });
    }
}

/// Engine crates a scaffolded game depends on.
const SCAFFOLD_DEPS: [&str; 5] = [
    "manifold-core",
    "manifold-assets",
    "manifold-audio",
    "manifold-gameplay",
    "manifold-app",
];

/// Check `slug` is usable as a Cargo package name for a new game.
fn validate_package_name(slug: &str) -> Result<(), String> {
    const RESERVED: &[&str] = &[
        // Rust keywords
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "crate",
        "dyn",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "self",
        "Self",
        "static",
        "struct",
        "super",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
        "abstract",
        "become",
        "box",
        "do",
        "final",
        "macro",
        "override",
        "priv",
        "typeof",
        "unsized",
        "virtual",
        "yield",
        "try",
        "gen",
        // Names Cargo or the standard library reserve
        "test",
        "build",
        "deps",
        "examples",
        "incremental",
        "std",
        "core",
        "alloc",
        "proc_macro",
        "proc-macro",
        // Windows device names
        "con",
        "prn",
        "aux",
        "nul",
        "com1",
        "com2",
        "com3",
        "com4",
        "lpt1",
        "lpt2",
        "lpt3",
    ];
    if slug.is_empty() || slug.len() > 64 {
        return Err(format!("game name '{slug}' must be 1-64 characters"));
    }
    if !slug.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return Err(format!("game name '{slug}' must start with a letter"));
    }
    if let Some(bad) = slug.chars().find(|c| !(c.is_ascii_alphanumeric() || *c == '-' || *c == '_')) {
        return Err(format!("game name '{slug}' contains '{bad}'; use letters, digits, '-' and '_' only"));
    }
    if RESERVED.contains(&slug.to_ascii_lowercase().as_str()) {
        return Err(format!("'{slug}' is a reserved name and cannot be a package name"));
    }
    let lower = slug.to_ascii_lowercase().replace('_', "-");
    if lower.starts_with("manifold-") || lower == "euclidean-starter" || lower == "non-euclidean-backrooms" {
        return Err(format!("'{slug}' would clash with an engine or template crate name"));
    }
    Ok(())
}

/// Root of this engine checkout (the workspace that holds `crates/` and `games/`).
fn engine_root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::canonicalize(&root).map(strip_verbatim).unwrap_or(root)
}

/// Remove the Windows `\\?\` prefix that `canonicalize` adds, so paths stay readable and
/// usable in a Cargo manifest.
fn strip_verbatim(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => p,
    }
}

/// Absolute form of `p` (relative to the working directory) without touching the filesystem
/// beyond resolving what already exists.
fn absolute(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    // Canonicalize the deepest existing ancestor and re-append the rest.
    let mut existing = abs.clone();
    let mut rest = Vec::new();
    while !existing.exists() {
        match (existing.file_name().map(|n| n.to_os_string()), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return abs,
        }
    }
    let mut out = fs::canonicalize(&existing).map(strip_verbatim).unwrap_or(existing);
    for name in rest.into_iter().rev() {
        out.push(name);
    }
    out
}

fn toml_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// `to` as a path relative to the folder `from` (both absolute, without `..`), e.g. `../..` from
/// `<root>/games/<slug>` to `<root>`. `None` when no relative path exists (another drive on
/// Windows).
fn relative_path(from: &Path, to: &Path) -> Option<PathBuf> {
    let from: Vec<_> = from.components().collect();
    let to: Vec<_> = to.components().collect();
    if from.first() != to.first() {
        return None;
    }
    let common = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
    let mut rel = PathBuf::new();
    for _ in common..from.len() {
        rel.push("..");
    }
    for c in &to[common..] {
        rel.push(c.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        rel.push(".");
    }
    Some(rel)
}

/// The `[profile.*]` tables of the engine's root `Cargo.toml`, copied into standalone games so
/// they build with the same settings and, inside this checkout, reuse the engine crates already
/// built in the shared `target/`. A unit test keeps this equal to the root file.
const ENGINE_PROFILES: &str = "[profile.dev]
opt-level = 1
debug = \"line-tables-only\"

[profile.dev.package.\"*\"]
opt-level = 2
debug = false

[profile.release]
codegen-units = 16
incremental = true
";

/// `Cargo.toml` for a scaffolded game. `engine` is `None` for a member of this workspace
/// (`--member`), or the engine root for a standalone crate with its own `[workspace]`: a path
/// relative to the game's folder (`../..` for `games/<slug>`) or an absolute one.
fn scaffold_manifest(slug: &str, engine: Option<&Path>) -> String {
    let mut s = format!("[package]\nname = \"{slug}\"\nversion = \"0.1.0\"\n");
    match engine {
        None => s.push_str("edition.workspace = true\npublish = false\n"),
        Some(_) => s.push_str(
            "edition = \"2024\"\npublish = false\n\n# A workspace of its own, so this crate builds wherever it lives.\n[workspace]\n",
        ),
    }
    s.push_str("\n[features]\ndefault = []\n# NVIDIA DLSS (needs the DLSS SDK, see the engine README)\ndlss = [\"manifold-app/dlss\"]\n\n[dependencies]\n");
    for dep in SCAFFOLD_DEPS {
        match engine {
            None => s.push_str(&format!("{dep} = {{ workspace = true }}\n")),
            Some(root) => {
                s.push_str(&format!("{dep} = {{ path = \"{}\" }}\n", toml_path(&root.join("crates").join(dep))))
            }
        }
    }
    if engine.is_some() {
        s.push_str(
            "\n# Same profiles as the engine workspace, so the game runs at full speed in dev builds\n# and reuses engine crates built with the same settings.\n",
        );
        s.push_str(ENGINE_PROFILES);
    }
    s
}

/// Where a standalone game's `main.rs` finds the engine's `assets/` folder when no other assets
/// folder is found.
#[derive(Clone, Copy)]
enum EngineAssets<'a> {
    /// Relative to the game's folder (`CARGO_MANIFEST_DIR`): a game inside this checkout, which
    /// then still finds the assets when its binary runs from elsewhere.
    FromManifestDir(&'a Path),
    /// An absolute path: a game outside this checkout.
    Absolute(&'a Path),
}

/// `src/main.rs` for a scaffolded game. `engine_assets` is `None` for a member of this
/// workspace, or the fallback assets folder baked in for a standalone crate (the engine's own
/// `assets/`).
fn scaffold_main_rs(slug: &str, non_euclidean: bool, engine_assets: Option<EngineAssets>) -> String {
    let (music, amb) = if non_euclidean {
        ("track_liminal_tape_drone", "ambient_fluorescent_hum")
    } else {
        ("track_aether_ambient_synth", "ambient_wind_courtyard")
    };
    let run_doc = if engine_assets.is_some() {
        format!(
            "//! Run it:            cargo run                  (inside this folder)\n//! Headless check:    cargo run -- --headless-shot out/{slug}.png"
        )
    } else {
        format!(
            "//! Run it:            cargo run -p {slug}            (or `cargo run` inside this folder)\n//! Headless check:    cargo run -p {slug} -- --headless-shot out/{slug}.png"
        )
    };
    let assets_value = match engine_assets {
        Some(EngineAssets::FromManifestDir(p)) => {
            Some(format!("concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/{}\")", toml_path(p)))
        }
        Some(EngineAssets::Absolute(p)) => Some(format!("\"{}\"", toml_path(p))),
        None => None,
    };
    let (fallback_const, fallback) = match assets_value {
        Some(value) => (
            format!(
                "\n/// The engine's assets folder, used when no other assets folder is found.\nconst ENGINE_ASSETS: &str = {value};\n"
            ),
            "\n    // Built outside the engine workspace: fall back to the engine's assets folder.\n    if opts.assets_dir.is_none() && std::path::Path::new(ENGINE_ASSETS).is_dir() {\n        opts.assets_dir = Some(ENGINE_ASSETS.into());\n    }\n".to_string(),
        ),
        None => (String::new(), "\n".to_string()),
    };
    format!(
        r#"//! {slug}: a Manifold Engine game.
//!
{run_doc}

#![forbid(unsafe_code)]

use manifold_app::{{AppOptions, run_game}};
use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_gameplay::{{LevelDescriptor, LevelManager, LevelSource, ManagedGame}};
{fallback_const}
fn main() {{
    let mut opts = AppOptions::from_env_args();
    opts.assets_dir = opts.resolved_assets_dir();{fallback}
    let bp_src = include_str!("../levels/main_level.toml");
    let bp = LevelBlueprint::from_toml_str(bp_src).expect("valid level blueprint");
    let assets = match &opts.assets_dir {{
        Some(dir) => AssetRegistry::load_from_dir(dir),
        None => AssetRegistry::builtin_starter(),
    }};

    let desc = LevelDescriptor {{
        id: "main_level".into(),
        title: bp.name.clone(),
        description: "Primary scaffolded level".into(),
        geometry_mode: bp.geometry_mode,
        music_track: Some("{music}".into()),
        ambience_track: Some("{amb}".into()),
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(bp)),
    }};
    let manager = LevelManager::from_descriptors("{slug}", assets, vec![desc], Some("main_level"), true)
        .expect("initialize LevelManager");
    if let Err(e) = run_game(ManagedGame::new(manager), opts) {{
        eprintln!("Error: {{e}}");
        std::process::exit(1);
    }}
}}
"#
    )
}

/// Files a standalone game inside this checkout needs besides its sources:
/// `.cargo/config.toml`, which points cargo at the engine's `target/` (cargo reads it when it
/// runs inside the game's folder), and a copy of the engine's `Cargo.lock`, so the game builds
/// with the engine's pinned versions (offline too) and reuses the engine crates already built.
/// Without a `Cargo.lock` in `root` only the config is written.
fn write_in_root_files(root: &Path, target_dir: &Path) -> Result<(), String> {
    let engine_target = relative_path(target_dir, root).unwrap_or_else(|| root.to_path_buf()).join("target");
    let config_dir = target_dir.join(".cargo");
    fs::create_dir_all(&config_dir).map_err(|e| format!("failed creating '{}': {e}", config_dir.display()))?;
    fs::write(
        config_dir.join("config.toml"),
        format!(
            "# Build into the engine checkout's target folder, so engine crates built there are reused.\n[build]\ntarget-dir = \"{}\"\n",
            toml_path(&engine_target)
        ),
    )
    .map_err(|e| format!("failed writing .cargo/config.toml: {e}"))?;
    let lock = root.join("Cargo.lock");
    if lock.is_file() {
        fs::copy(&lock, target_dir.join("Cargo.lock"))
            .map_err(|e| format!("failed copying '{}': {e}", lock.display()))?;
    }
    Ok(())
}

fn cmd_new(args: &[String]) -> Result<(), String> {
    cmd_new_in(&engine_root(), args)
}

/// `manifold new` against the engine checkout at `root`.
fn cmd_new_in(root: &Path, args: &[String]) -> Result<(), String> {
    let usage =
        "usage: manifold new <game-slug> [--mode euclidean|non_euclidean] [--dir <folder>] [--member] [--force]";
    let slug = args.first().filter(|s| !s.starts_with("--")).ok_or(usage)?.clone();
    validate_package_name(&slug)?;
    let mut mode = "euclidean".to_string();
    let mut dir_arg: Option<PathBuf> = None;
    let mut force = false;
    let mut member_flag = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].to_ascii_lowercase();
                i += 1;
            }
            "--dir" if i + 1 < args.len() => {
                dir_arg = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--force" => force = true,
            "--member" => member_flag = true,
            other => return Err(format!("unexpected argument '{other}'. {usage}")),
        }
        i += 1;
    }
    let non_euclidean = match mode.as_str() {
        "euclidean" => false,
        "non_euclidean" | "non-euclidean" | "noneuclidean" | "backrooms" => true,
        other => {
            return Err(format!("unknown --mode '{other}' (expected euclidean or non_euclidean)"));
        }
    };

    let games_dir = root.join("games");
    let target_dir = match &dir_arg {
        Some(d) => absolute(d),
        None => games_dir.join(&slug),
    };
    if root.starts_with(&target_dir) {
        return Err(format!("refusing to scaffold into '{}': it contains the engine itself", target_dir.display()));
    }
    let is_member = member_flag;
    if is_member && target_dir.parent() != Some(games_dir.as_path()) {
        return Err(format!(
            "--member scaffolds a member of the engine workspace, which must be a folder directly under '{}'; '{}' is not (drop --member for a game with its own workspace)",
            games_dir.display(),
            target_dir.display()
        ));
    }
    let in_root = target_dir.starts_with(root);
    // Inside this checkout a standalone game points at the engine by relative path, so the
    // checkout can move; elsewhere (or with no relative path) by absolute path.
    let engine_path = if in_root {
        relative_path(&target_dir, root).unwrap_or_else(|| root.to_path_buf())
    } else {
        root.to_path_buf()
    };
    if let Ok(mut entries) = fs::read_dir(&target_dir)
        && entries.next().is_some()
        && !force
    {
        return Err(format!(
            "'{}' already exists and is not empty; pick another --dir or pass --force to overwrite the scaffold files",
            target_dir.display()
        ));
    }

    fs::create_dir_all(target_dir.join("src"))
        .map_err(|e| format!("failed creating '{}': {e}", target_dir.display()))?;
    fs::create_dir_all(target_dir.join("levels")).map_err(|e| format!("failed creating levels dir: {e}"))?;

    let bp = if non_euclidean { starter_non_euclidean_blueprint() } else { starter_euclidean_blueprint() };
    fs::write(target_dir.join("levels/main_level.toml"), bp.to_toml_string()?)
        .map_err(|e| format!("failed writing blueprint: {e}"))?;

    let engine = (!is_member).then_some(engine_path.as_path());
    fs::write(target_dir.join("Cargo.toml"), scaffold_manifest(&slug, engine))
        .map_err(|e| format!("failed writing Cargo.toml: {e}"))?;
    let engine_assets_path = engine_path.join("assets");
    let engine_assets = match (is_member, in_root) {
        (true, _) => None,
        (false, true) => Some(EngineAssets::FromManifestDir(&engine_assets_path)),
        (false, false) => Some(EngineAssets::Absolute(&engine_assets_path)),
    };
    fs::write(target_dir.join("src/main.rs"), scaffold_main_rs(&slug, non_euclidean, engine_assets))
        .map_err(|e| format!("failed writing src/main.rs: {e}"))?;
    if !is_member {
        if in_root {
            write_in_root_files(root, &target_dir)?;
        } else {
            fs::write(target_dir.join(".gitignore"), "/target\n")
                .map_err(|e| format!("failed writing .gitignore: {e}"))?;
        }
    }

    println!(
        "Scaffolded new Manifold game '{slug}' ({}) at '{}'",
        if non_euclidean { "non_euclidean" } else { "euclidean" },
        target_dir.display()
    );
    if is_member {
        let rel = relative_path(root, &target_dir).unwrap_or_else(|| target_dir.clone());
        println!(
            "Workspace member: add \"{}\" to `members` in '{}' by hand (building it then adds it to the engine's Cargo.lock). Next (from '{}'):",
            toml_path(&rel),
            root.join("Cargo.toml").display(),
            root.display()
        );
        println!("  cargo run -p {slug} -- --headless-shot out/{slug}.png   # check it renders");
        println!("  cargo run -p {slug}                                     # play it");
    } else if in_root {
        let rel = relative_path(root, &target_dir).unwrap_or_else(|| target_dir.clone());
        println!(
            "Standalone workspace (own Cargo.lock, engine at '{}', builds into the engine's target/). Next (from '{}'):",
            toml_path(&engine_path),
            root.display()
        );
        println!("  cd {}", toml_path(&rel));
        println!("  cargo run -- --headless-shot out/{slug}.png   # check it renders");
        println!("  cargo run                                     # play it");
    } else {
        println!("Standalone crate (own [workspace], engine at '{}'). Next:", root.display());
        println!("  cd \"{}\"", target_dir.display());
        println!("  cargo run -- --headless-shot out/{slug}.png   # check it renders");
        println!("  cargo run                                     # play it");
    }
    Ok(())
}

/// Playtest script schema, printed by `manifold playtest --schema`.
///
/// Unknown keys anywhere in a script are an error, so a misspelled step or assertion fails
/// loudly instead of being skipped.
const PLAYTEST_SCHEMA: &str = r#"PLAYTEST SCRIPT SCHEMA (`manifold playtest --script <file.toml>`)

A playtest loads one level (a blueprint, or a world file saved by game code) into a
GameSession (the engine's built-in gameplay; a game crate's own Rust logic is not run), plays
the steps in order, then checks the [expect] assertions. It prints a JSON report on stdout and
exits 1 if any assertion fails. Unknown keys are errors.

Top level:
  name      = "..."            required, report title
  blueprint = "path.toml"      the level blueprint; .toml/.ron/.json, found relative to the
                               working directory, the script's folder, or up to 3 folders above it
  world     = "path.ron"       instead of blueprint: a world file (.ron/.json) written with
                               World::to_ron_string / to_json_string, found the same way and
                               played with the clean post profile; set exactly one of the two
  dt        = 0.0166667        optional seconds per frame (default 1/60, clamped 1/240..0.05)

[[steps]]                      zero or more, run in order; every key optional
  label        = "..."         name used in failure messages
  frames       = 1             frames to simulate for this step (minimum 1)
  move_forward = 0.0           -1..1 held for every frame of the step
  move_right   = 0.0           -1..1 held for every frame
  look_yaw_deg = 0.0           total turn over the step, spread evenly across its frames
  look_pitch_deg = 0.0         total pitch change over the step
  sprint = false               held for every frame
  crouch = false               held for every frame
  jump = false                 pressed on the first frame of the step only
  fire = false                 pressed on the first frame only
  fire_held = false            fire held for every frame (full-automatic weapons keep firing)
  reload = false               reload pressed on the first frame only
  throw_prop = false           pressed on the first frame only
  interact = false             pressed on the first frame only
  toggle_flashlight = false    pressed on the first frame only
  drop_marker = false          pressed on the first frame only
  teleport_to_actor = "id"     before the step: stand on this actor (failure if missing)
  teleport_to_npc = "id"       before the step: stand on this living NPC (failure if missing)
  teleport_to_field = "id"     before the step: stand in this force field (failure if missing)
  select_dialogue_choice = 0   before the step: pick choice N of the open dialogue
  give_weapon = "smg"          before the step: give and equip a built-in weapon (plasma, smg,
                               burst_rifle, shotgun, rocket_launcher; failure if unknown)
  equip_weapon = "plasma"      before the step: equip a carried weapon (failure if not carried)
  capture_shot = "name.png"    after the step: render a GPU screenshot into --out-dir
                               (needs a GPU; default --out-dir out/playtest)

[expect]                       optional; every key optional
  min_peak_jump_z = 0.25       highest player z reached is at least this (cells)
  min_npcs = 1                 at least this many NPCs in the level
  talked_npcs = ["id"]         each NPC was talked to
  completed_quests = ["id"]    each quest is completed
  items = ["id"]               each item is in the inventory
  doors_open = ["id"]          each door is open at the end
  destroyed_actors = ["id"]    each actor is destroyed at the end
  events = ["Tag"]             each event was emitted; "Tag" matches "Tag" or "Tag:<detail>",
                               e.g. "PlayerJumped", "DoorOpened:medbay_bulkhead",
                               "NpcTalked:npc_dr_vance", "QuestCompleted:<id>",
                               "WeaponFired:smg", "NpcDamaged:<npc id>",
                               "Explosion:player" (the owner; plain "Explosion" matches any)
  jump_pad_triggered = true    a jump pad launched (or did not, if false)
  water_entered = true         the player entered water (or did not, if false)
  min_constraints = 1          at least this many physics constraints exist
  player_alive = true          health > 0 and not Game Over (or the opposite, if false)
  weapon = "plasma"            the equipped weapon's id at the end
  ammo = 24                    rounds in the equipped weapon's magazine at the end
  reserve_ammo = 0             rounds in the equipped weapon's reserve at the end
"#;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaytestScript {
    name: String,
    /// Level blueprint; exactly one of `blueprint` and `world` is set.
    #[serde(default)]
    blueprint: Option<String>,
    /// World file written by game code (`.ron` / `.json`, see `World::to_ron_string`).
    #[serde(default)]
    world: Option<String>,
    #[serde(default = "default_playtest_dt")]
    dt: f32,
    #[serde(default)]
    steps: Vec<PlaytestStep>,
    #[serde(default)]
    expect: PlaytestExpectations,
}

fn default_playtest_dt() -> f32 {
    1.0 / 60.0
}

fn default_step_frames() -> u32 {
    1
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaytestStep {
    #[serde(default)]
    label: String,
    #[serde(default = "default_step_frames")]
    frames: u32,
    #[serde(default)]
    move_forward: f32,
    #[serde(default)]
    move_right: f32,
    #[serde(default)]
    look_yaw_deg: f32,
    #[serde(default)]
    look_pitch_deg: f32,
    #[serde(default)]
    sprint: bool,
    #[serde(default)]
    crouch: bool,
    #[serde(default)]
    jump: bool,
    #[serde(default)]
    fire: bool,
    #[serde(default)]
    fire_held: bool,
    #[serde(default)]
    reload: bool,
    #[serde(default)]
    throw_prop: bool,
    #[serde(default)]
    interact: bool,
    #[serde(default)]
    toggle_flashlight: bool,
    #[serde(default)]
    drop_marker: bool,
    #[serde(default)]
    teleport_to_actor: Option<String>,
    #[serde(default)]
    teleport_to_npc: Option<String>,
    #[serde(default)]
    teleport_to_field: Option<String>,
    #[serde(default)]
    select_dialogue_choice: Option<usize>,
    #[serde(default)]
    give_weapon: Option<String>,
    #[serde(default)]
    equip_weapon: Option<String>,
    #[serde(default)]
    capture_shot: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaytestExpectations {
    #[serde(default)]
    min_peak_jump_z: Option<f32>,
    #[serde(default)]
    min_npcs: Option<usize>,
    #[serde(default)]
    talked_npcs: Vec<String>,
    #[serde(default)]
    completed_quests: Vec<String>,
    #[serde(default)]
    items: Vec<String>,
    #[serde(default)]
    doors_open: Vec<String>,
    #[serde(default)]
    destroyed_actors: Vec<String>,
    #[serde(default)]
    events: Vec<String>,
    #[serde(default)]
    jump_pad_triggered: Option<bool>,
    #[serde(default)]
    water_entered: Option<bool>,
    #[serde(default)]
    min_constraints: Option<usize>,
    #[serde(default)]
    player_alive: Option<bool>,
    #[serde(default)]
    weapon: Option<String>,
    #[serde(default)]
    ammo: Option<u32>,
    #[serde(default)]
    reserve_ammo: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
struct PlaytestReport {
    name: String,
    passed: bool,
    total_frames: u32,
    peak_jump_z: f32,
    final_cell: u32,
    final_health: f32,
    final_weapon: String,
    final_ammo: u32,
    final_reserve_ammo: u32,
    npcs_count: usize,
    constraints_count: usize,
    jump_pad_triggered: bool,
    water_entered: bool,
    talked_npcs: Vec<String>,
    completed_quests: Vec<String>,
    collected_items: Vec<String>,
    open_doors: Vec<String>,
    destroyed_actors: Vec<String>,
    recorded_events: Vec<String>,
    captured_shots: Vec<String>,
    failures: Vec<String>,
}

fn format_game_event_tag(ev: &GameEvent) -> String {
    match ev {
        GameEvent::ActorInteracted { actor_id, .. } => format!("ActorInteracted:{actor_id}"),
        GameEvent::ActorDestroyed { actor_id } => format!("ActorDestroyed:{actor_id}"),
        GameEvent::TriggerEntered { event_tag, .. } => format!("TriggerEntered:{event_tag}"),
        GameEvent::DoorOpened { door_id } => format!("DoorOpened:{door_id}"),
        GameEvent::PlayerJumped => "PlayerJumped".into(),
        GameEvent::PlayerFired => "PlayerFired".into(),
        GameEvent::Explosion { owner_id, .. } if owner_id.is_empty() => "Explosion".into(),
        GameEvent::Explosion { owner_id, .. } => format!("Explosion:{owner_id}"),
        GameEvent::ExitReached { .. } => "ExitReached".into(),
        GameEvent::PlayerCaught { by_actor_id } => format!("PlayerCaught:{by_actor_id}"),
        GameEvent::LightsChanged { .. } => "LightsChanged".into(),
        GameEvent::PortalMirrored { mirrored } => format!("PortalMirrored:{mirrored}"),
        GameEvent::NpcTalked { npc_id } => format!("NpcTalked:{npc_id}"),
        GameEvent::NpcDialogueChoice { npc_id, choice_label } => {
            format!("NpcDialogueChoice:{npc_id}:{choice_label}")
        }
        GameEvent::QuestStarted { quest_id } => format!("QuestStarted:{quest_id}"),
        GameEvent::QuestCompleted { quest_id } => format!("QuestCompleted:{quest_id}"),
        GameEvent::NpcDefeated { npc_id } => format!("NpcDefeated:{npc_id}"),
        GameEvent::NpcDamaged { npc_id, .. } => format!("NpcDamaged:{npc_id}"),
        GameEvent::WeaponFired { weapon_id, .. } => format!("WeaponFired:{weapon_id}"),
        GameEvent::WeaponDryFired { weapon_id } => format!("WeaponDryFired:{weapon_id}"),
        GameEvent::WeaponReloadStarted { weapon_id } => format!("WeaponReloadStarted:{weapon_id}"),
        GameEvent::WeaponReloadFinished { weapon_id } => {
            format!("WeaponReloadFinished:{weapon_id}")
        }
        GameEvent::WeaponEquipped { weapon_id } => format!("WeaponEquipped:{weapon_id}"),
        GameEvent::JumpPadLaunched { field_id } => format!("JumpPadLaunched:{field_id}"),
        GameEvent::PlayerWaterEntered => "PlayerWaterEntered".into(),
        GameEvent::ConstraintBroken { name } => format!("ConstraintBroken:{name}"),
        GameEvent::NpcFell { npc_id } => format!("NpcFell:{npc_id}"),
        GameEvent::PlayerDown { player } => format!("PlayerDown:{player}"),
    }
}

fn resolve_playtest_blueprint(script_path: &Path, bp_ref: &str) -> Result<PathBuf, String> {
    let direct = PathBuf::from(bp_ref);
    if direct.is_file() {
        return Ok(direct);
    }
    if let Some(parent) = script_path.parent() {
        let rel = parent.join(bp_ref);
        if rel.is_file() {
            return Ok(rel);
        }
        // Walk up to 3 ancestor directories (e.g. `assets/playtests/smoke_test.toml` -> project root)
        let mut cur = parent;
        for _ in 0..3 {
            if let Some(up) = cur.parent() {
                let cand = up.join(bp_ref);
                if cand.is_file() {
                    return Ok(cand);
                }
                cur = up;
            }
        }
    }
    Err(format!("playtest blueprint '{}' not found relative to cwd or '{}'", bp_ref, script_path.display()))
}

fn parse_playtest_script(raw: &str) -> Result<PlaytestScript, String> {
    toml::from_str(raw).map_err(|e| e.to_string())
}

fn cmd_playtest(args: &[String]) -> Result<(), String> {
    let mut script_path: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from("out/playtest");
    let mut backend = BackendPreference::Auto;
    let mut size = (960u32, 540u32);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--script" if i + 1 < args.len() => {
                script_path = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--backend" if i + 1 < args.len() => {
                backend = parse_backend(&args[i + 1])?;
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                size = args[i + 1]
                    .split_once('x')
                    .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                    .filter(|&(w, h): &(u32, u32)| w > 0 && h > 0)
                    .ok_or_else(|| format!("bad --size '{}' (expected WIDTHxHEIGHT)", args[i + 1]))?;
                i += 1;
            }
            "--schema" => {
                print!("{PLAYTEST_SCHEMA}");
                return Ok(());
            }
            other if !other.starts_with("--") && script_path.is_none() => {
                script_path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected playtest argument '{other}'")),
        }
        i += 1;
    }

    let script_path = script_path.ok_or(
        "usage: manifold playtest --script <path.toml> [--out-dir out/playtest] (schema: manifold playtest --schema)",
    )?;
    let report = run_playtest(&script_path, &out_dir, backend, size)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
    if !report.passed {
        return Err(format!("playtest '{}' failed with {} assertion error(s)", report.name, report.failures.len()));
    }
    Ok(())
}

/// Run the playtest script at `script_path` and return its report. Failed assertions are in
/// the report's `failures`; an `Err` means the script or its level could not be run.
fn run_playtest(
    script_path: &Path,
    out_dir: &Path,
    backend: BackendPreference,
    size: (u32, u32),
) -> Result<PlaytestReport, String> {
    let raw_script = fs::read_to_string(script_path)
        .map_err(|e| format!("cannot read playtest script '{}': {e}", script_path.display()))?;
    let script = parse_playtest_script(&raw_script)
        .map_err(|e| format!("invalid playtest script '{}': {e}", script_path.display()))?;

    let (level_path, world, post_profile) = match (&script.blueprint, &script.world) {
        (Some(bp_ref), None) => {
            let bp_path = resolve_playtest_blueprint(script_path, bp_ref)?;
            let bp_raw = fs::read_to_string(&bp_path)
                .map_err(|e| format!("cannot read blueprint '{}': {e}", bp_path.display()))?;
            let ext = bp_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            let bp = if ext == "ron" {
                LevelBlueprint::from_ron_str(&bp_raw)?
            } else if ext == "json" {
                LevelBlueprint::from_json_str(&bp_raw)?
            } else {
                LevelBlueprint::from_toml_str(&bp_raw)?
            };
            let world = bp.compile()?;
            (bp_path, world, bp.post_profile)
        }
        (None, Some(world_ref)) => {
            let world_path = resolve_playtest_blueprint(script_path, world_ref).map_err(|_| {
                format!("playtest world '{}' not found relative to cwd or '{}'", world_ref, script_path.display())
            })?;
            let world = read_world_file(&world_path)?;
            check_world_runnable(&world).map_err(|e| format!("playtest world '{}': {e}", world_path.display()))?;
            (world_path, world, PostProfile::CleanModern)
        }
        (Some(_), Some(_)) => {
            return Err(format!(
                "playtest script '{}' sets both `blueprint` and `world`; use one",
                script_path.display()
            ));
        }
        (None, None) => {
            return Err(format!(
                "playtest script '{}' needs a level: `blueprint = \"...\"` or `world = \"...\"`",
                script_path.display()
            ));
        }
    };

    // Discover assets dir near the level file or cwd
    let assets_dir = level_path
        .parent()
        .and_then(|p| p.parent())
        .filter(|p| p.join("assets.toml").is_file() || p.join("meshes").is_dir())
        .map(Path::to_path_buf)
        .or_else(|| Path::new("assets").is_dir().then(|| PathBuf::from("assets")));
    let assets = match &assets_dir {
        Some(dir) => AssetRegistry::load_from_dir(dir),
        None => AssetRegistry::builtin_starter(),
    };

    let mut session = GameSession::new(world, assets, post_profile);
    let dt = script.dt.clamp(1.0 / 240.0, 0.05);

    let mut gpu_ctx_renderer: Option<(manifold_render::GpuContext, Renderer)> = None;
    let ui = UiController::new();
    let mut total_frames = 0u32;
    let mut peak_jump_z = session.player.phys.z;
    let mut jump_pad_triggered = false;
    let mut water_entered = false;
    let mut recorded_events = Vec::new();
    let mut captured_shots = Vec::new();
    let mut failures = Vec::new();

    for (step_idx, step) in script.steps.iter().enumerate() {
        if let Some(actor_id) = &step.teleport_to_actor {
            if let Some(a) = session.actors.iter().find(|a| &a.id == actor_id) {
                session.player.pose = a.pose;
                session.player.phys.z = session.world.cell(a.pose.cell).floor.at(a.pose.x, a.pose.y);
                session.player.phys.vel = [0.0; 3];
                session.player.phys.grounded = true;
            } else {
                failures.push(format!("step {step_idx} ('{}'): teleport_to_actor '{actor_id}' not found", step.label));
            }
        }

        if let Some(npc_id) = &step.teleport_to_npc {
            if let Some(n) = session.npcs.iter().find(|n| &n.id == npc_id && n.alive) {
                session.player.pose = n.pose;
                session.player.phys.z = session.world.cell(n.pose.cell).floor.at(n.pose.x, n.pose.y);
                session.player.phys.vel = [0.0; 3];
                session.player.phys.grounded = true;
            } else {
                failures.push(format!("step {step_idx} ('{}'): teleport_to_npc '{npc_id}' not found", step.label));
            }
        }
        if let Some(field_id) = &step.teleport_to_field {
            if let Some(ff) = session.physics.fields.iter().find(|f| &f.id == field_id) {
                let cell = ff.cell;
                let pos = ff.pos;
                session.player.pose = manifold_core::world::Pose::new(
                    cell,
                    pos[0].clamp(0.08, 0.92),
                    pos[1].clamp(0.08, 0.92),
                    session.player.pose.yaw,
                );
                session.player.phys.z = session.world.cell(cell).floor.at(pos[0], pos[1]) + 0.02;
                session.player.phys.vel = [0.0; 3];
                session.player.phys.grounded = true;
            } else {
                failures.push(format!("step {step_idx} ('{}'): teleport_to_field '{field_id}' not found", step.label));
            }
        }
        if let Some(choice_idx) = step.select_dialogue_choice {
            let evs = session.select_dialogue_choice(choice_idx);
            for ev in &evs {
                recorded_events.push(format_game_event_tag(ev));
            }
        }
        if let Some(id) = &step.give_weapon {
            match manifold_gameplay::WeaponDef::preset(id) {
                Some(def) => {
                    let idx = session.give_weapon(def);
                    session.equip_weapon(idx);
                }
                None => failures
                    .push(format!("step {step_idx} ('{}'): give_weapon '{id}' is not a built-in weapon", step.label)),
            }
        }
        if let Some(id) = &step.equip_weapon
            && !session.equip_weapon_by_id(id)
        {
            failures.push(format!("step {step_idx} ('{}'): equip_weapon '{id}' is not carried", step.label));
        }

        let frames = step.frames.max(1);
        let yaw_per_frame = step.look_yaw_deg.to_radians() / frames as f32;
        let pitch_per_frame = step.look_pitch_deg.to_radians() / frames as f32;

        for f in 0..frames {
            let input = PlayerInput {
                move_forward: step.move_forward,
                move_right: step.move_right,
                look_yaw_delta: yaw_per_frame,
                look_pitch_delta: pitch_per_frame,
                sprint: step.sprint,
                crouch: step.crouch,
                jump: f == 0 && step.jump,
                fire: f == 0 && step.fire,
                fire_held: step.fire_held || (f == 0 && step.fire),
                reload: f == 0 && step.reload,
                throw_prop: f == 0 && step.throw_prop,
                toggle_flashlight: f == 0 && step.toggle_flashlight,
                interact: f == 0 && step.interact,
                drop_marker: f == 0 && step.drop_marker,
                zoom_delta: 0.0,
                ..PlayerInput::default()
            };
            let out = session.step(&input, dt);
            total_frames += 1;
            peak_jump_z = peak_jump_z.max(session.player.phys.z);
            if session.player.phys.in_water {
                water_entered = true;
            }
            for ev in &out.events {
                if matches!(ev, GameEvent::JumpPadLaunched { .. }) {
                    jump_pad_triggered = true;
                }
                if matches!(ev, GameEvent::PlayerWaterEntered) {
                    water_entered = true;
                }
                recorded_events.push(format_game_event_tag(ev));
            }
            if let Some((ctx, renderer)) = &mut gpu_ctx_renderer {
                for &cid in &out.dirty_cells {
                    let idx = cid as usize;
                    if idx < session.gpu_cells.len() {
                        renderer.update_cells_subrange(&ctx.queue, idx, &session.gpu_cells[idx..idx + 1]);
                    }
                }
            }
        }

        if let Some(shot_name) = &step.capture_shot {
            if gpu_ctx_renderer.is_none() {
                let ctx = create_headless_context(backend)?;
                let cfg = RenderConfig {
                    quality: RayQuality::High,
                    upscale_mode: UpscaleMode::Auto,
                    quality_preset: QualityPreset::Quality,
                    rcas_sharpness: 0.45,
                    output_size: size,
                    max_render_height: 0,
                    debug_view: DebugView::None,
                    ..RenderConfig::default()
                };
                let mut renderer =
                    Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
                renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
                let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &session.assets);
                if session.assets.has_material_overrides() {
                    renderer.upload_material_overrides(&ctx.device, &ctx.queue, &session.assets);
                }
                renderer.upload_vfx_atlases(&ctx.device, &ctx.queue, &session.assets);
                gpu_ctx_renderer = Some((ctx, renderer));
            }
            let (ctx, renderer) = gpu_ctx_renderer.as_mut().unwrap();
            renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
            renderer.sync_placed_decals(&ctx.device, &ctx.queue, session.decals_revision(), session.placed_decals());
            let (meshes, sprites) = session.build_visual_entities();
            let dyn_lights = session.build_dynamic_lights();
            let ui_ctx = session.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
            let ui_rgba = ui.render_rgba(&ui_ctx, size.0, size.1);
            let scene = FrameScene {
                world: Some(&session.world),
                camera: session.player.camera(&session.world),
                flashlight: session.flashlight_state(),
                sprites: &sprites,
                meshes: Some(&meshes),
                dynamic_lights: &dyn_lights,
                sky: session.world.meta.sky,
                fog_color: session.world.meta.fog_color,
                fog_density: session.world.meta.fog_density,
                light_color: session.world.meta.light_color,
                time_secs: session.elapsed_secs,
                post: session.frame_post(),
                hud: Some(&session.hud),
                hud_overlay_rgba: Some(&ui_rgba),
                hud_overlay_revision: None,
                hud_overlay_dirty: None,
                reset_history: true,
                view_player: 0,
            };
            let (rgba, w, h) = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            session.recycle_visual_entities(meshes);
            fs::create_dir_all(out_dir).map_err(|e| format!("failed creating '{}': {e}", out_dir.display()))?;
            let shot_path = out_dir.join(shot_name);
            let img = AtlasImage { width: w, height: h, rgba };
            fs::write(&shot_path, img.encode_png()?)
                .map_err(|e| format!("failed writing '{}': {e}", shot_path.display()))?;
            captured_shots.push(shot_path.display().to_string());
        }
    }

    // Evaluate assertions
    if let Some(min_z) = script.expect.min_peak_jump_z
        && peak_jump_z < min_z
    {
        failures.push(format!("expected peak jump z >= {min_z:.3}, got {peak_jump_z:.3}"));
    }
    if let Some(min_npcs) = script.expect.min_npcs
        && session.npcs.len() < min_npcs
    {
        failures.push(format!("expected at least {min_npcs} NPCs, found {}", session.npcs.len()));
    }
    let talked_npcs: Vec<String> = session.npcs.iter().filter(|n| n.talked_count > 0).map(|n| n.id.clone()).collect();
    for req_npc in &script.expect.talked_npcs {
        if !talked_npcs.contains(req_npc) {
            failures.push(format!("expected player to talk to NPC '{req_npc}'"));
        }
    }
    let completed_quests: Vec<String> = session
        .quests
        .iter()
        .filter(|q| q.status == manifold_gameplay::QuestStatus::Completed)
        .map(|q| q.id.clone())
        .collect();
    for req_q in &script.expect.completed_quests {
        if !completed_quests.contains(req_q) {
            failures.push(format!("expected quest '{req_q}' to be completed"));
        }
    }
    for req_item in &script.expect.items {
        if !session.collected_items.contains(req_item) {
            failures.push(format!("expected collected item '{req_item}'"));
        }
    }
    let open_doors: Vec<String> = session.doors.iter().filter(|d| d.def.open).map(|d| d.def.id.clone()).collect();
    for req_door in &script.expect.doors_open {
        if !open_doors.contains(req_door) {
            failures.push(format!("expected door '{req_door}' to be open"));
        }
    }
    let destroyed_actors: Vec<String> = session.actors.iter().filter(|a| !a.alive).map(|a| a.id.clone()).collect();
    for req_dead in &script.expect.destroyed_actors {
        if !destroyed_actors.contains(req_dead) {
            failures.push(format!("expected actor '{req_dead}' to be destroyed"));
        }
    }
    for req_ev in &script.expect.events {
        if !recorded_events.iter().any(|e| e == req_ev || e.starts_with(&format!("{req_ev}:"))) {
            failures.push(format!("expected event '{req_ev}' was never emitted"));
        }
    }
    if let Some(want_pad) = script.expect.jump_pad_triggered
        && jump_pad_triggered != want_pad
    {
        failures.push(format!("expected jump_pad_triggered={want_pad}, got {jump_pad_triggered}"));
    }
    if let Some(want_water) = script.expect.water_entered
        && water_entered != want_water
    {
        failures.push(format!("expected water_entered={want_water}, got {water_entered}"));
    }
    if let Some(min_con) = script.expect.min_constraints
        && session.physics.constraints.len() < min_con
    {
        failures.push(format!(
            "expected at least {min_con} physics constraints, found {}",
            session.physics.constraints.len()
        ));
    }
    if let Some(want_alive) = script.expect.player_alive {
        let is_alive = session.player.health > 0.0 && session.status != manifold_core::view::GameStatus::GameOver;
        if is_alive != want_alive {
            failures.push(format!(
                "expected player_alive={want_alive}, got {is_alive} (health={:.1}, status={:?})",
                session.player.health, session.status
            ));
        }
    }

    let (final_weapon, final_ammo, final_reserve_ammo) =
        session.player.equipped_weapon().map_or((String::new(), 0, 0), |w| (w.def.id.clone(), w.rounds, w.reserve));
    if let Some(want) = &script.expect.weapon
        && *want != final_weapon
    {
        failures.push(format!("expected weapon '{want}' equipped, got '{final_weapon}'"));
    }
    if let Some(want) = script.expect.ammo
        && want != final_ammo
    {
        failures.push(format!("expected ammo={want}, got {final_ammo}"));
    }
    if let Some(want) = script.expect.reserve_ammo
        && want != final_reserve_ammo
    {
        failures.push(format!("expected reserve_ammo={want}, got {final_reserve_ammo}"));
    }

    let report = PlaytestReport {
        name: script.name,
        passed: failures.is_empty(),
        total_frames,
        peak_jump_z,
        final_cell: session.player.pose.cell,
        final_health: session.player.health,
        final_weapon,
        final_ammo,
        final_reserve_ammo,
        npcs_count: session.npcs.len(),
        constraints_count: session.physics.constraints.len(),
        jump_pad_triggered,
        water_entered,
        talked_npcs,
        completed_quests,
        collected_items: session.collected_items.iter().cloned().collect(),
        open_doors,
        destroyed_actors,
        recorded_events,
        captured_shots,
        failures,
    };
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_playtests_parse_and_misspelled_keys_are_rejected() {
        let dir = engine_root().join("assets/playtests");
        let mut parsed = 0;
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("toml") {
                    let raw = fs::read_to_string(&p).unwrap();
                    parse_playtest_script(&raw).unwrap_or_else(|e| panic!("{} does not parse: {e}", p.display()));
                    parsed += 1;
                }
            }
        }
        assert!(parsed >= 3 || !dir.is_dir(), "found {parsed} playtests in {}", dir.display());

        let base = "name = \"t\"\nblueprint = \"x.toml\"\n";
        assert!(parse_playtest_script(base).is_ok());
        for bad in [
            format!("{base}[expectations]\nitems = [\"a\"]\n"),
            format!("{base}[expect]\ntalked_npc = [\"a\"]\n"),
            format!("{base}[[steps]]\nselect_choice = 1\n"),
            format!("{base}[[steps]]\ncapture_screenshot = \"a.png\"\n"),
            format!("{base}fps = 30\n"),
        ] {
            let err = parse_playtest_script(&bad).expect_err(&bad);
            assert!(err.contains("unknown field"), "{err}");
        }
    }

    #[test]
    fn playtest_weapon_keys_parse_and_are_documented() {
        let raw = "name = \"t\"\nblueprint = \"x.toml\"\n\
            [[steps]]\ngive_weapon = \"smg\"\nfire_held = true\nframes = 30\n\
            [[steps]]\nreload = true\nequip_weapon = \"plasma\"\n\
            [expect]\nweapon = \"plasma\"\nammo = 24\nreserve_ammo = 0\n";
        let s = parse_playtest_script(raw).unwrap();
        assert_eq!(s.steps[0].give_weapon.as_deref(), Some("smg"));
        assert!(s.steps[0].fire_held && s.steps[1].reload);
        assert_eq!(s.steps[1].equip_weapon.as_deref(), Some("plasma"));
        assert_eq!(s.expect.weapon.as_deref(), Some("plasma"));
        assert_eq!((s.expect.ammo, s.expect.reserve_ammo), (Some(24), Some(0)));
        for key in ["fire_held", "reload", "give_weapon", "equip_weapon", "reserve_ammo"] {
            assert!(PLAYTEST_SCHEMA.contains(key), "schema documents {key}");
        }
        let tag = format_game_event_tag(&GameEvent::WeaponReloadFinished { weapon_id: "smg".into() });
        assert_eq!(tag, "WeaponReloadFinished:smg");
    }

    #[test]
    fn playtests_can_switch_weapons_reload_and_check_ammo() {
        let dir = std::env::temp_dir().join(format!("manifold_playtest_weapons_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let level = engine_root().join("assets/levels/euclidean_facility.toml");
        let level = level.display().to_string().replace('\\', "/");
        // Five SMG shots (one every 6 frames), a reload (1.6 s) from the 120-round reserve.
        let steps = "[[steps]]\nlabel = \"spray\"\ngive_weapon = \"smg\"\nfire = true\n\
            fire_held = true\nframes = 30\n\
            [[steps]]\nlabel = \"reload\"\nreload = true\nframes = 120\n";
        let run = |name: &str, extra_steps: &str, expect: &str| {
            let path = dir.join(format!("{name}.toml"));
            let text = format!("name = \"{name}\"\nblueprint = \"{level}\"\n{steps}{extra_steps}[expect]\n{expect}");
            fs::write(&path, text).unwrap();
            run_playtest(&path, &dir.join("shots"), BackendPreference::Auto, (64, 64)).unwrap()
        };

        let ok = run(
            "smg",
            "",
            "weapon = \"smg\"\nammo = 30\nreserve_ammo = 115\n\
             events = [\"WeaponFired:smg\", \"WeaponReloadStarted:smg\", \"WeaponReloadFinished:smg\"]\n",
        );
        assert!(ok.passed, "{:?}", ok.failures);
        assert_eq!((ok.final_weapon.as_str(), ok.final_ammo, ok.final_reserve_ammo), ("smg", 30, 115));
        let shots = ok.recorded_events.iter().filter(|e| *e == "WeaponFired:smg").count();
        assert_eq!(shots, 5);

        let back = run(
            "back_to_plasma",
            "[[steps]]\nequip_weapon = \"plasma\"\n",
            "weapon = \"plasma\"\nammo = 24\nreserve_ammo = 0\n",
        );
        assert!(back.passed, "{:?}", back.failures);
        assert!(back.recorded_events.iter().any(|e| e == "WeaponEquipped:plasma"));

        // Wrong expectations and unknown weapons are reported as failures.
        let bad = run(
            "bad",
            "[[steps]]\ngive_weapon = \"bfg\"\n[[steps]]\nequip_weapon = \"railgun\"\n",
            "weapon = \"plasma\"\nammo = 29\nreserve_ammo = 0\n",
        );
        assert!(!bad.passed);
        for want in [
            "give_weapon 'bfg' is not a built-in weapon",
            "equip_weapon 'railgun' is not carried",
            "expected weapon 'plasma' equipped, got 'smg'",
            "expected ammo=29, got 30",
            "expected reserve_ammo=0, got 115",
        ] {
            assert!(bad.failures.iter().any(|f| f.contains(want)), "missing failure '{want}' in {:?}", bad.failures);
        }
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn package_names_are_validated() {
        for ok in ["my-game", "my_game2", "Backrooms"] {
            validate_package_name(ok).unwrap();
        }
        for bad in [
            "",
            "2fast",
            "my game",
            "../escape",
            "my.game",
            "fn",
            "test",
            "con",
            "manifold-core",
            "euclidean_starter",
        ] {
            assert!(validate_package_name(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn scaffold_manifests_match_where_the_game_lives() {
        let member = scaffold_manifest("my-game", None);
        assert!(member.contains("edition.workspace = true"));
        assert!(member.contains("manifold-app = { workspace = true }"));
        assert!(!member.contains("[workspace]"));
        assert!(!member.contains("path ="));
        assert!(!member.contains("[profile."), "a member uses the workspace's profiles");

        let root = Path::new("C:/engine");
        let standalone = scaffold_manifest("my-game", Some(root));
        assert!(standalone.contains("\n[workspace]\n"));
        assert!(standalone.contains("manifold-app = { path = \"C:/engine/crates/manifold-app\" }"));
        assert!(!standalone.contains('\\'), "paths use forward slashes");
        assert!(standalone.contains("dlss = [\"manifold-app/dlss\"]"));

        let main_member = scaffold_main_rs("my-game", false, None);
        assert!(!main_member.contains("ENGINE_ASSETS"));
        assert!(main_member.contains("resolved_assets_dir"));
        assert!(main_member.contains("cargo run -p my-game"));
        let main_alone = scaffold_main_rs("my-game", true, Some(EngineAssets::Absolute(Path::new("C:/engine/assets"))));
        assert!(main_alone.contains("const ENGINE_ASSETS: &str = \"C:/engine/assets\";"));
        assert!(main_alone.contains("track_liminal_tape_drone"));
        assert!(!main_alone.contains("cargo run -p"), "a standalone game runs with plain `cargo run`");
    }

    /// A fake engine checkout in the temp folder (a `Cargo.toml` and a `Cargo.lock`), so
    /// `manifold new` can be run against it without writing inside the real checkout.
    fn fake_engine_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("manifold_issue47_{}_{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("games")).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = []\nexclude = [\"games\"]\n").unwrap();
        fs::write(
            root.join("Cargo.lock"),
            "# fake lock\nversion = 4\n\n[[package]]\nname = \"bytemuck\"\nversion = \"1.25.0\"\n",
        )
        .unwrap();
        absolute(&root)
    }

    fn new_in(root: &Path, args: &[&str]) -> Result<(), String> {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        cmd_new_in(root, &args)
    }

    #[test]
    fn default_scaffold_is_a_standalone_workspace_with_relative_paths() {
        let root = fake_engine_root("default");
        let lock_before = fs::read(root.join("Cargo.lock")).unwrap();
        new_in(&root, &["t47-game", "--mode", "euclidean"]).unwrap();
        let game = root.join("games/t47-game");

        let manifest = fs::read_to_string(game.join("Cargo.toml")).unwrap();
        assert!(manifest.contains("\n[workspace]\n"), "{manifest}");
        assert!(manifest.contains("manifold-app = { path = \"../../crates/manifold-app\" }"), "{manifest}");
        assert!(manifest.contains("manifold-core = { path = \"../../crates/manifold-core\" }"), "{manifest}");
        assert!(!manifest.contains(&toml_path(&root)), "no absolute engine path: {manifest}");
        assert!(manifest.contains("[profile.dev]\nopt-level = 1\ndebug = \"line-tables-only\""), "{manifest}");
        assert!(manifest.contains(ENGINE_PROFILES), "{manifest}");
        assert!(manifest.parse::<toml::Table>().is_ok(), "valid TOML: {manifest}");

        let config = fs::read_to_string(game.join(".cargo/config.toml")).unwrap();
        assert!(config.contains("target-dir = \"../../target\""), "{config}");
        assert_eq!(fs::read(game.join("Cargo.lock")).unwrap(), lock_before, "engine lock copied");
        assert_eq!(fs::read(root.join("Cargo.lock")).unwrap(), lock_before, "engine lock untouched");
        assert!(!game.join(".gitignore").exists(), "an in-checkout game builds into the engine's target");

        let main_rs = fs::read_to_string(game.join("src/main.rs")).unwrap();
        assert!(main_rs.contains("concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../assets\")"), "{main_rs}");
        assert!(!main_rs.contains("cargo run -p"), "{main_rs}");
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn member_flag_keeps_the_old_manifest() {
        let root = fake_engine_root("member");
        new_in(&root, &["t47-member", "--member"]).unwrap();
        let game = root.join("games/t47-member");
        let manifest = fs::read_to_string(game.join("Cargo.toml")).unwrap();
        assert_eq!(manifest, scaffold_manifest("t47-member", None));
        assert!(!game.join(".cargo").exists());
        assert!(!game.join("Cargo.lock").exists());
        assert!(!game.join(".gitignore").exists());
        let main_rs = fs::read_to_string(game.join("src/main.rs")).unwrap();
        assert!(!main_rs.contains("ENGINE_ASSETS"));
        assert!(main_rs.contains("cargo run -p t47-member"));

        // --member with a folder directly under games/ is fine; anywhere else it is an error.
        let other = root.join("games/other-name");
        new_in(&root, &["t47-m2", "--member", "--dir", &other.to_string_lossy()]).unwrap();
        assert!(other.join("Cargo.toml").is_file());
        for bad in [
            root.join("tools/g"),
            root.join("games/a/b"),
            std::env::temp_dir().join("elsewhere_t47"),
        ] {
            let err = new_in(&root, &["t47-m3", "--member", "--dir", &bad.to_string_lossy()])
                .expect_err("--member outside games/ is an error");
            assert!(err.contains("--member"), "{err}");
            assert!(!bad.join("Cargo.toml").exists(), "nothing written for {}", bad.display());
        }
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn config_toml_points_at_the_engine_target() {
        let root = fake_engine_root("config");
        for (game, want) in [
            ("games/slug", "../../target"),
            ("games/a/b", "../../../target"),
            ("tools/g", "../../target"),
        ] {
            let dir = root.join(game);
            fs::create_dir_all(&dir).unwrap();
            write_in_root_files(&root, &dir).unwrap();
            let config = fs::read_to_string(dir.join(".cargo/config.toml")).unwrap();
            let table: toml::Table = config.parse().unwrap();
            assert_eq!(table["build"]["target-dir"].as_str(), Some(want), "{game}: {config}");
        }
        // A deeper in-checkout folder also gets relative crate paths through `new`.
        let deep = root.join("games/a/deep-game");
        new_in(&root, &["deep-game", "--dir", &deep.to_string_lossy()]).unwrap();
        let manifest = fs::read_to_string(deep.join("Cargo.toml")).unwrap();
        assert!(manifest.contains("path = \"../../../crates/manifold-app\""), "{manifest}");
        let main_rs = fs::read_to_string(deep.join("src/main.rs")).unwrap();
        assert!(main_rs.contains("\"/../../../assets\")"), "{main_rs}");
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn lock_file_is_copied() {
        let root = fake_engine_root("lock");
        let dir = root.join("games/locked");
        fs::create_dir_all(&dir).unwrap();
        write_in_root_files(&root, &dir).unwrap();
        assert_eq!(fs::read(dir.join("Cargo.lock")).unwrap(), fs::read(root.join("Cargo.lock")).unwrap());
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn assets_fallback_uses_the_manifest_dir() {
        let main_rs =
            scaffold_main_rs("my-game", false, Some(EngineAssets::FromManifestDir(Path::new("../../assets"))));
        assert!(
            main_rs.contains("const ENGINE_ASSETS: &str = concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../assets\");"),
            "{main_rs}"
        );
        assert!(main_rs.contains("opts.assets_dir = Some(ENGINE_ASSETS.into());"));
        assert!(main_rs.contains("track_aether_ambient_synth"));
    }

    #[test]
    fn relative_paths_between_folders() {
        let base = absolute(&std::env::temp_dir()).join("rel47");
        assert_eq!(relative_path(&base.join("games/g"), &base), Some(PathBuf::from("../..")));
        assert_eq!(relative_path(&base.join("games/a/b"), &base), Some(PathBuf::from("../../..")));
        assert_eq!(relative_path(&base.join("games/g"), &base.join("target")), Some(PathBuf::from("../../target")));
        assert_eq!(relative_path(&base, &base), Some(PathBuf::from(".")));
        #[cfg(windows)]
        assert_eq!(relative_path(Path::new("C:/a/b"), Path::new("D:/a")), None);
    }

    #[test]
    fn engine_profiles_match_the_root_manifest() {
        let root_manifest = fs::read_to_string(engine_root().join("Cargo.toml")).unwrap();
        let root: toml::Table = root_manifest.parse().unwrap();
        let copied: toml::Table = ENGINE_PROFILES.parse().unwrap();
        assert_eq!(copied.get("profile"), root.get("profile"), "ENGINE_PROFILES is out of date");
        assert_eq!(copied.len(), 1, "only [profile.*] tables");
        // The root workspace leaves game folders out, so building a game never edits its lock.
        let ws = root["workspace"].as_table().unwrap();
        let members: Vec<&str> = ws["members"].as_array().unwrap().iter().filter_map(|m| m.as_str()).collect();
        assert!(!members.iter().any(|m| m.starts_with("games")), "{members:?}");
        assert_eq!(ws["exclude"].as_array().unwrap()[0].as_str(), Some("games"));
    }

    #[test]
    fn every_subcommand_has_usage() {
        for cmd in [
            "info",
            "bake-assets",
            "audio",
            "levels",
            "validate",
            "shot",
            "playtest",
            "map",
            "agree",
            "bench",
            "realism-reference",
            "realism-demo",
            "new",
            "look-hashes",
            "compile-times",
        ] {
            assert!(subcommand_usage(cmd).is_some(), "{cmd}");
        }
        assert!(subcommand_usage("nope").is_none());
        assert!(parse_backend("vk").is_ok());
        assert!(parse_backend("opengl").is_err());
    }

    #[test]
    fn showcase_pose_updates_player_floor_elevation() {
        use manifold_core::builder::WorldBuilder;
        use manifold_core::consts::{EYE, mat};
        use manifold_core::world::{EdgeKind, LevelMeta, Pose};

        let mut b = WorldBuilder::new();
        let low = b.euclidean_room(2, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let high = b.euclidean_room(2, 2, 3.0, 5.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        b.link_ex(low.at(1, 0), 0, high.at(0, 0), 2, EdgeKind::Open, false, 3.0);
        let world = b.finish(LevelMeta {
            spawn: Pose::new(low.at(0, 0), 0.5, 0.5, 0.0),
            showcases: vec![("upper_gallery".into(), Pose::new(high.at(1, 1), 0.5, 0.5, 1.0))],
            ..LevelMeta::default()
        });
        let mut session = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        assert!((session.player.phys.z - 0.0).abs() < 1e-5);

        assert!(apply_showcase_pose(&mut session, "upper"));
        assert_eq!(session.player.pose.cell, high.at(1, 1));
        assert!((session.player.phys.z - 3.0).abs() < 1e-5);
        assert!((session.view_camera(0).pos[2] - (3.0 + EYE)).abs() < 1e-4);
        assert!(!apply_showcase_pose(&mut session, "missing"));
    }
}
