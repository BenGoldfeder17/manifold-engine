//! `manifold` — The Headless LLM Developer & Verification CLI for Manifold Engine.
//!
//! Replaces a heavyweight GUI editor with deterministic command-line inspection, validation,
//! Starter Content baking, ray-traced visual verification, CPU/GPU parity checks, and scaffolding.

#![forbid(unsafe_code)]

mod asset_cmd;

use manifold_assets::{
    AssetRegistry, AtlasImage, bake_starter_content, starter_euclidean_blueprint,
    starter_non_euclidean_blueprint,
};
use manifold_audio::AudioCenter;
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::validate::validate;
use manifold_core::view::PostProfile;
use manifold_core::world::{Pose, World};
use manifold_gameplay::{GameEvent, GameSession, LevelManager, PlayerInput};
use manifold_procgen::{ComposeConfig, LevelArchetype, compose_level};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, enumerate_adapters, render_cpu_preview_png,
    render_unfolded_map_png,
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

    let result = match args[0].as_str() {
        "info" => cmd_info(),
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
  bake-assets Materialize 836+ file Starter Content pack (200 .glb models, 128 PBR .toml/.png, 64 .wav SFX & music, 20 skies, 20 NPC templates, 10 levels)
  audio       Inspect the Audio Center catalog (`audio list`) or render a WAV preview (`audio preview <slug>`)
  levels      Inspect the Level Manager playlist (`levels list`) or validate all campaign levels (`levels validate`)
  validate    Compile & lint topological, Euclidean-embedding, collision, and reachability invariants
  shot        Render a headless GPU ray-traced PNG screenshot (supports --ui-screen, --talk-npc, debug buffers, upscalers & profiles)
  playtest    Execute a deterministic scripted headless LLM playtest (`playtest --script <path.toml>`) with JSON assertions & optional GPU shots
  map         Render a 2D unfolded architectural / overlapping non-Euclidean topology map PNG
  agree       Verify pixel-by-pixel CPU vs GPU primary ray-tracer parity
  bench       Benchmark shader compilation and GPU ray-tracing + upscaling throughput
  new         Scaffold a new standalone game project wired to LevelManager, AudioCenter & Manifold Engine
",
        env!("CARGO_PKG_VERSION")
    );
}

fn cmd_info() -> Result<(), String> {
    let adapters = enumerate_adapters();
    println!("=== Manifold Engine Hardware RHI Discovery ===");
    println!(
        "Host OS / Arch : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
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
    let mut out_path = PathBuf::from("out/audio_preview.wav");
    let mut secs = 2.5f32;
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
            "--secs" if i + 1 < args.len() => {
                secs = args[i + 1].parse::<f32>().unwrap_or(2.5).clamp(0.1, 30.0);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let mut center = if dir.is_dir() {
        AudioCenter::load_from_dir(&dir, 22_050)
    } else {
        AudioCenter::builtin_starter(22_050)
    };

    match sub {
        "list" | "status" => {
            let status = center.inspect();
            println!(
                "=== Manifold Audio Center ({} registered assets, {} loaded PCM clips) ===",
                status.registered_assets, status.loaded_pcm_clips
            );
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
            let entry = center
                .entry(slug)
                .cloned()
                .ok_or_else(|| format!("unknown audio asset '{slug}' in Audio Center"))?;
            match entry.bus {
                manifold_audio::AudioBus::Music => {
                    center.play_music(slug, 0.0);
                }
                manifold_audio::AudioBus::Ambience => {
                    center.set_ambience(slug, 0.0);
                }
                manifold_audio::AudioBus::Ui => {
                    center.play_ui(slug, 1.0);
                }
                _ => {
                    center.play_sfx(slug, 0.0, 0.5, 1.0);
                }
            }
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
            }
            let wav = center.render_offline_wav(secs);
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
            "unknown `manifold audio` action '{other}' (expected `list` or `preview <slug>`)"
        )),
    }
}

fn cmd_levels(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    let mut dir = PathBuf::from("assets");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--dir" && i + 1 < args.len() {
            dir = PathBuf::from(&args[i + 1]);
            i += 1;
        }
        i += 1;
    }

    let mgr = if dir.is_dir() {
        LevelManager::load_from_dir(&dir)?
    } else {
        LevelManager::builtin_starter()
    };

    match sub {
        "list" => {
            println!(
                "=== Manifold Level Manager: '{}' ({} levels) ===",
                mgr.campaign_title,
                mgr.levels().len()
            );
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
                        println!(
                            "  [OK]   {:<26} | cells={:<3} | reachable={:<3} | euclidean={:<5} | exit_steps={}",
                            id,
                            rep.stats.cells,
                            rep.stats.reachable,
                            rep.stats.is_strictly_euclidean,
                            rep.stats.exit_steps
                        );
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
        other => Err(format!(
            "unknown `manifold levels` action '{other}' (expected `list` or `validate`)"
        )),
    }
}

fn load_world_from_flags(args: &[String]) -> Result<(World, PostProfile), String> {
    let mut blueprint_path: Option<PathBuf> = None;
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
                seed = args[i + 1]
                    .parse()
                    .map_err(|_| "invalid --seed integer")?;
                i += 1;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1]
                    .parse()
                    .map_err(|_| "invalid --tier integer")?;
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

    if let Some(path) = blueprint_path {
        let raw =
            fs::read_to_string(&path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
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
    let world = compose_level(&ComposeConfig {
        archetype,
        depth_tier: tier,
        seed,
    });
    Ok((world, post_override.unwrap_or(default_profile)))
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
    let (world, _) = load_world_from_flags(args)?;
    let report = validate(&world);
    let json = serde_json::to_string_pretty(&report).unwrap_or_default();
    println!("{json}");
    if !report.ok() {
        return Err(format!(
            "world '{}' failed validation with {} error(s)",
            world.meta.name,
            report.errors.len()
        ));
    }
    Ok(())
}

fn cmd_shot(args: &[String]) -> Result<(), String> {
    let (world, post_profile) = load_world_from_flags(args)?;
    let mut out_path = PathBuf::from("out/shot.png");
    let mut size = (1280u32, 720u32);
    let mut quality = RayQuality::High;
    let mut upscale = UpscaleMode::Auto;
    let mut preset = QualityPreset::Quality;
    let mut debug_view = DebugView::None;
    let mut backend = BackendPreference::Auto;
    let mut showcase_sel: Option<String> = None;
    let mut warmup_frames = 4u32;
    let mut cpu_only = false;
    let mut show_hud = true;
    let mut ui_screen_arg: Option<String> = None;
    let mut talk_npc_arg: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                let (a, b) = args[i + 1]
                    .split_once('x')
                    .ok_or("expected --size WIDTHxHEIGHT")?;
                size = (
                    a.parse().map_err(|_| "bad width")?,
                    b.parse().map_err(|_| "bad height")?,
                );
                i += 1;
            }
            "--quality" if i + 1 < args.len() => {
                quality = match args[i + 1].to_ascii_lowercase().as_str() {
                    "off" => RayQuality::Off,
                    "low" => RayQuality::Low,
                    "high" => RayQuality::High,
                    "ultra" => RayQuality::Ultra,
                    other => return Err(format!("unknown --quality '{other}'")),
                };
                i += 1;
            }
            "--upscale" if i + 1 < args.len() => {
                upscale = match args[i + 1].to_ascii_lowercase().as_str() {
                    "auto" => UpscaleMode::Auto,
                    "dlss" => UpscaleMode::Dlss,
                    "tsr" | "fsr" | "tsr_rcas" => UpscaleMode::TsrRcas,
                    "metalfx" => UpscaleMode::MetalFx,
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
                backend = match args[i + 1].to_ascii_lowercase().as_str() {
                    "vulkan" | "vk" => BackendPreference::Vulkan,
                    "dx12" | "d3d12" => BackendPreference::Dx12,
                    "metal" | "mtl" => BackendPreference::Metal,
                    _ => BackendPreference::Auto,
                };
                i += 1;
            }
            "--showcase" if i + 1 < args.len() => {
                showcase_sel = Some(args[i + 1].clone());
                i += 1;
            }
            "--frames" if i + 1 < args.len() => {
                warmup_frames = args[i + 1]
                    .parse::<u32>()
                    .map_err(|_| "bad --frames")?
                    .clamp(1, 64);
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
        if let Ok(idx) = sel.parse::<usize>() {
            if let Some((_, p)) = session.world.meta.showcases.get(idx) {
                session.player.pose = *p;
            }
        } else if let Some((_, p)) = session
            .world
            .meta
            .showcases
            .iter()
            .find(|(name, _)| name.to_ascii_lowercase().contains(&sel.to_ascii_lowercase()))
        {
            session.player.pose = *p;
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
    }

    if cpu_only {
        let cam = session.player.camera(&session.world);
        let png = render_cpu_preview_png(&session.world, &cam, size.0, size.1)?;
        fs::write(&out_path, png).map_err(|e| format!("write error: {e}"))?;
        println!("Wrote CPU ray-cast preview -> {}", out_path.display());
        return Ok(());
    }

    let ctx = create_headless_context(backend)?;
    let cfg = RenderConfig {
        quality,
        upscale_mode: upscale,
        quality_preset: preset,
        rcas_sharpness: 0.45,
        output_size: size,
        debug_view,
    };
    let mut renderer = Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    );
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
    if !session.assets.mesh_textures.is_empty() {
        renderer.upload_mesh_textures(&ctx.device, &ctx.queue, &session.assets.mesh_textures);
    }
    if !session.assets.custom_pbr_layers.is_empty() {
        renderer.upload_custom_pbr_materials(
            &ctx.device,
            &ctx.queue,
            &session.assets.custom_pbr_layers,
            &session.assets.custom_pbr_slots,
        );
    }

    let mut ui = UiController::new();
    if let Some(npc_id) = &talk_npc_arg {
        let _ = session.open_npc_dialogue(npc_id, None);
    }
    if let Some(scr) = &ui_screen_arg {
        match scr.to_ascii_lowercase().as_str() {
            "hud" | "ingame" => {
                ui.screen = UiScreen::InGame;
            }
            "dialogue" => {
                ui.screen = UiScreen::InGame;
                if session.active_npc_dialogue.is_none()
                    && let Some(first_id) = session.npcs.first().map(|n| n.id.clone())
                {
                    let _ = session.open_npc_dialogue(&first_id, None);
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
                        objective: npc
                            .quest_objective
                            .clone()
                            .unwrap_or_else(|| "Complete field mission".into()),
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
        let mut ui_ctx =
            session.build_ui_context(level_items.clone(), settings_snap.clone(), active_bgm.clone());
        ui_ctx.fps = 120.0;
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
            post: session.post,
            hud: if show_hud && debug_view == DebugView::None {
                Some(&session.hud)
            } else {
                None
            },
            hud_overlay_rgba: if show_hud && debug_view == DebugView::None {
                Some(&ui_rgba)
            } else {
                None
            },
            reset_history: f == 0,
        };
        let res = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        rgba = res.0;
        w = res.1;
        h = res.2;
    }

    let img = AtlasImage {
        width: w,
        height: h,
        rgba,
    };
    fs::write(&out_path, img.encode_png()?).map_err(|e| format!("write error: {e}"))?;
    println!(
        "Rendered '{}' ({w}x{h}, quality={quality:?}, upscaler={}, shader_compile={:.1}ms) on {} [{}] -> {}",
        session.world.meta.name,
        renderer.active_upscaler().as_str(),
        renderer.shader_compile_ms,
        ctx.report.name,
        ctx.report.backend,
        out_path.display()
    );
    Ok(())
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
    println!(
        "Wrote unfolded topology map for '{}' ({} cells) -> {}",
        world.meta.name,
        world.len(),
        out_path.display()
    );
    Ok(())
}

fn cmd_agree(args: &[String]) -> Result<(), String> {
    let (world, post_profile) = load_world_from_flags(args)?;
    let ctx = create_headless_context(BackendPreference::Auto)?;
    let assets = AssetRegistry::builtin_starter();
    let session = GameSession::new(world, assets, post_profile);

    let cfg = RenderConfig {
        output_size: (320, 180),
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    );
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);

    let cam = session.player.camera(&session.world);
    let rep = renderer.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &session.world, cam);
    println!(
        "CPU/GPU Primary Ray Parity on '{}' [{}]: {}/{} pixels matched ({:.2}%), max matched distance delta = {:.5} cells",
        ctx.report.name,
        ctx.report.backend,
        rep.matching_pixels,
        rep.total_pixels,
        rep.agreement_ratio * 100.0,
        rep.max_matched_distance_error
    );
    if rep.agreement_ratio < 0.995 {
        return Err(format!(
            "CPU/GPU parity {:.2}% fell below 99.5% threshold",
            rep.agreement_ratio * 100.0
        ));
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let (world, post_profile) = load_world_from_flags(args)?;
    let mut frames = 24u32;
    let mut size = (1920u32, 1080u32);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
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
            _ => {}
        }
        i += 1;
    }

    let ctx = create_headless_context(BackendPreference::Auto)?;
    let assets = AssetRegistry::builtin_starter();
    let mut session = GameSession::new(world, assets, post_profile);

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Auto,
        quality_preset: QualityPreset::Quality,
        rcas_sharpness: 0.45,
        output_size: size,
        debug_view: DebugView::None,
    };
    let mut renderer = Renderer::new(
        &ctx.device,
        &ctx.queue,
        &ctx.info,
        wgpu::TextureFormat::Rgba8Unorm,
        cfg,
    );
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);

    let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-target"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let t0 = Instant::now();
    for f in 0..frames {
        let _ = session.step(
            &PlayerInput {
                look_yaw_delta: 0.01,
                ..PlayerInput::default()
            },
            1.0 / 60.0,
        );
        let (meshes, sprites) = session.build_visual_entities();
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
            post: session.post,
            hud: Some(&session.hud),
            hud_overlay_rgba: None,
            reset_history: f == 0,
        };
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-enc"),
            });
        renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, &out_view, &scene);
        ctx.queue.submit([enc.finish()]);
    }
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("bench poll");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / frames as f64;
    println!(
        "Benchmark ({}x{}, High RT + {}, {frames} frames) on {} [{}]:\n  Shader compile : {:.1} ms\n  Avg frame time : {:.2} ms ({:.1} FPS)",
        size.0,
        size.1,
        renderer.active_upscaler().as_str(),
        ctx.report.name,
        ctx.report.backend,
        renderer.shader_compile_ms,
        avg_ms,
        1000.0 / avg_ms.max(0.001)
    );
    Ok(())
}

fn cmd_new(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: manifold new <game-slug> [--mode euclidean|non_euclidean] [--dir <target_dir>]".into());
    }
    let slug = &args[0];
    let mut mode = "euclidean";
    let mut target_dir = PathBuf::from("games").join(slug);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = &args[i + 1];
                i += 1;
            }
            "--dir" if i + 1 < args.len() => {
                target_dir = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    fs::create_dir_all(target_dir.join("src"))
        .map_err(|e| format!("failed creating '{}': {e}", target_dir.display()))?;
    fs::create_dir_all(target_dir.join("levels"))
        .map_err(|e| format!("failed creating levels dir: {e}"))?;

    let bp = if mode.contains("non") || mode.contains("backrooms") {
        starter_non_euclidean_blueprint()
    } else {
        starter_euclidean_blueprint()
    };
    let bp_path = target_dir.join("levels/main_level.toml");
    fs::write(&bp_path, bp.to_toml_string()?)
        .map_err(|e| format!("failed writing blueprint: {e}"))?;

    let cargo_toml = format!(
        r#"[package]
name = "{slug}"
version = "0.1.0"
edition = "2024"

[dependencies]
manifold-core = {{ path = "../../crates/manifold-core" }}
manifold-assets = {{ path = "../../crates/manifold-assets" }}
manifold-audio = {{ path = "../../crates/manifold-audio" }}
manifold-gameplay = {{ path = "../../crates/manifold-gameplay" }}
manifold-app = {{ path = "../../crates/manifold-app" }}
"#
    );
    fs::write(target_dir.join("Cargo.toml"), cargo_toml)
        .map_err(|e| format!("failed writing Cargo.toml: {e}"))?;

    let default_music = if mode.contains("non") || mode.contains("backrooms") {
        "track_liminal_tape_drone"
    } else {
        "track_aether_ambient_synth"
    };
    let default_amb = if mode.contains("non") || mode.contains("backrooms") {
        "ambient_fluorescent_hum"
    } else {
        "ambient_wind_courtyard"
    };

    let main_rs = format!(
        r#"use manifold_app::{{AppOptions, run_game}};
use manifold_assets::AssetRegistry;
use manifold_core::blueprint::LevelBlueprint;
use manifold_gameplay::{{LevelDescriptor, LevelManager, LevelSource, ManagedGame}};
use std::path::Path;

fn main() {{
    let bp_src = include_str!("../levels/main_level.toml");
    let bp = LevelBlueprint::from_toml_str(bp_src).expect("valid level blueprint");
    let assets = if Path::new("assets").is_dir() {{
        AssetRegistry::load_from_dir(Path::new("assets"))
    }} else {{
        AssetRegistry::builtin_starter()
    }};

    let desc = LevelDescriptor {{
        id: "main_level".into(),
        title: bp.name.clone(),
        description: "Primary scaffolded level".into(),
        geometry_mode: bp.geometry_mode,
        music_track: Some("{default_music}".into()),
        ambience_track: Some("{default_amb}".into()),
        next_level: None,
        source: LevelSource::InlineBlueprint(Box::new(bp)),
    }};
    let manager = LevelManager::from_descriptors("{slug}", assets, vec![desc], Some("main_level"), true)
        .expect("initialize LevelManager");
    if let Err(e) = run_game(ManagedGame::new(manager), AppOptions::from_env_args()) {{
        eprintln!("Error: {{e}}");
        std::process::exit(1);
    }}
}}
"#
    );
    fs::write(target_dir.join("src/main.rs"), main_rs)
        .map_err(|e| format!("failed writing src/main.rs: {e}"))?;

    let _ = Pose::new(0, 0.5, 0.5, 0.0);
    println!(
        "Scaffolded new Manifold game '{}' ({mode}) at '{}'",
        slug,
        target_dir.display()
    );
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
struct PlaytestScript {
    name: String,
    blueprint: String,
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
    capture_shot: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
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
}

#[derive(Clone, Debug, Serialize)]
struct PlaytestReport {
    name: String,
    passed: bool,
    total_frames: u32,
    peak_jump_z: f32,
    final_cell: u32,
    final_health: f32,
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
        GameEvent::Explosion { .. } => "Explosion".into(),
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
        GameEvent::JumpPadLaunched { field_id } => format!("JumpPadLaunched:{field_id}"),
        GameEvent::PlayerWaterEntered => "PlayerWaterEntered".into(),
        GameEvent::ConstraintBroken { name } => format!("ConstraintBroken:{name}"),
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
    Err(format!(
        "playtest blueprint '{}' not found relative to cwd or '{}'",
        bp_ref,
        script_path.display()
    ))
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
                backend = match args[i + 1].to_ascii_lowercase().as_str() {
                    "vulkan" | "vk" => BackendPreference::Vulkan,
                    "dx12" | "d3d12" => BackendPreference::Dx12,
                    "metal" | "mtl" => BackendPreference::Metal,
                    _ => BackendPreference::Auto,
                };
                i += 1;
            }
            "--size" if i + 1 < args.len() => {
                if let Some((a, b)) = args[i + 1].split_once('x') {
                    size = (a.parse().unwrap_or(960), b.parse().unwrap_or(540));
                }
                i += 1;
            }
            other if !other.starts_with("--") && script_path.is_none() => {
                script_path = Some(PathBuf::from(other));
            }
            _ => {}
        }
        i += 1;
    }

    let script_path = script_path
        .ok_or("usage: manifold playtest --script <path.toml> [--out-dir out/playtest]")?;
    let raw_script = fs::read_to_string(&script_path)
        .map_err(|e| format!("cannot read playtest script '{}': {e}", script_path.display()))?;
    let script: PlaytestScript = toml::from_str(&raw_script)
        .map_err(|e| format!("invalid playtest TOML '{}': {e}", script_path.display()))?;

    let bp_path = resolve_playtest_blueprint(&script_path, &script.blueprint)?;
    let bp_raw = fs::read_to_string(&bp_path)
        .map_err(|e| format!("cannot read blueprint '{}': {e}", bp_path.display()))?;
    let ext = bp_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bp = if ext == "ron" {
        LevelBlueprint::from_ron_str(&bp_raw)?
    } else if ext == "json" {
        LevelBlueprint::from_json_str(&bp_raw)?
    } else {
        LevelBlueprint::from_toml_str(&bp_raw)?
    };
    let post_profile = bp.post_profile;
    let world = bp.compile()?;

    // Discover assets dir near blueprint or cwd
    let assets_dir = bp_path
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
                session.player.phys.z = session
                    .world
                    .cell(a.pose.cell)
                    .floor
                    .at(a.pose.x, a.pose.y);
                session.player.phys.vel = [0.0; 3];
                session.player.phys.grounded = true;
            } else {
                failures.push(format!(
                    "step {step_idx} ('{}'): teleport_to_actor '{actor_id}' not found",
                    step.label
                ));
            }
        }

        if let Some(npc_id) = &step.teleport_to_npc {
            if let Some(n) = session.npcs.iter().find(|n| &n.id == npc_id && n.alive) {
                session.player.pose = n.pose;
                session.player.phys.z = session
                    .world
                    .cell(n.pose.cell)
                    .floor
                    .at(n.pose.x, n.pose.y);
                session.player.phys.vel = [0.0; 3];
                session.player.phys.grounded = true;
            } else {
                failures.push(format!(
                    "step {step_idx} ('{}'): teleport_to_npc '{npc_id}' not found",
                    step.label
                ));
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
                failures.push(format!(
                    "step {step_idx} ('{}'): teleport_to_field '{field_id}' not found",
                    step.label
                ));
            }
        }
        if let Some(choice_idx) = step.select_dialogue_choice {
            let evs = session.select_dialogue_choice(choice_idx);
            for ev in &evs {
                recorded_events.push(format_game_event_tag(ev));
            }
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
                        renderer.update_cells_subrange(
                            &ctx.queue,
                            idx,
                            &session.gpu_cells[idx..idx + 1],
                        );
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
                    debug_view: DebugView::None,
                };
                let mut renderer = Renderer::new(
                    &ctx.device,
                    &ctx.queue,
                    &ctx.info,
                    wgpu::TextureFormat::Rgba8Unorm,
                    cfg,
                );
                renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
                if !session.assets.mesh_textures.is_empty() {
                    renderer.upload_mesh_textures(
                        &ctx.device,
                        &ctx.queue,
                        &session.assets.mesh_textures,
                    );
                }
                if !session.assets.custom_pbr_layers.is_empty() {
                    renderer.upload_custom_pbr_materials(
                        &ctx.device,
                        &ctx.queue,
                        &session.assets.custom_pbr_layers,
                        &session.assets.custom_pbr_slots,
                    );
                }
                gpu_ctx_renderer = Some((ctx, renderer));
            }
            let (ctx, renderer) = gpu_ctx_renderer.as_mut().unwrap();
            renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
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
                post: session.post,
                hud: Some(&session.hud),
                hud_overlay_rgba: Some(&ui_rgba),
                reset_history: true,
            };
            let (rgba, w, h) = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            fs::create_dir_all(&out_dir)
                .map_err(|e| format!("failed creating '{}': {e}", out_dir.display()))?;
            let shot_path = out_dir.join(shot_name);
            let img = AtlasImage {
                width: w,
                height: h,
                rgba,
            };
            fs::write(&shot_path, img.encode_png()?)
                .map_err(|e| format!("failed writing '{}': {e}", shot_path.display()))?;
            captured_shots.push(shot_path.display().to_string());
        }
    }

    // Evaluate assertions
    if let Some(min_z) = script.expect.min_peak_jump_z
        && peak_jump_z < min_z
    {
        failures.push(format!(
            "expected peak jump z >= {min_z:.3}, got {peak_jump_z:.3}"
        ));
    }
    if let Some(min_npcs) = script.expect.min_npcs
        && session.npcs.len() < min_npcs
    {
        failures.push(format!(
            "expected at least {min_npcs} NPCs, found {}",
            session.npcs.len()
        ));
    }
    let talked_npcs: Vec<String> = session
        .npcs
        .iter()
        .filter(|n| n.talked_count > 0)
        .map(|n| n.id.clone())
        .collect();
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
    let open_doors: Vec<String> = session
        .doors
        .iter()
        .filter(|d| d.def.open)
        .map(|d| d.def.id.clone())
        .collect();
    for req_door in &script.expect.doors_open {
        if !open_doors.contains(req_door) {
            failures.push(format!("expected door '{req_door}' to be open"));
        }
    }
    let destroyed_actors: Vec<String> = session
        .actors
        .iter()
        .filter(|a| !a.alive)
        .map(|a| a.id.clone())
        .collect();
    for req_dead in &script.expect.destroyed_actors {
        if !destroyed_actors.contains(req_dead) {
            failures.push(format!("expected actor '{req_dead}' to be destroyed"));
        }
    }
    for req_ev in &script.expect.events {
        if !recorded_events
            .iter()
            .any(|e| e == req_ev || e.starts_with(&format!("{req_ev}:")))
        {
            failures.push(format!("expected event '{req_ev}' was never emitted"));
        }
    }
    if let Some(want_pad) = script.expect.jump_pad_triggered
        && jump_pad_triggered != want_pad
    {
        failures.push(format!(
            "expected jump_pad_triggered={want_pad}, got {jump_pad_triggered}"
        ));
    }
    if let Some(want_water) = script.expect.water_entered
        && water_entered != want_water
    {
        failures.push(format!(
            "expected water_entered={want_water}, got {water_entered}"
        ));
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
        let is_alive = session.player.health > 0.0
            && session.status != manifold_core::view::GameStatus::GameOver;
        if is_alive != want_alive {
            failures.push(format!(
                "expected player_alive={want_alive}, got {is_alive} (health={:.1}, status={:?})",
                session.player.health, session.status
            ));
        }
    }

    let report = PlaytestReport {
        name: script.name,
        passed: failures.is_empty(),
        total_frames,
        peak_jump_z,
        final_cell: session.player.pose.cell,
        final_health: session.player.health,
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
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_default()
    );
    if !report.passed {
        return Err(format!(
            "playtest '{}' failed with {} assertion error(s)",
            report.name,
            report.failures.len()
        ));
    }
    Ok(())
}
