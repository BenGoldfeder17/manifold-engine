//! `manifold asset` / `manifold make` — Universal 1-Command Asset Studio & TOML Recipe Compiler.

use manifold_assets::{
    AssetRegistry, AtlasImage, BuiltinKind, MaterialRecipe, MeshImportOptions, NpcCreateParams, TextureSize,
    asset_schema_example, build_material_recipe, build_mesh_recipe, build_music_recipe, build_recipes,
    build_sfx_recipe, choose, create_level_asset, create_npc_asset, create_sky_asset, import_audio_file,
    import_image_as_pbr, import_mesh_file_with_report, is_builtin_id, load_rgba_256, mesh_recipe_from_template,
    music_recipe_from_mood, sanitize_slug, sfx_recipe_from_preset, studio_preview_blueprint,
};
use manifold_audio::AudioCenter;
use manifold_core::view::PostProfile;
use manifold_gameplay::{GameSession, PlayerInput};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};
use std::fs;
use std::path::PathBuf;

pub fn cmd_asset(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h" | "help") {
        print_asset_help();
        return Ok(());
    }

    match args[0].as_str() {
        "new" | "create" | "make" => cmd_asset_new(&args[1..]),
        "build" | "compile" => cmd_asset_build(&args[1..]),
        "import" | "add" => cmd_asset_import(&args[1..]),
        "import-material" => cmd_asset_import_material(&args[1..]),
        "preview" | "render" => cmd_asset_preview(&args[1..]),
        "list" | "ls" => cmd_asset_list(&args[1..]),
        "schema" | "example" => {
            let kind = args.get(1).map(String::as_str).unwrap_or("all");
            println!("{}", asset_schema_example(kind));
            Ok(())
        }
        // Shorthand: `manifold make mesh plasma_orb ...` works directly without typing `new`!
        "mesh" | "model" | "material" | "texture" | "pbr" | "sfx" | "audio" | "sound" | "music" | "track" | "npc"
        | "sky" | "environment" | "level" | "world" => cmd_asset_new(args),
        other => Err(format!("unknown `asset` subcommand '{other}'. Run `manifold asset --help`.")),
    }
}

fn print_asset_help() {
    println!(
        "\
MANIFOLD ASSET FORGE (`manifold asset` / `manifold make`)
Make ANY kind of new engine asset in 1 command or via editable TOML recipes!
Unknown names (template, pattern, preset, mood, theme, mode, role, behavior, --override slot)
are errors that list the valid names. Names of built-in Starter Content are refused unless
--force is given (the new asset then replaces the built-in one).

COMMANDS:
  asset new mesh <slug>      [--template prop|npc|vehicle|weapon|tree|crystal|pillar|creature]
                             [--color #hex|name] [--accent #hex|name] [--height 0.9]
                             [--anim none|spin_z|spin_x|spin_y|bob_z|head_look|sway_x] [--force]
  asset new material <slug>  [--pattern hex|brick|marble|wood|metal|neon|organic|checker|weave|stone|circuit|water|tiles]
                             [--color #hex|name] [--color2 #hex|name] [--roughness 0.25] [--metallic 0.6]
                             [--normal-strength 1.8] [--emissive #hex] [--scale 6 (even)] [--seed 42]
                             [--name \"Display Name\"] [--category custom] [--override <builtin_mat_slug>] [--force]
  asset new sfx <slug>       [--preset laser|explosion|jump|chime|footstep|portal|impact|whoosh|voice|ambient|custom]
                             [--freq 440] [--duration 0.45] [--force]
  asset new music <slug>     [--mood synthwave|ambient|zen|dungeon|boss|classical|cyber|ocean]
                             [--bpm 118] [--duration 6.0] [--force]
  asset new npc <slug>       [--name \"Dr. Nova\"] [--title ..] [--faction ..] [--greeting ..]
                             [--role quest_giver|merchant|guard|companion|scholar|villager|patrol|hostile]
                             [--behavior idle|follow|patrol|wander|guard|flee|chase|ranged|critter] [--mesh <slug|auto>]
                             [--color #hex] [--accent #hex] [--force]
  asset new sky <slug>       [--mood sunset|cyberpunk|arctic|zen|volcanic|space|noir|tropical]
                             [--zenith #hex] [--horizon #hex] [--sun-intensity 2.0] [--force]
  asset new level <slug>     [--mode euclidean|non_euclidean|hybrid]
                             [--theme scifi|zen|dungeon|physics|marble|arctic|backrooms] [--force]

  asset import <file>        Import .glb/.gltf, .png/.jpg/.jpeg (auto-generates Normal + ORM!), or .wav/.ogg
                             [--as <slug>] [--override <mat_slot>] [--music]
                             [--height 1.0 | --real-scale (metres -> cells) | --scale <cells per unit>] [--keep-origin] [--texture-size 256|1024|2048|auto]
                             [--no-split] [--no-source] [--roughness 0.45] [--metallic 0.0] [--normal-strength 2.0] [--force]
  asset build [recipe.toml]  Compile custom .toml recipes in assets/recipes/ into .glb, .png, or .wav binaries
  asset preview <slug>       Render an instant headless Ultra RT studio preview PNG of any mesh or PBR material
                             [--kind auto|mesh|material] [--out out/preview.png] [--size 960x540]
                             [--quality off|low|high|ultra]
  asset list [kind]          Browse all built-in + custom meshes, materials, audio, NPCs, skies & levels
  asset schema [kind]        Print copy-pasteable TOML recipe syntax (mesh|material|sfx|music|npc|sky|level)
  asset import-material <slot> --albedo a.png [--normal n.png --normal-convention gl|dx]
                             [--orm orm.png | --ao a.png --roughness-map r.png --metallic-map m.png]
                             [--roughness 0.8] [--metallic 0] [--emissive #hex --emission-mask m.png]
                             [--size auto|256|512|1024|2048] [--scale 1] [--upright]
                             [--world-uv --scale 4 --macro 0.5 --triplanar] [--force]

Every command also takes [--dir <assets_dir>] (default: assets).
TIP: Shorthand `manifold make <kind> <slug> ...` skips `new`!"
    );
}

/// Options that take a value, and flags that do not, accepted by one command.
struct Opts<'a> {
    args: &'a [String],
}

impl<'a> Opts<'a> {
    /// Check that every `--option` in `args` is one of `valued` (followed by a value) or `flags`.
    fn parse(args: &'a [String], valued: &[&str], flags: &[&str]) -> Result<Self, String> {
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            if valued.contains(&a) || a == "--dir" {
                if i + 1 >= args.len() {
                    return Err(format!("option {a} needs a value"));
                }
                i += 2;
            } else if flags.contains(&a) {
                i += 1;
            } else if a.starts_with("--") {
                let mut all: Vec<&str> = valued.to_vec();
                all.push("--dir");
                all.extend_from_slice(flags);
                return Err(format!("unknown option '{a}' (valid: {})", all.join(", ")));
            } else {
                return Err(format!("unexpected argument '{a}'"));
            }
        }
        Ok(Self { args })
    }

    fn str(&self, name: &str) -> Option<&'a str> {
        let mut i = 0;
        while i + 1 < self.args.len() {
            if self.args[i] == name {
                return Some(self.args[i + 1].as_str());
            }
            i += 1;
        }
        None
    }

    fn f32(&self, name: &str) -> Result<Option<f32>, String> {
        match self.str(name) {
            None => Ok(None),
            Some(s) => s
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .map(Some)
                .ok_or_else(|| format!("option {name} expects a number, got '{s}'")),
        }
    }

    fn u32(&self, name: &str) -> Result<Option<u32>, String> {
        match self.str(name) {
            None => Ok(None),
            Some(s) => {
                s.parse::<u32>().map(Some).map_err(|_| format!("option {name} expects a whole number, got '{s}'"))
            }
        }
    }

    fn flag(&self, name: &str) -> bool {
        self.args.iter().any(|a| a == name)
    }

    fn dir(&self) -> PathBuf {
        self.str("--dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("assets"))
    }
}

fn flag_str<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn assets_dir_from(args: &[String]) -> PathBuf {
    flag_str(args, "--dir").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("assets"))
}

fn cmd_asset_new(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "--help" | "-h" | "help")) {
        print_asset_help();
        return Ok(());
    }
    let kind = args
        .first()
        .map(String::as_str)
        .ok_or("usage: manifold asset new <mesh|material|sfx|music|npc|sky|level> <slug> [options]")?;
    let raw_slug = args
        .get(1)
        .filter(|s| !s.starts_with("--"))
        .ok_or_else(|| format!("missing <slug>. usage: manifold asset new {kind} <slug> [options]"))?;
    let rest = &args[2..];
    let slug = sanitize_slug(raw_slug)?;

    match kind.to_ascii_lowercase().as_str() {
        "mesh" | "model" | "glb" => {
            let o = Opts::parse(rest, &["--template", "--color", "--accent", "--height", "--anim"], &["--force"])?;
            let dir = o.dir();
            let template = o.str("--template").unwrap_or("prop");
            let color = o.str("--color").unwrap_or("#38ccf8");
            let accent = o.str("--accent").unwrap_or("#f59e0b");
            let height = o.f32("--height")?;
            let anim = o.str("--anim");
            let mut recipe = mesh_recipe_from_template(&slug, template, color, accent, height, anim)?;
            recipe.replace_builtin = o.flag("--force") && is_builtin_id(BuiltinKind::Mesh, &recipe.id);
            let (recipe_path, glb_path, asset) = build_mesh_recipe(&dir, &recipe)?;
            println!(
                "Created 3D mesh '{}' (template={}, {} tris, animated={}, height={:.2} cells)",
                asset.id,
                template,
                asset.rest_bvh.tris.len(),
                asset.is_animated(),
                asset.target_height
            );
            println!("  Recipe : {}", recipe_path.display());
            println!("  Binary : {}", glb_path.display());
            println!(
                "  Next   : edit {} and run `manifold asset build`, or preview with `manifold asset preview {}`",
                recipe_path.display(),
                asset.id
            );
            Ok(())
        }
        "material" | "texture" | "pbr" => {
            let o = Opts::parse(
                rest,
                &[
                    "--pattern",
                    "--color",
                    "--color2",
                    "--roughness",
                    "--metallic",
                    "--normal-strength",
                    "--scale",
                    "--emissive",
                    "--override",
                    "--category",
                    "--name",
                    "--seed",
                ],
                &["--force"],
            )?;
            let dir = o.dir();
            let pattern = o.str("--pattern").unwrap_or("hex");
            let base_color = o.str("--color").unwrap_or("#142238");
            let secondary_color = o.str("--color2").unwrap_or("#38ccf8");
            let roughness = o.f32("--roughness")?.unwrap_or(0.28);
            let metallic = o.f32("--metallic")?.unwrap_or(0.55);
            let normal_strength = o.f32("--normal-strength")?.unwrap_or(1.8);
            let tile_scale = o.f32("--scale")?.unwrap_or(6.0);
            let emissive = o.str("--emissive").map(String::from);
            let override_slot = o.str("--override").map(String::from);
            let category = o.str("--category").unwrap_or("custom");
            let recipe = MaterialRecipe {
                slug: slug.clone(),
                display_name: o.str("--name").unwrap_or("").into(),
                category: category.into(),
                pattern: pattern.into(),
                base_color: base_color.into(),
                secondary_color: secondary_color.into(),
                roughness,
                metallic,
                normal_strength,
                emissive,
                tile_scale,
                seed: o.u32("--seed")?.unwrap_or(42),
                override_slot,
                replace_builtin: o.flag("--force"),
            };
            let out = build_material_recipe(&dir, &recipe)?;
            println!(
                "Created PBR material '{}' (pattern={}, rough={:.2}, metal={:.2})",
                out.slug, pattern, roughness, metallic
            );
            println!("  Recipe   : {}", out.recipe_path.display());
            println!(
                "  Maps     : {}, {}, {}",
                out.albedo_path.display(),
                out.normal_path.display(),
                out.orm_path.display()
            );
            match &out.custom_override_slot {
                Some(slot) => println!("  GPU Slot : installed live override into assets/textures/custom/{slot}_*.png"),
                None => println!(
                    "  GPU Slot : none (pass --override <builtin_mat_slug> to render it on the GPU in place of a built-in material)"
                ),
            }
            println!("  Next     : preview on GPU with `manifold asset preview {} --kind material`", out.slug);
            Ok(())
        }
        "sfx" | "audio" | "sound" => {
            let o = Opts::parse(rest, &["--preset", "--freq", "--duration"], &["--force"])?;
            let dir = o.dir();
            let preset = o.str("--preset").unwrap_or("chime");
            let mut recipe = sfx_recipe_from_preset(&slug, preset, o.f32("--freq")?, o.f32("--duration")?)?;
            recipe.replace_builtin = o.flag("--force");
            let (recipe_path, wav_path) = build_sfx_recipe(&dir, &recipe)?;
            println!(
                "Created audio SFX '{}' (preset={}, {:.2}s, bus={})",
                recipe.id, preset, recipe.duration_secs, recipe.bus
            );
            println!("  Recipe : {}", recipe_path.display());
            println!("  Audio  : {} (registered in audio_center.toml)", wav_path.display());
            Ok(())
        }
        "music" | "track" | "bgm" => {
            let o = Opts::parse(rest, &["--mood", "--bpm", "--duration"], &["--force"])?;
            let dir = o.dir();
            let mood = o.str("--mood").unwrap_or("synthwave");
            let mut recipe = music_recipe_from_mood(&slug, mood, o.f32("--bpm")?, o.f32("--duration")?)?;
            recipe.replace_builtin = o.flag("--force");
            let (recipe_path, wav_path) = build_music_recipe(&dir, &recipe)?;
            println!(
                "Created stereo music track '{}' (mood={}, {:.0} BPM, {:.1}s, scale={})",
                recipe.id, mood, recipe.bpm, recipe.duration_secs, recipe.scale
            );
            println!("  Recipe : {}", recipe_path.display());
            println!("  Audio  : {} (registered in audio_center.toml)", wav_path.display());
            Ok(())
        }
        "npc" | "character" => {
            let o = Opts::parse(
                rest,
                &[
                    "--name",
                    "--title",
                    "--faction",
                    "--role",
                    "--behavior",
                    "--mesh",
                    "--color",
                    "--accent",
                    "--greeting",
                ],
                &["--force"],
            )?;
            let dir = o.dir();
            let params = NpcCreateParams {
                slug: slug.clone(),
                display_name: o.str("--name").map(String::from),
                title: o.str("--title").map(String::from),
                faction: o.str("--faction").map(String::from),
                role: o.str("--role").unwrap_or("quest_giver").into(),
                behavior: o.str("--behavior").unwrap_or("idle").into(),
                mesh_asset: o.str("--mesh").map(String::from),
                primary_color: o.str("--color").unwrap_or("#1e3a5f").into(),
                accent_color: o.str("--accent").unwrap_or("#38ccf8").into(),
                greeting: o.str("--greeting").map(String::from),
                force: o.flag("--force"),
            };
            let (npc_path, glb) = create_npc_asset(&dir, &params)?;
            println!("Created declarative NPC template '{}' -> {}", slug, npc_path.display());
            if let Some(glb_path) = glb {
                println!("  Auto-Mesh : {} (preview with `manifold asset preview npc_{}`)", glb_path.display(), slug);
            }
            Ok(())
        }
        "sky" | "environment" | "env" => {
            let o = Opts::parse(rest, &["--mood", "--zenith", "--horizon", "--sun-intensity"], &["--force"])?;
            let dir = o.dir();
            let mood = o.str("--mood").unwrap_or("sunset");
            let path = create_sky_asset(
                &dir,
                &slug,
                mood,
                o.str("--zenith"),
                o.str("--horizon"),
                o.f32("--sun-intensity")?,
                o.flag("--force"),
            )?;
            println!("Created sky/environment preset '{}' (mood={}) -> {}", slug, mood, path.display());
            Ok(())
        }
        "level" | "world" => {
            let o = Opts::parse(rest, &["--mode", "--theme"], &["--force"])?;
            let dir = o.dir();
            let mode = o.str("--mode").unwrap_or("hybrid");
            let theme = o.str("--theme").unwrap_or("scifi");
            let (path, cells, reachable) = create_level_asset(&dir, &slug, mode, theme, o.flag("--force"))?;
            println!(
                "Created & validated playable level '{}' (mode={}, theme={}, cells={}, reachable={})",
                slug, mode, theme, cells, reachable
            );
            println!("  Blueprint : {} (added to level_playlist.toml)", path.display());
            println!("  Next      : `manifold shot --blueprint {} --out out/{}.png`", path.display(), slug);
            Ok(())
        }
        other => Err(format!("unknown asset kind '{other}' (expected mesh, material, sfx, music, npc, sky, or level)")),
    }
}

fn cmd_asset_build(args: &[String]) -> Result<(), String> {
    let single = args.first().filter(|s| !s.starts_with("--")).map(PathBuf::from);
    let rest = if single.is_some() { &args[1..] } else { args };
    let o = Opts::parse(rest, &[], &[])?;
    let dir = o.dir();
    let sum = build_recipes(&dir, single.as_deref())?;
    let total = sum.meshes_built.len() + sum.materials_built.len() + sum.sfx_built.len() + sum.music_built.len();
    println!(
        "Asset Forge built {total} recipe(s): {} meshes, {} materials, {} SFX, {} music tracks",
        sum.meshes_built.len(),
        sum.materials_built.len(),
        sum.sfx_built.len(),
        sum.music_built.len()
    );
    for id in &sum.meshes_built {
        println!("  [mesh]     assets/meshes/{id}.glb");
    }
    for id in &sum.materials_built {
        println!("  [material] assets/textures/{id}_{{albedo,normal,orm}}.png");
    }
    for id in &sum.sfx_built {
        println!("  [sfx]      assets/audio/{id}.wav");
    }
    for id in &sum.music_built {
        println!("  [music]    assets/music/{id}.wav");
    }
    Ok(())
}

fn cmd_asset_import(args: &[String]) -> Result<(), String> {
    let file_arg = args
        .first()
        .filter(|s| !s.starts_with("--"))
        .ok_or("usage: manifold asset import <file.glb|file.gltf|file.png|file.jpg|file.jpeg|file.wav|file.ogg> [--as <slug>] [--override <mat_slot>]")?;
    let src = PathBuf::from(file_arg);
    if !src.is_file() {
        return Err(format!("file not found: '{}'", src.display()));
    }
    let o = Opts::parse(
        &args[1..],
        &[
            "--as",
            "--override",
            "--height",
            "--scale",
            "--texture-size",
            "--roughness",
            "--metallic",
            "--normal-strength",
        ],
        &[
            "--music",
            "--force",
            "--real-scale",
            "--keep-origin",
            "--no-source",
            "--no-split",
        ],
    )?;
    let dir = o.dir();
    let default_stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("custom_asset");
    let slug = sanitize_slug(o.str("--as").unwrap_or(default_stem))?;
    let ext = src.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
    let force = o.flag("--force");

    match ext.as_str() {
        "glb" | "gltf" => {
            if o.str("--height").is_some() && (o.str("--scale").is_some() || o.flag("--real-scale")) {
                return Err(
                    "--height sizes the model to a height; it cannot be combined with --scale or --real-scale".into()
                );
            }
            let mut options = match (o.f32("--scale")?, o.flag("--real-scale")) {
                (Some(_), true) => return Err("give either --scale or --real-scale, not both".into()),
                (Some(k), false) if !(k.is_finite() && k > 0.0) => {
                    return Err(format!("--scale must be a positive number, got {k}"));
                }
                (Some(k), false) => MeshImportOptions::scale(k),
                (None, true) => MeshImportOptions::real_scale(),
                (None, false) => MeshImportOptions::target_height(o.f32("--height")?.unwrap_or(1.0)),
            };
            match o.str("--texture-size") {
                None | Some("256") => {}
                Some("1024") => options = options.with_texture_size(TextureSize::S1024),
                Some("2048") => options = options.with_texture_size(TextureSize::S2048),
                Some(s) if s.eq_ignore_ascii_case("auto") => options = options.with_texture_size(TextureSize::Auto),
                Some(other) => {
                    return Err(format!("--texture-size must be 256, 1024, 2048 or auto, got {other}"));
                }
            }
            if o.flag("--keep-origin") {
                options = options.keep_origin();
            }
            if o.flag("--no-split") {
                options = options.with_split(false);
            }
            let res = import_mesh_file_with_report(&src, &dir, &slug, &options, force, !o.flag("--no-source"))?;
            let asset = &res.asset;
            if res.chunks.len() > 1 {
                let total_tris: usize = res.chunks.iter().map(|(_, c)| c.rest_bvh.tris.len()).sum();
                println!(
                    "Imported 3D model '{}' ({total_tris} tris across {} split chunks, {} clips, {} textures + {} large, height={:.2} cells)",
                    slug,
                    res.chunks.len(),
                    asset.clip_count(),
                    asset.textures.len(),
                    asset.large_textures.len(),
                    asset.target_height,
                );
                for (dest, chunk) in &res.chunks {
                    println!("  [chunk] {} ({} tris) -> {}", chunk.id, chunk.rest_bvh.tris.len(), dest.display());
                }
            } else {
                println!(
                    "Imported 3D model '{}' ({} tris, {} clips, {} textures + {} large, height={:.2} cells) -> {}",
                    asset.id,
                    asset.rest_bvh.tris.len(),
                    asset.clip_count(),
                    asset.textures.len(),
                    asset.large_textures.len(),
                    asset.target_height,
                    res.dest.display()
                );
            }
            for line in res.report.lines() {
                println!("  {line}");
            }
            if res.report.problems().is_empty() {
                println!("  Nothing was reduced or dropped.");
            }
            if let Some(src_path) = &res.source {
                println!("  Source  : {}", src_path.display());
            }
            println!("  Preview : `manifold asset preview {}`", asset.id);
            Ok(())
        }
        "png" | "jpg" | "jpeg" => {
            let override_slot = o.str("--override");
            let rough = o.f32("--roughness")?.unwrap_or(0.45);
            let metal = o.f32("--metallic")?.unwrap_or(0.0);
            let nstr = o.f32("--normal-strength")?.unwrap_or(2.0);
            let out = import_image_as_pbr(&src, &dir, &slug, override_slot, rough, metal, nstr, force)?;
            println!(
                "Imported image -> seamless 256x256 PBR maps for '{}' (auto-generated Sobel Normal + ORM!)",
                out.slug
            );
            println!("  Albedo : {}", out.albedo_path.display());
            println!("  Normal : {}", out.normal_path.display());
            println!("  ORM    : {}", out.orm_path.display());
            match &out.custom_override_slot {
                Some(slot) => println!("  GPU Override : assets/textures/custom/{slot}_*.png"),
                None => println!("  GPU Override : none (pass --override <builtin_mat_slug> to use it on the GPU)"),
            }
            println!("  Preview : `manifold asset preview {} --kind material`", out.slug);
            Ok(())
        }
        "wav" | "ogg" => {
            let is_music = o.flag("--music") || slug.starts_with("track_");
            let dest = import_audio_file(&src, &dir, &slug, is_music, force)?;
            println!(
                "Imported {} '{}' -> {} (registered in audio_center.toml)",
                if is_music { "music track" } else { "audio clip" },
                slug,
                dest.display()
            );
            Ok(())
        }
        "webp" | "bmp" | "tga" => {
            Err(format!(".{ext} images cannot be read by this build (it reads PNG and JPEG); convert the image first"))
        }
        _ => {
            Err(format!("unsupported file extension '.{ext}' (supported: .glb, .gltf, .png, .jpg, .jpeg, .wav, .ogg)"))
        }
    }
}

fn cmd_asset_import_material(args: &[String]) -> Result<(), String> {
    let slot = args.first().filter(|s| !s.starts_with("--")).ok_or(
        "usage: manifold asset import-material <slot> --albedo a.png [--normal n.png --normal-convention gl|dx] [..]",
    )?;
    let rest = &args[1..];
    let dir = assets_dir_from(rest);
    let o = Opts::parse(
        rest,
        &[
            "--albedo",
            "--normal",
            "--normal-convention",
            "--orm",
            "--ao",
            "--roughness-map",
            "--metallic-map",
            "--roughness",
            "--metallic",
            "--emissive",
            "--emission-mask",
            "--size",
            "--scale",
            "--macro",
        ],
        &["--upright", "--world-uv", "--triplanar", "--force"],
    )?;
    let albedo = o
        .str("--albedo")
        .ok_or("missing required --albedo <file> (usage: manifold asset import-material <slot> --albedo a.png [..])")?;
    let normal_conv_help = "gl: green up, glTF / Blender / most libraries' _gl maps; dx: green down, Unreal / _dx maps";
    let normal = match (o.str("--normal"), o.str("--normal-convention")) {
        (Some(n), Some(conv_str)) => {
            let conv = match conv_str.to_ascii_lowercase().as_str() {
                "gl" | "opengl" => manifold_assets::NormalConvention::OpenGl,
                "dx" | "directx" => manifold_assets::NormalConvention::DirectX,
                other => return Err(format!("unknown --normal-convention '{other}' ({normal_conv_help})")),
            };
            Some((PathBuf::from(n), conv))
        }
        (Some(_), None) => {
            return Err(format!("--normal requires --normal-convention gl|dx ({normal_conv_help})"));
        }
        (None, Some(_)) => {
            return Err("--normal-convention requires --normal <file>".into());
        }
        (None, None) => None,
    };
    let size = match o.str("--size") {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("auto") => None,
        Some(s) => {
            Some(s.parse::<u32>().map_err(|_| format!("--size must be auto, 256, 512, 1024, or 2048 (got '{s}')"))?)
        }
    };
    let emissive = match o.str("--emissive") {
        None => [0.0; 3],
        Some(raw) => {
            let c = manifold_assets::parse_color(raw).map_err(|e| format!("--emissive: {e}"))?;
            [c[0], c[1], c[2]]
        }
    };

    let mut req = manifold_assets::forge::MaterialImport::new(slot, PathBuf::from(albedo));
    req.normal = normal;
    req.orm = o.str("--orm").map(PathBuf::from);
    req.ao = o.str("--ao").map(PathBuf::from);
    req.roughness_map = o.str("--roughness-map").map(PathBuf::from);
    req.metallic_map = o.str("--metallic-map").map(PathBuf::from);
    req.roughness = o.f32("--roughness")?;
    req.metallic = o.f32("--metallic")?;
    req.emissive = emissive;
    req.emission_mask = o.str("--emission-mask").map(PathBuf::from);
    req.size = size;
    if let Some(sc) = o.f32("--scale")? {
        req.scale = sc;
    }
    req.image_upright = o.flag("--upright");
    req.world_uv = o.flag("--world-uv");
    req.triplanar = o.flag("--triplanar");
    if let Some(m) = o.f32("--macro")? {
        req.macro_strength = m;
    }
    req.force = o.flag("--force");

    let rep = manifold_assets::forge::import_material_maps(&dir, &req)?;
    println!("Imported material override '{}' ({}x{}):", rep.slot, rep.size, rep.size);
    for p in &rep.written {
        println!("  Wrote: {}", p.display());
    }
    for n in &rep.notes {
        println!("  Note : {n}");
    }
    println!("Preview: manifold asset preview {} --kind material", rep.slot);
    Ok(())
}

fn cmd_asset_preview(args: &[String]) -> Result<(), String> {
    let raw_slug = args
        .first()
        .filter(|s| !s.starts_with("--"))
        .ok_or("usage: manifold asset preview <slug> [--kind auto|mesh|material] [--out out/preview.png]")?;
    let slug = sanitize_slug(raw_slug)?;
    let rest = &args[1..];
    let dir = assets_dir_from(rest);
    Opts::parse(rest, &["--kind", "--out", "--size", "--quality"], &[])?;
    let kind = choose(
        "preview kind",
        flag_str(rest, "--kind").unwrap_or("auto"),
        &["auto", "mesh", "model", "glb", "material", "pbr", "texture"],
    )?;
    let out_path =
        flag_str(rest, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("out/preview_{slug}.png")));
    let size = if let Some(sz) = flag_str(rest, "--size") {
        let (a, b) = sz.split_once('x').ok_or("expected --size WIDTHxHEIGHT")?;
        (a.parse::<u32>().map_err(|_| "bad width")?, b.parse::<u32>().map_err(|_| "bad height")?)
    } else {
        (960u32, 540u32)
    };
    let quality =
        match choose("quality", flag_str(rest, "--quality").unwrap_or("ultra"), &["off", "low", "high", "ultra"])?
            .as_str()
        {
            "off" => RayQuality::Off,
            "low" => RayQuality::Low,
            "high" => RayQuality::High,
            _ => RayQuality::Ultra,
        };

    let mut assets = if dir.is_dir() { AssetRegistry::load_from_dir(&dir) } else { AssetRegistry::builtin_starter() };

    let is_material = match kind.to_ascii_lowercase().as_str() {
        "material" | "pbr" | "texture" => true,
        "mesh" | "model" | "glb" => false,
        _ => assets.mesh(&slug).is_none(),
    };

    let bp = if is_material {
        // Check if built-in material slot or standalone custom material maps in `assets/textures/<slug>_*.png`
        let builtin_match = assets.materials.iter().find(|m| m.slug == slug).map(|m| m.slug.clone());
        let mat_slot = if let Some(b) = builtin_match {
            b
        } else {
            // Dynamically mount the standalone custom PBR maps onto slot 0 (`concrete`) for the studio render!
            let alb_p = dir.join(format!("textures/{slug}_albedo.png"));
            if !alb_p.is_file() {
                return Err(format!("could not find mesh '{slug}' or material textures '{}'", alb_p.display()));
            }
            let norm_p = dir.join(format!("textures/{slug}_normal.png"));
            let orm_p = dir.join(format!("textures/{slug}_orm.png"));
            let base_layer = assets.custom_pbr_layers.len() as u32;
            assets.custom_pbr_layers.push(load_rgba_256(&alb_p)?);
            assets.custom_pbr_layers.push(load_rgba_256(&norm_p)?);
            assets.custom_pbr_layers.push(load_rgba_256(&orm_p)?);
            assets.custom_pbr_slots[0] = base_layer;
            // Show the material's own emission (stored in its .toml; the ORM alpha is the mask).
            let emissive = fs::read_to_string(dir.join(format!("materials/{slug}.toml")))
                .ok()
                .and_then(|raw| toml::from_str::<manifold_assets::MaterialAssetDef>(&raw).ok())
                .map(|d| d.emissive)
                .unwrap_or([0.0; 3]);
            assets.custom_pbr_emissive[0] = [emissive[0], emissive[1], emissive[2], 1.0];
            // One image per cell, not the scale of `concrete`'s own override.
            assets.custom_pbr_scale[0] = 1.0;
            "concrete".into()
        };
        studio_preview_blueprint(None, Some(&mat_slot))
    } else {
        if assets.mesh(&slug).is_none() {
            return Err(format!(
                "unknown 3D mesh '{slug}'. Create it with `manifold asset new mesh {slug}` or run `manifold asset list mesh`."
            ));
        }
        studio_preview_blueprint(Some(&slug), None)
    };

    let world = bp.compile()?;
    let mut session = GameSession::new(world, assets, PostProfile::CleanModern);

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let ctx = create_headless_context(BackendPreference::Auto)?;
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Auto,
        quality_preset: QualityPreset::Quality,
        rcas_sharpness: 0.45,
        output_size: size,
        max_render_height: 0,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    renderer.upload_cells(&ctx.device, &ctx.queue, &session.gpu_cells);
    let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &session.assets);
    if session.assets.has_material_overrides() {
        renderer.upload_material_overrides(&ctx.device, &ctx.queue, &session.assets);
    }

    let mut rgba = Vec::new();
    let mut w = size.0;
    let mut h = size.1;
    for frame in 0..4u32 {
        let _ = session.step(&PlayerInput::default(), 1.0 / 60.0);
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
            hud: None,
            hud_overlay_rgba: None,
            hud_overlay_revision: None,
            hud_overlay_dirty: None,
            reset_history: frame == 0,
            view_player: 0,
        };
        let res = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        rgba = res.0;
        w = res.1;
        h = res.2;
    }
    let img = AtlasImage { width: w, height: h, rgba };
    fs::write(&out_path, img.encode_png()?).map_err(|e| e.to_string())?;
    println!(
        "Rendered Asset Studio Preview [{}] '{}' ({w}x{h}, Ultra RT, shader_compile={:.1}ms) -> {}",
        if is_material { "material" } else { "mesh" },
        slug,
        renderer.shader_compile_ms,
        out_path.display()
    );
    Ok(())
}

fn cmd_asset_list(args: &[String]) -> Result<(), String> {
    let dir = assets_dir_from(args);
    let filter = args
        .first()
        .filter(|s| !s.starts_with("--"))
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "summary".into());

    let reg = if dir.is_dir() { AssetRegistry::load_from_dir(&dir) } else { AssetRegistry::builtin_starter() };
    let audio =
        if dir.is_dir() { AudioCenter::load_from_dir(&dir, 22_050) } else { AudioCenter::builtin_starter(22_050) };

    match filter.as_str() {
        "mesh" | "meshes" | "model" | "models" => {
            println!("=== 3D Meshes ({} total) ===", reg.meshes().len());
            for m in reg.meshes() {
                println!(
                    "  {:<26} | {:<14} | anim={:<5} | h={:.2} | {}",
                    m.id,
                    m.category,
                    m.is_animated(),
                    m.target_height,
                    m.description
                );
            }
        }
        "material" | "materials" | "pbr" => {
            println!("=== PBR Materials ({} built-in slots) ===", reg.materials.len());
            for m in &reg.materials {
                let ov = if (m.id as usize) < 128 && reg.custom_pbr_slots[m.id as usize] != u32::MAX {
                    " [CUSTOM OVERRIDE]"
                } else {
                    ""
                };
                println!(
                    "  [{:3}] {:<24} | {:<13} | r={:.2} m={:.2}{}",
                    m.id, m.slug, m.category, m.roughness, m.metallic, ov
                );
            }
        }
        "audio" | "sfx" | "music" => {
            println!("=== Audio Center ({} clips) ===", audio.entries().len());
            for e in audio.entries() {
                if filter == "music" && !matches!(e.bus, manifold_audio::AudioBus::Music) {
                    continue;
                }
                println!(
                    "  [{:3}] {:<30} | bus={:<8} | {:4.2}s | {}",
                    e.clip_id,
                    e.id,
                    e.bus.as_str(),
                    e.duration_secs,
                    e.path
                );
            }
        }
        "npc" | "npcs" | "sky" | "skies" | "environment" | "environments" | "env" | "level" | "levels" => {
            let (sub, title) = match filter.as_str() {
                "npc" | "npcs" => ("npcs", "NPC Templates"),
                "level" | "levels" => ("levels", "Level Blueprints"),
                _ => ("environments", "Sky & Environment Presets"),
            };
            let mut stems: Vec<String> = fs::read_dir(dir.join(sub))
                .map(|rd| {
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
                        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_string))
                        .filter(|s| s != "level_playlist")
                        .collect()
                })
                .unwrap_or_default();
            stems.sort();
            let kind = match sub {
                "npcs" => BuiltinKind::NpcTemplate,
                "levels" => BuiltinKind::Level,
                _ => BuiltinKind::Environment,
            };
            if stems.is_empty() {
                // No assets directory: list the built-in set.
                stems = manifold_assets::builtin_ids(kind).to_vec();
            }
            println!("=== {title} ({} in `{}`) ===", stems.len(), dir.join(sub).display());
            for s in &stems {
                let tag = if is_builtin_id(kind, s) { "built-in" } else { "custom" };
                println!("  {s:<34} | {tag}");
            }
        }
        "summary" | "all" => {
            let count_toml = |sub: &str| -> usize {
                fs::read_dir(dir.join(sub))
                    .map(|rd| {
                        rd.flatten().filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("toml")).count()
                    })
                    .unwrap_or(0)
            };
            println!("=== Manifold Engine Asset Library (`{}`) ===", dir.display());
            println!("  3D Meshes (.glb)    : {}", reg.meshes().len());
            println!(
                "  PBR Materials       : {} built-in slots (+ {} custom recipes)",
                reg.materials.len(),
                count_toml("recipes/materials")
            );
            println!("  Audio Clips (.wav)  : {}", audio.entries().len());
            println!("  NPC Templates       : {}", count_toml("npcs"));
            println!("  Sky Presets         : {}", count_toml("environments"));
            println!("  Level Blueprints    : {}", count_toml("levels").saturating_sub(1));
            println!("  Custom Mesh Recipes : {}", count_toml("recipes/meshes"));
            println!(
                "\nRun `manifold asset list <mesh|material|audio|music|npc|sky|level>` or `manifold asset --help`."
            );
        }
        other => {
            return Err(format!(
                "unknown list kind '{other}' (valid: mesh, material, audio, sfx, music, npc, sky, level, summary)"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_import_refuses_height_together_with_a_scale_flag() {
        let dir = std::env::temp_dir().join(format!("manifold-cli-height-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // The flags are checked before the file is read, so any file will do.
        let glb = dir.join("model.glb");
        fs::write(&glb, b"not a model").unwrap();
        let run = |extra: &[&str]| {
            let mut args = vec![glb.to_string_lossy().into_owned()];
            args.extend(extra.iter().map(|s| s.to_string()));
            args.extend(["--dir".to_string(), dir.join("assets").to_string_lossy().into_owned()]);
            cmd_asset_import(&args)
        };
        for flags in [
            &["--height", "0.5", "--real-scale"][..],
            &["--height", "0.5", "--scale", "2"][..],
        ] {
            let e = run(flags).unwrap_err();
            assert!(e.contains("--height"), "{flags:?}: {e}");
        }
        // Without the conflict the import gets as far as reading the (invalid) file.
        let e = run(&["--height", "0.5"]).unwrap_err();
        assert!(!e.contains("--height"), "{e}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_material_needs_a_convention_with_a_normal() {
        let dir = std::env::temp_dir().join(format!("manifold-cli-impmat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let alb = dir.join("alb.png");
        let nrm = dir.join("nrm.png");
        let png = manifold_assets::AtlasImage { width: 4, height: 4, rgba: [128, 128, 128, 255].repeat(16) }
            .encode_png()
            .unwrap();
        fs::write(&alb, &png).unwrap();
        fs::write(&nrm, &png).unwrap();

        let args = vec![
            "concrete".to_string(),
            "--albedo".to_string(),
            alb.to_string_lossy().into_owned(),
            "--normal".to_string(),
            nrm.to_string_lossy().into_owned(),
            "--dir".to_string(),
            dir.join("assets").to_string_lossy().into_owned(),
        ];
        let err = cmd_asset_import_material(&args).unwrap_err();
        assert!(err.contains("gl") && err.contains("dx"), "error must explain both choices: {err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
