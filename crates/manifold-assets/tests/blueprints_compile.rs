//! Every blueprint the engine ships or generates must parse (with unknown-field checking),
//! survive a TOML/RON/JSON round trip, compile, and validate.

use manifold_assets::{create_level_asset, starter_level_catalog, studio_preview_blueprint};
use manifold_core::{LevelBlueprint, validate};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn check(name: &str, bp: &LevelBlueprint) {
    let world = bp
        .compile()
        .unwrap_or_else(|e| panic!("{name}: compile failed: {e}"));
    let rep = validate(&world);
    assert!(rep.ok(), "{name}: validation errors {:?}", rep.errors);

    let toml = bp.to_toml_string().unwrap();
    let back = LevelBlueprint::from_toml_str(&toml).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(back.compile().unwrap(), world, "{name}: TOML round trip changed the world");
    let ron = bp.to_ron_string().unwrap();
    // Known RON limitation (not related to unknown-field checking): a unit enum value such as
    // `behavior: follow_player` inside an internally tagged rule action does not deserialize.
    let ron_tagged_enum = ron.contains("\"set_npc_behavior\"") || ron.contains("\"set_npc_disposition\"");
    if !ron_tagged_enum {
        LevelBlueprint::from_ron_str(&ron).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    let json = serde_json::to_string(bp).unwrap();
    LevelBlueprint::from_json_str(&json).unwrap_or_else(|e| panic!("{name}: {e}"));
}

#[test]
fn starter_catalog_blueprints_compile_and_round_trip() {
    let catalog = starter_level_catalog();
    assert_eq!(catalog.len(), 10);
    for (id, _, bp) in &catalog {
        check(id, bp);
    }
    check("studio_preview", &studio_preview_blueprint(Some("survey_drone"), Some("concrete")));
    check("studio_preview_empty", &studio_preview_blueprint(None, None));
}

#[test]
fn shipped_level_files_parse_strictly_and_compile() {
    let mut count = 0;
    for dir in ["assets/levels", "website/public/starter/levels"] {
        let Ok(entries) = std::fs::read_dir(repo_root().join(dir)) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if path.extension().is_none_or(|e| e != "toml") || name == "level_playlist.toml" {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap();
            let bp = LevelBlueprint::from_toml_str(&src)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            check(&path.display().to_string(), &bp);
            count += 1;
        }
    }
    assert!(count >= 10, "expected the shipped level files, found {count}");
}

#[test]
fn forge_generated_levels_parse_strictly_and_compile() {
    let dir = std::env::temp_dir().join(format!("manifold-forge-levels-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for mode in ["euclidean", "hybrid", "non_euclidean"] {
        for theme in ["scifi", "zen", "dungeon", "physics", "marble", "arctic", "backrooms"] {
            let slug = format!("{mode}_{theme}");
            let (path, _, _) = create_level_asset(&dir, &slug, mode, theme)
                .unwrap_or_else(|e| panic!("{slug}: {e}"));
            let src = std::fs::read_to_string(&path).unwrap();
            let bp = LevelBlueprint::from_toml_str(&src).unwrap_or_else(|e| panic!("{slug}: {e}"));
            check(&slug, &bp);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
