//! Reading and writing the three on-disk catalogs that the Asset Forge and the Starter Content
//! baker share: `assets/assets.toml`, `assets/audio/audio_center.toml` and
//! `assets/levels/level_playlist.toml`.
//!
//! Every reader here fails loudly: a catalog that exists but does not parse is an error, never a
//! silent fallback to an empty or default catalog that would then be written back over the
//! user's file.

use crate::starter::AssetManifest;
use manifold_audio::AudioCenterCatalog;
use manifold_core::world::GeometryMode;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Relative path of the master manifest inside an assets directory.
pub const MANIFEST_REL: &str = "assets.toml";
/// Relative path of the Audio Center catalog inside an assets directory.
pub const AUDIO_CENTER_REL: &str = "audio/audio_center.toml";
/// Relative path of the Level Manager playlist inside an assets directory.
pub const PLAYLIST_REL: &str = "levels/level_playlist.toml";

/// Number of fixed single files in a baked pack that are not listed per entry in the manifest:
/// `audio/audio_center.toml`, `levels/level_playlist.toml`, `config/controls.toml`, the three
/// `playtests/*.toml` scripts and `assets.toml` itself.
pub const FIXED_PACK_FILES: usize = 7;

/// One `[[levels]]` entry of `assets/levels/level_playlist.toml`.
///
/// This mirrors `manifold_gameplay::level_manager::LevelPlaylistEntry` field for field (the assets
/// crate cannot depend on gameplay); `path` is relative to the assets directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaylistLevelEntry {
    pub id: String,
    pub title: String,
    pub path: String,
    pub geometry_mode: GeometryMode,
    pub music_track: Option<String>,
    pub ambience_track: Option<String>,
    pub next_level: Option<String>,
    pub description: String,
}

/// The whole `assets/levels/level_playlist.toml` file (mirrors
/// `manifold_gameplay::level_manager::LevelPlaylistManifest`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaylistFile {
    pub campaign_title: String,
    pub start_level: String,
    pub auto_advance_on_exit: bool,
    pub levels: Vec<PlaylistLevelEntry>,
}

impl PlaylistFile {
    /// The built-in 10-level showcase campaign written by `bake-assets`.
    pub fn builtin() -> Self {
        toml::from_str(crate::starter::default_level_playlist_toml())
            .expect("built-in level playlist must parse")
    }

    /// Insert `entry`, or replace the entry that has the same id (keeping its position).
    pub fn upsert(&mut self, entry: PlaylistLevelEntry) {
        if let Some(slot) = self.levels.iter_mut().find(|e| e.id == entry.id) {
            *slot = entry;
        } else {
            self.levels.push(entry);
        }
    }

    pub fn to_toml(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("level_playlist.toml serialize error: {e}"))
    }
}

fn read_optional(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read '{}': {e}", path.display())),
    }
}

/// Read `assets.toml`. `Ok(None)` when the file does not exist; `Err` when it exists but is
/// unreadable or does not parse. Fields the file leaves out take defaults, and an empty header
/// (engine version, catalog paths) is filled in, so a partial hand-written manifest stays valid
/// when a tool writes it back.
pub fn read_manifest(assets_dir: &Path) -> Result<Option<AssetManifest>, String> {
    let path = assets_dir.join(MANIFEST_REL);
    let Some(raw) = read_optional(&path)? else {
        return Ok(None);
    };
    let mut m = toml::from_str::<AssetManifest>(&raw).map_err(|e| {
        format!(
            "'{}' is not a valid asset manifest ({e}); fix it or delete it so it can be regenerated",
            path.display()
        )
    })?;
    if m.engine_version.is_empty() {
        m.engine_version = env!("CARGO_PKG_VERSION").into();
    }
    if m.audio_center_manifest.is_empty() {
        m.audio_center_manifest = AUDIO_CENTER_REL.into();
    }
    if m.level_playlist_manifest.is_empty() {
        m.level_playlist_manifest = PLAYLIST_REL.into();
    }
    Ok(Some(m))
}

/// Read `audio/audio_center.toml`, with the same contract as [`read_manifest`].
pub fn read_audio_center(assets_dir: &Path) -> Result<Option<AudioCenterCatalog>, String> {
    let path = assets_dir.join(AUDIO_CENTER_REL);
    let Some(raw) = read_optional(&path)? else {
        return Ok(None);
    };
    toml::from_str::<AudioCenterCatalog>(&raw).map(Some).map_err(|e| {
        format!(
            "'{}' is not a valid Audio Center catalog ({e}); fix it or delete it so it can be regenerated",
            path.display()
        )
    })
}

/// Read `levels/level_playlist.toml`, with the same contract as [`read_manifest`].
pub fn read_playlist(assets_dir: &Path) -> Result<Option<PlaylistFile>, String> {
    let path = assets_dir.join(PLAYLIST_REL);
    let Some(raw) = read_optional(&path)? else {
        return Ok(None);
    };
    toml::from_str::<PlaylistFile>(&raw).map(Some).map_err(|e| {
        format!(
            "'{}' is not a valid level playlist ({e}); fix it or delete it so it can be regenerated",
            path.display()
        )
    })
}

/// The `total_files` figure stored in `assets.toml`: every file of the pack that the manifest
/// indexes (`materials` count four files each: the `.toml` plus three maps) plus the
/// [`FIXED_PACK_FILES`]. Bake and Forge both use this, so the figure stays consistent.
pub fn manifest_total_files(m: &AssetManifest) -> usize {
    m.meshes.len()
        + m.materials.len() * 4
        + m.atlases.len()
        + m.audio.len()
        + m.music.len()
        + m.environments.len()
        + m.npcs.len()
        + m.levels.len()
        + FIXED_PACK_FILES
}

pub fn write_manifest(assets_dir: &Path, mut m: AssetManifest) -> Result<(), String> {
    m.total_files = manifest_total_files(&m);
    let path = assets_dir.join(MANIFEST_REL);
    let s = toml::to_string_pretty(&m).map_err(|e| format!("manifest serialize error: {e}"))?;
    fs::write(&path, s).map_err(|e| format!("failed writing '{}': {e}", path.display()))
}

pub fn write_audio_center(assets_dir: &Path, c: &AudioCenterCatalog) -> Result<(), String> {
    let path = assets_dir.join(AUDIO_CENTER_REL);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir '{}': {e}", parent.display()))?;
    }
    let s = toml::to_string_pretty(c).map_err(|e| format!("audio_center.toml serialize error: {e}"))?;
    fs::write(&path, s).map_err(|e| format!("failed writing '{}': {e}", path.display()))
}

pub fn write_playlist(assets_dir: &Path, p: &PlaylistFile) -> Result<(), String> {
    let path = assets_dir.join(PLAYLIST_REL);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir '{}': {e}", parent.display()))?;
    }
    fs::write(&path, p.to_toml()?).map_err(|e| format!("failed writing '{}': {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact copy of `manifold_gameplay::level_manager::LevelPlaylistEntry` (no serde defaults),
    /// so a missing or misnamed field in what we write fails here the same way it fails there.
    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    struct GameplayLevelPlaylistEntry {
        id: String,
        title: String,
        path: String,
        geometry_mode: GeometryMode,
        music_track: Option<String>,
        ambience_track: Option<String>,
        next_level: Option<String>,
        description: String,
    }

    /// Exact copy of `manifold_gameplay::level_manager::LevelPlaylistManifest`.
    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    struct GameplayLevelPlaylistManifest {
        campaign_title: String,
        start_level: String,
        auto_advance_on_exit: bool,
        levels: Vec<GameplayLevelPlaylistEntry>,
    }

    #[test]
    fn builtin_playlist_parses_as_gameplay_manifest() {
        let p = PlaylistFile::builtin();
        assert_eq!(p.levels.len(), 10);
        let parsed: GameplayLevelPlaylistManifest = toml::from_str(&p.to_toml().unwrap()).unwrap();
        assert_eq!(parsed.levels.len(), 10);
    }

    #[test]
    fn forge_level_playlist_entries_parse_as_gameplay_manifest() {
        let tmp = std::env::temp_dir().join(format!("manifold_playlist_forge_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. No playlist yet: the forge seeds the built-in campaign and appends the new level.
        crate::forge::create_level_asset(&tmp, "first_arena", "hybrid", "physics", false).unwrap();
        // 2. Second level, then the first one again (must upsert, not duplicate).
        crate::forge::create_level_asset(&tmp, "second_arena", "euclidean", "zen", false).unwrap();
        crate::forge::create_level_asset(&tmp, "first_arena", "non_euclidean", "arctic", false)
            .unwrap();

        let raw = fs::read_to_string(tmp.join(PLAYLIST_REL)).unwrap();
        let parsed: GameplayLevelPlaylistManifest =
            toml::from_str(&raw).unwrap_or_else(|e| panic!("gameplay cannot parse playlist: {e}\n{raw}"));
        assert_eq!(parsed.levels.len(), 12);
        let first: Vec<_> = parsed.levels.iter().filter(|l| l.id == "first_arena").collect();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].path, "levels/first_arena.toml");
        assert_eq!(first[0].geometry_mode, GeometryMode::NonEuclidean);
        assert!(tmp.join(&first[0].path).is_file());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn invalid_catalogs_are_errors_not_silent_rewrites() {
        let tmp = std::env::temp_dir().join(format!("manifold_catalog_invalid_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("audio")).unwrap();
        fs::create_dir_all(tmp.join("levels")).unwrap();
        fs::write(tmp.join(MANIFEST_REL), "this is = = not toml").unwrap();
        fs::write(tmp.join(AUDIO_CENTER_REL), "entries = 3").unwrap();
        fs::write(tmp.join(PLAYLIST_REL), "[[levels]]\nid = \"x\"\n").unwrap();
        assert!(read_manifest(&tmp).is_err());
        assert!(read_audio_center(&tmp).is_err());
        assert!(read_playlist(&tmp).is_err());

        // Forge operations must refuse to run instead of overwriting the broken files.
        let sfx = crate::forge::sfx_recipe_from_preset("ping_test", "laser", None, None).unwrap();
        assert!(crate::forge::build_sfx_recipe(&tmp, &sfx).is_err());
        assert_eq!(fs::read_to_string(tmp.join(MANIFEST_REL)).unwrap(), "this is = = not toml");
        assert_eq!(fs::read_to_string(tmp.join(AUDIO_CENTER_REL)).unwrap(), "entries = 3");
        assert!(crate::forge::create_level_asset(&tmp, "lvl", "hybrid", "scifi", false).is_err());
        assert_eq!(
            fs::read_to_string(tmp.join(PLAYLIST_REL)).unwrap(),
            "[[levels]]\nid = \"x\"\n"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
