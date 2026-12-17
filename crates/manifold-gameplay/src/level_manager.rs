//! Centralized Level Manager, Campaign Playlist, Checkpoints & Live Hot-Reloader (`LevelManager`).
//!
//! Provides an Unreal `UWorld` / `UGameplayStatics::OpenLevel`-style manager for multi-level games:
//! - Registers declarative `.toml` / `.ron` / `.json` blueprint files, zero-IO built-in blueprints,
//!   and infinite procedural [`LevelArchetype`] tiers in a single catalog & ordered playlist.
//! - Automatically coordinates soundtrack & ambient bed crossfades with [`manifold_audio::AudioCenter`].
//! - Tracks cross-level [`PersistentProgress`] (inventory tags, completed levels, elapsed time, respawns),
//!   instant [`CheckpointSnapshot`] save/restore, save-file serialization, and live blueprint hot-reload.

use crate::session_audio::{
    AudioCommand, AudioFrameInputs, HeardEvent, PendingSound, apply_audio_live, apply_audio_queue,
    apply_pending_sounds, audio_frame_inputs, audio_frame_inputs_from_center, queue_pending_sound,
    register_pending_sounds,
};
use crate::{BuiltinMessages, GameEvent, GameSession, ManifoldGame, PositionalSfx, SessionState};
use manifold_assets::{AssetRegistry, starter_level_catalog};
use manifold_audio::{AudioCenter, AudioEngine};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::validate::{Report, validate};
use manifold_core::view::{GameStatus, PostProfile};
use manifold_core::world::{GeometryMode, Pose, World};
use manifold_procgen::{ComposeConfig, LevelArchetype, compose_level};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// Declarative entry inside `assets/levels/level_playlist.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelPlaylistEntry {
    pub id: String,
    pub title: String,
    pub path: String,
    pub geometry_mode: GeometryMode,
    pub music_track: Option<String>,
    pub ambience_track: Option<String>,
    pub next_level: Option<String>,
    pub description: String,
}

/// Top-level `assets/levels/level_playlist.toml` manifest configuring a multi-level campaign or showcase.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelPlaylistManifest {
    pub campaign_title: String,
    pub start_level: String,
    pub auto_advance_on_exit: bool,
    pub levels: Vec<LevelPlaylistEntry>,
}

impl Default for LevelPlaylistManifest {
    fn default() -> Self {
        Self {
            campaign_title: "Manifold Multi-Genre Showcase Campaign".into(),
            start_level: "euclidean_facility".into(),
            auto_advance_on_exit: true,
            levels: builtin_level_playlist_entries(),
        }
    }
}

/// Default 6-level multi-genre playlist pairing each starter level with its Audio Center soundtrack & ambience!
pub fn builtin_level_playlist_entries() -> Vec<LevelPlaylistEntry> {
    vec![
        LevelPlaylistEntry {
            id: "euclidean_facility".into(),
            title: "Aether Euclidean Research Facility".into(),
            path: "levels/euclidean_facility.toml".into(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: Some("track_aether_ambient_synth".into()),
            ambience_track: Some("ambient_wind_courtyard".into()),
            next_level: Some("scifi_reactor_station".into()),
            description: "Strict 3D Euclidean open-sky research courtyard & laboratory hall".into(),
        },
        LevelPlaylistEntry {
            id: "scifi_reactor_station".into(),
            title: "Helios Sci-Fi Orbital Reactor Station".into(),
            path: "levels/scifi_reactor_station.toml".into(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: Some("track_helios_cyber_pulse".into()),
            ambience_track: Some("ambient_reactor_drone".into()),
            next_level: Some("medieval_arcane_sanctum".into()),
            description: "Euclidean sci-fi orbital fusion reactor chamber, sentry turrets, and stasis cryo-medbay".into(),
        },
        LevelPlaylistEntry {
            id: "medieval_arcane_sanctum".into(),
            title: "Eldritch Non-Euclidean Arcane Sanctum".into(),
            path: "levels/medieval_arcane_sanctum.toml".into(),
            geometry_mode: GeometryMode::Hybrid,
            music_track: Some("track_arcane_cathedral_choir".into()),
            ambience_track: Some("ambient_dungeon_rumble".into()),
            next_level: Some("classical_marble_museum".into()),
            description: "Hybrid non-Euclidean sandstone temple, glowing rune vault, and impossible TARDIS reliquary".into(),
        },
        LevelPlaylistEntry {
            id: "classical_marble_museum".into(),
            title: "Pantheon Classical Marble Museum".into(),
            path: "levels/classical_marble_museum.toml".into(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: Some("track_marble_classical_arp".into()),
            ambience_track: Some("ambient_wind_courtyard".into()),
            next_level: Some("industrial_warehouse_yard".into()),
            description: "Euclidean Carrara & Nero Marquina marble rotunda with golden-hour open-sky sculpture garden".into(),
        },
        LevelPlaylistEntry {
            id: "industrial_warehouse_yard".into(),
            title: "Foundry Industrial Warehouse & Freight Yard".into(),
            path: "levels/industrial_warehouse_yard.toml".into(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: Some("track_industrial_foundry_beat".into()),
            ambience_track: Some("ambient_wind_courtyard".into()),
            next_level: Some("non_euclidean_backrooms".into()),
            description: "Euclidean brick warehouse loading bay and open-sky asphalt freight yard".into(),
        },
        LevelPlaylistEntry {
            id: "non_euclidean_backrooms".into(),
            title: "Liminal Non-Euclidean Threshold".into(),
            path: "levels/non_euclidean_backrooms.toml".into(),
            geometry_mode: GeometryMode::NonEuclidean,
            music_track: Some("track_liminal_tape_drone".into()),
            ambience_track: Some("ambient_fluorescent_hum".into()),
            next_level: Some("nexus_citadel_hub".into()),
            description: "Non-Euclidean liminal Backrooms with Möbius mirror loop & TARDIS pocket chamber".into(),
        },
        LevelPlaylistEntry {
            id: "nexus_citadel_hub".into(),
            title: "Nexus Citadel — Non-Euclidean Civic Hub & Cyber Bazaar".into(),
            path: "levels/nexus_citadel_hub.toml".into(),
            geometry_mode: GeometryMode::Hybrid,
            music_track: Some("track_citadel_hub_plaza".into()),
            ambience_track: Some("ambient_cyber_city_rain".into()),
            next_level: Some("arctic_anomaly_observatory".into()),
            description: "Hybrid open-sky civic concourse, 6 interactive NPCs with branching quests, Cyber Bazaar, and chirality-reversing Folded Archive".into(),
        },
        LevelPlaylistEntry {
            id: "arctic_anomaly_observatory".into(),
            title: "Borealis Arctic Anomaly Observatory".into(),
            path: "levels/arctic_anomaly_observatory.toml".into(),
            geometry_mode: GeometryMode::Hybrid,
            music_track: Some("track_frozen_observatory".into()),
            ambience_track: Some("ambient_arctic_wind".into()),
            next_level: Some("physics_proving_grounds".into()),
            description: "Polar open-sky glacier camp and crystalline aurora research dome with thermal anomaly quests".into(),
        },
        LevelPlaylistEntry {
            id: "physics_proving_grounds".into(),
            title: "Kinetic Physics Proving Grounds".into(),
            path: "levels/physics_proving_grounds.toml".into(),
            geometry_mode: GeometryMode::Hybrid,
            music_track: Some("track_proving_grounds_pulse".into()),
            ambience_track: Some("gravity_field_hum".into()),
            next_level: Some("zen_garden_sanctuary".into()),
            description: "Interactive 3D physics lab: Jump Pads, 0.25G Lunar Dome, Archimedes Buoyancy Pool, Ice Möbius Lane, ropes, springs & stacked crates".into(),
        },
        LevelPlaylistEntry {
            id: "zen_garden_sanctuary".into(),
            title: "Sakura Zen Garden Sanctuary".into(),
            path: "levels/zen_garden_sanctuary.toml".into(),
            geometry_mode: GeometryMode::Hybrid,
            music_track: Some("track_zen_bamboo_flute".into()),
            ambience_track: Some("ambient_zen_waterfall".into()),
            next_level: Some("euclidean_facility".into()),
            description: "Tranquil dawn sakura courtyard, Jade Tea Pavilion & folded Non-Euclidean Koi Pond Cloister".into(),
        },
    ]
}

/// Backing source used by [`LevelManager`] to compile or hot-reload a level.
#[derive(Clone, Debug)]
pub enum LevelSource {
    BlueprintFile(PathBuf),
    InlineBlueprint(Box<LevelBlueprint>),
    Procedural {
        archetype: LevelArchetype,
        depth_tier: u32,
        seed: u64,
        post_profile: PostProfile,
    },
    /// A world built in Rust (`WorldBuilder::finish`); each load uses a clone of it, so loading
    /// or hot-reloading the level again starts from this world.
    World(Box<World>, PostProfile),
    /// A world built by `build(seed)` each time the level is loaded or hot-reloaded: the same
    /// seed gives the same level again. A plain function pointer, so the descriptor stays
    /// `Clone`.
    Generator {
        build: fn(u64) -> World,
        seed: u64,
        post_profile: PostProfile,
    },
}

impl LevelSource {
    /// The level's world and post profile. A world built in Rust ([`LevelSource::World`],
    /// [`LevelSource::Generator`]) is refused when it has no cells or its spawn cell is outside
    /// it; nothing else is checked here (hosts call [`validate`], e.g.
    /// [`LevelManager::validate_all_levels`]).
    pub fn compile(&self) -> Result<(World, PostProfile), String> {
        match self {
            Self::BlueprintFile(path) => {
                let raw =
                    fs::read_to_string(path).map_err(|e| format!("failed reading level '{}': {e}", path.display()))?;
                let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                let bp = if ext == "ron" {
                    LevelBlueprint::from_ron_str(&raw)?
                } else if ext == "json" {
                    LevelBlueprint::from_json_str(&raw)?
                } else {
                    LevelBlueprint::from_toml_str(&raw)?
                };
                let profile = bp.post_profile;
                let world = bp.compile()?;
                Ok((world, profile))
            }
            Self::InlineBlueprint(bp) => {
                let profile = bp.post_profile;
                let world = bp.compile()?;
                Ok((world, profile))
            }
            Self::Procedural { archetype, depth_tier, seed, post_profile } => {
                let world =
                    compose_level(&ComposeConfig { archetype: *archetype, depth_tier: *depth_tier, seed: *seed });
                Ok((world, *post_profile))
            }
            Self::World(world, post_profile) => {
                check_rust_world(world, "LevelSource::World")?;
                Ok(((**world).clone(), *post_profile))
            }
            Self::Generator { build, seed, post_profile } => {
                let world = build(*seed);
                check_rust_world(&world, &format!("LevelSource::Generator (seed {seed})"))?;
                Ok((world, *post_profile))
            }
        }
    }
}

/// The checks a world built in Rust gets before it is hosted. [`GameSession::new`] accepts a world
/// with no cells or with the spawn cell outside it, and the player would then stand in no cell.
fn check_rust_world(world: &World, source: &str) -> Result<(), String> {
    let name = &world.meta.name;
    if world.is_empty() {
        return Err(format!("{source}: level '{name}' has no cells"));
    }
    let spawn = world.meta.spawn.cell;
    if spawn as usize >= world.len() {
        return Err(format!(
            "{source}: level '{name}': spawn cell {spawn} is outside the world ({} cells)",
            world.len()
        ));
    }
    Ok(())
}

/// Complete registration record for a playable level inside [`LevelManager`].
#[derive(Clone, Debug)]
pub struct LevelDescriptor {
    pub id: String,
    pub title: String,
    pub description: String,
    pub geometry_mode: GeometryMode,
    pub music_track: Option<String>,
    pub ambience_track: Option<String>,
    pub next_level: Option<String>,
    pub source: LevelSource,
}

impl LevelDescriptor {
    /// A level from a world built in Rust ([`LevelSource::World`]): title `title`, description
    /// "Built in Rust", geometry mode from `world.meta.geometry_mode`, no music or ambience, no
    /// next level. Host it with [`LevelManager::from_descriptors`] and [`ManagedGame::new`] to
    /// get checkpoints, the respawn after Game Over, hot reload, progress and next-level loading.
    pub fn from_world(
        id: impl Into<String>,
        title: impl Into<String>,
        world: World,
        post_profile: PostProfile,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            description: "Built in Rust".into(),
            geometry_mode: world.meta.geometry_mode,
            music_track: None,
            ambience_track: None,
            next_level: None,
            source: LevelSource::World(Box::new(world), post_profile),
        }
    }

    /// A level built by `build(seed)` on every load ([`LevelSource::Generator`]), with the same
    /// defaults as [`LevelDescriptor::from_world`]. The geometry mode comes from one call of
    /// `build(seed)` made here; an empty world is not caught here but by
    /// [`LevelSource::compile`], as `Err`, when the level loads.
    pub fn generated(
        id: impl Into<String>,
        title: impl Into<String>,
        build: fn(u64) -> World,
        seed: u64,
        post_profile: PostProfile,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            description: "Built in Rust".into(),
            geometry_mode: build(seed).meta.geometry_mode,
            music_track: None,
            ambience_track: None,
            next_level: None,
            source: LevelSource::Generator { build, seed, post_profile },
        }
    }
}

/// Persistent cross-level player progress, inventory tags, and campaign stats (TOML-serializable).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PersistentProgress {
    pub current_level_id: String,
    pub completed_levels: Vec<String>,
    pub collected_items: BTreeSet<String>,
    pub interacted_actors: BTreeSet<String>,
    #[serde(default)]
    pub talked_npcs: BTreeSet<String>,
    #[serde(default)]
    pub completed_quests: BTreeSet<String>,
    pub levels_cleared: u32,
    pub respawns: u32,
    pub campaign_elapsed_secs: f32,
}

/// Instant mid-level or level-entry checkpoint snapshot managed by [`LevelManager`].
#[derive(Clone, Debug)]
pub struct CheckpointSnapshot {
    pub level_id: String,
    pub pose: Pose,
    pub pitch: f32,
    pub crouched: bool,
    pub stamina: f32,
    pub battery: f32,
    pub flashlight_on: bool,
    pub progress: PersistentProgress,
    /// Full simulation state of the level when the checkpoint was taken (doors, items, quests,
    /// actors, NPCs, rules, RNG, player health/ammo/physics). `None` restores only the player
    /// fields above onto a freshly loaded level.
    pub session: Option<SessionState>,
}

#[derive(Clone, Debug, Default)]
struct PendingAudioDirectives {
    music: Option<(String, f32)>,
    ambience: Option<(String, f32)>,
    ui_sfx: Vec<String>,
    positional_sfx: Vec<PositionalSfx>,
    /// Level just loaded (or restored from a checkpoint): the score enters its `[levels.<id>]`
    /// (or initial) state. The flag keeps a state requested in the old level's last frame for a
    /// level without its own state (`false` for a checkpoint restore).
    level_loaded: Option<(String, bool)>,
    /// Score requests and game events taken from the session before it could be replaced.
    score_commands: Vec<AudioCommand>,
    score_events: Vec<HeardEvent>,
    /// Sounds made in memory taken from the session before it could be replaced.
    sounds: Vec<PendingSound>,
}

/// Centralized Level Manager coordinating level loading, playlists, checkpoints, hot-reloading, and audio transitions.
pub struct LevelManager {
    pub campaign_title: String,
    pub auto_advance_on_exit: bool,
    pub auto_respawn_on_caught: bool,
    /// Seconds the Game Over screen stays up before an automatic respawn (default 2.5).
    pub respawn_delay_secs: f32,
    respawn_timer: Option<f32>,
    assets: AssetRegistry,
    levels: Vec<LevelDescriptor>,
    id_to_index: HashMap<String, usize>,
    current_index: usize,
    session: GameSession,
    pub progress: PersistentProgress,
    entry_checkpoint: Option<CheckpointSnapshot>,
    manual_checkpoint: Option<CheckpointSnapshot>,
    world_generation: u64,
    pending_audio: PendingAudioDirectives,
    /// Built-in message table copied into every session this manager creates.
    messages: BuiltinMessages,
}

impl LevelManager {
    /// Zero-IO Level Manager pre-loaded with all 6 multi-genre Starter Content levels.
    pub fn builtin_starter() -> Self {
        let assets = AssetRegistry::builtin_starter();
        let playlist = LevelPlaylistManifest::default();
        let mut blueprint_map: HashMap<String, LevelBlueprint> =
            starter_level_catalog().into_iter().map(|(id, _, bp)| (id.to_string(), bp)).collect();

        let mut descriptors = Vec::with_capacity(playlist.levels.len());
        for entry in &playlist.levels {
            if let Some(bp) = blueprint_map.remove(&entry.id) {
                descriptors.push(LevelDescriptor {
                    id: entry.id.clone(),
                    title: entry.title.clone(),
                    description: entry.description.clone(),
                    geometry_mode: entry.geometry_mode,
                    music_track: entry.music_track.clone(),
                    ambience_track: entry.ambience_track.clone(),
                    next_level: entry.next_level.clone(),
                    source: LevelSource::InlineBlueprint(Box::new(bp)),
                });
            }
        }

        Self::from_descriptors(
            playlist.campaign_title,
            assets,
            descriptors,
            Some(&playlist.start_level),
            playlist.auto_advance_on_exit,
        )
        .expect("built-in starter levels must always compile cleanly")
    }

    /// Load Level Manager from `assets_dir` (`assets/levels/level_playlist.toml` + auto-discovered `assets/levels/*.toml`).
    pub fn load_from_dir(assets_dir: &Path) -> Result<Self, String> {
        let assets = AssetRegistry::load_from_dir(assets_dir);
        let playlist_path = assets_dir.join("levels/level_playlist.toml");
        let playlist = if let Ok(raw) = fs::read_to_string(&playlist_path) {
            toml::from_str::<LevelPlaylistManifest>(&raw)
                .map_err(|e| format!("invalid '{}': {e}", playlist_path.display()))?
        } else {
            LevelPlaylistManifest::default()
        };

        let builtins: HashMap<String, LevelBlueprint> =
            starter_level_catalog().into_iter().map(|(id, _, bp)| (id.to_string(), bp)).collect();

        let mut descriptors = Vec::new();
        let mut seen_ids = BTreeSet::new();

        for entry in &playlist.levels {
            let full = assets_dir.join(&entry.path);
            let source = if full.is_file() {
                LevelSource::BlueprintFile(full)
            } else if let Some(bp) = builtins.get(&entry.id) {
                LevelSource::InlineBlueprint(Box::new(bp.clone()))
            } else {
                continue;
            };
            seen_ids.insert(entry.id.clone());
            descriptors.push(LevelDescriptor {
                id: entry.id.clone(),
                title: entry.title.clone(),
                description: entry.description.clone(),
                geometry_mode: entry.geometry_mode,
                music_track: entry.music_track.clone(),
                ambience_track: entry.ambience_track.clone(),
                next_level: entry.next_level.clone(),
                source,
            });
        }

        // Auto-discover any extra `.toml` or `.ron` blueprints dropped into `assets/levels/`!
        let levels_dir = assets_dir.join("levels");
        if let Ok(rd) = fs::read_dir(&levels_dir) {
            let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !ext.eq_ignore_ascii_case("toml") && !ext.eq_ignore_ascii_case("ron") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if stem == "level_playlist" || seen_ids.contains(stem) {
                    continue;
                }
                let src_test = LevelSource::BlueprintFile(path.clone());
                if let Ok((world, _)) = src_test.compile() {
                    seen_ids.insert(stem.to_string());
                    descriptors.push(LevelDescriptor {
                        id: stem.to_string(),
                        title: world.meta.name.clone(),
                        description: format!("Discovered custom level blueprint '{stem}'"),
                        geometry_mode: world.meta.geometry_mode,
                        music_track: Some("track_aether_ambient_synth".into()),
                        ambience_track: Some(if world.meta.sky.enabled {
                            "ambient_wind_courtyard".into()
                        } else {
                            "ambient_fluorescent_hum".into()
                        }),
                        next_level: None,
                        source: src_test,
                    });
                }
            }
        }

        if descriptors.is_empty() {
            return Ok(Self::builtin_starter());
        }

        Self::from_descriptors(
            playlist.campaign_title,
            assets,
            descriptors,
            Some(&playlist.start_level),
            playlist.auto_advance_on_exit,
        )
    }

    pub fn from_descriptors(
        campaign_title: impl Into<String>,
        assets: AssetRegistry,
        levels: Vec<LevelDescriptor>,
        start_id: Option<&str>,
        auto_advance_on_exit: bool,
    ) -> Result<Self, String> {
        if levels.is_empty() {
            return Err("LevelManager requires at least one LevelDescriptor".into());
        }
        let mut id_to_index = HashMap::with_capacity(levels.len());
        for (i, d) in levels.iter().enumerate() {
            id_to_index.insert(d.id.clone(), i);
        }
        let start_idx = start_id.and_then(|id| id_to_index.get(id).copied()).unwrap_or(0);

        let (world, profile) = levels[start_idx].source.compile()?;
        let mut session = GameSession::new(world, assets.clone(), profile);
        session.hud.level = (start_idx + 1) as u32;
        session.has_level_manager = true;

        let start_level_id = levels[start_idx].id.clone();
        let mut pending_audio = PendingAudioDirectives::default();
        if let Some(m) = &levels[start_idx].music_track {
            pending_audio.music = Some((m.clone(), 0.8));
        }
        if let Some(a) = &levels[start_idx].ambience_track {
            pending_audio.ambience = Some((a.clone(), 0.8));
        }
        pending_audio.level_loaded = Some((levels[start_idx].id.clone(), true));

        let progress = PersistentProgress { current_level_id: start_level_id, ..PersistentProgress::default() };

        let mut mgr = Self {
            campaign_title: campaign_title.into(),
            auto_advance_on_exit,
            auto_respawn_on_caught: true,
            respawn_delay_secs: 2.5,
            respawn_timer: None,
            assets,
            levels,
            id_to_index,
            current_index: start_idx,
            session,
            progress,
            entry_checkpoint: None,
            manual_checkpoint: None,
            world_generation: 1,
            pending_audio,
            messages: BuiltinMessages::default(),
        };
        mgr.entry_checkpoint = Some(mgr.capture_snapshot());
        Ok(mgr)
    }

    /// Register an additional level (blueprint file, inline blueprint, or procedural generator) at runtime.
    pub fn register_level(&mut self, desc: LevelDescriptor) {
        if let Some(&idx) = self.id_to_index.get(&desc.id) {
            self.levels[idx] = desc;
        } else {
            let idx = self.levels.len();
            self.id_to_index.insert(desc.id.clone(), idx);
            self.levels.push(desc);
        }
    }

    pub fn levels(&self) -> &[LevelDescriptor] {
        &self.levels
    }

    /// Set the built-in message table (see [`BuiltinMessages`]) of the current session and of
    /// every session the manager creates from now on (level loads, hot reloads, checkpoint
    /// restores), including the messages the manager itself shows (`level_loaded`,
    /// `level_reloaded`, `checkpoint_restored`).
    pub fn set_messages(&mut self, messages: BuiltinMessages) {
        self.session.messages = messages.clone();
        self.messages = messages;
    }

    /// The built-in message table given to each new session (see [`LevelManager::set_messages`]).
    pub fn messages(&self) -> &BuiltinMessages {
        &self.messages
    }

    pub fn current_index(&self) -> usize {
        self.current_index
    }

    pub fn current_level(&self) -> &LevelDescriptor {
        &self.levels[self.current_index]
    }

    pub fn session(&self) -> &GameSession {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }

    /// The registry every new session of this manager is cloned from: at a level load, a reload
    /// or hot reload ([`LevelManager::reload_current_level`]) and a checkpoint restore in another
    /// level. Material overrides set here reach every such later session. The current session
    /// has its own copy, which respawns and checkpoint restores within the current level keep.
    pub fn assets(&self) -> &AssetRegistry {
        &self.assets
    }

    /// The registry every new session of this manager is cloned from: at a level load, a reload
    /// or hot reload ([`LevelManager::reload_current_level`]) and a checkpoint restore in another
    /// level. Material overrides set here reach every such later session. The current session
    /// has its own copy, which respawns and checkpoint restores within the current level keep
    /// (set an override on both to see it now and keep it).
    pub fn assets_mut(&mut self) -> &mut AssetRegistry {
        &mut self.assets
    }

    pub fn world_generation(&self) -> u64 {
        self.world_generation
    }

    /// Load a registered level by its slug ID, updating GPU generation, checkpoint, and soundtrack directives.
    pub fn load_level(&mut self, id: &str) -> Result<(), String> {
        let &idx = self.id_to_index.get(id).ok_or_else(|| format!("unknown level id '{id}' in LevelManager"))?;
        self.load_index(idx)
    }

    /// Load a registered level by its playlist index (`0..levels.len()`).
    pub fn load_index(&mut self, idx: usize) -> Result<(), String> {
        self.load_index_inner(idx, true)
    }

    fn load_index_inner(&mut self, idx: usize, sync_first: bool) -> Result<(), String> {
        let desc = self.levels.get(idx).ok_or_else(|| format!("level index {idx} out of bounds"))?.clone();
        let (world, profile) = desc.source.compile()?;
        if sync_first {
            // Keep what the player gathered in the level being left.
            self.sync_progress_from_session();
        }
        let mut session = GameSession::new(world, self.assets.clone(), profile);
        session.carry_render_state(&self.session);
        carry_local_players(&self.session, &mut session);
        session.hud.level = (idx + 1) as u32;
        session.has_level_manager = true;
        session.seed_progress(&self.progress.collected_items, &self.progress.completed_quests);
        session.messages = self.messages.clone();
        session.builtin_message(
            "level_loaded",
            &[
                ("index", &(idx + 1).to_string()),
                ("count", &self.levels.len().to_string()),
                ("title", &desc.title),
            ],
            3.2,
        );

        self.current_index = idx;
        session.inherit_sound_registrations(&self.session);
        self.session = session;
        self.respawn_timer = None;
        self.progress.current_level_id = desc.id.clone();
        self.world_generation = self.world_generation.wrapping_add(1);

        if let Some(m) = &desc.music_track {
            self.pending_audio.music = Some((m.clone(), 1.25));
        }
        if let Some(a) = &desc.ambience_track {
            self.pending_audio.ambience = Some((a.clone(), 1.0));
        }
        self.pending_audio.level_loaded = Some((desc.id.clone(), true));
        self.pending_audio.ui_sfx.push("portal_transition".into());
        self.entry_checkpoint = Some(self.capture_snapshot());
        Ok(())
    }

    /// Advance to the current level's `next_level` (or next index in the playlist).
    pub fn load_next_level(&mut self) -> Result<bool, String> {
        let cur_id = self.current_level().id.clone();
        if !self.progress.completed_levels.contains(&cur_id) {
            self.progress.completed_levels.push(cur_id);
        }
        self.progress.levels_cleared += 1;

        if let Some(next_id) = self.current_level().next_level.clone()
            && self.id_to_index.contains_key(&next_id)
        {
            self.load_level(&next_id)?;
            return Ok(true);
        }
        if self.current_index + 1 < self.levels.len() {
            self.load_index(self.current_index + 1)?;
            return Ok(true);
        }
        self.pending_audio.music = Some(("track_victory_horizon_theme".into(), 1.0));
        Ok(false)
    }

    /// Load the previous level in the playlist (wrapping around).
    pub fn load_prev_level(&mut self) -> Result<(), String> {
        let prev = if self.current_index == 0 { self.levels.len() - 1 } else { self.current_index - 1 };
        self.load_index(prev)
    }

    /// Hot-reload the current level directly from its `.toml`/`.ron` source while preserving player pose if valid!
    /// The player keeps their inventory and quest log; the level itself starts fresh.
    pub fn reload_current_level(&mut self) -> Result<(), String> {
        let saved_pose = self.session.player.pose;
        let saved_pitch = self.session.player.pitch;
        let saved_flash = self.session.player.flashlight_on;
        let saved_items = self.session.collected_items.clone();
        let saved_quests = self.session.quests.clone();

        let desc = self.current_level().clone();
        let (world, profile) = desc.source.compile()?;
        let mut session = GameSession::new(world, self.assets.clone(), profile);
        session.carry_render_state(&self.session);
        session.hud.level = (self.current_index + 1) as u32;
        session.has_level_manager = true;
        session.seed_progress(&self.progress.collected_items, &self.progress.completed_quests);
        session.collected_items.extend(saved_items);
        for q in saved_quests {
            if !session.quests.iter().any(|e| e.id == q.id) {
                session.quests.push(q);
            }
        }
        if (saved_pose.cell as usize) < session.world.len() {
            session.player.pose = saved_pose;
            session.player.pitch = saved_pitch;
            session.player.flashlight_on = saved_flash;
            session.player.phys.z = session.world.cell(saved_pose.cell).floor.at(saved_pose.x, saved_pose.y);
        }
        carry_local_players(&self.session, &mut session);
        session.messages = self.messages.clone();
        session.builtin_message("level_reloaded", &[("level", &desc.id)], 2.5);
        session.inherit_sound_registrations(&self.session);
        self.session = session;
        self.respawn_timer = None;
        self.world_generation = self.world_generation.wrapping_add(1);
        self.pending_audio.ui_sfx.push("terminal_chime".into());
        Ok(())
    }

    fn capture_snapshot(&self) -> CheckpointSnapshot {
        CheckpointSnapshot {
            level_id: self.current_level().id.clone(),
            pose: self.session.player.pose,
            pitch: self.session.player.pitch,
            crouched: self.session.player.crouched,
            stamina: self.session.player.stamina,
            battery: self.session.player.battery,
            flashlight_on: self.session.player.flashlight_on,
            progress: self.progress.clone(),
            session: Some(self.session.capture_state()),
        }
    }

    /// Save an explicit user/script checkpoint (`F5`) preserved across level transitions.
    /// Refused (returns `false`, the previous checkpoint stays) unless the session is
    /// `Playing`: a checkpoint taken on the Game Over or Victory screen would bring that
    /// moment back on every respawn.
    pub fn save_checkpoint(&mut self) -> bool {
        self.sync_progress_from_session();
        if self.session.status != GameStatus::Playing {
            return false;
        }
        self.manual_checkpoint = Some(self.capture_snapshot());
        true
    }

    /// Restore the most recent user checkpoint (`F9`, which may be in another level), or the
    /// current level's entry checkpoint when no user checkpoint exists.
    pub fn restore_checkpoint(&mut self) -> Result<bool, String> {
        let Some(cp) = self.manual_checkpoint.clone().or_else(|| self.entry_checkpoint.clone()) else {
            return Ok(false);
        };
        self.apply_checkpoint(cp)
    }

    /// Respawn after death: the user checkpoint if it was saved in the current level, otherwise
    /// the current level's entry checkpoint (never a checkpoint from an earlier level).
    pub fn respawn(&mut self) -> Result<bool, String> {
        let current = self.current_level().id.clone();
        let Some(cp) = self
            .manual_checkpoint
            .clone()
            .filter(|cp| cp.level_id == current)
            .or_else(|| self.entry_checkpoint.clone())
        else {
            return Ok(false);
        };
        self.apply_checkpoint(cp)
    }

    /// Seconds left before the pending automatic respawn, if one is scheduled.
    pub fn respawn_pending(&self) -> Option<f32> {
        self.respawn_timer
    }

    fn apply_checkpoint(&mut self, cp: CheckpointSnapshot) -> Result<bool, String> {
        let live_respawns = self.progress.respawns;
        let live_elapsed = self.progress.campaign_elapsed_secs;
        if cp.level_id != self.current_level().id {
            self.load_level(&cp.level_id)?;
        } else if cp.session.is_none() {
            let desc = self.current_level().clone();
            let (world, profile) = desc.source.compile()?;
            let mut session = GameSession::new(world, self.assets.clone(), profile);
            session.carry_render_state(&self.session);
            carry_local_players(&self.session, &mut session);
            session.hud.level = (self.current_index + 1) as u32;
            session.has_level_manager = true;
            session.inherit_sound_registrations(&self.session);
            self.session = session;
        }
        self.respawn_timer = None;
        if let Some(state) = &cp.session {
            self.session.restore_state(state);
        } else {
            self.session.seed_progress(&cp.progress.collected_items, &cp.progress.completed_quests);
        }
        if (cp.pose.cell as usize) < self.session.world.len() {
            self.session.player.pose = cp.pose;
        }
        self.session.player.pitch = cp.pitch;
        self.session.player.crouched = cp.crouched;
        self.session.player.stamina = cp.stamina;
        self.session.player.battery = cp.battery;
        self.session.player.flashlight_on = cp.flashlight_on;
        self.progress = cp.progress;
        self.progress.respawns = live_respawns + 1;
        self.progress.campaign_elapsed_secs = live_elapsed;
        self.world_generation = self.world_generation.wrapping_add(1);
        // The score re-enters the level's start state, also for a restore in the same level.
        self.pending_audio.level_loaded = Some((self.current_level().id.clone(), false));
        self.session.messages = self.messages.clone();
        self.session.builtin_message("checkpoint_restored", &[], 2.5);
        self.pending_audio.ui_sfx.push("portal_transition".into());
        Ok(true)
    }

    /// Progress mirrors the session: everything the player holds and every completed quest.
    fn sync_progress_from_session(&mut self) {
        self.progress.collected_items.extend(self.session.collected_items.iter().cloned());
        for q in &self.session.quests {
            if q.status == crate::QuestStatus::Completed {
                self.progress.completed_quests.insert(q.id.clone());
            }
        }
    }

    /// Persist campaign progress & inventory to a `.toml` save file.
    pub fn save_progress_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("failed creating save dir: {e}"))?;
        }
        let s = toml::to_string_pretty(&self.progress).map_err(|e| format!("progress serialize error: {e}"))?;
        fs::write(path, s).map_err(|e| format!("failed writing '{}': {e}", path.display()))
    }

    /// Load campaign progress & jump directly to the saved `current_level_id`.
    pub fn load_progress_from_file(&mut self, path: &Path) -> Result<(), String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("failed reading '{}': {e}", path.display()))?;
        let loaded: PersistentProgress = toml::from_str(&raw).map_err(|e| format!("progress parse error: {e}"))?;
        let target = loaded.current_level_id.clone();
        let Some(&idx) = self.id_to_index.get(&target) else {
            return Err(format!("unknown level id '{target}' in LevelManager"));
        };
        let prev_progress = std::mem::replace(&mut self.progress, loaded);
        if let Err(err) = self.load_index_inner(idx, false) {
            self.progress = prev_progress;
            return Err(err);
        }
        Ok(())
    }

    /// Validate every registered level in this `LevelManager` and return `(level_id, Report)` pairs.
    pub fn validate_all_levels(&self) -> Vec<(String, Result<Report, String>)> {
        self.levels
            .iter()
            .map(|d| {
                let res = d.source.compile().map(|(w, _)| validate(&w));
                (d.id.clone(), res)
            })
            .collect()
    }

    /// Process gameplay events emitted by `session.step` (inventory collection, rules audio/level requests, exit progression, respawn).
    ///
    /// Call it every frame, also while the session shows Game Over: an automatic respawn
    /// (`auto_respawn_on_caught`) happens `respawn_delay_secs` after the player was caught.
    pub fn process_events(&mut self, events: &[GameEvent], dt: f32) {
        self.progress.campaign_elapsed_secs += dt.max(0.0);
        let mut reached_exit = false;
        let mut player_caught = false;

        // Drain audio & level requests emitted by declarative rules or explosions in `GameSession`
        if let Some(track) = self.session.queued_music.take() {
            self.pending_audio.music = Some((track, 1.0));
        }
        if let Some(amb) = self.session.queued_ambience.take() {
            self.pending_audio.ambience = Some((amb, 1.0));
        }
        for sfx in self.session.queued_sfx.drain(..) {
            self.pending_audio.ui_sfx.push(sfx);
        }
        self.pending_audio.positional_sfx.append(&mut self.session.queued_positional_sfx);
        self.pending_audio.score_commands.append(&mut self.session.audio.commands);
        self.pending_audio.score_events.append(&mut self.session.audio.events);
        for sound in self.session.audio.take_pending_sounds() {
            queue_pending_sound(&mut self.pending_audio.sounds, sound);
        }
        // One inventory rule: progress records exactly what the session says the player holds.
        self.sync_progress_from_session();
        if self.session.queued_checkpoint {
            self.session.queued_checkpoint = false;
            self.save_checkpoint();
        }
        let queued_jump = self.session.queued_load_level.take();

        for ev in events {
            match ev {
                GameEvent::ActorInteracted { actor_id, tag } => {
                    self.progress.interacted_actors.insert(actor_id.clone());
                    if self.session.collected_items.contains(actor_id)
                        || tag
                            .as_deref()
                            .is_some_and(|t| matches!(t, "pickup" | "loot" | "relic" | "keycard" | "objective_beacon"))
                    {
                        self.pending_audio.ui_sfx.push("powerup_collect".into());
                    }
                }
                GameEvent::NpcTalked { npc_id } => {
                    self.progress.talked_npcs.insert(npc_id.clone());
                }
                GameEvent::QuestCompleted { quest_id } => {
                    self.progress.completed_quests.insert(quest_id.clone());
                }
                GameEvent::PortalMirrored { .. } => {
                    self.pending_audio.ui_sfx.push("mirror_chirality_flip".into());
                }
                GameEvent::ExitReached { .. } => reached_exit = true,
                GameEvent::PlayerCaught { .. } => player_caught = true,
                _ => {}
            }
        }

        if let Some(target_id) = queued_jump {
            let _ = self.load_level(&target_id);
        } else if reached_exit && self.auto_advance_on_exit {
            let _ = self.load_next_level();
        } else if player_caught
            && self.auto_respawn_on_caught
            && self.respawn_timer.is_none()
            // With `GameSession::death_ends_game` off the session keeps playing and the game
            // runs its own death flow: no automatic checkpoint restore behind its back.
            && self.session.death_ends_game
        {
            // Leave the Game Over screen up for a moment before respawning.
            self.respawn_timer = Some(self.respawn_delay_secs.max(0.0));
        } else if let Some(t) = self.respawn_timer.as_mut() {
            *t -= dt.max(0.0);
        }
        if self.respawn_timer.is_some_and(|t| t <= 0.0) {
            self.respawn_timer = None;
            let _ = self.respawn();
        }
    }

    /// Flush any queued soundtrack crossfades, ambient beds, UI sounds and score work (level
    /// state, music-state requests, parameters, stingers, game-event sounds, bindings,
    /// emitters) into an [`AudioCenter`].
    pub fn flush_audio_center(&mut self, audio_center: &mut AudioCenter) {
        let inputs = audio_frame_inputs_from_center(&self.session, audio_center);
        self.flush_audio_center_with(audio_center, &inputs);
    }

    fn flush_audio_center_with(&mut self, audio_center: &mut AudioCenter, inputs: &AudioFrameInputs) {
        // Score work taken from the session before a level change: applied before the new
        // level's start state, which wins when the level configures one.
        // Sounds made in memory (taken earlier, then this frame's) are registered before
        // anything plays.
        register_pending_sounds(audio_center, std::mem::take(&mut self.pending_audio.sounds));
        apply_pending_sounds(&mut self.session, audio_center);
        let mut commands = std::mem::take(&mut self.pending_audio.score_commands);
        let mut events = std::mem::take(&mut self.pending_audio.score_events);
        if let Some((level, keep_carried_state)) = self.pending_audio.level_loaded.take() {
            audio_center.on_level_loaded_with(&level, keep_carried_state, |ac| {
                apply_audio_queue(ac, &commands, &events);
            });
            commands.clear();
            events.clear();
        }
        if let Some((track, fade)) = self.pending_audio.music.take() {
            audio_center.play_music(&track, fade);
        }
        if let Some((amb, fade)) = self.pending_audio.ambience.take() {
            audio_center.set_ambience(&amb, fade);
        }
        for sfx in self.pending_audio.ui_sfx.drain(..) {
            audio_center.play_ui(&sfx, 1.0);
        }
        for p in self.pending_audio.positional_sfx.drain(..) {
            audio_center.play_sfx_pitched(&p.slug, p.pan, p.distance, p.gain, p.pitch);
        }
        // Score work of this frame (and, without a level change, what was taken earlier).
        commands.append(&mut self.session.audio.commands);
        events.append(&mut self.session.audio.events);
        apply_audio_live(&self.session, audio_center, inputs);
        apply_audio_queue(audio_center, &commands, &events);
    }

    /// Flush queued audio directives directly into a live [`AudioEngine`]. Bindings and
    /// emitters are evaluated before the audio lock is taken.
    pub fn flush_audio_engine(&mut self, engine: &AudioEngine) {
        let inputs = audio_frame_inputs(&self.session, engine);
        engine.with_center(|ac| {
            self.flush_audio_center_with(ac, &inputs);
        });
    }
}

/// Complete multi-level game driven by [`LevelManager`] + [`AudioCenter`] out of the box!
pub struct ManagedGame {
    pub manager: LevelManager,
}

impl ManagedGame {
    pub fn new(manager: LevelManager) -> Self {
        Self { manager }
    }

    pub fn from_assets_or_builtin(assets_dir: &Path) -> Self {
        let manager = if assets_dir.is_dir() {
            LevelManager::load_from_dir(assets_dir).unwrap_or_else(|_| LevelManager::builtin_starter())
        } else {
            LevelManager::builtin_starter()
        };
        Self { manager }
    }
}

impl ManifoldGame for ManagedGame {
    fn title(&self) -> &str {
        &self.manager.current_level().title
    }

    fn session(&self) -> &GameSession {
        self.manager.session()
    }

    fn session_mut(&mut self) -> &mut GameSession {
        self.manager.session_mut()
    }

    fn on_tick(&mut self, events: &[GameEvent], dt: f32) {
        self.manager.process_events(events, dt);
    }

    fn world_generation(&self) -> u64 {
        self.manager.world_generation()
    }

    fn sync_audio(&mut self, audio: &AudioEngine) {
        self.manager.flush_audio_engine(audio);
    }

    fn level_manager(&self) -> Option<&LevelManager> {
        Some(&self.manager)
    }

    fn level_manager_mut(&mut self) -> Option<&mut LevelManager> {
        Some(&mut self.manager)
    }
}

/// Local multiplayer: a new session for a level starts with as many guests as the session it
/// replaces, standing next to its player 0 (fresh, with the default loadout, like player 0),
/// and every player's view settings ([`CharacterController::view`](crate::CharacterController::view);
/// a third-person camera starts fully out) and avatar
/// ([`CharacterController::avatar`](crate::CharacterController::avatar)).
fn carry_local_players(old: &GameSession, new: &mut GameSession) {
    for i in 1..=old.guests.len() {
        let spawn = new.default_guest_spawn(i);
        if new.add_guest(spawn).is_err() {
            break;
        }
    }
    for i in 0..old.player_count().min(new.player_count()) {
        new.player_mut(i).view = old.player(i).view;
        new.player_mut(i).avatar = old.player(i).avatar.clone();
    }
}

#[cfg(test)]
mod pending_sound_queue {
    use super::*;
    use manifold_audio::{AudioBus, AudioClip};

    /// A level manager driven by `process_events` without an audio flush (a headless loop) keeps
    /// one queued registration per slug, as the session does (#82).
    #[test]
    fn re_registering_a_slug_every_frame_does_not_grow_the_queue() {
        let bp = LevelBlueprint::from_toml_str(
            "name = \"a\"\ngeometry_mode = \"euclidean\"\n[spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
             [[rooms]]\nid = \"r\"\nwidth = 3\ndepth = 1\n",
        )
        .unwrap();
        let desc = LevelDescriptor {
            id: "a".into(),
            title: "a".into(),
            description: String::new(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: None,
            ambience_track: None,
            next_level: None,
            source: LevelSource::InlineBlueprint(Box::new(bp)),
        };
        let mut mgr =
            LevelManager::from_descriptors("test", AssetRegistry::builtin_starter(), vec![desc], Some("a"), true)
                .expect("the level compiles");
        let clip = |v: f32| AudioClip::from_mono(vec![v; 64], 22_050);
        for frame in 0..10 {
            mgr.session_mut().register_sound("engine_note", clip(0.1 + frame as f32 * 0.01), AudioBus::Sfx, true);
            mgr.session_mut().register_sound("horn", clip(0.2), AudioBus::Sfx, false);
            mgr.process_events(&[], 1.0 / 60.0);
        }
        let queued = &mgr.pending_audio.sounds;
        assert_eq!(queued.len(), 2, "{} queued registrations", queued.len());
        let first = format!("{:?}", queued[0]);
        assert!(first.contains("\"engine_note\"") && first.contains("0.19"), "the newest engine note is kept: {first}");
        assert!(format!("{:?}", queued[1]).contains("\"horn\""));
    }
}

#[cfg(test)]
mod progress_persistence {
    use super::*;
    use crate::{QuestEntry, QuestStatus};

    fn make_level_desc(id: &str) -> LevelDescriptor {
        let bp = LevelBlueprint::from_toml_str(&format!(
            "name = \"{id}\"\ngeometry_mode = \"euclidean\"\n[spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
             [[rooms]]\nid = \"r\"\nwidth = 2\ndepth = 1\n"
        ))
        .unwrap();
        LevelDescriptor {
            id: id.into(),
            title: id.into(),
            description: String::new(),
            geometry_mode: GeometryMode::Euclidean,
            music_track: None,
            ambience_track: None,
            next_level: None,
            source: LevelSource::InlineBlueprint(Box::new(bp)),
        }
    }

    #[test]
    fn load_progress_does_not_leak_abandoned_session_items_or_quests() {
        let mut mgr = LevelManager::from_descriptors(
            "test",
            AssetRegistry::empty(),
            vec![make_level_desc("a"), make_level_desc("b")],
            Some("a"),
            true,
        )
        .expect("levels compile");

        mgr.session_mut().collected_items.insert("old_key".into());
        mgr.session_mut().quests.push(QuestEntry {
            id: "old_quest".into(),
            title: "Old".into(),
            objective: "Done".into(),
            status: QuestStatus::Completed,
            reward_item: None,
        });
        mgr.process_events(&[], 0.0);

        let save_path =
            std::env::temp_dir().join(format!("manifold_load_progress_no_leak_{}.toml", std::process::id()));
        mgr.save_progress_to_file(&save_path).expect("save progress");

        // Advance to level b and collect items/quests that do not exist in the older save file.
        mgr.load_level("b").expect("load b");
        mgr.session_mut().collected_items.insert("later_item".into());
        mgr.session_mut().quests.push(QuestEntry {
            id: "later_quest".into(),
            title: "Later".into(),
            objective: "Done".into(),
            status: QuestStatus::Completed,
            reward_item: None,
        });

        let load_res = mgr.load_progress_from_file(&save_path);
        let _ = fs::remove_file(&save_path);
        load_res.expect("load saved progress");

        assert_eq!(mgr.current_level().id, "a");
        assert!(mgr.progress.collected_items.contains("old_key"));
        assert!(!mgr.progress.collected_items.contains("later_item"));
        assert!(!mgr.session().collected_items.contains("later_item"));
        assert!(mgr.progress.completed_quests.contains("old_quest"));
        assert!(!mgr.progress.completed_quests.contains("later_quest"));
        assert!(!mgr.session().quests.iter().any(|q| q.id == "later_quest"));

        // Loading a save targeting an unregistered level fails without clobbering current progress.
        let bad_path =
            std::env::temp_dir().join(format!("manifold_load_progress_missing_level_{}.toml", std::process::id()));
        let bad_progress = PersistentProgress { current_level_id: "missing".into(), ..PersistentProgress::default() };
        fs::write(&bad_path, toml::to_string_pretty(&bad_progress).unwrap()).unwrap();
        let bad_res = mgr.load_progress_from_file(&bad_path);
        let _ = fs::remove_file(&bad_path);
        assert!(bad_res.is_err());
        assert_eq!(mgr.progress.current_level_id, "a");
        assert!(mgr.progress.collected_items.contains("old_key"));
    }
}
