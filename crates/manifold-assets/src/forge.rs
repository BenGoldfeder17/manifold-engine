//! # Universal Asset Forge (`manifold-assets::forge`)
//!
//! Makes creating **any kind of new asset** in Manifold Engine effortless for both humans and LLMs —
//! either via a 1-line CLI command (`manifold asset new ...` / `manifold asset import ...`) or by
//! writing/editing a tiny, human-readable `.toml` recipe in `assets/recipes/`:
//!
//! 1. **3D Models (`.toml` -> `.glb`)**: Compose arbitrary articulated, animated 3D models from
//!    high-level primitives (`box`, `cylinder`, `cone`, `frustum`, `sphere`, `torus`, `crystal`,
//!    `pyramid`, `capsule`) with hierarchical nodes, hex/named colors, PBR roughness/emissive,
//!    and built-in TRS animations (`spin_z`, `spin_x`, `spin_y`, `bob_z`, `head_look`, `sway_x`).
//! 2. **PBR Materials & Textures (`.toml` or `.png`/`.jpg` -> seamless `256x256` Albedo/Normal/ORM)**:
//!    Generate tileable multi-channel PBR maps from 12 procedural patterns OR convert any single
//!    photo/image into seamless Albedo + Sobel Tangent Normal + ORM maps, with optional 1-flag
//!    GPU material slot override (`assets/textures/custom/`).
//! 3. **Audio SFX & Ambience (`.toml` -> `.wav`)**: Parametric procedural synthesizer with 10
//!    curated presets (`laser`, `explosion`, `jump`, `chime`, `footstep`, `portal`, `impact`,
//!    `whoosh`, `voice`, `ambient`) + automatic `audio_center.toml` registration.
//! 4. **Music Tracks (`.toml` -> stereo `.wav`)**: Parametric chord/arp/bass/pad/drum sequencer
//!    with 8 genre moods (`synthwave`, `ambient`, `zen`, `dungeon`, `boss`, `classical`, `cyber`,
//!    `ocean`) + automatic `audio_center.toml` registration.
//! 5. **NPC Blueprints (`assets/npcs/<slug>.toml`)**: Declarative NPC with branching dialogue,
//!    optional quest hook, and optional auto-generated custom animated `.glb` rig.
//! 6. **Sky & Atmosphere Presets (`assets/environments/<slug>.toml`)**: Curated sky, sun, fog &
//!    `PostProfile` generator across 8 lighting moods.
//! 7. **Playable Level Blueprints (`assets/levels/<slug>.toml`)**: Validated Euclidean, Hybrid,
//!    or Non-Euclidean starter worlds automatically registered in `level_playlist.toml`.

use crate::catalog_io;
use crate::gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder,
};
use crate::materials::{MaterialAssetDef, builtin_material_defs};
use crate::math::{
    QUAT_IDENTITY, mat4_from_trs, mat4_mul, mat4_transform_point, normalize3, quat_from_axis_angle, quat_mul,
};
pub use crate::recipe_anim::{MESH_INTERPOLATIONS, MeshClipRecipe, MeshTrackRecipe};
use crate::starter::{
    AssetManifest, AudioManifestEntry, EnvironmentManifestEntry, EnvironmentPreset, LevelManifestEntry,
    MaterialManifestEntry, MeshManifestEntry,
};
use crate::starter_ext::{NpcTemplateAsset, NpcTemplateManifestEntry};
use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenterCatalog, encode_stereo_music_wav_22khz};
use manifold_core::blueprint::{
    BlueprintActorDef, BlueprintConstraintDef, BlueprintForceFieldDef, BlueprintLightDef, BlueprintNpcDef,
    CardinalSide, ConnectionBlueprint, ExitBlueprint, LevelBlueprint, RoomBlueprint, RoomPoseBlueprint,
    ShowcaseBlueprint,
};
use manifold_core::validate::validate;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, ConstraintKind, DialogueChoiceDef, DialogueNodeDef, EdgeKind, EventRuleDef, ForceFieldKind,
    GeometryMode, NpcBehavior, NpcDisposition, NpcRole, RuleAction, RuleCondition, SkySettings,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};

// ============================================================================
// COLOR & SLUG HELPERS
// ============================================================================

/// Sanitize a user/LLM asset name into a safe lowercase `snake_case` slug.
pub fn sanitize_slug(raw: &str) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '_' || ch == '-' || ch == ' ') && !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        return Err(format!("invalid asset slug '{raw}': must contain letters or digits"));
    }
    if is_windows_reserved_name(&out) {
        return Err(format!(
            "invalid asset slug '{raw}': '{out}' is a reserved device name on Windows (CON, PRN, AUX, NUL, COM0-9, LPT0-9) and cannot be used as a file name"
        ));
    }
    Ok(out)
}

/// `true` for the Windows device names that cannot be used as a file stem (`con.glb` opens the console).
pub fn is_windows_reserved_name(stem: &str) -> bool {
    let s = stem.to_ascii_lowercase();
    if matches!(s.as_str(), "con" | "prn" | "aux" | "nul") {
        return true;
    }
    (s.len() == 4) && (s.starts_with("com") || s.starts_with("lpt")) && s.as_bytes()[3].is_ascii_digit()
}

// ============================================================================
// NAME VALIDATION (templates, patterns, presets, moods, ...) & BUILT-IN COLLISIONS
// ============================================================================

/// Accepted `--template` names for [`mesh_recipe_from_template`] (aliases included).
pub const MESH_TEMPLATES: &[&str] = &[
    "prop",
    "device",
    "npc",
    "character",
    "humanoid",
    "vehicle",
    "craft",
    "ship",
    "weapon",
    "blade",
    "gear",
    "tree",
    "plant",
    "flora",
    "crystal",
    "gem",
    "artifact",
    "pillar",
    "column",
    "arch",
    "creature",
    "pet",
    "beast",
];
/// Accepted material `pattern` names (aliases included).
pub const MATERIAL_PATTERNS: &[&str] = &[
    "hex", "brick", "marble", "wood", "planks", "metal", "neon", "circuit", "checker", "tiles", "weave", "water",
    "organic", "stone",
];
/// Accepted SFX `--preset` names (aliases included).
pub const SFX_PRESETS: &[&str] = &[
    "laser",
    "plasma",
    "zap",
    "explosion",
    "boom",
    "blast",
    "jump",
    "boing",
    "bounce",
    "chime",
    "ui",
    "pickup",
    "footstep",
    "step",
    "portal",
    "warp",
    "magic",
    "impact",
    "hit",
    "smash",
    "whoosh",
    "wind",
    "swipe",
    "voice",
    "npc",
    "talk",
    "ambient",
    "drone",
    "loop",
    "custom",
];
/// Accepted SFX recipe `waveform` names.
pub const SFX_WAVEFORMS: &[&str] = &["sine", "square", "saw", "triangle", "noise", "bell"];
/// Accepted SFX recipe `bus` names.
pub const SFX_BUSES: &[&str] = &["sfx", "ui", "ambience", "music"];
/// Accepted music `--mood` names (aliases included).
pub const MUSIC_MOODS: &[&str] = &[
    "synthwave",
    "retrowave",
    "ambient",
    "space",
    "zen",
    "sakura",
    "garden",
    "dungeon",
    "dark",
    "fantasy",
    "boss",
    "action",
    "combat",
    "classical",
    "museum",
    "cyber",
    "neon",
    "ocean",
    "desert",
];
/// Accepted music recipe `scale` names.
pub const MUSIC_SCALES: &[&str] = &["minor", "major", "pentatonic", "phrygian", "dorian", "hijaz"];
/// Accepted sky `--mood` names (aliases included).
pub const SKY_MOODS: &[&str] = &[
    "sunset",
    "golden",
    "cyberpunk",
    "neon",
    "arctic",
    "polar",
    "zen",
    "sakura",
    "volcanic",
    "lava",
    "space",
    "nebula",
    "noir",
    "retro",
    "tropical",
    "noon",
];
/// Accepted level `--mode` names (aliases included).
pub const LEVEL_MODES: &[&str] = &["euclidean", "hybrid", "non_euclidean", "noneuclidean", "mobius"];
/// Accepted level `--theme` names (aliases included).
pub const LEVEL_THEMES: &[&str] = &[
    "scifi",
    "reactor",
    "zen",
    "garden",
    "dungeon",
    "fantasy",
    "physics",
    "lab",
    "marble",
    "museum",
    "arctic",
    "ice",
    "backrooms",
    "liminal",
];
/// Accepted NPC `--role` names (aliases included).
pub const NPC_ROLES: &[&str] = &[
    "quest_giver",
    "questgiver",
    "merchant",
    "vendor",
    "guard",
    "knight",
    "companion",
    "ally",
    "scholar",
    "scientist",
    "villager",
    "patrol",
    "hostile",
    "enemy",
];
/// Accepted NPC `--behavior` names (aliases included).
pub const NPC_BEHAVIORS: &[&str] = &[
    "idle",
    "follow",
    "follow_player",
    "patrol",
    "wander",
    "guard",
    "guard_post",
    "flee",
    "chase",
    "chase_hostile",
    "ranged",
    "critter",
];

/// Normalise `value` (trimmed, lowercase) and require it to be one of `valid`; the error lists
/// every accepted name.
pub fn choose(kind: &str, value: &str, valid: &[&str]) -> Result<String, String> {
    let v = value.trim().to_ascii_lowercase();
    if valid.contains(&v.as_str()) {
        Ok(v)
    } else {
        Err(format!("unknown {kind} '{value}' (valid: {})", valid.join(", ")))
    }
}

/// Kinds of built-in Starter Content that a forged asset can collide with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinKind {
    Mesh,
    Material,
    Audio,
    Environment,
    NpcTemplate,
    Level,
}

impl BuiltinKind {
    fn label(self) -> &'static str {
        match self {
            BuiltinKind::Mesh => "3D mesh",
            BuiltinKind::Material => "PBR material",
            BuiltinKind::Audio => "audio clip",
            BuiltinKind::Environment => "sky/environment preset",
            BuiltinKind::NpcTemplate => "NPC template",
            BuiltinKind::Level => "level",
        }
    }
}

/// Ids of the built-in Starter Content of `kind` (sorted, computed once).
pub fn builtin_ids(kind: BuiltinKind) -> &'static [String] {
    use std::sync::OnceLock;
    static MESH: OnceLock<Vec<String>> = OnceLock::new();
    static MAT: OnceLock<Vec<String>> = OnceLock::new();
    static AUDIO: OnceLock<Vec<String>> = OnceLock::new();
    static ENV: OnceLock<Vec<String>> = OnceLock::new();
    static NPC: OnceLock<Vec<String>> = OnceLock::new();
    static LEVEL: OnceLock<Vec<String>> = OnceLock::new();
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    match kind {
        BuiltinKind::Mesh => {
            MESH.get_or_init(|| sorted(crate::mesh_catalog::builtin_mesh_catalog().into_iter().map(|m| m.id).collect()))
        }
        BuiltinKind::Material => MAT
            .get_or_init(|| sorted(manifold_core::consts::mat::ALL_NAMES.iter().map(|(s, _)| s.to_string()).collect())),
        BuiltinKind::Audio => {
            AUDIO.get_or_init(|| sorted(AudioCenterCatalog::default().entries.into_iter().map(|e| e.id).collect()))
        }
        BuiltinKind::Environment => ENV
            .get_or_init(|| sorted(crate::starter::builtin_environment_presets().into_iter().map(|e| e.id).collect())),
        BuiltinKind::NpcTemplate => NPC.get_or_init(|| {
            let mut v: Vec<String> = crate::starter_ext::builtin_npc_templates().into_iter().map(|n| n.id).collect();
            v.extend(crate::starter_mega::mega_npc_templates().into_iter().map(|n| n.id));
            sorted(v)
        }),
        BuiltinKind::Level => {
            LEVEL.get_or_init(|| sorted(catalog_io::PlaylistFile::builtin().levels.into_iter().map(|l| l.id).collect()))
        }
    }
}

/// `true` when `id` names a built-in asset of `kind`.
pub fn is_builtin_id(kind: BuiltinKind, id: &str) -> bool {
    builtin_ids(kind).binary_search_by(|s| s.as_str().cmp(id)).is_ok()
}

/// Refuse to create an asset whose id replaces a built-in one, unless `force` is set.
pub fn check_builtin_collision(kind: BuiltinKind, id: &str, force: bool) -> Result<(), String> {
    if !force && is_builtin_id(kind, id) {
        return Err(format!(
            "'{id}' is a built-in {}; creating it would replace the Starter Content asset. Pick another name, or pass --force to replace it on purpose",
            kind.label()
        ));
    }
    Ok(())
}

/// Parse a flexible color string (`"#RRGGBB"`, `"#RRGGBBAA"`, `"r,g,b"`, or friendly CSS/material
/// color names like `"cyan"`, `"gold"`, `"obsidian"`, `"emerald"`, `"crimson"`, `"steel"`, etc.)
/// into linear-ish RGBA `[0..1]`.
pub fn parse_color(spec: &str) -> Result<[f32; 4], String> {
    let s = spec.trim();
    if let Some(hex) = s.strip_prefix('#') {
        let bytes = match hex.len() {
            3 => {
                let r = u8::from_str_radix(&hex[0..1], 16).map_err(|_| bad_color(spec))? * 17;
                let g = u8::from_str_radix(&hex[1..2], 16).map_err(|_| bad_color(spec))? * 17;
                let b = u8::from_str_radix(&hex[2..3], 16).map_err(|_| bad_color(spec))? * 17;
                [r, g, b, 255]
            }
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| bad_color(spec))?;
                let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| bad_color(spec))?;
                let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| bad_color(spec))?;
                [r, g, b, 255]
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| bad_color(spec))?;
                let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| bad_color(spec))?;
                let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| bad_color(spec))?;
                let a = u8::from_str_radix(&hex[6..8], 16).map_err(|_| bad_color(spec))?;
                [r, g, b, a]
            }
            _ => return Err(bad_color(spec)),
        };
        return Ok([
            bytes[0] as f32 / 255.0,
            bytes[1] as f32 / 255.0,
            bytes[2] as f32 / 255.0,
            bytes[3] as f32 / 255.0,
        ]);
    }
    if s.contains(',') {
        let parts: Vec<f32> = s
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| bad_color(spec))?;
        if parts.len() == 3 {
            let scale = if parts.iter().any(|&v| v > 1.0) { 255.0 } else { 1.0 };
            return Ok([
                (parts[0] / scale).clamp(0.0, 1.0),
                (parts[1] / scale).clamp(0.0, 1.0),
                (parts[2] / scale).clamp(0.0, 1.0),
                1.0,
            ]);
        }
        if parts.len() == 4 {
            let scale = if parts.iter().any(|&v| v > 1.0) { 255.0 } else { 1.0 };
            return Ok([
                (parts[0] / scale).clamp(0.0, 1.0),
                (parts[1] / scale).clamp(0.0, 1.0),
                (parts[2] / scale).clamp(0.0, 1.0),
                (parts[3] / scale).clamp(0.0, 1.0),
            ]);
        }
    }
    let named = match s.to_ascii_lowercase().as_str() {
        "white" | "ivory" => [0.92, 0.93, 0.95, 1.0],
        "black" | "obsidian" => [0.09, 0.10, 0.12, 1.0],
        "gray" | "grey" | "stone" => [0.52, 0.54, 0.58, 1.0],
        "steel" | "silver" | "chrome" => [0.74, 0.78, 0.84, 1.0],
        "slate" | "gunmetal" => [0.24, 0.28, 0.34, 1.0],
        "red" | "crimson" | "ruby" => [0.84, 0.18, 0.22, 1.0],
        "orange" | "amber" | "copper" => [0.94, 0.56, 0.16, 1.0],
        "yellow" | "gold" | "brass" => [0.95, 0.78, 0.24, 1.0],
        "green" | "emerald" | "jade" => [0.16, 0.76, 0.44, 1.0],
        "teal" | "turquoise" => [0.14, 0.74, 0.72, 1.0],
        "cyan" | "sky" | "ice" => [0.22, 0.80, 0.98, 1.0],
        "blue" | "cobalt" | "sapphire" => [0.18, 0.42, 0.88, 1.0],
        "indigo" | "navy" => [0.16, 0.22, 0.52, 1.0],
        "purple" | "violet" | "amethyst" => [0.58, 0.28, 0.92, 1.0],
        "magenta" | "pink" | "sakura" => [0.94, 0.42, 0.72, 1.0],
        "brown" | "wood" | "oak" | "walnut" => [0.46, 0.30, 0.18, 1.0],
        "sand" | "limestone" | "tan" => [0.82, 0.75, 0.60, 1.0],
        _ => return Err(bad_color(spec)),
    };
    Ok(named)
}

fn bad_color(spec: &str) -> String {
    format!(
        "invalid color '{spec}' (use #RRGGBB, #RGB, r,g,b, or a name like cyan/gold/crimson/emerald/steel/obsidian)"
    )
}

fn rgb_u8(c: [f32; 4]) -> [u8; 3] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn title_case(slug: &str) -> String {
    slug.split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut ch = w.chars();
            match ch.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), ch.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// ============================================================================
// 1. DECLARATIVE 3D MESH RECIPE (`.toml` -> `.glb`)
// ============================================================================

/// Accepted node `anim` names in mesh recipes (aliases included).
pub const MESH_ANIMS: &[&str] = &[
    "none",
    "spin",
    "spin_z",
    "spin_x",
    "spin_y",
    "bob",
    "bob_z",
    "look",
    "head_look",
    "sway",
    "sway_x",
];
/// Accepted part `shape` names in mesh recipes (aliases included).
pub const MESH_SHAPES: &[&str] = &[
    "box",
    "cube",
    "cylinder",
    "cyl",
    "cone",
    "frustum",
    "taper",
    "sphere",
    "orb",
    "torus",
    "ring",
    "crystal",
    "diamond",
    "octahedron",
    "pyramid",
    "capsule",
    "beam",
    "pipe",
    "wire",
    "line",
];

/// One node (joint) of a mesh recipe: a rest transform relative to its parent, and optionally a
/// preset animation. Parts attached to the node (`node = "<name>"`) are in the node's space, so
/// they move, turn and scale with it and with its parents. Build one in code with
/// `MeshNodeRecipe { name: "arm".into(), ..Default::default() }`, so later fields keep it compiling.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshNodeRecipe {
    pub name: String,
    /// Parent node name (`"root"` when omitted). It must be `root` or a node declared earlier.
    #[serde(default)]
    pub parent: Option<String>,
    /// Rest position of the node's origin, in its parent's space. It, `anim_duration` and
    /// `anim_amplitude` must be finite numbers (else an error).
    #[serde(default)]
    pub position: [f32; 3],
    /// Rest rotation as Euler angles in degrees: about X, then Y, then Z, about the parent's
    /// axes ([`crate::math::quat_from_euler_deg`]). The node turns about its own origin
    /// (`position`). Give this or `rotation_quat`, not both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<[f32; 3]>,
    /// Rest rotation as a quaternion `[x, y, z, w]` (normalised; all zero is an error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_quat: Option<[f32; 4]>,
    /// Rest scale per axis (finite and not zero; default `[1, 1, 1]`). A negative component
    /// mirrors the node's parts and children across that axis (a right arm from a left one);
    /// their surfaces still face out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f32; 3]>,
    /// Animation mode: `"none"`, `"spin_z"`, `"spin_x"`, `"spin_y"`, `"bob_z"`, `"head_look"`, `"sway_x"`.
    /// The presets of all nodes form one clip called `"default"` (clip 0) and start from the
    /// node's rest transform: a spinning node with a rest rotation spins about its own turned
    /// axis. Named clips with keyframes are `[[clips]]` ([`MeshClipRecipe`]).
    #[serde(default = "default_anim_none")]
    pub anim: String,
    /// Seconds per cycle. All animated nodes of a recipe share one clip as long as the longest
    /// cycle; a shorter cycle is repeated a whole number of times within it (its period becomes
    /// `longest / round(longest / anim_duration)`), so no node ever stops.
    #[serde(default = "default_anim_duration")]
    pub anim_duration: f32,
    #[serde(default = "default_anim_amp")]
    pub anim_amplitude: f32,
}

impl Default for MeshNodeRecipe {
    /// A node with the TOML defaults: no name, child of `root` at its origin, no rotation or
    /// scale, `anim = "none"` (duration 3 s, amplitude 0.08).
    fn default() -> Self {
        Self {
            name: String::new(),
            parent: None,
            position: [0.0; 3],
            rotation: None,
            rotation_quat: None,
            scale: None,
            anim: default_anim_none(),
            anim_duration: default_anim_duration(),
            anim_amplitude: default_anim_amp(),
        }
    }
}

fn default_anim_none() -> String {
    "none".into()
}
fn default_anim_duration() -> f32 {
    3.0
}
fn default_anim_amp() -> f32 {
    0.08
}
fn default_root_node() -> String {
    "root".into()
}
fn default_shape_box() -> String {
    "box".into()
}
fn default_part_color() -> String {
    "#cbd5e1".into()
}
fn default_roughness() -> f32 {
    0.45
}
fn default_axis_z() -> String {
    "z".into()
}
fn default_target_height() -> f32 {
    0.90
}
fn default_custom_cat() -> String {
    "custom".into()
}

/// One primitive of a mesh recipe. Build one in code with
/// `MeshPartRecipe { shape: "cone".into(), ..Default::default() }`, so later fields keep it compiling.
///
/// Triangles per shape (`n` = `sides`): box 12; cylinder and frustum `2n` plus `n - 2` per cap;
/// cone and pyramid `n` plus `n - 2` for the base; sphere `2n * (rings - 1)`; crystal `2n`;
/// capsule `2n + 2n * (2 * rings - 1)`; torus `2n * minor_sides`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshPartRecipe {
    /// Primitive shape: `"box"`, `"cylinder"`, `"cone"`, `"frustum"`, `"sphere"`, `"torus"`, `"crystal"`, `"pyramid"`, `"capsule"`, `"wire"`, `"line"`.
    #[serde(default = "default_shape_box")]
    pub shape: String,
    #[serde(default = "default_root_node")]
    pub node: String,
    /// Anchor position: bottom-center `[cx, cy, z0]` for box/cylinder/cone/frustum/crystal/pyramid,
    /// center `[cx, cy, cz]` for sphere/torus and for a cylinder with `axis = "x"` or `"y"`, start
    /// point for capsule, one corner for a box given by `pos` + `pos2`.
    ///
    /// Like every coordinate of a part (`pos2`, `min`, `max`, `pivot`), it is in the space of the
    /// part's `node`: relative to that node's origin and turned and scaled with it, not relative
    /// to the model's origin.
    #[serde(default)]
    pub pos: [f32; 3],
    /// End point for `"capsule"`; for `"box"`, the corner opposite `pos` (the box spans `pos..pos2`).
    #[serde(default)]
    pub pos2: Option<[f32; 3]>,
    /// Explicit AABB minimum for `"box"`. With `max` (or `pos` with `pos2`) the corners may come
    /// in either order; they must differ on at least two axes (a flat box is a two-sided plane).
    #[serde(default)]
    pub min: Option<[f32; 3]>,
    /// Explicit AABB maximum for `"box"`.
    #[serde(default)]
    pub max: Option<[f32; 3]>,
    /// Dimensions: `[wx, wy, height]` for box/pyramid/crystal; `[r0, r1, height]` for frustum;
    /// `[radius, _, height]` for cylinder/cone; `[major_r, minor_r, _]` for torus.
    #[serde(default)]
    pub size: [f32; 3],
    /// Radius (torus: of the ring). When given it must be a positive number, else an error;
    /// without it `size` or the shape's default is used.
    #[serde(default)]
    pub radius: Option<f32>,
    /// Top radius of a frustum (0 or more), tube radius of a torus (positive).
    #[serde(default)]
    pub radius_top: Option<f32>,
    /// Height. When given it must be a positive number, else an error.
    #[serde(default)]
    pub height: Option<f32>,
    /// Segments around the shape (cylinder/cone/frustum/sphere/torus ring 12, crystal 6, capsule 12,
    /// wire 4; a pyramid with 4 sides, the default, is rectangular `size[0] x size[1]`). At least 3
    /// (a torus ring at least 6); at most 256 (crystal and capsule 64, wire 32); values outside the
    /// range are clamped into it. A line ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sides: Option<usize>,
    /// Sphere: bands from pole to pole (default `sides / 2`, at least 2). Capsule: bands of each
    /// rounded end (default `sides / 4`, at least 1). Ignored by other shapes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rings: Option<usize>,
    /// `false` leaves out the flat end caps of a cylinder or frustum and the base of a cone or
    /// pyramid (for ends that are hidden: a trunk standing on the ground). Default `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps: Option<bool>,
    /// Smooth shading of the shape's curved surface (cylinder, cone and frustum sides, sphere,
    /// torus, capsule); caps, boxes, crystals and pyramids stay faceted (`smooth` is ignored for
    /// a crystal or pyramid). Default `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub smooth: bool,
    /// Segments around a torus tube (default 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minor_sides: Option<usize>,
    /// Axis of a cylinder: `"x"`, `"y"` or `"z"` (default). Other shapes ignore it; use `rotation`.
    #[serde(default = "default_axis_z")]
    pub axis: String,
    /// Rotation of the part as Euler angles in degrees: about X, then Y, then Z, about the axes
    /// of the part's node ([`crate::math::quat_from_euler_deg`]), turning about `pivot`. It is
    /// applied after the shape is built (after `axis`). Give this or `rotation_quat`, not both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<[f32; 3]>,
    /// Rotation of the part as a quaternion `[x, y, z, w]` (normalised; all zero is an error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_quat: Option<[f32; 4]>,
    /// The point the rotation turns about, in the node's space. Default: `pos` (the bottom
    /// centre, the centre of a sphere or torus, a capsule's start point), the first point of a
    /// wire or line, or the centre of a box given by `min`/`max` or `pos` + `pos2`. Used only with
    /// a rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f32; 3]>,
    #[serde(default = "default_part_color")]
    pub color: String,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub emissive: f32,
    /// Optional image (`.png`/`.jpg`) mapped onto this part with the shape's own UVs (see
    /// [`PartBuilder`]); a relative path is resolved against the assets directory. The image is
    /// resampled to `256x256` and multiplied by `color`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    /// The polyline of a `"wire"` (a tube of `radius` through these points, see
    /// [`PartBuilder::add_wire_sides`]; `sides` defaults to 4) or a `"line"` (a line of true
    /// `radius` drawn at least a pixel wide, see [`crate::line::LineBuilder`]). When empty, it runs
    /// from `pos` to `pos2`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<[f32; 3]>,
    /// The part is a two-sided sheet (cloth, a flag, a leaf card): see
    /// [`crate::PartSurface::double_sided`]. Parts of one node with and without the key become
    /// separate mesh parts.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub double_sided: bool,
}

impl Default for MeshPartRecipe {
    /// A part with the TOML defaults: a box on `root` at the origin with the default colour
    /// (`#cbd5e1`) and roughness (0.45), no rotation, caps on, flat shading, one-sided. Start
    /// from it (`MeshPartRecipe { shape: "wire".into(), ..Default::default() }`) so later fields
    /// do not break the build.
    fn default() -> Self {
        Self {
            shape: default_shape_box(),
            node: default_root_node(),
            pos: [0.0; 3],
            pos2: None,
            min: None,
            max: None,
            size: [0.0; 3],
            radius: None,
            radius_top: None,
            height: None,
            sides: None,
            rings: None,
            caps: None,
            smooth: false,
            minor_sides: None,
            axis: default_axis_z(),
            rotation: None,
            rotation_quat: None,
            pivot: None,
            color: default_part_color(),
            roughness: default_roughness(),
            metallic: 0.0,
            emissive: 0.0,
            texture: None,
            points: Vec::new(),
            double_sided: false,
        }
    }
}

/// Complete declarative 3D model blueprint stored in `assets/recipes/meshes/<slug>.toml`
/// and compiled into binary glTF 2.0 `assets/meshes/<slug>.glb`.
///
/// Recipes are authored in [`CoordSpace::ManifoldZUp`] (Z up). Sizing works as in `assets.toml`:
/// `scale` (authored units times this are cells) wins, then `real_scale` (the coordinates are
/// metres, one cell being 2 m), otherwise the model is scaled to `target_height` cells; with
/// `keep_origin` the authored origin stays the pivot instead of the model being grounded and
/// centred (for parts that rotate about a joint: wheels, limbs). Code that builds a recipe
/// should start from [`MeshRecipe::default`] and update fields, so later fields keep it compiling.
/// A key that the recipe, a node, a part, a clip or a track does not have is a parse error that
/// lists the valid keys.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshRecipe {
    pub id: String,
    #[serde(default = "default_custom_cat")]
    pub category: String,
    #[serde(default)]
    pub description: String,
    /// Height in cells the model is scaled to (clamped to 4 cells; a value that is not a positive
    /// number gives the default 0.9). Ignored when `scale` or `real_scale` is set.
    #[serde(default = "default_target_height")]
    pub target_height: f32,
    /// Authored metres become cells (1 cell = 2 m) instead of scaling to `target_height`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub real_scale: bool,
    /// Authored units times this are cells; wins over `real_scale` and `target_height`. Must be a
    /// positive number (else an error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    /// Keep the authored origin as the pivot (default: grounded and centred).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keep_origin: bool,
    /// Must be `true` for a recipe whose id is a built-in mesh (it then replaces that mesh).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replace_builtin: bool,
    /// Largest texture layer class for part textures: `256` (default), `1024`, `2048`, or `"auto"`;
    /// any other value is an error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_size: Option<crate::gltf_mesh::TextureSizeKey>,
    #[serde(default)]
    pub nodes: Vec<MeshNodeRecipe>,
    #[serde(default)]
    pub parts: Vec<MeshPartRecipe>,
    /// Named, keyframed animation clips (`[[clips]]`), in file order after the preset clip
    /// `"default"` when any node has a preset `anim`. A model with clips is sized over all of
    /// them, so set `scale` or `real_scale` when a clip must not change the model's size.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<MeshClipRecipe>,
}

impl Default for MeshRecipe {
    /// An empty recipe with the TOML defaults (id `""`, category `custom`, height 0.9 cells,
    /// grounded); it needs an `id` and at least one part to compile.
    fn default() -> Self {
        Self {
            id: String::new(),
            category: default_custom_cat(),
            description: String::new(),
            target_height: default_target_height(),
            real_scale: false,
            scale: None,
            keep_origin: false,
            replace_builtin: false,
            texture_size: None,
            nodes: Vec::new(),
            parts: Vec::new(),
            clips: Vec::new(),
        }
    }
}

/// One animation cycle as fractions of the cycle (`0..=1`) and values.
enum CycleValues {
    Rotation(Vec<crate::math::Quat>),
    Translation(Vec<[f32; 3]>),
}

/// Repeat one cycle `cycles` times over `period * cycles` seconds as a linear channel.
fn repeat_cycle(node_idx: usize, fracs: &[f32], values: CycleValues, period: f32, cycles: usize) -> AnimChannel {
    let mut times = Vec::with_capacity(fracs.len() * cycles);
    let mut idxs = Vec::with_capacity(fracs.len() * cycles);
    for c in 0..cycles {
        for (k, f) in fracs.iter().enumerate() {
            if c > 0 && k == 0 {
                continue; // the previous cycle's last key is this cycle's first
            }
            times.push((c as f32 + f) * period);
            idxs.push(k);
        }
    }
    let values = match values {
        CycleValues::Rotation(v) => ChannelValues::Rotation(idxs.iter().map(|&k| v[k]).collect()),
        CycleValues::Translation(v) => ChannelValues::Translation(idxs.iter().map(|&k| v[k]).collect()),
    };
    AnimChannel::linear(node_idx, times, values)
}

fn resolve_asset_path(base: Option<&Path>, p: &str) -> PathBuf {
    let path = Path::new(p);
    match base {
        Some(b) if path.is_relative() => b.join(path),
        _ => path.to_path_buf(),
    }
}

impl MeshRecipe {
    /// Compile this recipe, resolving relative `texture` paths against the current directory.
    pub fn compile(&self) -> Result<MeshAsset, String> {
        self.compile_with_base(None)
    }

    /// Compile this recipe, resolving relative `texture` paths against `assets_dir`.
    pub fn compile_in(&self, assets_dir: &Path) -> Result<MeshAsset, String> {
        self.compile_with_base(Some(assets_dir))
    }

    /// Compile this declarative TOML recipe into a normalized, SAH-BVH-ready [`MeshAsset`].
    pub fn compile_with_base(&self, base: Option<&Path>) -> Result<MeshAsset, String> {
        let slug = sanitize_slug(&self.id)?;
        if self.parts.is_empty() {
            return Err(format!("mesh recipe '{slug}' must define at least one [[parts]] entry"));
        }
        let tex_size = match &self.texture_size {
            None => crate::gltf_mesh::TextureSize::S256,
            Some(key) => match key.resolve() {
                (sz, None) => sz,
                (_, Some(msg)) => return Err(format!("mesh recipe '{slug}': {msg}")),
            },
        };
        if let Some(k) = self.scale
            && !(k.is_finite() && k > 0.0)
        {
            return Err(format!("mesh recipe '{slug}': scale must be a positive number, got {k}"));
        }

        // Build node table (`root` is always index 0).
        let mut nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let mut name_to_idx: HashMap<String, usize> = HashMap::new();
        name_to_idx.insert("root".into(), 0);

        // (node index, fractions, values, requested duration)
        let mut cycles: Vec<(usize, Vec<f32>, CycleValues, f32)> = Vec::new();

        for n in &self.nodes {
            if n.name == "root" {
                return Err(format!(
                    "mesh recipe '{slug}': a node may not be called 'root' (the implicit root node); rename it"
                ));
            }
            if name_to_idx.contains_key(&n.name) {
                return Err(format!("mesh recipe '{slug}': node '{}' is declared twice", n.name));
            }
            let parent_idx = match n.parent.as_deref() {
                None => 0,
                Some(p) => *name_to_idx.get(p).ok_or_else(|| {
                    format!(
                        "mesh recipe '{slug}': node '{}' has parent '{p}', which is not 'root' or a node declared above it",
                        n.name
                    )
                })?,
            };
            let idx = nodes.len();
            let node_at = format!("mesh recipe '{slug}': node '{}'", n.name);
            crate::recipe_check::check_node_numbers(n, &node_at)?;
            let rest_rot = crate::recipe_anim::recipe_rotation(n.rotation, n.rotation_quat, &node_at)?;
            if let Some(s) = n.scale
                && !s.iter().all(|v| v.is_finite() && *v != 0.0)
            {
                return Err(format!("{node_at}: scale {s:?} must be three finite numbers other than 0"));
            }
            nodes.push(MeshNode::from_trs(
                &n.name,
                Some(parent_idx),
                n.position,
                rest_rot.unwrap_or(QUAT_IDENTITY),
                n.scale.unwrap_or([1.0; 3]),
            ));
            name_to_idx.insert(n.name.clone(), idx);

            let anim = choose(&format!("animation on node '{}'", n.name), &n.anim, MESH_ANIMS)?;
            let dur = n.anim_duration.max(0.25);
            let amp = n.anim_amplitude;
            let spin = |axis: [f32; 3]| {
                (
                    vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    CycleValues::Rotation(vec![
                        quat_from_axis_angle(axis, 0.0),
                        quat_from_axis_angle(axis, FRAC_PI_2),
                        quat_from_axis_angle(axis, PI),
                        quat_from_axis_angle(axis, 3.0 * FRAC_PI_2),
                        quat_from_axis_angle(axis, TAU),
                    ]),
                )
            };
            let cyc = match anim.as_str() {
                "none" => None,
                "spin" | "spin_z" => Some(spin([0.0, 0.0, 1.0])),
                "spin_x" => Some(spin([1.0, 0.0, 0.0])),
                "spin_y" => Some(spin([0.0, 1.0, 0.0])),
                "bob" | "bob_z" => Some((
                    vec![0.0, 0.5, 1.0],
                    CycleValues::Translation(vec![
                        n.position,
                        [n.position[0], n.position[1], n.position[2] + amp],
                        n.position,
                    ]),
                )),
                "look" | "head_look" => {
                    let ang = if amp > 0.01 { amp } else { 0.34 };
                    Some((
                        vec![0.0, 0.3, 0.65, 1.0],
                        CycleValues::Rotation(vec![
                            quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                            quat_from_axis_angle([0.0, 0.0, 1.0], ang),
                            quat_from_axis_angle([0.0, 0.0, 1.0], -ang),
                            quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                        ]),
                    ))
                }
                _ => {
                    // "sway" | "sway_x"
                    let ang = if amp > 0.01 { amp } else { 0.22 };
                    Some((
                        vec![0.0, 0.25, 0.75, 1.0],
                        CycleValues::Rotation(vec![
                            quat_from_axis_angle([1.0, 0.0, 0.0], 0.0),
                            quat_from_axis_angle([1.0, 0.0, 0.0], ang),
                            quat_from_axis_angle([1.0, 0.0, 0.0], -ang),
                            quat_from_axis_angle([1.0, 0.0, 0.0], 0.0),
                        ]),
                    ))
                }
            };
            if let Some((fracs, vals)) = cyc {
                // Channels replace the node's own values, so a preset turns from the rest rotation.
                let vals = match (vals, rest_rot) {
                    (CycleValues::Rotation(v), Some(rest)) => {
                        CycleValues::Rotation(v.into_iter().map(|q| quat_mul(rest, q)).collect())
                    }
                    (vals, _) => vals,
                };
                cycles.push((idx, fracs, vals, dur));
            }
        }

        let clip_len = cycles.iter().map(|c| c.3).fold(0.0f32, f32::max);
        let anim_channels: Vec<AnimChannel> = cycles
            .into_iter()
            .map(|(idx, fracs, vals, dur)| {
                let n = ((clip_len / dur).round() as usize).max(1);
                repeat_cycle(idx, &fracs, vals, clip_len / n as f32, n)
            })
            .collect();

        let mut builders: Vec<PartBuilder> = (0..nodes.len()).map(PartBuilder::new).collect();
        // Builders with a smooth part: their vertices are shared before the part is finished.
        let mut weld = vec![false; nodes.len()];
        let mut sheet_builders: Vec<Option<PartBuilder>> = (0..nodes.len()).map(|_| None).collect();
        let mut sheet_weld = vec![false; nodes.len()];
        // Lines of a node are a mesh part of their own (`PartSurface::line`).
        let mut line_builders: Vec<Option<crate::line::LineBuilder>> = (0..nodes.len()).map(|_| None).collect();
        let mut textures: Vec<Vec<u8>> = Vec::new();
        let mut large_textures: Vec<Vec<u8>> = Vec::new();
        let mut huge_textures: Vec<Vec<u8>> = Vec::new();
        let mut texture_paths: Vec<PathBuf> = Vec::new();
        // Layer word of each entry of `texture_paths` (`MeshTexClass::word`).
        let mut path_layers: Vec<u32> = Vec::new();
        let large_wanted = tex_size != crate::gltf_mesh::TextureSize::S256;
        let huge_wanted =
            matches!(tex_size, crate::gltf_mesh::TextureSize::S2048 | crate::gltf_mesh::TextureSize::Auto);

        for (pi, part) in self.parts.iter().enumerate() {
            let node_idx = *name_to_idx.get(&part.node).ok_or_else(|| {
                format!(
                    "part #{pi} references unknown node '{}' (declared nodes: root, {})",
                    part.node,
                    self.nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>().join(", ")
                )
            })?;
            let color = parse_color(&part.color)?;
            let rough = part.roughness.clamp(0.02, 1.0);
            let emit = part.emissive.max(0.0);
            let layer = match part.texture.as_deref().filter(|t| !t.trim().is_empty()) {
                None => crate::bvh::NO_MESH_TEX,
                Some(t) => {
                    let path = resolve_asset_path(base, t);
                    match texture_paths.iter().position(|p| *p == path) {
                        Some(i) => path_layers[i],
                        None => {
                            if textures.len() + large_textures.len() + huge_textures.len()
                                >= crate::starter::MAX_MESH_TEXTURE_LAYERS
                            {
                                return Err(format!("mesh recipe '{slug}' uses too many textures"));
                            }
                            let err = |e: String| format!("part #{pi} texture '{t}': {e}");
                            let layer = if let Some(huge) =
                                huge_wanted.then(|| load_rgba_huge(&path)).transpose().map_err(err)?.flatten()
                            {
                                huge_textures.push(huge);
                                crate::mesh_texture::MeshTexClass::Huge.word((huge_textures.len() - 1) as u32)
                            } else if let Some(big) =
                                large_wanted.then(|| load_rgba_large(&path)).transpose().map_err(err)?.flatten()
                            {
                                large_textures.push(big);
                                crate::mesh_texture::MeshTexClass::Large.word((large_textures.len() - 1) as u32)
                            } else {
                                textures.push(load_rgba_256(&path).map_err(err)?);
                                crate::mesh_texture::MeshTexClass::Standard.word((textures.len() - 1) as u32)
                            };
                            texture_paths.push(path);
                            path_layers.push(layer);
                            layer
                        }
                    }
                }
            };
            // Two-sided parts of a node get a builder (a mesh part) of their own: the flag is per part.
            let pb = if part.double_sided {
                sheet_builders[node_idx].get_or_insert_with(|| {
                    let mut pb = PartBuilder::new(node_idx);
                    pb.set_double_sided(true);
                    pb
                })
            } else {
                &mut builders[node_idx]
            };
            pb.set_texture(layer);
            pb.set_metallic(part.metallic);
            let sides = |default: usize| part.sides.unwrap_or(default).clamp(3, 256);
            let caps = part.caps.unwrap_or(true);
            // A turn of nothing leaves the part exactly as it is without the key.
            let turn = crate::recipe_anim::recipe_rotation(part.rotation, part.rotation_quat, &format!("part #{pi}"))?
                .filter(|q| q[0] != 0.0 || q[1] != 0.0 || q[2] != 0.0);
            if let Some(p) = part.pivot
                && !p.iter().all(|v| v.is_finite())
            {
                return Err(format!("part #{pi}: pivot {p:?} has a value that is not a finite number"));
            }
            // Place the shape: `first` (the `axis` of a cylinder), then the part's rotation about
            // its pivot (`anchor` unless `pivot` is set).
            let orient = |pb: &mut PartBuilder, anchor: [f32; 3], first: Option<crate::math::Mat4>| {
                let turn = turn.map(|q| {
                    let p = part.pivot.unwrap_or(anchor);
                    mat4_mul(
                        &mat4_from_trs(p, q, [1.0; 3]),
                        &mat4_from_trs([-p[0], -p[1], -p[2]], QUAT_IDENTITY, [1.0; 3]),
                    )
                });
                pb.set_transform(match (turn, first) {
                    (Some(t), Some(f)) => Some(mat4_mul(&t, &f)),
                    (t, f) => t.or(f),
                });
            };

            let shape = choose(&format!("part shape on part #{pi}"), &part.shape, MESH_SHAPES)?;
            let axis = choose(&format!("axis on part #{pi}"), &part.axis, &["x", "y", "z"])?;
            crate::recipe_check::check_part_numbers(part, &shape, &format!("part #{pi}"))?;
            // Crystals and pyramids are faceted whatever `smooth` says (see `MeshPartRecipe::smooth`).
            let smooth = part.smooth && !matches!(shape.as_str(), "crystal" | "diamond" | "octahedron" | "pyramid");
            pb.set_smooth(smooth);
            if part.double_sided {
                sheet_weld[node_idx] |= smooth;
            } else {
                weld[node_idx] |= smooth;
            }
            match shape.as_str() {
                "box" | "cube" => {
                    let centre = |lo: [f32; 3], hi: [f32; 3]| {
                        [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
                    };
                    let (lo, hi, anchor) = if let (Some(mn), Some(mx)) = (part.min, part.max) {
                        let (lo, hi) = crate::recipe_check::box_corners(mn, mx, "min/max", &format!("part #{pi}"))?;
                        (lo, hi, centre(lo, hi))
                    } else if let Some(p2) = part.pos2 {
                        let (lo, hi) =
                            crate::recipe_check::box_corners(part.pos, p2, "pos/pos2", &format!("part #{pi}"))?;
                        (lo, hi, centre(lo, hi))
                    } else {
                        let wx = if part.size[0] > 0.0 { part.size[0] } else { 0.3 };
                        let wy = if part.size[1] > 0.0 { part.size[1] } else { wx };
                        let hz = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { wx });
                        (
                            [part.pos[0] - wx * 0.5, part.pos[1] - wy * 0.5, part.pos[2]],
                            [part.pos[0] + wx * 0.5, part.pos[1] + wy * 0.5, part.pos[2] + hz],
                            part.pos,
                        )
                    };
                    orient(pb, anchor, None);
                    pb.add_box(lo, hi, color, rough, emit);
                }
                "cylinder" | "cyl" => {
                    let r = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.18 });
                    let h = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.5 });
                    if axis == "z" {
                        orient(pb, part.pos, None);
                        pb.add_frustum_lean(
                            [part.pos[0], part.pos[1]],
                            part.pos[2],
                            part.pos[2] + h,
                            r,
                            r,
                            sides(12),
                            caps,
                            caps,
                            color,
                            rough,
                            emit,
                        );
                    } else {
                        // Built along +Z around the origin, then laid along the axis and moved to
                        // `pos` (its centre): the ring starts at +Y for "x" and at +X for "y".
                        let [px, py, pz] = part.pos;
                        let lay: crate::math::Mat4 = if axis == "x" {
                            [
                                [0.0, 1.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0, 0.0],
                                [1.0, 0.0, 0.0, 0.0],
                                [px, py, pz, 1.0],
                            ]
                        } else {
                            [
                                [1.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0, 0.0],
                                [0.0, 1.0, 0.0, 0.0],
                                [px, py, pz, 1.0],
                            ]
                        };
                        orient(pb, part.pos, Some(lay));
                        pb.add_frustum_lean(
                            [0.0, 0.0],
                            -h * 0.5,
                            h * 0.5,
                            r,
                            r,
                            sides(12),
                            caps,
                            caps,
                            color,
                            rough,
                            emit,
                        );
                    }
                }
                "cone" => {
                    let r0 = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.22 });
                    let h = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.5 });
                    orient(pb, part.pos, None);
                    pb.add_frustum_lean(
                        [part.pos[0], part.pos[1]],
                        part.pos[2],
                        part.pos[2] + h,
                        r0,
                        0.0,
                        sides(12),
                        caps,
                        false,
                        color,
                        rough,
                        emit,
                    );
                }
                "frustum" | "taper" => {
                    let r0 = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.24 });
                    let r1 =
                        part.radius_top.unwrap_or_else(|| if part.size[1] > 0.0 { part.size[1] } else { r0 * 0.6 });
                    let h = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.45 });
                    orient(pb, part.pos, None);
                    pb.add_frustum_lean(
                        [part.pos[0], part.pos[1]],
                        part.pos[2],
                        part.pos[2] + h,
                        r0,
                        r1,
                        sides(12),
                        caps,
                        caps,
                        color,
                        rough,
                        emit,
                    );
                }
                "sphere" | "orb" => {
                    let r = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.20 });
                    let sectors = sides(12);
                    let rings = part.rings.unwrap_or(sectors / 2).clamp(2, 128);
                    orient(pb, part.pos, None);
                    pb.add_sphere_lean(part.pos, r, rings, sectors, color, rough, emit);
                }
                "torus" | "ring" => {
                    let major = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.26 });
                    let minor =
                        part.radius_top.unwrap_or_else(|| if part.size[1] > 0.0 { part.size[1] } else { major * 0.18 });
                    orient(pb, part.pos, None);
                    pb.add_torus_z(
                        part.pos,
                        major,
                        minor,
                        sides(12).max(6),
                        part.minor_sides.unwrap_or(8).clamp(3, 256),
                        color,
                        rough,
                        emit,
                    );
                }
                "crystal" | "diamond" | "octahedron" => {
                    let r = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.16 });
                    let h = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.42 });
                    orient(pb, part.pos, None);
                    pb.add_bipyramid(
                        [part.pos[0], part.pos[1]],
                        part.pos[2],
                        part.pos[2] + h,
                        r,
                        sides(6).clamp(3, 64),
                        color,
                        rough,
                        emit,
                    );
                }
                "pyramid" => {
                    let h = part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.45 });
                    let n = sides(4);
                    orient(pb, part.pos, None);
                    if n == 4 {
                        // Rectangular base `size[0] x size[1]` (or a square of diagonal 2 * radius).
                        let wx = if part.size[0] > 0.0 {
                            part.size[0]
                        } else {
                            part.radius.map(|r| r * std::f32::consts::SQRT_2).unwrap_or(0.40)
                        };
                        let wy = if part.size[1] > 0.0 { part.size[1] } else { wx };
                        add_rect_pyramid(pb, part.pos, wx, wy, h, caps, color, rough, emit);
                    } else {
                        let r =
                            part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] * 0.5 } else { 0.28 });
                        pb.add_frustum_lean(
                            [part.pos[0], part.pos[1]],
                            part.pos[2],
                            part.pos[2] + h,
                            r,
                            0.0,
                            n,
                            caps,
                            false,
                            color,
                            rough,
                            emit,
                        );
                    }
                }
                "wire" => {
                    let r = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.01 });
                    let line: Vec<[f32; 3]> = if part.points.is_empty() {
                        let p0 = part.pos;
                        vec![p0, part.pos2.unwrap_or([p0[0], p0[1], p0[2] + part.height.unwrap_or(0.45)])]
                    } else {
                        part.points.clone()
                    };
                    orient(pb, line[0], None);
                    if pb.add_wire_sides(&line, r, part.sides.unwrap_or(4), color, rough, emit) == 0 {
                        return Err(format!(
                            "part #{pi}: a wire needs at least two distinct finite points and a positive radius"
                        ));
                    }
                }
                "line" => {
                    if part.texture.is_some() {
                        return Err(format!("part #{pi}: a line carries no texture"));
                    }
                    let r = part.radius.unwrap_or(0.002);
                    let points: Vec<[f32; 3]> = if part.points.is_empty() {
                        let p0 = part.pos;
                        vec![p0, part.pos2.unwrap_or([p0[0], p0[1], p0[2] + part.height.unwrap_or(0.45)])]
                    } else {
                        part.points.clone()
                    };
                    // A line builder has no transform: the part's rotation turns its points.
                    let points: Vec<[f32; 3]> = match turn {
                        Some(q) => {
                            let p = part.pivot.unwrap_or(points[0]);
                            let m = mat4_mul(
                                &mat4_from_trs(p, q, [1.0; 3]),
                                &mat4_from_trs([-p[0], -p[1], -p[2]], QUAT_IDENTITY, [1.0; 3]),
                            );
                            points.iter().map(|&x| mat4_transform_point(&m, x)).collect()
                        }
                        None => points,
                    };
                    let lb = line_builders[node_idx].get_or_insert_with(|| crate::line::LineBuilder::new(node_idx));
                    lb.set_metallic(part.metallic);
                    if lb.add_line(&points, r, color, rough, emit) == 0 {
                        return Err(format!(
                            "part #{pi}: a line needs at least two distinct finite points and a positive radius"
                        ));
                    }
                }
                _ => {
                    // "capsule" | "beam" | "pipe"
                    let r = part.radius.unwrap_or_else(|| if part.size[0] > 0.0 { part.size[0] } else { 0.05 });
                    let p0 = part.pos;
                    let p1 = part.pos2.unwrap_or([
                        p0[0],
                        p0[1],
                        p0[2] + part.height.unwrap_or_else(|| if part.size[2] > 0.0 { part.size[2] } else { 0.45 }),
                    ]);
                    let n = sides(12).min(64);
                    let rings = part.rings.unwrap_or(n / 4).clamp(1, 64);
                    orient(pb, p0, None);
                    pb.add_capsule_lean(p0, p1, r, n, rings, color, rough, emit);
                }
            }
            pb.set_texture(crate::bvh::NO_MESH_TEX);
            pb.clear_transform();
            pb.set_smooth(false);
        }

        let finish = |(mut pb, weld): (PartBuilder, bool)| {
            if weld {
                pb.weld_vertices();
            }
            pb.finish()
        };
        let sheets = sheet_builders.into_iter().zip(sheet_weld).filter_map(|(pb, weld)| pb.map(|pb| (pb, weld)));
        let parts = builders
            .into_iter()
            .zip(weld)
            .chain(sheets)
            .map(finish)
            .chain(line_builders.into_iter().flatten().map(crate::line::LineBuilder::finish))
            .filter(|p| !p.tris.is_empty())
            .collect::<Vec<_>>();
        if parts.is_empty() {
            return Err(format!("mesh recipe '{slug}' produced zero triangles"));
        }

        let mut animations = if anim_channels.is_empty() {
            Vec::new()
        } else {
            vec![AnimationClip::named("default", clip_len, anim_channels)]
        };
        let has_preset_clip = !animations.is_empty();
        animations.extend(crate::recipe_anim::compile_clips(
            &slug,
            &self.clips,
            &nodes,
            &name_to_idx,
            has_preset_clip,
        )?);

        let desc = if self.description.trim().is_empty() {
            format!("Custom 3D model '{}'", title_case(&slug))
        } else {
            self.description.clone()
        };

        // Any positive height up to 4 cells (small parts stay small); nonsense gets the default.
        let height = if self.target_height.is_finite() && self.target_height > 0.0 {
            self.target_height.min(4.0)
        } else {
            default_target_height()
        };
        let options = MeshImportOptions::from_keys(self.scale, self.real_scale, height, self.keep_origin)
            .with_texture_size(tex_size);
        Ok(MeshAsset::finish_full_with_options(
            slug,
            &self.category,
            desc,
            CoordSpace::ManifoldZUp,
            nodes,
            parts,
            animations,
            textures,
            options,
        )
        .with_large_textures(large_textures)
        .with_huge_textures(huge_textures))
    }
}

/// Load an image as a `2048x2048` huge layer (area filter) when it is larger than 1024 on a side;
/// `None` for smaller images (they go through `load_rgba_large` or `load_rgba_256`).
fn load_rgba_huge(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let im = image::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?.to_rgba8();
    if im.width().max(im.height()) <= crate::mesh_texture::LARGE_MESH_TEX_SIZE {
        return Ok(None);
    }
    Ok(Some(crate::mesh_texture::resample_rgba_box(
        im.width(),
        im.height(),
        im.as_raw(),
        crate::mesh_texture::HUGE_MESH_TEX_SIZE,
    )))
}

/// Load an image as a `1024x1024` large layer (area filter) when it is larger than 256 on a
/// side; `None` for smaller images (they stay `256x256` layers).
fn load_rgba_large(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let im = image::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?.to_rgba8();
    if im.width().max(im.height()) <= crate::bvh::MESH_TEX_SIZE {
        return Ok(None);
    }
    Ok(Some(crate::mesh_texture::resample_rgba_box(
        im.width(),
        im.height(),
        im.as_raw(),
        crate::mesh_texture::LARGE_MESH_TEX_SIZE,
    )))
}

/// Pyramid with a `wx x wy` rectangular base centred at `(pos.x, pos.y)` on `z = pos.z`.
#[allow(clippy::too_many_arguments)]
fn add_rect_pyramid(
    pb: &mut PartBuilder,
    pos: [f32; 3],
    wx: f32,
    wy: f32,
    h: f32,
    base_cap: bool,
    color: [f32; 4],
    rough: f32,
    emit: f32,
) {
    let (x0, x1) = (pos[0] - wx * 0.5, pos[0] + wx * 0.5);
    let (y0, y1) = (pos[1] - wy * 0.5, pos[1] + wy * 0.5);
    let z0 = pos[2];
    let apex = [pos[0], pos[1], pos[2] + h];
    let base = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]];
    for i in 0..4 {
        let a = base[i];
        let b = base[(i + 1) % 4];
        let n = normalize3(crate::math::cross3(crate::math::sub3(b, a), crate::math::sub3(apex, a)));
        pb.add_tri_uv([a, b, apex], [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], n, color, rough, emit);
    }
    if !base_cap {
        return;
    }
    pb.add_quad_uv(
        [base[0], base[3], base[2], base[1]],
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
        [0.0, 0.0, -1.0],
        color,
        rough,
        emit,
    );
}

fn part_base(shape: &str, node: &str, color: &str, rough: f32, emit: f32) -> MeshPartRecipe {
    MeshPartRecipe {
        shape: shape.into(),
        node: node.into(),
        color: color.into(),
        roughness: rough,
        emissive: emit,
        ..MeshPartRecipe::default()
    }
}

/// Generate a rich, immediately-usable editable [`MeshRecipe`] from one of 8 starter templates:
/// `"prop"`, `"npc"`, `"vehicle"`, `"weapon"`, `"tree"`, `"crystal"`, `"pillar"`, `"creature"`.
pub fn mesh_recipe_from_template(
    slug: &str,
    template: &str,
    primary_color: &str,
    accent_color: &str,
    target_height: Option<f32>,
    anim_override: Option<&str>,
) -> Result<MeshRecipe, String> {
    let id = sanitize_slug(slug)?;
    let _ = parse_color(primary_color)?;
    let _ = parse_color(accent_color)?;
    let title = title_case(&id);
    let template = choose("mesh template", template, MESH_TEMPLATES)?;
    if let Some(a) = anim_override {
        choose("animation", a, MESH_ANIMS)?;
    }

    let (cat, default_h, desc, mut nodes, parts) = match template.as_str() {
        "npc" | "character" | "humanoid" => {
            let nodes = vec![MeshNodeRecipe {
                name: "head".into(),
                parent: Some("root".into()),
                position: [0.0, 0.0, 0.74],
                anim: anim_override.unwrap_or("head_look").into(),
                anim_duration: 3.4,
                anim_amplitude: 0.34,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            // Boots & legs
            for sy in [-0.07f32, 0.07] {
                let mut boot = part_base("box", "root", "#1d2026", 0.55, 0.0);
                boot.pos = [0.01, sy, 0.0];
                boot.size = [0.14, 0.08, 0.08];
                p.push(boot);

                let mut leg = part_base("frustum", "root", "#2b3240", 0.55, 0.0);
                leg.pos = [0.0, sy, 0.08];
                leg.radius = Some(0.046);
                leg.radius_top = Some(0.056);
                leg.height = Some(0.36);
                leg.sides = Some(8);
                p.push(leg);
            }
            // Torso & glowing chest badge
            let mut torso = part_base("box", "root", primary_color, 0.44, 0.0);
            torso.pos = [0.0, 0.0, 0.43];
            torso.size = [0.17, 0.28, 0.31];
            p.push(torso);

            let mut badge = part_base("box", "root", accent_color, 0.22, 0.85);
            badge.pos = [0.085, 0.0, 0.54];
            badge.size = [0.025, 0.16, 0.12];
            p.push(badge);

            // Shoulders & arms
            for sy in [-0.175f32, 0.175] {
                let mut sh = part_base("sphere", "root", accent_color, 0.35, 0.0);
                sh.pos = [0.0, sy, 0.70];
                sh.radius = Some(0.055);
                p.push(sh);

                let mut arm = part_base("frustum", "root", primary_color, 0.48, 0.0);
                arm.pos = [0.0, sy, 0.40];
                arm.radius = Some(0.036);
                arm.radius_top = Some(0.044);
                arm.height = Some(0.30);
                arm.sides = Some(8);
                p.push(arm);
            }
            // Articulated head + visor
            let mut head = part_base("sphere", "head", "#e6c4a8", 0.42, 0.0);
            head.pos = [0.0, 0.0, 0.095];
            head.radius = Some(0.09);
            p.push(head);

            let mut visor = part_base("box", "head", accent_color, 0.12, 1.2);
            visor.pos = [0.075, 0.0, 0.08];
            visor.size = [0.04, 0.11, 0.045];
            p.push(visor);

            ("npcs", 0.92, format!("Custom articulated animated NPC '{title}'"), nodes, p)
        }
        "vehicle" | "craft" | "ship" => {
            let nodes = vec![MeshNodeRecipe {
                name: "hull".into(),
                parent: Some("root".into()),
                position: [0.0, 0.0, 0.16],
                anim: anim_override.unwrap_or("bob_z").into(),
                anim_duration: 2.6,
                anim_amplitude: 0.045,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            let mut body = part_base("box", "hull", primary_color, 0.28, 0.0);
            body.pos = [0.0, 0.0, 0.05];
            body.size = [0.95, 0.46, 0.22];
            p.push(body);

            let mut nose = part_base("frustum", "hull", primary_color, 0.24, 0.0);
            nose.pos = [0.42, 0.0, 0.08];
            nose.radius = Some(0.20);
            nose.radius_top = Some(0.11);
            nose.height = Some(0.18);
            nose.sides = Some(6);
            p.push(nose);

            let mut canopy = part_base("sphere", "hull", "#142030", 0.08, 0.18);
            canopy.pos = [0.06, 0.0, 0.28];
            canopy.radius = Some(0.17);
            p.push(canopy);

            let mut wing = part_base("box", "hull", "#2a3140", 0.36, 0.0);
            wing.pos = [-0.08, 0.0, 0.12];
            wing.size = [0.34, 0.96, 0.05];
            p.push(wing);

            for sy in [-0.20f32, 0.20] {
                let mut pod = part_base("cylinder", "hull", "#333c4a", 0.30, 0.0);
                pod.pos = [-0.46, sy, 0.16];
                pod.radius = Some(0.085);
                pod.height = Some(0.28);
                pod.axis = "x".into();
                p.push(pod);

                let mut glow = part_base("sphere", "hull", accent_color, 0.10, 1.8);
                glow.pos = [-0.60, sy, 0.16];
                glow.radius = Some(0.07);
                p.push(glow);
            }
            ("vehicles", 0.78, format!("Custom hovering craft vehicle '{title}'"), nodes, p)
        }
        "weapon" | "blade" | "gear" => {
            let nodes = vec![MeshNodeRecipe {
                name: "weapon_spin".into(),
                parent: Some("root".into()),
                position: [0.0, 0.0, 0.18],
                anim: anim_override.unwrap_or("spin_z").into(),
                anim_duration: 3.6,
                anim_amplitude: 0.08,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            let mut plinth = part_base("frustum", "root", "#1f242e", 0.36, 0.0);
            plinth.pos = [0.0, 0.0, 0.0];
            plinth.radius = Some(0.22);
            plinth.radius_top = Some(0.16);
            plinth.height = Some(0.12);
            plinth.sides = Some(8);
            p.push(plinth);

            let mut grip = part_base("cylinder", "weapon_spin", "#2b303a", 0.45, 0.0);
            grip.pos = [0.0, 0.0, 0.02];
            grip.radius = Some(0.032);
            grip.height = Some(0.18);
            p.push(grip);

            let mut guard = part_base("box", "weapon_spin", primary_color, 0.25, 0.0);
            guard.pos = [0.0, 0.0, 0.19];
            guard.size = [0.07, 0.24, 0.045];
            p.push(guard);

            let mut blade = part_base("crystal", "weapon_spin", accent_color, 0.10, 1.65);
            blade.pos = [0.0, 0.0, 0.23];
            blade.radius = Some(0.055);
            blade.height = Some(0.56);
            blade.sides = Some(4);
            p.push(blade);

            ("weapons", 0.82, format!("Custom energy weapon / relic '{title}'"), nodes, p)
        }
        "tree" | "plant" | "flora" => {
            let mut p = Vec::new();
            let mut trunk = part_base("frustum", "root", "#5a3b22", 0.85, 0.0);
            trunk.pos = [0.0, 0.0, 0.0];
            trunk.radius = Some(0.12);
            trunk.radius_top = Some(0.065);
            trunk.height = Some(0.70);
            trunk.sides = Some(8);
            p.push(trunk);

            for (z, r, h, c) in [
                (0.52, 0.42, 0.40, primary_color),
                (0.80, 0.34, 0.36, primary_color),
                (1.06, 0.23, 0.30, accent_color),
            ] {
                let mut tier = part_base("cone", "root", c, 0.78, 0.0);
                tier.pos = [0.0, 0.0, z];
                tier.radius = Some(r);
                tier.height = Some(h);
                tier.sides = Some(9);
                p.push(tier);
            }
            ("nature", 1.42, format!("Custom botanical tree '{title}'"), Vec::new(), p)
        }
        "crystal" | "gem" | "artifact" => {
            let nodes = vec![MeshNodeRecipe {
                name: "orbit_ring".into(),
                parent: Some("root".into()),
                position: [0.0, 0.0, 0.44],
                anim: anim_override.unwrap_or("spin_z").into(),
                anim_duration: 2.8,
                anim_amplitude: 0.08,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            let mut base = part_base("frustum", "root", "#242936", 0.50, 0.0);
            base.pos = [0.0, 0.0, 0.0];
            base.radius = Some(0.28);
            base.radius_top = Some(0.22);
            base.height = Some(0.14);
            base.sides = Some(6);
            p.push(base);

            let mut main_c = part_base("crystal", "root", primary_color, 0.12, 1.35);
            main_c.pos = [0.0, 0.0, 0.12];
            main_c.radius = Some(0.16);
            main_c.height = Some(0.68);
            main_c.sides = Some(6);
            p.push(main_c);

            for (ox, oy, h) in [(-0.14, 0.08, 0.36), (0.14, -0.07, 0.32)] {
                let mut sub = part_base("crystal", "root", accent_color, 0.14, 1.10);
                sub.pos = [ox, oy, 0.12];
                sub.radius = Some(0.085);
                sub.height = Some(h);
                sub.sides = Some(5);
                p.push(sub);
            }

            let mut ring = part_base("torus", "orbit_ring", accent_color, 0.18, 1.25);
            ring.pos = [0.0, 0.0, 0.0];
            ring.radius = Some(0.26);
            ring.radius_top = Some(0.024);
            p.push(ring);

            ("fantasy", 0.92, format!("Custom luminescent crystal artifact '{title}'"), nodes, p)
        }
        "pillar" | "column" | "arch" => {
            let mut p = Vec::new();
            let mut plinth = part_base("box", "root", primary_color, 0.52, 0.0);
            plinth.pos = [0.0, 0.0, 0.0];
            plinth.size = [0.52, 0.52, 0.14];
            p.push(plinth);

            let mut molding_b = part_base("torus", "root", accent_color, 0.32, 0.0);
            molding_b.pos = [0.0, 0.0, 0.17];
            molding_b.radius = Some(0.20);
            molding_b.radius_top = Some(0.036);
            p.push(molding_b);

            let mut shaft = part_base("frustum", "root", primary_color, 0.46, 0.0);
            shaft.pos = [0.0, 0.0, 0.16];
            shaft.radius = Some(0.18);
            shaft.radius_top = Some(0.16);
            shaft.height = Some(1.02);
            shaft.sides = Some(14);
            p.push(shaft);

            let mut molding_t = part_base("torus", "root", accent_color, 0.32, 0.0);
            molding_t.pos = [0.0, 0.0, 1.18];
            molding_t.radius = Some(0.20);
            molding_t.radius_top = Some(0.036);
            p.push(molding_t);

            let mut cap = part_base("box", "root", primary_color, 0.48, 0.0);
            cap.pos = [0.0, 0.0, 1.20];
            cap.size = [0.54, 0.54, 0.14];
            p.push(cap);

            ("architectural", 1.36, format!("Custom classical architectural column '{title}'"), Vec::new(), p)
        }
        "creature" | "pet" | "beast" => {
            let nodes = vec![MeshNodeRecipe {
                name: "head".into(),
                parent: Some("root".into()),
                position: [0.24, 0.0, 0.36],
                anim: anim_override.unwrap_or("head_look").into(),
                anim_duration: 2.6,
                anim_amplitude: 0.36,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            for (lx, ly) in [(-0.18, -0.11), (-0.18, 0.11), (0.16, -0.11), (0.16, 0.11)] {
                let mut leg = part_base("frustum", "root", "#2b323f", 0.48, 0.0);
                leg.pos = [lx, ly, 0.0];
                leg.radius = Some(0.038);
                leg.radius_top = Some(0.048);
                leg.height = Some(0.24);
                leg.sides = Some(8);
                p.push(leg);
            }
            let mut body = part_base("box", "root", primary_color, 0.36, 0.0);
            body.pos = [0.0, 0.0, 0.22];
            body.size = [0.46, 0.24, 0.18];
            p.push(body);

            let mut tail = part_base("capsule", "root", accent_color, 0.22, 0.85);
            tail.pos = [-0.22, 0.0, 0.34];
            tail.pos2 = Some([-0.34, 0.0, 0.48]);
            tail.radius = Some(0.025);
            p.push(tail);

            let mut head = part_base("box", "head", primary_color, 0.34, 0.0);
            head.pos = [0.04, 0.0, -0.04];
            head.size = [0.18, 0.15, 0.14];
            p.push(head);

            let mut visor = part_base("box", "head", accent_color, 0.12, 1.6);
            visor.pos = [0.12, 0.0, 0.0];
            visor.size = [0.03, 0.11, 0.05];
            p.push(visor);

            ("npcs", 0.62, format!("Custom articulated companion creature '{title}'"), nodes, p)
        }
        _ => {
            // Default `"prop"` — versatile glowing kinetic pedestal / device
            let nodes = vec![MeshNodeRecipe {
                name: "rotor".into(),
                parent: Some("root".into()),
                position: [0.0, 0.0, 0.48],
                anim: anim_override.unwrap_or("spin_z").into(),
                anim_duration: 3.2,
                anim_amplitude: 0.06,
                ..MeshNodeRecipe::default()
            }];
            let mut p = Vec::new();
            let mut base = part_base("frustum", "root", "#222733", 0.42, 0.0);
            base.pos = [0.0, 0.0, 0.0];
            base.radius = Some(0.28);
            base.radius_top = Some(0.22);
            base.height = Some(0.18);
            base.sides = Some(8);
            p.push(base);

            let mut mid = part_base("box", "root", primary_color, 0.34, 0.0);
            mid.pos = [0.0, 0.0, 0.18];
            mid.size = [0.34, 0.34, 0.24];
            p.push(mid);

            let mut orb = part_base("crystal", "rotor", accent_color, 0.14, 1.45);
            orb.pos = [0.0, 0.0, -0.02];
            orb.radius = Some(0.14);
            orb.height = Some(0.32);
            orb.sides = Some(6);
            p.push(orb);

            let mut ring = part_base("torus", "rotor", primary_color, 0.22, 0.35);
            ring.pos = [0.0, 0.0, 0.14];
            ring.radius = Some(0.22);
            ring.radius_top = Some(0.022);
            p.push(ring);

            ("custom", 0.86, format!("Custom interactive 3D prop '{title}'"), nodes, p)
        }
    };

    if let Some(a) = anim_override {
        if a.eq_ignore_ascii_case("none") {
            for n in &mut nodes {
                n.anim = "none".into();
            }
        } else if nodes.is_empty() {
            return Err(format!(
                "mesh template '{template}' has no animated node, so --anim '{a}' cannot be applied (templates with one: prop, npc, vehicle, weapon, crystal, creature)"
            ));
        }
    }

    Ok(MeshRecipe {
        id,
        category: cat.into(),
        description: desc,
        target_height: target_height.unwrap_or(default_h),
        nodes,
        parts,
        ..MeshRecipe::default()
    })
}

// ============================================================================
// 2. DECLARATIVE PBR MATERIAL RECIPE & SINGLE-IMAGE AUTO-PBR IMPORTER
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaterialRecipe {
    pub slug: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default = "default_custom_cat")]
    pub category: String,
    /// Procedural tileable surface pattern:
    /// `"hex"`, `"brick"`, `"marble"`, `"wood"`, `"metal"`, `"neon"`, `"organic"`,
    /// `"checker"`, `"weave"`, `"stone"`, `"circuit"`, `"water"`, `"tiles"`.
    #[serde(default = "default_mat_pattern")]
    pub pattern: String,
    #[serde(default = "default_part_color")]
    pub base_color: String,
    #[serde(default = "default_secondary_color")]
    pub secondary_color: String,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_normal_strength")]
    pub normal_strength: f32,
    #[serde(default)]
    pub emissive: Option<String>,
    #[serde(default = "default_tile_scale")]
    pub tile_scale: f32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Optional built-in material slug (e.g. `"concrete"`, `"brick"`, `"scifi_hull"`) to override
    /// directly in `assets/textures/custom/` so the GPU ray tracer renders it immediately. It must
    /// name one of the 128 built-in materials. Without it the maps are written but no GPU material
    /// slot uses them (the material can still be previewed and assigned to a slot later).
    #[serde(default)]
    pub override_slot: Option<String>,
    /// Must be `true` when `slug` itself is a built-in material (it then overrides that slot).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replace_builtin: bool,
}

/// Material id written for a Forge material that is not bound to any GPU slot (ids `0..127` are
/// the built-in slots and `255` is the sky).
pub const UNBOUND_MATERIAL_ID: u8 = 254;

/// Resolve an `--override` slot name: it must be one of the built-in material slugs.
pub fn resolve_override_slot(slot: &str) -> Result<(String, u8), String> {
    let s = sanitize_slug(slot)?;
    builtin_material_defs().into_iter().find(|m| m.slug == s).map(|m| (m.slug, m.id)).ok_or_else(|| {
        format!(
            "unknown material slot '{slot}' for --override (valid: {})",
            builtin_ids(BuiltinKind::Material).join(", ")
        )
    })
}

fn read_custom_slot_meta(custom_dir: &Path, slot: &str) -> crate::starter::CustomSlotMeta {
    let path = custom_dir.join(format!("{slot}.toml"));
    fs::read_to_string(&path)
        .ok()
        .and_then(|raw| toml::from_str::<crate::starter::CustomSlotMeta>(&raw).ok())
        .unwrap_or_default()
}

/// Write `textures/custom/<slot>.toml` (source and emissive of a GPU slot override). Starts from
/// the existing file when it parses, so fields set by hand there (`scale`, `normal_convention`,
/// `image_upright`) are kept; keys that are not fields of [`crate::starter::CustomSlotMeta`], and
/// comments, are not.
fn write_custom_slot_meta(custom_dir: &Path, slot: &str, source: &str, emissive: [f32; 3]) -> Result<(), String> {
    let path = custom_dir.join(format!("{slot}.toml"));
    let mut meta = read_custom_slot_meta(custom_dir, slot);
    meta.source = source.into();
    meta.emissive = emissive;
    meta.emissive_strength = 1.0;
    fs::write(&path, toml::to_string_pretty(&meta).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write '{}': {e}", path.display()))
}

fn default_mat_pattern() -> String {
    "hex".into()
}
fn default_secondary_color() -> String {
    "#1e293b".into()
}
fn default_normal_strength() -> f32 {
    1.8
}
fn default_tile_scale() -> f32 {
    6.0
}
fn default_seed() -> u32 {
    42
}

#[derive(Clone, Debug)]
pub struct ForgedPbrOutput {
    pub slug: String,
    pub recipe_path: PathBuf,
    pub material_toml_path: PathBuf,
    pub albedo_path: PathBuf,
    pub normal_path: PathBuf,
    pub orm_path: PathBuf,
    pub custom_override_slot: Option<String>,
}

fn tile_hash(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let px = ix.rem_euclid(period) as u32;
    let py = iy.rem_euclid(period) as u32;
    let mut x = px.wrapping_mul(374_761_393) ^ py.wrapping_mul(668_265_263) ^ seed.wrapping_mul(2_246_822_519);
    x ^= x >> 13;
    x = x.wrapping_mul(1_274_126_177);
    x ^= x >> 16;
    (x & 0xFFFF) as f32 / 65535.0
}

fn tile_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    tile_noise_xy(u, v, period, period, seed)
}

/// Value noise that tiles over `u, v in [0, 1)` with `px` cells across and `py` cells down.
fn tile_noise_xy(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let x = u * px as f32;
    let y = v * py as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let h = |a: i32, b: i32| tile_hash(a.rem_euclid(px), b.rem_euclid(py), i32::MAX, seed);
    let a = h(ix, iy);
    let b = h(ix + 1, iy);
    let c = h(ix, iy + 1);
    let d = h(ix + 1, iy + 1);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

/// One texel of a recipe pattern at `(u, v)` (periodic with period 1 in both): `(blend, height,
/// ao, roughness offset, metallic offset, emission mask)`.
fn recipe_texel(pat: &str, scale: f32, period: i32, seed: u32, u: f32, v: f32) -> (f32, f32, f32, f32, f32, f32) {
    let n_lo = tile_noise(u, v, period, seed);
    let n_hi = tile_noise(u, v, period * 3, seed.wrapping_add(17));
    let fbm = n_lo * 0.65 + n_hi * 0.35;

    match pat {
        "brick" => {
            let row = (v * scale).floor();
            let shift = if (row as i32) % 2 == 0 { 0.0 } else { 0.5 };
            let fx = (u * scale * 0.5 + shift).fract();
            let fy = (v * scale).fract();
            let mortar = fx < 0.06 || fx > 0.94 || fy < 0.10 || fy > 0.90;
            if mortar {
                (1.0, 0.20 + n_hi * 0.1, 0.62, 0.14, -0.5, 0.0)
            } else {
                (fbm * 0.25, 0.72 + fbm * 0.24, 0.96, (fbm - 0.5) * 0.12, 0.0, 0.0)
            }
        }
        "hex" => {
            let sx = u * scale;
            let sy = v * scale;
            let gx = sx.fract() - 0.5;
            let gy = sy.fract() - 0.5;
            let edge = (gx.abs().max(gx.abs() * 0.5 + gy.abs() * 0.866) * 2.0).clamp(0.0, 1.0);
            let seam = edge > 0.82;
            if seam {
                (1.0, 0.22, 0.55, 0.12, -0.2, 0.9)
            } else {
                (fbm * 0.22, 0.78 + n_hi * 0.12, 0.96, (n_hi - 0.5) * 0.10, 0.0, 0.05)
            }
        }
        "marble" => {
            let wave = ((u * scale * 0.5 + v * scale * 0.5 + fbm * 2.8) * TAU).sin().abs();
            let vein = (1.0 - wave).powf(5.0);
            (vein, 0.55 + (1.0 - vein) * 0.28 + n_hi * 0.08, 0.92 + (1.0 - vein) * 0.08, vein * 0.14, 0.0, vein * 0.5)
        }
        "wood" | "planks" => {
            let plank = (v * scale).fract();
            let seam = plank < 0.05 || plank > 0.95;
            let grain = ((u * 2.0 + fbm * 1.4) * TAU * 3.0).sin() * 0.5 + 0.5;
            if seam {
                (1.0, 0.18, 0.52, 0.20, 0.0, 0.0)
            } else {
                (grain * 0.45, 0.64 + grain * 0.22, 0.94, (grain - 0.5) * 0.14, 0.0, 0.0)
            }
        }
        "metal" => {
            let brush = tile_noise_xy(u, v, period * 4, period, seed);
            let panel_x = (u * scale * 0.5).fract();
            let panel_y = (v * scale * 0.5).fract();
            let seam = panel_x < 0.03 || panel_y < 0.03;
            if seam {
                (1.0, 0.24, 0.56, 0.18, -0.15, 0.0)
            } else {
                (brush * 0.35, 0.74 + brush * 0.16, 0.97, (brush - 0.5) * 0.10, 0.05, 0.0)
            }
        }
        "neon" | "circuit" => {
            let gx = (u * scale).fract();
            let gy = (v * scale).fract();
            let trace = gx < 0.09 || gy < 0.09 || ((gx - 0.5).abs() < 0.05 && gy > 0.3);
            if trace {
                (1.0, 0.88, 1.0, -0.18, 0.15, 1.0)
            } else {
                (fbm * 0.2, 0.36 + n_hi * 0.14, 0.82, 0.08, 0.0, 0.0)
            }
        }
        "checker" | "tiles" => {
            let ix = (u * scale).floor() as i32;
            let iy = (v * scale).floor() as i32;
            let gx = (u * scale).fract();
            let gy = (v * scale).fract();
            let grout = gx < 0.05 || gy < 0.05;
            let alt = ((ix + iy) & 1) == 0;
            if grout {
                (0.65, 0.22, 0.60, 0.22, -0.4, 0.0)
            } else {
                (if alt { 0.08 } else { 0.92 }, 0.78 + n_hi * 0.08, 0.96, 0.0, 0.0, 0.0)
            }
        }
        "weave" => {
            let sx = (u * scale * TAU).sin();
            let sy = (v * scale * TAU).sin();
            let w = (sx * sy * 0.5 + 0.5).clamp(0.0, 1.0);
            (w, 0.35 + w * 0.55, 0.72 + w * 0.28, (1.0 - w) * 0.14, 0.0, 0.0)
        }
        "water" => {
            let r1 = ((u * scale * TAU) + fbm * 4.0).sin();
            let r2 = ((v * scale * TAU) - fbm * 3.5).cos();
            let w = ((r1 + r2) * 0.25 + 0.5).clamp(0.0, 1.0);
            (w, 0.45 + w * 0.35, 0.96, -0.05, 0.0, w * 0.15)
        }
        "organic" | "stone" => (fbm, 0.30 + fbm * 0.62, 0.72 + fbm * 0.28, (fbm - 0.5) * 0.18, 0.0, 0.0),
        _ => (fbm, 0.40 + fbm * 0.45, 0.85 + fbm * 0.15, 0.0, 0.0, 0.0),
    }
}

#[allow(clippy::type_complexity, reason = "the albedo, normal and ORM maps, named by both callers' destructuring")]
fn bake_recipe_pbr_maps(recipe: &MaterialRecipe, size: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    let c0 = parse_color(&recipe.base_color)?;
    let c1 = parse_color(&recipe.secondary_color)?;
    let emit = match recipe.emissive.as_deref() {
        Some(s) if !s.trim().is_empty() && !s.eq_ignore_ascii_case("none") => parse_color(s)?,
        _ => [0.0; 4],
    };
    let rough_base = recipe.roughness.clamp(0.03, 0.99);
    let metal_base = recipe.metallic.clamp(0.0, 1.0);
    // Even tile counts only: staggered bricks, half-scale panels and checkers wrap seamlessly.
    let scale = (recipe.tile_scale.clamp(2.0, 24.0) * 0.5).round() * 2.0;
    let period = (scale as i32).max(2);
    let pat = choose("material pattern", &recipe.pattern, MATERIAL_PATTERNS)?;

    let mut heights = vec![0.5f32; size * size];
    let mut albedo = vec![255u8; size * size * 4];
    let mut orm = vec![255u8; size * size * 4];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let (blend, h, ao, r_mod, m_mod, e_mask) = recipe_texel(&pat, scale, period, recipe.seed, u, v);

            let b = blend.clamp(0.0, 1.0);
            let col = [
                (c0[0] + (c1[0] - c0[0]) * b + emit[0] * e_mask * 0.45).clamp(0.0, 1.0),
                (c0[1] + (c1[1] - c0[1]) * b + emit[1] * e_mask * 0.45).clamp(0.0, 1.0),
                (c0[2] + (c1[2] - c0[2]) * b + emit[2] * e_mask * 0.45).clamp(0.0, 1.0),
            ];
            let idx = y * size + x;
            heights[idx] = h.clamp(0.0, 1.0);
            let p = idx * 4;
            albedo[p] = (col[0] * 255.0).round() as u8;
            albedo[p + 1] = (col[1] * 255.0).round() as u8;
            albedo[p + 2] = (col[2] * 255.0).round() as u8;
            albedo[p + 3] = 255;

            let ao_v = ao.clamp(0.0, 1.0);
            let r_v = (rough_base + r_mod).clamp(0.03, 0.99);
            let m_v = (metal_base + m_mod).clamp(0.0, 1.0);
            orm[p] = (ao_v * 255.0).round() as u8;
            orm[p + 1] = (r_v * 255.0).round() as u8;
            orm[p + 2] = (m_v * 255.0).round() as u8;
            // Alpha = emission mask (where the recipe's `emissive` colour glows on the GPU).
            orm[p + 3] = (e_mask.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    let normal = sobel_normal_from_heights(&heights, size, recipe.normal_strength.clamp(0.2, 6.0));
    Ok((albedo, normal, orm))
}

/// Load any PNG/JPG/WebP image and resample it to `256x256` RGBA8 bytes for GPU texture arrays.
pub fn load_rgba_256(path: &Path) -> Result<Vec<u8>, String> {
    let im = image::open(path)
        .map_err(|e| format!("open '{}': {e}", path.display()))?
        .resize_exact(256, 256, image::imageops::FilterType::Triangle)
        .to_rgba8();
    Ok(im.into_raw())
}

/// Derive a seamless wrap-around tangent-space normal map (`RGBA8`) from a heightfield using a 3x3 Sobel filter.
pub fn sobel_normal_from_heights(heights: &[f32], size: usize, strength: f32) -> Vec<u8> {
    let mut normal = vec![255u8; size * size * 4];
    let h_at = |x: isize, y: isize| -> f32 {
        let ux = x.rem_euclid(size as isize) as usize;
        let uy = y.rem_euclid(size as isize) as usize;
        heights[uy * size + ux]
    };
    for y in 0..size as isize {
        for x in 0..size as isize {
            let tl = h_at(x - 1, y - 1);
            let t = h_at(x, y - 1);
            let tr = h_at(x + 1, y - 1);
            let l = h_at(x - 1, y);
            let r = h_at(x + 1, y);
            let bl = h_at(x - 1, y + 1);
            let b = h_at(x, y + 1);
            let br = h_at(x + 1, y + 1);

            let dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
            let dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
            let n = normalize3([-dx * strength, -dy * strength, 1.0]);

            let p = ((y as usize) * size + (x as usize)) * 4;
            normal[p] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            normal[p + 3] = 255;
        }
    }
    normal
}

fn write_png_rgba(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir '{}': {e}", parent.display()))?;
    }
    let file = fs::File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
    let mut enc = png::Encoder::new(file, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header '{}': {e}", path.display()))?;
    writer.write_image_data(rgba).map_err(|e| format!("png data '{}': {e}", path.display()))
}

/// Which GPU slot a forged material overrides: the explicit `override_slot`, or its own slug when
/// that is a built-in material (allowed only with `replace_builtin`).
fn material_override_target(
    slug: &str,
    override_slot: Option<&str>,
    replace_builtin: bool,
) -> Result<Option<(String, u8)>, String> {
    let own = is_builtin_id(BuiltinKind::Material, slug);
    if own && !replace_builtin {
        check_builtin_collision(BuiltinKind::Material, slug, false)?;
    }
    match override_slot.filter(|s| !s.trim().is_empty()) {
        Some(s) => resolve_override_slot(s).map(Some),
        None if own => resolve_override_slot(slug).map(Some),
        None => Ok(None),
    }
}

/// Compile a [`MaterialRecipe`] into `assets/recipes/materials/<slug>.toml`, `assets/materials/<slug>.toml`,
/// seamless `256x256` Albedo/Normal/ORM `.png`s, and optional GPU custom override slot.
///
/// Errors: unknown `pattern`, unparseable colours, an `override_slot` that is not a built-in
/// material, a slug that is a built-in material without `replace_builtin`, or an unreadable
/// catalog. When overriding, the maps and `textures/custom/<slot>.toml` (with the recipe's
/// emissive colour; the ORM alpha holds the emission mask) are written for the GPU.
pub fn build_material_recipe(assets_dir: &Path, recipe: &MaterialRecipe) -> Result<ForgedPbrOutput, String> {
    let slug = sanitize_slug(&recipe.slug)?;
    let target = material_override_target(&slug, recipe.override_slot.as_deref(), recipe.replace_builtin)?;
    ensure_catalogs_readable(assets_dir)?;
    let (albedo, normal, orm) = bake_recipe_pbr_maps(recipe, 256)?;
    let c0 = parse_color(&recipe.base_color)?;
    let c1 = parse_color(&recipe.secondary_color)?;
    let emit = match recipe.emissive.as_deref() {
        Some(s) if !s.trim().is_empty() && !s.eq_ignore_ascii_case("none") => parse_color(s)?,
        _ => [0.0; 4],
    };

    let recipes_dir = assets_dir.join("recipes/materials");
    let mats_dir = assets_dir.join("materials");
    let tex_dir = assets_dir.join("textures");
    fs::create_dir_all(&recipes_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&mats_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&tex_dir).map_err(|e| e.to_string())?;

    let recipe_path = recipes_dir.join(format!("{slug}.toml"));
    let recipe_toml = toml::to_string_pretty(recipe).map_err(|e| e.to_string())?;
    fs::write(&recipe_path, recipe_toml).map_err(|e| e.to_string())?;

    let albedo_path = tex_dir.join(format!("{slug}_albedo.png"));
    let normal_path = tex_dir.join(format!("{slug}_normal.png"));
    let orm_path = tex_dir.join(format!("{slug}_orm.png"));
    write_png_rgba(&albedo_path, 256, 256, &albedo)?;
    write_png_rgba(&normal_path, 256, 256, &normal)?;
    write_png_rgba(&orm_path, 256, 256, &orm)?;

    let def = MaterialAssetDef {
        id: target.as_ref().map(|t| t.1).unwrap_or(UNBOUND_MATERIAL_ID),
        slug: slug.clone(),
        category: recipe.category.clone(),
        display_name: if recipe.display_name.trim().is_empty() {
            title_case(&slug)
        } else {
            recipe.display_name.clone()
        },
        base_color: [c0[0], c0[1], c0[2]],
        secondary_color: [c1[0], c1[1], c1[2]],
        roughness: recipe.roughness.clamp(0.03, 0.99),
        metallic: recipe.metallic.clamp(0.0, 1.0),
        normal_strength: recipe.normal_strength,
        emissive: [emit[0], emit[1], emit[2]],
        albedo_map: format!("textures/{slug}_albedo.png"),
        normal_map: format!("textures/{slug}_normal.png"),
        orm_map: format!("textures/{slug}_orm.png"),
    };
    let material_toml_path = mats_dir.join(format!("{slug}.toml"));
    fs::write(&material_toml_path, toml::to_string_pretty(&def).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

    // If overriding a GPU material slot (0..127), write into `assets/textures/custom/<slot>_*.png`!
    if let Some((slot, _)) = &target {
        let custom_dir = assets_dir.join("textures/custom");
        fs::create_dir_all(&custom_dir).map_err(|e| e.to_string())?;
        write_png_rgba(&custom_dir.join(format!("{slot}_albedo.png")), 256, 256, &albedo)?;
        write_png_rgba(&custom_dir.join(format!("{slot}_normal.png")), 256, 256, &normal)?;
        write_png_rgba(&custom_dir.join(format!("{slot}_orm.png")), 256, 256, &orm)?;
        write_custom_slot_meta(&custom_dir, slot, &slug, [emit[0], emit[1], emit[2]])?;
    }

    upsert_material_in_manifest(assets_dir, &def)?;

    Ok(ForgedPbrOutput {
        slug,
        recipe_path,
        material_toml_path,
        albedo_path,
        normal_path,
        orm_path,
        custom_override_slot: target.map(|t| t.0),
    })
}

/// sRGB-encoded 8-bit value to linear 8-bit (the custom PBR layers are sampled as linear data).
fn srgb8_to_linear8(c: u8) -> u8 {
    let s = c as f32 / 255.0;
    let l = if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
    (l * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Import ANY single image file (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tga`), resample to
/// `256x256` RGBA8, and automatically synthesize tangent-space `_normal.png` + `_orm.png`!
///
/// The photo's sRGB bytes are stored as given (the renderer decodes albedo once); the height field
/// for the generated normal and ORM maps is taken from its linear luminance. `override_slot` must
/// be a built-in material; a slug that is itself a built-in material is refused unless `force`.
#[allow(clippy::too_many_arguments)]
pub fn import_image_as_pbr(
    image_path: &Path,
    assets_dir: &Path,
    slug: &str,
    override_slot: Option<&str>,
    roughness: f32,
    metallic: f32,
    normal_strength: f32,
    force: bool,
) -> Result<ForgedPbrOutput, String> {
    let clean_slug = sanitize_slug(slug)?;
    let target = material_override_target(&clean_slug, override_slot, force)?;
    ensure_catalogs_readable(assets_dir)?;
    let img = image::open(image_path).map_err(|e| format!("failed to open image '{}': {e}", image_path.display()))?;
    let resized = img.resize_exact(256, 256, image::imageops::FilterType::Triangle).to_rgba8();
    let albedo_srgb = resized.into_raw();
    let mut lin = albedo_srgb.clone();
    for px in lin.as_chunks_mut::<4>().0 {
        px[0] = srgb8_to_linear8(px[0]);
        px[1] = srgb8_to_linear8(px[1]);
        px[2] = srgb8_to_linear8(px[2]);
    }

    // Compute luminance heightfield & crevice AO + micro-roughness variation from linearised bytes.
    let mut heights = vec![0.5f32; 256 * 256];
    let mut orm = vec![255u8; 256 * 256 * 4];
    for i in 0..(256 * 256) {
        let r = lin[i * 4] as f32 / 255.0;
        let g = lin[i * 4 + 1] as f32 / 255.0;
        let b = lin[i * 4 + 2] as f32 / 255.0;
        let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0).sqrt();
        heights[i] = lum;
        let ao = (0.68 + lum * 0.32).clamp(0.0, 1.0);
        let rough = (roughness + (0.5 - lum) * 0.18).clamp(0.04, 0.98);
        let metal = metallic.clamp(0.0, 1.0);
        orm[i * 4] = (ao * 255.0).round() as u8;
        orm[i * 4 + 1] = (rough * 255.0).round() as u8;
        orm[i * 4 + 2] = (metal * 255.0).round() as u8;
        orm[i * 4 + 3] = 0; // no emission
    }
    let normal = sobel_normal_from_heights(&heights, 256, normal_strength.clamp(0.3, 6.0));

    let tex_dir = assets_dir.join("textures");
    let mats_dir = assets_dir.join("materials");
    fs::create_dir_all(&tex_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&mats_dir).map_err(|e| e.to_string())?;

    let albedo_path = tex_dir.join(format!("{clean_slug}_albedo.png"));
    let normal_path = tex_dir.join(format!("{clean_slug}_normal.png"));
    let orm_path = tex_dir.join(format!("{clean_slug}_orm.png"));
    write_png_rgba(&albedo_path, 256, 256, &albedo_srgb)?;
    write_png_rgba(&normal_path, 256, 256, &normal)?;
    write_png_rgba(&orm_path, 256, 256, &orm)?;

    if let Some((ov, _)) = &target {
        let custom_dir = assets_dir.join("textures/custom");
        fs::create_dir_all(&custom_dir).map_err(|e| e.to_string())?;
        write_png_rgba(&custom_dir.join(format!("{ov}_albedo.png")), 256, 256, &albedo_srgb)?;
        write_png_rgba(&custom_dir.join(format!("{ov}_normal.png")), 256, 256, &normal)?;
        write_png_rgba(&custom_dir.join(format!("{ov}_orm.png")), 256, 256, &orm)?;
        write_custom_slot_meta(&custom_dir, ov, &clean_slug, [0.0; 3])?;
    }

    let def = MaterialAssetDef {
        id: target.as_ref().map(|t| t.1).unwrap_or(UNBOUND_MATERIAL_ID),
        slug: clean_slug.clone(),
        category: "imported".into(),
        display_name: title_case(&clean_slug),
        base_color: [0.8, 0.8, 0.8],
        secondary_color: [0.4, 0.4, 0.4],
        roughness: roughness.clamp(0.04, 0.98),
        metallic: metallic.clamp(0.0, 1.0),
        normal_strength,
        emissive: [0.0; 3],
        albedo_map: format!("textures/{clean_slug}_albedo.png"),
        normal_map: format!("textures/{clean_slug}_normal.png"),
        orm_map: format!("textures/{clean_slug}_orm.png"),
    };
    let material_toml_path = mats_dir.join(format!("{clean_slug}.toml"));
    fs::write(&material_toml_path, toml::to_string_pretty(&def).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    upsert_material_in_manifest(assets_dir, &def)?;

    Ok(ForgedPbrOutput {
        slug: clean_slug,
        recipe_path: image_path.to_path_buf(),
        material_toml_path,
        albedo_path,
        normal_path,
        orm_path,
        custom_override_slot: target.map(|t| t.0),
    })
}

/// Maps of a scanned or library material for [`import_material_maps`]. Build with
/// [`MaterialImport::new`] and set fields.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct MaterialImport {
    /// Built-in material slug (or numeric id `0..128`) whose look the maps override.
    pub slot: String,
    /// Base colour, sRGB-encoded (alpha kept).
    pub albedo: PathBuf,
    /// Tangent-space normal map and its convention (required together).
    pub normal: Option<(PathBuf, crate::starter::NormalConvention)>,
    /// Packed occlusion (r), roughness (g), metallic (b); excludes `ao`, `roughness_map`, `metallic_map`.
    pub orm: Option<PathBuf>,
    pub ao: Option<PathBuf>,
    pub roughness_map: Option<PathBuf>,
    pub metallic_map: Option<PathBuf>,
    /// Constant roughness / metallic where no map is given (default: the slot's built-in values).
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    /// Linear emissive colour (default black) and its per-texel mask (luminance of the image,
    /// default: everywhere when the colour is not black).
    pub emissive: [f32; 3],
    pub emission_mask: Option<PathBuf>,
    /// Stored side: `None` = the albedo's larger side rounded down to a power of two, clamped to
    /// `256..=2048`; else one of `256`, `512`, `1024`, `2048`.
    pub size: Option<u32>,
    /// Image size in cells, `(0, 1]`; up to 64 with `world_uv` (default `1.0`).
    pub scale: f32,
    pub image_upright: bool,
    /// `true` to sample floors, ceilings and walls in continuous patch texture space.
    pub world_uv: bool,
    /// Two-octave slow albedo/roughness variation in `0..=1` (world-UV slots only).
    pub macro_strength: f32,
    /// `true` to blend three projections on steep floors and ceilings (needs `world_uv`).
    pub triplanar: bool,
    /// Replace existing `textures/custom/<slot>_*` files.
    pub force: bool,
}

impl MaterialImport {
    pub fn new(slot: &str, albedo: impl Into<PathBuf>) -> Self {
        Self { slot: slot.to_string(), albedo: albedo.into(), scale: 1.0, ..Self::default() }
    }
}

/// What [`import_material_maps`] did: the slot slug, the stored side, every file written, and one
/// line per input saying what was taken from it (channel, size before and after) or defaulted.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialImportReport {
    pub slot: String,
    pub size: u32,
    pub written: Vec<PathBuf>,
    pub notes: Vec<String>,
}

fn resolve_material_import_slot(slot: &str) -> Result<MaterialAssetDef, String> {
    let trimmed = slot.trim();
    if let Ok(id) = trimmed.parse::<u8>()
        && id < 128
        && let Some(def) = builtin_material_defs().into_iter().find(|m| m.id == id)
    {
        return Ok(def);
    }
    let (slug, _) = resolve_override_slot(slot)?;
    builtin_material_defs()
        .into_iter()
        .find(|m| m.slug == slug)
        .ok_or_else(|| format!("unknown material slot '{slot}'"))
}

fn open_material_map(role: &str, path: &Path, notes: &mut Vec<String>) -> Result<image::RgbaImage, String> {
    let dyn_img = image::open(path).map_err(|e| format!("{role} map '{}': {e}", path.display()))?;
    let ct = dyn_img.color();
    if matches!(
        ct,
        image::ColorType::L16
            | image::ColorType::La16
            | image::ColorType::Rgb16
            | image::ColorType::Rgba16
            | image::ColorType::Rgb32F
            | image::ColorType::Rgba32F
    ) {
        notes.push(format!("{role} '{}': 16-bit input reduced to 8 bits", path.display()));
    }
    Ok(dyn_img.to_rgba8())
}

fn resize_material_map(
    role: &str,
    path: &Path,
    img: &image::RgbaImage,
    size: u32,
    detail: &str,
    notes: &mut Vec<String>,
) -> image::RgbaImage {
    let (w, h) = img.dimensions();
    let stretched = if w != h { ", stretched to square" } else { "" };
    if w != size || h != size {
        notes.push(format!("{role} '{}': {detail}, resized {w}x{h} -> {size}x{size}{stretched}", path.display()));
        image::imageops::resize(img, size, size, image::imageops::FilterType::Triangle)
    } else {
        notes.push(format!("{role} '{}': {detail}, kept at {w}x{h}", path.display()));
        img.clone()
    }
}

/// Pack `req`'s maps into `<assets_dir>/textures/custom/<slot>_{albedo,normal,orm}.png` and
/// `<slot>.toml` (side-car with `source`, `emissive`, `scale`, `normal_convention`,
/// `image_upright`). Errors (nothing is written): unknown slot; a missing or undecodable file;
/// `orm` together with `ao`, `roughness_map` or `metallic_map`; a size not in `[256, 512, 1024,
/// 2048]`; a non-finite or out-of-range `roughness`, `metallic` (`0..=1`), `emissive` (finite,
/// `>= 0`) or `scale` (`checked_override_scale`); existing custom files for the slot without
/// `force`.
pub fn import_material_maps(assets_dir: &Path, req: &MaterialImport) -> Result<MaterialImportReport, String> {
    let def = resolve_material_import_slot(&req.slot)?;
    let slug = def.slug.clone();

    if req.orm.is_some() && (req.ao.is_some() || req.roughness_map.is_some() || req.metallic_map.is_some()) {
        return Err("cannot combine orm with ao, roughness_map, or metallic_map".into());
    }
    if let Some(s) = req.size
        && !matches!(s, 256 | 512 | 1024 | 2048)
    {
        return Err(format!("size must be one of 256, 512, 1024, 2048 (got {s})"));
    }
    if let Some(r) = req.roughness
        && !(r.is_finite() && (0.0..=1.0).contains(&r))
    {
        return Err(format!("roughness {r} must be finite and in [0, 1]"));
    }
    if let Some(m) = req.metallic
        && !(m.is_finite() && (0.0..=1.0).contains(&m))
    {
        return Err(format!("metallic {m} must be finite and in [0, 1]"));
    }
    if !req.emissive.iter().all(|c| c.is_finite() && *c >= 0.0) {
        return Err(format!("emissive {:?} must be finite and >= 0", req.emissive));
    }
    let scale = crate::starter::checked_slot_scale(req.scale, req.world_uv)?;
    let macro_strength = crate::starter::checked_macro_strength(req.macro_strength)?;
    if req.triplanar && !req.world_uv {
        return Err("triplanar needs world_uv (pass --world-uv)".into());
    }

    let custom_dir = assets_dir.join("textures/custom");
    let dst_albedo = custom_dir.join(format!("{slug}_albedo.png"));
    let dst_normal = custom_dir.join(format!("{slug}_normal.png"));
    let dst_orm = custom_dir.join(format!("{slug}_orm.png"));
    let dst_meta = custom_dir.join(format!("{slug}.toml"));
    if !req.force && [&dst_albedo, &dst_normal, &dst_orm, &dst_meta].iter().any(|p| p.exists()) {
        return Err(format!(
            "override files for material slot '{slug}' already exist in '{}' (pass --force to replace)",
            custom_dir.display()
        ));
    }

    let mut notes = Vec::new();
    if let Some(msg) = crate::starter::scale_seam_warning(scale, req.world_uv) {
        notes.push(msg);
    }
    if macro_strength > 0.0 && !req.world_uv {
        notes.push("macro_strength needs world_uv (stored but unused)".into());
    }

    // 1. Albedo (sRGB, alpha kept).
    let alb_src = open_material_map("albedo", &req.albedo, &mut notes)?;
    let (aw, ah) = alb_src.dimensions();
    let size = match req.size {
        Some(s) => s,
        None => {
            let largest = aw.max(ah).max(1);
            let pow2 = 1u32 << (31 - largest.leading_zeros());
            pow2.clamp(256, 2048)
        }
    };
    let alb_resized = resize_material_map("albedo", &req.albedo, &alb_src, size, "sRGB RGBA", &mut notes);
    let albedo_bytes = alb_resized.into_raw();

    // 2. Normal (resized, per-texel re-normalised, kept in the file's declared convention).
    let pixel_count = (size as usize) * (size as usize);
    let normal_bytes = if let Some((norm_path, conv)) = &req.normal {
        let conv_name = match conv {
            crate::starter::NormalConvention::OpenGl => "OpenGL (+Y)",
            crate::starter::NormalConvention::DirectX => "DirectX (-Y)",
        };
        let nsrc = open_material_map("normal", norm_path, &mut notes)?;
        let nres = resize_material_map(
            "normal",
            norm_path,
            &nsrc,
            size,
            &format!("normal {conv_name}, renormalised"),
            &mut notes,
        );
        let mut raw = nres.into_raw();
        for px in raw.as_chunks_mut::<4>().0 {
            let x = px[0] as f32 / 255.0 * 2.0 - 1.0;
            let y = px[1] as f32 / 255.0 * 2.0 - 1.0;
            let z = px[2] as f32 / 255.0 * 2.0 - 1.0;
            let len = (x * x + y * y + z * z).sqrt();
            let (nx, ny, nz) = if len < 1.0e-3 { (0.0, 0.0, 1.0) } else { (x / len, y / len, z / len) };
            px[0] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            px[3] = 255;
        }
        raw
    } else {
        notes.push(format!("normal: defaulted to flat ({size}x{size})"));
        let mut flat = vec![0u8; pixel_count * 4];
        for px in flat.as_chunks_mut::<4>().0 {
            *px = [128, 128, 255, 255];
        }
        flat
    };

    // 3. ORM (R = occlusion, G = roughness, B = metallic, A = emission mask).
    let mut orm_bytes = vec![0u8; pixel_count * 4];
    if let Some(orm_path) = &req.orm {
        let osrc = open_material_map("orm", orm_path, &mut notes)?;
        let ores = resize_material_map("orm", orm_path, &osrc, size, "packed ORM (R/G/B)", &mut notes);
        let raw = ores.into_raw();
        for (dst, src) in orm_bytes.as_chunks_mut::<4>().0.iter_mut().zip(raw.as_chunks::<4>().0) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    } else {
        if let Some(ao_path) = &req.ao {
            let src = open_material_map("ao", ao_path, &mut notes)?;
            let res = resize_material_map("ao", ao_path, &src, size, "red channel -> ORM.r", &mut notes);
            for (dst, px) in orm_bytes.as_chunks_mut::<4>().0.iter_mut().zip(res.as_raw().as_chunks::<4>().0) {
                dst[0] = px[0];
            }
        } else {
            notes.push("ao: defaulted to 1.0 (255)".into());
            for dst in orm_bytes.as_chunks_mut::<4>().0 {
                dst[0] = 255;
            }
        }
        if let Some(r_path) = &req.roughness_map {
            let src = open_material_map("roughness", r_path, &mut notes)?;
            let res = resize_material_map("roughness", r_path, &src, size, "red channel -> ORM.g", &mut notes);
            for (dst, px) in orm_bytes.as_chunks_mut::<4>().0.iter_mut().zip(res.as_raw().as_chunks::<4>().0) {
                dst[1] = px[0];
            }
        } else {
            let r_val = req.roughness.unwrap_or(def.roughness).clamp(0.0, 1.0);
            let r_byte = (r_val * 255.0).round() as u8;
            let origin = if req.roughness.is_some() { "constant" } else { "slot default" };
            notes.push(format!("roughness: {origin} {r_val:.3} ({r_byte})"));
            for dst in orm_bytes.as_chunks_mut::<4>().0 {
                dst[1] = r_byte;
            }
        }
        if let Some(m_path) = &req.metallic_map {
            let src = open_material_map("metallic", m_path, &mut notes)?;
            let res = resize_material_map("metallic", m_path, &src, size, "red channel -> ORM.b", &mut notes);
            for (dst, px) in orm_bytes.as_chunks_mut::<4>().0.iter_mut().zip(res.as_raw().as_chunks::<4>().0) {
                dst[2] = px[0];
            }
        } else {
            let m_val = req.metallic.unwrap_or(def.metallic).clamp(0.0, 1.0);
            let m_byte = (m_val * 255.0).round() as u8;
            let origin = if req.metallic.is_some() { "constant" } else { "slot default" };
            notes.push(format!("metallic: {origin} {m_val:.3} ({m_byte})"));
            for dst in orm_bytes.as_chunks_mut::<4>().0 {
                dst[2] = m_byte;
            }
        }
    }

    // Emission mask -> ORM alpha.
    let has_emissive = req.emissive.iter().any(|&c| c > 0.0);
    if let Some(em_path) = &req.emission_mask {
        let src = open_material_map("emission_mask", em_path, &mut notes)?;
        let res = resize_material_map("emission_mask", em_path, &src, size, "Rec.709 luminance -> ORM.a", &mut notes);
        for (dst, px) in orm_bytes.as_chunks_mut::<4>().0.iter_mut().zip(res.as_raw().as_chunks::<4>().0) {
            let lum = 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
            dst[3] = lum.round().clamp(0.0, 255.0) as u8;
        }
    } else if has_emissive {
        notes.push("emission_mask: defaulted to full (255, uniform emissive)".into());
        for dst in orm_bytes.as_chunks_mut::<4>().0 {
            dst[3] = 255;
        }
    }

    // 4. Side-car metadata.
    let mut source_parts = vec![format!("albedo={}", req.albedo.display())];
    if let Some((p, _)) = &req.normal {
        source_parts.push(format!("normal={}", p.display()));
    }
    if let Some(p) = &req.orm {
        source_parts.push(format!("orm={}", p.display()));
    } else {
        if let Some(p) = &req.ao {
            source_parts.push(format!("ao={}", p.display()));
        }
        if let Some(p) = &req.roughness_map {
            source_parts.push(format!("roughness={}", p.display()));
        }
        if let Some(p) = &req.metallic_map {
            source_parts.push(format!("metallic={}", p.display()));
        }
    }
    if let Some(p) = &req.emission_mask {
        source_parts.push(format!("emission_mask={}", p.display()));
    }

    let mut meta = read_custom_slot_meta(&custom_dir, &slug);
    meta.source = format!("import-material: {}", source_parts.join("; "));
    meta.emissive = req.emissive;
    meta.emissive_strength = 1.0;
    meta.scale = scale;
    if let Some((_, conv)) = &req.normal {
        meta.normal_convention = *conv;
    }
    meta.image_upright = req.image_upright;
    meta.world_uv = req.world_uv;
    meta.macro_strength = macro_strength;
    meta.triplanar = req.triplanar;
    let meta_toml = toml::to_string_pretty(&meta).map_err(|e| e.to_string())?;

    // 5. Stage all four files in `custom_dir`, then rename into place once every write succeeds.
    fs::create_dir_all(&custom_dir).map_err(|e| format!("create '{}': {e}", custom_dir.display()))?;
    static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tag = format!(".tmp_{}_{}", std::process::id(), STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let tmp_albedo = custom_dir.join(format!("{tag}_{slug}_albedo.png"));
    let tmp_normal = custom_dir.join(format!("{tag}_{slug}_normal.png"));
    let tmp_orm = custom_dir.join(format!("{tag}_{slug}_orm.png"));
    let tmp_meta = custom_dir.join(format!("{tag}_{slug}.toml"));
    let cleanup = || {
        let _ = fs::remove_file(&tmp_albedo);
        let _ = fs::remove_file(&tmp_normal);
        let _ = fs::remove_file(&tmp_orm);
        let _ = fs::remove_file(&tmp_meta);
    };
    if let Err(e) = write_png_rgba(&tmp_albedo, size, size, &albedo_bytes)
        .and_then(|()| write_png_rgba(&tmp_normal, size, size, &normal_bytes))
        .and_then(|()| write_png_rgba(&tmp_orm, size, size, &orm_bytes))
        .and_then(|()| fs::write(&tmp_meta, meta_toml).map_err(|e| format!("write '{}': {e}", tmp_meta.display())))
    {
        cleanup();
        return Err(e);
    }
    for (src, dst) in [
        (&tmp_albedo, &dst_albedo),
        (&tmp_normal, &dst_normal),
        (&tmp_orm, &dst_orm),
        (&tmp_meta, &dst_meta),
    ] {
        if let Err(e) = fs::rename(src, dst) {
            cleanup();
            return Err(format!("rename '{}' -> '{}': {e}", src.display(), dst.display()));
        }
    }

    if size > 256 {
        notes.push(format!(
            "Stored at {size}x{size}; cell-material overrides are rendered at 256x256 until larger cell textures land (the loader resamples)."
        ));
    }

    Ok(MaterialImportReport { slot: slug, size, written: vec![dst_albedo, dst_normal, dst_orm, dst_meta], notes })
}

// ============================================================================
// 3. DECLARATIVE SFX / AMBIENCE RECIPE (`.toml` -> `.wav`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SfxRecipe {
    pub id: String,
    #[serde(default = "default_bus_sfx")]
    pub bus: String,
    #[serde(default = "default_custom_cat")]
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_sfx_dur")]
    pub duration_secs: f32,
    #[serde(default)]
    pub looping: bool,
    /// `"sine"`, `"square"`, `"saw"`, `"triangle"`, `"noise"`, `"bell"`.
    #[serde(default = "default_wave_sine")]
    pub waveform: String,
    #[serde(default = "default_freq_start")]
    pub freq_start: f32,
    #[serde(default = "default_freq_end")]
    pub freq_end: f32,
    #[serde(default = "default_h2")]
    pub harmonic2: f32,
    #[serde(default = "default_h3")]
    pub harmonic3: f32,
    #[serde(default)]
    pub noise_mix: f32,
    #[serde(default = "default_attack")]
    pub attack_secs: f32,
    #[serde(default = "default_decay")]
    pub decay_rate: f32,
    #[serde(default)]
    pub vibrato_hz: f32,
    #[serde(default)]
    pub vibrato_depth: f32,
    #[serde(default = "default_gain")]
    pub gain: f32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Must be `true` when `id` is a built-in audio clip (the recipe then replaces it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replace_builtin: bool,
}

fn default_bus_sfx() -> String {
    "sfx".into()
}
fn default_sfx_dur() -> f32 {
    0.45
}
fn default_wave_sine() -> String {
    "sine".into()
}
fn default_freq_start() -> f32 {
    440.0
}
fn default_freq_end() -> f32 {
    220.0
}
fn default_h2() -> f32 {
    0.25
}
fn default_h3() -> f32 {
    0.10
}
fn default_attack() -> f32 {
    0.01
}
fn default_decay() -> f32 {
    5.5
}
fn default_gain() -> f32 {
    0.72
}

/// Generate a curated [`SfxRecipe`] from 10 instant presets:
/// `"laser"`, `"explosion"`, `"jump"`, `"chime"`, `"footstep"`, `"portal"`, `"impact"`, `"whoosh"`, `"voice"`, `"ambient"`.
pub fn sfx_recipe_from_preset(
    slug: &str,
    preset: &str,
    freq_override: Option<f32>,
    dur_override: Option<f32>,
) -> Result<SfxRecipe, String> {
    let id = sanitize_slug(slug)?;
    let title = title_case(&id);
    let preset = choose("SFX preset", preset, SFX_PRESETS)?;
    let mut r = match preset.as_str() {
        "laser" | "plasma" | "zap" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "combat".into(),
            description: format!("High-energy laser bolt '{title}'"),
            duration_secs: 0.34,
            looping: false,
            waveform: "saw".into(),
            freq_start: 1180.0,
            freq_end: 170.0,
            harmonic2: 0.35,
            harmonic3: 0.18,
            noise_mix: 0.12,
            attack_secs: 0.005,
            decay_rate: 8.5,
            vibrato_hz: 24.0,
            vibrato_depth: 0.04,
            gain: 0.75,
            seed: 101,
            replace_builtin: false,
        },
        "explosion" | "boom" | "blast" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "combat".into(),
            description: format!("Sub-bass explosion shockwave '{title}'"),
            duration_secs: 0.95,
            looping: false,
            waveform: "noise".into(),
            freq_start: 120.0,
            freq_end: 34.0,
            harmonic2: 0.45,
            harmonic3: 0.20,
            noise_mix: 0.78,
            attack_secs: 0.008,
            decay_rate: 3.4,
            vibrato_hz: 8.0,
            vibrato_depth: 0.08,
            gain: 0.85,
            seed: 202,
            replace_builtin: false,
        },
        "jump" | "boing" | "bounce" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "physics".into(),
            description: format!("Kinetic upward jump boost '{title}'"),
            duration_secs: 0.38,
            looping: false,
            waveform: "triangle".into(),
            freq_start: 180.0,
            freq_end: 660.0,
            harmonic2: 0.30,
            harmonic3: 0.12,
            noise_mix: 0.06,
            attack_secs: 0.01,
            decay_rate: 5.5,
            vibrato_hz: 16.0,
            vibrato_depth: 0.05,
            gain: 0.72,
            seed: 303,
            replace_builtin: false,
        },
        "chime" | "ui" | "pickup" => SfxRecipe {
            id: id.clone(),
            bus: "ui".into(),
            category: "ui".into(),
            description: format!("Crystalline harmonic pickup chime '{title}'"),
            duration_secs: 0.58,
            looping: false,
            waveform: "bell".into(),
            freq_start: 660.0,
            freq_end: 990.0,
            harmonic2: 0.42,
            harmonic3: 0.26,
            noise_mix: 0.0,
            attack_secs: 0.008,
            decay_rate: 4.8,
            vibrato_hz: 5.5,
            vibrato_depth: 0.015,
            gain: 0.68,
            seed: 404,
            replace_builtin: false,
        },
        "footstep" | "step" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "footstep".into(),
            description: format!("Crisp surface footstep impact '{title}'"),
            duration_secs: 0.20,
            looping: false,
            waveform: "noise".into(),
            freq_start: 185.0,
            freq_end: 72.0,
            harmonic2: 0.20,
            harmonic3: 0.08,
            noise_mix: 0.62,
            attack_secs: 0.004,
            decay_rate: 16.0,
            vibrato_hz: 0.0,
            vibrato_depth: 0.0,
            gain: 0.65,
            seed: 505,
            replace_builtin: false,
        },
        "portal" | "warp" | "magic" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "portal".into(),
            description: format!("Shimmering dimensional portal warp '{title}'"),
            duration_secs: 0.85,
            looping: false,
            waveform: "bell".into(),
            freq_start: 260.0,
            freq_end: 780.0,
            harmonic2: 0.52,
            harmonic3: 0.34,
            noise_mix: 0.14,
            attack_secs: 0.05,
            decay_rate: 2.6,
            vibrato_hz: 9.0,
            vibrato_depth: 0.09,
            gain: 0.72,
            seed: 606,
            replace_builtin: false,
        },
        "impact" | "hit" | "smash" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "physics".into(),
            description: format!("Solid rigid-body collision thud '{title}'"),
            duration_secs: 0.32,
            looping: false,
            waveform: "triangle".into(),
            freq_start: 210.0,
            freq_end: 65.0,
            harmonic2: 0.32,
            harmonic3: 0.15,
            noise_mix: 0.48,
            attack_secs: 0.004,
            decay_rate: 10.5,
            vibrato_hz: 0.0,
            vibrato_depth: 0.0,
            gain: 0.78,
            seed: 707,
            replace_builtin: false,
        },
        "whoosh" | "wind" | "swipe" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "physics".into(),
            description: format!("Aerodynamic motion whoosh '{title}'"),
            duration_secs: 0.48,
            looping: false,
            waveform: "noise".into(),
            freq_start: 280.0,
            freq_end: 540.0,
            harmonic2: 0.15,
            harmonic3: 0.05,
            noise_mix: 0.82,
            attack_secs: 0.12,
            decay_rate: 4.5,
            vibrato_hz: 4.0,
            vibrato_depth: 0.10,
            gain: 0.68,
            seed: 808,
            replace_builtin: false,
        },
        "voice" | "npc" | "talk" => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "npc".into(),
            description: format!("Synthesized expressive NPC voice '{title}'"),
            duration_secs: 0.36,
            looping: false,
            waveform: "triangle".into(),
            freq_start: 310.0,
            freq_end: 390.0,
            harmonic2: 0.48,
            harmonic3: 0.25,
            noise_mix: 0.05,
            attack_secs: 0.02,
            decay_rate: 4.2,
            vibrato_hz: 11.0,
            vibrato_depth: 0.07,
            gain: 0.66,
            seed: 909,
            replace_builtin: false,
        },
        "ambient" | "drone" | "loop" => SfxRecipe {
            id: id.clone(),
            bus: "ambience".into(),
            category: "environment".into(),
            description: format!("Seamless looping ambient bed '{title}'"),
            duration_secs: 2.0,
            looping: true,
            waveform: "sine".into(),
            freq_start: 110.0,
            freq_end: 110.0,
            harmonic2: 0.35,
            harmonic3: 0.22,
            noise_mix: 0.22,
            attack_secs: 0.05,
            decay_rate: 0.0,
            vibrato_hz: 0.5,
            vibrato_depth: 0.04,
            gain: 0.48,
            seed: 1010,
            replace_builtin: false,
        },
        _ => SfxRecipe {
            id: id.clone(),
            bus: "sfx".into(),
            category: "custom".into(),
            description: format!("Custom synthesized SFX '{title}'"),
            duration_secs: 0.45,
            looping: false,
            waveform: "sine".into(),
            freq_start: 520.0,
            freq_end: 260.0,
            harmonic2: 0.28,
            harmonic3: 0.12,
            noise_mix: 0.10,
            attack_secs: 0.01,
            decay_rate: 6.0,
            vibrato_hz: 6.0,
            vibrato_depth: 0.02,
            gain: 0.72,
            seed: 42,
            replace_builtin: false,
        },
    };
    if let Some(f) = freq_override {
        let ratio = if r.freq_start > 1.0 { r.freq_end / r.freq_start } else { 1.0 };
        r.freq_start = f.clamp(25.0, 8_000.0);
        r.freq_end = (r.freq_start * ratio).clamp(25.0, 8_000.0);
    }
    if let Some(d) = dur_override {
        r.duration_secs = d.clamp(0.08, 12.0);
    }
    Ok(r)
}

fn synth_osc(wave: &str, phase: f32) -> f32 {
    let p = phase.rem_euclid(TAU);
    match wave {
        "square" => {
            if p < PI {
                1.0
            } else {
                -1.0
            }
        }
        "saw" => (p / PI) - 1.0,
        "triangle" => 1.0 - 4.0 * ((p / TAU) - 0.5).abs(),
        "bell" => p.sin() * 0.65 + (p * 2.756).sin() * 0.25 + (p * 5.404).sin() * 0.10,
        _ => p.sin(),
    }
}

fn pseudo_noise(idx: u32, seed: u32) -> f32 {
    let mut x = idx.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    ((x & 0xFFFF) as f32 / 32767.5) - 1.0
}

pub fn encode_sfx_recipe_wav(recipe: &SfxRecipe) -> Vec<u8> {
    let sr = 22_050u32;
    let dur = recipe.duration_secs.clamp(0.08, 15.0);
    let n = ((dur * sr as f32).round() as usize).max(128);
    let wave = recipe.waveform.to_ascii_lowercase();
    let mut phase = 0.0f32;
    let mut pcm = Vec::with_capacity(n);

    for i in 0..n {
        let t = i as f32 / sr as f32;
        let u = t / dur;
        let base_f = recipe.freq_start + (recipe.freq_end - recipe.freq_start) * u;
        let vib = if recipe.vibrato_hz > 0.0 {
            1.0 + recipe.vibrato_depth * (t * recipe.vibrato_hz * TAU).sin()
        } else {
            1.0
        };
        let f = (base_f * vib).clamp(20.0, 10_000.0);
        phase += f * TAU / sr as f32;

        let tone = synth_osc(&wave, phase)
            + synth_osc("sine", phase * 2.0) * recipe.harmonic2
            + synth_osc("sine", phase * 3.0) * recipe.harmonic3;
        let nz = pseudo_noise(i as u32, recipe.seed);
        let raw = if wave == "noise" {
            nz * recipe.noise_mix.max(0.55) + tone * (1.0 - recipe.noise_mix.clamp(0.0, 0.9))
        } else {
            tone * (1.0 - recipe.noise_mix.clamp(0.0, 0.95)) + nz * recipe.noise_mix.clamp(0.0, 0.95)
        };

        let env = if recipe.looping {
            let fade = (t / 0.025).min(1.0) * ((dur - t) / 0.025).min(1.0);
            let lfo = 0.80 + 0.20 * (u * TAU).sin();
            fade * lfo
        } else {
            let atk = (t / recipe.attack_secs.max(0.002)).min(1.0);
            let dec = (-t * recipe.decay_rate.max(0.1)).exp();
            let tail = ((dur - t) / 0.015).clamp(0.0, 1.0);
            atk * dec * tail
        };
        let s = (raw * env * recipe.gain).clamp(-0.98, 0.98);
        pcm.push((s * 32767.0) as i16);
    }

    encode_mono_wav_16bit(sr, &pcm)
}

fn encode_mono_wav_16bit(sample_rate: u32, pcm: &[i16]) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Write `assets/recipes/audio/<id>.toml` and `assets/audio/<id>.wav` and register the clip.
/// Errors: unknown `waveform` or `bus`, an id that is a built-in clip without `replace_builtin`,
/// or an unreadable catalog.
pub fn build_sfx_recipe(assets_dir: &Path, recipe: &SfxRecipe) -> Result<(PathBuf, PathBuf), String> {
    let id = sanitize_slug(&recipe.id)?;
    check_builtin_collision(BuiltinKind::Audio, &id, recipe.replace_builtin)?;
    choose("SFX waveform", &recipe.waveform, SFX_WAVEFORMS)?;
    choose("audio bus", &recipe.bus, SFX_BUSES)?;
    ensure_catalogs_readable(assets_dir)?;
    let recipe_dir = assets_dir.join("recipes/audio");
    let audio_dir = assets_dir.join("audio");
    fs::create_dir_all(&recipe_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&audio_dir).map_err(|e| e.to_string())?;

    let recipe_path = recipe_dir.join(format!("{id}.toml"));
    fs::write(&recipe_path, toml::to_string_pretty(recipe).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    let wav_path = audio_dir.join(format!("{id}.wav"));
    let wav = encode_sfx_recipe_wav(recipe);
    fs::write(&wav_path, wav).map_err(|e| e.to_string())?;

    let bus = match recipe.bus.to_ascii_lowercase().as_str() {
        "ui" => AudioBus::Ui,
        "ambience" => AudioBus::Ambience,
        "music" => AudioBus::Music,
        _ => AudioBus::Sfx,
    };
    let desc = if recipe.description.trim().is_empty() { title_case(&id) } else { recipe.description.clone() };
    upsert_audio_entry(
        assets_dir,
        &id,
        bus,
        &recipe.category,
        &format!("audio/{id}.wav"),
        recipe.gain.clamp(0.1, 1.0),
        recipe.looping,
        recipe.duration_secs,
        &desc,
    )?;

    Ok((recipe_path, wav_path))
}

// ============================================================================
// 4. DECLARATIVE MUSIC TRACK RECIPE (`.toml` -> stereo `.wav`)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MusicRecipe {
    pub id: String,
    #[serde(default = "default_custom_cat")]
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_bpm")]
    pub bpm: f32,
    #[serde(default = "default_music_dur")]
    pub duration_secs: f32,
    /// MIDI root note (e.g. 48 = C3, 50 = D3, 52 = E3, 57 = A3).
    #[serde(default = "default_root_midi")]
    pub root_midi: i32,
    /// Musical scale: `"minor"`, `"major"`, `"pentatonic"`, `"phrygian"`, `"dorian"`, `"hijaz"`.
    #[serde(default = "default_scale")]
    pub scale: String,
    /// Chord root scale degrees (4-bar loop).
    #[serde(default = "default_prog")]
    pub progression: Vec<i32>,
    /// Melodic arpeggio offsets in scale steps.
    #[serde(default = "default_arp")]
    pub arp_pattern: Vec<i32>,
    #[serde(default = "default_pad_lvl")]
    pub pad_level: f32,
    #[serde(default = "default_bass_lvl")]
    pub bass_level: f32,
    #[serde(default = "default_lead_lvl")]
    pub lead_level: f32,
    #[serde(default = "default_drum_lvl")]
    pub drums_level: f32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Must be `true` when `id` is a built-in music track (the recipe then replaces it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub replace_builtin: bool,
}

fn default_bpm() -> f32 {
    116.0
}
fn default_music_dur() -> f32 {
    6.0
}
fn default_root_midi() -> i32 {
    50
}
fn default_scale() -> String {
    "minor".into()
}
fn default_prog() -> Vec<i32> {
    vec![0, 5, 3, 4]
}
fn default_arp() -> Vec<i32> {
    vec![0, 2, 4, 7, 4, 2, 5, 4]
}
fn default_pad_lvl() -> f32 {
    0.28
}
fn default_bass_lvl() -> f32 {
    0.30
}
fn default_lead_lvl() -> f32 {
    0.24
}
fn default_drum_lvl() -> f32 {
    0.24
}

/// Generate a curated [`MusicRecipe`] from 8 genre moods:
/// `"synthwave"`, `"ambient"`, `"zen"`, `"dungeon"`, `"boss"`, `"classical"`, `"cyber"`, `"ocean"`.
pub fn music_recipe_from_mood(
    slug: &str,
    mood: &str,
    bpm_override: Option<f32>,
    dur_override: Option<f32>,
) -> Result<MusicRecipe, String> {
    let raw = sanitize_slug(slug)?;
    let id = if raw.starts_with("track_") { raw } else { format!("track_{raw}") };
    let title = title_case(&id);
    let mood = choose("music mood", mood, MUSIC_MOODS)?;
    let mut r = match mood.as_str() {
        "ambient" | "space" => MusicRecipe {
            id: id.clone(),
            category: "ambient".into(),
            description: format!("Atmospheric cosmic pad track '{title}'"),
            bpm: 84.0,
            duration_secs: 6.0,
            root_midi: 48,
            scale: "dorian".into(),
            progression: vec![0, 3, 4, 0],
            arp_pattern: vec![0, 4, 7, 9],
            pad_level: 0.40,
            bass_level: 0.20,
            lead_level: 0.16,
            drums_level: 0.0,
            seed: 11,
            replace_builtin: false,
        },
        "zen" | "sakura" | "garden" => MusicRecipe {
            id: id.clone(),
            category: "zen".into(),
            description: format!("Tranquil pentatonic flute & koto track '{title}'"),
            bpm: 80.0,
            duration_secs: 6.0,
            root_midi: 57,
            scale: "pentatonic".into(),
            progression: vec![0, 2, 3, 1],
            arp_pattern: vec![0, 2, 4, 5, 7, 4, 2, 0],
            pad_level: 0.32,
            bass_level: 0.14,
            lead_level: 0.30,
            drums_level: 0.04,
            seed: 22,
            replace_builtin: false,
        },
        "dungeon" | "dark" | "fantasy" => MusicRecipe {
            id: id.clone(),
            category: "fantasy".into(),
            description: format!("Modal cathedral & dungeon score '{title}'"),
            bpm: 92.0,
            duration_secs: 6.0,
            root_midi: 45,
            scale: "phrygian".into(),
            progression: vec![0, 1, 4, 0],
            arp_pattern: vec![0, 1, 4, 7, 4, 1],
            pad_level: 0.38,
            bass_level: 0.28,
            lead_level: 0.22,
            drums_level: 0.16,
            seed: 33,
            replace_builtin: false,
        },
        "boss" | "action" | "combat" => MusicRecipe {
            id: id.clone(),
            category: "combat".into(),
            description: format!("High-tempo boss combat overdrive '{title}'"),
            bpm: 144.0,
            duration_secs: 4.8,
            root_midi: 46,
            scale: "phrygian".into(),
            progression: vec![0, 1, 3, 4],
            arp_pattern: vec![0, 4, 1, 7, 0, 5, 4, 1],
            pad_level: 0.20,
            bass_level: 0.38,
            lead_level: 0.30,
            drums_level: 0.42,
            seed: 44,
            replace_builtin: false,
        },
        "classical" | "museum" => MusicRecipe {
            id: id.clone(),
            category: "classical".into(),
            description: format!("Baroque harpsichord arpeggio suite '{title}'"),
            bpm: 108.0,
            duration_secs: 6.0,
            root_midi: 53,
            scale: "major".into(),
            progression: vec![0, 3, 4, 0],
            arp_pattern: vec![0, 2, 4, 7, 9, 7, 4, 2],
            pad_level: 0.22,
            bass_level: 0.22,
            lead_level: 0.36,
            drums_level: 0.0,
            seed: 55,
            replace_builtin: false,
        },
        "cyber" | "neon" => MusicRecipe {
            id: id.clone(),
            category: "cyberpunk".into(),
            description: format!("Neon-drenched cyberpunk bass groove '{title}'"),
            bpm: 124.0,
            duration_secs: 6.0,
            root_midi: 48,
            scale: "minor".into(),
            progression: vec![0, 5, 2, 6],
            arp_pattern: vec![0, 0, 4, 7, 2, 4, 5, 7],
            pad_level: 0.24,
            bass_level: 0.36,
            lead_level: 0.28,
            drums_level: 0.34,
            seed: 66,
            replace_builtin: false,
        },
        "ocean" | "desert" => MusicRecipe {
            id: id.clone(),
            category: "biome".into(),
            description: format!("Exotic modal world exploration theme '{title}'"),
            bpm: 96.0,
            duration_secs: 6.0,
            root_midi: 50,
            scale: "hijaz".into(),
            progression: vec![0, 1, 3, 0],
            arp_pattern: vec![0, 1, 3, 4, 7, 4, 3, 1],
            pad_level: 0.34,
            bass_level: 0.22,
            lead_level: 0.28,
            drums_level: 0.14,
            seed: 77,
            replace_builtin: false,
        },
        _ => MusicRecipe {
            id: id.clone(),
            category: "synthwave".into(),
            description: format!("Driving kinetic synthwave soundtrack '{title}'"),
            bpm: 118.0,
            duration_secs: 6.0,
            root_midi: 50,
            scale: "minor".into(),
            progression: vec![0, 5, 3, 4],
            arp_pattern: vec![0, 2, 4, 7, 4, 2, 5, 4],
            pad_level: 0.28,
            bass_level: 0.32,
            lead_level: 0.26,
            drums_level: 0.28,
            seed: 88,
            replace_builtin: false,
        },
    };
    if let Some(bpm) = bpm_override {
        r.bpm = bpm.clamp(55.0, 200.0);
    }
    if let Some(dur) = dur_override {
        r.duration_secs = dur.clamp(2.0, 24.0);
    }
    Ok(r)
}

fn scale_semitones(scale: &str) -> &'static [i32] {
    match scale.to_ascii_lowercase().as_str() {
        "major" => &[0, 2, 4, 5, 7, 9, 11],
        "pentatonic" => &[0, 2, 4, 7, 9],
        "phrygian" => &[0, 1, 3, 5, 7, 8, 10],
        "dorian" => &[0, 2, 3, 5, 7, 9, 10],
        "hijaz" => &[0, 1, 4, 5, 7, 8, 10],
        _ => &[0, 2, 3, 5, 7, 8, 10], // natural minor
    }
}

fn degree_to_hz(root_midi: i32, scale: &[i32], degree: i32) -> f32 {
    let n = scale.len() as i32;
    let oct = degree.div_euclid(n);
    let idx = degree.rem_euclid(n) as usize;
    let midi = root_midi + oct * 12 + scale[idx];
    440.0 * 2.0f32.powf((midi as f32 - 69.0) / 12.0)
}

pub fn encode_music_recipe_wav(recipe: &MusicRecipe) -> Vec<u8> {
    let sr = 22_050u32;
    let dur = recipe.duration_secs.clamp(2.0, 30.0);
    let n = ((dur * sr as f32).round() as usize).max(256);
    let scale = scale_semitones(&recipe.scale);
    let prog = if recipe.progression.is_empty() { &[0i32][..] } else { &recipe.progression[..] };
    let arp = if recipe.arp_pattern.is_empty() { &[0i32, 2, 4][..] } else { &recipe.arp_pattern[..] };
    let beat_secs = 60.0 / recipe.bpm.clamp(50.0, 220.0);

    let data_bytes = (n * 4) as u32; // stereo 16-bit
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..n {
        let t = i as f32 / sr as f32;
        let prog_idx = ((t / dur) * prog.len() as f32).floor() as usize % prog.len();
        let chord_deg = prog[prog_idx];
        let step_f = t / (beat_secs * 0.5);
        let step_i = step_f.floor() as usize;
        let step_frac = step_f.fract();

        let root_hz = degree_to_hz(recipe.root_midi, scale, chord_deg);
        let third_hz = degree_to_hz(recipe.root_midi, scale, chord_deg + 2);
        let fifth_hz = degree_to_hz(recipe.root_midi, scale, chord_deg + 4);

        // Stereo detuned harmonic pad
        let pad_l = ((t * root_hz * TAU).sin()
            + (t * third_hz * 1.003 * TAU).sin() * 0.7
            + (t * fifth_hz * 0.997 * TAU).sin() * 0.6)
            * 0.33
            * recipe.pad_level;
        let pad_r = ((t * root_hz * 0.998 * TAU).sin()
            + (t * third_hz * 0.997 * TAU).sin() * 0.7
            + (t * fifth_hz * 1.004 * TAU).sin() * 0.6)
            * 0.33
            * recipe.pad_level;

        // Pulsing octave bass
        let bass_hz = root_hz * 0.5;
        let bass_env = (-step_frac * 5.2).exp();
        let bass =
            ((t * bass_hz * TAU).sin() * 0.75 + (t * bass_hz * 2.0 * TAU).sin() * 0.25) * bass_env * recipe.bass_level;

        // Melodic arpeggio with stereo ping-pong
        let arp_deg = chord_deg + arp[step_i % arp.len()];
        let lead_hz = degree_to_hz(recipe.root_midi + 12, scale, arp_deg);
        let lead_env = (-step_frac * 7.5).exp();
        let lead_sig =
            ((t * lead_hz * TAU).sin() * 0.7 + (t * lead_hz * 2.0 * TAU).sin() * 0.3) * lead_env * recipe.lead_level;
        let pan = if step_i.is_multiple_of(2) { 0.32 } else { 0.68 };

        // Crisp synthesized kick + hi-hat percussion
        let beat_frac = (t / beat_secs).fract();
        let kick = (t * (130.0 * (-beat_frac * 18.0).exp() + 42.0) * TAU).sin() * (-beat_frac * 12.0).exp() * 0.85;
        let hat = pseudo_noise(i as u32, recipe.seed) * (-step_frac * 28.0).exp() * 0.28;
        let drums = (kick + hat) * recipe.drums_level;

        // Seamless loop cross-edge micro-fade (15ms)
        let loop_fade = (t / 0.015).min(1.0) * ((dur - t) / 0.015).min(1.0);
        let l = ((pad_l + bass + lead_sig * (1.0 - pan) + drums) * loop_fade).clamp(-0.96, 0.96);
        let r = ((pad_r + bass + lead_sig * pan + drums) * loop_fade).clamp(-0.96, 0.96);
        out.extend_from_slice(&((l * 32767.0) as i16).to_le_bytes());
        out.extend_from_slice(&((r * 32767.0) as i16).to_le_bytes());
    }
    let _ = encode_stereo_music_wav_22khz; // keep audio crate link explicit
    out
}

/// Write `assets/recipes/music/<id>.toml` and `assets/music/<id>.wav` and register the track.
/// Errors: unknown `scale`, an id that is a built-in track without `replace_builtin`, or an
/// unreadable catalog.
pub fn build_music_recipe(assets_dir: &Path, recipe: &MusicRecipe) -> Result<(PathBuf, PathBuf), String> {
    let id = sanitize_slug(&recipe.id)?;
    check_builtin_collision(BuiltinKind::Audio, &id, recipe.replace_builtin)?;
    choose("music scale", &recipe.scale, MUSIC_SCALES)?;
    ensure_catalogs_readable(assets_dir)?;
    let recipe_dir = assets_dir.join("recipes/music");
    let music_dir = assets_dir.join("music");
    fs::create_dir_all(&recipe_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&music_dir).map_err(|e| e.to_string())?;

    let recipe_path = recipe_dir.join(format!("{id}.toml"));
    fs::write(&recipe_path, toml::to_string_pretty(recipe).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    let wav_path = music_dir.join(format!("{id}.wav"));
    let wav = encode_music_recipe_wav(recipe);
    fs::write(&wav_path, wav).map_err(|e| e.to_string())?;

    let desc = if recipe.description.trim().is_empty() { title_case(&id) } else { recipe.description.clone() };
    upsert_audio_entry(
        assets_dir,
        &id,
        AudioBus::Music,
        &recipe.category,
        &format!("music/{id}.wav"),
        0.72,
        true,
        recipe.duration_secs,
        &desc,
    )?;

    Ok((recipe_path, wav_path))
}

// ============================================================================
// 5. HIGH-LEVEL CREATORS FOR MESH, NPC, SKY, LEVEL, IMPORT & BATCH BUILD
// ============================================================================

/// Save a [`MeshRecipe`] to `assets/recipes/meshes/<id>.toml`, compile it to `assets/meshes/<id>.glb`,
/// verify glTF roundtrip + BVH, and update `assets/assets.toml`!
///
/// Relative part `texture` paths resolve against `assets_dir`. An id that is a built-in mesh is
/// refused unless the recipe sets `replace_builtin`.
pub fn build_mesh_recipe(assets_dir: &Path, recipe: &MeshRecipe) -> Result<(PathBuf, PathBuf, MeshAsset), String> {
    let id = sanitize_slug(&recipe.id)?;
    check_builtin_collision(BuiltinKind::Mesh, &id, recipe.replace_builtin)?;
    ensure_catalogs_readable(assets_dir)?;
    let asset = recipe.compile_in(assets_dir)?;
    let glb_bytes = asset.export_glb_bytes();

    let recipe_dir = assets_dir.join("recipes/meshes");
    let meshes_dir = assets_dir.join("meshes");
    fs::create_dir_all(&recipe_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&meshes_dir).map_err(|e| e.to_string())?;

    let recipe_path = recipe_dir.join(format!("{id}.toml"));
    fs::write(&recipe_path, toml::to_string_pretty(recipe).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    let glb_path = meshes_dir.join(format!("{id}.glb"));
    fs::write(&glb_path, &glb_bytes).map_err(|e| e.to_string())?;

    upsert_mesh_in_manifest(assets_dir, &asset, None)?;
    Ok((recipe_path, glb_path, asset))
}

/// Import an external `.glb` / `.gltf` 3D model, validate it, normalize it in `assets/meshes/<slug>.glb`,
/// and register it in `assets/assets.toml`.
///
/// The file written is the engine's own export of the imported model (embedded textures, no
/// external references, every animation clip). A slug that is a built-in mesh is refused unless
/// `force`.
pub fn import_mesh_file(
    mesh_path: &Path,
    assets_dir: &Path,
    slug: &str,
    target_height: f32,
    force: bool,
) -> Result<(PathBuf, MeshAsset), String> {
    import_mesh_file_with_options(mesh_path, assets_dir, slug, &MeshImportOptions::target_height(target_height), force)
}

/// Outcome of [`import_mesh_file_with_report`].
#[derive(Clone, Debug)]
pub struct MeshImportResult {
    /// Exported engine `.glb` written to `assets/meshes/<slug>.glb` (or chunk 0 when split).
    pub dest: PathBuf,
    /// Imported mesh asset (or chunk 0 when split; see [`MeshImportResult::chunks`]).
    pub asset: MeshAsset,
    pub report: crate::gltf_import::ImportReport,
    /// Path of the kept source file (`assets/source/<slug>/<file name>`), or `None` when
    /// `keep_source == false`.
    pub source: Option<PathBuf>,
    /// All exported chunks (`[(dest, asset)]` when unsplit, or `[<slug>__0, <slug>__1, ...]` when
    /// split by R16).
    pub chunks: Vec<(PathBuf, MeshAsset)>,
}

/// Like [`import_mesh_file`], with explicit sizing and origin options. They are recorded in the
/// mesh's `assets/assets.toml` entry (`real_scale`, `scale`, `keep_origin`) so the registry
/// loads the written file the same way; the file keeps the authored coordinates.
pub fn import_mesh_file_with_options(
    mesh_path: &Path,
    assets_dir: &Path,
    slug: &str,
    options: &MeshImportOptions,
    force: bool,
) -> Result<(PathBuf, MeshAsset), String> {
    import_mesh_file_with_report(mesh_path, assets_dir, slug, options, force, false).map(|r| (r.dest, r.asset))
}

/// Like [`import_mesh_file_with_options`], returning the [`crate::ImportReport`] and optionally
/// copying the source `.glb`/`.gltf` and its external buffer/image files into
/// `assets/source/<slug>/` (recording `source = "source/<slug>/<file name>"` in `assets.toml`).
pub fn import_mesh_file_with_report(
    mesh_path: &Path,
    assets_dir: &Path,
    slug: &str,
    options: &MeshImportOptions,
    force: bool,
    keep_source: bool,
) -> Result<MeshImportResult, String> {
    let id = sanitize_slug(slug)?;
    check_builtin_collision(BuiltinKind::Mesh, &id, force)?;
    ensure_catalogs_readable(assets_dir)?;
    let source_dir = assets_dir.join("source").join(&id);
    if keep_source && source_dir.exists() && !force {
        return Err(format!("assets/source/{id} already exists; use --force to replace it"));
    }

    let (mut loaded_chunks, mut report) =
        crate::gltf_import::load_gltf_path_split_with_report(&id, mesh_path, options)?;
    let is_split = loaded_chunks.len() > 1;
    for loaded in &mut loaded_chunks {
        loaded.category = "imported".into();
        loaded.description = format!("Imported glTF 2.0 3D model '{}'", title_case(&id));
    }

    let (source, source_rel) = if keep_source {
        let kept = keep_mesh_source(mesh_path, assets_dir, &id, force, &mut report)?;
        let fname = kept.file_name().and_then(|s| s.to_str()).unwrap_or("source.glb");
        (Some(kept.clone()), Some(format!("source/{id}/{fname}")))
    } else {
        (None, None)
    };

    let meshes_dir = assets_dir.join("meshes");
    fs::create_dir_all(&meshes_dir).map_err(|e| e.to_string())?;
    let mut chunks = Vec::with_capacity(loaded_chunks.len());
    let group = is_split.then_some(id.as_str());
    for loaded in loaded_chunks {
        let dest = meshes_dir.join(format!("{}.glb", loaded.id));
        fs::write(&dest, loaded.export_glb_bytes()).map_err(|e| e.to_string())?;
        upsert_mesh_in_manifest_with_group(assets_dir, &loaded, source_rel.as_deref(), group)?;
        chunks.push((dest, loaded));
    }
    let (dest, asset) = chunks[0].clone();
    Ok(MeshImportResult { dest, asset, report, source, chunks })
}

/// Normalise a glTF external URI into a strictly in-folder relative path, returning `None` if it
/// has a scheme, is absolute, or climbs above the model's folder via `..`.
fn safe_relative_uri(uri: &str) -> Option<PathBuf> {
    let decoded = crate::gltf_import::percent_decode(uri);
    if decoded.contains("://") {
        return None;
    }
    let raw_path = Path::new(&decoded);
    if raw_path.is_absolute() || raw_path.has_root() {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in decoded.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            parts.pop()?;
        } else {
            parts.push(seg);
        }
    }
    if parts.is_empty() {
        return None;
    }
    let mut out = PathBuf::new();
    for seg in parts {
        out.push(seg);
    }
    Some(out)
}

fn keep_mesh_source(
    mesh_path: &Path,
    assets_dir: &Path,
    id: &str,
    force: bool,
    report: &mut crate::gltf_import::ImportReport,
) -> Result<PathBuf, String> {
    let dir = assets_dir.join("source").join(id);
    let fname =
        mesh_path.file_name().ok_or_else(|| format!("source path '{}' has no file name", mesh_path.display()))?;
    let dest_file = dir.join(fname);

    // If re-importing from the already-kept source file itself, leave it in place.
    let same_file = dir.exists()
        && fs::canonicalize(mesh_path).ok().zip(fs::canonicalize(&dest_file).ok()).is_some_and(|(a, b)| a == b);
    if same_file {
        return Ok(dest_file);
    }

    if dir.exists() {
        if !force {
            return Err(format!("assets/source/{id} already exists; use --force to replace it"));
        }
        fs::remove_dir_all(&dir).map_err(|e| format!("remove '{}': {e}", dir.display()))?;
    }
    fs::create_dir_all(&dir).map_err(|e| format!("create '{}': {e}", dir.display()))?;

    let bytes = fs::read(mesh_path).map_err(|e| format!("read '{}': {e}", mesh_path.display()))?;
    fs::write(&dest_file, &bytes).map_err(|e| format!("write '{}': {e}", dest_file.display()))?;

    let src_base = mesh_path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(gltf::Gltf { document, .. }) = gltf::Gltf::from_slice(&bytes) {
        let json = document.as_json();
        let mut uris: Vec<&str> = Vec::new();
        for buf in &json.buffers {
            if let Some(u) = buf.uri.as_deref() {
                uris.push(u);
            }
        }
        for img in &json.images {
            if let Some(u) = img.uri.as_deref() {
                uris.push(u);
            }
        }
        let mut copied: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
        for uri in uris {
            if uri.starts_with("data:") {
                continue;
            }
            let Some(rel) = safe_relative_uri(uri) else {
                report.dropped.push(format!(
                    "source: external file '{uri}' was not copied (outside the model's folder); the kept source is incomplete"
                ));
                continue;
            };
            if !copied.insert(rel.clone()) {
                continue;
            }
            let src_ext = src_base.join(&rel);
            let dst_ext = dir.join(&rel);
            if src_ext.is_file() {
                if let Some(parent) = dst_ext.parent() {
                    fs::create_dir_all(parent).map_err(|e| format!("create '{}': {e}", parent.display()))?;
                }
                fs::copy(&src_ext, &dst_ext)
                    .map_err(|e| format!("copy '{}' -> '{}': {e}", src_ext.display(), dst_ext.display()))?;
            }
        }
    }

    Ok(dest_file)
}

/// Import an external `.wav` or `.ogg` audio file into `assets/audio/` or `assets/music/` and
/// register it in `assets/audio/audio_center.toml`. An Ogg Vorbis file with damaged packets is
/// imported (the engine skips them when it loads the file); what was skipped is printed on
/// stderr as a warning.
pub fn import_audio_file(
    audio_path: &Path,
    assets_dir: &Path,
    slug: &str,
    is_music: bool,
    force: bool,
) -> Result<PathBuf, String> {
    let id = sanitize_slug(slug)?;
    check_builtin_collision(BuiltinKind::Audio, &id, force)?;
    let ext =
        audio_path.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).unwrap_or_else(|| "wav".into());
    if ext != "wav" && ext != "ogg" {
        return Err(format!("unsupported audio extension '.{ext}' (expected .wav or .ogg)"));
    }
    ensure_catalogs_readable(assets_dir)?;
    // Decode once: rejects files that are not playable and gives the real duration.
    let bytes = fs::read(audio_path).map_err(|e| format!("read '{}': {e}", audio_path.display()))?;
    let clip = if ext == "wav" {
        manifold_audio::decode_wav(&bytes)
    } else {
        manifold_audio::decode_ogg_report(&bytes).map(|d| {
            for w in d.warnings() {
                eprintln!("warning: '{}': {w}", audio_path.display());
            }
            d.clip
        })
    }
    .map_err(|e| format!("'{}' is not a playable .{ext} file: {e}", audio_path.display()))?;
    let duration_secs = clip.duration_secs();
    let subdir = if is_music { "music" } else { "audio" };
    let target_dir = assets_dir.join(subdir);
    fs::create_dir_all(&target_dir).map_err(|e| e.to_string())?;
    let dest = target_dir.join(format!("{id}.{ext}"));
    fs::copy(audio_path, &dest).map_err(|e| format!("copy '{}': {e}", dest.display()))?;

    upsert_audio_entry(
        assets_dir,
        &id,
        if is_music { AudioBus::Music } else { AudioBus::Sfx },
        "imported",
        &format!("{subdir}/{id}.{ext}"),
        0.80,
        is_music,
        duration_secs,
        &format!("Imported {subdir} asset '{}'", title_case(&id)),
    )?;
    Ok(dest)
}

#[derive(Clone, Debug)]
pub struct NpcCreateParams {
    pub slug: String,
    pub display_name: Option<String>,
    pub title: Option<String>,
    pub faction: Option<String>,
    pub role: String,
    pub behavior: String,
    pub mesh_asset: Option<String>,
    pub primary_color: String,
    pub accent_color: String,
    pub greeting: Option<String>,
    /// Allow replacing a built-in NPC template, or (for the auto-built rig `npc_<slug>`) a
    /// built-in mesh.
    pub force: bool,
}

/// Create a reusable declarative NPC template (`assets/npcs/<slug>.toml`) — and if no existing
/// `mesh_asset` is provided, automatically builds a custom articulated animated `.glb` rig for it!
///
/// Errors: unknown `role` ([`NPC_ROLES`]) or `behavior` ([`NPC_BEHAVIORS`]); a `mesh_asset` that
/// is neither a built-in mesh nor a `.glb`/recipe in `assets_dir`; a slug that is a built-in NPC
/// template, or an auto rig id `npc_<slug>` that is a built-in mesh, without `force`.
pub fn create_npc_asset(assets_dir: &Path, params: &NpcCreateParams) -> Result<(PathBuf, Option<PathBuf>), String> {
    let id = sanitize_slug(&params.slug)?;
    check_builtin_collision(BuiltinKind::NpcTemplate, &id, params.force)?;
    choose("NPC role", &params.role, NPC_ROLES)?;
    choose("NPC behavior", &params.behavior, NPC_BEHAVIORS)?;
    if let Some(m) = params.mesh_asset.as_deref()
        && !m.is_empty()
        && !m.eq_ignore_ascii_case("auto")
    {
        let mid = sanitize_slug(m)?;
        let exists = is_builtin_id(BuiltinKind::Mesh, &mid)
            || assets_dir.join(format!("meshes/{mid}.glb")).is_file()
            || assets_dir.join(format!("meshes/{mid}.gltf")).is_file()
            || assets_dir.join(format!("recipes/meshes/{mid}.toml")).is_file();
        if !exists {
            return Err(format!(
                "--mesh '{m}' is not a built-in mesh and has no file in {}/meshes or recipes/meshes (use --mesh auto to build a rig)",
                assets_dir.display()
            ));
        }
    } else {
        check_builtin_collision(BuiltinKind::Mesh, &format!("npc_{id}"), params.force)?;
    }
    ensure_catalogs_readable(assets_dir)?;
    let primary = parse_color(&params.primary_color)?;
    let accent = parse_color(&params.accent_color)?;
    let name = params.display_name.clone().unwrap_or_else(|| title_case(&id));
    let title = params.title.clone().unwrap_or_else(|| format!("{} Specialist", title_case(&params.role)));
    let faction = params.faction.clone().unwrap_or_else(|| "Manifold Guild".into());

    let role = match params.role.to_ascii_lowercase().as_str() {
        "merchant" | "vendor" => NpcRole::Merchant,
        "guard" | "knight" => NpcRole::Guard,
        "companion" | "ally" => NpcRole::Companion,
        "scholar" | "scientist" => NpcRole::Scholar,
        "villager" => NpcRole::Villager,
        "patrol" => NpcRole::Patrol,
        "hostile" | "enemy" => NpcRole::Hostile,
        _ => NpcRole::QuestGiver,
    };
    let behavior = match params.behavior.to_ascii_lowercase().as_str() {
        "follow" | "follow_player" => NpcBehavior::FollowPlayer,
        "patrol" => NpcBehavior::Patrol,
        "wander" => NpcBehavior::Wander,
        "guard" | "guard_post" => NpcBehavior::GuardPost,
        "flee" => NpcBehavior::Flee,
        "chase" | "chase_hostile" => NpcBehavior::ChaseHostile,
        "ranged" => NpcBehavior::Ranged,
        "critter" => NpcBehavior::Critter,
        _ => NpcBehavior::Idle,
    };
    let disposition = if matches!(role, NpcRole::Hostile) { NpcDisposition::Hostile } else { NpcDisposition::Friendly };

    let (mesh_id, created_glb) = if let Some(m) = params.mesh_asset.as_deref()
        && !m.is_empty()
        && !m.eq_ignore_ascii_case("auto")
    {
        (sanitize_slug(m)?, None)
    } else {
        let auto_mesh = format!("npc_{id}");
        let mut recipe = mesh_recipe_from_template(
            &auto_mesh,
            "npc",
            &params.primary_color,
            &params.accent_color,
            Some(0.92),
            Some("head_look"),
        )?;
        recipe.replace_builtin = params.force && is_builtin_id(BuiltinKind::Mesh, &auto_mesh);
        let (_, glb_path, _) = build_mesh_recipe(assets_dir, &recipe)?;
        (auto_mesh, Some(glb_path))
    };

    let greeting = params
        .greeting
        .clone()
        .unwrap_or_else(|| format!("Greetings, traveler! I am {name}. Ready for your next objective?"));
    let quest_id = format!("quest_{id}");

    let template = NpcTemplateAsset {
        id: id.clone(),
        display_name: name.clone(),
        title: title.clone(),
        faction,
        role,
        disposition,
        default_behavior: behavior,
        mesh_asset: mesh_id.clone(),
        health: 120.0,
        move_speed: 1.25,
        voice_sfx: "npc_voice_synth_friendly".into(),
        portrait_color: rgb_u8(accent),
        greeting: greeting.clone(),
        sample_dialogue: vec![DialogueNodeDef {
            id: "root".into(),
            text: greeting,
            choices: vec![
                DialogueChoiceDef {
                    label: format!("Accept {}'s mission.", name),
                    next_node: None,
                    require_item: None,
                    actions: vec![
                        RuleAction::StartQuest {
                            quest_id,
                            title: format!("{}'s Request", name),
                            objective: format!("Assist {} and explore the manifold", name),
                        },
                        RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                    ],
                },
                DialogueChoiceDef {
                    label: "Maybe later.".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![],
                },
            ],
        }],
    };
    let _ = primary;

    let npcs_dir = assets_dir.join("npcs");
    fs::create_dir_all(&npcs_dir).map_err(|e| e.to_string())?;
    let npc_path = npcs_dir.join(format!("{id}.toml"));
    fs::write(&npc_path, toml::to_string_pretty(&template).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    upsert_npc_in_manifest(
        assets_dir,
        NpcTemplateManifestEntry {
            id: id.clone(),
            role,
            mesh_asset: mesh_id,
            path: format!("npcs/{id}.toml"),
            description: format!("{name} — {title}"),
        },
    )?;

    Ok((npc_path, created_glb))
}

/// Create a custom sky & atmosphere preset (`assets/environments/<slug>.toml`) from 8 moods:
/// `"sunset"`, `"cyberpunk"`, `"arctic"`, `"zen"`, `"volcanic"`, `"space"`, `"noir"`, `"tropical"`.
pub fn create_sky_asset(
    assets_dir: &Path,
    slug: &str,
    mood: &str,
    zenith_override: Option<&str>,
    horizon_override: Option<&str>,
    sun_intensity_override: Option<f32>,
    force: bool,
) -> Result<PathBuf, String> {
    let id = sanitize_slug(slug)?;
    check_builtin_collision(BuiltinKind::Environment, &id, force)?;
    let mood = choose("sky mood", mood, SKY_MOODS)?;
    let mood = mood.as_str();
    ensure_catalogs_readable(assets_dir)?;
    let name = title_case(&id);

    let (post, mut zc, mut hc, sdir, scol, mut sint, fog_c, fog_d, lc) = match mood {
        "cyberpunk" | "neon" => (
            PostProfile::HighContrastSciFi,
            [0.03, 0.03, 0.12],
            [0.24, 0.08, 0.36],
            [0.35, 0.50, 0.79],
            [0.52, 0.90, 1.0],
            1.55,
            [0.04, 0.03, 0.09],
            0.034,
            [0.82, 0.94, 1.0],
        ),
        "arctic" | "polar" => (
            PostProfile::CinematicFilmic,
            [0.08, 0.18, 0.38],
            [0.56, 0.78, 0.92],
            [0.55, 0.45, 0.70],
            [0.92, 0.96, 1.0],
            1.75,
            [0.09, 0.13, 0.18],
            0.024,
            [0.90, 0.96, 1.0],
        ),
        "zen" | "sakura" => (
            PostProfile::CleanModern,
            [0.22, 0.36, 0.64],
            [0.96, 0.78, 0.80],
            [0.62, 0.44, 0.65],
            [1.0, 0.92, 0.86],
            1.80,
            [0.11, 0.08, 0.09],
            0.020,
            [1.0, 0.95, 0.90],
        ),
        "volcanic" | "lava" => (
            PostProfile::CinematicFilmic,
            [0.14, 0.07, 0.07],
            [0.78, 0.28, 0.10],
            [0.68, -0.32, 0.66],
            [1.0, 0.60, 0.30],
            2.10,
            [0.14, 0.06, 0.04],
            0.045,
            [1.0, 0.82, 0.64],
        ),
        "space" | "nebula" => (
            PostProfile::HighContrastSciFi,
            [0.01, 0.02, 0.07],
            [0.14, 0.10, 0.34],
            [0.35, 0.45, 0.82],
            [0.78, 0.92, 1.0],
            1.85,
            [0.02, 0.03, 0.08],
            0.018,
            [0.88, 0.96, 1.0],
        ),
        "noir" | "retro" => (
            PostProfile::RetroCamcorder,
            [0.06, 0.07, 0.09],
            [0.22, 0.24, 0.26],
            [0.50, 0.50, 0.707],
            [0.90, 0.92, 0.84],
            1.40,
            [0.05, 0.05, 0.05],
            0.040,
            [0.92, 0.94, 0.86],
        ),
        "tropical" | "noon" => (
            PostProfile::CleanModern,
            [0.07, 0.38, 0.74],
            [0.54, 0.88, 0.94],
            [0.30, 0.25, 0.92],
            [1.0, 0.98, 0.90],
            2.20,
            [0.06, 0.11, 0.13],
            0.014,
            [1.0, 0.99, 0.94],
        ),
        _ => (
            // Golden Sunset
            PostProfile::CinematicFilmic,
            [0.14, 0.20, 0.44],
            [0.98, 0.58, 0.34],
            [0.78, 0.32, 0.54],
            [1.0, 0.80, 0.58],
            2.05,
            [0.14, 0.09, 0.08],
            0.022,
            [1.0, 0.88, 0.76],
        ),
    };

    if let Some(z) = zenith_override {
        let c = parse_color(z)?;
        zc = [c[0], c[1], c[2]];
    }
    if let Some(h) = horizon_override {
        let c = parse_color(h)?;
        hc = [c[0], c[1], c[2]];
    }
    if let Some(si) = sun_intensity_override {
        sint = si.clamp(0.1, 6.0);
    }

    let preset = EnvironmentPreset {
        id: id.clone(),
        display_name: name.clone(),
        description: format!("Custom '{mood}' sky & atmosphere preset '{name}'"),
        post_profile: post,
        sky: SkySettings {
            enabled: true,
            zenith_color: zc,
            horizon_color: hc,
            sun_dir: sdir,
            sun_color: scol,
            sun_intensity: sint,
            ..SkySettings::default()
        },
        fog_color: fog_c,
        fog_density: fog_d,
        light_color: lc,
    };

    let env_dir = assets_dir.join("environments");
    fs::create_dir_all(&env_dir).map_err(|e| e.to_string())?;
    let path = env_dir.join(format!("{id}.toml"));
    fs::write(&path, toml::to_string_pretty(&preset).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    upsert_env_in_manifest(
        assets_dir,
        EnvironmentManifestEntry {
            id: id.clone(),
            path: format!("environments/{id}.toml"),
            description: preset.description,
        },
    )?;

    Ok(path)
}

/// Create a complete, validated playable level blueprint (`assets/levels/<slug>.toml`) and
/// register it in both `assets/levels/level_playlist.toml` and `assets/assets.toml`!
///
/// `mode` must be one of [`LEVEL_MODES`] and `theme` one of [`LEVEL_THEMES`]; anything else is an
/// error. A slug that names a built-in level is refused unless `force` is set.
pub fn create_level_asset(
    assets_dir: &Path,
    slug: &str,
    mode_str: &str,
    theme: &str,
    force: bool,
) -> Result<(PathBuf, usize, usize), String> {
    let id = sanitize_slug(slug)?;
    check_builtin_collision(BuiltinKind::Level, &id, force)?;
    let mode_name = choose("level mode", mode_str, LEVEL_MODES)?;
    let theme = choose("level theme", theme, LEVEL_THEMES)?;
    let theme = theme.as_str();
    ensure_catalogs_readable(assets_dir)?;
    let title = title_case(&id);
    let mode = match mode_name.as_str() {
        "non_euclidean" | "noneuclidean" | "mobius" => GeometryMode::NonEuclidean,
        "hybrid" => GeometryMode::Hybrid,
        _ => GeometryMode::Euclidean,
    };

    let (floor_a, wall_a, floor_b, wall_b, prop_a, prop_b, post, music_track, amb_track) = match theme {
        "zen" | "garden" => (
            "moss_velvet",
            "limestone_ashlar",
            "tatami_mat",
            "cherry_wood",
            "marble_fountain_grand",
            "pagoda_lantern",
            PostProfile::CleanModern,
            "track_zen_bamboo_flute",
            "ambient_zen_waterfall",
        ),
        "dungeon" | "fantasy" => (
            "cobblestone",
            "sandstone",
            "basalt_rough",
            "rune_stone",
            "ancient_altar",
            "crystal_cluster",
            PostProfile::CinematicFilmic,
            "track_arcane_cathedral_choir",
            "ambient_dungeon_rumble",
        ),
        "physics" | "lab" => (
            "titanium_hex",
            "scifi_hull",
            "quantum_lattice",
            "neon_violet",
            "cargo_crate",
            "mech_walker",
            PostProfile::HighContrastSciFi,
            "track_proving_grounds_pulse",
            "gravity_field_hum",
        ),
        "marble" | "museum" => (
            "marble_white",
            "travertine",
            "marble_black",
            "gold_filigree",
            "stone_statue",
            "spiral_pedestal",
            PostProfile::CinematicFilmic,
            "track_marble_classical_arp",
            "ambient_wind_courtyard",
        ),
        "arctic" | "ice" => (
            "snow_pack",
            "glacier_ice",
            "frozen_pond",
            "chrome_mirror_hex",
            "campfire_pit",
            "ice_spire",
            PostProfile::CinematicFilmic,
            "track_frozen_observatory",
            "ambient_arctic_wind",
        ),
        "backrooms" | "liminal" => (
            "carpet",
            "wallpaper",
            "carpet",
            "wallpaper",
            "crt_television",
            "wet_floor_sign",
            PostProfile::RetroCamcorder,
            "track_liminal_tape_drone",
            "ambient_fluorescent_hum",
        ),
        _ => (
            // "scifi" | "reactor"
            "concrete",
            "scifi_hull",
            "diamond_plate",
            "neon_trim",
            "holo_terminal",
            "survey_drone",
            PostProfile::HighContrastSciFi,
            "track_helios_cyber_pulse",
            "ambient_reactor_drone",
        ),
    };
    let physics_theme = matches!(theme, "physics" | "lab");

    let open_sky = !matches!(theme, "backrooms" | "liminal");
    let mut connections = vec![ConnectionBlueprint {
        from_room: "main_hall".into(),
        from_side: CardinalSide::East,
        from_offset: 2,
        to_room: "vault_chamber".into(),
        to_side: CardinalSide::West,
        to_offset: 2,
        length: 2,
        kind: EdgeKind::Wide,
        flip: false,
        dz: 0.0,
        one_way: false,
        visuals: None,
    }];
    if !matches!(mode, GeometryMode::Euclidean) {
        // Add a chirality-reversing Non-Euclidean Möbius loop back to the North wall!
        connections.push(ConnectionBlueprint {
            from_room: "vault_chamber".into(),
            from_side: CardinalSide::North,
            from_offset: 2,
            to_room: "main_hall".into(),
            to_side: CardinalSide::North,
            to_offset: 2,
            length: 1,
            kind: EdgeKind::Open,
            flip: true,
            dz: 0.0,
            one_way: false,
            visuals: None,
        });
    }

    let bp = LevelBlueprint {
        name: title.clone(),
        geometry_mode: mode,
        seed: 1200,
        unit_meters: 2.0,
        post_profile: post,
        sky: SkySettings {
            enabled: open_sky,
            zenith_color: [0.10, 0.22, 0.48],
            horizon_color: [0.58, 0.76, 0.90],
            sun_dir: [0.52, 0.40, 0.75],
            sun_color: [1.0, 0.95, 0.88],
            sun_intensity: 1.95,
            ..SkySettings::default()
        },
        fog_color: [0.05, 0.07, 0.10],
        fog_density: 0.020,
        light_color: [0.95, 0.97, 1.0],
        spawn: RoomPoseBlueprint { room: "main_hall".into(), x: 1.5, y: 1.5, yaw_deg: 35.0 },
        rooms: vec![
            RoomBlueprint {
                id: "main_hall".into(),
                width: 6,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.6,
                floor_mat: floor_a.into(),
                wall_mat: wall_a.into(),
                ceil_mat: if open_sky { "sky" } else { "ceil_tile" }.into(),
                open_sky,
                light_every: 2,
                zone: 0,
                pillars: vec![[1, 1], [4, 3]],
                props: vec![],
                decals: vec![],
            },
            RoomBlueprint {
                id: "vault_chamber".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.6,
                floor_mat: floor_b.into(),
                wall_mat: wall_b.into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![],
                props: vec![],
                decals: vec![],
            },
        ],
        connections,
        exits: vec![ExitBlueprint {
            room: "vault_chamber".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![],
        showcases: vec![ShowcaseBlueprint {
            name: "hero".into(),
            pose: RoomPoseBlueprint { room: "main_hall".into(), x: 1.3, y: 1.3, yaw_deg: 35.0 },
        }],
        actors: vec![
            BlueprintActorDef {
                id: "centerpiece".into(),
                archetype: "prop".into(),
                room: "main_hall".into(),
                x: 3.5,
                y: 2.8,
                yaw_deg: 215.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some(prop_a.into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "vault_showcase".into(),
                archetype: "prop".into(),
                room: "vault_chamber".into(),
                x: 2.5,
                y: 2.5,
                yaw_deg: 180.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some(prop_b.into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![BlueprintNpcDef {
            id: "npc_guide".into(),
            name: "Guide Aria".into(),
            title: "World Architect".into(),
            faction: "Manifold Builders".into(),
            role: NpcRole::QuestGiver,
            disposition: NpcDisposition::Friendly,
            behavior: NpcBehavior::Idle,
            room: "main_hall".into(),
            x: 2.2,
            y: 3.4,
            yaw_deg: -55.0,
            scale: 1.0,
            mesh_asset: "npc_scientist".into(),
            health: 120.0,
            move_speed: 1.2,
            interact_radius: 2.0,
            sight_range: 6.0,
            waypoints: vec![],
            greeting: format!("Welcome to {title}! Edit assets/levels/{id}.toml and press F8 to hot-reload live."),
            dialogue: vec![DialogueNodeDef {
                id: "root".into(),
                text: format!(
                    "Explore the eastern vault chamber or customize rooms, [[force_fields]], [[constraints]], and [[npcs]] in assets/levels/{id}.toml."
                ),
                choices: vec![DialogueChoiceDef {
                    label: "Got it — let's build!".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![],
                }],
            }],
            quest_id: None,
            quest_title: None,
            quest_objective: None,
            voice_sfx: Some("npc_voice_synth_friendly".into()),
            portrait_color: [56, 204, 248],
            tuning: Default::default(),
        }],
        lights: vec![BlueprintLightDef {
            id: "vault_core".into(),
            room: "vault_chamber".into(),
            x: 2.5,
            y: 2.5,
            z: 1.4,
            color: [0.35, 0.85, 1.0],
            intensity: 3.2,
            radius: 5.0,
            flicker: 0.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..BlueprintLightDef::default()
        }],
        triggers: vec![],
        doors: vec![],
        force_fields: if physics_theme {
            vec![BlueprintForceFieldDef {
                id: "starter_jump_pad".into(),
                kind: ForceFieldKind::JumpPad,
                room: "main_hall".into(),
                x: 4.2,
                y: 1.6,
                z: 0.0,
                radius: 0.65,
                height: 0.4,
                strength: 5.0,
                direction: [0.0, 0.0, 1.0],
            }]
        } else {
            vec![]
        },
        constraints: Vec::<BlueprintConstraintDef>::new(),
        void: Default::default(),
        rules: vec![EventRuleDef {
            id: "welcome_rule".into(),
            once: true,
            when: RuleCondition::OnLevelStart,
            require_item: None,
            actions: vec![RuleAction::ShowMessage {
                text: format!("{title} — Press F8 to hot-reload blueprint edits"),
                duration: 4.0,
            }],
        }],
    };
    let _ = ConstraintKind::DistanceRope;

    // Validate topology BEFORE writing!
    let world = bp.compile()?;
    let rep = validate(&world);
    if !rep.ok() {
        return Err(format!("generated level '{id}' failed validation: {:?}", rep.errors));
    }

    let levels_dir = assets_dir.join("levels");
    fs::create_dir_all(&levels_dir).map_err(|e| e.to_string())?;
    let path = levels_dir.join(format!("{id}.toml"));
    fs::write(&path, bp.to_toml_string()?).map_err(|e| e.to_string())?;

    let description = format!("Custom {theme} world '{title}'");
    upsert_level_in_manifest(
        assets_dir,
        LevelManifestEntry {
            id: id.clone(),
            path: format!("levels/{id}.toml"),
            geometry_mode: mode,
            description: description.clone(),
        },
    )?;
    upsert_level_in_playlist(
        assets_dir,
        catalog_io::PlaylistLevelEntry {
            id: id.clone(),
            title: title.clone(),
            path: format!("levels/{id}.toml"),
            geometry_mode: mode,
            music_track: Some(music_track.into()),
            ambience_track: Some(amb_track.into()),
            next_level: None,
            description,
        },
    )?;

    Ok((path, rep.stats.cells, rep.stats.reachable))
}

/// Summary returned when batch-building all recipes in `assets/recipes/`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ForgeBuildSummary {
    pub meshes_built: Vec<String>,
    pub materials_built: Vec<String>,
    pub sfx_built: Vec<String>,
    pub music_built: Vec<String>,
}

/// Compile every `.toml` recipe in `assets/recipes/{meshes,materials,audio,music}/` (or a single recipe path!).
pub fn build_recipes(assets_dir: &Path, single_path: Option<&Path>) -> Result<ForgeBuildSummary, String> {
    let mut sum = ForgeBuildSummary::default();
    if let Some(path) = single_path {
        let raw = fs::read_to_string(path).map_err(|e| format!("read recipe '{}': {e}", path.display()))?;
        let path_str = path.to_string_lossy().to_ascii_lowercase();
        if path_str.contains("mesh") || raw.contains("[[parts]]") {
            let r: MeshRecipe = toml::from_str(&raw).map_err(|e| format!("mesh recipe: {e}"))?;
            let (_, _, asset) = build_mesh_recipe(assets_dir, &r)?;
            sum.meshes_built.push(asset.id);
        } else if path_str.contains("material") || raw.contains("base_color") {
            let r: MaterialRecipe = toml::from_str(&raw).map_err(|e| format!("material recipe: {e}"))?;
            let out = build_material_recipe(assets_dir, &r)?;
            sum.materials_built.push(out.slug);
        } else if path_str.contains("music") || raw.contains("progression") {
            let r: MusicRecipe = toml::from_str(&raw).map_err(|e| format!("music recipe: {e}"))?;
            let _ = build_music_recipe(assets_dir, &r)?;
            sum.music_built.push(r.id);
        } else {
            let r: SfxRecipe = toml::from_str(&raw).map_err(|e| format!("sfx recipe: {e}"))?;
            let _ = build_sfx_recipe(assets_dir, &r)?;
            sum.sfx_built.push(r.id);
        }
        return Ok(sum);
    }

    for (subdir, kind) in [
        ("recipes/meshes", "mesh"),
        ("recipes/materials", "material"),
        ("recipes/audio", "sfx"),
        ("recipes/music", "music"),
    ] {
        let dir = assets_dir.join(subdir);
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> =
            rd.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml")).collect();
        files.sort();
        for p in files {
            let raw = fs::read_to_string(&p).map_err(|e| format!("read '{}': {e}", p.display()))?;
            match kind {
                "mesh" => {
                    let r: MeshRecipe =
                        toml::from_str(&raw).map_err(|e| format!("parse mesh recipe '{}': {e}", p.display()))?;
                    let (_, _, asset) = build_mesh_recipe(assets_dir, &r)?;
                    sum.meshes_built.push(asset.id);
                }
                "material" => {
                    let r: MaterialRecipe =
                        toml::from_str(&raw).map_err(|e| format!("parse material recipe '{}': {e}", p.display()))?;
                    let out = build_material_recipe(assets_dir, &r)?;
                    sum.materials_built.push(out.slug);
                }
                "sfx" => {
                    let r: SfxRecipe =
                        toml::from_str(&raw).map_err(|e| format!("parse sfx recipe '{}': {e}", p.display()))?;
                    let _ = build_sfx_recipe(assets_dir, &r)?;
                    sum.sfx_built.push(r.id);
                }
                "music" => {
                    let r: MusicRecipe =
                        toml::from_str(&raw).map_err(|e| format!("parse music recipe '{}': {e}", p.display()))?;
                    let _ = build_music_recipe(assets_dir, &r)?;
                    sum.music_built.push(r.id);
                }
                _ => {}
            }
        }
    }
    Ok(sum)
}

/// Build an illuminated Euclidean studio pedestal [`LevelBlueprint`] designed specifically for
/// instant headless GPU ray-traced visual previews of any 3D mesh or custom PBR material!
pub fn studio_preview_blueprint(mesh_id: Option<&str>, material_slug: Option<&str>) -> LevelBlueprint {
    let floor_mat = material_slug.unwrap_or("marble_black");
    let wall_mat = material_slug.unwrap_or("basalt_rough");
    let mut actors = Vec::new();
    if let Some(mid) = mesh_id {
        actors.push(BlueprintActorDef {
            id: "preview_subject".into(),
            archetype: "prop".into(),
            room: "studio".into(),
            x: 2.95,
            y: 2.95,
            yaw_deg: -130.0,
            z_offset: 0.0,
            scale: 0.92,
            mesh_asset: Some(mid.into()),
            audio_asset: None,
            tag: None,
            physics: ActorPhysicsDef::default(),
            pitch_deg: 0.0,
            roll_deg: 0.0,
            ..BlueprintActorDef::default()
        });
    } else {
        // Material preview: display a sculptural pedestal to show glossy bounces & GI
        actors.push(BlueprintActorDef {
            id: "preview_pedestal".into(),
            archetype: "prop".into(),
            room: "studio".into(),
            x: 2.85,
            y: 2.85,
            yaw_deg: -135.0,
            z_offset: 0.0,
            scale: 0.95,
            mesh_asset: Some("spiral_pedestal".into()),
            audio_asset: None,
            tag: None,
            physics: ActorPhysicsDef::default(),
            pitch_deg: 0.0,
            roll_deg: 0.0,
            ..BlueprintActorDef::default()
        });
    }

    LevelBlueprint {
        name: format!("Manifold Asset Studio Preview — {}", mesh_id.or(material_slug).unwrap_or("Asset")),
        geometry_mode: GeometryMode::Euclidean,
        seed: 777,
        unit_meters: 2.0,
        post_profile: PostProfile::CinematicFilmic,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.04, 0.08, 0.18],
            horizon_color: [0.16, 0.26, 0.42],
            sun_dir: [0.45, -0.55, 0.70],
            sun_color: [1.0, 0.95, 0.88],
            sun_intensity: 1.35,
            ..SkySettings::default()
        },
        fog_color: [0.03, 0.05, 0.08],
        fog_density: 0.010,
        light_color: [0.95, 0.97, 1.0],
        spawn: RoomPoseBlueprint { room: "studio".into(), x: 1.15, y: 1.15, yaw_deg: 45.0 },
        rooms: vec![RoomBlueprint {
            id: "studio".into(),
            width: 5,
            depth: 5,
            floor_z: 0.0,
            ceil_z: 2.6,
            floor_mat: floor_mat.into(),
            wall_mat: wall_mat.into(),
            ceil_mat: "sky".into(),
            open_sky: true,
            light_every: 2,
            zone: 0,
            pillars: vec![],
            props: vec![],
            decals: vec![],
        }],
        connections: vec![],
        exits: vec![],
        signs: vec![],
        showcases: vec![],
        actors,
        npcs: vec![],
        lights: vec![
            BlueprintLightDef {
                id: "key_warm".into(),
                room: "studio".into(),
                x: 1.3,
                y: 3.1,
                z: 1.65,
                color: [1.0, 0.88, 0.72],
                intensity: 2.6,
                radius: 5.5,
                flicker: 0.0,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "rim_cyan".into(),
                room: "studio".into(),
                x: 3.8,
                y: 3.6,
                z: 1.45,
                color: [0.24, 0.80, 1.0],
                intensity: 2.4,
                radius: 5.0,
                flicker: 0.0,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![],
    }
}

/// Return copy-pasteable TOML schema documentation for any asset kind!
pub fn asset_schema_example(kind: &str) -> &'static str {
    match kind.to_ascii_lowercase().as_str() {
        "mesh" | "model" | "glb" => {
            r##"# Save to: assets/recipes/meshes/<slug>.toml   then run: manifold asset build
id = "plasma_lantern"
category = "custom"
description = "Hovering crystalline plasma lantern"
target_height = 0.90
# Sizing as in assets.toml: scale = 0.5 (units x 0.5 = cells; wins), real_scale = true (metres,
# 1 cell = 2 m), keep_origin = true (the authored origin stays the pivot: wheels, limbs).

[[nodes]]
name = "core"
parent = "root"
position = [0.0, 0.0, 0.45]   # rest position, in the parent's space
# rotation = [0.0, 0.0, 30.0] # rest rotation: degrees about x, then y, then z (or rotation_quat = [x, y, z, w])
# scale = [1.0, 1.0, 1.0]     # rest scale
anim = "spin_z"        # none | spin_z | spin_x | spin_y | bob_z | head_look | sway_x (the clip "default")
anim_duration = 3.0
anim_amplitude = 0.08

[[parts]]
shape = "frustum"      # box | cylinder | cone | frustum | sphere | torus | crystal | pyramid | capsule | wire | line
node = "root"          # part coordinates are relative to their node, not to the model
pos = [0.0, 0.0, 0.0]
radius = 0.24
radius_top = 0.18
height = 0.18
color = "#242a38"      # #RRGGBB, r,g,b, or named color (gold, cyan, crimson, emerald, steel, obsidian...)
roughness = 0.35
emissive = 0.0

[[parts]]
shape = "crystal"
node = "core"
pos = [0.0, 0.0, -0.04]
radius = 0.14
height = 0.34
sides = 6
color = "cyan"
roughness = 0.10
emissive = 1.6

[[parts]]
shape = "box"          # box: pos + size [wx, wy, h], or min/max, or pos + pos2 (opposite corners)
node = "root"
pos = [-0.2, -0.2, 0.0]
pos2 = [0.2, 0.2, 0.05]
color = "white"        # multiplies the texture
metallic = 0.3
texture = "textures/my_plate.png"  # optional .png/.jpg, relative to the assets dir; per-shape UVs

[[parts]]
shape = "cone"         # a tilted spike: any part can be turned
node = "root"
pos = [0.18, 0.0, 0.05]
radius = 0.03
height = 0.16
rotation = [0.0, 35.0, 0.0]  # degrees about x, then y, then z, about `pos` (or rotation_quat = [x, y, z, w])
# pivot = [0.18, 0.0, 0.05]  # turn about another point (default: pos; the centre of a min/max or pos + pos2 box)
sides = 6              # segments, at least 3; a cone costs sides + (sides - 2) triangles
color = "steel"
# Other part fields: radius, radius_top, height, sides (segments; pyramid 4 = rectangular base),
# rings (sphere: pole to pole, default sides / 2; capsule: per rounded end, default sides / 4),
# caps = false (no end caps on a cylinder or frustum, no base on a cone or pyramid),
# smooth = true (smooth shading of curved sides), minor_sides (torus tube),
# axis = "x" | "y" | "z" (cylinders).
# double_sided = true      # per part: a two-sided sheet (cloth, flag, leaf card), so light probes
#                          # beside it do not take its back for the inside of a solid.
# shape = "wire": a tube of `radius` (default 0.01) through `points = [[x, y, z], ...]` (or from
# `pos` to `pos2`), `sides` around (default 4). Keep wires at least about a pixel thick where they
# are seen (see "Thin geometry" in AGENTS.md); thinner ones break into dots.
# shape = "line": a line of true `radius` (default 0.002) through `points` (or `pos` to `pos2`),
# drawn at least one traced pixel wide and as faint as its real coverage, so it never breaks into
# dots (wires, strings, stitching). No texture; the .glb gets a plain tube of the true radius.

# Named, keyframed clips, played by name (`anim_clip` of actors and NPCs, `AvatarClips`). A value
# replaces the node's rest value while the clip plays; relative = true makes values offsets from
# the rest pose. Per track: times (seconds) and any of position, rotation (degrees, as above) or
# rotation_quat, scale, one value per time; interpolation = "linear" | "step".
[[clips]]
name = "pulse"
# duration = 1.0       # default: the last key time

[[clips.tracks]]
node = "core"
times = [0.0, 0.5, 1.0]
scale = [[1.0, 1.0, 1.0], [1.25, 1.25, 1.25], [1.0, 1.0, 1.0]]
relative = true
# replace_builtin = true   # top-level: required when `id` is a built-in mesh
"##
        }
        "material" | "texture" | "pbr" => {
            r##"# Save to: assets/recipes/materials/<slug>.toml   then run: manifold asset build
slug = "aether_hex_gold"
display_name = "Aether Hex Gold"
category = "scifi"
pattern = "hex"            # hex | brick | marble | wood | metal | neon | organic | checker | weave | stone | circuit | water | tiles
base_color = "#101b2e"
secondary_color = "#f5c542"
roughness = 0.22
metallic = 0.78
normal_strength = 1.9
emissive = "#38ccf8"
tile_scale = 6.0             # rounded to an even number (2..24) so every pattern tiles
seed = 42
override_slot = "concrete" # Optional: replaces a GPU PBR slot (0..127) via assets/textures/custom/
"##
        }
        "sfx" | "audio" | "sound" => {
            r#"# Save to: assets/recipes/audio/<slug>.toml   then run: manifold asset build
id = "gravity_pulse"
bus = "sfx"           # sfx | ui | ambience
category = "physics"
description = "Quantum gravity pulse burst"
duration_secs = 0.45
looping = false
waveform = "bell"     # sine | square | saw | triangle | noise | bell
freq_start = 240.0
freq_end = 760.0
harmonic2 = 0.40
harmonic3 = 0.20
noise_mix = 0.08
attack_secs = 0.015
decay_rate = 4.5
vibrato_hz = 10.0
vibrato_depth = 0.06
gain = 0.75
seed = 77
"#
        }
        "music" | "track" | "bgm" => {
            r#"# Save to: assets/recipes/music/<slug>.toml   then run: manifold asset build
id = "track_starlight_lab"
category = "synthwave"
description = "Upbeat orbital synthwave arpeggio"
bpm = 120.0
duration_secs = 6.0
root_midi = 50                 # 48=C3, 50=D3, 52=E3, 57=A3
scale = "minor"                # minor | major | pentatonic | phrygian | dorian | hijaz
progression = [0, 5, 3, 4]
arp_pattern = [0, 2, 4, 7, 4, 2, 5, 4]
pad_level = 0.28
bass_level = 0.34
lead_level = 0.26
drums_level = 0.28
seed = 99
"#
        }
        "npc" => {
            r##"# Quick 1-command creation:
#   manifold asset new npc cyber_sage --role quest_giver --color "#1e3a5f" --accent "#38ccf8"
# Generates assets/npcs/cyber_sage.toml AND a matching animated assets/meshes/npc_cyber_sage.glb!
"##
        }
        "sky" | "environment" => {
            r##"# Quick 1-command creation:
#   manifold asset new sky aurora_dusk --mood sunset --zenith "#12183b" --horizon "#ff7b54"
# Generates assets/environments/aurora_dusk.toml!
"##
        }
        "level" | "world" => {
            r#"# Quick 1-command creation:
#   manifold asset new level neon_arena --mode hybrid --theme physics
# Generates validated assets/levels/neon_arena.toml AND registers it in level_playlist.toml!
"#
        }
        _ => {
            r#"Available asset kinds for `manifold asset new <kind> <slug>` & `manifold asset schema <kind>`:
  mesh      — Declarative 3D .glb model recipe (templates: prop, npc, vehicle, weapon, tree, crystal, pillar, creature)
  material  — Seamless 256x256 PBR Albedo/Normal/ORM material (patterns: hex, brick, marble, wood, metal, neon, organic, checker, weave, stone, circuit, water, tiles)
  sfx       — Synthesized 16-bit PCM .wav SFX/ambience (presets: laser, explosion, jump, chime, footstep, portal, impact, whoosh, voice, ambient)
  music     — Looping stereo .wav music track (moods: synthwave, ambient, zen, dungeon, boss, classical, cyber, ocean)
  npc       — Declarative NPC template + optional auto-built animated .glb rig
  sky       — Sky dome, directional sun, fog & PostProfile preset (moods: sunset, cyberpunk, arctic, zen, volcanic, space, noir, tropical)
  level     — Pre-validated Euclidean/Hybrid/Non-Euclidean playable world registered in LevelManager

Plus 1-command external file import:
  manifold asset import <file.glb|file.png|file.jpg|file.wav|file.ogg> [--as <slug>] [--override <mat_slot>]
"#
        }
    }
}

// ============================================================================
// MANIFEST / AUDIO CENTER / PLAYLIST AUTO-SYNC HELPERS
// ============================================================================

fn load_or_default_manifest(assets_dir: &Path) -> Result<AssetManifest, String> {
    Ok(catalog_io::read_manifest(assets_dir)?.unwrap_or_else(|| AssetManifest {
        engine_version: env!("CARGO_PKG_VERSION").into(),
        audio_center_manifest: catalog_io::AUDIO_CENTER_REL.into(),
        level_playlist_manifest: catalog_io::PLAYLIST_REL.into(),
        ..Default::default()
    }))
}

fn save_manifest(assets_dir: &Path, m: AssetManifest) -> Result<(), String> {
    catalog_io::write_manifest(assets_dir, m)
}

/// Fail before writing anything when one of the shared catalogs exists but does not parse.
fn ensure_catalogs_readable(assets_dir: &Path) -> Result<(), String> {
    catalog_io::read_manifest(assets_dir)?;
    catalog_io::read_audio_center(assets_dir)?;
    catalog_io::read_playlist(assets_dir)?;
    Ok(())
}

fn upsert_mesh_in_manifest(assets_dir: &Path, asset: &MeshAsset, source: Option<&str>) -> Result<(), String> {
    upsert_mesh_in_manifest_with_group(assets_dir, asset, source, None)
}

fn upsert_mesh_in_manifest_with_group(
    assets_dir: &Path,
    asset: &MeshAsset,
    source: Option<&str>,
    group: Option<&str>,
) -> Result<(), String> {
    let mut m = load_or_default_manifest(assets_dir)?;
    let mut entry = MeshManifestEntry {
        id: asset.id.clone(),
        category: asset.category.clone(),
        path: format!("meshes/{}.glb", asset.id),
        target_height: asset.target_height,
        animated: asset.is_animated(),
        description: asset.description.clone(),
        group: group.map(str::to_string),
        source: source.map(str::to_string),
        ..Default::default()
    };
    entry.set_import_options(&asset.import);
    if let Some(slot) = m.meshes.iter_mut().find(|e| e.id == entry.id) {
        entry.materials = std::mem::take(&mut slot.materials);
        entry.lods = std::mem::take(&mut slot.lods);
        entry.shadow_proxy = std::mem::take(&mut slot.shadow_proxy);
        entry.secondary_proxy = std::mem::take(&mut slot.secondary_proxy);
        entry.ordered_bvh = slot.ordered_bvh.take();
        if entry.source.is_none() {
            entry.source = std::mem::take(&mut slot.source);
        }
        *slot = entry;
    } else {
        m.meshes.push(entry);
    }
    save_manifest(assets_dir, m)
}

fn upsert_material_in_manifest(assets_dir: &Path, def: &MaterialAssetDef) -> Result<(), String> {
    let mut m = load_or_default_manifest(assets_dir)?;
    let entry = MaterialManifestEntry {
        id: def.id,
        slug: def.slug.clone(),
        category: def.category.clone(),
        path: format!("materials/{}.toml", def.slug),
        albedo_map: def.albedo_map.clone(),
        normal_map: def.normal_map.clone(),
        orm_map: def.orm_map.clone(),
    };
    if let Some(slot) = m.materials.iter_mut().find(|e| e.slug == entry.slug) {
        *slot = entry;
    } else {
        m.materials.push(entry);
    }
    save_manifest(assets_dir, m)
}

fn upsert_npc_in_manifest(assets_dir: &Path, entry: NpcTemplateManifestEntry) -> Result<(), String> {
    let mut m = load_or_default_manifest(assets_dir)?;
    if let Some(slot) = m.npcs.iter_mut().find(|e| e.id == entry.id) {
        *slot = entry;
    } else {
        m.npcs.push(entry);
    }
    save_manifest(assets_dir, m)
}

fn upsert_env_in_manifest(assets_dir: &Path, entry: EnvironmentManifestEntry) -> Result<(), String> {
    let mut m = load_or_default_manifest(assets_dir)?;
    if let Some(slot) = m.environments.iter_mut().find(|e| e.id == entry.id) {
        *slot = entry;
    } else {
        m.environments.push(entry);
    }
    save_manifest(assets_dir, m)
}

fn upsert_level_in_manifest(assets_dir: &Path, entry: LevelManifestEntry) -> Result<(), String> {
    let mut m = load_or_default_manifest(assets_dir)?;
    if let Some(slot) = m.levels.iter_mut().find(|e| e.id == entry.id) {
        *slot = entry;
    } else {
        m.levels.push(entry);
    }
    save_manifest(assets_dir, m)
}

#[allow(clippy::too_many_arguments)]
fn upsert_audio_entry(
    assets_dir: &Path,
    id: &str,
    bus: AudioBus,
    category: &str,
    rel_path: &str,
    default_gain: f32,
    looping: bool,
    duration_secs: f32,
    description: &str,
) -> Result<(), String> {
    let mut catalog = catalog_io::read_audio_center(assets_dir)?.unwrap_or_default();
    let mut m = load_or_default_manifest(assets_dir)?;

    let next_id = catalog.entries.iter().map(|e| e.clip_id).max().unwrap_or(200).saturating_add(1).max(200);
    let existing_id = catalog.entries.iter().find(|e| e.id == id).map(|e| e.clip_id).unwrap_or(next_id);

    let entry = AudioAssetEntry {
        clip_id: existing_id,
        id: id.into(),
        bus,
        category: category.into(),
        path: rel_path.into(),
        default_gain,
        looping,
        pitch_variance: if matches!(bus, AudioBus::Sfx) && !looping { 0.04 } else { 0.0 },
        ref_distance: 2.5,
        duration_secs,
        description: description.into(),
    };
    if let Some(slot) = catalog.entries.iter_mut().find(|e| e.id == id) {
        *slot = entry;
    } else {
        catalog.entries.push(entry);
    }
    catalog_io::write_audio_center(assets_dir, &catalog)?;

    let me = AudioManifestEntry {
        id: id.into(),
        category: category.into(),
        path: rel_path.into(),
        duration_secs,
        description: description.into(),
    };
    let list = if matches!(bus, AudioBus::Music) { &mut m.music } else { &mut m.audio };
    if let Some(slot) = list.iter_mut().find(|e| e.id == id) {
        *slot = me;
    } else {
        list.push(me);
    }
    save_manifest(assets_dir, m)
}

/// Insert or replace (by id) a level in `levels/level_playlist.toml`. A missing playlist is
/// seeded with the built-in campaign (what the Level Manager uses when the file is absent); an
/// existing playlist that does not parse is an error and is left untouched.
fn upsert_level_in_playlist(assets_dir: &Path, entry: catalog_io::PlaylistLevelEntry) -> Result<(), String> {
    let mut playlist = catalog_io::read_playlist(assets_dir)?.unwrap_or_else(catalog_io::PlaylistFile::builtin);
    playlist.upsert(entry);
    catalog_io::write_playlist(assets_dir, &playlist)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn unknown_names_are_errors_listing_the_valid_ones() {
        let d = tmp("manifold_forge_names_test");
        let e = mesh_recipe_from_template("x", "nonsense", "#fff", "#000", None, None).unwrap_err();
        assert!(e.contains("valid:") && e.contains("creature"), "{e}");
        assert!(sfx_recipe_from_preset("x", "nope", None, None).unwrap_err().contains("laser"));
        assert!(music_recipe_from_mood("x", "nope", None, None).unwrap_err().contains("synthwave"));
        assert!(create_sky_asset(&d, "x", "nope", None, None, None, false).unwrap_err().contains("sunset"));
        assert!(create_level_asset(&d, "x", "nonsense", "scifi", false).unwrap_err().contains("hybrid"));
        assert!(create_level_asset(&d, "x", "hybrid", "nonsense", false).unwrap_err().contains("backrooms"));
        let npc = |role: &str, behavior: &str| NpcCreateParams {
            slug: "someone".into(),
            display_name: None,
            title: None,
            faction: None,
            role: role.into(),
            behavior: behavior.into(),
            mesh_asset: Some("cargo_crate".into()),
            primary_color: "#fff".into(),
            accent_color: "#000".into(),
            greeting: None,
            force: false,
        };
        assert!(create_npc_asset(&d, &npc("nope", "idle")).unwrap_err().contains("quest_giver"));
        assert!(create_npc_asset(&d, &npc("guard", "nope")).unwrap_err().contains("wander"));
        let mut mesh_missing = npc("guard", "idle");
        mesh_missing.mesh_asset = Some("no_such_mesh".into());
        assert!(create_npc_asset(&d, &mesh_missing).is_err());
        let mut mat = MaterialRecipe {
            slug: "my_mat".into(),
            display_name: String::new(),
            category: "custom".into(),
            pattern: "nope".into(),
            base_color: "#808080".into(),
            secondary_color: "#202020".into(),
            roughness: 0.5,
            metallic: 0.0,
            normal_strength: 1.0,
            emissive: None,
            tile_scale: 6.0,
            seed: 1,
            override_slot: None,
            replace_builtin: false,
        };
        assert!(build_material_recipe(&d, &mat).unwrap_err().contains("weave"));
        mat.pattern = "hex".into();
        mat.override_slot = Some("bogus".into());
        assert!(build_material_recipe(&d, &mat).unwrap_err().contains("concrete"));
        assert!(!d.join("textures/custom/bogus_albedo.png").exists());
        // Nothing was written by the failed calls.
        assert!(!d.join("assets.toml").exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn builtin_names_need_force_and_reserved_names_are_refused() {
        let d = tmp("manifold_forge_collision_test");
        let r = mesh_recipe_from_template("npc_guard", "npc", "#fff", "#000", None, None).unwrap();
        assert!(build_mesh_recipe(&d, &r).unwrap_err().contains("--force"));
        let mut forced = r.clone();
        forced.replace_builtin = true;
        build_mesh_recipe(&d, &forced).expect("forced replacement");
        let npc = NpcCreateParams {
            slug: "scientist".into(),
            display_name: None,
            title: None,
            faction: None,
            role: "scholar".into(),
            behavior: "idle".into(),
            mesh_asset: None,
            primary_color: "#fff".into(),
            accent_color: "#000".into(),
            greeting: None,
            force: false,
        };
        assert!(create_npc_asset(&d, &npc).unwrap_err().contains("npc_scientist"));
        let sfx = sfx_recipe_from_preset("portal_transition", "portal", None, None).unwrap();
        assert!(build_sfx_recipe(&d, &sfx).is_err());
        assert!(create_level_asset(&d, "zen_garden_sanctuary", "hybrid", "zen", false).is_err());
        assert!(create_sky_asset(&d, "clear_daylight", "sunset", None, None, None, false).is_err());
        for bad in ["con", "NUL", "com1", "Lpt9", "aux"] {
            assert!(sanitize_slug(bad).is_err(), "{bad}");
        }
        assert!(sanitize_slug("console").is_ok() && sanitize_slug("com10").is_ok());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn nodes_with_different_cycle_lengths_never_freeze() {
        let mut r = mesh_recipe_from_template("two_spinners", "prop", "#fff", "#000", None, None).unwrap();
        r.nodes[0].anim_duration = 3.0;
        r.nodes.push(MeshNodeRecipe {
            name: "fast".into(),
            parent: None,
            position: [0.3, 0.0, 0.3],
            anim: "spin_z".into(),
            anim_duration: 0.5,
            anim_amplitude: 0.0,
            ..MeshNodeRecipe::default()
        });
        let mut p = part_base("box", "fast", "#fff", 0.5, 0.0);
        p.size = [0.05, 0.3, 0.05];
        r.parts.push(p);
        let m = r.compile().unwrap();
        assert_eq!(m.clip_count(), 1);
        assert!((m.clip_duration(0) - 3.0).abs() < 1e-6);
        let fast = &m.animations[0].channels[1];
        // 6 cycles of 0.5 s across the 3 s clip: keys right up to the end.
        assert!((fast.times.last().unwrap() - 3.0).abs() < 1e-5);
        assert_eq!(fast.times.len(), 6 * 4 + 1);
        // The fast spinner still moves in the second half of the clip.
        let a = m.posed_triangles(0, 2.6);
        let b = m.posed_triangles(0, 2.7);
        assert_ne!(a.last().unwrap().v0, b.last().unwrap().v0);
    }

    #[test]
    fn recipe_parent_must_exist_and_root_is_reserved() {
        let mut r = mesh_recipe_from_template("parent_test", "prop", "#fff", "#000", None, None).unwrap();
        r.nodes[0].parent = Some("rotr".into());
        assert!(r.compile().unwrap_err().contains("rotr"));
        r.nodes[0].parent = Some("root".into());
        r.nodes[0].name = "root".into();
        assert!(r.compile().is_err());
    }

    #[test]
    fn forge_material_patterns_are_periodic_for_every_scale() {
        // Seamless means texel(u, v) == texel(u + 1, v) == texel(u, v + 1).
        for pattern in MATERIAL_PATTERNS {
            for tile_scale in [2.0f32, 5.0, 6.0, 7.0, 13.0] {
                let scale = (tile_scale.clamp(2.0, 24.0) * 0.5).round() * 2.0;
                let period = (scale as i32).max(2);
                let mut bad = 0;
                for i in 0..400u32 {
                    let u = ((i * 7919) % 997) as f32 / 997.0;
                    let v = ((i * 104_729) % 991) as f32 / 991.0;
                    let a = recipe_texel(pattern, scale, period, 9, u, v);
                    for b in [
                        recipe_texel(pattern, scale, period, 9, u + 1.0, v),
                        recipe_texel(pattern, scale, period, 9, u, v + 1.0),
                    ] {
                        let d = [(a.0 - b.0), (a.1 - b.1), (a.2 - b.2), (a.3 - b.3), (a.4 - b.4), (a.5 - b.5)]
                            .iter()
                            .fold(0.0f32, |m, x| m.max(x.abs()));
                        if d > 1e-2 {
                            bad += 1;
                        }
                    }
                }
                // A couple of samples may sit exactly on a hard edge and flip by rounding.
                assert!(
                    bad <= 4,
                    "pattern '{pattern}' at scale {tile_scale} is not periodic ({bad}/800 samples differ)"
                );
            }
        }
    }

    #[test]
    fn imported_photos_keep_srgb_albedo() {
        let d = tmp("manifold_forge_srgb_test");
        let img = crate::atlas::AtlasImage { width: 4, height: 4, rgba: [128, 128, 128, 255].repeat(16) };
        let src = d.join("grey.png");
        fs::write(&src, img.encode_png().unwrap()).unwrap();
        let out = import_image_as_pbr(&src, &d, "grey_photo", None, 0.5, 0.0, 1.0, false).unwrap();
        let albedo = load_rgba_256(&out.albedo_path).unwrap();
        // Albedo keeps its sRGB byte 128 (the renderer decodes albedo once).
        assert!((albedo[0] as i32 - 128).abs() <= 1, "{}", albedo[0]);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn photo_import_normal_and_orm_unchanged() {
        let d = tmp("manifold_forge_grad_test");
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for y in 0..16usize {
            for x in 0..16usize {
                let o = (y * 16 + x) * 4;
                rgba[o] = (x * 16 + 8) as u8;
                rgba[o + 1] = (y * 16 + 8) as u8;
                rgba[o + 2] = ((x + y) * 8) as u8;
                rgba[o + 3] = 255;
            }
        }
        let src = d.join("grad.png");
        fs::write(&src, crate::atlas::AtlasImage { width: 16, height: 16, rgba }.encode_png().unwrap()).unwrap();
        let roughness = 0.55f32;
        let metallic = 0.15f32;
        let normal_strength = 1.8f32;
        let out =
            import_image_as_pbr(&src, &d, "grad_photo", None, roughness, metallic, normal_strength, false).unwrap();

        // Compute expected normal & ORM from the resized photo's linearised luminance (legacy formula).
        let resized = image::open(&src)
            .unwrap()
            .resize_exact(256, 256, image::imageops::FilterType::Triangle)
            .to_rgba8()
            .into_raw();
        let mut heights = vec![0.5f32; 256 * 256];
        let mut exp_orm = vec![255u8; 256 * 256 * 4];
        for i in 0..(256 * 256) {
            let r = srgb8_to_linear8(resized[i * 4]) as f32 / 255.0;
            let g = srgb8_to_linear8(resized[i * 4 + 1]) as f32 / 255.0;
            let b = srgb8_to_linear8(resized[i * 4 + 2]) as f32 / 255.0;
            let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0).sqrt();
            heights[i] = lum;
            let ao = (0.68 + lum * 0.32).clamp(0.0, 1.0);
            let rough = (roughness + (0.5 - lum) * 0.18).clamp(0.04, 0.98);
            exp_orm[i * 4] = (ao * 255.0).round() as u8;
            exp_orm[i * 4 + 1] = (rough * 255.0).round() as u8;
            exp_orm[i * 4 + 2] = (metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
            exp_orm[i * 4 + 3] = 0;
        }
        let exp_normal = sobel_normal_from_heights(&heights, 256, normal_strength.clamp(0.3, 6.0));
        let got_normal = load_rgba_256(&out.normal_path).unwrap();
        let got_orm = load_rgba_256(&out.orm_path).unwrap();
        assert_eq!(got_normal, exp_normal, "generated normal PNG changed");
        assert_eq!(got_orm, exp_orm, "generated ORM PNG changed");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn forge_orm_alpha_is_the_emission_mask() {
        let rec = MaterialRecipe {
            slug: "glow".into(),
            display_name: String::new(),
            category: "custom".into(),
            pattern: "neon".into(),
            base_color: "#101010".into(),
            secondary_color: "#00ffff".into(),
            roughness: 0.5,
            metallic: 0.2,
            normal_strength: 1.5,
            emissive: Some("cyan".into()),
            tile_scale: 6.0,
            seed: 9,
            override_slot: None,
            replace_builtin: false,
        };
        let (_, _, orm) = bake_recipe_pbr_maps(&rec, 64).unwrap();
        let alphas: Vec<u8> = orm.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        assert!(alphas.contains(&255) && alphas.contains(&0));
    }
}
