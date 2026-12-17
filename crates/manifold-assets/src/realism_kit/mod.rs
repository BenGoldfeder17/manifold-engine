//! Generated realism calibration kit (`manifold make realism-kit`).
//!
//! Writes binary glTF 2.0 (`.glb`) files through its own minimal writer (`gltf_writer`), reference
//! PNG images, and a `kit.toml` manifest describing every asset and its physical ground-truth facts.
//!
//! # Conventions
//! - **Kit frame**: generators work in metres, right-handed, **Z up, +x = the asset's front**.
//!   [`gltf_writer::write_glb`] converts positions, normals, tangents, and node transforms to glTF
//!   Y-up via `(x, y, z) -> (y, z, x)` (a proper rotation that preserves winding and tangent
//!   handedness; glTF `+Z` = kit `+x`). Importing with
//!   `MeshImportOptions::real_scale().keep_origin()` maps back to kit coordinates divided by
//!   `CELL_METERS` (2.0).
//! - **Texture coordinates**: glTF standard — `u` right, `v` **down** the image (row index), origin
//!   at the top-left texel corner.
//! - **Tangent frame**: `TANGENT.xyz` is unit, orthogonal to the vertex normal, pointing along `+u`;
//!   the bitangent `B = cross(N, T.xyz) * T.w` points to the **top of the image** (`-v`). Normal
//!   maps are OpenGL style ("green up"): `rgb = n_ts * 0.5 + 0.5` with `x` along `T`, `y` along `B`,
//!   `z` along `N`. A UV-mirrored copy reverses `T` and sets `w = -1`. [`maps::perturb_normal`] is
//!   the kit's reference decoder.
//! - **Colour & ORM**: base-colour and emissive images are sRGB; normal, ORM, and height images are
//!   linear. Material factors are linear. ORM packs R = occlusion, G = roughness, B = metallic.
//!   Occlusion lives in ORM only and is never multiplied into the base colour: the renderer
//!   applies ORM.r, so a baker that also darkened the albedo would count every crevice twice.
//! - **Loading**: [`crate::PbrSet::load_dir`] / [`crate::PbrSet::load_kit_surface`] read a surface set
//!   back, and [`crate::decode_image_rgba8`] / [`crate::decode_png_gray16`] decode single maps.
//! - **Determinism**: identical options on the same machine produce byte-identical files using
//!   [`group_rng`] (`manifold_core::Rng`) and deterministic iteration (`BTreeMap`/`BTreeSet`).
//!   Cross-OS byte identity is not promised because `f32` transcendental functions use host `libm`.
//! - **Files & names**: every asset starts with `kit_` and never contains `_LOD`; paths use `/`.

pub mod bake;
pub mod calibration;
pub mod cover;
pub mod creature;
pub mod geom;
pub mod gltf_writer;
pub mod layouts;
pub mod manifest;
pub mod maps;
pub mod noise;
pub mod rock;
pub mod scale;
pub mod spheres;
pub mod surfaces;
pub mod trees;
pub mod variants;

use manifest::KitManifest;
use manifold_core::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Manifest schema version written to `kit.toml`.
pub const KIT_FORMAT_VERSION: u32 = 1;

/// Resolution / tessellation profile for kit generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KitProfile {
    #[default]
    Full,
    /// Small maps and meshes through the same code paths, for tests and CI.
    Quick,
}

/// Asset groups the realism kit can generate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KitGroup {
    Calibration,
    Rock,
    Surfaces,
    Trees,
    Cover,
    Scale,
    Variants,
    Creature,
}

impl KitGroup {
    /// Every group in generation order.
    pub const ALL: &'static [KitGroup] = &[
        Self::Calibration,
        Self::Rock,
        Self::Surfaces,
        Self::Trees,
        Self::Cover,
        Self::Scale,
        Self::Variants,
        Self::Creature,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Rock => "rock",
            Self::Surfaces => "surfaces",
            Self::Trees => "trees",
            Self::Cover => "cover",
            Self::Scale => "scale",
            Self::Variants => "variants",
            Self::Creature => "creature",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "calibration" => Some(Self::Calibration),
            "rock" => Some(Self::Rock),
            "surfaces" => Some(Self::Surfaces),
            "trees" => Some(Self::Trees),
            "cover" => Some(Self::Cover),
            "scale" => Some(Self::Scale),
            "variants" => Some(Self::Variants),
            "creature" => Some(Self::Creature),
            _ => None,
        }
    }

    /// Fixed per-group RNG fork salt.
    pub fn salt(self) -> u64 {
        match self {
            Self::Calibration => 0xCA1B,
            Self::Rock => 0x0C0C,
            Self::Surfaces => 0x5E75,
            Self::Trees => 0x7EE5,
            Self::Cover => 0xC0FE,
            Self::Scale => 0x5CA1,
            Self::Variants => 0x7A21,
            Self::Creature => 0xC7EA,
        }
    }
}

/// Options controlling realism-kit generation.
#[derive(Clone, Debug, PartialEq)]
pub struct KitOptions {
    pub seed: u64,
    pub profile: KitProfile,
    /// Groups to generate; empty means [`KitGroup::ALL`].
    pub groups: Vec<KitGroup>,
}

impl Default for KitOptions {
    fn default() -> Self {
        Self { seed: 1, profile: KitProfile::Full, groups: Vec::new() }
    }
}

/// A fresh deterministic RNG stream per group, independent of which other groups run.
pub fn group_rng(seed: u64, group: KitGroup) -> Rng {
    Rng::new(seed).fork(group.salt())
}

/// Output destination for generated kit files.
pub trait KitSink {
    fn put(&mut self, path: &str, bytes: &[u8]) -> Result<(), String>;
}

/// In-memory sink storing every generated file keyed by relative `/`-separated path.
#[derive(Default, Clone, Debug)]
pub struct MemorySink {
    pub files: BTreeMap<String, Vec<u8>>,
}

impl KitSink for MemorySink {
    fn put(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        validate_rel_path(path)?;
        self.files.insert(path.to_string(), bytes.to_vec());
        Ok(())
    }
}

/// Filesystem sink writing generated kit files under `root` without deleting unrelated files.
pub struct DirSink {
    root: PathBuf,
    pub bytes_written: u64,
    pub files_written: usize,
}

impl DirSink {
    /// Open `root` for writing (creating it if missing; errors if `root` exists and is not a
    /// directory).
    pub fn new(root: &Path) -> Result<Self, String> {
        if root.exists() && !root.is_dir() {
            return Err(format!("output path '{}' exists and is not a directory", root.display()));
        }
        fs::create_dir_all(root).map_err(|e| format!("failed to create '{}': {e}", root.display()))?;
        Ok(Self { root: root.to_path_buf(), bytes_written: 0, files_written: 0 })
    }
}

impl KitSink for DirSink {
    fn put(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        validate_rel_path(path)?;
        let full = self.root.join(path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
        fs::write(&full, bytes).map_err(|e| format!("failed to write '{}': {e}", full.display()))?;
        self.bytes_written += bytes.len() as u64;
        self.files_written += 1;
        Ok(())
    }
}

fn validate_rel_path(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains(':')
        || path.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(format!("invalid kit relative path '{path}'"));
    }
    Ok(())
}

/// Generate the selected groups into `sink` (each file as soon as it is built), then `kit.toml`.
pub fn generate_into(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<KitManifest, String> {
    if opts.seed > i64::MAX as u64 {
        return Err(format!("kit seed {} exceeds TOML i64::MAX ({})", opts.seed, i64::MAX));
    }
    let selected: BTreeSet<KitGroup> = if opts.groups.is_empty() {
        KitGroup::ALL.iter().copied().collect()
    } else {
        opts.groups.iter().copied().collect()
    };

    let mut manifest = KitManifest {
        kit_version: KIT_FORMAT_VERSION,
        seed: opts.seed,
        profile: opts.profile,
        generator: format!("manifold-engine realism kit {}", env!("CARGO_PKG_VERSION")),
        meshes: Vec::new(),
        surfaces: Vec::new(),
        layouts: Vec::new(),
        references: Vec::new(),
    };

    for &group in KitGroup::ALL {
        if !selected.contains(&group) {
            continue;
        }
        match group {
            KitGroup::Calibration => {
                let (meshes, refs) = calibration::generate_calibration(opts, sink)?;
                manifest.meshes.extend(meshes);
                manifest.references.extend(refs);
            }
            KitGroup::Rock => {
                let meshes = rock::generate_rock(opts, sink)?;
                manifest.meshes.extend(meshes);
            }
            KitGroup::Surfaces => {
                let surfaces = surfaces::generate_surfaces(opts, sink)?;
                manifest.surfaces.extend(surfaces);
            }
            KitGroup::Trees => {
                let meshes = trees::generate_trees(opts, sink)?;
                manifest.meshes.extend(meshes);
            }
            KitGroup::Cover => {
                let meshes = cover::generate_cover(opts, sink)?;
                manifest.meshes.extend(meshes);
            }
            KitGroup::Scale => {
                let (meshes, layouts) = scale::generate_scale(opts, sink)?;
                manifest.meshes.extend(meshes);
                manifest.layouts.extend(layouts);
            }
            KitGroup::Variants => {
                let variants = variants::generate_variants(opts, sink)?;
                manifest.surfaces.extend(variants);
            }
            KitGroup::Creature => {
                let meshes = creature::generate_creatures(opts, sink)?;
                manifest.meshes.extend(meshes);
            }
        }
    }

    let toml_str = manifest.to_toml_string()?;
    sink.put("kit.toml", toml_str.as_bytes())?;
    Ok(manifest)
}

/// [`generate_into`] writing into `out_dir` through a [`DirSink`].
pub fn write_realism_kit(out_dir: &Path, opts: &KitOptions) -> Result<KitManifest, String> {
    let mut sink = DirSink::new(out_dir)?;
    generate_into(opts, &mut sink)
}
