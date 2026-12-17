//! Realism demo scenes (`R56a`), test rooms, and poses `P1`–`P9` built solely from
//! `manifold_assets::realism_kit` and `WorldBuilder` (zero stock content).
//!
//! Geometry, material sets, lighting, and camera placements (the poses, and the checks run on
//! them, are listed in `docs/ARCHITECTURE.md`, "Realism demo checks"):
//! - **Budget set**: 32x32 open-sky Euclidean courtyard (`OPEN_BOUNDARY`, 6-cell = 12 m lid),
//!   gentle sloped floor heights (R73), gravel-soil ground with world UVs `scale = 4` (R19),
//!   painted concrete path (`paint_floor_band`), two 6-cell-tall brick facades (game material ids
//!   129 & 130, 2048 class under `KitProfile::Full`), 4x6 interior beside the courtyard (1.5-cell
//!   ceiling, soffit above, thin glass window `kit_glass_pane`, doorway, oak floor, 2,000 cd/m²
//!   emissive fixture `kit_emissive_fixture`, shadowed spot light, chrome sphere, solid-glass
//!   bottle, and a rotated + mirrored portal doorway into a lit side room), calibration board,
//!   300k rock, 1.2M rock (auto-split via R16), ~20 card trees (`<= 6` cells tall, real card
//!   shadows, no proxies), 4,000 ground-cover clumps, walking skinned creature (R17/R39b), rigid
//!   cart crossing the yard (R39a), 0.15-cell contact box in facade shade, and physical sky at 35°
//!   sun elevation (plus `.hdr` round-trip via `physical_sky_map` / `write_environment_hdr`).
//! - **Density set**: budget world + 200 trees, 20,000 ground-cover instances, all five rocks
//!   (`>= 2M` unique resident triangles with raised mesh pool budget), and 32 material variants.
//! - **Test rooms & worlds**: L2 world (15-cell lid, 10° sun, mesh instances), leak room (single
//!   cell split by `kit_mesh_wall_panel`, spotlight on one side), and P8 world (10 skinned
//!   creatures walking).

use crate::atmosphere::physical_sky_map;
use crate::device::GpuContext;
use crate::env::{PHYSICAL_PRIMARY_RANGE, STYL_TO_NITS, ev100_to_exposure};
use crate::env_map::{EnvironmentMap, load_environment_hdr, write_environment_hdr};
use crate::light_profiles::LightProfile;
use crate::reference::{
    CompareInput, EngineUnits, GPU_PRIMARY_RANGE, GpuCompareConfig, RefCamera, RefConfig, RefCrop, RefEnvironment,
    RefPose, build_valid_mask, capture_sky_and_sun_gpu, compare, luminance, ref_scene_from_pose,
    ref_scene_from_pose_with_sun, render_gpu_linear_with, render_reference, ssim_tonemapped,
};
use crate::{
    DebugView, Denoise, DynamicLightInput, FrameScene, LightShape, LightUnits, MsStats, PARITY_RANGE, ParityMeshes,
    PassTimings, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode, summarize_pass_timings,
};
use manifold_assets::bvh::MeshGpuFrame;
use manifold_assets::math::{linear_to_srgb, srgb_to_linear};
use manifold_assets::realism_kit::layouts::{KitLayout, KitPlacement};
use manifold_assets::realism_kit::manifest::{KitManifest, KitSurfaceEntry};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, ImportReport, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode,
    MeshOrigin, NO_MESH_TEX, NormalConvention, PartBuilder, TextureSize, load_gltf_bytes_split_with_report,
};
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{CELL_METERS, flag};
use manifold_core::gpu::{GpuCell, LightBake, pack_cells};
use manifold_core::view::{AutoExposure, Camera, ExposureMode};
use manifold_core::world::{
    EdgeKind, GeometryMode, HeightFog, LevelMeta, Light, Pose, SkyModel, SkySettings, UvOrigin, World,
};
use manifold_light::{BakeConfig, bake};
use serde::Serialize;
use std::f32::consts::{FRAC_PI_2, PI};
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod known_issues;
pub use known_issues::{FailedPart, KNOWN_ISSUES, KNOWN_ISSUES_MEASURED_ON, KnownIn, KnownIssue, known_issue};

/// Deterministic realism-kit seed used for all demo scenes.
pub const DEMO_KIT_SEED: u64 = 1;

/// Game material ids (`>= 128`, R46) mapped to generated kit PBR surface sets.
pub const MAT_GRAVEL: u8 = 128;
pub const MAT_BRICK_A: u8 = 129;
pub const MAT_BRICK_B: u8 = 130;
pub const MAT_OAK: u8 = 131;
pub const MAT_PATH: u8 = 132;
pub const MAT_INTERIOR_WALL: u8 = 133;
pub const MAT_INTERIOR_CEIL: u8 = 134;
/// First of 32 game material ids (`140..172`) holding the kit's 32 material variants in the density set.
pub const MAT_VARIANT_BASE: u8 = 140;

/// Persistent motion keys (`R39a`/`R39b`) for moving entities in the demo.
pub const MOTION_KEY_CREATURE: u64 = 1;
pub const MOTION_KEY_CART: u64 = 2;
pub const MOTION_KEY_P8_BASE: u64 = 100;

/// Default warm-up frames before static pose capture (full profile).
pub const DEFAULT_WARMUP_FRAMES: u32 = 64;
/// Frame count of the P6 tracking shot (full profile).
pub const P6_FRAMES: u32 = 120;
/// Mesh id for the rigid wooden courtyard cart built with `PartBuilder`.
pub const DEMO_CART_MESH_ID: &str = "demo_cart";
/// Mesh id for the matte neutral pedestal supporting the chrome sphere in P4.
pub const DEMO_PEDESTAL_MESH_ID: &str = "demo_pedestal";

/// Courtyard dimensions in cells (`32 x 32` cells = `64 x 64 m`).
pub const COURTYARD_W: u32 = 32;
pub const COURTYARD_H: u32 = 32;
/// Courtyard open-sky lid in cells (`6` cells = `12 m`).
pub const COURTYARD_LID: f32 = 6.0;
/// Interior dimensions in cells (`4 x 6` cells = `8 x 12 m`) and ceiling height (`1.5` cells = `3 m`).
pub const INTERIOR_W: u32 = 4;
pub const INTERIOR_H: u32 = 6;
pub const INTERIOR_CEIL: f32 = 1.5;

/// Physical sun elevation (35°) and azimuth (-65° from +X, South-South-East) for the demo.
/// Chosen so Building 2 (`y = 0`) casts a deep facade shadow across the contact box, Building 1's
/// East brick face (`x = 0`) receives 20° grazing sunlight, and sunlight enters the interior window
/// to cast a patch across the oak floor.
pub const DEMO_SUN_ELEV_DEG: f32 = 35.0;
pub const DEMO_SUN_AZIMUTH_DEG: f32 = -65.0;

/// Which scene set(s) to construct.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DemoSet {
    #[default]
    Budget,
    Density,
    All,
}

impl DemoSet {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "budget" => Some(Self::Budget),
            "density" => Some(Self::Density),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::Density => "density",
            Self::All => "all",
        }
    }

    pub fn includes_density(self) -> bool {
        matches!(self, Self::Density | Self::All)
    }
}

/// Which world a demo pose belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoWorldKind {
    Budget,
    Density,
    L2,
    LeakRoom,
    P8,
}

/// The demo's poses (`docs/ARCHITECTURE.md`, "Realism demo checks"; `P9` is split into
/// `P9ContactBox` and `P9LeakRoom`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DemoPoseId {
    P1ExteriorWide,
    P2InteriorWindowPortal,
    P3BrickGrazing,
    P4CalibrationChrome,
    P5Canopy,
    P6TrackingMotion,
    P7Night,
    P8TenCreatures,
    P9ContactBox,
    P9LeakRoom,
}

impl DemoPoseId {
    pub const ALL: &'static [DemoPoseId] = &[
        Self::P1ExteriorWide,
        Self::P2InteriorWindowPortal,
        Self::P3BrickGrazing,
        Self::P4CalibrationChrome,
        Self::P5Canopy,
        Self::P6TrackingMotion,
        Self::P7Night,
        Self::P8TenCreatures,
        Self::P9ContactBox,
        Self::P9LeakRoom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::P1ExteriorWide => "p1",
            Self::P2InteriorWindowPortal => "p2",
            Self::P3BrickGrazing => "p3",
            Self::P4CalibrationChrome => "p4",
            Self::P5Canopy => "p5",
            Self::P6TrackingMotion => "p6",
            Self::P7Night => "p7",
            Self::P8TenCreatures => "p8",
            Self::P9ContactBox => "p9_contact",
            Self::P9LeakRoom => "p9_leak",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "p1" | "p1_exterior" => Some(Self::P1ExteriorWide),
            "p2" | "p2_interior" => Some(Self::P2InteriorWindowPortal),
            "p3" | "p3_brick" => Some(Self::P3BrickGrazing),
            "p4" | "p4_calibration" => Some(Self::P4CalibrationChrome),
            "p5" | "p5_canopy" => Some(Self::P5Canopy),
            "p6" | "p6_tracking" => Some(Self::P6TrackingMotion),
            "p7" | "p7_night" => Some(Self::P7Night),
            "p8" | "p8_creatures" => Some(Self::P8TenCreatures),
            "p9_contact" | "p9a" | "contact" => Some(Self::P9ContactBox),
            "p9_leak" | "p9b" | "leak" => Some(Self::P9LeakRoom),
            _ => None,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::P1ExteriorWide => "Exterior wide shot (1.7 m eye height across 60 m to the open horizon)",
            Self::P2InteriorWindowPortal => {
                "Interior with sun patch, glass window view, bottle, fixture, and mirrored portal"
            }
            Self::P3BrickGrazing => "30 cm from brick facade at grazing sunlight",
            Self::P4CalibrationChrome => "Calibration board, 24-patch color chart, and chrome sphere reflection",
            Self::P5Canopy => "Under the alpha-card tree canopy looking up through foliage",
            Self::P6TrackingMotion => "120-frame tracking shot of the walking creature and moving cart",
            Self::P7Night => "Night scene (sun below horizon, local lights only)",
            Self::P8TenCreatures => "Ten skinned quadruped creatures walking simultaneously",
            Self::P9ContactBox => "0.15-cell contact box on the courtyard floor in facade shade",
            Self::P9LeakRoom => "Single-cell mesh-wall leak room (dark side vs lit side)",
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, Self::P6TrackingMotion | Self::P8TenCreatures)
    }

    pub fn default_warmup_frames(self) -> u32 {
        DEFAULT_WARMUP_FRAMES
    }
}

/// Recorded import outcome for a single kit `.glb` mesh.
#[derive(Clone, Debug)]
pub struct MeshImportSummary {
    pub name: String,
    pub chunks: usize,
    pub triangles: u64,
    pub report: ImportReport,
}

/// Generated kit assets, imported registry, import reports, and parsed layouts.
pub struct DemoKit {
    pub profile: KitProfile,
    pub include_variants: bool,
    pub manifest: KitManifest,
    pub registry: AssetRegistry,
    pub import_reports: Vec<MeshImportSummary>,
    pub budget_layout: KitLayout,
    pub density_layout: KitLayout,
    pub variant_slots: Vec<u8>,
}

impl DemoKit {
    /// Generate the realism kit in memory and import every `.glb` and surface set into an
    /// `AssetRegistry::empty()` (zero stock content).
    pub fn build(profile: KitProfile, include_variants: bool) -> Result<Self, String> {
        let mut groups = vec![
            KitGroup::Calibration,
            KitGroup::Rock,
            KitGroup::Surfaces,
            KitGroup::Trees,
            KitGroup::Cover,
            KitGroup::Scale,
            KitGroup::Creature,
        ];
        if include_variants {
            groups.push(KitGroup::Variants);
        }
        let opts = KitOptions { seed: DEMO_KIT_SEED, profile, groups };
        let mut sink = MemorySink::default();
        let manifest = generate_into(&opts, &mut sink)?;

        let mut registry = AssetRegistry::empty();
        // Configure generous capacities within device/hard array caps for full-profile assets.
        if profile == KitProfile::Full {
            registry.set_huge_texture_capacity(72);
            registry.set_large_texture_capacity(256);
            registry.set_mesh_pool_budget(if include_variants { 4_000_000 } else { 2_500_000 });
        } else {
            registry.set_mesh_pool_budget(1_000_000);
        }

        // 1. Register base PBR surface sets into game material ids 128..134 (R46).
        let register_surface = |reg: &mut AssetRegistry,
                                slot: u8,
                                name: &str,
                                scale_cells: f32,
                                macro_strength: f32|
         -> Result<(), String> {
            let entry = manifest.surface(name).ok_or_else(|| format!("realism kit missing surface '{name}'"))?;
            let ov = load_surface_override(&sink, entry, scale_cells, macro_strength)?;
            reg.set_material_override(slot, ov)
        };

        register_surface(&mut registry, MAT_GRAVEL, "kit_gravel_soil", 4.0, 0.40)?;
        register_surface(&mut registry, MAT_BRICK_A, "kit_brick", 0.32, 0.12)?;
        register_surface(&mut registry, MAT_BRICK_B, "kit_brick", 0.32, 0.18)?;
        register_surface(&mut registry, MAT_OAK, "kit_oak_planks", 0.50, 0.08)?;
        register_surface(&mut registry, MAT_PATH, "kit_concrete", 2.0, 0.28)?;
        register_surface(&mut registry, MAT_INTERIOR_WALL, "kit_concrete", 2.0, 0.06)?;
        register_surface(&mut registry, MAT_INTERIOR_CEIL, "kit_concrete", 2.0, 0.04)?;

        // Optional 32 material variants (140..172) for the density set.
        let mut variant_slots = Vec::new();
        if include_variants {
            let mut next_slot = MAT_VARIANT_BASE;
            for entry in &manifest.surfaces {
                if entry.variant_of.is_some() {
                    let scale = (entry.tile_m as f32 / CELL_METERS).clamp(0.1, 64.0);
                    let ov = load_surface_override(&sink, entry, scale, 0.10)?;
                    registry.set_material_override(next_slot, ov)?;
                    variant_slots.push(next_slot);
                    next_slot = next_slot.saturating_add(1);
                }
            }
        }

        // 2. Import every kit `.glb` mesh via `load_gltf_bytes_split_with_report`, recording all
        //    `ImportReport`s (zero `dropped`, and R16 auto-split for `kit_rock_large`).
        let mut import_reports = Vec::with_capacity(manifest.meshes.len());
        for entry in &manifest.meshes {
            let bytes = sink
                .files
                .get(&entry.file)
                .ok_or_else(|| format!("kit file '{}' missing from MemorySink", entry.file))?;
            let mut imp_opts =
                if entry.import.real_scale { MeshImportOptions::real_scale() } else { MeshImportOptions::scale(1.0) };
            if entry.import.keep_origin {
                imp_opts.origin = MeshOrigin::Authored;
            }
            imp_opts.texture_size = match entry.import.texture_size {
                s if s > 1024 => TextureSize::S2048,
                s if s > 256 => TextureSize::S1024,
                _ => TextureSize::S256,
            };

            let (mut chunks, report) = load_gltf_bytes_split_with_report(&entry.name, bytes, &imp_opts)?;

            // Convert `kit_emissive_fixture`'s glTF cd/m² `emissive_strength` into the engine's
            // internal pre-`STYL_TO_NITS` scale so physical mode emits ~2,000 cd/m² as authored.
            if entry.name == "kit_emissive_fixture" {
                for chunk in &mut chunks {
                    for m in &mut chunk.materials {
                        if m.name == "fixture_diffuser" {
                            m.emissive = [
                                m.emissive[0] / STYL_TO_NITS,
                                m.emissive[1] / STYL_TO_NITS,
                                m.emissive[2] / STYL_TO_NITS,
                            ];
                            m.sampled_emitter = true;
                        }
                    }
                }
            }

            let chunk_count = chunks.len();
            registry.add_mesh_group(&entry.name, chunks, false)?;
            import_reports.push(MeshImportSummary {
                name: entry.name.clone(),
                chunks: chunk_count,
                triangles: entry.triangles,
                report,
            });
        }

        // 3. Add code-built procedural rigid cart & matte calibration pedestal (zero stock assets).
        registry.add_mesh(build_rigid_cart_mesh(), false)?;
        registry.add_mesh(build_pedestal_mesh(), false)?;

        // 4. Parse the budget and density placement layouts.
        let budget_toml =
            std::str::from_utf8(sink.files.get("layouts/kit_budget.toml").ok_or("missing layouts/kit_budget.toml")?)
                .map_err(|e| format!("invalid UTF-8 in kit_budget.toml: {e}"))?;
        let budget_layout = KitLayout::from_toml_str(budget_toml)?;

        let density_toml =
            std::str::from_utf8(sink.files.get("layouts/kit_density.toml").ok_or("missing layouts/kit_density.toml")?)
                .map_err(|e| format!("invalid UTF-8 in kit_density.toml: {e}"))?;
        let density_layout = KitLayout::from_toml_str(density_toml)?;

        Ok(Self {
            profile,
            include_variants,
            manifest,
            registry,
            import_reports,
            budget_layout,
            density_layout,
            variant_slots,
        })
    }

    /// Count of `dropped` entries across every imported kit mesh.
    pub fn total_dropped_entries(&self) -> usize {
        self.import_reports.iter().map(|r| r.report.dropped.len()).sum()
    }

    /// Look up the recorded import summary for a mesh by name.
    pub fn import_summary(&self, name: &str) -> Option<&MeshImportSummary> {
        self.import_reports.iter().find(|r| r.name == name)
    }
}

/// Owned mesh placement that converts cleanly to [`MeshPlacement`].
#[derive(Clone, Debug)]
pub struct OwnedPlacement {
    pub mesh_id: String,
    pub pose: Pose,
    pub z_offset: f32,
    pub scale: f32,
    pub anim_time: f32,
    pub casts_shadow: bool,
    pub absolute_z: bool,
    pub motion_key: u64,
    pub clip_index: usize,
}

impl OwnedPlacement {
    pub fn static_at(mesh_id: impl Into<String>, pose: Pose) -> Self {
        Self {
            mesh_id: mesh_id.into(),
            pose,
            z_offset: 0.0,
            scale: 1.0,
            anim_time: 0.0,
            casts_shadow: true,
            absolute_z: false,
            motion_key: 0,
            clip_index: 0,
        }
    }

    pub fn as_mesh_placement(&self) -> MeshPlacement<'_> {
        MeshPlacement {
            mesh_id: self.mesh_id.as_str(),
            pose: self.pose,
            z_offset: self.z_offset,
            scale: self.scale,
            anim_time: self.anim_time,
            casts_shadow: self.casts_shadow,
            absolute_z: self.absolute_z,
            motion_key: self.motion_key,
            ..MeshPlacement::default()
        }
    }
}

/// A built demo world with packed cells, light profiles, lights, and static mesh placements.
pub struct DemoWorld {
    pub name: String,
    pub world: World,
    pub cells: Vec<GpuCell>,
    pub light_profiles: Vec<LightProfile>,
    pub static_placements: Vec<OwnedPlacement>,
    pub dynamic_lights: Vec<DynamicLightInput>,
    pub night_lights: Vec<DynamicLightInput>,
    pub light_color: [f32; 3],
    pub courtyard_patch: Option<Patch>,
    pub interior_patch: Option<Patch>,
    pub side_room_patch: Option<Patch>,
    /// Position `(cell, x, y)` of the hero canopy tree used to anchor pose P5.
    pub canopy_tree_anchor: Option<(u32, f32, f32)>,
}

impl DemoWorld {
    /// Build a [`MeshGpuFrame`] combining static world placements and per-frame dynamic placements.
    pub fn build_frame(&self, registry: &AssetRegistry, dynamic_placements: &[OwnedPlacement]) -> MeshGpuFrame {
        let total = self.static_placements.len() + dynamic_placements.len();
        let mut placements: Vec<MeshPlacement<'_>> = Vec::with_capacity(total);
        let mut clips: Vec<usize> = Vec::with_capacity(total);
        for p in &self.static_placements {
            placements.push(p.as_mesh_placement());
            clips.push(p.clip_index);
        }
        for p in dynamic_placements {
            placements.push(p.as_mesh_placement());
            clips.push(p.clip_index);
        }
        registry.build_gpu_frame_with_clips(&self.world, &placements, &clips)
    }
}

/// Geometry of the P4 calibration board and chrome sphere in the interior patch's Cartesian frame
/// (origin at south-west corner of `interior.at(0, 0)`, units in cells), used by Check 9 to sample
/// the board and its exact reflection on the chrome sphere.
#[derive(Clone, Copy, Debug)]
pub struct P4BoardSphereGeom {
    pub board_x: f32,
    pub chart_y_range: [f32; 2],
    pub chart_z_range: [f32; 2],
    pub sphere_centre: [f32; 3],
    pub sphere_radius: f32,
}

/// Complete specification of one pose ready for headless GPU rendering or R74 comparison.
#[derive(Clone, Debug)]
pub struct DemoPoseSpec {
    pub id: DemoPoseId,
    pub world_kind: DemoWorldKind,
    pub camera: Camera,
    pub sky: SkySettings,
    pub fog_density: f32,
    pub dynamic_lights: Vec<DynamicLightInput>,
    pub warmup_frames: u32,
    /// Suggested normalised crop `[x0, y0, w, h]` in `[0, 1]` for R74 reference comparisons.
    pub ref_crop_norm: Option<[f32; 4]>,
}

/// Full realism demo suite holding the kit registry and every scene/test world of the realism demo.
pub struct DemoSuite {
    pub kit: DemoKit,
    pub budget: DemoWorld,
    pub density: Option<DemoWorld>,
    pub l2: DemoWorld,
    pub leak_room: DemoWorld,
    pub p8: DemoWorld,
}

impl DemoSuite {
    /// Construct the kit and all requested demo worlds.
    pub fn build(set: DemoSet, profile: KitProfile) -> Result<Self, String> {
        let include_variants = set.includes_density();
        let kit = DemoKit::build(profile, include_variants)?;
        let budget = build_courtyard_world(&kit, false, profile)?;
        let density = if include_variants { Some(build_courtyard_world(&kit, true, profile)?) } else { None };
        let l2 = build_l2_world(&kit)?;
        let leak_room = build_leak_room()?;
        let p8 = build_p8_world()?;
        Ok(Self { kit, budget, density, l2, leak_room, p8 })
    }

    /// Borrow the [`DemoWorld`] corresponding to `kind`.
    pub fn world_for(&self, kind: DemoWorldKind) -> &DemoWorld {
        match kind {
            DemoWorldKind::Budget => &self.budget,
            DemoWorldKind::Density => self.density.as_ref().unwrap_or(&self.budget),
            DemoWorldKind::L2 => &self.l2,
            DemoWorldKind::LeakRoom => &self.leak_room,
            DemoWorldKind::P8 => &self.p8,
        }
    }

    /// Return the static specification of `pose` for `set`.
    pub fn pose_spec(&self, pose: DemoPoseId, set: DemoSet) -> DemoPoseSpec {
        let main_kind = if set == DemoSet::Density && self.density.is_some() {
            DemoWorldKind::Density
        } else {
            DemoWorldKind::Budget
        };
        let main = self.world_for(main_kind);
        let courtyard = main.courtyard_patch.expect("main world has courtyard");
        let interior = main.interior_patch.expect("main world has interior");

        match pose {
            DemoPoseId::P1ExteriorWide => {
                let c = courtyard.at(1, 16);
                let fz = main.world.cells[c as usize].floor.at(0.5, 0.5);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: c,
                        pos: [0.5, 0.5, fz + 0.85], // 1.7 m eye height
                        yaw: -0.08,
                        pitch: -0.04,
                        fov_y: 60.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_day_sky(),
                    fog_density: 0.115,
                    dynamic_lights: main.dynamic_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.35, 0.35, 0.25, 0.25]),
                }
            }
            DemoPoseId::P2InteriorWindowPortal => DemoPoseSpec {
                id: pose,
                world_kind: main_kind,
                camera: Camera {
                    cell: interior.at(0, 2),
                    pos: [0.35, 0.85, 0.80],
                    yaw: 0.24,
                    pitch: -0.06,
                    fov_y: 65.0_f32.to_radians(),
                    ..Camera::default()
                },
                sky: demo_day_sky(),
                fog_density: 0.0,
                dynamic_lights: main.dynamic_lights.clone(),
                warmup_frames: DEFAULT_WARMUP_FRAMES,
                ref_crop_norm: Some([0.38, 0.30, 0.30, 0.35]),
            },
            DemoPoseId::P3BrickGrazing => {
                let c = courtyard.at(0, 13);
                let fz = main.world.cells[c as usize].floor.at(0.15, 0.50);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: c,
                        pos: [0.15, 0.50, fz + 0.85], // 30 cm from East-facing brick wall at x = 0
                        yaw: PI - 0.38,
                        pitch: 0.0,
                        fov_y: 55.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_day_sky(),
                    fog_density: 0.0,
                    dynamic_lights: main.dynamic_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.25, 0.25, 0.50, 0.50]),
                }
            }
            DemoPoseId::P4CalibrationChrome => DemoPoseSpec {
                id: pose,
                world_kind: main_kind,
                camera: Camera {
                    cell: interior.at(2, 1),
                    pos: [0.42, 0.52, 0.44],
                    yaw: PI - 0.05,
                    pitch: -0.05,
                    fov_y: 56.0_f32.to_radians(),
                    ..Camera::default()
                },
                sky: demo_day_sky(),
                fog_density: 0.0,
                dynamic_lights: main.dynamic_lights.clone(),
                warmup_frames: DEFAULT_WARMUP_FRAMES,
                ref_crop_norm: Some([0.25, 0.25, 0.50, 0.50]),
            },
            DemoPoseId::P5Canopy => {
                let (tc, tx, ty) = main.canopy_tree_anchor.unwrap_or((courtyard.at(14, 22), 0.5, 0.5));
                let (cx, cy) = courtyard.xy(tc);
                let cam_x = cx.saturating_sub(1).max(2);
                let cam_y = cy.saturating_sub(1).max(2);
                let cam_cell = courtyard.at(cam_x, cam_y);
                let fz = main.world.cells[cam_cell as usize].floor.at(0.5, 0.5);
                let dx = (cx as f32 + tx) - (cam_x as f32 + 0.5);
                let dy = (cy as f32 + ty) - (cam_y as f32 + 0.5);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: cam_cell,
                        pos: [0.5, 0.5, fz + 0.85],
                        yaw: dy.atan2(dx),
                        pitch: 0.34,
                        fov_y: 62.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_day_sky(),
                    fog_density: 0.0,
                    dynamic_lights: main.dynamic_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.30, 0.20, 0.40, 0.40]),
                }
            }
            DemoPoseId::P6TrackingMotion => DemoPoseSpec {
                id: pose,
                world_kind: main_kind,
                camera: self.camera_for_pose(pose, set, 0),
                sky: demo_day_sky(),
                fog_density: 0.006,
                dynamic_lights: main.dynamic_lights.clone(),
                warmup_frames: 16,
                ref_crop_norm: None,
            },
            DemoPoseId::P7Night => {
                let c = courtyard.at(4, 15);
                let fz = main.world.cells[c as usize].floor.at(0.5, 0.5);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: c,
                        pos: [0.5, 0.5, fz + 0.85],
                        yaw: PI - 0.12,
                        pitch: -0.05,
                        fov_y: 60.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_night_sky(),
                    fog_density: 0.0,
                    dynamic_lights: main.night_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.30, 0.30, 0.40, 0.40]),
                }
            }
            DemoPoseId::P8TenCreatures => {
                let p8_patch = self.p8.courtyard_patch.expect("P8 patch");
                let c = p8_patch.at(6, 1);
                DemoPoseSpec {
                    id: pose,
                    world_kind: DemoWorldKind::P8,
                    camera: Camera {
                        cell: c,
                        pos: [0.5, 0.5, 1.0],
                        yaw: FRAC_PI_2,
                        pitch: -0.10,
                        fov_y: 60.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_day_sky(),
                    fog_density: 0.004,
                    dynamic_lights: Vec::new(),
                    warmup_frames: 16,
                    ref_crop_norm: None,
                }
            }
            DemoPoseId::P9ContactBox => {
                // Contact box sits at courtyard (7, 2) centre `(0.5, 0.5)` in Building 2's shade.
                let c = courtyard.at(7, 3);
                let fz = main.world.cells[c as usize].floor.at(0.5, 0.10);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: c,
                        pos: [0.5, 0.10, fz + 0.55],
                        yaw: -FRAC_PI_2,
                        pitch: -0.78,
                        fov_y: 48.0_f32.to_radians(),
                        ..Camera::default()
                    },
                    sky: demo_day_sky(),
                    fog_density: 0.0,
                    dynamic_lights: main.dynamic_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.20, 0.20, 0.60, 0.60]),
                }
            }
            DemoPoseId::P9LeakRoom => DemoPoseSpec {
                id: pose,
                world_kind: DemoWorldKind::LeakRoom,
                // Dark side (`x = 0.78`) looking slightly downward across the dark half of the cell.
                camera: Camera {
                    cell: 0,
                    pos: [0.78, 0.20, 0.75],
                    yaw: FRAC_PI_2,
                    pitch: -0.45,
                    fov_y: 55.0_f32.to_radians(),
                    ..Camera::default()
                },
                sky: SkySettings { enabled: false, ..SkySettings::default() },
                fog_density: 0.0,
                dynamic_lights: self.leak_room.dynamic_lights.clone(),
                warmup_frames: DEFAULT_WARMUP_FRAMES,
                ref_crop_norm: Some([0.20, 0.20, 0.60, 0.60]),
            },
        }
    }

    /// Camera for `pose` at frame `frame_idx` (tracks moving entities in `P6`, static otherwise).
    pub fn camera_for_pose(&self, pose: DemoPoseId, set: DemoSet, frame_idx: u32) -> Camera {
        if pose != DemoPoseId::P6TrackingMotion {
            return self.pose_spec(pose, set).camera;
        }
        let main_kind = if set == DemoSet::Density && self.density.is_some() {
            DemoWorldKind::Density
        } else {
            DemoWorldKind::Budget
        };
        let main = self.world_for(main_kind);
        let courtyard = main.courtyard_patch.expect("courtyard");
        let t = (frame_idx as f32) / 60.0;
        // Smooth tracking pan from x = 11.2 to x = 14.8 over 120 frames along y = 12.6.
        let wx = 11.2 + 3.6 * ((t * 0.5).clamp(0.0, 1.0));
        let wy = 12.6_f32;
        let cx = (wx.floor() as u32).min(COURTYARD_W - 1);
        let cy = (wy.floor() as u32).min(COURTYARD_H - 1);
        let lx = wx - cx as f32;
        let ly = wy - cy as f32;
        let cell = courtyard.at(cx, cy);
        let fz = main.world.cells[cell as usize].floor.at(lx, ly);
        Camera {
            cell,
            pos: [lx, ly, fz + 0.90],
            yaw: FRAC_PI_2,
            pitch: -0.10,
            fov_y: 58.0_f32.to_radians(),
            ..Camera::default()
        }
    }

    /// Dynamic per-frame mesh placements (creature & cart in the courtyard; 10 creatures in P8).
    /// Setting `object_motion = false` zeroes `motion_key` so Check 10 can compare with vs without
    /// per-object motion vectors.
    pub fn dynamic_placements_for_pose(
        &self,
        pose: DemoPoseId,
        set: DemoSet,
        frame_idx: u32,
        object_motion: bool,
    ) -> Vec<OwnedPlacement> {
        let t = (frame_idx as f32) / 60.0;
        match pose {
            DemoPoseId::P8TenCreatures => {
                let p8_patch = self.p8.courtyard_patch.expect("P8 patch");
                let variants = if self.kit.profile == KitProfile::Full { 10u32 } else { 2u32 };
                let mut out = Vec::with_capacity(10);
                for i in 0..10u32 {
                    let row = i / 5;
                    let col = i % 5;
                    let base_x = 2.5 + col as f32 * 1.75;
                    let phase = t * 0.65 + i as f32 * 0.37;
                    let wx = (base_x + 0.55 * phase.sin()).clamp(1.2, 10.8);
                    let wy = (4.0 + row as f32 * 2.5 + 0.85 * phase.cos()).clamp(2.2, 10.8);
                    let vx = 0.55 * 0.65 * phase.cos();
                    let vy = -0.85 * 0.65 * phase.sin();
                    let yaw = vy.atan2(vx);
                    let cx = (wx.floor() as u32).min(p8_patch.w - 1);
                    let cy = (wy.floor() as u32).min(p8_patch.h - 1);
                    let cell = p8_patch.at(cx, cy);
                    out.push(OwnedPlacement {
                        mesh_id: format!("kit_creature_{:02}", i % variants),
                        pose: Pose::new(cell, wx - cx as f32, wy - cy as f32, yaw),
                        z_offset: 0.0,
                        scale: 1.0,
                        anim_time: t + i as f32 * 0.21,
                        casts_shadow: true,
                        absolute_z: false,
                        motion_key: if object_motion { MOTION_KEY_P8_BASE + u64::from(i) } else { 0 },
                        clip_index: 0,
                    });
                }
                out
            }
            DemoPoseId::P9LeakRoom => Vec::new(),
            _ => {
                let main_kind = if set == DemoSet::Density && self.density.is_some() {
                    DemoWorldKind::Density
                } else {
                    DemoWorldKind::Budget
                };
                let main = self.world_for(main_kind);
                let courtyard = main.courtyard_patch.expect("courtyard");

                // 1. Skinned creature walking an elliptical loop in the motion corridor.
                let theta = t * 0.85;
                let cr_wx = 13.0 + 2.4 * theta.cos();
                let cr_wy = 16.4 + 1.1 * theta.sin();
                let cr_vx = -2.4 * 0.85 * theta.sin();
                let cr_vy = 1.1 * 0.85 * theta.cos();
                let cr_yaw = cr_vy.atan2(cr_vx);
                let cr_cx = (cr_wx.floor() as u32).min(COURTYARD_W - 1);
                let cr_cy = (cr_wy.floor() as u32).min(COURTYARD_H - 1);

                // 2. Rigid cart crossing the yard smoothly along y = 15.1.
                let cart_frac = (t * 0.35) % 1.0;
                let cart_wx = 9.5 + 7.0 * cart_frac;
                let cart_wy = 15.1_f32;
                let cart_cx = (cart_wx.floor() as u32).min(COURTYARD_W - 1);
                let cart_cy = (cart_wy.floor() as u32).min(COURTYARD_H - 1);

                vec![
                    OwnedPlacement {
                        mesh_id: "kit_creature_00".to_string(),
                        pose: Pose::new(courtyard.at(cr_cx, cr_cy), cr_wx - cr_cx as f32, cr_wy - cr_cy as f32, cr_yaw),
                        z_offset: 0.0,
                        scale: 1.0,
                        anim_time: t,
                        casts_shadow: true,
                        absolute_z: false,
                        motion_key: if object_motion { MOTION_KEY_CREATURE } else { 0 },
                        clip_index: 0,
                    },
                    OwnedPlacement {
                        mesh_id: DEMO_CART_MESH_ID.to_string(),
                        pose: Pose::new(
                            courtyard.at(cart_cx, cart_cy),
                            cart_wx - cart_cx as f32,
                            cart_wy - cart_cy as f32,
                            0.0,
                        ),
                        z_offset: 0.0,
                        scale: 1.0,
                        anim_time: 0.0,
                        casts_shadow: true,
                        absolute_z: false,
                        motion_key: if object_motion { MOTION_KEY_CART } else { 0 },
                        clip_index: 0,
                    },
                ]
            }
        }
    }

    /// Analytic geometry of the P4 calibration board & chrome sphere in interior patch space.
    pub fn p4_board_and_sphere_geometry(&self) -> P4BoardSphereGeom {
        // Board is in interior (1, 1) at (0.20, 0.50, 0.0) facing +X; chart sits at x = +0.0105 cells,
        // local y in [+0.125, +0.425] cells (`[0.25, 0.85] m / 2`), z in [0.275, 0.475] cells.
        // Chrome sphere is in interior (1, 1) at (0.72, 0.18, 0.25), radius = 0.125 cells (`0.25 m`).
        P4BoardSphereGeom {
            board_x: 1.2105,
            chart_y_range: [1.50 + 0.125, 1.50 + 0.425],
            chart_z_range: [0.275, 0.475],
            sphere_centre: [1.72, 1.18, 0.375],
            sphere_radius: 0.125,
        }
    }

    /// Exercise the HDRI environment path by writing an `.hdr` generated from the
    /// R22 physical sky model to `path` and reloading it via [`load_environment_hdr`].
    pub fn sky_hdr_roundtrip(path: &Path) -> Result<(EnvironmentMap, EnvironmentMap), String> {
        let sky = demo_day_sky();
        let written = physical_sky_map(&sky, 512, true);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
        write_environment_hdr(path, &written)?;
        let reloaded = load_environment_hdr(path)?;
        Ok((written, reloaded))
    }
}

/// Physical day sky at 35° elevation, -65° azimuth, with matching height fog for horizon blending.
pub fn demo_day_sky() -> SkySettings {
    let elev = DEMO_SUN_ELEV_DEG.to_radians();
    let az = DEMO_SUN_AZIMUTH_DEG.to_radians();
    let sun_dir = [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()];
    SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir,
        sun_illuminance_lux: 100_000.0,
        height_fog: HeightFog {
            falloff: 0.16,
            base_height: 0.0,
            phase_g: 0.0,
            max_opacity: 1.0,
            ..HeightFog::default()
        },
        ..SkySettings::default()
    }
}

/// Physical night sky (sun well below the horizon, local lights only).
pub fn demo_night_sky() -> SkySettings {
    let az = DEMO_SUN_AZIMUTH_DEG.to_radians();
    let elev = (-20.0_f32).to_radians();
    let sun_dir = [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()];
    SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir,
        sun_illuminance_lux: 100_000.0,
        height_fog: HeightFog::default(),
        ..SkySettings::default()
    }
}

/// Decode a PNG image stored in `MemorySink` into an [`AtlasImage`] (`RGBA8`).
fn decode_png_rgba8(bytes: &[u8], label: &str) -> Result<AtlasImage, String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("PNG header error for '{label}': {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("PNG decode error for '{label}': {e}"))?;
    let raw = &buf[..info.buffer_size()];
    let n_px = (info.width as usize) * (info.height as usize);
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(n_px * 4);
            for c in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(n_px * 4);
            for c in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(n_px * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        other => return Err(format!("unsupported PNG color type {other:?} for '{label}'")),
    };
    Ok(AtlasImage { width: info.width, height: info.height, rgba })
}

fn load_surface_override(
    sink: &MemorySink,
    entry: &KitSurfaceEntry,
    scale_cells: f32,
    macro_strength: f32,
) -> Result<MaterialOverride, String> {
    let get = |path: &str| -> Result<&[u8], String> {
        sink.files.get(path).map(Vec::as_slice).ok_or_else(|| format!("surface '{}' missing file '{path}'", entry.name))
    };
    let albedo = decode_png_rgba8(get(&entry.albedo)?, &entry.albedo)?;
    let normal = decode_png_rgba8(get(&entry.normal)?, &entry.normal)?;
    let orm = decode_png_rgba8(get(&entry.orm)?, &entry.orm)?;
    let mut ov = MaterialOverride::new(albedo);
    ov.normal = Some(normal);
    ov.orm = Some(orm);
    ov.scale = scale_cells;
    ov.normal_convention = if entry.normal_convention.eq_ignore_ascii_case("directx") {
        NormalConvention::DirectX
    } else {
        NormalConvention::OpenGl
    };
    ov.image_upright = entry.upright;
    ov.world_uv = true;
    ov.macro_strength = macro_strength;
    Ok(ov)
}

/// Build the budget or density courtyard + interior + side-room world.
fn build_courtyard_world(kit: &DemoKit, density: bool, profile: KitProfile) -> Result<DemoWorld, String> {
    let mut b = WorldBuilder::new();
    let courtyard =
        b.euclidean_room(COURTYARD_W, COURTYARD_H, 0.0, COURTYARD_LID, MAT_GRAVEL, MAT_BRICK_A, MAT_GRAVEL, true, 0);
    b.set_uv_origin(&courtyard, UvOrigin { x: 0, y: 0, turn: 0, mirror: false })?;
    b.open_boundary(&courtyard);

    // Building 1 (West side, y = 12..18): solid 6-cell-tall East brick facade (game mat MAT_BRICK_A).
    for y in 12..18u32 {
        let cid = courtyard.at(0, y);
        b.cell_mut(cid).wall_mat = MAT_BRICK_A;
        b.cell_mut(cid).flags &= !(flag::OPEN_BOUNDARY_EDGE0 << 2);
    }

    // Building 2 (South side, x = 4..12): solid 6-cell-tall North brick facade (game mat MAT_BRICK_B).
    for x in 4..12u32 {
        let cid = courtyard.at(x, 0);
        b.cell_mut(cid).wall_mat = MAT_BRICK_B;
        b.cell_mut(cid).flags &= !(flag::OPEN_BOUNDARY_EDGE0 << 3);
    }

    // Gentle sloped courtyard floor heights (R73), flat in building/contact aprons and along the
    // far open horizon boundary so Check 6 has no horizon step and doorway/window sills stay flush.
    let mut heights = vec![0.0f32; ((COURTYARD_W + 1) * (COURTYARD_H + 1)) as usize];
    for j in 0..=COURTYARD_H {
        for i in 0..=COURTYARD_W {
            let fi = i as f32;
            let fj = j as f32;
            // Smooth envelope fading to 0 near x <= 3, y <= 5, and outer boundary i >= 28 or j >= 28.
            let smooth = |v: f32, a: f32, b_end: f32| -> f32 {
                let t = ((v - a) / (b_end - a)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let env_w = smooth(fi, 3.0, 7.0);
            let env_e = smooth(COURTYARD_W as f32 - fi, 3.0, 7.0);
            let env_s = smooth(fj, 5.0, 9.0);
            let env_n = smooth(COURTYARD_H as f32 - fj, 3.0, 7.0);
            let env = env_w * env_e * env_s * env_n;
            let wave = 0.14 * (fi * 0.42).sin() * (fj * 0.37).cos() + 0.10 * ((fi + fj) * 0.28).sin();
            heights[(j * (COURTYARD_W + 1) + i) as usize] = env * (0.14 + wave);
        }
    }
    b.set_floor_heights(&courtyard, &heights)?;

    // Painted path (`paint_floor_band`, MAT_PATH = kit_concrete) leading to the interior doorway.
    b.paint_floor_band(&courtyard, &[[0.5, 16.5], [10.0, 16.5], [18.0, 16.0], [27.0, 15.0]], 0.80, MAT_PATH);

    // Density set: showcase all 32 material variants (140..172) across a courtyard strip so all
    // variants are resident and rendered in the scene.
    if density && !kit.variant_slots.is_empty() {
        for (idx, &slot) in kit.variant_slots.iter().enumerate() {
            let x = 14 + (idx as u32 % 16);
            let y = 2 + (idx as u32 / 16) * 2;
            if x < COURTYARD_W && y < COURTYARD_H {
                b.cell_mut(courtyard.at(x, y)).floor_mat = slot;
            }
        }
    }

    // 4x6 interior beside the courtyard (ceiling at 1.5 cells; soffit above up to 6.0 cells).
    let interior = b.euclidean_room(
        INTERIOR_W,
        INTERIOR_H,
        0.0,
        INTERIOR_CEIL,
        MAT_OAK,
        MAT_INTERIOR_WALL,
        MAT_INTERIOR_CEIL,
        false,
        0,
    );
    b.set_uv_origin(&interior, UvOrigin { x: 0, y: 0, turn: 0, mirror: false })?;
    // Warm architectural ceiling luminaires alongside the kit emissive fixture & spotlight so the
    // 4x6 interior hits ~300 lux (`EV100 ~ 5.5..6.5`) cleanly for Check 5 auto-exposure & Check 3.
    for &(ix, iy) in &[(1, 2), (1, 4), (2, 4)] {
        b.cell_mut(interior.at(ix, iy)).light = Light::On;
        b.cell_mut(interior.at(ix, iy)).light_profile = 1;
    }
    // Window at courtyard (0, 14) <-> interior (3, 2); doorway at courtyard (0, 16) <-> interior (3, 4).
    b.link(courtyard.at(0, 14), 2, interior.at(3, 2), 0, EdgeKind::Window);
    b.link(courtyard.at(0, 16), 2, interior.at(3, 4), 0, EdgeKind::Door);

    // Side room (3x3) joined through a rotated + mirrored portal doorway visible in P2.
    let side_room = b.euclidean_room(3, 3, 0.0, INTERIOR_CEIL, MAT_OAK, MAT_BRICK_A, MAT_INTERIOR_CEIL, false, 0);
    b.cell_mut(side_room.at(1, 1)).light = Light::On;
    b.cell_mut(side_room.at(1, 1)).light_profile = 1;
    // Rotate 90° (North edge 1 <-> West edge 2) and mirror (`flip = true`).
    b.link_ex(interior.at(2, 5), 1, side_room.at(0, 1), 2, EdgeKind::Door, true, 0.0);
    b.match_uv_origin(interior.at(2, 5), 1, &side_room)?;

    let day_sky = demo_day_sky();
    let world = b.finish(LevelMeta {
        name: if density { "realism_demo_density".into() } else { "realism_demo_budget".into() },
        geometry_mode: GeometryMode::Hybrid,
        sky: day_sky,
        ..LevelMeta::default()
    });
    let lb = bake(&world, &BakeConfig::default());
    let cells = pack_cells(&world, &lb);

    let light_profiles = vec![
        LightProfile::default(),
        LightProfile { color: [1.0, 0.92, 0.80], lumens: 8_000.0, size: [0.52, 0.32], spot_cos: 0.0, two_sided: false },
    ];

    // Static placements: interior props + contact box + kit layout (rocks, trees, cover).
    let mut static_placements = vec![
        // Thin glass pane sealing the window opening at interior (3, 2) East edge.
        OwnedPlacement {
            mesh_id: "kit_glass_pane".to_string(),
            pose: Pose::new(interior.at(3, 2), 0.975, 0.50, 0.0),
            z_offset: 0.425,
            scale: 1.0,
            anim_time: 0.0,
            casts_shadow: true,
            absolute_z: true,
            motion_key: 0,
            clip_index: 0,
        },
        // 2,000 cd/m² emissive ceiling fixture (origin = top centre mounting point).
        OwnedPlacement {
            mesh_id: "kit_emissive_fixture".to_string(),
            pose: Pose::new(interior.at(2, 3), 0.50, 0.50, 0.0),
            z_offset: INTERIOR_CEIL - 0.005,
            scale: 1.0,
            anim_time: 0.0,
            casts_shadow: true,
            absolute_z: true,
            motion_key: 0,
            clip_index: 0,
        },
        // Solid glass bottle sitting in the sunlit interior zone (visible in P2).
        OwnedPlacement::static_at("kit_glass_bottle", Pose::new(interior.at(2, 2), 0.72, 0.42, 0.0)),
        // Calibration board & color chart in interior (1, 1) facing +X (visible in P4).
        OwnedPlacement::static_at("kit_calibration_board", Pose::new(interior.at(1, 1), 0.20, 0.50, 0.0)),
        // Matte neutral pedestal supporting the chrome sphere in P4 (z = 0..0.25).
        OwnedPlacement::static_at(DEMO_PEDESTAL_MESH_ID, Pose::new(interior.at(1, 1), 0.72, 0.18, 0.0)),
        // Mirror chrome sphere resting on the pedestal (centre at (1.72, 1.18, 0.375), reflects board).
        OwnedPlacement {
            mesh_id: "kit_chrome_sphere".to_string(),
            pose: Pose::new(interior.at(1, 1), 0.72, 0.18, 0.0),
            z_offset: 0.25,
            scale: 1.0,
            anim_time: 0.0,
            casts_shadow: true,
            absolute_z: true,
            motion_key: 0,
            clip_index: 0,
        },
        // 0.15-cell contact box on the courtyard floor in Building 2's facade shade (P9).
        OwnedPlacement::static_at("kit_contact_box", Pose::new(courtyard.at(7, 2), 0.50, 0.50, 0.0)),
    ];

    // Filter the kit layout outside clear rects (building aprons, P1 foreground, motion corridor,
    // contact-box shade zone, and density variant showcase band).
    let mut clear_rects_m = vec![
        [0.0, 20.0, 10.0, 40.0],  // Building 1 apron, P1 camera, P3 brick wall, doorway path
        [6.0, 0.0, 26.0, 12.0],   // Building 2 shade apron + contact box clearing
        [16.0, 24.0, 38.0, 38.0], // P6 creature & cart motion corridor
    ];
    if density {
        clear_rects_m.push([26.0, 2.0, 62.0, 10.0]); // Keep variant showcase strip clear of cover
    }
    let raw_layout = if density { &kit.density_layout } else { &kit.budget_layout };
    let filtered = raw_layout.retain_outside(&clear_rects_m);

    // In `KitProfile::Quick` (`--reduced`), keep all rocks and trees while capping ground-cover
    // density so headless CI tests complete quickly; `KitProfile::Full` keeps 100% of the layout.
    let cover_cap = match (profile, density) {
        (KitProfile::Full, _) => usize::MAX,
        (KitProfile::Quick, false) => 400,
        (KitProfile::Quick, true) => 1_200,
    };

    let mut cover_added = 0usize;
    let mut canopy_tree_anchor: Option<(u32, f32, f32)> = None;
    for p in &filtered.placements {
        let is_cover = p.mesh.starts_with("kit_grass_") || p.mesh.starts_with("kit_pebbles_");
        if is_cover {
            if cover_added >= cover_cap {
                continue;
            }
            cover_added += 1;
        }
        if let Some(op) = kit_placement_to_courtyard(p, &courtyard, is_cover) {
            if p.mesh.starts_with("kit_tree_") && canopy_tree_anchor.is_none() {
                canopy_tree_anchor = Some((op.pose.cell, op.pose.x, op.pose.y));
            }
            static_placements.push(op);
        }
    }

    // Ensure at least one hero tree exists for P5 even if dart-throwing shifted around clear rects.
    if canopy_tree_anchor.is_none() {
        let tc = courtyard.at(20, 24);
        static_placements.push(OwnedPlacement::static_at("kit_tree_00", Pose::new(tc, 0.5, 0.5, 0.0)));
        canopy_tree_anchor = Some((tc, 0.5, 0.5));
    }

    // Dynamic lights: shadowed interior spotlight (R34) lighting the calibration board, chrome
    // sphere, and bottle.
    let interior_spot = DynamicLightInput {
        cell: interior.at(2, 1),
        pos: [0.45, 0.55, 1.38],
        radius: 0.0, // intensity-derived reach (R33a)
        color: [1.0, 0.96, 0.90],
        intensity: 1_400.0,
        spot_dir: normalize3([-0.72, -0.06, -0.69]),
        spot_cos: 0.55,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    };
    let dynamic_lights = vec![interior_spot];

    // Night lights (P7): interior spotlight + warm courtyard path area & point lights (local only).
    let night_lights = vec![
        interior_spot,
        DynamicLightInput {
            cell: courtyard.at(1, 16),
            pos: [0.35, 0.50, 1.35],
            radius: 0.0,
            color: [1.0, 0.84, 0.62],
            intensity: 1_200.0,
            spot_dir: [0.0, 0.0, -1.0],
            shape: LightShape::Rect,
            units: LightUnits::Lumens,
            half_size: [0.22, 0.14],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: courtyard.at(5, 15),
            pos: [0.50, 0.50, 1.20],
            radius: 0.0,
            color: [0.95, 0.85, 0.70],
            intensity: 650.0,
            shape: LightShape::Sphere,
            units: LightUnits::Candela,
            half_size: [0.10, 0.0],
            casts_shadow: true,
            ..DynamicLightInput::default()
        },
    ];

    Ok(DemoWorld {
        name: if density { "density".into() } else { "budget".into() },
        world,
        cells,
        light_profiles,
        static_placements,
        dynamic_lights,
        night_lights,
        light_color: [1.0, 1.0, 1.0],
        courtyard_patch: Some(courtyard),
        interior_patch: Some(interior),
        side_room_patch: Some(side_room),
        canopy_tree_anchor,
    })
}

fn kit_placement_to_courtyard(p: &KitPlacement, courtyard: &Patch, is_cover: bool) -> Option<OwnedPlacement> {
    let x_cell = (p.x_m as f32) / CELL_METERS;
    let y_cell = (p.y_m as f32) / CELL_METERS;
    if x_cell < 0.0 || y_cell < 0.0 || x_cell >= courtyard.w as f32 || y_cell >= courtyard.h as f32 {
        return None;
    }
    let cx = (x_cell.floor() as u32).min(courtyard.w - 1);
    let cy = (y_cell.floor() as u32).min(courtyard.h - 1);
    let lx = (x_cell - cx as f32).clamp(0.001, 0.999);
    let ly = (y_cell - cy as f32).clamp(0.001, 0.999);
    Some(OwnedPlacement {
        mesh_id: p.mesh.clone(),
        pose: Pose::new(courtyard.at(cx, cy), lx, ly, (p.yaw_deg as f32).to_radians()),
        z_offset: (p.z_m as f32) / CELL_METERS,
        scale: p.scale as f32,
        anim_time: 0.0,
        // Trees and rocks cast full real card/mesh shadows (zero proxies); tiny pebbles/grass
        // follow the same physical ray path with shadows enabled on budget/density.
        casts_shadow: !is_cover || p.mesh.starts_with("kit_grass_"),
        absolute_z: false,
        motion_key: 0,
        clip_index: 0,
    })
}

/// L2 test world: 15-cell open-sky lid, 10° low sun, mesh instances in frame.
fn build_l2_world(_kit: &DemoKit) -> Result<DemoWorld, String> {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(16, 16, 0.0, 15.0, MAT_GRAVEL, MAT_BRICK_A, MAT_GRAVEL, true, 0);
    b.set_uv_origin(&patch, UvOrigin { x: 0, y: 0, turn: 0, mirror: false })?;
    b.open_boundary(&patch);
    let elev = 10.0_f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "realism_demo_l2".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let static_placements = vec![
        OwnedPlacement::static_at("kit_rock_a", Pose::new(patch.at(9, 8), 0.5, 0.5, 0.3)),
        OwnedPlacement::static_at("kit_tree_00", Pose::new(patch.at(11, 10), 0.5, 0.5, 0.0)),
        OwnedPlacement::static_at("kit_contact_box", Pose::new(patch.at(7, 8), 0.5, 0.5, 0.0)),
    ];
    Ok(DemoWorld {
        name: "l2".into(),
        world,
        cells,
        light_profiles: vec![LightProfile::default()],
        static_placements,
        dynamic_lights: Vec::new(),
        night_lights: Vec::new(),
        light_color: [1.0; 3],
        courtyard_patch: Some(patch),
        interior_patch: None,
        side_room_patch: None,
        canopy_tree_anchor: None,
    })
}

/// Leak room (Check 15): single cell (`floor 0..1.5`) split down `x = 0.5` by
/// `kit_mesh_wall_panel` with a shadowed spot light on the `x < 0.5` side and zero lights on the
/// `x > 0.5` dark side.
pub fn build_leak_room() -> Result<DemoWorld, String> {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, 1.5, MAT_INTERIOR_WALL, MAT_INTERIOR_WALL, MAT_INTERIOR_CEIL, false, 0);
    b.set_uv_origin(&room, UvOrigin { x: 0, y: 0, turn: 0, mirror: false })?;
    let world = b.finish(LevelMeta {
        name: "realism_demo_leak_room".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let static_placements = vec![OwnedPlacement {
        mesh_id: "kit_mesh_wall_panel".to_string(),
        pose: Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        anim_time: 0.0,
        casts_shadow: true,
        absolute_z: true,
        motion_key: 0,
        clip_index: 0,
    }];
    let dynamic_lights = vec![DynamicLightInput {
        cell: room.at(0, 0),
        pos: [0.22, 0.50, 1.32],
        radius: 0.0,
        color: [1.0, 0.98, 0.95],
        intensity: 1_500.0,
        spot_dir: normalize3([0.05, 0.0, -1.0]),
        spot_cos: 0.65,
        shape: LightShape::Point,
        units: LightUnits::Candela,
        casts_shadow: true,
        ..DynamicLightInput::default()
    }];
    Ok(DemoWorld {
        name: "leak_room".into(),
        world,
        cells,
        light_profiles: vec![LightProfile::default()],
        static_placements,
        dynamic_lights,
        night_lights: Vec::new(),
        light_color: [1.0; 3],
        courtyard_patch: Some(room),
        interior_patch: None,
        side_room_patch: None,
        canopy_tree_anchor: None,
    })
}

/// P8 world (Check 14): 12x12 open-sky courtyard for 10 simultaneously walking creatures.
fn build_p8_world() -> Result<DemoWorld, String> {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(12, 12, 0.0, COURTYARD_LID, MAT_GRAVEL, MAT_BRICK_A, MAT_GRAVEL, true, 0);
    b.set_uv_origin(&patch, UvOrigin { x: 0, y: 0, turn: 0, mirror: false })?;
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta {
        name: "realism_demo_p8".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: demo_day_sky(),
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    Ok(DemoWorld {
        name: "p8".into(),
        world,
        cells,
        light_profiles: vec![LightProfile::default()],
        static_placements: Vec::new(),
        dynamic_lights: Vec::new(),
        night_lights: Vec::new(),
        light_color: [1.0; 3],
        courtyard_patch: Some(patch),
        interior_patch: None,
        side_room_patch: None,
        canopy_tree_anchor: None,
    })
}

/// Build the rigid wooden courtyard cart (`1.2 m x 0.7 m x 0.65 m`, origin at bottom centre).
fn build_rigid_cart_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    // Cell units (`1 cell = 2.0 m`): half-length 0.30, half-width 0.175, height 0.325.
    let wood = [0.46, 0.31, 0.18, 1.0];
    let rim = [0.22, 0.19, 0.16, 1.0];
    // Bed & sideboards.
    pb.add_box([-0.30, -0.175, 0.12], [0.30, 0.175, 0.16], wood, 0.78, 0.0);
    pb.add_box([-0.30, -0.175, 0.16], [0.30, -0.155, 0.32], wood, 0.78, 0.0);
    pb.add_box([-0.30, 0.155, 0.16], [0.30, 0.175, 0.32], wood, 0.78, 0.0);
    pb.add_box([-0.30, -0.155, 0.16], [-0.28, 0.155, 0.32], wood, 0.78, 0.0);
    pb.add_box([0.28, -0.155, 0.16], [0.30, 0.155, 0.32], wood, 0.78, 0.0);
    // Pull handle at +X.
    pb.add_box([0.30, -0.02, 0.22], [0.48, 0.02, 0.25], rim, 0.65, 0.0);
    // Four sturdy wheel blocks.
    for &wx in &[-0.20_f32, 0.20_f32] {
        for &wy in &[-0.19_f32, 0.19_f32] {
            let y0 = if wy < 0.0 { wy - 0.03 } else { wy };
            let y1 = if wy < 0.0 { wy } else { wy + 0.03 };
            pb.add_box([wx - 0.08, y0, 0.0], [wx + 0.08, y1, 0.16], rim, 0.72, 0.0);
        }
    }
    let nodes = vec![MeshNode::from_trs("cart_root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        DEMO_CART_MESH_ID,
        "demo",
        "Rigid wooden yard cart",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
}

/// Build a simple matte neutral pedestal (`0.28 x 0.28 x 0.25` cells) for the P4 chrome sphere.
fn build_pedestal_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-0.14, -0.14, 0.0], [0.14, 0.14, 0.25], [0.30, 0.30, 0.30, 1.0], 0.85, 0.0);
    let nodes = vec![MeshNode::from_trs(
        "pedestal_root",
        None,
        [0.0; 3],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    )];
    MeshAsset::finish_full_with_options(
        DEMO_PEDESTAL_MESH_ID,
        "demo",
        "Matte calibration pedestal",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1.0e-8 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, -1.0] }
}

// -------------------------------------------------------------------------------------------------
// R56b — Headless demo runner, Checks 1–16 (docs/ARCHITECTURE.md, "Realism demo checks"), report
// generation & side-by-side PNG export
// -------------------------------------------------------------------------------------------------

/// Configuration for running the headless realism demo (`manifold realism-demo`).
#[derive(Clone, Debug)]
pub struct DemoRunConfig {
    pub set: DemoSet,
    /// `true` uses `KitProfile::Quick`, smaller frame sizes, and shorter benchmark loops for CI.
    pub reduced: bool,
    /// Optional output directory for `report.md`, PNG pose previews, side-by-side reference crops,
    /// and the `.hdr` sky round-trip.
    pub out_dir: Option<PathBuf>,
    /// Samples per pixel for R74 CPU path-traced reference crops (default 1024 full / 64 reduced).
    pub reference_spp: u32,
    /// Skip Check 1 multi-frame pass benchmarks when `true`.
    pub skip_bench: bool,
    /// Subset of poses to evaluate; empty means all poses in [`DemoPoseId::ALL`].
    pub poses: Vec<DemoPoseId>,
}

impl Default for DemoRunConfig {
    fn default() -> Self {
        Self {
            set: DemoSet::Budget,
            reduced: false,
            out_dir: None,
            reference_spp: 1024,
            skip_bench: false,
            poses: Vec::new(),
        }
    }
}

/// Pass/fail status of one realism demo check (`docs/ARCHITECTURE.md`, "Realism demo checks").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Fail,
    Info,
    Skipped,
}

impl CheckStatus {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Info => "INFO",
            Self::Skipped => "SKIPPED",
        }
    }
}

/// Outcome of one numbered check (`1..=16`; listed in `docs/ARCHITECTURE.md`, "Realism demo checks").
#[derive(Clone, Debug, Serialize)]
pub struct CheckOutcome {
    pub id: u32,
    pub name: String,
    pub status: CheckStatus,
    pub summary: String,
}

/// Timed benchmark summary for one preset/shading configuration (Check 1).
#[derive(Clone, Debug, Serialize)]
pub struct TimingPresetReport {
    pub label: String,
    pub shading: String,
    pub output_size: [u32; 2],
    pub traced_size: [u32; 2],
    pub frames: u32,
    pub wall_median_ms: f64,
    pub wall_p90_ms: f64,
    pub cpu_build_median_ms: f64,
    pub cpu_encode_median_ms: f64,
    pub gpu_traced_median_ms: Option<f64>,
    pub gpu_output_median_ms: Option<f64>,
    pub gpu_passes: Vec<(String, f64, f64)>,
}

/// Complete report returned by [`run_demo_suite`] covering all 16 checks (listed in
/// `docs/ARCHITECTURE.md`, "Realism demo checks").
#[derive(Clone, Debug, Serialize)]
pub struct DemoRunReport {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub set: String,
    pub reduced: bool,
    pub reference_spp: u32,
    pub compile_stylised_ms: f64,
    pub compile_physical_ms: f64,
    pub timings: Vec<TimingPresetReport>,
    pub memory_total_bytes: u64,
    pub memory_entries: usize,
    pub p8_cpu_build_median_ms: f64,
    pub p8_cpu_build_p90_ms: f64,
    pub density_unique_tris: usize,
    pub density_pool_revision_stable: bool,
    pub density_variant_count: usize,
    pub checks: Vec<CheckOutcome>,
    /// The measurements that missed their limit, at least one per failed check, each with the
    /// reason when the failure is a recorded one ([`KNOWN_ISSUES`]).
    pub failed_parts: Vec<FailedPart>,
    pub written_files: Vec<String>,
}

impl DemoRunReport {
    /// Count of checks whose status is [`CheckStatus::Fail`].
    pub fn failed_checks(&self) -> usize {
        self.checks.iter().filter(|c| c.status == CheckStatus::Fail).count()
    }

    /// Whether check `id` failed and every measurement of it that failed is a recorded known
    /// issue ([`KNOWN_ISSUES`]).
    pub fn is_known_failure(&self, id: u32) -> bool {
        let failed = self.check(id).is_some_and(|c| c.status == CheckStatus::Fail);
        let mut parts = self.failed_parts.iter().filter(|p| p.check == id).peekable();
        failed && parts.peek().is_some() && parts.all(|p| p.known_issue.is_some())
    }

    /// Count of failed checks that are not known failures ([`Self::is_known_failure`]): a
    /// regression, or a difference of this machine. `manifold realism-demo --strict` exits with
    /// an error when it is above 0.
    pub fn unexpected_failures(&self) -> usize {
        self.checks.iter().filter(|c| c.status == CheckStatus::Fail && !self.is_known_failure(c.id)).count()
    }

    /// One line: how many of the checks failed, and how many of those are known or unexpected.
    pub fn failure_summary(&self) -> String {
        let failed = self.failed_checks();
        let unexpected = self.unexpected_failures();
        if failed == 0 {
            format!("0 of {} checks failed", self.checks.len())
        } else {
            format!(
                "{failed} of {} checks failed ({} known, {unexpected} unexpected)",
                self.checks.len(),
                failed - unexpected
            )
        }
    }

    /// Look up check `id` (`1..=16`).
    pub fn check(&self, id: u32) -> Option<&CheckOutcome> {
        self.checks.iter().find(|c| c.id == id)
    }

    /// Format the full Markdown report suitable for `report.md` or stdout.
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# Manifold Engine — Realism Demo Report\n");
        let _ = writeln!(s, "- **Adapter**: {} [{}]", self.adapter_name, self.adapter_backend);
        let _ = writeln!(
            s,
            "- **Mode**: set `{}`, profile `{}`, reference `{}` spp",
            self.set,
            if self.reduced { "reduced (Quick)" } else { "full (Full)" },
            self.reference_spp
        );
        let _ = writeln!(
            s,
            "- **Shader compile**: stylised `{:.1} ms`, physical `{:.1} ms`",
            self.compile_stylised_ms, self.compile_physical_ms
        );
        let _ = writeln!(
            s,
            "- **GPU memory**: `{:.2} MiB` across `{}` allocations",
            self.memory_total_bytes as f64 / (1024.0 * 1024.0),
            self.memory_entries
        );
        let _ = writeln!(
            s,
            "- **P8 10-creature CPU build**: median `{:.3} ms`, p90 `{:.3} ms`\n",
            self.p8_cpu_build_median_ms, self.p8_cpu_build_p90_ms
        );

        if !self.timings.is_empty() {
            let _ = writeln!(s, "## Timings (Check 1)\n");
            let _ = writeln!(
                s,
                "| Case | Shading | Output | Traced | Frames | Wall med / p90 (ms) | GPU traced / output med (ms) | CPU build (ms) |"
            );
            let _ = writeln!(s, "|---|---|---|---|---:|---:|---:|---:|");
            for t in &self.timings {
                let gpu_col = match (t.gpu_traced_median_ms, t.gpu_output_median_ms) {
                    (Some(tr), Some(out)) => format!("{tr:.2} / {out:.2}"),
                    _ => "n/a".to_string(),
                };
                let _ = writeln!(
                    s,
                    "| {} | {} | {}x{} | {}x{} | {} | {:.2} / {:.2} | {} | {:.3} |",
                    t.label,
                    t.shading,
                    t.output_size[0],
                    t.output_size[1],
                    t.traced_size[0],
                    t.traced_size[1],
                    t.frames,
                    t.wall_median_ms,
                    t.wall_p90_ms,
                    gpu_col,
                    t.cpu_build_median_ms
                );
            }
            let _ = writeln!(s);
        }

        let _ = writeln!(s, "## Checks (1–16)\n");
        let _ =
            writeln!(s, "What each check measures, and its limits: docs/ARCHITECTURE.md, \"Realism demo checks\".\n");
        let _ = writeln!(s, "| # | Check | Status | Details |");
        let _ = writeln!(s, "|---:|---|---|---|");
        for c in &self.checks {
            let known = if self.is_known_failure(c.id) { " (known)" } else { "" };
            let _ = writeln!(s, "| {} | {} | **{}**{known} | {} |", c.id, c.name, c.status.tag(), c.summary);
        }
        let _ = writeln!(s, "\n**Result**: {}.", self.failure_summary());

        if !self.failed_parts.is_empty() {
            let _ = writeln!(s, "\n## Failed measurements\n");
            let _ = writeln!(
                s,
                "A known issue is a failure recorded in the engine (`realism_demo::KNOWN_ISSUES`, measured on {KNOWN_ISSUES_MEASURED_ON}; see docs/ARCHITECTURE.md, \"Realism demo checks\"), with the value measured then and how far it may go. Values are fractions (0.10 = 10 %).\n"
            );
            for p in &self.failed_parts {
                let measured = match (p.value, p.limit) {
                    (Some(v), Some(l)) => format!(" {v:.4} (limit {l})"),
                    _ => String::new(),
                };
                let recorded = known_issue(p.check, &p.part, self.reduced);
                let _ = match (&p.known_issue, recorded) {
                    (Some(reason), Some(k)) => writeln!(
                        s,
                        "- Check {} `{}`{measured}: known issue (recorded {}, known up to {}): {reason}.",
                        p.check, p.part, k.measured, k.known_up_to
                    ),
                    (Some(reason), None) => {
                        writeln!(s, "- Check {} `{}`{measured}: known issue: {reason}.", p.check, p.part)
                    }
                    (None, Some(k)) => writeln!(
                        s,
                        "- Check {} `{}`{measured}: **unexpected**: a known issue that got worse (recorded {}, known up to {}).",
                        p.check, p.part, k.measured, k.known_up_to
                    ),
                    (None, None) => writeln!(
                        s,
                        "- Check {} `{}`{measured}: **unexpected**: not a recorded known issue for this profile.",
                        p.check, p.part
                    ),
                };
            }
        }

        if !self.written_files.is_empty() {
            let _ = writeln!(s, "\n## Output Artifacts\n");
            for f in &self.written_files {
                let _ = writeln!(s, "- `{f}`");
            }
        }
        s
    }
}

/// Run the realism demo suite headlessly on `ctx`, executing Checks 1–16 (`docs/ARCHITECTURE.md`,
/// "Realism demo checks") and writing PNG pose previews, side-by-side reference comparisons, and
/// `report.md` into `out_dir`.
pub fn run_demo_suite(ctx: &GpuContext, cfg: &DemoRunConfig) -> Result<DemoRunReport, String> {
    let profile = if cfg.reduced { KitProfile::Quick } else { KitProfile::Full };
    let suite = DemoSuite::build(cfg.set, profile)?;

    if let Some(dir) = &cfg.out_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {e}", dir.display()))?;
    }
    let mut written_files: Vec<String> = Vec::new();

    // Active pose list.
    let active_poses: Vec<DemoPoseId> = if cfg.poses.is_empty() { DemoPoseId::ALL.to_vec() } else { cfg.poses.clone() };
    let has_pose = |p: DemoPoseId| active_poses.contains(&p);

    // Optional HDR sky round-trip output.
    if let Some(dir) = &cfg.out_dir {
        let hdr_path = dir.join("sky_physical.hdr");
        let _ = DemoSuite::sky_hdr_roundtrip(&hdr_path)?;
        written_files.push("sky_physical.hdr".to_string());
    }

    let pose_size = if cfg.reduced { (160u32, 90u32) } else { (640u32, 360u32) };
    let ref_full_size = if cfg.reduced { (128u32, 72u32) } else { (320u32, 180u32) };
    let ref_crop =
        if cfg.reduced { RefCrop { x: 24, y: 12, w: 80, h: 48 } } else { RefCrop { x: 80, y: 45, w: 160, h: 90 } };
    let ref_threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
    let warmup_scale = if cfg.reduced { 12u32 } else { DEFAULT_WARMUP_FRAMES };

    // -------------------------------------------------------------------------
    // Check 1: Compile times, per-pass timings, CPU build, and memory report
    // -------------------------------------------------------------------------
    let mut compile_r = make_renderer(
        ctx,
        (256, 144),
        ShadingModel::Stylised,
        RayQuality::High,
        UpscaleMode::TsrRcas,
        QualityPreset::Performance,
        Denoise::Filtered,
        DebugView::None,
    );
    let ct0 = compile_r.compile_times();
    let compile_stylised_ms = ct0.stylised_naga_ms + ct0.stylised_pipeline_ms;
    let downlevel = ctx.adapter.get_downlevel_capabilities().flags;
    let _ = compile_r.prepare_physical(&ctx.device, downlevel)?;
    let ct1 = compile_r.compile_times();
    let compile_physical_ms = ct1.physical_naga_ms.unwrap_or(0.0) + ct1.physical_pipeline_ms.unwrap_or(0.0);

    let mut timings = Vec::new();
    let memory_total_bytes;
    let memory_entries;

    if !cfg.skip_bench {
        let bench_frames = if cfg.reduced { 12u32 } else { 300u32 };
        let bench_warmup = if cfg.reduced { 4u32 } else { 16u32 };
        let perf_size = if cfg.reduced { (640, 360) } else { (2560, 1440) };
        let up_size = if cfg.reduced { (960, 540) } else { (3840, 2160) };

        let (t_perf, mem) = benchmark_preset(
            ctx,
            &suite,
            DemoSet::Budget,
            "budget_1440p_perf",
            ShadingModel::Physical,
            perf_size,
            QualityPreset::Performance,
            bench_warmup,
            bench_frames,
        )?;
        memory_total_bytes = mem.total();
        memory_entries = mem.entries.len();
        timings.push(t_perf);

        let (t_4k, _) = benchmark_preset(
            ctx,
            &suite,
            DemoSet::Budget,
            "budget_4k_ultra_perf",
            ShadingModel::Physical,
            up_size,
            QualityPreset::UltraPerformance,
            bench_warmup,
            bench_frames,
        )?;
        timings.push(t_4k);

        let (t_styl, _) = benchmark_preset(
            ctx,
            &suite,
            DemoSet::Budget,
            "budget_stylised_perf",
            ShadingModel::Stylised,
            perf_size,
            QualityPreset::Performance,
            bench_warmup,
            bench_frames,
        )?;
        timings.push(t_styl);

        if suite.density.is_some() {
            let (t_dens, _) = benchmark_preset(
                ctx,
                &suite,
                DemoSet::Density,
                "density_1440p_perf",
                ShadingModel::Physical,
                perf_size,
                QualityPreset::Performance,
                bench_warmup,
                if cfg.reduced { 8 } else { 64 },
            )?;
            timings.push(t_dens);
        }
    } else {
        let mut mr = make_renderer(
            ctx,
            pose_size,
            ShadingModel::Physical,
            RayQuality::High,
            UpscaleMode::Bilinear,
            QualityPreset::NativeAA,
            Denoise::Filtered,
            DebugView::None,
        );
        upload_world(ctx, &mut mr, &suite.budget, &suite.kit.registry);
        let rep = mr.memory_report();
        memory_total_bytes = rep.total();
        memory_entries = rep.entries.len();
    }

    // Measure P8 10-creature CPU frame build time (Checks 1 & 14).
    let p8_iters = if cfg.reduced { 16u32 } else { 64u32 };
    let mut p8_times = Vec::with_capacity(p8_iters as usize);
    for f in 0..p8_iters {
        let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P8TenCreatures, cfg.set, f, true);
        let t0 = Instant::now();
        let _frame = suite.p8.build_frame(&suite.kit.registry, &dyn_p);
        p8_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let p8_stats = MsStats::of(&p8_times);

    let check1_summary = if let Some(t0) = timings.first() {
        format!(
            "local adapter {} (ref GPU P1/P1+ not measured); {} wall med {:.2} ms (p90 {:.2} ms), output-pass med {:.2} ms; compile phys {:.1} ms; P8 CPU build med {:.3} ms; mem {:.1} MiB",
            ctx.report.name,
            t0.label,
            t0.wall_median_ms,
            t0.wall_p90_ms,
            t0.gpu_output_median_ms.unwrap_or(0.0),
            compile_physical_ms,
            p8_stats.median,
            memory_total_bytes as f64 / (1024.0 * 1024.0)
        )
    } else {
        format!(
            "benchmarks skipped (--skip-bench); compile phys {:.1} ms; P8 CPU build med {:.3} ms; mem {:.1} MiB",
            compile_physical_ms,
            p8_stats.median,
            memory_total_bytes as f64 / (1024.0 * 1024.0)
        )
    };
    let mut checks = vec![CheckOutcome {
        id: 1,
        name: "Timings, compile & memory".into(),
        status: if cfg.skip_bench { CheckStatus::Skipped } else { CheckStatus::Info },
        summary: check1_summary,
    }];

    // -------------------------------------------------------------------------
    // Check 2 (NaN/Inf) + Check 5 (P1/P2 auto-exposure) + Check 6 (P1 horizon)
    // + Check 12 (Walk-cost budgets) + Pose PNG exports
    // -------------------------------------------------------------------------
    // Measurements that missed their limit (check, part, value, limit), for `failed_parts`.
    let mut part_failures: Vec<(u32, String, f64, f64)> = Vec::new();
    let mut total_nonfinite = 0usize;
    let mut p1_auto_y: Option<(f32, f32)> = None;
    let mut p2_auto_y: Option<(f32, f32)> = None;
    let mut p1_horizon_step: Option<f32> = None;
    let mut max_cut_short = 0.0f64;
    let mut worst_cut_pose = String::new();
    let mut worst_cut_jobs = String::new();

    for &pid in &active_poses {
        let spec = suite.pose_spec(pid, cfg.set);
        let dw = suite.world_for(spec.world_kind);
        let dyn_p = suite.dynamic_placements_for_pose(pid, cfg.set, 0, true);
        let frame = dw.build_frame(&suite.kit.registry, &dyn_p);

        let mut r = make_renderer(
            ctx,
            pose_size,
            ShadingModel::Physical,
            RayQuality::High,
            UpscaleMode::Bilinear,
            QualityPreset::NativeAA,
            Denoise::Filtered,
            DebugView::None,
        );
        r.set_denoise_capture(true);
        upload_world(ctx, &mut r, dw, &suite.kit.registry);

        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: spec.camera,
            meshes: Some(&frame),
            sky: spec.sky,
            fog_density: spec.fog_density,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            time_secs: 0.0,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
        scene.post.bloom_intensity = 0.0;

        let frames = warmup_scale.max(8);
        let dt_exposure = if cfg.reduced { 0.50 } else { 0.20 };
        let mut last_rgba = Vec::new();
        for f in 0..frames {
            scene.reset_history = f == 0;
            scene.time_secs = f as f32 * dt_exposure;
            let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            last_rgba = rgba;
        }

        if let Some(dir) = &cfg.out_dir {
            let fname = format!("{}.png", pid.name());
            write_rgba_png(&dir.join(&fname), pose_size.0, pose_size.1, &last_rgba)?;
            written_files.push(fname);
        }

        // Check 2: NaN/Inf scan across resolved HDR, probe atlas, and denoiser history targets.
        if let Some(res) = r.read_resolved(&ctx.device, &ctx.queue) {
            total_nonfinite += count_nonfinite3(&res.color);
            if pid == DemoPoseId::P1ExteriorWide
                && let Some(gb) = r.read_gbuffer(&ctx.device, &ctx.queue)
            {
                p1_horizon_step = measure_horizon_step(&res.color, &gb.samples, res.width, res.height);
            }
        }
        if let Some(atlas) = r.read_probe_atlas(&ctx.device, &ctx.queue) {
            total_nonfinite += count_nonfinite(&atlas.texels);
        }
        if let Some(dn) = r.read_denoise_state(&ctx.device, &ctx.queue) {
            for slice in [
                dn.history_diff.as_deref(),
                dn.moments.as_deref(),
                dn.history_spec.as_deref(),
                dn.raw_diff.as_deref(),
                dn.raw_spec.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                total_nonfinite += count_nonfinite(slice);
            }
        }

        // Check 5: collect converged auto-exposure display luminance on P1 & P2.
        if pid == DemoPoseId::P1ExteriorWide || pid == DemoPoseId::P2InteriorWindowPortal {
            let mean_y = mean_display_luminance(&last_rgba);
            let ev = r.read_exposure(&ctx.device, &ctx.queue).map_or(0.0, |e| e.ev100);
            if pid == DemoPoseId::P1ExteriorWide {
                p1_auto_y = Some((mean_y, ev));
            } else {
                p2_auto_y = Some((mean_y, ev));
            }
        }

        // Check 12: walk-cost budgets per pose.
        let mut wc_r = make_renderer(
            ctx,
            pose_size,
            ShadingModel::Physical,
            RayQuality::High,
            UpscaleMode::Bilinear,
            QualityPreset::NativeAA,
            Denoise::Filtered,
            DebugView::WalkCost,
        );
        upload_world(ctx, &mut wc_r, dw, &suite.kit.registry);
        let wc_scene = FrameScene { reset_history: true, ..scene };
        let _ = wc_r.render_to_rgba8(&ctx.device, &ctx.queue, &wc_scene);
        let wc_rep = wc_r.read_walk_cost(&ctx.device, &ctx.queue);
        if wc_rep.any_cut_short >= max_cut_short {
            max_cut_short = wc_rep.any_cut_short;
            worst_cut_pose = pid.name().to_string();
            let mut job_parts = Vec::new();
            for (j, &frac) in wc_rep.jobs_cut_short.iter().enumerate() {
                if frac > 0.0 {
                    job_parts.push(format!("j{j}={:.3}%", frac * 100.0));
                }
            }
            if wc_rep.light_exhausted > 0.0 {
                job_parts.push(format!("exh={:.3}%", wc_rep.light_exhausted * 100.0));
            }
            worst_cut_jobs = job_parts.join(",");
        }
    }

    checks.push(CheckOutcome {
        id: 2,
        name: "Zero NaN / Inf".into(),
        status: if total_nonfinite == 0 { CheckStatus::Pass } else { CheckStatus::Fail },
        summary: format!(
            "{} non-finite values across resolved HDR, probe atlas, and denoiser histories over {} poses",
            total_nonfinite,
            active_poses.len()
        ),
    });

    // -------------------------------------------------------------------------
    // Check 3: Temporal stability (static CV on P2 & P5, reprojected delta on P6)
    // -------------------------------------------------------------------------
    let stat_frames = if cfg.reduced { 12u32 } else { 32u32 };
    let mut stab_parts = Vec::new();
    let mut stab_pass = true;
    for pid in [DemoPoseId::P2InteriorWindowPortal, DemoPoseId::P5Canopy] {
        if has_pose(pid) {
            let (med, p95) = measure_static_cv(ctx, &suite, cfg.set, pid, pose_size, warmup_scale, stat_frames);
            stab_parts.push(format!("{}: med={:.2}%, p95={:.2}%", pid.name(), med * 100.0, p95 * 100.0));
            if med > 0.03 || p95 > 0.10 {
                stab_pass = false;
                if med > 0.03 {
                    part_failures.push((3, format!("{}_median", pid.name()), f64::from(med), 0.03));
                }
                if p95 > 0.10 {
                    part_failures.push((3, format!("{}_p95", pid.name()), f64::from(p95), 0.10));
                }
            }
        }
    }
    if has_pose(DemoPoseId::P6TrackingMotion) {
        let p6_frames = if cfg.reduced { 16u32 } else { P6_FRAMES };
        let med_reproj = measure_p6_reprojected_delta(ctx, &suite, cfg.set, pose_size, p6_frames);
        stab_parts.push(format!("p6_reproj_med={:.2}%", med_reproj * 100.0));
        if med_reproj > 0.04 {
            stab_pass = false;
            part_failures.push((3, "p6_reproj".into(), f64::from(med_reproj), 0.04));
        }
    }
    checks.push(CheckOutcome {
        id: 3,
        name: "Temporal stability".into(),
        status: if stab_parts.is_empty() {
            CheckStatus::Skipped
        } else if stab_pass {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        summary: if stab_parts.is_empty() { "poses skipped".into() } else { stab_parts.join("; ") },
    });

    // -------------------------------------------------------------------------
    // Check 4: Correctness against CPU reference R74 (P2, P5, P9 contact box)
    // -------------------------------------------------------------------------
    let mut ref_parts = Vec::new();
    let mut ref_pass = true;
    let ref_frames = if cfg.reduced { 24u32 } else { DEFAULT_WARMUP_FRAMES };
    if has_pose(DemoPoseId::P2InteriorWindowPortal) {
        let (mare, ssim, win_err) = run_ref_comparison(
            ctx,
            &suite,
            cfg.set,
            DemoPoseId::P2InteriorWindowPortal,
            ref_full_size,
            ref_crop,
            cfg.reference_spp,
            ref_frames,
            6.5,
            ref_threads,
            cfg.out_dir.as_deref(),
            &mut written_files,
        )?;
        ref_parts.push(format!("p2: mare={:.2}%, ssim={:.3}, win_err={:.2}%", mare * 100.0, ssim, win_err * 100.0));
        if mare > 0.10 || win_err > 0.15 {
            ref_pass = false;
            if mare > 0.10 {
                part_failures.push((4, "p2_mare".into(), f64::from(mare), 0.10));
            }
            if win_err > 0.15 {
                part_failures.push((4, "p2_window".into(), f64::from(win_err), 0.15));
            }
        }
    }
    if has_pose(DemoPoseId::P5Canopy) {
        let (mare, ssim, _) = run_ref_comparison(
            ctx,
            &suite,
            cfg.set,
            DemoPoseId::P5Canopy,
            ref_full_size,
            ref_crop,
            cfg.reference_spp,
            ref_frames,
            13.0,
            ref_threads,
            cfg.out_dir.as_deref(),
            &mut written_files,
        )?;
        ref_parts.push(format!("p5: mare={:.2}%, ssim={:.3}", mare * 100.0, ssim));
        if mare > 0.15 {
            ref_pass = false;
            part_failures.push((4, "p5_mare".into(), f64::from(mare), 0.15));
        }
    }
    if has_pose(DemoPoseId::P9ContactBox) {
        let contact_err = run_contact_ref_check(
            ctx,
            &suite,
            cfg.set,
            ref_full_size,
            ref_crop,
            cfg.reference_spp,
            ref_frames,
            ref_threads,
            cfg.out_dir.as_deref(),
            &mut written_files,
        )?;
        ref_parts.push(format!("p9_contact_err={:.2}%", contact_err * 100.0));
        if contact_err > 0.15 {
            ref_pass = false;
            part_failures.push((4, DemoPoseId::P9ContactBox.name().into(), f64::from(contact_err), 0.15));
        }
    }
    checks.push(CheckOutcome {
        id: 4,
        name: "R74 CPU reference correctness".into(),
        status: if ref_parts.is_empty() {
            CheckStatus::Skipped
        } else if ref_pass {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        summary: if ref_parts.is_empty() { "poses skipped".into() } else { ref_parts.join("; ") },
    });

    // -------------------------------------------------------------------------
    // Check 5: Auto-exposure equality (P1 vs P2 within 15%)
    // -------------------------------------------------------------------------
    checks.push(match (p1_auto_y, p2_auto_y) {
        (Some((y1, ev1)), Some((y2, ev2))) => {
            let rel = (y1 - y2).abs() / y1.max(y2).max(1.0e-6);
            let pass = rel <= 0.15;
            if !pass {
                part_failures.push((5, "all".into(), f64::from(rel), 0.15));
            }
            CheckOutcome {
                id: 5,
                name: "Auto-exposure P1 vs P2".into(),
                status: if pass { CheckStatus::Pass } else { CheckStatus::Fail },
                summary: format!(
                    "P1 Y={y1:.4} (EV100={ev1:.2}) vs P2 Y={y2:.4} (EV100={ev2:.2}), rel={:.2}% (limit <= 15%)",
                    rel * 100.0
                ),
            }
        }
        _ => CheckOutcome {
            id: 5,
            name: "Auto-exposure P1 vs P2".into(),
            status: CheckStatus::Skipped,
            summary: "requires both P1 and P2".into(),
        },
    });

    // -------------------------------------------------------------------------
    // Check 6: Horizon continuity (P1 luminance step <= 5%)
    // -------------------------------------------------------------------------
    checks.push(match p1_horizon_step {
        Some(step) => {
            let pass = step <= 0.05;
            if !pass {
                part_failures.push((6, "all".into(), f64::from(step), 0.05));
            }
            CheckOutcome {
                id: 6,
                name: "Horizon continuity (P1)".into(),
                status: if pass { CheckStatus::Pass } else { CheckStatus::Fail },
                summary: format!("horizon ground/sky luminance step = {:.2}% (limit <= 5%)", step * 100.0),
            }
        }
        None => CheckOutcome {
            id: 6,
            name: "Horizon continuity (P1)".into(),
            status: CheckStatus::Skipped,
            summary: "no horizon row detected in P1".into(),
        },
    });

    // -------------------------------------------------------------------------
    // Check 7: Ground anti-tiling autocorrelation (lags 1..16 cells <= 0.20)
    // -------------------------------------------------------------------------
    checks.push(if has_pose(DemoPoseId::P1ExteriorWide) {
        let (max_corr, max_lag) = measure_ground_autocorrelation(ctx, &suite, cfg.set, pose_size);
        let pass = max_corr <= 0.20;
        if !pass {
            part_failures.push((7, "all".into(), f64::from(max_corr), 0.20));
        }
        CheckOutcome {
            id: 7,
            name: "Ground anti-tiling (P1)".into(),
            status: if pass { CheckStatus::Pass } else { CheckStatus::Fail },
            summary: format!(
                "max autocorrelation over 1..16 cells = {max_corr:.3} at lag {max_lag:.1} cells (limit <= 0.20)"
            ),
        }
    } else {
        CheckOutcome {
            id: 7,
            name: "Ground anti-tiling (P1)".into(),
            status: CheckStatus::Skipped,
            summary: "P1 skipped".into(),
        }
    });

    // -------------------------------------------------------------------------
    // Check 8: Detail retention (P3 HF energy >= 0.85) & upscaling (P1 SSIM >= 0.90, overshoot <= 5%)
    // -------------------------------------------------------------------------
    let mut c8_parts = Vec::new();
    let mut c8_pass = true;
    if has_pose(DemoPoseId::P3BrickGrazing) {
        let hf = measure_p3_hf_ratio(
            ctx,
            &suite,
            cfg.set,
            ref_full_size,
            ref_crop,
            cfg.reference_spp,
            ref_frames,
            ref_threads,
        )?;
        c8_parts.push(format!("P3 hf_ratio={hf:.3} (limit >= 0.85)"));
        if hf < 0.85 {
            c8_pass = false;
            part_failures.push((8, "p3_hf".into(), f64::from(hf), 0.85));
        }
    }
    if has_pose(DemoPoseId::P1ExteriorWide) {
        // Always at 640x360, and with at least 48 warm-up frames (`measure_p1_upscale_quality`):
        // the overshoot is the worst single silhouette pixel, and at the 320x180 and 16 frames
        // `--reduced` used to run, upscaler history that had not settled read as overshoot
        // (reduced kit: 7.95 % at 320x180 / 16 frames, 4.78 % at 640x360 / 16, 1.69 % at 640x360 / 48).
        let up_sz = (640, 360);
        let (ssim, overshoot) = measure_p1_upscale_quality(ctx, &suite, cfg.set, up_sz, warmup_scale);
        c8_parts.push(format!(
            "P1 perf-vs-native SSIM={ssim:.4} (>= 0.90), sky overshoot={:.2}% (<= 5%)",
            overshoot * 100.0
        ));
        if ssim < 0.90 || overshoot > 0.05 {
            c8_pass = false;
            if ssim < 0.90 {
                part_failures.push((8, "p1_ssim".into(), f64::from(ssim), 0.90));
            }
            if overshoot > 0.05 {
                part_failures.push((8, "p1_sky_overshoot".into(), f64::from(overshoot), 0.05));
            }
        }
    }
    checks.push(CheckOutcome {
        id: 8,
        name: "Detail & upscaling (P3, P1)".into(),
        status: if c8_parts.is_empty() {
            CheckStatus::Skipped
        } else if c8_pass {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        summary: if c8_parts.is_empty() { "P1/P3 skipped".into() } else { c8_parts.join("; ") },
    });

    // -------------------------------------------------------------------------
    // Check 9: Surfaces (P4 chrome reflection chromaticity <= 10%, maps-off delta >= 5%)
    // -------------------------------------------------------------------------
    checks.push(if has_pose(DemoPoseId::P4CalibrationChrome) && has_pose(DemoPoseId::P3BrickGrazing) {
        let (chrom_err, p3_delta, p4_delta) = measure_surface_checks(ctx, &suite, cfg.set, pose_size);
        let ok = chrom_err <= 0.10 && p3_delta >= 0.05 && p4_delta >= 0.05;
        CheckOutcome {
            id: 9,
            name: "Surfaces (P4 chrome & maps-off)".into(),
            status: if ok { CheckStatus::Pass } else { CheckStatus::Fail },
            summary: format!(
                "chrome reflection chromaticity err={:.2}% (<= 10%); maps-off MAE delta P3={:.2}%, P4={:.2}% (>= 5%); tangents verified by r55b_validation::t08",
                chrom_err * 100.0,
                p3_delta * 100.0,
                p4_delta * 100.0
            ),
        }
    } else {
        CheckOutcome {
            id: 9,
            name: "Surfaces (P4 chrome & maps-off)".into(),
            status: CheckStatus::Skipped,
            summary: "requires P3 and P4".into(),
        }
    });

    // -------------------------------------------------------------------------
    // Check 10: Object-motion ghost clearing (P6, <= 8 frames and >= 2x faster than motion off)
    // -------------------------------------------------------------------------
    checks.push(if has_pose(DemoPoseId::P6TrackingMotion) {
        let (frames_on, frames_off) = measure_p6_ghost_clearing(ctx, &suite, cfg.set, pose_size);
        let ok = frames_on <= 8 && frames_off >= frames_on.saturating_mul(2).max(frames_on + 1);
        CheckOutcome {
            id: 10,
            name: "Object motion ghost clearing (P6)".into(),
            status: if ok { CheckStatus::Pass } else { CheckStatus::Fail },
            summary: format!(
                "settle to <=10% static behind moving cart/creature: motion_on={frames_on} frames (<= 8), motion_off={frames_off} frames"
            ),
        }
    } else {
        CheckOutcome {
            id: 10,
            name: "Object motion ghost clearing (P6)".into(),
            status: CheckStatus::Skipped,
            summary: "P6 skipped".into(),
        }
    });

    // -------------------------------------------------------------------------
    // Check 11: Mesh-aware CPU vs GPU primary-ray parity (`agree` R70) in both variants
    // -------------------------------------------------------------------------
    let (phys_pct, styl_pct) = measure_demo_parity(ctx, &suite, cfg.set, (160, 90));
    checks.push(CheckOutcome {
        id: 11,
        name: "Mesh-aware CPU/GPU parity (R70)".into(),
        status: if phys_pct >= 100.0 - 1.0e-4 && styl_pct >= 100.0 - 1.0e-4 {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        summary: format!("physical={phys_pct:.4}%, stylised={styl_pct:.4}% (target 100.00%)"),
    });

    // -------------------------------------------------------------------------
    // Check 12: Walk-cost budgets (cut-short <= 0.1% in every pose)
    // -------------------------------------------------------------------------
    let c12_pass = max_cut_short <= 0.001;
    if !c12_pass {
        part_failures.push((12, "all".into(), max_cut_short, 0.001));
    }
    checks.push(CheckOutcome {
        id: 12,
        name: "Walk-cost budgets".into(),
        status: if c12_pass { CheckStatus::Pass } else { CheckStatus::Fail },
        summary: if worst_cut_jobs.is_empty() {
            format!(
                "max cut-short fraction = {:.4}% (pose '{}', limit <= 0.10%)",
                max_cut_short * 100.0,
                worst_cut_pose
            )
        } else {
            format!(
                "max cut-short fraction = {:.4}% (pose '{}' [{}], limit <= 0.10%)",
                max_cut_short * 100.0,
                worst_cut_pose,
                worst_cut_jobs
            )
        },
    });

    // -------------------------------------------------------------------------
    // Check 13: Kit import reports (0 dropped + 1.2M rock split verification)
    // -------------------------------------------------------------------------
    let dropped = suite.kit.total_dropped_entries();
    let rock_split_chunks = suite.kit.import_summary("kit_rock_large").map_or(0, |s| s.chunks);
    let rock_split_notes = suite.kit.import_summary("kit_rock_large").map_or(0, |s| s.report.split.len());
    let c13_ok = dropped == 0 && (cfg.reduced || (rock_split_chunks > 1 && rock_split_notes > 0));
    checks.push(CheckOutcome {
        id: 13,
        name: "Kit import reports".into(),
        status: if c13_ok { CheckStatus::Pass } else { CheckStatus::Fail },
        summary: format!(
            "{} kit meshes imported, dropped={dropped}, kit_rock_large chunks={rock_split_chunks} (split_entries={rock_split_notes}); vendored third-party samples not exercised",
            suite.kit.import_reports.len()
        ),
    });

    // -------------------------------------------------------------------------
    // Check 14: Scale (Density >= 2M unique tris + stable pool revision, P8 CPU build)
    // -------------------------------------------------------------------------
    let (density_unique_tris, density_pool_revision_stable) = if let Some(dens) = &suite.density {
        let f0 = dens.build_frame(&suite.kit.registry, &[]);
        let rev0 = f0.pool.as_ref().map_or(0, |p| p.key().revision);
        let tris = f0.pool_tris().len();
        let iters = if cfg.reduced { 16u32 } else { 300u32 };
        let mut stable = true;
        for _ in 1..iters {
            let fk = dens.build_frame(&suite.kit.registry, &[]);
            if fk.pool.as_ref().map_or(0, |p| p.key().revision) != rev0 {
                stable = false;
                break;
            }
        }
        (tris, stable)
    } else {
        (0, true)
    };
    let density_variant_count = suite.kit.variant_slots.len();
    checks.push(if suite.density.is_some() {
        let ok = density_pool_revision_stable && (cfg.reduced || density_unique_tris >= 2_000_000);
        CheckOutcome {
            id: 14,
            name: "Scale (Density pool & P8 CPU)".into(),
            status: if ok { CheckStatus::Pass } else { CheckStatus::Fail },
            summary: format!(
                "density resident unique tris={density_unique_tris}, pool_revision_stable={density_pool_revision_stable}, variants={density_variant_count}; P8 CPU build med={:.3} ms",
                p8_stats.median
            ),
        }
    } else {
        CheckOutcome {
            id: 14,
            name: "Scale (Density pool & P8 CPU)".into(),
            status: CheckStatus::Info,
            summary: format!(
                "budget set only (density not requested); P8 10-creature CPU build med={:.3} ms (p90 {:.3} ms)",
                p8_stats.median, p8_stats.p90
            ),
        }
    });

    // -------------------------------------------------------------------------
    // Check 15: Leak room vs R74 reference (dark/lit ratio diff <= 5%)
    // -------------------------------------------------------------------------
    let (leak_gpu, leak_ref) =
        measure_leak_room_ratio(ctx, &suite, cfg.reference_spp.min(128), ref_frames, ref_threads)?;
    let leak_diff = (leak_gpu - leak_ref).abs();
    let c15_pass = leak_diff <= 0.05;
    if !c15_pass {
        part_failures.push((15, "all".into(), f64::from(leak_diff), 0.05));
    }
    checks.push(CheckOutcome {
        id: 15,
        name: "Leak room & local lights".into(),
        status: if c15_pass { CheckStatus::Pass } else { CheckStatus::Fail },
        summary: format!(
            "leak room dark/lit ratio: GPU={:.4}, ref={:.4}, diff={:.4} (limit <= 0.05); 5-hop spot & RIS sum verified by r55b_validation",
            leak_gpu, leak_ref, leak_diff
        ),
    });

    // -------------------------------------------------------------------------
    // Check 16: Analytic & validation suite status (R55a / R55b)
    // -------------------------------------------------------------------------
    checks.push(CheckOutcome {
        id: 16,
        name: "Analytic & validation suites".into(),
        status: CheckStatus::Info,
        summary: "run `cargo test -p manifold-render --test r55a_analytic --test r55b_validation -- --test-threads=1` in the same acceptance run".into(),
    });

    // Every failed check names what failed: its recorded measurements with their values, or
    // `all` with no value for a check that records none.
    let mut failed_parts: Vec<FailedPart> = Vec::new();
    for c in checks.iter().filter(|c| c.status == CheckStatus::Fail) {
        let before = failed_parts.len();
        failed_parts.extend(
            part_failures
                .iter()
                .filter(|(id, ..)| *id == c.id)
                .map(|(id, part, value, limit)| FailedPart::measured(*id, part, *value, *limit, cfg.reduced)),
        );
        if failed_parts.len() == before {
            failed_parts.push(FailedPart::new(c.id, "all", cfg.reduced));
        }
    }

    let report = DemoRunReport {
        adapter_name: ctx.report.name.clone(),
        adapter_backend: format!("{:?}", ctx.report.backend),
        set: cfg.set.name().to_string(),
        reduced: cfg.reduced,
        reference_spp: cfg.reference_spp,
        compile_stylised_ms,
        compile_physical_ms,
        timings,
        memory_total_bytes,
        memory_entries,
        p8_cpu_build_median_ms: p8_stats.median,
        p8_cpu_build_p90_ms: p8_stats.p90,
        density_unique_tris,
        density_pool_revision_stable,
        density_variant_count,
        checks,
        failed_parts,
        written_files,
    };

    if let Some(dir) = &cfg.out_dir {
        let md_path = dir.join("report.md");
        std::fs::write(&md_path, report.to_markdown())
            .map_err(|e| format!("failed to write '{}': {e}", md_path.display()))?;
    }
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn make_renderer(
    ctx: &GpuContext,
    size: (u32, u32),
    shading: ShadingModel,
    quality: RayQuality,
    upscale_mode: UpscaleMode,
    quality_preset: QualityPreset,
    denoise: Denoise,
    debug_view: DebugView,
) -> Renderer {
    let cfg = RenderConfig {
        shading,
        quality,
        denoise,
        upscale_mode,
        quality_preset,
        output_size: size,
        debug_view,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8UnormSrgb, cfg);
    if shading == ShadingModel::Physical {
        let downlevel = ctx.adapter.get_downlevel_capabilities().flags;
        let _ = r.prepare_physical(&ctx.device, downlevel);
    }
    r
}

fn upload_world(ctx: &GpuContext, r: &mut Renderer, dw: &DemoWorld, registry: &AssetRegistry) {
    r.upload_cells(&ctx.device, &ctx.queue, &dw.cells);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, registry);
    r.upload_material_overrides(&ctx.device, &ctx.queue, registry);
    r.upload_light_profiles(&ctx.queue, &dw.light_profiles);
}

#[allow(clippy::too_many_arguments)]
fn benchmark_preset(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    label: &str,
    shading: ShadingModel,
    output_size: (u32, u32),
    preset: QualityPreset,
    warmup: u32,
    frames: u32,
) -> Result<(TimingPresetReport, crate::MemoryReport), String> {
    let spec = suite.pose_spec(DemoPoseId::P1ExteriorWide, set);
    let dw = suite.world_for(spec.world_kind);
    let mut r = make_renderer(
        ctx,
        output_size,
        shading,
        RayQuality::High,
        UpscaleMode::TsrRcas,
        preset,
        Denoise::Filtered,
        DebugView::None,
    );
    r.set_gpu_timing(true);
    upload_world(ctx, &mut r, dw, &suite.kit.registry);

    let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("realism-demo-bench-out"),
        size: wgpu::Extent3d { width: output_size.0, height: output_size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut build_ms = Vec::with_capacity(frames as usize);
    let mut encode_ms = Vec::with_capacity(frames as usize);
    let mut wall_ms = Vec::with_capacity(frames as usize);
    let mut pass_samples: Vec<PassTimings> = Vec::with_capacity(frames as usize);
    let mut last_gpu_frame: Option<u64> = None;
    let total_end = warmup + frames;

    for k in 0..total_end {
        let t0 = Instant::now();
        let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P1ExteriorWide, set, k, true);
        let mesh_frame = dw.build_frame(&suite.kit.registry, &dyn_p);
        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: spec.camera,
            meshes: Some(&mesh_frame),
            sky: spec.sky,
            fog_density: spec.fog_density,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            time_secs: k as f32 / 60.0,
            reset_history: k == 0,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Manual { ev100: 13.5 };
        let t1 = Instant::now();
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("demo-bench") });
        r.render_frame(&ctx.device, &ctx.queue, &mut enc, &out_view, &scene);
        let t2 = Instant::now();
        ctx.queue.submit([enc.finish()]);
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed during benchmark '{label}' frame {k}: {e}"))?;
        let t3 = Instant::now();
        if k >= warmup {
            build_ms.push((t1 - t0).as_secs_f64() * 1000.0);
            encode_ms.push((t2 - t1).as_secs_f64() * 1000.0);
            wall_ms.push((t3 - t0).as_secs_f64() * 1000.0);
        }
        if let Some(p) = r.gpu_pass_ms()
            && last_gpu_frame != Some(p.frame)
        {
            last_gpu_frame = Some(p.frame);
            if p.frame >= u64::from(warmup) && p.frame < u64::from(total_end) {
                pass_samples.push(p);
            }
        }
    }

    let traced = r.render_size();
    let wall = MsStats::of(&wall_ms);
    let build = MsStats::of(&build_ms);
    let encode = MsStats::of(&encode_ms);
    let mem = r.memory_report();
    let (gpu_traced, gpu_output, gpu_passes) = if !pass_samples.is_empty() {
        let sum = summarize_pass_timings(&pass_samples);
        let passes = sum.passes.iter().map(|(id, st)| (id.name().to_string(), st.median, st.p90)).collect();
        (Some(sum.traced.median), Some(sum.output.median), passes)
    } else {
        (None, None, Vec::new())
    };
    Ok((
        TimingPresetReport {
            label: label.to_string(),
            shading: shading.name().to_string(),
            output_size: [output_size.0, output_size.1],
            traced_size: [traced.0, traced.1],
            frames,
            wall_median_ms: wall.median,
            wall_p90_ms: wall.p90,
            cpu_build_median_ms: build.median,
            cpu_encode_median_ms: encode.median,
            gpu_traced_median_ms: gpu_traced,
            gpu_output_median_ms: gpu_output,
            gpu_passes,
        },
        mem,
    ))
}

fn count_nonfinite(buf: &[[f32; 4]]) -> usize {
    buf.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count()
}

fn count_nonfinite3(buf: &[[f32; 3]]) -> usize {
    buf.iter().filter(|p| p.iter().any(|v| !v.is_finite())).count()
}

fn mean_display_luminance(rgba: &[u8]) -> f32 {
    let mut sum = 0.0f64;
    let chunks = rgba.as_chunks::<4>().0;
    for p in chunks {
        let rgb = [
            srgb_to_linear(p[0] as f32 / 255.0),
            srgb_to_linear(p[1] as f32 / 255.0),
            srgb_to_linear(p[2] as f32 / 255.0),
        ];
        sum += f64::from(luminance(rgb));
    }
    (sum / chunks.len().max(1) as f64) as f32
}

/// GPU G-buffer `SURF_SKY` id (`march.wgsl`: `SURF_SKY = 12u`, distinct from `Surf::Sky as u32`).
const GPU_SURF_SKY: u32 = 12;

fn measure_horizon_step(pixels: &[[f32; 3]], gb: &[crate::GBufferSample], w: u32, h: u32) -> Option<f32> {
    // Scan each column for the exact vertical pixel transition where fogged far ground (`SURF_FLOOR`)
    // meets the open sky/far-field horizon (`SURF_SKY` or `SURF_MISS`), and average the relative
    // luminance step across all horizon columns.
    let miss_id = crate::GBufferSample::SURF_MISS;
    let floor_id = crate::GBufferSample::SURF_FLOOR;
    let is_sky_or_far = |s: u32| s == GPU_SURF_SKY || s == miss_id;
    let mut sky_sum = 0.0f64;
    let mut gnd_sum = 0.0f64;
    let mut cols = 0u64;
    for x in 0..w as usize {
        for y in 1..(h as usize) {
            let above = gb[(y - 1) * w as usize + x].surf;
            let below = gb[y * w as usize + x].surf;
            if is_sky_or_far(above) && below == floor_id {
                sky_sum += f64::from(luminance(pixels[(y - 1) * w as usize + x]).max(0.0));
                gnd_sum += f64::from(luminance(pixels[y * w as usize + x]).max(0.0));
                cols += 1;
                break;
            }
        }
    }
    if cols == 0 {
        return None;
    }
    let l_sky = (sky_sum / cols as f64) as f32;
    let l_gnd = (gnd_sum / cols as f64) as f32;
    Some((l_sky - l_gnd).abs() / l_sky.max(l_gnd).max(1.0e-6))
}

fn measure_static_cv(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    pid: DemoPoseId,
    size: (u32, u32),
    warmup: u32,
    samples: u32,
) -> (f32, f32) {
    let spec = suite.pose_spec(pid, set);
    let dw = suite.world_for(spec.world_kind);
    let dyn_p = suite.dynamic_placements_for_pose(pid, set, 0, true);
    let frame = dw.build_frame(&suite.kit.registry, &dyn_p);

    let mut r = make_renderer(
        ctx,
        size,
        ShadingModel::Physical,
        RayQuality::High,
        UpscaleMode::Bilinear,
        QualityPreset::NativeAA,
        Denoise::Filtered,
        DebugView::None,
    );
    upload_world(ctx, &mut r, dw, &suite.kit.registry);
    let mut scene = FrameScene {
        world: Some(&dw.world),
        camera: spec.camera,
        meshes: Some(&frame),
        sky: spec.sky,
        fog_density: spec.fog_density,
        dynamic_lights: &spec.dynamic_lights,
        light_color: dw.light_color,
        ..FrameScene::default()
    };
    scene.post.exposure_mode =
        ExposureMode::Manual { ev100: if pid == DemoPoseId::P2InteriorWindowPortal { 8.0 } else { 13.0 } };
    scene.post.bloom_intensity = 0.0;

    for f in 0..warmup {
        scene.reset_history = f == 0;
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }

    let n_px = (size.0 * size.1) as usize;
    let mut sum = vec![0.0f64; n_px];
    let mut sum2 = vec![0.0f64; n_px];
    for _ in 0..samples {
        scene.reset_history = false;
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if let Some(res) = r.read_resolved(&ctx.device, &ctx.queue) {
            for (i, &p) in res.color.iter().enumerate() {
                let y = f64::from(luminance(p).max(0.0));
                sum[i] += y;
                sum2[i] += y * y;
            }
        }
    }

    let mut cvs = Vec::with_capacity(n_px);
    let inv = 1.0 / f64::from(samples.max(1));
    for i in 0..n_px {
        let m = sum[i] * inv;
        if m > 1.0e-4 {
            let var = (sum2[i] * inv - m * m).max(0.0);
            cvs.push((var.sqrt() / m) as f32);
        }
    }
    if cvs.is_empty() {
        return (0.0, 0.0);
    }
    cvs.sort_by(f32::total_cmp);
    let med = cvs[cvs.len() / 2];
    let p95 = cvs[((cvs.len() - 1) * 95) / 100];
    (med, p95)
}

fn measure_p6_reprojected_delta(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    size: (u32, u32),
    frames: u32,
) -> f32 {
    let spec = suite.pose_spec(DemoPoseId::P6TrackingMotion, set);
    let dw = suite.world_for(spec.world_kind);
    let mut r = make_renderer(
        ctx,
        size,
        ShadingModel::Physical,
        RayQuality::High,
        UpscaleMode::Bilinear,
        QualityPreset::NativeAA,
        Denoise::Filtered,
        DebugView::None,
    );
    r.set_denoise_capture(true);
    upload_world(ctx, &mut r, dw, &suite.kit.registry);

    let mut prev_luma: Option<Vec<f32>> = None;
    let mut frame_medians = Vec::new();
    for f in 0..frames {
        let cam = suite.camera_for_pose(DemoPoseId::P6TrackingMotion, set, f);
        let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, set, f, true);
        let mesh_frame = dw.build_frame(&suite.kit.registry, &dyn_p);
        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: cam,
            meshes: Some(&mesh_frame),
            sky: spec.sky,
            fog_density: spec.fog_density,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            time_secs: f as f32 / 60.0,
            reset_history: f == 0,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
        scene.post.bloom_intensity = 0.0;
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);

        let Some(res) = r.read_resolved(&ctx.device, &ctx.queue) else {
            continue;
        };
        let cur_luma: Vec<f32> = res.color.iter().map(|&p| luminance(p).max(0.0)).collect();
        if let (Some(prev), Some(dn)) = (&prev_luma, r.read_denoise_state(&ctx.device, &ctx.queue))
            && let Some(reproj) = dn.reprojection.as_deref()
            && f >= 4
        {
            let mut deltas = Vec::new();
            for (idx, rp) in reproj.iter().enumerate() {
                // rp = (prev_x, prev_y, accepted_weight_sum, tap_mask); exclude disoccluded pixels.
                if rp[2] >= 0.5 && rp[0] >= 0.0 && rp[1] >= 0.0 {
                    let px = (rp[0].floor() as u32).min(size.0 - 1);
                    let py = (rp[1].floor() as u32).min(size.1 - 1);
                    let p_val = prev[(py * size.0 + px) as usize];
                    let c_val = cur_luma[idx];
                    let denom = p_val.max(c_val);
                    if denom > 1.0e-3 {
                        deltas.push((c_val - p_val).abs() / denom);
                    }
                }
            }
            if !deltas.is_empty() {
                deltas.sort_by(f32::total_cmp);
                frame_medians.push(deltas[deltas.len() / 2]);
            }
        }
        prev_luma = Some(cur_luma);
    }
    if frame_medians.is_empty() {
        return 0.0;
    }
    frame_medians.sort_by(f32::total_cmp);
    frame_medians[frame_medians.len() / 2]
}

#[allow(clippy::too_many_arguments)]
fn run_ref_comparison(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    pid: DemoPoseId,
    size: (u32, u32),
    crop: RefCrop,
    spp: u32,
    gpu_frames: u32,
    ev100: f32,
    threads: usize,
    out_dir: Option<&Path>,
    written_files: &mut Vec<String>,
) -> Result<(f32, f32, f32), String> {
    let spec = suite.pose_spec(pid, set);
    let dw = suite.world_for(spec.world_kind);
    let dyn_p = suite.dynamic_placements_for_pose(pid, set, 0, true);
    let frame = dw.build_frame(&suite.kit.registry, &dyn_p);

    let pose = RefPose {
        world: &dw.world,
        cells: &dw.cells,
        meshes: Some(&frame),
        registry: &suite.kit.registry,
        camera: spec.camera,
        sky: spec.sky,
        dynamic_lights: &spec.dynamic_lights,
        light_color: dw.light_color,
        time_secs: 0.0,
    };
    let (eq, sun) = capture_sky_and_sun_gpu(ctx, &spec.sky, 0.0, None)?;
    let units = EngineUnits { light_profiles: dw.light_profiles.clone(), ..EngineUnits::default() };
    let tr = ref_scene_from_pose_with_sun(&pose, RefEnvironment::Equirect(eq), sun, &units)?;
    let ref_img = render_reference(
        &tr.scene,
        &RefCamera::new(spec.camera, size.0, size.1),
        crop,
        &RefConfig { spp, max_bounces: 6, primary_range: GPU_PRIMARY_RANGE, threads, ..RefConfig::default() },
    )?;
    let gpu = render_gpu_linear_with(
        ctx,
        &pose,
        &GpuCompareConfig { size, quality: RayQuality::High, ev100, frames: gpu_frames, denoise: Denoise::Filtered },
        &dw.light_profiles,
        None,
    )?;

    let mut gpu_crop = Vec::with_capacity((crop.w * crop.h) as usize);
    for row in 0..crop.h {
        let off = ((crop.y + row) * gpu.width + crop.x) as usize;
        gpu_crop.extend_from_slice(&gpu.radiance[off..off + crop.w as usize]);
    }
    let (valid, _) = build_valid_mask(&ref_img, &gpu.radiance, &gpu.saturated, &gpu.gbuffer);
    let regions = [("center".to_string(), RefCrop { x: crop.w / 4, y: crop.h / 4, w: crop.w / 2, h: crop.h / 2 })];
    let rep = compare(
        &CompareInput {
            width: crop.w,
            height: crop.h,
            test: &gpu_crop,
            reference: &ref_img.radiance,
            ref_variance: Some(&ref_img.variance),
            valid: &valid,
        },
        gpu.pre_exposure,
        &regions,
        None,
    );
    if let Some(dir) = out_dir {
        let fname = format!("{}_compare.png", pid.name());
        write_side_by_side_png(&dir.join(&fname), crop.w, crop.h, &gpu_crop, &ref_img.radiance, gpu.pre_exposure)?;
        written_files.push(fname);
    }
    let win_err = rep.regions.first().map_or(0.0, |r| (r.ratio - 1.0).abs() as f32);
    Ok((rep.mare as f32, rep.ssim as f32, win_err))
}

#[allow(clippy::too_many_arguments)]
fn run_contact_ref_check(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    size: (u32, u32),
    crop: RefCrop,
    spp: u32,
    gpu_frames: u32,
    threads: usize,
    out_dir: Option<&Path>,
    written_files: &mut Vec<String>,
) -> Result<f32, String> {
    let spec = suite.pose_spec(DemoPoseId::P9ContactBox, set);
    let dw = suite.world_for(spec.world_kind);
    let frame = dw.build_frame(&suite.kit.registry, &[]);
    let pose = RefPose {
        world: &dw.world,
        cells: &dw.cells,
        meshes: Some(&frame),
        registry: &suite.kit.registry,
        camera: spec.camera,
        sky: spec.sky,
        dynamic_lights: &spec.dynamic_lights,
        light_color: dw.light_color,
        time_secs: 0.0,
    };
    let (eq, sun) = capture_sky_and_sun_gpu(ctx, &spec.sky, 0.0, None)?;
    let units = EngineUnits { light_profiles: dw.light_profiles.clone(), ..EngineUnits::default() };
    let tr = ref_scene_from_pose_with_sun(&pose, RefEnvironment::Equirect(eq), sun, &units)?;
    let ref_img = render_reference(
        &tr.scene,
        &RefCamera::new(spec.camera, size.0, size.1),
        crop,
        &RefConfig { spp, max_bounces: 4, primary_range: GPU_PRIMARY_RANGE, threads, ..RefConfig::default() },
    )?;
    let gpu = render_gpu_linear_with(
        ctx,
        &pose,
        &GpuCompareConfig {
            size,
            quality: RayQuality::High,
            ev100: 12.0,
            frames: gpu_frames,
            denoise: Denoise::Filtered,
        },
        &dw.light_profiles,
        None,
    )?;
    let mut gpu_crop = Vec::with_capacity((crop.w * crop.h) as usize);
    for row in 0..crop.h {
        let off = ((crop.y + row) * gpu.width + crop.x) as usize;
        gpu_crop.extend_from_slice(&gpu.radiance[off..off + crop.w as usize]);
    }
    let (valid, _) = build_valid_mask(&ref_img, &gpu.radiance, &gpu.saturated, &gpu.gbuffer);
    // Floor contact seam directly below the 0.15-cell box base (`y ~ 0.56 * h`) vs open shaded floor.
    let regions = [
        (
            "under_box".to_string(),
            RefCrop {
                x: (crop.w * 40 / 100).min(crop.w.saturating_sub(8)),
                y: (crop.h * 54 / 100).min(crop.h.saturating_sub(4)),
                w: (crop.w * 18 / 100).max(6),
                h: (crop.h * 8 / 100).max(4),
            },
        ),
        (
            "open_floor".to_string(),
            RefCrop {
                x: 4,
                y: (crop.h * 76 / 100).min(crop.h.saturating_sub(6)),
                w: (crop.w * 20 / 100).max(8),
                h: (crop.h * 18 / 100).max(4),
            },
        ),
    ];
    let rep = compare(
        &CompareInput {
            width: crop.w,
            height: crop.h,
            test: &gpu_crop,
            reference: &ref_img.radiance,
            ref_variance: Some(&ref_img.variance),
            valid: &valid,
        },
        gpu.pre_exposure,
        &regions,
        Some((0, 1)),
    );
    if let Some(dir) = out_dir {
        let fname = "p9_contact_compare.png".to_string();
        write_side_by_side_png(&dir.join(&fname), crop.w, crop.h, &gpu_crop, &ref_img.radiance, gpu.pre_exposure)?;
        written_files.push(fname);
    }
    Ok(rep.contact_error.unwrap_or(1.0) as f32)
}

fn measure_ground_autocorrelation(ctx: &GpuContext, suite: &DemoSuite, set: DemoSet, size: (u32, u32)) -> (f32, f32) {
    let spec = suite.pose_spec(DemoPoseId::P1ExteriorWide, set);
    let dw = suite.world_for(spec.world_kind);
    let courtyard = dw.courtyard_patch.expect("courtyard");
    let frame = dw.build_frame(&suite.kit.registry, &[]);

    let mut r = make_renderer(
        ctx,
        size,
        ShadingModel::Physical,
        RayQuality::High,
        UpscaleMode::Bilinear,
        QualityPreset::NativeAA,
        Denoise::Raw,
        DebugView::Albedo,
    );
    upload_world(ctx, &mut r, dw, &suite.kit.registry);
    let mut scene = FrameScene {
        world: Some(&dw.world),
        camera: spec.camera,
        meshes: Some(&frame),
        sky: spec.sky,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    scene.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
    let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let Some(gb) = r.read_gbuffer(&ctx.device, &ctx.queue) else {
        return (0.0, 1.0);
    };

    // Choose a far floor row in the lower half with the most floor pixels, project each pixel's
    // world Y coordinate along the row, bin into 0.5-cell uniform buckets, and compute normalised
    // autocorrelation across lags 1..=16 cells.
    let floor_id = crate::GBufferSample::SURF_FLOOR;
    let mut best_row = size.1 * 3 / 5;
    let mut best_cnt = 0usize;
    for y in (size.1 / 2)..(size.1 * 3 / 4) {
        let off = (y * size.0) as usize;
        let cnt = gb.samples[off..off + size.0 as usize].iter().filter(|s| s.surf == floor_id).count();
        if cnt > best_cnt {
            best_cnt = cnt;
            best_row = y;
        }
    }

    let step = 0.5f32;
    let bins = ((COURTYARD_H as f32) / step).ceil() as usize;
    let mut sum = vec![0.0f64; bins];
    let mut cnt = vec![0u32; bins];
    let row_off = (best_row * size.0) as usize;
    let rgba_px = rgba.as_chunks::<4>().0;
    for x in 0..size.0 as usize {
        let s = &gb.samples[row_off + x];
        if s.surf != floor_id || !courtyard.contains(s.cell) {
            continue;
        }
        let (_, cy) = courtyard.xy(s.cell);
        let wy = cy as f32 + s.pos[1];
        let b = ((wy / step).floor() as isize).clamp(0, bins as isize - 1) as usize;
        let px = rgba_px[row_off + x];
        let y_lin = luminance([
            srgb_to_linear(px[0] as f32 / 255.0),
            srgb_to_linear(px[1] as f32 / 255.0),
            srgb_to_linear(px[2] as f32 / 255.0),
        ]);
        sum[b] += f64::from(y_lin);
        cnt[b] += 1;
    }

    let vals: Vec<Option<f64>> = (0..bins).map(|i| (cnt[i] > 0).then(|| sum[i] / f64::from(cnt[i]))).collect();
    let populated: Vec<f64> = vals.iter().flatten().copied().collect();
    if populated.len() < 6 {
        return (0.0, 1.0);
    }
    let mean = populated.iter().sum::<f64>() / populated.len() as f64;
    let var = populated.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / populated.len() as f64;
    if var <= 1.0e-12 {
        return (0.0, 1.0);
    }

    let mut max_corr = 0.0f32;
    let mut max_lag = 1.0f32;
    let lag_min = (1.0 / step).round() as usize;
    let lag_max = ((16.0 / step).round() as usize).min(bins.saturating_sub(2));
    for lag in lag_min..=lag_max {
        let mut acc = 0.0f64;
        let mut pairs = 0u64;
        for i in 0..(bins - lag) {
            if let (Some(a), Some(b)) = (vals[i], vals[i + lag]) {
                acc += (a - mean) * (b - mean);
                pairs += 1;
            }
        }
        if pairs >= 4 {
            let r_val = (acc / (pairs as f64 * var)) as f32;
            if r_val > max_corr {
                max_corr = r_val;
                max_lag = lag as f32 * step;
            }
        }
    }
    (max_corr, max_lag)
}

#[allow(clippy::too_many_arguments)]
fn measure_p3_hf_ratio(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    size: (u32, u32),
    crop: RefCrop,
    spp: u32,
    gpu_frames: u32,
    threads: usize,
) -> Result<f32, String> {
    let spec = suite.pose_spec(DemoPoseId::P3BrickGrazing, set);
    let dw = suite.world_for(spec.world_kind);
    let frame = dw.build_frame(&suite.kit.registry, &[]);
    let pose = RefPose {
        world: &dw.world,
        cells: &dw.cells,
        meshes: Some(&frame),
        registry: &suite.kit.registry,
        camera: spec.camera,
        sky: spec.sky,
        dynamic_lights: &spec.dynamic_lights,
        light_color: dw.light_color,
        time_secs: 0.0,
    };
    let (eq, sun) = capture_sky_and_sun_gpu(ctx, &spec.sky, 0.0, None)?;
    let tr = ref_scene_from_pose_with_sun(&pose, RefEnvironment::Equirect(eq), sun, &EngineUnits::default())?;
    let ref_img = render_reference(
        &tr.scene,
        &RefCamera::new(spec.camera, size.0, size.1),
        crop,
        &RefConfig { spp, max_bounces: 4, primary_range: GPU_PRIMARY_RANGE, threads, ..RefConfig::default() },
    )?;
    let gpu = render_gpu_linear_with(
        ctx,
        &pose,
        &GpuCompareConfig {
            size,
            quality: RayQuality::High,
            ev100: 13.0,
            frames: gpu_frames,
            denoise: Denoise::Filtered,
        },
        &dw.light_profiles,
        None,
    )?;
    let mut gpu_crop = Vec::with_capacity((crop.w * crop.h) as usize);
    for row in 0..crop.h {
        let off = ((crop.y + row) * gpu.width + crop.x) as usize;
        gpu_crop.extend_from_slice(&gpu.radiance[off..off + crop.w as usize]);
    }
    let (valid, _) = build_valid_mask(&ref_img, &gpu.radiance, &gpu.saturated, &gpu.gbuffer);
    let rep = compare(
        &CompareInput {
            width: crop.w,
            height: crop.h,
            test: &gpu_crop,
            reference: &ref_img.radiance,
            ref_variance: Some(&ref_img.variance),
            valid: &valid,
        },
        gpu.pre_exposure,
        &[],
        None,
    );
    Ok(rep.hf_ratio as f32)
}

fn measure_p1_upscale_quality(
    ctx: &GpuContext,
    suite: &DemoSuite,
    set: DemoSet,
    size: (u32, u32),
    warmup: u32,
) -> (f32, f32) {
    let spec = suite.pose_spec(DemoPoseId::P1ExteriorWide, set);
    let dw = suite.world_for(spec.world_kind);
    let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P1ExteriorWide, set, 0, true);
    let frame = dw.build_frame(&suite.kit.registry, &dyn_p);

    let run_mode = |mode: UpscaleMode, preset: QualityPreset| -> (Vec<u8>, Option<Vec<crate::GBufferSample>>) {
        let mut r = make_renderer(
            ctx,
            size,
            ShadingModel::Physical,
            RayQuality::High,
            mode,
            preset,
            Denoise::Filtered,
            DebugView::None,
        );
        upload_world(ctx, &mut r, dw, &suite.kit.registry);
        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: spec.camera,
            meshes: Some(&frame),
            sky: spec.sky,
            fog_density: spec.fog_density,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Manual { ev100: 13.5 };
        scene.post.bloom_intensity = 0.0;
        let mut rgba = Vec::new();
        for f in 0..warmup.max(48) {
            scene.reset_history = f == 0;
            let (b, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            rgba = b;
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).map(|g| g.samples);
        (rgba, gb)
    };

    let (native_rgba, native_gb) = run_mode(UpscaleMode::TsrRcas, QualityPreset::NativeAA);
    let (perf_rgba, _) = run_mode(UpscaleMode::TsrRcas, QualityPreset::Performance);

    let to_rgb = |rgba: &[u8]| -> Vec<[f32; 3]> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                [
                    srgb_to_linear(p[0] as f32 / 255.0),
                    srgb_to_linear(p[1] as f32 / 255.0),
                    srgb_to_linear(p[2] as f32 / 255.0),
                ]
            })
            .collect()
    };
    let to_disp_y = |rgba: &[u8]| -> Vec<f32> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| 0.2126 * (p[0] as f32 / 255.0) + 0.7152 * (p[1] as f32 / 255.0) + 0.0722 * (p[2] as f32 / 255.0))
            .collect()
    };
    let nat_rgb = to_rgb(&native_rgba);
    let perf_rgb = to_rgb(&perf_rgba);
    let nat_y = to_disp_y(&native_rgba);
    let perf_y = to_disp_y(&perf_rgba);
    let valid = vec![true; (size.0 * size.1) as usize];
    let ssim = ssim_tonemapped(
        &CompareInput {
            width: size.0,
            height: size.1,
            test: &perf_rgb,
            reference: &nat_rgb,
            ref_variance: None,
            valid: &valid,
        },
        1.0,
    ) as f32;

    // Sky silhouette overshoot: on pixels within 2 px of a `SURF_SKY`/miss boundary in the native
    // G-buffer (matching 2x Performance's traced-pixel footprint), check how far `perf` display
    // luminance exceeds the native 5x5 neighbourhood bounds relative to the local step height.
    let sky_id = GPU_SURF_SKY;
    let miss_id = crate::GBufferSample::SURF_MISS;
    let is_sky_surf = |s: u32| s == sky_id || s == miss_id || s == 1;
    let mut max_over = 0.0f32;
    if let Some(gb) = native_gb {
        let (w, h) = (size.0 as usize, size.1 as usize);
        for y in 2..(h.saturating_sub(2)) {
            for x in 2..(w.saturating_sub(2)) {
                let mut has_sky = false;
                let mut has_solid = false;
                let mut hi = 0.0f32;
                let mut lo = f32::MAX;
                for dy in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let ny = (y as isize + dy) as usize;
                        let nx = (x as isize + dx) as usize;
                        let nidx = ny * w + nx;
                        if is_sky_surf(gb[nidx].surf) {
                            has_sky = true;
                        } else {
                            has_solid = true;
                        }
                        let l = nat_y[nidx];
                        hi = hi.max(l);
                        lo = lo.min(l);
                    }
                }
                let span = hi - lo;
                if has_sky && has_solid && span >= 0.12 {
                    let pl = perf_y[y * w + x];
                    let over = ((pl - hi).max(0.0) / span).max((lo - pl).max(0.0) / span);
                    max_over = max_over.max(over);
                }
            }
        }
    }
    (ssim, max_over)
}

fn measure_surface_checks(ctx: &GpuContext, suite: &DemoSuite, set: DemoSet, size: (u32, u32)) -> (f32, f32, f32) {
    let spec_p4 = suite.pose_spec(DemoPoseId::P4CalibrationChrome, set);
    let dw = suite.world_for(spec_p4.world_kind);
    let frame = dw.build_frame(&suite.kit.registry, &[]);

    let render_lin = |reg: &AssetRegistry, spec: &DemoPoseSpec, ev: f32| -> Vec<[f32; 3]> {
        let f = dw.build_frame(reg, &[]);
        let mut r = make_renderer(
            ctx,
            size,
            ShadingModel::Physical,
            RayQuality::High,
            UpscaleMode::Bilinear,
            QualityPreset::NativeAA,
            Denoise::Filtered,
            DebugView::None,
        );
        upload_world(ctx, &mut r, dw, reg);
        let mut scene = FrameScene {
            world: Some(&dw.world),
            camera: spec.camera,
            meshes: Some(&f),
            sky: spec.sky,
            fog_density: 0.0,
            dynamic_lights: &spec.dynamic_lights,
            light_color: dw.light_color,
            ..FrameScene::default()
        };
        scene.post.exposure_mode = ExposureMode::Manual { ev100: ev };
        scene.post.bloom_intensity = 0.0;
        for k in 0..12u32 {
            scene.reset_history = k == 0;
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let p_exp = ev100_to_exposure(ev);
        r.read_resolved(&ctx.device, &ctx.queue)
            .map(|rb| rb.color.iter().map(|&p| [p[0] / p_exp, p[1] / p_exp, p[2] / p_exp]).collect())
            .unwrap_or_else(|| vec![[0.0; 3]; (size.0 * size.1) as usize])
    };

    let p4_lin = render_lin(&suite.kit.registry, &spec_p4, 8.0);
    let _ = frame;

    // Project camera rays analytically in interior patch Cartesian coords to locate direct pixels
    // on the calibration chart and chrome-sphere pixels whose mirror reflection hits the chart.
    let geom = suite.p4_board_and_sphere_geometry();
    let interior = dw.interior_patch.expect("interior");
    let (cam_cx, cam_cy) = interior.xy(spec_p4.camera.cell);
    let cam_o = [
        cam_cx as f32 + spec_p4.camera.pos[0],
        cam_cy as f32 + spec_p4.camera.pos[1],
        spec_p4.camera.pos[2],
    ];
    let (fwd, right, up) = camera_basis(spec_p4.camera);
    let tan_half = (spec_p4.camera.fov_y * 0.5).tan();
    let aspect = size.0 as f32 / size.1 as f32;

    let mut direct_sum = [0.0f64; 3];
    let mut direct_n = 0u64;
    let mut refl_sum = [0.0f64; 3];
    let mut refl_n = 0u64;

    for y in 0..size.1 {
        let sy = (1.0 - 2.0 * (y as f32 + 0.5) / size.1 as f32) * tan_half;
        for x in 0..size.0 {
            let sx = (2.0 * (x as f32 + 0.5) / size.0 as f32 - 1.0) * tan_half * aspect;
            let d = normalize3([
                fwd[0] + right[0] * sx + up[0] * sy,
                fwd[1] + right[1] * sx + up[1] * sy,
                fwd[2] + right[2] * sx + up[2] * sy,
            ]);
            let px = p4_lin[(y * size.0 + x) as usize];

            // Test sphere first (foreground).
            if let Some((t_s, n_s)) = ray_sphere(cam_o, d, geom.sphere_centre, geom.sphere_radius) {
                let hit_s = [cam_o[0] + d[0] * t_s, cam_o[1] + d[1] * t_s, cam_o[2] + d[2] * t_s];
                let nd = d[0] * n_s[0] + d[1] * n_s[1] + d[2] * n_s[2];
                let rdir = normalize3([d[0] - 2.0 * nd * n_s[0], d[1] - 2.0 * nd * n_s[1], d[2] - 2.0 * nd * n_s[2]]);
                if ray_hits_chart(hit_s, rdir, &geom) {
                    refl_sum[0] += f64::from(px[0]);
                    refl_sum[1] += f64::from(px[1]);
                    refl_sum[2] += f64::from(px[2]);
                    refl_n += 1;
                }
            } else if ray_hits_chart(cam_o, d, &geom) {
                direct_sum[0] += f64::from(px[0]);
                direct_sum[1] += f64::from(px[1]);
                direct_sum[2] += f64::from(px[2]);
                direct_n += 1;
            }
        }
    }

    let chrom = |s: [f64; 3]| -> [f32; 3] {
        let tot = (s[0] + s[1] + s[2]).max(1.0e-9);
        [(s[0] / tot) as f32, (s[1] / tot) as f32, (s[2] / tot) as f32]
    };
    let chrom_err = if direct_n > 0 && refl_n > 0 {
        let cd = chrom(direct_sum);
        let cr = chrom(refl_sum);
        ((cd[0] - cr[0]).abs() + (cd[1] - cr[1]).abs() + (cd[2] - cr[2]).abs()) * 0.5
    } else {
        0.0
    };

    // Maps forced off comparison on P3 (brick override maps) and P4 (mesh/override maps).
    let spec_p3 = suite.pose_spec(DemoPoseId::P3BrickGrazing, set);
    let p3_lin = render_lin(&suite.kit.registry, &spec_p3, 13.0);

    let mut flat_reg = suite.kit.registry.clone();
    // Neutralise overrides and mesh texture layers to flat grey so normal/ORM/albedo maps are off.
    let flat_ov = {
        let alb = AtlasImage { width: 4, height: 4, rgba: [128, 128, 128, 255].repeat(16) };
        let orm = AtlasImage { width: 4, height: 4, rgba: [255, 200, 0, 255].repeat(16) };
        let mut o = MaterialOverride::new(alb);
        o.orm = Some(orm);
        o
    };
    for slot in [
        MAT_GRAVEL,
        MAT_BRICK_A,
        MAT_BRICK_B,
        MAT_OAK,
        MAT_PATH,
        MAT_INTERIOR_WALL,
        MAT_INTERIOR_CEIL,
    ] {
        let _ = flat_reg.set_material_override(slot, flat_ov.clone());
    }
    let flat_std: std::sync::Arc<[u8]> = vec![128u8; 256 * 256 * 4].into();
    let flat_lg: std::sync::Arc<[u8]> = vec![128u8; 1024 * 1024 * 4].into();
    let flat_hg: std::sync::Arc<[u8]> = vec![128u8; 2048 * 2048 * 4].into();
    for l in &mut flat_reg.mesh_textures {
        *l = flat_std.clone();
    }
    for l in &mut flat_reg.large_mesh_textures {
        *l = flat_lg.clone();
    }
    for l in &mut flat_reg.huge_mesh_textures {
        *l = flat_hg.clone();
    }
    let p3_off = render_lin(&flat_reg, &spec_p3, 13.0);
    let p4_off = render_lin(&flat_reg, &spec_p4, 8.0);

    let rel_mae = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f32 {
        let mut diff = 0.0f64;
        let mut mag = 0.0f64;
        for (pa, pb) in a.iter().zip(b) {
            diff += f64::from((luminance(*pa) - luminance(*pb)).abs());
            mag += f64::from(luminance(*pa).max(1.0e-5));
        }
        (diff / mag.max(1.0e-6)) as f32
    };
    (chrom_err, rel_mae(&p3_lin, &p3_off), rel_mae(&p4_lin, &p4_off))
}

fn measure_p6_ghost_clearing(ctx: &GpuContext, suite: &DemoSuite, set: DemoSet, size: (u32, u32)) -> (u32, u32) {
    // Measure how many frames the newly vacated region behind the moving cart/creature takes to
    // settle within 10% of the static settled image at the end of a motion sweep under physical
    // TSR (Performance), comparing per-object motion vectors on vs off.
    let spec = suite.pose_spec(DemoPoseId::P6TrackingMotion, set);
    let dw = suite.world_for(spec.world_kind);
    let cam = suite.camera_for_pose(DemoPoseId::P6TrackingMotion, set, 12);
    let out_size = (size.0 * 2, size.1 * 2);
    let sweep_end = 16u32;

    let rgba_luma = |rgba: &[u8]| -> Vec<f32> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                luminance([
                    srgb_to_linear(p[0] as f32 / 255.0),
                    srgb_to_linear(p[1] as f32 / 255.0),
                    srgb_to_linear(p[2] as f32 / 255.0),
                ])
            })
            .collect()
    };

    // Static reference with the cart/creature settled at `sweep_end` (matching physical shadows at
    // `sweep_end` without any temporal motion ghosting).
    let end_dyn = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, set, sweep_end * 2, false);
    let end_frame = dw.build_frame(&suite.kit.registry, &end_dyn);
    let mut r_stat = make_renderer(
        ctx,
        out_size,
        ShadingModel::Physical,
        RayQuality::High,
        UpscaleMode::TsrRcas,
        QualityPreset::Performance,
        Denoise::Filtered,
        DebugView::None,
    );
    upload_world(ctx, &mut r_stat, dw, &suite.kit.registry);
    let mut s_stat = FrameScene {
        world: Some(&dw.world),
        camera: cam,
        meshes: Some(&end_frame),
        sky: spec.sky,
        fog_density: spec.fog_density,
        dynamic_lights: &spec.dynamic_lights,
        light_color: dw.light_color,
        ..FrameScene::default()
    };
    s_stat.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
    s_stat.post.bloom_intensity = 0.0;
    let mut bg_rgba = Vec::new();
    for k in 0..24u32 {
        s_stat.reset_history = k == 0;
        let (b, _, _) = r_stat.render_to_rgba8(&ctx.device, &ctx.queue, &s_stat);
        bg_rgba = b;
    }
    let bg_luma = rgba_luma(&bg_rgba);
    let end_gb = r_stat.read_gbuffer(&ctx.device, &ctx.queue);

    let run_settle = |object_motion: bool| -> u32 {
        let mut r = make_renderer(
            ctx,
            out_size,
            ShadingModel::Physical,
            RayQuality::High,
            UpscaleMode::TsrRcas,
            QualityPreset::Performance,
            Denoise::Filtered,
            DebugView::None,
        );
        upload_world(ctx, &mut r, dw, &suite.kit.registry);

        // Move the cart/creature smoothly across frames `0..=sweep_end` so TSR builds real motion
        // history, collecting the trail of traced pixels recently vacated right behind them.
        let tr_size = r.render_size();
        let mut trail_traced = vec![false; (tr_size.0 * tr_size.1) as usize];
        let mut last_rgba = Vec::new();
        for f in 0..=sweep_end {
            let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, set, f * 2, object_motion);
            let frame = dw.build_frame(&suite.kit.registry, &dyn_p);
            let mut sc = FrameScene {
                world: Some(&dw.world),
                camera: cam,
                meshes: Some(&frame),
                sky: spec.sky,
                fog_density: spec.fog_density,
                dynamic_lights: &spec.dynamic_lights,
                light_color: dw.light_color,
                reset_history: f == 0,
                ..FrameScene::default()
            };
            sc.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
            sc.post.bloom_intensity = 0.0;
            let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &sc);
            last_rgba = rgba;
            if f >= sweep_end.saturating_sub(4)
                && f < sweep_end
                && let Some(gb) = r.read_gbuffer(&ctx.device, &ctx.queue)
            {
                for (i, s) in gb.samples.iter().enumerate() {
                    if s.surf == crate::GBufferSample::SURF_MESH {
                        trail_traced[i] = true;
                    }
                }
            }
        }
        // Keep only vacated pixels (occupied during recent sweep frames, not mesh at `sweep_end`).
        if let Some(egb) = &end_gb {
            for (i, s) in egb.samples.iter().enumerate() {
                if s.surf == crate::GBufferSample::SURF_MESH {
                    trail_traced[i] = false;
                }
            }
        }
        if !trail_traced.iter().any(|&v| v) || bg_luma.is_empty() {
            return 1;
        }

        let trail_err = |rgba: &[u8]| -> f64 {
            let cur_luma = rgba_luma(rgba);
            let mut err_sum = 0.0f64;
            let mut n = 0u64;
            for oy in 0..out_size.1 {
                let ty = (oy * tr_size.1 / out_size.1).min(tr_size.1 - 1);
                for ox in 0..out_size.0 {
                    let tx = (ox * tr_size.0 / out_size.0).min(tr_size.0 - 1);
                    let tidx = (ty * tr_size.0 + tx) as usize;
                    if trail_traced[tidx] {
                        let oidx = (oy * out_size.0 + ox) as usize;
                        if bg_luma[oidx] > 1.0e-3 {
                            err_sum += f64::from((cur_luma[oidx] - bg_luma[oidx]).abs() / bg_luma[oidx]);
                            n += 1;
                        }
                    }
                }
            }
            if n == 0 { 0.0 } else { err_sum / n as f64 }
        };

        if trail_err(&last_rgba) <= 0.10 {
            return 1;
        }
        for step in 2..=24u32 {
            let mut sc = FrameScene {
                world: Some(&dw.world),
                camera: cam,
                meshes: Some(&end_frame),
                sky: spec.sky,
                fog_density: spec.fog_density,
                dynamic_lights: &spec.dynamic_lights,
                light_color: dw.light_color,
                reset_history: false,
                ..FrameScene::default()
            };
            sc.post.exposure_mode = ExposureMode::Manual { ev100: 13.0 };
            sc.post.bloom_intensity = 0.0;
            let (rgba, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &sc);
            if trail_err(&rgba) <= 0.10 {
                return step;
            }
        }
        24
    };

    (run_settle(true), run_settle(false))
}

fn measure_demo_parity(ctx: &GpuContext, suite: &DemoSuite, set: DemoSet, size: (u32, u32)) -> (f64, f64) {
    let spec = suite.pose_spec(DemoPoseId::P1ExteriorWide, set);
    let dw = suite.world_for(spec.world_kind);
    let dyn_p = suite.dynamic_placements_for_pose(DemoPoseId::P1ExteriorWide, set, 0, true);
    let frame = dw.build_frame(&suite.kit.registry, &dyn_p);
    let parity_meshes = ParityMeshes {
        frame: &frame,
        textures: &suite.kit.registry.mesh_textures,
        large_textures: &suite.kit.registry.large_mesh_textures,
    };

    let run = |shading: ShadingModel, range: f32| -> f64 {
        let mut r = make_renderer(
            ctx,
            size,
            shading,
            RayQuality::High,
            UpscaleMode::Bilinear,
            QualityPreset::NativeAA,
            Denoise::Raw,
            DebugView::None,
        );
        upload_world(ctx, &mut r, dw, &suite.kit.registry);
        let rep =
            r.check_cpu_gpu_parity_with_meshes(&ctx.device, &ctx.queue, &dw.world, spec.camera, &parity_meshes, range);
        rep.agreement_ratio * 100.0
    };
    (run(ShadingModel::Physical, PHYSICAL_PRIMARY_RANGE), run(ShadingModel::Stylised, PARITY_RANGE))
}

fn measure_leak_room_ratio(
    ctx: &GpuContext,
    suite: &DemoSuite,
    spp: u32,
    gpu_frames: u32,
    threads: usize,
) -> Result<(f32, f32), String> {
    let dw = &suite.leak_room;
    let frame = dw.build_frame(&suite.kit.registry, &[]);
    let size = (96u32, 64u32);
    let crop = RefCrop { x: 16, y: 16, w: 64, h: 32 };
    let units = EngineUnits { light_profiles: dw.light_profiles.clone(), ..EngineUnits::default() };

    let eval_side = |x_pos: f32| -> Result<(f32, f32), String> {
        let cam = Camera {
            cell: 0,
            pos: [x_pos, 0.50, 0.72],
            yaw: FRAC_PI_2,
            pitch: -1.35,
            fov_y: 36.0_f32.to_radians(),
            ..Camera::default()
        };
        let pose = RefPose {
            world: &dw.world,
            cells: &dw.cells,
            meshes: Some(&frame),
            registry: &suite.kit.registry,
            camera: cam,
            sky: dw.world.meta.sky,
            dynamic_lights: &dw.dynamic_lights,
            light_color: dw.light_color,
            time_secs: 0.0,
        };
        let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units)?;
        let ref_img = render_reference(
            &tr.scene,
            &RefCamera::new(cam, size.0, size.1),
            crop,
            &RefConfig { spp, max_bounces: 6, primary_range: GPU_PRIMARY_RANGE, threads, ..RefConfig::default() },
        )?;
        let ref_mean = (ref_img.radiance.iter().map(|&c| f64::from(luminance(c))).sum::<f64>()
            / ref_img.radiance.len() as f64) as f32;
        let gpu = render_gpu_linear_with(
            ctx,
            &pose,
            &GpuCompareConfig {
                size,
                quality: RayQuality::High,
                ev100: 8.0,
                frames: gpu_frames,
                denoise: Denoise::Filtered,
            },
            &dw.light_profiles,
            None,
        )?;
        let mut g_sum = 0.0f64;
        for row in 0..crop.h {
            let off = ((crop.y + row) * gpu.width + crop.x) as usize;
            for &c in &gpu.radiance[off..off + crop.w as usize] {
                g_sum += f64::from(luminance(c));
            }
        }
        Ok(((g_sum / f64::from(crop.w * crop.h)) as f32, ref_mean))
    };

    let (gpu_lit, ref_lit) = eval_side(0.22)?;
    let (gpu_dark, ref_dark) = eval_side(0.78)?;
    Ok((gpu_dark / gpu_lit.max(1.0e-6), ref_dark / ref_lit.max(1.0e-6)))
}

fn camera_basis(cam: Camera) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = cam.yaw.sin_cos();
    let (sp, cp) = cam.pitch.sin_cos();
    let fwd = [cy * cp, sy * cp, sp];
    let right = normalize3([sy, -cy, 0.0]);
    let up = normalize3([
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ]);
    (fwd, right, up)
}

fn ray_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: f32) -> Option<(f32, [f32; 3])> {
    let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
    let b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
    let disc = b * b - (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r * r);
    if disc <= 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t <= 1.0e-4 {
        return None;
    }
    let hit = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    Some((t, normalize3([hit[0] - c[0], hit[1] - c[1], hit[2] - c[2]])))
}

fn ray_hits_chart(o: [f32; 3], d: [f32; 3], g: &P4BoardSphereGeom) -> bool {
    if d[0] >= -1.0e-5 {
        return false;
    }
    let t = (g.board_x - o[0]) / d[0];
    if t <= 1.0e-4 {
        return false;
    }
    let y = o[1] + d[1] * t;
    let z = o[2] + d[2] * t;
    y >= g.chart_y_range[0] && y <= g.chart_y_range[1] && z >= g.chart_z_range[0] && z <= g.chart_z_range[1]
}

fn write_rgba_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| format!("PNG header error: {e}"))?;
        writer.write_image_data(rgba).map_err(|e| format!("PNG write error: {e}"))?;
    }
    std::fs::write(path, buf).map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

/// Write a side-by-side 3-panel PNG (`GPU | CPU Reference | Relative Error Heatmap`) using
/// Reinhard-on-luminance preview tone mapping for both linear radiance buffers.
fn write_side_by_side_png(
    path: &Path,
    w: u32,
    h: u32,
    gpu: &[[f32; 3]],
    reference: &[[f32; 3]],
    pre_exposure: f32,
) -> Result<(), String> {
    let out_w = w * 3;
    let mut rgba = vec![255u8; (out_w * h * 4) as usize];
    let tonemap = |c: [f32; 3]| -> [u8; 3] {
        let y = luminance(c).max(0.0) * pre_exposure;
        let scale = if y > 1.0e-8 { (y / (1.0 + y)) / y } else { 0.0 };
        let r = linear_to_srgb((c[0] * pre_exposure * scale).clamp(0.0, 1.0));
        let g = linear_to_srgb((c[1] * pre_exposure * scale).clamp(0.0, 1.0));
        let b = linear_to_srgb((c[2] * pre_exposure * scale).clamp(0.0, 1.0));
        [(r * 255.0).round() as u8, (g * 255.0).round() as u8, (b * 255.0).round() as u8]
    };
    let mean_ref_y =
        (reference.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / reference.len().max(1) as f64) as f32;
    let eps = (0.01 * mean_ref_y).max(1.0e-5);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let g_px = tonemap(gpu[idx]);
            let r_px = tonemap(reference[idx]);
            let rel =
                ((luminance(gpu[idx]) - luminance(reference[idx])).abs() / (luminance(reference[idx]) + eps) / 0.5)
                    .clamp(0.0, 1.0);
            let d_v = (rel * 255.0).round() as u8;
            let d_px = [d_v, d_v, d_v];
            for (panel, rgb) in [(0, g_px), (1, r_px), (2, d_px)] {
                let o = ((y * out_w + panel * w + x) * 4) as usize;
                rgba[o] = rgb[0];
                rgba[o + 1] = rgb[1];
                rgba[o + 2] = rgb[2];
                rgba[o + 3] = 255;
            }
        }
    }
    write_rgba_png(path, out_w, h, &rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::validate::validate;

    #[test]
    fn quick_budget_and_test_worlds_build_and_validate() {
        let suite = DemoSuite::build(DemoSet::All, KitProfile::Quick).expect("build quick demo suite");
        assert_eq!(suite.kit.total_dropped_entries(), 0, "kit import reports must have 0 dropped entries");
        assert_eq!(suite.kit.variant_slots.len(), 32, "density kit must register 32 material variants");

        for (label, dw) in [
            ("budget", &suite.budget),
            ("density", suite.density.as_ref().expect("density world")),
            ("l2", &suite.l2),
            ("leak_room", &suite.leak_room),
            ("p8", &suite.p8),
        ] {
            let report = validate(&dw.world);
            assert!(report.errors.is_empty(), "world '{label}' validation errors: {:?}", report.errors);
        }

        // Verify all 10 poses produce valid in-bounds cameras and non-empty frames where expected.
        for &pid in DemoPoseId::ALL {
            let spec = suite.pose_spec(pid, DemoSet::Budget);
            let dw = suite.world_for(spec.world_kind);
            assert!((spec.camera.cell as usize) < dw.world.len(), "pose {} cell out of range", pid.name());
            let dyn_p = suite.dynamic_placements_for_pose(pid, DemoSet::Budget, 0, true);
            let frame = dw.build_frame(&suite.kit.registry, &dyn_p);
            assert!(!frame.instances.is_empty(), "pose {} expected mesh instances", pid.name());
        }

        // Verify P6 moves creature & cart across frames 0..10 with non-zero motion keys.
        let p0 = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, DemoSet::Budget, 0, true);
        let p1 = suite.dynamic_placements_for_pose(DemoPoseId::P6TrackingMotion, DemoSet::Budget, 10, true);
        assert_eq!(p0.len(), 2);
        assert_eq!(p0[0].motion_key, MOTION_KEY_CREATURE);
        assert_eq!(p0[1].motion_key, MOTION_KEY_CART);
        assert_ne!(p0[0].pose, p1[0].pose);
        assert_ne!(p0[1].pose, p1[1].pose);

        // Verify P8 spawns 10 walking creatures.
        let p8_p = suite.dynamic_placements_for_pose(DemoPoseId::P8TenCreatures, DemoSet::Budget, 5, true);
        assert_eq!(p8_p.len(), 10);

        // Verify HDR round-trip writes and reloads finite physical sky radiance.
        let tmp = std::env::temp_dir().join("manifold_r56a_sky_roundtrip.hdr");
        let (written, reloaded) = DemoSuite::sky_hdr_roundtrip(&tmp).expect("hdr roundtrip");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(written.width(), reloaded.width());
        assert_eq!(written.height(), reloaded.height());
        assert!(reloaded.texels().iter().all(|t| t[0].is_finite() && t[1].is_finite() && t[2].is_finite()));
    }
}
