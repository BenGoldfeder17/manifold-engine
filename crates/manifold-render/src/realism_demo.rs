//! Realism demo scenes (`R56a`), test rooms, and poses `P1`–`P9` built solely from
//! `manifold_assets::realism_kit` and `WorldBuilder` (zero stock content).
//!
//! Geometry, material sets, lighting, and camera placements match `ROADMAP.md` §7:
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
use crate::env::STYL_TO_NITS;
use crate::env_map::{EnvironmentMap, load_environment_hdr, write_environment_hdr};
use crate::light_profiles::LightProfile;
use crate::{DynamicLightInput, LightShape, LightUnits};
use manifold_assets::bvh::MeshGpuFrame;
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
use manifold_core::view::Camera;
use manifold_core::world::{
    EdgeKind, GeometryMode, HeightFog, LevelMeta, Light, Pose, SkyModel, SkySettings, UvOrigin, World,
};
use manifold_light::{BakeConfig, bake};
use std::f32::consts::{FRAC_PI_2, PI};
use std::io::Cursor;
use std::path::Path;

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

/// Default warm-up frames before static pose capture (`ROADMAP.md` §7).
pub const DEFAULT_WARMUP_FRAMES: u32 = 64;
/// Frame count of the P6 tracking shot (`ROADMAP.md` §7).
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

/// All poses specified in `ROADMAP.md` §7 (`P9` split cleanly into `P9ContactBox` and `P9LeakRoom`).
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

/// Full realism demo suite holding the kit registry and every scene/test world from `ROADMAP.md` §7.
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
                    fog_density: 0.012,
                    dynamic_lights: main.dynamic_lights.clone(),
                    warmup_frames: DEFAULT_WARMUP_FRAMES,
                    ref_crop_norm: Some([0.35, 0.35, 0.25, 0.25]),
                }
            }
            DemoPoseId::P2InteriorWindowPortal => DemoPoseSpec {
                id: pose,
                world_kind: main_kind,
                camera: Camera {
                    cell: interior.at(0, 1),
                    pos: [0.35, 0.35, 0.80],
                    yaw: 0.45,
                    pitch: -0.08,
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
                let fz = main.world.cells[c as usize].floor.at(0.5, 0.05);
                DemoPoseSpec {
                    id: pose,
                    world_kind: main_kind,
                    camera: Camera {
                        cell: c,
                        pos: [0.5, 0.05, fz + 0.42],
                        yaw: -FRAC_PI_2,
                        pitch: -0.58,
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

    /// Exercise the HDRI environment path (`ROADMAP.md` §7) by writing an `.hdr` generated from the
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
            falloff: 0.12,
            base_height: 0.0,
            phase_g: 0.65,
            max_opacity: 0.85,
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
        LightProfile { color: [1.0, 0.92, 0.80], lumens: 2_400.0, size: [0.52, 0.32], spot_cos: 0.0, two_sided: false },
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
        intensity: 850.0,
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

/// L2 test world (`ROADMAP.md` §7): 15-cell open-sky lid, 10° low sun, mesh instances in frame.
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

/// Leak room (`ROADMAP.md` §7): single cell (`floor 0..1.5`) split down `x = 0.5` by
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

/// P8 world (`ROADMAP.md` §7): 12x12 open-sky courtyard for 10 simultaneously walking creatures.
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
