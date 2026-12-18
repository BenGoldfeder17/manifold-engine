//! Declarative TOML / RON / JSON level blueprint compiler for LLM-first authoring.
//!
//! Allows an LLM (or designer) to author Euclidean, Non-Euclidean, or Hybrid levels purely in
//! data files (`assets/levels/*.toml` or `*.ron`) with human-readable room names, cardinal sides,
//! material names, portal flips/lifts, props, decals, lighting, sky settings, and 3D actors.

use crate::builder::{Patch, WorldBuilder};
use crate::consts::{CEIL, CELL_METERS, decal, decor, mat, prop};
use crate::view::PostProfile;
use crate::world::{
    ActorPhysicsDef, ActorSpawnDef, ConstraintDef, ConstraintKind, DialogueNodeDef, DoorSpawnDef, DynamicLightDef,
    EdgeKind, EventRuleDef, ForceFieldDef, ForceFieldKind, GeometryMode, LevelMeta, Light, LightShape, LightUnits,
    NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose, SkySettings, StalkerTuning, TriggerSpawnDef,
    World,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardinalSide {
    East,
    North,
    West,
    South,
}

impl CardinalSide {
    pub fn index(self) -> u8 {
        match self {
            Self::East => 0,
            Self::North => 1,
            Self::West => 2,
            Self::South => 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomBlueprint {
    pub id: String,
    pub width: u32,
    pub depth: u32,
    /// Floor height in cells (one cell is [`CELL_METERS`] = 2 m), absolute.
    #[serde(default)]
    pub floor_z: f32,
    /// Ceiling height in cells, absolute (not measured from the floor). The default 1.4 is a
    /// 2.8 m ceiling; 2.8 is a 5.6 m hall.
    #[serde(default = "default_ceil")]
    pub ceil_z: f32,
    #[serde(default = "default_floor_mat")]
    pub floor_mat: String,
    #[serde(default = "default_wall_mat")]
    pub wall_mat: String,
    #[serde(default = "default_ceil_mat")]
    pub ceil_mat: String,
    #[serde(default)]
    pub open_sky: bool,
    #[serde(default = "default_light_every")]
    pub light_every: u32,
    #[serde(default)]
    pub zone: u8,
    /// Interior corner pillars `[x, y]` in `0..=width` x `0..=depth`.
    #[serde(default)]
    pub pillars: Vec<[u32; 2]>,
    #[serde(default)]
    pub props: Vec<RoomPropDef>,
    #[serde(default)]
    pub decals: Vec<RoomDecalDef>,
}

fn default_ceil() -> f32 {
    CEIL
}
fn default_floor_mat() -> String {
    String::from("concrete")
}
fn default_wall_mat() -> String {
    String::from("plaster")
}
fn default_ceil_mat() -> String {
    String::from("ceil_tile")
}
fn default_light_every() -> u32 {
    2
}
fn default_len_one() -> u32 {
    1
}
fn default_unit_meters() -> f32 {
    CELL_METERS
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomPropDef {
    pub x: u32,
    pub y: u32,
    pub kind: String,
    #[serde(default)]
    pub rotation_quarter_turns: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomDecalDef {
    pub x: u32,
    pub y: u32,
    pub kind: String,
    #[serde(default)]
    pub seed: u8,
}

/// Portal or Euclidean doorway joining a wall segment of `from_room` to `to_room`.
///
/// Offsets count the cells along a wall counter-clockwise seen from above (x east, y north),
/// from 0: `east` runs south to north, `north` east to west, `west` north to south, `south`
/// west to east. The two walls are paired in opposite order, as walls facing each other need:
/// cell `from_offset + i` meets cell `to_offset + length - 1 - i`. For the same rows of two rooms
/// side by side (`east` to `west`, from row `y`): `to_offset = to_room.depth - length - y`.
/// With `flip` the pairs run in the same order (`to_offset + i`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConnectionBlueprint {
    pub from_room: String,
    pub from_side: CardinalSide,
    /// First cell of the segment on `from_side` (see the type docs for the direction).
    #[serde(default)]
    pub from_offset: u32,
    pub to_room: String,
    pub to_side: CardinalSide,
    /// First cell of the segment on `to_side`; the segment is walked in reverse unless `flip`.
    #[serde(default)]
    pub to_offset: u32,
    #[serde(default = "default_len_one")]
    pub length: u32,
    #[serde(default = "default_door_kind")]
    pub kind: EdgeKind,
    /// Mirror-reverse orientation across this seam (Non-Euclidean Möbius/mirror portal!).
    #[serde(default)]
    pub flip: bool,
    /// Elevation change added on crossing `from -> to`.
    #[serde(default)]
    pub dz: f32,
    #[serde(default)]
    pub one_way: bool,
    /// Wall material and frame tint applied to both faces of every glued edge pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visuals: Option<EdgeVisualsBlueprint>,
}

fn default_door_kind() -> EdgeKind {
    EdgeKind::Door
}

/// Per-edge visuals authored on a `[[connections]]` or `[[exits]]` entry, for example
/// `visuals = { wall_mat = "neon_amber", frame_tint = [1.0, 0.45, 0.0], frame_strength = 2.0 }`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeVisualsBlueprint {
    /// Material name for this wall's slab, replacing the room's `wall_mat` on this edge only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_mat: Option<String>,
    /// Emissive linear RGB tint (`0..=1` per channel) of the frame around the opening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_tint: Option<[f32; 3]>,
    /// Strength of the frame tint, `0..=4` (default `1.0`; white if `frame_tint` is omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_strength: Option<f32>,
}

impl EdgeVisualsBlueprint {
    /// Resolve names into packed-ready [`crate::visuals::EdgeVisuals`].
    pub fn resolve(&self) -> Result<crate::visuals::EdgeVisuals, String> {
        let wall_mat = match &self.wall_mat {
            None => None,
            Some(name) => match mat::from_name(name) {
                Some(m) if m < mat::COUNT => Some(m),
                _ => return Err(format!("unknown wall material '{name}' in edge visuals")),
            },
        };
        let frame_tint = if self.frame_tint.is_some() || self.frame_strength.is_some() {
            Some(crate::visuals::FrameTint {
                rgb: self.frame_tint.unwrap_or([1.0; 3]),
                strength: self.frame_strength.unwrap_or(1.0),
            })
        } else {
            None
        };
        let v = crate::visuals::EdgeVisuals { wall_mat, frame_tint };
        v.check()?;
        Ok(v)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomPoseBlueprint {
    pub room: String,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub yaw_deg: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExitBlueprint {
    pub room: String,
    pub side: CardinalSide,
    #[serde(default)]
    pub offset: u32,
    #[serde(default = "default_true")]
    pub exit_sign: bool,
    /// Wall material and frame tint of the exit wall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visuals: Option<EdgeVisualsBlueprint>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShowcaseBlueprint {
    pub name: String,
    pub pose: RoomPoseBlueprint,
}

/// An actor placed at room coordinates `(x, y)` in cells (the cell is `floor(x), floor(y)`; the
/// fraction is clamped to `0.05..0.95`). The visible wall surface sits `WALL_T` = 0.06 cells inside
/// each cell edge, so keep wall-mounted things (paintings, signs, lamps) at least about 0.08 from the
/// edge, or compute the pose with `manifold_core::topo::wall_mount_pose`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintActorDef {
    pub id: String,
    pub archetype: String,
    pub room: String,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub z_offset: f32,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "default_scale_one")]
    pub scale: f32,
    #[serde(default)]
    pub mesh_asset: Option<String>,
    #[serde(default)]
    pub audio_asset: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    /// Name shown in the interaction prompt and the `collected` / `activated` messages (default:
    /// the id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Whole label of the interaction prompt, e.g. `"Hold to pet"` (default `Collect <name>` /
    /// `Interact with <name>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interact_prompt: Option<String>,
    /// Interaction reach in cells (default 1.65); the player also needs a clear line to the actor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interact_radius: Option<f32>,
    #[serde(default)]
    pub physics: ActorPhysicsDef,
    /// `[actors.stalker]`: speeds, hearing, catch margin and threat range of a `stalker_ai` actor
    /// (ignored by other archetypes). Omitted keys keep the engine's built-in values.
    #[serde(default, skip_serializing_if = "StalkerTuning::is_default")]
    pub stalker: StalkerTuning,
    /// Mesh pitch in degrees after `yaw_deg` (positive tips the front up). Visual only.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub pitch_deg: f32,
    /// Mesh roll in degrees about its forward axis after pitch (positive raises its right side).
    /// Visual only.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub roll_deg: f32,
    /// `emits_light = false`: the mesh's glowing parts are seen but light nothing (physical
    /// shading fits no area light from them). Default `true`.
    #[serde(default = "default_true", skip_serializing_if = "is_true_bp")]
    pub emits_light: bool,
}

fn is_true_bp(v: &bool) -> bool {
    *v
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

impl Default for BlueprintActorDef {
    /// A static prop called `""` in the middle of room `""`, scale 1, no mesh, no physics.
    fn default() -> Self {
        Self {
            id: String::new(),
            archetype: "static_prop".into(),
            room: String::new(),
            x: 0.5,
            y: 0.5,
            z_offset: 0.0,
            yaw_deg: 0.0,
            scale: 1.0,
            mesh_asset: None,
            audio_asset: None,
            tag: None,
            display_name: None,
            interact_prompt: None,
            interact_radius: None,
            physics: ActorPhysicsDef::default(),
            stalker: StalkerTuning::default(),
            pitch_deg: 0.0,
            roll_deg: 0.0,
            emits_light: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintLightDef {
    pub id: String,
    pub room: String,
    pub x: f32,
    pub y: f32,
    /// Height above the room floor at `(x, y)` (cell units).
    #[serde(default = "default_light_z")]
    pub z: f32,
    pub color: [f32; 3],
    #[serde(default = "default_light_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default)]
    pub flicker: f32,
    #[serde(default)]
    pub spot_dir: [f32; 3],
    #[serde(default)]
    pub spot_cos: f32,
    /// `units = "stylised" | "candela" | "lumens"` (default `"stylised"`): what `intensity` and
    /// `color` mean. With `"candela"` or `"lumens"` the colour is linear RGB, and `radius = 0`
    /// derives the reach from the intensity. Lumens are converted with the shape's divisor
    /// whatever the cone, so a spot's beam carries only part of them (how much, and the candela
    /// for a given beam flux: [`LightUnits::Lumens`]).
    #[serde(default, skip_serializing_if = "is_default_units")]
    pub units: LightUnits,
    /// `shape = "point" | "sphere" | "rect" | "disc"` (default `"point"`). A sized source casts
    /// soft shadows in physical shading. `rect` and `disc` face along `spot_dir` (down when unset).
    #[serde(default, skip_serializing_if = "is_default_shape")]
    pub shape: LightShape,
    /// Radius in cells of a `sphere` or `disc` source.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub source_radius: f32,
    /// Half width and half height in cells of a `rect` source.
    #[serde(default, skip_serializing_if = "is_zero_f32x2")]
    pub half_size: [f32; 2],
    /// A `rect` / `disc` source radiates from both faces.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub two_sided: bool,
    /// `casts_shadow = false`: the light is not shadowed in physical shading (default `true`).
    #[serde(default = "default_true", skip_serializing_if = "is_true_bp")]
    pub casts_shadow: bool,
}

fn is_default_units(v: &LightUnits) -> bool {
    *v == LightUnits::Stylised
}
fn is_default_shape(v: &LightShape) -> bool {
    *v == LightShape::Point
}
fn is_zero_f32x2(v: &[f32; 2]) -> bool {
    v.iter().all(|c| *c == 0.0)
}

impl Default for BlueprintLightDef {
    /// A white stylised point light called `""` in the middle of room `""`, 0.85 above its floor.
    fn default() -> Self {
        Self {
            id: String::new(),
            room: String::new(),
            x: 0.5,
            y: 0.5,
            z: default_light_z(),
            color: [1.0, 1.0, 1.0],
            intensity: default_light_intensity(),
            radius: default_light_radius(),
            flicker: 0.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            units: LightUnits::Stylised,
            shape: LightShape::Point,
            source_radius: 0.0,
            half_size: [0.0; 2],
            two_sided: false,
            casts_shadow: true,
        }
    }
}

fn default_light_z() -> f32 {
    0.85
}
fn default_light_intensity() -> f32 {
    2.2
}
fn default_light_radius() -> f32 {
    4.5
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintTriggerDef {
    pub id: String,
    pub room: String,
    pub x: f32,
    pub y: f32,
    #[serde(default = "default_trigger_radius")]
    pub radius: f32,
    #[serde(default = "default_true")]
    pub once: bool,
    #[serde(default)]
    pub event_tag: String,
}

fn default_trigger_radius() -> f32 {
    0.85
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintDoorDef {
    pub id: String,
    pub room: String,
    pub side: CardinalSide,
    #[serde(default)]
    pub offset: u32,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub open: bool,
    #[serde(default)]
    pub required_item: Option<String>,
    #[serde(default = "default_door_open_kind")]
    pub open_kind: EdgeKind,
    #[serde(default = "default_door_closed_kind")]
    pub closed_kind: EdgeKind,
}

fn default_door_open_kind() -> EdgeKind {
    EdgeKind::Wide
}
fn default_door_closed_kind() -> EdgeKind {
    EdgeKind::Wall
}

fn default_scale_one() -> f32 {
    1.0
}
fn default_bp_npc_health() -> f32 {
    100.0
}
fn default_bp_npc_speed() -> f32 {
    1.25
}
fn default_bp_npc_interact() -> f32 {
    1.85
}
fn default_bp_npc_sight() -> f32 {
    6.0
}
fn default_bp_portrait_color() -> [u8; 3] {
    [72, 188, 245]
}

/// Declarative NPC definition authored inside `[[npcs]]` in `.toml`/`.ron`/`.json` blueprints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintNpcDef {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub faction: String,
    #[serde(default)]
    pub role: NpcRole,
    #[serde(default)]
    pub disposition: NpcDisposition,
    #[serde(default)]
    pub behavior: NpcBehavior,
    pub room: String,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "default_scale_one")]
    pub scale: f32,
    pub mesh_asset: String,
    #[serde(default = "default_bp_npc_health")]
    pub health: f32,
    #[serde(default = "default_bp_npc_speed")]
    pub move_speed: f32,
    #[serde(default = "default_bp_npc_interact")]
    pub interact_radius: f32,
    #[serde(default = "default_bp_npc_sight")]
    pub sight_range: f32,
    #[serde(default)]
    pub waypoints: Vec<RoomPoseBlueprint>,
    #[serde(default)]
    pub greeting: String,
    #[serde(default)]
    pub dialogue: Vec<DialogueNodeDef>,
    #[serde(default)]
    pub quest_id: Option<String>,
    #[serde(default)]
    pub quest_title: Option<String>,
    #[serde(default)]
    pub quest_objective: Option<String>,
    #[serde(default)]
    pub voice_sfx: Option<String>,
    #[serde(default = "default_bp_portrait_color")]
    pub portrait_color: [u8; 3],
    /// Optional `[npcs.tuning]` table: combat, pursuit, flight and hitbox values
    /// ([`NpcTuning`]); omitted keys keep the engine defaults.
    #[serde(default, skip_serializing_if = "NpcTuning::is_default")]
    pub tuning: NpcTuning,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallSignBlueprint {
    pub room: String,
    pub side: CardinalSide,
    pub offset: u32,
    pub decor: String,
    #[serde(default)]
    pub seed: u8,
}

fn default_field_radius() -> f32 {
    1.5
}
fn default_field_height() -> f32 {
    2.0
}
fn default_field_dir() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}
fn default_constraint_stiffness() -> f32 {
    28.0
}
fn default_constraint_damping() -> f32 {
    3.5
}

/// Declarative 3D physics force field authored inside `[[force_fields]]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintForceFieldDef {
    pub id: String,
    pub kind: ForceFieldKind,
    pub room: String,
    pub x: f32,
    pub y: f32,
    /// Height of the field's base above the room floor at `(x, y)` (cell units).
    #[serde(default)]
    pub z: f32,
    #[serde(default = "default_field_radius")]
    pub radius: f32,
    #[serde(default = "default_field_height")]
    pub height: f32,
    pub strength: f32,
    #[serde(default = "default_field_dir")]
    pub direction: [f32; 3],
}

/// Declarative 3D physics joint/constraint authored inside `[[constraints]]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlueprintConstraintDef {
    pub id: String,
    pub kind: ConstraintKind,
    pub actor_a: String,
    #[serde(default)]
    pub actor_b: Option<String>,
    pub anchor_room: String,
    pub anchor_x: f32,
    pub anchor_y: f32,
    /// Anchor height above the room floor at `(anchor_x, anchor_y)` (cell units).
    #[serde(default)]
    pub anchor_z: f32,
    #[serde(default = "default_scale_one")]
    pub rest_length: f32,
    #[serde(default = "default_constraint_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_constraint_damping")]
    pub damping: f32,
    #[serde(default)]
    pub break_force: f32,
    #[serde(default = "default_field_dir")]
    pub axis: [f32; 3],
}

/// Top-level declarative blueprint loadable from `.toml`, `.ron`, or `.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LevelBlueprint {
    pub name: String,
    #[serde(default)]
    pub geometry_mode: GeometryMode,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_unit_meters")]
    pub unit_meters: f32,
    #[serde(default)]
    pub post_profile: PostProfile,
    #[serde(default)]
    pub sky: SkySettings,
    #[serde(default = "default_fog_color")]
    pub fog_color: [f32; 3],
    #[serde(default = "default_fog_density")]
    pub fog_density: f32,
    #[serde(default = "default_light_color")]
    pub light_color: [f32; 3],
    pub spawn: RoomPoseBlueprint,
    pub rooms: Vec<RoomBlueprint>,
    #[serde(default)]
    pub connections: Vec<ConnectionBlueprint>,
    #[serde(default)]
    pub exits: Vec<ExitBlueprint>,
    #[serde(default)]
    pub signs: Vec<WallSignBlueprint>,
    #[serde(default)]
    pub showcases: Vec<ShowcaseBlueprint>,
    #[serde(default)]
    pub actors: Vec<BlueprintActorDef>,
    #[serde(default)]
    pub npcs: Vec<BlueprintNpcDef>,
    #[serde(default)]
    pub lights: Vec<BlueprintLightDef>,
    #[serde(default)]
    pub triggers: Vec<BlueprintTriggerDef>,
    #[serde(default)]
    pub doors: Vec<BlueprintDoorDef>,
    #[serde(default)]
    pub force_fields: Vec<BlueprintForceFieldDef>,
    #[serde(default)]
    pub constraints: Vec<BlueprintConstraintDef>,
    #[serde(default)]
    pub rules: Vec<EventRuleDef>,
    /// Kill plane and void rooms (`[void]` table); see [`VoidBlueprint`].
    #[serde(default, skip_serializing_if = "VoidBlueprint::is_empty")]
    pub void: VoidBlueprint,
}

/// `[void]` table of a blueprint: a level-wide kill plane and rooms whose cells are void.
///
/// ```toml
/// [void]
/// kill_z = -6.0          # feet below this height (cells) are fatal; omit for no kill plane
/// rooms = ["abyss"]      # every cell of these rooms is a void cell
/// ```
///
/// The player dies in a void cell once standing on its floor (Game Over, then the usual
/// checkpoint respawn); NPCs, actors and loose bodies there are removed. Void cells count as
/// unreachable ground in `manifold validate`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoidBlueprint {
    #[serde(default)]
    pub kill_z: Option<f32>,
    #[serde(default)]
    pub rooms: Vec<String>,
}

impl VoidBlueprint {
    /// True when no kill plane and no void room is declared (such a table is not written back).
    pub fn is_empty(&self) -> bool {
        self.kill_z.is_none() && self.rooms.is_empty()
    }
}

/// Upper bound on the total cell count of a compiled blueprint (guards against runaway sizes).
pub const MAX_BLUEPRINT_CELLS: u64 = 1 << 22;

fn default_fog_color() -> [f32; 3] {
    [0.04, 0.045, 0.055]
}
fn default_fog_density() -> f32 {
    0.035
}
fn default_light_color() -> [f32; 3] {
    [1.0, 0.96, 0.90]
}

impl LevelBlueprint {
    pub fn from_toml_str(src: &str) -> Result<Self, String> {
        toml::from_str(src).map_err(|e| format!("TOML blueprint parse error: {e}"))
    }

    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("TOML blueprint serialize error: {e}"))
    }

    pub fn from_ron_str(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("RON blueprint parse error: {e}"))
    }

    pub fn to_ron_string(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("RON blueprint serialize error: {e}"))
    }

    pub fn from_json_str(src: &str) -> Result<Self, String> {
        serde_json::from_str(src).map_err(|e| format!("JSON blueprint parse error: {e}"))
    }

    /// Compile this declarative blueprint into an executable [`World`].
    pub fn compile(&self) -> Result<World, String> {
        if self.rooms.is_empty() {
            return Err("blueprint must define at least one room".into());
        }
        self.check_references()?;
        let mut builder = WorldBuilder::new();
        let mut patches: HashMap<&str, Patch> = HashMap::new();
        let mut total_cells: u64 = 0;

        for room in &self.rooms {
            if room.width == 0 || room.depth == 0 {
                return Err(format!("room '{}' has zero width or depth", room.id));
            }
            total_cells += room.width as u64 * room.depth as u64;
            if total_cells > MAX_BLUEPRINT_CELLS {
                return Err(format!(
                    "room '{}' brings the level to {total_cells} cells (limit {MAX_BLUEPRINT_CELLS})",
                    room.id
                ));
            }
            if patches.contains_key(room.id.as_str()) {
                return Err(format!("duplicate room id '{}'", room.id));
            }
            let floor_mat = mat::from_name(&room.floor_mat)
                .ok_or_else(|| format!("unknown floor_mat '{}' in room '{}'", room.floor_mat, room.id))?;
            let wall_mat = mat::from_name(&room.wall_mat)
                .ok_or_else(|| format!("unknown wall_mat '{}' in room '{}'", room.wall_mat, room.id))?;
            let ceil_mat = mat::from_name(&room.ceil_mat)
                .ok_or_else(|| format!("unknown ceil_mat '{}' in room '{}'", room.ceil_mat, room.id))?;

            builder.template.zone = room.zone;
            let patch = builder.euclidean_room(
                room.width,
                room.depth,
                room.floor_z,
                room.ceil_z,
                floor_mat,
                wall_mat,
                ceil_mat,
                room.open_sky || ceil_mat == mat::SKY,
                room.light_every,
            );
            for cid in patch.cells() {
                builder.cell_mut(cid).zone = room.zone;
            }
            for p in &room.props {
                if p.x >= room.width || p.y >= room.depth {
                    return Err(format!("prop at ({}, {}) out of bounds for room '{}'", p.x, p.y, room.id));
                }
                let pk = prop::from_name(&p.kind)
                    .ok_or_else(|| format!("unknown prop '{}' in room '{}'", p.kind, room.id))?;
                let c = builder.cell_mut(patch.at(p.x, p.y));
                c.prop = pk;
                c.prop_seed = p.rotation_quarter_turns & 3;
                if c.light == Light::None && !room.open_sky && p.x % 2 == 1 {
                    // Leave ambient natural unless room specified lights.
                }
            }
            for d in &room.decals {
                if d.x >= room.width || d.y >= room.depth {
                    return Err(format!("decal at ({}, {}) out of bounds for room '{}'", d.x, d.y, room.id));
                }
                let dk = decal::from_name(&d.kind)
                    .ok_or_else(|| format!("unknown decal '{}' in room '{}'", d.kind, room.id))?;
                let c = builder.cell_mut(patch.at(d.x, d.y));
                c.decal = dk;
                c.decal_seed = d.seed;
            }
            if self.void.rooms.iter().any(|r| r == &room.id) {
                for cid in patch.cells() {
                    builder.cell_mut(cid).flags |= crate::consts::flag::VOID;
                }
            }
            patches.insert(room.id.as_str(), patch);
        }

        for r in &self.void.rooms {
            if !patches.contains_key(r.as_str()) {
                return Err(format!("[void] rooms: unknown room '{r}'"));
            }
        }
        if let Some(k) = self.void.kill_z
            && !k.is_finite()
        {
            return Err(format!("[void] kill_z {k} is not a finite height"));
        }

        for conn in &self.connections {
            let pa = patches
                .get(conn.from_room.as_str())
                .ok_or_else(|| format!("connection unknown from_room '{}'", conn.from_room))?;
            let pb = patches
                .get(conn.to_room.as_str())
                .ok_or_else(|| format!("connection unknown to_room '{}'", conn.to_room))?;
            let sa = conn.from_side.index();
            let sb = conn.to_side.index();
            let conn_visuals = conn
                .visuals
                .as_ref()
                .map(EdgeVisualsBlueprint::resolve)
                .transpose()
                .map_err(|e| format!("connection '{}' -> '{}': {e}", conn.from_room, conn.to_room))?;
            let fits = |off: u32, side_len: u32| off.checked_add(conn.length).is_some_and(|end| end <= side_len);
            if !fits(conn.from_offset, pa.side_len(sa)) {
                return Err(format!(
                    "connection on '{}' {:?} exceeds side length {}",
                    conn.from_room,
                    conn.from_side,
                    pa.side_len(sa)
                ));
            }
            if !fits(conn.to_offset, pb.side_len(sb)) {
                return Err(format!(
                    "connection on '{}' {:?} exceeds side length {}",
                    conn.to_room,
                    conn.to_side,
                    pb.side_len(sb)
                ));
            }
            if !conn.dz.is_finite() {
                return Err(format!("connection '{}' -> '{}' has a non-finite dz", conn.from_room, conn.to_room));
            }
            for i in 0..conn.length {
                let a = pa.side_cell(sa, conn.from_offset + i);
                let j = if conn.flip { conn.to_offset + i } else { conn.to_offset + conn.length - 1 - i };
                let b = pb.side_cell(sb, j);
                if a == b && sa == sb && conn.dz != 0.0 {
                    return Err(format!(
                        "connection '{}' {:?} glues an edge of cell {a} to itself with nonzero dz={}",
                        conn.from_room, conn.from_side, conn.dz
                    ));
                }
                let near = *builder.edge(a, sa);
                if near.linked() && near.to == b && near.to_edge == sb && near.flip == conn.flip {
                    // Same gluing already made by an earlier pair of this connection
                    // (a room side glued to itself); keep the first direction.
                    continue;
                }
                let used = |c: u32, e: u8| {
                    format!(
                        "connection '{}' {:?} -> '{}' {:?}: the wall of cell {c} side {e} is already connected by an earlier connection",
                        conn.from_room, conn.from_side, conn.to_room, conn.to_side
                    )
                };
                if near.linked() {
                    return Err(used(a, sa));
                }
                // A one-way connection may arrive on a wall that already leads elsewhere.
                if !conn.one_way && builder.edge(b, sb).linked() {
                    return Err(used(b, sb));
                }
                if conn.one_way {
                    builder.link_one_way(a, sa, b, sb, conn.kind, conn.flip, conn.dz);
                } else {
                    builder.link_ex(a, sa, b, sb, conn.kind, conn.flip, conn.dz);
                }
                if let Some(v) = conn_visuals {
                    builder.cell_mut(a).edges[sa as usize].visuals = v;
                    // The far face too, unless it belongs to another connection (one-way arrival
                    // on a wall that leads elsewhere).
                    let far = *builder.edge(b, sb);
                    if far.to == a && far.to_edge == sa {
                        builder.cell_mut(b).edges[sb as usize].visuals = v;
                    }
                }
            }
        }

        // Apply room corner pillars AFTER connections so pillars propagate across stitched vertex rings.
        for room in &self.rooms {
            let patch = patches[room.id.as_str()];
            for &[gx, gy] in &room.pillars {
                if gx > room.width || gy > room.depth {
                    return Err(format!("pillar vertex ({gx}, {gy}) out of bounds for room '{}'", room.id));
                }
                let cx = gx.min(room.width - 1);
                let cy = gy.min(room.depth - 1);
                let east = gx == cx + 1;
                let north = gy == cy + 1;
                let corner = match (east, north) {
                    (true, false) => 0,  // SE
                    (true, true) => 1,   // NE
                    (false, true) => 2,  // NW
                    (false, false) => 3, // SW
                };
                builder.pillar(patch.at(cx, cy), corner);
            }
        }

        for sign in &self.signs {
            let p = patches.get(sign.room.as_str()).ok_or_else(|| format!("sign unknown room '{}'", sign.room))?;
            let s = sign.side.index();
            if sign.offset >= p.side_len(s) {
                return Err(format!("sign offset {} out of range in '{}'", sign.offset, sign.room));
            }
            let dk = decor::from_name(&sign.decor).ok_or_else(|| format!("unknown decor '{}' in sign", sign.decor))?;
            builder.set_decor(p.side_cell(s, sign.offset), s, dk, sign.seed);
        }

        let resolve_pose = |rp: &RoomPoseBlueprint| -> Result<Pose, String> {
            if !rp.x.is_finite() || !rp.y.is_finite() || !rp.yaw_deg.is_finite() {
                return Err(format!(
                    "pose in room '{}' has non-finite coordinates (x={}, y={}, yaw_deg={})",
                    rp.room, rp.x, rp.y, rp.yaw_deg
                ));
            }
            let p =
                patches.get(rp.room.as_str()).ok_or_else(|| format!("pose references unknown room '{}'", rp.room))?;
            let gx = (rp.x.floor() as i32).clamp(0, p.w as i32 - 1) as u32;
            let gy = (rp.y.floor() as i32).clamp(0, p.h as i32 - 1) as u32;
            let lx = (rp.x - gx as f32).clamp(0.05, 0.95);
            let ly = (rp.y - gy as f32).clamp(0.05, 0.95);
            Ok(Pose::new(p.at(gx, gy), lx, ly, rp.yaw_deg.to_radians()))
        };

        let spawn = resolve_pose(&self.spawn)?;
        // Heights of lights, force fields and constraint anchors are authored relative to the
        // room floor; the compiled world stores chart heights.

        let mut exits = Vec::new();
        for ex in &self.exits {
            let p =
                patches.get(ex.room.as_str()).ok_or_else(|| format!("exit references unknown room '{}'", ex.room))?;
            let s = ex.side.index();
            if ex.offset >= p.side_len(s) {
                return Err(format!("exit offset {} out of range in '{}'", ex.offset, ex.room));
            }
            let cid = p.side_cell(s, ex.offset);
            if builder.edge(cid, s).linked() {
                return Err(format!(
                    "exit on room '{}' {:?} offset {} is on a wall that already has a connection",
                    ex.room, ex.side, ex.offset
                ));
            }
            builder.set_kind(cid, s, EdgeKind::Exit);
            if ex.exit_sign {
                builder.set_decor(cid, s, decor::EXIT_SIGN, 0);
            }
            if let Some(v) = &ex.visuals {
                builder.cell_mut(cid).edges[s as usize].visuals =
                    v.resolve().map_err(|e| format!("exit in room '{}': {e}", ex.room))?;
            }
            exits.push((cid, s));
        }

        let mut showcases = Vec::new();
        for sc in &self.showcases {
            showcases.push((sc.name.clone(), resolve_pose(&sc.pose)?));
        }

        let mut actors = Vec::new();
        for a in &self.actors {
            let pose = resolve_pose(&RoomPoseBlueprint { room: a.room.clone(), x: a.x, y: a.y, yaw_deg: a.yaw_deg })?;
            actors.push(ActorSpawnDef {
                id: a.id.clone(),
                archetype: a.archetype.clone(),
                pose,
                z_offset: a.z_offset,
                scale: a.scale,
                mesh_asset: a.mesh_asset.clone(),
                audio_asset: a.audio_asset.clone(),
                tag: a.tag.clone(),
                display_name: a.display_name.clone(),
                interact_prompt: a.interact_prompt.clone(),
                interact_radius: a.interact_radius,
                physics: a.physics,
                stalker: a.stalker.clone(),
                pitch: a.pitch_deg.to_radians(),
                roll: a.roll_deg.to_radians(),
                emits_light: a.emits_light,
            });
        }

        let mut npcs = Vec::new();
        for n in &self.npcs {
            let pose = resolve_pose(&RoomPoseBlueprint { room: n.room.clone(), x: n.x, y: n.y, yaw_deg: n.yaw_deg })?;
            let mut waypoints = Vec::with_capacity(n.waypoints.len());
            for wp in &n.waypoints {
                waypoints.push(resolve_pose(wp)?);
            }
            npcs.push(NpcSpawnDef {
                id: n.id.clone(),
                name: n.name.clone(),
                title: n.title.clone(),
                faction: n.faction.clone(),
                role: n.role,
                disposition: n.disposition,
                behavior: n.behavior,
                pose,
                scale: n.scale,
                mesh_asset: n.mesh_asset.clone(),
                health: n.health,
                move_speed: n.move_speed,
                interact_radius: n.interact_radius,
                sight_range: n.sight_range,
                waypoints,
                greeting: n.greeting.clone(),
                dialogue: n.dialogue.clone(),
                quest_id: n.quest_id.clone(),
                quest_title: n.quest_title.clone(),
                quest_objective: n.quest_objective.clone(),
                voice_sfx: n.voice_sfx.clone(),
                portrait_color: n.portrait_color,
                tuning: n.tuning.clone(),
            });
        }

        let mut lights = Vec::new();
        for l in &self.lights {
            let pose = resolve_pose(&RoomPoseBlueprint { room: l.room.clone(), x: l.x, y: l.y, yaw_deg: 0.0 })?;
            lights.push(DynamicLightDef {
                id: l.id.clone(),
                cell: pose.cell,
                pos: [pose.x, pose.y, builder.cell(pose.cell).floor.at(pose.x, pose.y) + l.z],
                color: l.color,
                intensity: l.intensity,
                radius: l.radius,
                flicker: l.flicker,
                spot_dir: l.spot_dir,
                spot_cos: l.spot_cos,
                units: l.units,
                shape: l.shape,
                half_size: match l.shape {
                    LightShape::Point => [0.0; 2],
                    LightShape::Sphere | LightShape::Disc => {
                        [if l.source_radius > 0.0 { l.source_radius } else { l.half_size[0] }, 0.0]
                    }
                    LightShape::Rect => l.half_size,
                },
                two_sided: l.two_sided,
                casts_shadow: l.casts_shadow,
                ..DynamicLightDef::default()
            });
        }

        let mut triggers = Vec::new();
        for tr in &self.triggers {
            let pose = resolve_pose(&RoomPoseBlueprint { room: tr.room.clone(), x: tr.x, y: tr.y, yaw_deg: 0.0 })?;
            triggers.push(TriggerSpawnDef {
                id: tr.id.clone(),
                cell: pose.cell,
                pos: [pose.x, pose.y],
                radius: tr.radius,
                once: tr.once,
                event_tag: tr.event_tag.clone(),
            });
        }

        let mut doors = Vec::new();
        for d in &self.doors {
            let p = patches
                .get(d.room.as_str())
                .ok_or_else(|| format!("door '{}' references unknown room '{}'", d.id, d.room))?;
            let s = d.side.index();
            if d.offset >= p.side_len(s) {
                return Err(format!("door '{}' offset {} out of range in '{}'", d.id, d.offset, d.room));
            }
            let cid = p.side_cell(s, d.offset);
            let target_kind = if d.open { d.open_kind } else { d.closed_kind };
            if !builder.edge(cid, s).linked() {
                return Err(format!(
                    "door '{}' is on room '{}' {:?} offset {}, which has no connection (add a [[connections]] entry for that wall)",
                    d.id, d.room, d.side, d.offset
                ));
            }
            builder.set_kind(cid, s, target_kind);
            doors.push(DoorSpawnDef {
                id: d.id.clone(),
                cell: cid,
                edge: s,
                locked: d.locked,
                open: d.open,
                required_item: d.required_item.clone(),
                open_kind: d.open_kind,
                closed_kind: d.closed_kind,
            });
        }

        let mut force_fields = Vec::new();
        for ff in &self.force_fields {
            let pose = resolve_pose(&RoomPoseBlueprint { room: ff.room.clone(), x: ff.x, y: ff.y, yaw_deg: 0.0 })?;
            force_fields.push(ForceFieldDef {
                id: ff.id.clone(),
                kind: ff.kind,
                cell: pose.cell,
                pos: [pose.x, pose.y, builder.cell(pose.cell).floor.at(pose.x, pose.y) + ff.z],
                radius: ff.radius,
                height: ff.height,
                strength: ff.strength,
                direction: ff.direction,
            });
        }

        let mut constraints = Vec::new();
        for c in &self.constraints {
            let pose = resolve_pose(&RoomPoseBlueprint {
                room: c.anchor_room.clone(),
                x: c.anchor_x,
                y: c.anchor_y,
                yaw_deg: 0.0,
            })?;
            constraints.push(ConstraintDef {
                id: c.id.clone(),
                kind: c.kind,
                actor_a: c.actor_a.clone(),
                actor_b: c.actor_b.clone(),
                anchor_cell: pose.cell,
                anchor_pos: [pose.x, pose.y, builder.cell(pose.cell).floor.at(pose.x, pose.y) + c.anchor_z],
                rest_length: c.rest_length,
                stiffness: c.stiffness,
                damping: c.damping,
                break_force: c.break_force,
                axis: c.axis,
            });
        }

        let mut sky = self.sky;
        if builder.cells.iter().any(|c| c.ceil_mat == mat::SKY) {
            sky.enabled = true;
        }

        let meta = LevelMeta {
            name: self.name.clone(),
            seed: self.seed,
            geometry_mode: self.geometry_mode,
            unit_meters: self.unit_meters,
            theme: 0,
            spawn,
            exits,
            showcases,
            sky,
            fog_color: self.fog_color,
            fog_density: self.fog_density,
            light_color: self.light_color,
            actors,
            npcs,
            lights,
            triggers,
            doors,
            force_fields,
            constraints,
            rules: self.rules.clone(),
            kill_z: self.void.kill_z,
        };
        Ok(builder.finish(meta))
    }
}

impl LevelBlueprint {
    /// Cross-reference pass: duplicate ids and references from rules, dialogue choices and
    /// constraints to doors, NPCs, actors, triggers, quests and dialogue nodes that do not exist.
    /// All problems are reported together, separated by `"; "`.
    pub fn check_references(&self) -> Result<(), String> {
        use crate::world::{RuleAction, RuleCondition};
        use std::collections::HashSet;

        let mut errs: Vec<String> = Vec::new();
        let ids = |what: &str, list: Vec<&str>, errs: &mut Vec<String>| -> HashSet<String> {
            let mut set = HashSet::new();
            for id in list {
                if !set.insert(id.to_string()) {
                    errs.push(format!("duplicate {what} id '{id}'"));
                }
            }
            set
        };
        let actors = ids("actor", self.actors.iter().map(|a| a.id.as_str()).collect(), &mut errs);
        let npcs = ids("npc", self.npcs.iter().map(|n| n.id.as_str()).collect(), &mut errs);
        let doors = ids("door", self.doors.iter().map(|d| d.id.as_str()).collect(), &mut errs);
        let triggers = ids("trigger", self.triggers.iter().map(|t| t.id.as_str()).collect(), &mut errs);
        ids("light", self.lights.iter().map(|l| l.id.as_str()).collect(), &mut errs);
        ids("force field", self.force_fields.iter().map(|f| f.id.as_str()).collect(), &mut errs);
        ids("constraint", self.constraints.iter().map(|c| c.id.as_str()).collect(), &mut errs);
        ids("rule", self.rules.iter().map(|r| r.id.as_str()).collect(), &mut errs);

        let mut nodes: HashMap<&str, HashSet<&str>> = HashMap::new();
        for n in &self.npcs {
            let mut set = HashSet::new();
            for node in &n.dialogue {
                if !set.insert(node.id.as_str()) {
                    errs.push(format!("npc '{}': duplicate dialogue node id '{}'", n.id, node.id));
                }
            }
            nodes.insert(n.id.as_str(), set);
        }

        // Quests are declared by an NPC's quest_id or by a StartQuest action anywhere.
        let mut quests: HashSet<&str> = self.npcs.iter().filter_map(|n| n.quest_id.as_deref()).collect();
        let all_actions = self.rules.iter().flat_map(|r| r.actions.iter()).chain(
            self.npcs
                .iter()
                .flat_map(|n| n.dialogue.iter())
                .flat_map(|d| d.choices.iter())
                .flat_map(|c| c.actions.iter()),
        );
        for a in all_actions.clone() {
            if let RuleAction::StartQuest { quest_id, .. } = a {
                quests.insert(quest_id.as_str());
            }
        }

        let check_npc = |ctx: &str, npc: &str, errs: &mut Vec<String>| {
            if !npcs.contains(npc) {
                errs.push(format!("{ctx}: unknown npc '{npc}'"));
            }
        };
        let check_action = |ctx: &str, a: &RuleAction, errs: &mut Vec<String>| match a {
            RuleAction::UnlockDoor { door_id }
            | RuleAction::OpenDoor { door_id }
            | RuleAction::CloseDoor { door_id } => {
                if !doors.contains(door_id) {
                    errs.push(format!("{ctx}: unknown door '{door_id}'"));
                }
            }
            RuleAction::CompleteQuest { quest_id, .. } => {
                if !quests.contains(quest_id.as_str()) {
                    errs.push(format!("{ctx}: unknown quest '{quest_id}'"));
                }
            }
            RuleAction::SetNpcBehavior { npc_id, .. } | RuleAction::SetNpcDisposition { npc_id, .. } => {
                check_npc(ctx, npc_id, errs);
            }
            RuleAction::OpenNpcDialogue { npc_id, node_id } => {
                check_npc(ctx, npc_id, errs);
                if let (Some(node), Some(set)) = (node_id, nodes.get(npc_id.as_str()))
                    && !set.contains(node.as_str())
                {
                    errs.push(format!("{ctx}: npc '{npc_id}' has no dialogue node '{node}'"));
                }
            }
            _ => {}
        };

        for r in &self.rules {
            let ctx = format!("rule '{}'", r.id);
            match &r.when {
                RuleCondition::OnActorInteracted { actor_id } | RuleCondition::OnActorDestroyed { actor_id } => {
                    if !actors.contains(actor_id) {
                        errs.push(format!("{ctx}: unknown actor '{actor_id}'"));
                    }
                }
                RuleCondition::OnTriggerEntered { trigger_id } => {
                    if !triggers.contains(trigger_id) {
                        errs.push(format!("{ctx}: unknown trigger '{trigger_id}'"));
                    }
                }
                RuleCondition::OnNpcTalked { npc_id }
                | RuleCondition::OnDialogueChoice { npc_id, .. }
                | RuleCondition::OnNpcDefeated { npc_id } => check_npc(&ctx, npc_id, &mut errs),
                RuleCondition::OnQuestCompleted { quest_id } => {
                    if !quests.contains(quest_id.as_str()) {
                        errs.push(format!("{ctx}: unknown quest '{quest_id}'"));
                    }
                }
                RuleCondition::OnLevelStart | RuleCondition::OnItemCollected { .. } => {}
            }
            for a in &r.actions {
                check_action(&ctx, a, &mut errs);
            }
        }

        for n in &self.npcs {
            let set = &nodes[n.id.as_str()];
            for node in &n.dialogue {
                for c in &node.choices {
                    let ctx = format!("npc '{}' dialogue node '{}' choice '{}'", n.id, node.id, c.label);
                    if let Some(next) = &c.next_node
                        && !set.contains(next.as_str())
                    {
                        errs.push(format!("{ctx}: unknown next_node '{next}'"));
                    }
                    for a in &c.actions {
                        check_action(&ctx, a, &mut errs);
                    }
                }
            }
        }

        for c in &self.constraints {
            for actor in std::iter::once(&c.actor_a).chain(c.actor_b.iter()) {
                if !actors.contains(actor) {
                    errs.push(format!("constraint '{}': unknown actor '{actor}'", c.id));
                }
            }
        }

        if errs.is_empty() { Ok(()) } else { Err(errs.join("; ")) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{RuleAction, RuleCondition};

    fn minimal_blueprint() -> LevelBlueprint {
        let toml = r#"
name = "test"

[spawn]
room = "main"
x = 0.5
y = 0.5

[[rooms]]
id = "main"
width = 2
depth = 2
"#;
        LevelBlueprint::from_toml_str(toml).expect("minimal blueprint should parse")
    }

    #[test]
    fn compile_rejects_non_finite_pose_fields() {
        let mut bp = minimal_blueprint();
        bp.spawn.x = f32::NAN;
        assert!(bp.compile().is_err());

        let mut bp = minimal_blueprint();
        bp.spawn.y = f32::INFINITY;
        assert!(bp.compile().is_err());

        let mut bp = minimal_blueprint();
        bp.spawn.yaw_deg = f32::NAN;
        assert!(bp.compile().is_err());
    }

    #[test]
    fn check_references_catches_unknown_close_door() {
        let mut bp = minimal_blueprint();
        bp.rules.push(EventRuleDef {
            id: "close_missing".into(),
            once: true,
            when: RuleCondition::OnLevelStart,
            require_item: None,
            actions: vec![RuleAction::CloseDoor { door_id: "missing_door".into() }],
        });
        let err = bp.check_references().expect_err("unknown CloseDoor door_id must fail");
        assert!(err.contains("missing_door"), "unexpected error: {err}");
    }
}
