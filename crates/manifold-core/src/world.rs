//! Core spatial data model for both Euclidean and Non-Euclidean worlds.
//!
//! A [`World`] is a manifold composed of unit-square local charts ([`Cell`]s, where `1.0` =
//! [`crate::consts::CELL_METERS`] meters) stitched along their four cardinal edges ([`Edge`]s).
//!
//! - In **Euclidean** worlds ([`GeometryMode::Euclidean`]), cells glue with standard planar
//!   adjacency so global `(X, Y, Z)` coordinates map 1-to-1 onto `(CellId, local_xyz)`.
//! - In **Non-Euclidean** or **Hybrid** worlds ([`GeometryMode::NonEuclidean`], [`GeometryMode::Hybrid`]),
//!   edges can glue to arbitrary target cells, rotate frames, reverse orientation (`flip: true`),
//!   or shift elevation (`dz`), enabling impossible architecture, cone singularities, Möbius loops,
//!   TARDIS pocket interiors, and hyperbolic lattices with zero special-case rendering hacks.

use crate::consts::{CEIL, CELL_METERS, mat};
use serde::{Deserialize, Serialize};

/// Index of a cell in [`World::cells`].
pub type CellId = u32;

/// Sentinel indicating an unlinked edge (solid boundary or terminal exit).
pub const NO_CELL: CellId = u32::MAX;

/// Declares whether a world must obey global Euclidean embedding or permits non-Euclidean portals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryMode {
    /// Strict 3D Euclidean space: closed loops have zero curvature, zero `dz` drift, and no mirror flips.
    Euclidean,
    /// Arbitrary Riemannian chart-and-portal gluing permitted everywhere.
    NonEuclidean,
    /// Mostly Euclidean architecture connected by localized non-Euclidean portals.
    #[default]
    Hybrid,
}

/// Architectural opening or barrier standing on a cell edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum EdgeKind {
    /// Seamless open space between two adjacent cells.
    Open = 0,
    /// Solid floor-to-ceiling wall slab.
    #[default]
    Wall = 1,
    /// Standard 1-meter-wide doorway opening.
    Door = 2,
    /// Wide double-door / corridor archway opening.
    Wide = 3,
    /// Waist-to-head-height window opening (blocks walking, passes sight/light/rays).
    Window = 4,
    /// Interactive level exit / objective doorway with door leaf.
    Exit = 5,
    /// Tall grand archway opening.
    Arch = 6,
    /// Narrow vertical observation slit.
    Slit = 7,
    /// Low crawlspace / ventilation opening (passable only when crouched).
    Vent = 8,
}

/// Rectangular opening `[f0..f1]` horizontally along an edge (`0..1`) and `[z0..z1]` above the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub f0: f32,
    pub f1: f32,
    pub z0: f32,
    pub z1: f32,
}

impl EdgeKind {
    pub const COUNT: u8 = 9;

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Open,
            2 => Self::Door,
            3 => Self::Wide,
            4 => Self::Window,
            5 => Self::Exit,
            6 => Self::Arch,
            7 => Self::Slit,
            8 => Self::Vent,
            _ => Self::Wall,
        }
    }

    pub fn has_slab(self) -> bool {
        self != Self::Open
    }

    /// Centered opening geometry (`f0 + f1 == 1.0` so symmetric or mirrored gluings always align).
    pub fn opening(self) -> Option<Opening> {
        let o = |f0, f1, z0, z1| Some(Opening { f0, f1, z0, z1 });
        match self {
            Self::Open | Self::Wall => None,
            Self::Door | Self::Exit => o(0.26, 0.74, 0.0, 1.05),
            Self::Wide => o(0.10, 0.90, 0.0, 1.10),
            Self::Window => o(0.20, 0.80, 0.45, 0.95),
            Self::Arch => o(0.14, 0.86, 0.0, 1.20),
            Self::Slit => o(0.46, 0.54, 0.0, 1.15),
            Self::Vent => o(0.30, 0.70, 0.0, 0.48),
        }
    }

    pub fn see_through(self) -> bool {
        !matches!(self, Self::Wall | Self::Exit)
    }

    pub fn walkable(self) -> bool {
        matches!(self, Self::Open | Self::Door | Self::Wide | Self::Arch)
    }

    pub fn crawlable(self) -> bool {
        self.walkable() || self == Self::Vent
    }
}

/// Directed portal/boundary record on one cardinal edge (`0=East, 1=North, 2=West, 3=South`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub to: CellId,
    pub to_edge: u8,
    pub flip: bool,
    pub kind: EdgeKind,
    pub dz: f32,
    pub decor: u8,
    pub decor_seed: u8,
    /// Arrival side of a one-way portal: rays, light and sound cross this edge, but a walking
    /// body's centre may not (see [`crate::builder::WorldBuilder::link_one_way`]). The player
    /// controller and rigid bodies obey it too (see [`crate::motion::centre_crosses_no_return`]);
    /// shots and particles cross it.
    #[serde(default)]
    pub no_return: bool,
    /// Per-edge wall-material override and opening-frame tint of this face (see [`crate::visuals`]).
    #[serde(default, skip_serializing_if = "crate::visuals::EdgeVisuals::is_none")]
    pub visuals: crate::visuals::EdgeVisuals,
}

impl Edge {
    pub const WALL: Edge = Edge {
        to: NO_CELL,
        to_edge: 0,
        flip: false,
        kind: EdgeKind::Wall,
        dz: 0.0,
        decor: 0,
        decor_seed: 0,
        no_return: false,
        visuals: crate::visuals::EdgeVisuals::NONE,
    };

    pub fn linked(&self) -> bool {
        self.to != NO_CELL
    }

    /// True if a walking body may cross this edge (linked and not the arrival side of a one-way portal).
    pub fn walk_through(&self) -> bool {
        self.linked() && !self.no_return
    }
}

impl Default for Edge {
    fn default() -> Self {
        Self::WALL
    }
}

/// Planar floor or ceiling surface `z(x, y) = z + gx * (x - 0.5) + gy * (y - 0.5)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    pub z: f32,
    #[serde(default)]
    pub gx: f32,
    #[serde(default)]
    pub gy: f32,
}

impl Plane {
    pub const fn flat(z: f32) -> Self {
        Self { z, gx: 0.0, gy: 0.0 }
    }

    pub const fn sloped(z: f32, gx: f32, gy: f32) -> Self {
        Self { z, gx, gy }
    }

    pub fn at(&self, x: f32, y: f32) -> f32 {
        self.z + self.gx * (x - 0.5) + self.gy * (y - 0.5)
    }

    /// The plane fitted to four corner heights of a cell (south-west `(0, 0)`, south-east `(1, 0)`,
    /// north-west `(0, 1)`, north-east `(1, 1)`): the mean height at the centre with the mean
    /// slopes. Exact where the corners lie in a plane; for a twisted quad the four edge midpoints
    /// are still exact.
    pub fn from_corners(sw: f32, se: f32, nw: f32, ne: f32) -> Self {
        Self::sloped((sw + se + nw + ne) * 0.25, ((se - sw) + (ne - nw)) * 0.5, ((nw - sw) + (ne - se)) * 0.5)
    }
}

/// Emissive ceiling area-light state of a cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Light {
    #[default]
    None = 0,
    On = 1,
    Flicker = 2,
    Dead = 3,
}

impl Light {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::On,
            2 => Self::Flicker,
            3 => Self::Dead,
            _ => Self::None,
        }
    }

    pub fn lit(self) -> bool {
        matches!(self, Self::On | Self::Flicker)
    }
}

fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}

/// One unit-square spatial chart (`x` East `0..1`, `y` North `0..1`, `z` Up).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub edges: [Edge; 4],
    pub floor: Plane,
    pub ceil: Plane,
    pub floor_mat: u8,
    /// Optional second floor material on one side of a straight line through the cell (drawn
    /// only: physics and footsteps use `floor_mat`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_blend: Option<FloorBlend>,
    /// Optional extra floor materials weighted at the cell's corners, with irregular borders that
    /// do not follow the cell grid, or a corner layer under a straight line layer (a road's edge,
    /// a strip narrower than a cell); drawn only, like `floor_blend`, which a valid splat replaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_splat: Option<FloorSplat>,
    /// Optional water surface over the cell: a plane that everything below it is seen through
    /// (drawn only; see [`WaterSurface`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<WaterSurface>,
    /// Where this cell sits in its patch's continuous texture space (filled by `WorldBuilder::grid`).
    #[serde(default, skip_serializing_if = "UvOrigin::is_zero")]
    pub uv_origin: UvOrigin,
    pub ceil_mat: u8,
    /// Material of the cell's walls, pillars and box-mapped props, and also of its step faces:
    /// a riser (where a neighbour's floor is lower at a shared edge, drawn with the HIGHER cell's
    /// `wall_mat`) and a soffit (a ceiling step). Per-edge `EdgeVisuals::wall_mat` applies to wall
    /// slabs and exit panels only. Terrain should set it to the ground material
    /// (`WorldBuilder::match_wall_mats_to_floor`), or its steps show the default `mat::PLASTER`.
    pub wall_mat: u8,
    /// Bitmask for corners `0=SE, 1=NE, 2=NW, 3=SW`.
    pub pillars: u8,
    pub light: Light,
    /// Photometric luminaire profile index into `LightProfiles` (`0` = default ceiling panel).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub light_profile: u16,
    pub zone: u8,
    pub prop: u8,
    pub prop_seed: u8,
    pub decal: u8,
    pub decal_seed: u8,
    pub flags: u16,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            edges: [Edge::WALL; 4],
            floor: Plane::flat(0.0),
            ceil: Plane::flat(CEIL),
            floor_mat: mat::CONCRETE,
            floor_blend: None,
            floor_splat: None,
            water: None,
            uv_origin: UvOrigin::ZERO,
            ceil_mat: mat::CEIL_TILE,
            wall_mat: mat::PLASTER,
            pillars: 0,
            light: Light::None,
            light_profile: 0,
            zone: 0,
            prop: 0,
            prop_seed: 0,
            decal: 0,
            decal_seed: 0,
            flags: 0,
        }
    }
}

pub use crate::splat::{FloorLine, FloorSplat};
pub use crate::water::WaterSurface;

/// Second floor material of a cell on one side of a straight line (`Cell::floor_blend`).
/// With `n = (cos angle, sin angle)` and `d = dot(p - (0.5, 0.5), n) - offset` for a cell-local
/// floor point `p`, the floor uses `mat` where `d > 0` and the cell's `floor_mat` elsewhere,
/// blending over a band `width` cells wide centred on the line (`0` = sharp edge, at most
/// `0.5`). Values that fail [`FloorBlend::check`] are drawn without a blend.
///
/// Primary rays blend the two materials across the band; reflections and bounce light see the
/// material of the side they hit, without blending. On the GPU the direction is stored as two
/// 16-bit values and the width in 1/510-cell steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FloorBlend {
    pub mat: u8,
    pub angle: f32,
    pub offset: f32,
    #[serde(default)]
    pub width: f32,
}

impl FloorBlend {
    /// `Err` for a non-finite angle, offset or width, or a width outside `0..=0.5`.
    pub fn check(&self) -> Result<(), String> {
        if !self.angle.is_finite() || !self.offset.is_finite() || !self.width.is_finite() {
            return Err(format!(
                "floor blend: angle {}, offset {} and width {} must be finite",
                self.angle, self.offset, self.width
            ));
        }
        if !(0.0..=0.5).contains(&self.width) {
            return Err(format!("floor blend: width {} is outside 0..=0.5 cells", self.width));
        }
        Ok(())
    }
}

/// Where a cell sits in its patch's continuous texture space ([`Cell::uv_origin`]). The
/// texture-space point of the cell-local floor point `p` (cells) is `(x, y) + M p`, where `M`
/// mirrors `p.x` when `mirror` is set and then turns by `turn` quarter turns counter-clockwise.
/// `x` and `y` are kept modulo 256. Filled by [`crate::builder::WorldBuilder::grid`]; join patches
/// with `set_uv_origin` / `match_uv_origin`. Used only by material overrides that opt in to world
/// coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UvOrigin {
    pub x: u8,
    pub y: u8,
    /// Quarter turns counter-clockwise, `0..=3` (packed modulo 4).
    #[serde(default)]
    pub turn: u8,
    #[serde(default)]
    pub mirror: bool,
}

impl UvOrigin {
    pub const ZERO: UvOrigin = UvOrigin { x: 0, y: 0, turn: 0, mirror: false };

    pub fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }

    /// `Err` when `turn > 3`.
    pub fn check(&self) -> Result<(), String> {
        if self.turn > 3 {
            return Err(format!("uv_origin: turn {} is outside 0..=3", self.turn));
        }
        Ok(())
    }

    /// Integer rows of `M` (`[[m00, m01], [m10, m11]]`, entries `-1`, `0`, or `1`).
    pub(crate) fn matrix_i32(&self) -> [[i32; 2]; 2] {
        let s = if self.mirror { -1 } else { 1 };
        match self.turn & 3 {
            0 => [[s, 0], [0, 1]],
            1 => [[0, -1], [s, 0]],
            2 => [[-s, 0], [0, -1]],
            _ => [[0, 1], [-s, 0]],
        }
    }

    /// `M` as rows `[[m00, m01], [m10, m11]]` (entries `0` or `+-1`).
    pub fn matrix(&self) -> [[f32; 2]; 2] {
        let m = self.matrix_i32();
        [[m[0][0] as f32, m[0][1] as f32], [m[1][0] as f32, m[1][1] as f32]]
    }

    /// Texture-space point of cell-local `p`: `(x, y) + M p` (CPU twin of WGSL `cell_world_uv`).
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let m = self.matrix();
        [
            self.x as f32 + m[0][0] * p[0] + m[0][1] * p[1],
            self.y as f32 + m[1][0] * p[0] + m[1][1] * p[1],
        ]
    }

    /// The origin whose matrix is `m` (a signed permutation; `None` otherwise) and whose corner
    /// point is `corner` (any integers; reduced modulo 256 with `rem_euclid`).
    pub fn from_parts(corner: [i32; 2], m: [[i32; 2]; 2]) -> Option<UvOrigin> {
        let det = m[0][0].checked_mul(m[1][1])?.checked_sub(m[0][1].checked_mul(m[1][0])?)?;
        if det.abs() != 1 {
            return None;
        }
        let mirror = det < 0;
        let r = if mirror { [[-m[0][0], m[0][1]], [-m[1][0], m[1][1]]] } else { m };
        let turn = match r {
            [[1, 0], [0, 1]] => 0,
            [[0, -1], [1, 0]] => 1,
            [[-1, 0], [0, -1]] => 2,
            [[0, 1], [-1, 0]] => 3,
            _ => return None,
        };
        Some(UvOrigin { x: corner[0].rem_euclid(256) as u8, y: corner[1].rem_euclid(256) as u8, turn, mirror })
    }
}

/// Position and orientation inside a specific cell's coordinate chart.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub cell: CellId,
    pub x: f32,
    pub y: f32,
    /// Heading in radians (`0` = East `+x`, `FRAC_PI_2` = North `+y`).
    pub yaw: f32,
    /// True if an odd number of orientation-reversing (`flip: true`) portals were crossed.
    #[serde(default)]
    pub mirror: bool,
}

impl Pose {
    pub const fn new(cell: CellId, x: f32, y: f32, yaw: f32) -> Self {
        Self { cell, x, y, yaw, mirror: false }
    }
}

fn default_sun_illuminance_lux() -> f32 {
    100_000.0
}

fn default_sun_angular_radius() -> f32 {
    0.00465
}

fn is_default_sun_illuminance_lux(v: &f32) -> bool {
    *v == default_sun_illuminance_lux()
}

fn is_default_sun_angular_radius(v: &f32) -> bool {
    *v == default_sun_angular_radius()
}

fn is_default_sky_model(v: &SkyModel) -> bool {
    *v == SkyModel::default()
}

fn default_map_intensity() -> f32 {
    1.0
}

fn is_default_map_intensity(v: &f32) -> bool {
    *v == default_map_intensity()
}

fn default_turbidity() -> f32 {
    2.0
}

fn is_default_turbidity(v: &f32) -> bool {
    *v == default_turbidity()
}

fn default_ground_albedo() -> [f32; 3] {
    [0.3, 0.3, 0.3]
}

fn is_default_ground_albedo(v: &[f32; 3]) -> bool {
    *v == default_ground_albedo()
}

fn is_default_height_fog(v: &HeightFog) -> bool {
    *v == HeightFog::default()
}

pub use crate::sky::{CloudLayer, MoonSettings, NightSky};

/// Which sky the physical shading model uses (ignored in stylised mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkyModel {
    /// Today's zenith/horizon gradient with its sun halos, as a map (clouds: `SkySettings::clouds`).
    #[default]
    Gradient,
    /// Physical atmosphere: sky and sun colour from the sun's elevation, turbidity, and ground.
    Physical,
    /// The environment map set with `Renderer::set_environment_map` (falls back to Gradient,
    /// warned once, when none is set).
    Map,
}

/// Physical-mode fog shape and colour (stylised mode ignores it). Density is `density`, or
/// `FrameScene::fog_density` when that is `None`, per cell at `base_height`; it falls by a factor
/// `e` every `1 / falloff` cells above it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeightFog {
    /// Per cell of height; `0` = uniform fog (default).
    pub falloff: f32,
    /// Root-frame `z` (cells) where the density is `fog_density` (default `0`).
    pub base_height: f32,
    /// Henyey-Greenstein `g` of an extra sun glow in the fog; `0` = no extra sun term (default).
    /// At ray quality `High` and `Ultra` the glow seen by the camera is shadowed (light shafts;
    /// `manifold_render::RenderConfig::fog_shafts`); reflections and indirect light see it
    /// unshadowed.
    pub phase_g: f32,
    /// Largest opacity the fog reaches (`0..=1`, default `1`).
    pub max_opacity: f32,
    /// Linear in-scatter albedo; tints the sky light the fog scatters (default `[1, 1, 1]`).
    pub albedo: [f32; 3],
    /// Physical-mode fog density per cell at `base_height`. `None` (default) uses the level's
    /// `fog_density`, which stylised shading also uses, with another meaning (there it fades to
    /// `fog_color` over distance); set this in a game that supports both models so each has its
    /// own value. Negative counts as 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub density: Option<f32>,
}

impl Default for HeightFog {
    fn default() -> Self {
        Self { falloff: 0.0, base_height: 0.0, phase_g: 0.0, max_opacity: 1.0, albedo: [1.0, 1.0, 1.0], density: None }
    }
}

/// Optional cylindrical horizon backdrop composited into the physical environment map at upload.
///
/// Pixels are row-major sRGB straight-alpha RGBA8 (`width * height * 4` bytes; row 0 is the top
/// at `max_elevation`, row `height - 1` is the bottom at `min_elevation`). Azimuth matches the
/// equirectangular sky convention (`u = 0.5` faces `+x` before `yaw`, increasing `u` turns
/// clockwise when looking outward so images appear unmirrored; `yaw` turns counter-clockwise
/// about `+z`).
///
/// Linearized RGB is scaled by `intensity` (cd/m2 at full white) and alpha-blended over the sky
/// source before GGX prefiltering and L2 SH projection, so primary sky, far-field pixels,
/// reflections, fog in-scatter, and irradiance probes all see the backdrop consistently with zero
/// extra GPU bindings. Ignored in stylised mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Backdrop {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Bottom elevation angle in radians (clamped to `[-pi/2, pi/2]`; must be `< max_elevation`).
    pub min_elevation: f32,
    /// Top elevation angle in radians (clamped to `[-pi/2, pi/2]`).
    pub max_elevation: f32,
    /// Counter-clockwise azimuth rotation about `+z` in radians.
    pub yaw: f32,
    /// Linear radiance scale in cd/m2 for a white (`255`) backdrop pixel.
    pub intensity: f32,
}

impl Backdrop {
    /// Construct a validated cylindrical backdrop with `yaw = 0.0` and `intensity = 1000.0` cd/m2.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>, min_elevation: f32, max_elevation: f32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("backdrop dimensions {width}x{height} must be non-zero"));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("backdrop dimensions {width}x{height} overflow"))?;
        if rgba.len() != expected {
            return Err(format!("backdrop expected {expected} RGBA bytes for {width}x{height}, got {}", rgba.len()));
        }
        if !min_elevation.is_finite() || !max_elevation.is_finite() {
            return Err("backdrop elevation bounds must be finite".to_string());
        }
        let min_el = min_elevation.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        let max_el = max_elevation.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        if max_el <= min_el + 1.0e-6 {
            return Err(format!(
                "backdrop max_elevation ({max_elevation}) must exceed min_elevation ({min_elevation})"
            ));
        }
        Ok(Self { width, height, rgba, min_elevation: min_el, max_elevation: max_el, yaw: 0.0, intensity: 1000.0 })
    }

    /// Set the counter-clockwise rotation about `+z` in radians.
    pub fn with_yaw(mut self, yaw: f32) -> Self {
        self.yaw = yaw;
        self
    }

    /// Set the radiance scale in cd/m2 for a white (`255`) backdrop texel.
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }
}

/// Outdoor directional sun and sky dome lighting configuration (active when any cell uses `mat::SKY`).
///
/// The two shading models read different fields. Stylised shading reads `zenith_color`,
/// `horizon_color`, `sun_dir`, `sun_color` and `sun_intensity`. Physical shading reads `sun_dir`
/// and the physical fields; of the stylised ones it uses the colours and `sun_intensity` only
/// with [`SkyModel::Gradient`] (as the look of the dome, scaled by `sun_illuminance_lux`), and
/// the level's `fog_color` not at all (fog is tinted by `height_fog.albedo`).
/// [`crate::physical_sky_notes`] lists the stylised values a level sets that physical shading
/// will ignore.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkySettings {
    pub enabled: bool,
    pub zenith_color: [f32; 3],
    pub horizon_color: [f32; 3],
    /// Normalized direction *towards* the sun in root frame.
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    /// Stylised multiplier; physical shading uses `sun_illuminance_lux` (this value only scales
    /// the glow around the sun in the physical `Gradient` sky; [`SkySettings::lux_from_stylised`]
    /// maps one onto the other, with 2.6 as a clear noon). The default is 2.0; before it
    /// was 2.6, a hard midday sun under which pale surfaces facing the sun came close to white
    /// and dark ones in shade close to black (the shipped levels set their own value, many of
    /// them 2.6). Sunlit ground is still many times brighter than ground in shade: lower it
    /// further (and brighten `zenith_color` / `horizon_color`, which light the shade) for less
    /// contrast; [`SkySettings::soft_daylight`] is such a setting.
    pub sun_intensity: f32,
    /// Sun illuminance at normal incidence in lux (physical shading only; default 100,000, a
    /// clear noon, whatever `sun_intensity` says: set it for dusk, an overcast day or a moon,
    /// see [`SkySettings::OVERCAST_LUX`] and [`SkySettings::FULL_MOON_LUX`]).
    #[serde(default = "default_sun_illuminance_lux", skip_serializing_if = "is_default_sun_illuminance_lux")]
    pub sun_illuminance_lux: f32,
    /// Angular radius of the sun disc in radians (physical shading only; default 0.00465, the real sun).
    #[serde(default = "default_sun_angular_radius", skip_serializing_if = "is_default_sun_angular_radius")]
    pub sun_angular_radius: f32,
    /// Physical mode only: which sky model (`Gradient` = today's).
    #[serde(default, skip_serializing_if = "is_default_sky_model")]
    pub model: SkyModel,
    /// Physical `Map` model: counter-clockwise turn of the map about +z, radians.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub map_yaw: f32,
    /// Physical `Map` model: cd/m2 per unit of the map file's values.
    #[serde(default = "default_map_intensity", skip_serializing_if = "is_default_map_intensity")]
    pub map_intensity: f32,
    /// Physical sky: haze (Preetham turbidity, 1 = no aerosol, 2 = clear, 6 = hazy).
    #[serde(default = "default_turbidity", skip_serializing_if = "is_default_turbidity")]
    pub turbidity: f32,
    /// Physical `Gradient` and `Physical` models: linear albedo of the ground below the horizon.
    #[serde(default = "default_ground_albedo", skip_serializing_if = "is_default_ground_albedo")]
    pub ground_albedo: [f32; 3],
    /// Physical mode: fog shape and colour.
    #[serde(default, skip_serializing_if = "is_default_height_fog")]
    pub height_fog: HeightFog,
    /// Physical `Physical` model: an optional moon (off by default).
    #[serde(default, skip_serializing_if = "crate::sky::is_default_moon")]
    pub moon: MoonSettings,
    /// Physical `Physical` model: airglow and stars (off by default).
    #[serde(default, skip_serializing_if = "crate::sky::is_default_night")]
    pub night: NightSky,
    /// Physical `Gradient` and `Physical` models: a procedural cloud layer (none by default).
    #[serde(default, skip_serializing_if = "crate::sky::is_default_clouds")]
    pub clouds: CloudLayer,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            zenith_color: [0.10, 0.24, 0.58],
            horizon_color: [0.55, 0.70, 0.88],
            sun_dir: [0.4472136, 0.35777086, 0.8198916],
            sun_color: [1.0, 0.96, 0.88],
            sun_intensity: 2.0,
            sun_illuminance_lux: default_sun_illuminance_lux(),
            sun_angular_radius: default_sun_angular_radius(),
            model: SkyModel::Gradient,
            map_yaw: 0.0,
            map_intensity: default_map_intensity(),
            turbidity: default_turbidity(),
            ground_albedo: default_ground_albedo(),
            height_fog: HeightFog::default(),
            moon: MoonSettings::default(),
            night: NightSky::default(),
            clouds: CloudLayer::default(),
        }
    }
}

impl SkySettings {
    /// An enabled sky with softer daylight than [`SkySettings::default`] for stylised shading: a
    /// weaker sun (`sun_intensity` 1.8 instead of 2.0) under a brighter sky, so sunlit surfaces
    /// keep their colour and shaded ones stay readable (about two thirds of the default's
    /// contrast between sun and shade, half of the old 2.6 default's). Physical shading takes its
    /// sun from `sun_illuminance_lux` and is changed only through the sky colours (and sun glow)
    /// of the `Gradient` model; since that is the intent, [`crate::physical_sky_notes`] does not
    /// report the preset's sun ([`SkySettings::SOFT_DAYLIGHT_SUN_INTENSITY`]).
    pub fn soft_daylight() -> Self {
        Self {
            enabled: true,
            zenith_color: [0.20, 0.36, 0.66],
            horizon_color: [0.66, 0.78, 0.92],
            sun_intensity: Self::SOFT_DAYLIGHT_SUN_INTENSITY,
            ..Self::default()
        }
    }
}

/// Unit direction towards the sun in the root frame (`+z` up) for `latitude_deg` (north positive),
/// `day_of_year` (`1` = 1 January, fractional allowed), `hour` (local solar time, `12` = solar
/// noon), and `north_yaw` (radians: north is the root `+y` axis turned counter-clockwise by this
/// angle; east is north turned clockwise by 90 deg).
///
/// Uses Spencer's (1971) solar declination formula without equation of time or atmospheric
/// refraction (error under ~1 deg). Non-finite inputs return [`SkySettings::default`]'s `sun_dir`.
pub fn sun_from_time(latitude_deg: f32, day_of_year: f32, hour: f32, north_yaw: f32) -> [f32; 3] {
    if !latitude_deg.is_finite() || !day_of_year.is_finite() || !hour.is_finite() || !north_yaw.is_finite() {
        return SkySettings::default().sun_dir;
    }
    let g = std::f64::consts::TAU * (f64::from(day_of_year) - 1.0 + (f64::from(hour) - 12.0) / 24.0) / 365.0;
    let delta = 0.006918 - 0.399912 * g.cos() + 0.070257 * g.sin() - 0.006758 * (2.0 * g).cos()
        + 0.000907 * (2.0 * g).sin()
        - 0.002697 * (3.0 * g).cos()
        + 0.00148 * (3.0 * g).sin();
    let h = (f64::from(hour) - 12.0) * std::f64::consts::PI / 12.0;
    let phi = f64::from(latitude_deg).clamp(-90.0, 90.0).to_radians();

    let e = -delta.cos() * h.sin();
    let n = delta.sin() * phi.cos() - delta.cos() * phi.sin() * h.cos();
    let u = delta.sin() * phi.sin() + delta.cos() * phi.cos() * h.cos();

    let ny = f64::from(north_yaw);
    let (sny, cny) = ny.sin_cos();
    let x = e * cny - n * sny;
    let y = e * sny + n * cny;
    let z = u;
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1.0e-12 && len.is_finite() {
        [(x / len) as f32, (y / len) as f32, (z / len) as f32]
    } else {
        SkySettings::default().sun_dir
    }
}

/// Optional declarative physics & combat parameters attached to an actor.
///
/// The collider keys (`radius`, `half_extents`, `height`, `pushable`) are opt-in: left at their
/// defaults, the collider follows the automatic rule. Bad values (not finite, negative, a box with
/// a zero side) are reported in the session's `setup_warnings` when the body is built, and the
/// automatic value is used. Colliders are meant to fit within about one cell of the actor's
/// cell: the player is tested against bodies within two portal steps (and up to eight for larger
/// footprints) and a dynamic body only against the walls of its own cell. Rays and projectiles
/// hit a body's shape wherever it reaches, also over a cell edge or through a portal. Interaction
/// reach is measured from the actor's centre, not from its collider.
///
/// Unknown keys are an error when a blueprint or level is parsed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActorPhysicsDef {
    /// Dynamic rigid-body mass in kg (`0.0` = static / kinematic collider or auto-inferred by mesh).
    #[serde(default)]
    pub mass: f32,
    /// Bounce restitution (`0.0..0.95`).
    #[serde(default)]
    pub restitution: f32,
    /// Maximum hit points (`0.0` = indestructible unless auto-inferred by archetype/mesh).
    #[serde(default)]
    pub health: f32,
    #[serde(default)]
    pub destructible: bool,
    /// Blast radius in cell units when destroyed (`0.0` = non-explosive).
    #[serde(default)]
    pub explosive_radius: f32,
    #[serde(default)]
    pub explosive_force: f32,
    /// Collider radius in cells (cylinder). `0.0` = automatic (`0.20 * scale`, clamped to
    /// `0.10..=0.34`). Not multiplied by `scale`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub radius: f32,
    /// Box collider half sizes in cells: `[along the actor's facing (yaw), across it, half height]`.
    /// All zero = no box (the cylinder is used). When set, the box replaces the cylinder: the
    /// player is pushed out of (and stands on) the box's footprint turned with the actor's yaw;
    /// body-to-body contacts, the stalker catch and a dynamic body's contacts with walls use a circle
    /// of the larger half size, and rays and projectiles hit the turned box itself. Not multiplied
    /// by `scale`.
    #[serde(default, skip_serializing_if = "is_zero3")]
    pub half_extents: [f32; 3],
    /// Collider height in cells for the cylinder. `0.0` = automatic (mesh height x scale, clamped to
    /// `0.24..=1.35`). Not multiplied by `scale`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub height: f32,
    /// Whether the player can shove or pick up (gravity grabber) the body. `None` = automatic (the
    /// meshes in `manifold_gameplay::DEFAULT_PUSHABLE_MESHES`); `Some(true)` = like those (a dynamic
    /// 15 kg body, restitution 0.28, unless `mass` / `restitution` are set); `Some(false)` = never
    /// shoved or picked up; a listed mesh keeps its 15 kg dynamic body (it falls, blasts move it).
    /// Ignored for stalker actors (archetype `stalker_ai`, `hostile` or `enemy`), which always get a
    /// static hitbox.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pushable: Option<bool>,
    /// Whether NPCs are stopped by the body (`[actors.physics] blocks_npcs = true`): a wall, a
    /// barricade, a gate. `None` or `Some(false)` = NPCs walk through it, as they do through
    /// every body by default. An NPC stopped by it is reported with `GameEvent::NpcBlocked`.
    /// Stalker actors are not stopped by bodies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks_npcs: Option<bool>,
}

/// Declarative actor placement stored in level metadata / blueprints for gameplay instantiation.
///
/// `pose` is local to its cell, in cells. The visible wall surface sits `WALL_T` (0.06) cells inside
/// the cell edge, so an actor closer than that to an edge is inside the wall and invisible; for
/// paintings, signs, lamps and turrets use [`World::wall_mount_pose`] (or
/// [`crate::topo::wall_mount_pose`]) to get a pose in front of the wall, facing into the cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActorSpawnDef {
    pub id: String,
    pub archetype: String,
    pub pose: Pose,
    #[serde(default)]
    pub z_offset: f32,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub mesh_asset: Option<String>,
    #[serde(default)]
    pub audio_asset: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    /// Name shown to the player in the interaction prompt (`Collect <name>`) and in the built-in
    /// `collected` / `activated` messages. `None`: the prompt shows the id with underscores as
    /// spaces and the messages show the id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Whole label of this actor's interaction prompt (for example `"Hold to pet"`), replacing
    /// `Collect <name>` / `Interact with <name>`. `None`: the built-in label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interact_prompt: Option<String>,
    /// How near (in cells, a straight line in the player's view) the player must be to interact
    /// with this actor or see its prompt; a clear line from the player's eye is needed as well.
    /// `None`, or a value that is not a finite number > 0, means 1.65
    /// (`manifold_gameplay::DEFAULT_ACTOR_INTERACT_RADIUS`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interact_radius: Option<f32>,
    #[serde(default)]
    pub physics: ActorPhysicsDef,
    /// Speeds, hearing, catch margin and threat range of a `stalker_ai` actor (ignored by other
    /// archetypes). Copied to `Actor::stalker` at spawn, where a game may change it at run time.
    #[serde(default, skip_serializing_if = "StalkerTuning::is_default")]
    pub stalker: StalkerTuning,
    /// Pitch of the mesh in radians after `pose.yaw` (positive raises its forward axis, like
    /// `Camera::pitch`). Visual only: the physics collider does not tilt.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pitch: f32,
    /// Roll of the mesh in radians about its forward axis after pitch (positive raises its right
    /// side, like `Camera::roll`). Visual only.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub roll: f32,
    /// The mesh's glowing parts light the scene (default `true`). `false`: in physical shading
    /// no area light is fitted from this actor's mesh and its glow adds no bounce light; it is
    /// still seen glowing. Copied to `Actor::emits_light` at spawn.
    #[serde(default = "default_true_w", skip_serializing_if = "is_true_w")]
    pub emits_light: bool,
}

fn is_true_w(v: &bool) -> bool {
    *v
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn is_zero3(v: &[f32; 3]) -> bool {
    v.iter().all(|c| *c == 0.0)
}

fn default_scale() -> f32 {
    1.0
}

impl Default for ActorSpawnDef {
    /// A static prop called `""` in the middle of cell 0, scale 1, no mesh, no physics.
    fn default() -> Self {
        Self {
            id: String::new(),
            archetype: "static_prop".into(),
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            mesh_asset: None,
            audio_asset: None,
            tag: None,
            display_name: None,
            interact_prompt: None,
            interact_radius: None,
            physics: ActorPhysicsDef::default(),
            stalker: StalkerTuning::default(),
            pitch: 0.0,
            roll: 0.0,
            emits_light: true,
        }
    }
}

impl ActorSpawnDef {
    /// [`ActorSpawnDef::default`] with `id`, `archetype` (as in blueprints: `"stalker_ai"`,
    /// `"turret"`, `"static_prop"`, ...) and `pose`.
    pub fn new(id: impl Into<String>, archetype: impl Into<String>, pose: Pose) -> Self {
        Self { id: id.into(), archetype: archetype.into(), pose, ..Self::default() }
    }
}

/// Geometric emitter shape of a dynamic light ([`DynamicLightDef::shape`]; the renderer's
/// `DynamicLightInput::shape`). A source with a size gives soft shadows in physical shading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum LightShape {
    #[default]
    Point = 0,
    Sphere = 1,
    Rect = 2,
    Disc = 3,
}

/// Photometric intensity units of a dynamic light ([`DynamicLightDef::units`]; the renderer's
/// `DynamicLightInput::units`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum LightUnits {
    /// Legacy stylised intensity scale (`DYN_CD_PER_UNIT` cd/unit in physical mode;
    /// sRGB `color` decoded by the shader).
    #[default]
    Stylised = 0,
    /// Luminous intensity in candela (cd = lm/sr); `color` is linear RGB.
    Candela = 1,
    /// Total luminous flux in lumens (lm), converted to axial candela per shape; `color` is linear RGB.
    /// A point or sphere gives `lm / 4 pi` cd, a one-sided rect or disc `lm / pi`, a two-sided one
    /// `lm / 2 pi`.
    ///
    /// The divisor is the shape's whatever the cone, so a spot light keeps the candela of the
    /// unspotted light it is cut from: narrowing the cone darkens the scene around the beam but
    /// not the beam, and the beam carries only part of the stated lumens. A spot (`spot_cos` =
    /// `c > 0.01`) ramps up from `c` to `c2 = min(c + 0.12, 0.999)` (a smoothstep in the cosine
    /// from the spot axis; a rect or disc is a spot about its normal). Far from the source:
    /// - point or sphere: the beam carries `(2 - c - c2) / 4` of the lumens, and a beam of flux
    ///   `F` needs `F / (pi (2 - c - c2))` cd ([`LightUnits::Candela`]), which is
    ///   `F / (2 pi (0.94 - c))` for `c <= 0.879`;
    /// - rect or disc: with `k = 1 - c2^2 + (c2 - c) (c + 0.7 (c2 - c))`, the beam carries `k` of
    ///   the lumens of a one-sided emitter and `k / 2` of a two-sided one (the spot cuts off its
    ///   back face), and a beam of flux `F` needs `F / (pi k)` cd.
    Lumens = 2,
}

/// Dynamic coloured point, spot or area light placed in a cell chart. Build it with a
/// constructor ([`DynamicLightDef::point`], [`DynamicLightDef::candela`],
/// [`DynamicLightDef::lumens`]) or with `..DynamicLightDef::default()`, so that new fields do not
/// break game code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicLightDef {
    pub id: String,
    pub cell: CellId,
    /// Position in `cell`'s chart (cells; `pos[2]` is an absolute height).
    pub pos: [f32; 3],
    /// Colour: sRGB-like for [`LightUnits::Stylised`] (the lighting pass raises it to 2.2),
    /// linear RGB for [`LightUnits::Candela`] and [`LightUnits::Lumens`].
    pub color: [f32; 3],
    /// Strength in `units`: stylised units (one unit is 13,659.84 cd in physical shading),
    /// candela, or lumens.
    pub intensity: f32,
    /// Reach in cells: the light is windowed to nothing at this distance. `<= 0` derives the
    /// reach from the intensity (where the light falls below 0.25 lux, at most 32 cells).
    pub radius: f32,
    #[serde(default)]
    pub flicker: f32,
    /// Optional spotlight direction (`[0, 0, 0]` = omnidirectional point light); for
    /// [`LightShape::Rect`] and [`LightShape::Disc`] the emitter's normal (zero = downward).
    #[serde(default)]
    pub spot_dir: [f32; 3],
    #[serde(default)]
    pub spot_cos: f32,
    /// What `intensity` and `color` mean (default [`LightUnits::Stylised`], the historical scale).
    #[serde(default)]
    pub units: LightUnits,
    /// Emitter shape (default [`LightShape::Point`]). In physical shading a `Sphere`, `Rect` or
    /// `Disc` source casts soft shadows whose penumbra follows `half_size`; stylised shading
    /// lights from the centre whatever the shape.
    #[serde(default)]
    pub shape: LightShape,
    /// Source size in cells: `[radius, 0]` for `Sphere` and `Disc`, `[half_width, half_height]`
    /// for `Rect`; ignored for `Point`.
    #[serde(default)]
    pub half_size: [f32; 2],
    /// In-plane axes of a `Rect` / `Disc` emitter in `cell`'s chart (zero = derived from the
    /// normal `spot_dir`).
    #[serde(default)]
    pub axis_u: [f32; 3],
    #[serde(default)]
    pub axis_v: [f32; 3],
    /// A `Rect` / `Disc` emitter radiates from both faces.
    #[serde(default)]
    pub two_sided: bool,
    /// The light is shadowed in physical shading (default `true`; shadowed lights are sampled
    /// with shadow rays). `false` lights through walls and meshes, as every dynamic light does
    /// in stylised shading.
    #[serde(default = "default_true_w")]
    pub casts_shadow: bool,
    /// Photometric profile index of the renderer's light profiles (`0` = none).
    #[serde(default)]
    pub profile_id: u16,
}

impl Default for DynamicLightDef {
    /// A white stylised point light of intensity 1 and reach 3 cells in cell 0, shadowed.
    fn default() -> Self {
        Self {
            id: String::new(),
            cell: 0,
            pos: [0.5, 0.5, 0.8],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            radius: 3.0,
            flicker: 0.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            units: LightUnits::Stylised,
            shape: LightShape::Point,
            half_size: [0.0; 2],
            axis_u: [0.0; 3],
            axis_v: [0.0; 3],
            two_sided: false,
            casts_shadow: true,
            profile_id: 0,
        }
    }
}

impl DynamicLightDef {
    /// A stylised point light: sRGB-like `color`, `intensity` in stylised units, reach `radius`
    /// cells (what a `[[lights]]` blueprint entry without `units` makes).
    pub fn point(
        id: impl Into<String>,
        cell: CellId,
        pos: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        radius: f32,
    ) -> Self {
        Self { id: id.into(), cell, pos, color, intensity, radius, ..Self::default() }
    }

    /// A point light of `candela` cd with a linear RGB `color`; its reach follows its intensity.
    pub fn candela(id: impl Into<String>, cell: CellId, pos: [f32; 3], color: [f32; 3], candela: f32) -> Self {
        Self {
            id: id.into(),
            cell,
            pos,
            color,
            intensity: candela,
            radius: 0.0,
            units: LightUnits::Candela,
            ..Self::default()
        }
    }

    /// A point light of `lumens` lm in all directions (`lumens / 4 pi` cd) with a linear RGB
    /// `color`; its reach follows its intensity.
    pub fn lumens(id: impl Into<String>, cell: CellId, pos: [f32; 3], color: [f32; 3], lumens: f32) -> Self {
        Self {
            id: id.into(),
            cell,
            pos,
            color,
            intensity: lumens,
            radius: 0.0,
            units: LightUnits::Lumens,
            ..Self::default()
        }
    }

    /// Make the source a sphere of `radius` cells (soft shadows in physical shading).
    pub fn with_sphere(mut self, radius: f32) -> Self {
        self.shape = LightShape::Sphere;
        self.half_size = [radius, 0.0];
        self
    }

    /// Make it a spot light along `dir` (in `cell`'s chart) whose beam starts at cosine `cos` and
    /// reaches full strength at `min(cos + 0.12, 0.999)`. The intensity is unchanged: a light
    /// given in lumens keeps the candela of the unspotted light, so its beam carries only part of
    /// the lumens (how much, and the candela for a given beam flux: [`LightUnits::Lumens`]).
    pub fn with_spot(mut self, dir: [f32; 3], cos: f32) -> Self {
        self.spot_dir = dir;
        self.spot_cos = cos;
        self
    }

    /// Switch the light's shadows off (`casts_shadow = false`).
    pub fn without_shadow(mut self) -> Self {
        self.casts_shadow = false;
        self
    }
}

/// Spatial trigger volume compiled into cell coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerSpawnDef {
    pub id: String,
    pub cell: CellId,
    pub pos: [f32; 2],
    pub radius: f32,
    #[serde(default = "default_true_w")]
    pub once: bool,
    #[serde(default)]
    pub event_tag: String,
}

fn default_true_w() -> bool {
    true
}

/// Interactive lockable / toggleable door bound to a cell edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DoorSpawnDef {
    pub id: String,
    pub cell: CellId,
    pub edge: u8,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub open: bool,
    #[serde(default)]
    pub required_item: Option<String>,
    #[serde(default = "default_open_kind")]
    pub open_kind: EdgeKind,
    #[serde(default = "default_closed_kind")]
    pub closed_kind: EdgeKind,
}

fn default_open_kind() -> EdgeKind {
    EdgeKind::Wide
}
fn default_closed_kind() -> EdgeKind {
    EdgeKind::Wall
}

/// Semantic role of a declarative NPC spawned into a Manifold world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpcRole {
    #[default]
    Villager,
    QuestGiver,
    Merchant,
    Guard,
    Companion,
    Scholar,
    Hostile,
    Patrol,
}

impl NpcRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Villager => "villager",
            Self::QuestGiver => "quest_giver",
            Self::Merchant => "merchant",
            Self::Guard => "guard",
            Self::Companion => "companion",
            Self::Scholar => "scholar",
            Self::Hostile => "hostile",
            Self::Patrol => "patrol",
        }
    }
}

/// Attitude / faction disposition of an NPC toward the player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpcDisposition {
    #[default]
    Friendly,
    Neutral,
    Cautious,
    Hostile,
}

impl NpcDisposition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Friendly => "friendly",
            Self::Neutral => "neutral",
            Self::Cautious => "cautious",
            Self::Hostile => "hostile",
        }
    }
}

/// Autonomous portal-aware locomotion & AI state of an NPC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpcBehavior {
    #[default]
    Idle,
    Wander,
    Patrol,
    FollowPlayer,
    GuardPost,
    Flee,
    ChaseHostile,
    /// Hostile marksman: holds at `tuning.ranged_range` from the player and fires projectiles
    /// on a cooldown whenever it has a clear line of sight (through portals).
    Ranged,
    /// Small-animal behaviour: wanders calmly with pauses, flees a fast-moving/sprinting player,
    /// approaches a calm crouched player, and yields smoothly when walked into.
    Critter,
}

impl NpcBehavior {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Wander => "wander",
            Self::Patrol => "patrol",
            Self::FollowPlayer => "follow_player",
            Self::GuardPost => "guard_post",
            Self::Flee => "flee",
            Self::ChaseHostile => "chase_hostile",
            Self::Ranged => "ranged",
            Self::Critter => "critter",
        }
    }
}

/// Single interactive player response option inside an NPC's branching dialogue tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DialogueChoiceDef {
    pub label: String,
    #[serde(default)]
    pub next_node: Option<String>,
    #[serde(default)]
    pub require_item: Option<String>,
    #[serde(default)]
    pub actions: Vec<RuleAction>,
}

/// One conversational node inside an NPC's declarative dialogue tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DialogueNodeDef {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub choices: Vec<DialogueChoiceDef>,
}

fn default_npc_health() -> f32 {
    100.0
}
fn default_npc_speed() -> f32 {
    1.25
}
fn default_npc_interact_r() -> f32 {
    1.85
}
fn default_npc_sight_r() -> f32 {
    6.0
}
fn default_portrait_color() -> [u8; 3] {
    [72, 188, 245]
}

/// Optional per-NPC combat, pursuit, flight and hitbox tuning ([`NpcSpawnDef::tuning`]).
/// Every field has a serde default equal to the engine's built-in value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NpcTuning {
    /// Walkable-path distance (in cells) within which an out-of-sight hostile hunts the player.
    pub chase_cells: u32,
    /// Melee damage per hit (`ChaseHostile`).
    pub melee_damage: f32,
    /// Seconds between melee hits.
    pub attack_interval: f32,
    /// Distance (cells) a `Ranged` NPC tries to keep from the player.
    pub ranged_range: f32,
    /// Seconds between `Ranged` shots.
    pub ranged_cooldown: f32,
    /// Projectile speed in cells per second.
    pub projectile_speed: f32,
    /// Damage of one projectile hit.
    pub projectile_damage: f32,
    /// Projectile collision radius in cells.
    pub projectile_radius: f32,
    /// Blast radius of the projectile on impact (`0.0` = no explosion).
    pub projectile_explosion_radius: f32,
    /// Hover height above the floor in cells (`0.0` = walks on the floor). Hovering NPCs bob gently.
    pub hover: f32,
    /// Hitbox radius override in cells (default: `0.20 * scale` clamped to `0.14..0.30`).
    pub hitbox_radius: Option<f32>,
    /// Hitbox height override in cells (default: `0.95 * scale` clamped to `0.55..1.30`).
    pub hitbox_height: Option<f32>,
}

impl NpcTuning {
    /// True when every field still has the engine's built-in value.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for NpcTuning {
    fn default() -> Self {
        Self {
            chase_cells: 8,
            melee_damage: 14.0,
            attack_interval: 1.25,
            ranged_range: 3.5,
            ranged_cooldown: 1.6,
            projectile_speed: 7.0,
            projectile_damage: 10.0,
            projectile_radius: 0.06,
            projectile_explosion_radius: 0.0,
            hover: 0.0,
            hitbox_radius: None,
            hitbox_height: None,
        }
    }
}

/// Per-actor tuning of a `stalker_ai` actor ([`ActorSpawnDef::stalker`], blueprint
/// `[actors.stalker]`). Every field has a serde default equal to the engine's built-in value.
/// Other archetypes ignore it. Negative or NaN speeds, margins and `lose_sight_secs` act as 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StalkerTuning {
    /// Cells per second while chasing (seen the player).
    pub chase_speed: f32,
    /// Cells per second while investigating a heard noise.
    pub investigate_speed: f32,
    /// Cells per second while patrolling.
    pub patrol_speed: f32,
    /// Walk distance (cells, through doors) within which a loud enough player is heard.
    pub hearing_cells: u32,
    /// Player noise above which it is heard (crouch-walk 0.15, walk 0.45, sprint 1.0).
    pub hearing_noise: f32,
    /// Extra reach beyond touching (cells) at which the player is caught.
    pub catch_margin: f32,
    /// Walk distance (cells) within which the stalker raises `threat` (1 at 0 cells, 0 at this
    /// distance). `0` = this stalker raises no threat.
    pub threat_cells: u32,
    /// Seconds a chasing stalker keeps homing after losing sight, then investigates the last seen cell.
    pub lose_sight_secs: f32,
    /// Old behaviour: home on the player in every state (no wandering), never stop chasing, and
    /// catch in every state.
    pub omniscient: bool,
}

impl StalkerTuning {
    /// True when every field still has the engine's built-in value.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for StalkerTuning {
    fn default() -> Self {
        Self {
            chase_speed: 2.15,
            investigate_speed: 1.35,
            patrol_speed: 0.85,
            hearing_cells: 12,
            hearing_noise: 0.4,
            catch_margin: 0.06,
            threat_cells: 10,
            lose_sight_secs: 4.0,
            omniscient: false,
        }
    }
}

/// Compiled declarative NPC record stored inside [`LevelMeta::npcs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcSpawnDef {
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
    pub pose: Pose,
    #[serde(default = "default_scale")]
    pub scale: f32,
    pub mesh_asset: String,
    #[serde(default = "default_npc_health")]
    pub health: f32,
    #[serde(default = "default_npc_speed")]
    pub move_speed: f32,
    #[serde(default = "default_npc_interact_r")]
    pub interact_radius: f32,
    #[serde(default = "default_npc_sight_r")]
    pub sight_range: f32,
    #[serde(default)]
    pub waypoints: Vec<Pose>,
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
    #[serde(default = "default_portrait_color")]
    pub portrait_color: [u8; 3],
    /// Combat, pursuit, flight and hitbox tuning (all optional; defaults match the built-in values).
    #[serde(default)]
    pub tuning: NpcTuning,
}

/// Declarative event trigger condition for Blueprint Rules (Unreal Blueprint Graph equivalent).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RuleCondition {
    OnLevelStart,
    OnActorInteracted { actor_id: String },
    OnActorDestroyed { actor_id: String },
    OnTriggerEntered { trigger_id: String },
    OnItemCollected { item: String },
    OnNpcTalked { npc_id: String },
    OnDialogueChoice { npc_id: String, choice_label: String },
    OnQuestCompleted { quest_id: String },
    OnNpcDefeated { npc_id: String },
}

/// Declarative action executed when a [`RuleCondition`] fires or an NPC dialogue choice is selected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RuleAction {
    ShowMessage {
        text: String,
        duration: f32,
    },
    SetObjective {
        text: String,
    },
    ShowDialogue {
        speaker: String,
        text: String,
    },
    GiveItem {
        item: String,
    },
    HealPlayer {
        amount: f32,
    },
    DamagePlayer {
        amount: f32,
    },
    UnlockDoor {
        door_id: String,
    },
    OpenDoor {
        door_id: String,
    },
    PlaySfx {
        slug: String,
    },
    PlayMusic {
        track: String,
    },
    SetAmbience {
        track: String,
    },
    LoadLevel {
        level_id: String,
    },
    SaveCheckpoint,
    StartQuest {
        quest_id: String,
        title: String,
        objective: String,
    },
    CompleteQuest {
        quest_id: String,
        reward_item: Option<String>,
    },
    SetNpcBehavior {
        npc_id: String,
        #[serde(serialize_with = "serialize_unit_enum_as_str")]
        behavior: NpcBehavior,
    },
    SetNpcDisposition {
        npc_id: String,
        #[serde(serialize_with = "serialize_unit_enum_as_str")]
        disposition: NpcDisposition,
    },
    OpenNpcDialogue {
        npc_id: String,
        node_id: Option<String>,
    },
    /// Close a door again (its edge becomes the door's `closed_kind`).
    CloseDoor {
        door_id: String,
    },
    /// Ask the Audio Center's score for music state `state`; it switches on the score's sync
    /// point (beat, bar, loop end or now). `manifold audio validate` checks the name.
    SetMusicState {
        state: String,
    },
    /// Fire the score's stinger `stinger` over the music.
    PlayStinger {
        stinger: String,
    },
    /// Set audio parameter `param` (a score parameter or a built-in such as `combat`).
    SetAudioParam {
        param: String,
        value: f32,
    },
}

/// Serialize a unit-only enum value as its serde name in a plain string.
///
/// TOML and JSON already write unit variants as strings, so their output is unchanged. RON would
/// otherwise write a bare identifier, which cannot be read back from inside an internally tagged
/// enum such as [`RuleAction`] (serde buffers it as a unit value and loses the name).
fn serialize_unit_enum_as_str<T: Serialize, S: serde::Serializer>(value: &T, serializer: S) -> Result<S::Ok, S::Error> {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => serializer.serialize_str(&s),
        _ => value.serialize(serializer),
    }
}

/// Data-driven gameplay rule stored directly in `.toml`/`.ron` level blueprints!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventRuleDef {
    pub id: String,
    #[serde(default = "default_true_w")]
    pub once: bool,
    pub when: RuleCondition,
    #[serde(default)]
    pub require_item: Option<String>,
    pub actions: Vec<RuleAction>,
}

/// Declarative 3D physics force field archetype compiled into [`LevelMeta::force_fields`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForceFieldKind {
    /// Scales local gravity (e.g. `0.0` = zero-G, `0.25` = lunar low-G, `-0.5` = inverted gravity).
    #[default]
    GravityZone,
    /// Archimedes liquid buoyancy + hydrodynamic drag + player swimming.
    WaterBuoyancy,
    /// Directional aerodynamic push/updraft (wind tunnels, air vents, elevators).
    WindTunnel,
    /// Radial vortex / gravity well pulling (positive strength) or repelling (negative strength).
    VortexAttractor,
    /// Instantaneous launch booster / spring trampoline pad launching bodies & player along `direction`.
    JumpPad,
}

/// Compiled spatial physics force field stored inside [`LevelMeta::force_fields`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForceFieldDef {
    pub id: String,
    pub kind: ForceFieldKind,
    pub cell: CellId,
    pub pos: [f32; 3],
    pub radius: f32,
    pub height: f32,
    pub strength: f32,
    pub direction: [f32; 3],
}

/// Declarative physics joint/constraint archetype compiled into [`LevelMeta::constraints`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintKind {
    /// Portal-aware distance rope/tether between an actor and a world anchor (or second actor).
    #[default]
    DistanceRope,
    /// Hooke's-law 3D spring-damper suspending or linking rigid bodies.
    SpringDamper,
    /// 1D sliding rail constraining a rigid body along a linear axis.
    SliderRail,
    /// Continuous angular motor torque spinning a rigid body around +Z.
    MotorSpinner,
}

/// Compiled physics joint/constraint stored inside [`LevelMeta::constraints`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstraintDef {
    pub id: String,
    pub kind: ConstraintKind,
    pub actor_a: String,
    #[serde(default)]
    pub actor_b: Option<String>,
    pub anchor_cell: CellId,
    pub anchor_pos: [f32; 3],
    pub rest_length: f32,
    pub stiffness: f32,
    pub damping: f32,
    #[serde(default)]
    pub break_force: f32,
    #[serde(default)]
    pub axis: [f32; 3],
}

/// Level-wide metadata, environment lighting, spawn point, objectives, NPCs, physics fields/constraints, rules, triggers, doors, and camera showcases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelMeta {
    pub name: String,
    pub seed: u64,
    pub geometry_mode: GeometryMode,
    pub unit_meters: f32,
    pub theme: u8,
    pub spawn: Pose,
    pub exits: Vec<(CellId, u8)>,
    pub showcases: Vec<(String, Pose)>,
    pub sky: SkySettings,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub light_color: [f32; 3],
    #[serde(default)]
    pub actors: Vec<ActorSpawnDef>,
    #[serde(default)]
    pub npcs: Vec<NpcSpawnDef>,
    #[serde(default)]
    pub lights: Vec<DynamicLightDef>,
    #[serde(default)]
    pub triggers: Vec<TriggerSpawnDef>,
    #[serde(default)]
    pub doors: Vec<DoorSpawnDef>,
    #[serde(default)]
    pub force_fields: Vec<ForceFieldDef>,
    #[serde(default)]
    pub constraints: Vec<ConstraintDef>,
    #[serde(default)]
    pub rules: Vec<EventRuleDef>,
    /// Kill plane: the player dies, and NPCs, actors and loose bodies are removed, when their feet
    /// go below this height (cells, in the chart height of the cell they are in). `None` = no plane.
    #[serde(default)]
    pub kill_z: Option<f32>,
}

impl Default for LevelMeta {
    fn default() -> Self {
        Self {
            name: String::from("Untitled Level"),
            seed: 1,
            geometry_mode: GeometryMode::Hybrid,
            unit_meters: CELL_METERS,
            theme: 0,
            spawn: Pose::new(0, 0.5, 0.5, 0.0),
            exits: Vec::new(),
            showcases: Vec::new(),
            sky: SkySettings::default(),
            fog_color: [0.04, 0.045, 0.055],
            fog_density: 0.045,
            light_color: [1.0, 0.96, 0.88],
            actors: Vec::new(),
            npcs: Vec::new(),
            lights: Vec::new(),
            triggers: Vec::new(),
            doors: Vec::new(),
            force_fields: Vec::new(),
            constraints: Vec::new(),
            rules: Vec::new(),
            kill_z: None,
        }
    }
}

/// Complete manifold world ready for simulation, CPU ray tracing, light baking, and GPU upload.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct World {
    pub cells: Vec<Cell>,
    pub meta: LevelMeta,
    /// Portals opened at runtime with [`World::glue_runtime`], with the edges they replaced.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_portals: Vec<crate::portal::RuntimePortal>,
}

impl World {
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// The floor materials drawn at cell-local point `p` of `cell` with their weights
    /// ([`Cell::floor_material_weights`]): `floor_mat`, then splat layers or the blend material.
    /// `None` for a cell outside the world.
    pub fn floor_material_weights(&self, cell: CellId, p: [f32; 2]) -> Option<[(u8, f32); 3]> {
        self.cells.get(cell as usize).map(|c| c.floor_material_weights(p))
    }

    /// The floor material drawn at cell-local point `p` of `cell` (the heaviest where several
    /// mix): what the player sees underfoot at `(pose.x, pose.y)`, unlike `floor_mat`, which a
    /// floor blend or splat may cover. `None` for a cell outside the world.
    pub fn floor_material_at(&self, cell: CellId, p: [f32; 2]) -> Option<u8> {
        self.cells.get(cell as usize).map(|c| c.floor_material_at(p))
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub fn cell(&self, id: CellId) -> &Cell {
        &self.cells[id as usize]
    }

    pub fn cell_mut(&mut self, id: CellId) -> &mut Cell {
        &mut self.cells[id as usize]
    }

    /// True if `cell` is a void cell ([`crate::consts::flag::VOID`]).
    pub fn is_void_cell(&self, cell: CellId) -> bool {
        (cell as usize) < self.len() && self.cell(cell).flags & crate::consts::flag::VOID != 0
    }

    /// True if feet at height `feet_z` are below the level's kill plane
    /// ([`LevelMeta::kill_z`]).
    pub fn below_kill_plane(&self, feet_z: f32) -> bool {
        self.meta.kill_z.is_some_and(|k| feet_z < k)
    }

    /// True if something with its feet at `feet_z` in `cell` is lost to the void: below the kill
    /// plane, or in a void cell with the feet at its floor height (standing on a platform body above the floor is safe).
    pub fn lost_to_void(&self, cell: CellId, p: [f32; 2], feet_z: f32) -> bool {
        if self.below_kill_plane(feet_z) {
            return true;
        }
        self.is_void_cell(cell) && feet_z <= self.cell(cell).floor.at(p[0], p[1]) + 0.05
    }

    /// Checked [`crate::topo::wall_mount_pose`]: errors for an unknown cell, an edge above 3, an
    /// `along` outside `0..=1`, a negative or non-finite `standoff` (or one that reaches past the
    /// cell middle) and an [`EdgeKind::Open`] edge, which has no wall surface. Doorways and windows
    /// are accepted; the pose may then lie in the opening, so keep `along` clear of
    /// [`EdgeKind::opening`] unless the object is meant to hang above or below it.
    pub fn wall_mount_pose(&self, cell: CellId, edge: u8, along: f32, standoff: f32) -> Result<Pose, String> {
        if (cell as usize) >= self.len() {
            return Err(format!("wall mount: unknown cell {cell}"));
        }
        if edge > 3 {
            return Err(format!("wall mount: edge {edge} is not 0..=3"));
        }
        if !along.is_finite() || !(0.0..=1.0).contains(&along) {
            return Err(format!("wall mount: along {along} is not in 0..=1"));
        }
        if !standoff.is_finite() || standoff < 0.0 || crate::consts::WALL_T + standoff > 0.5 {
            return Err(format!("wall mount: standoff {standoff} is not in 0..=0.44"));
        }
        if self.cell(cell).edges[edge as usize].kind == EdgeKind::Open {
            return Err(format!("wall mount: edge {edge} of cell {cell} is open, there is no wall"));
        }
        Ok(crate::topo::wall_mount_pose(cell, edge, along, standoff))
    }

    /// The world as pretty RON, for `manifold <cmd> --world file.ron`. Reading it back with
    /// [`World::from_ron_str`] gives an equal world when every value is finite; a NaN or infinite
    /// value may fail to write or read, and a world that reads back with one fails `validate`.
    pub fn to_ron_string(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("RON world serialize error: {e}"))
    }

    /// Read a world written by [`World::to_ron_string`].
    pub fn from_ron_str(s: &str) -> Result<World, String> {
        ron::from_str(s).map_err(|e| format!("RON world parse error: {e}"))
    }

    /// The world as pretty JSON, for `manifold <cmd> --world file.json`. NaN and infinite values
    /// are written as `null`, which [`World::from_json_str`] rejects.
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("JSON world serialize error: {e}"))
    }

    /// Read a world written by [`World::to_json_string`].
    pub fn from_json_str(s: &str) -> Result<World, String> {
        serde_json::from_str(s).map_err(|e| format!("JSON world parse error: {e}"))
    }
}
