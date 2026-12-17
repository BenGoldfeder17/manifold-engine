//! Water surfaces: a water plane per cell that intersects the terrain ([`WaterSurface`],
//! `Cell::water`). The floor runs on underneath as the bed; the renderer shades everything below
//! the plane through the water, so the shoreline is where the terrain meets the plane, not a
//! cell edge.

use crate::gpu::GpuCell;
use crate::world::{CellId, Plane, World};
use serde::{Deserialize, Serialize};

fn default_clarity() -> f32 {
    WaterSurface::DEFAULT_CLARITY
}

fn default_ripple() -> f32 {
    WaterSurface::DEFAULT_RIPPLE
}

fn default_mat() -> u8 {
    crate::consts::mat::DEEP_WATER
}

/// The water surface of a cell (`Cell::water`): a plane in the cell's chart, like its floor and
/// ceiling. Everything of the cell below the plane (the floor, which is the bed, and walls, props
/// and meshes standing in it) is seen through the water: tinted toward the water colour by the
/// length of the view ray's path under the surface, and glossy with ripples where it is covered.
/// The waterline is the intersection of the plane with the terrain, so a lake's shore and a
/// creek's banks follow the ground's shape inside cells. Give neighbouring cells planes that
/// agree along their shared edge (one flat level for a lake, `WorldBuilder::set_water_heights`
/// for a stream), and give water to every cell the water body reaches, including shore cells.
///
/// Only the look: walking, physics and `in_water` are not changed (add a `water_buoyancy` force
/// field for swimming; [`World::water_depth_at`] tells how deep a point is).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct WaterSurface {
    /// The surface, in the cell's chart (heights in cells, like `Cell::floor`).
    pub plane: Plane,
    /// The material whose mean colour is the colour of deep water (default `mat::DEEP_WATER`; a
    /// game id with a material override works too). Its pattern is not drawn.
    #[serde(default = "default_mat")]
    pub mat: u8,
    /// How far one sees into the water: the length of path under the surface, in cells, after
    /// which 63 % of what lies below is replaced by the water colour. `0.02..=8`, stored in steps
    /// of 1/32 cell.
    #[serde(default = "default_clarity")]
    pub clarity: f32,
    /// Strength of the moving ripples on the surface, `0..=1` (0 = a still mirror).
    #[serde(default = "default_ripple")]
    pub ripple: f32,
}

impl WaterSurface {
    pub const DEFAULT_CLARITY: f32 = 0.75;
    pub const DEFAULT_RIPPLE: f32 = 0.5;
    /// Range of [`Self::clarity`], in cells.
    pub const CLARITY_RANGE: (f32, f32) = (0.02, 8.0);

    /// A level surface at height `z` (cells) with the default look.
    pub fn flat(z: f32) -> Self {
        Self::on(Plane::flat(z))
    }

    /// A surface on `plane` with the default look.
    pub fn on(plane: Plane) -> Self {
        Self { plane, mat: default_mat(), clarity: Self::DEFAULT_CLARITY, ripple: Self::DEFAULT_RIPPLE }
    }

    /// The same surface with deep-water colour taken from material `mat`.
    pub fn with_material(mut self, mat: u8) -> Self {
        self.mat = mat;
        self
    }

    /// The same surface with another `clarity` (cells) and `ripple` (`0..=1`).
    pub fn with_look(mut self, clarity: f32, ripple: f32) -> Self {
        self.clarity = clarity;
        self.ripple = ripple;
        self
    }

    /// `Err` for a non-finite plane, a `clarity` outside `0.02..=8` or a `ripple` outside `0..=1`.
    pub fn check(&self) -> Result<(), String> {
        let p = &self.plane;
        if !(p.z.is_finite() && p.gx.is_finite() && p.gy.is_finite()) {
            return Err(format!("water: plane has a non-finite value (z={}, gx={}, gy={})", p.z, p.gx, p.gy));
        }
        let (lo, hi) = Self::CLARITY_RANGE;
        if !self.clarity.is_finite() || !(lo..=hi).contains(&self.clarity) {
            return Err(format!("water: clarity {} is outside {lo}..={hi} cells", self.clarity));
        }
        if !self.ripple.is_finite() || !(0.0..=1.0).contains(&self.ripple) {
            return Err(format!("water: ripple {} is outside 0..=1", self.ripple));
        }
        Ok(())
    }

    /// `GpuCell::water` of a valid surface (see [`GpuCell::water`]).
    pub(crate) fn pack(&self) -> [u32; 4] {
        let clarity = ((self.clarity * 32.0).round() as u32).clamp(1, 255);
        let ripple = (self.ripple.clamp(0.0, 1.0) * 255.0).round() as u32;
        [
            self.plane.z.to_bits(),
            self.plane.gx.to_bits(),
            self.plane.gy.to_bits(),
            self.mat as u32 | 0x100 | (clarity << 16) | (ripple << 24),
        ]
    }
}

/// Read a packed cell's water surface back (the CPU twin of the WGSL accessors): `None` for a
/// cell without one. `clarity` and `ripple` come back as stored (steps of 1/32 cell and 1/255).
pub fn unpack_water(g: &GpuCell) -> Option<WaterSurface> {
    let [z, gx, gy, look] = g.water;
    (look & 0x100 != 0).then(|| WaterSurface {
        plane: Plane::sloped(f32::from_bits(z), f32::from_bits(gx), f32::from_bits(gy)),
        mat: (look & 0xFF) as u8,
        clarity: ((look >> 16) & 0xFF) as f32 / 32.0,
        ripple: (look >> 24) as f32 / 255.0,
    })
}

/// Share `0..=1` of the water colour over a point seen through `path` cells of water of the
/// given `clarity` (the renderer's rule): `1 - exp(-path / clarity)`.
pub fn water_cover(path: f32, clarity: f32) -> f32 {
    if path <= 0.0 { 0.0 } else { 1.0 - (-path / clarity.max(1.0e-3)).exp() }
}

impl World {
    /// Depth of the water over the floor at cell-local `(x, y)` of `cell`, in cells: the water
    /// surface's height minus the floor's. `None` where the cell has no (valid) water surface or
    /// the floor is above it (dry ground).
    pub fn water_depth_at(&self, cell: CellId, x: f32, y: f32) -> Option<f32> {
        let c = self.cells.get(cell as usize)?;
        let w = c.water.filter(|w| w.check().is_ok())?;
        let depth = w.plane.at(x, y) - c.floor.at(x, y);
        (depth > 0.0).then_some(depth)
    }
}
