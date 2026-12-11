//! Per-edge visuals: a wall-material override for one edge's slab and an emissive tint for the
//! frame around the edge's opening (for example two differently coloured portals).
//!
//! # GPU packing
//!
//! Stored in bits of [`crate::gpu::GpuCell`] that were unused before, so a world without edge
//! visuals packs to exactly the same bytes as before:
//!
//! - `e_info[e]` bit 3: edge `e` has a wall-material override.
//! - `e_info[e]` bits 4..=7: frame-tint strength level `0..=15` (`0` = no tint); strength =
//!   `level / 15 * EDGE_TINT_MAX_STRENGTH`.
//! - `floor.w`: packed word holding the four 7-bit override material ids, edge `e` at payload
//!   bits `7e..7e+7`.
//! - `ceil.w`: packed word holding the four 7-bit tint colour codes, edge `e` at payload bits
//!   `7e..7e+7`. A colour code is `r | g << 2 | b << 5` with `r, b` in `0..=3` (value / 3) and
//!   `g` in `0..=7` (value / 7).
//!
//! A packed word stores a 28-bit payload `p` in an `f32` slot without ever forming a NaN, an
//! infinity or a subnormal: it is `0.0` when `p == 0`, otherwise the bits
//! `(p & 0x7F_FFFF) | 1 << 23 | (p >> 23) << 24`. Bit 23 is a guard bit and bits 29..=31 are
//! always zero, so the exponent field is in `1..=63` (a positive normal number). Decode with
//! `bitcast<u32>` and [`unpack_word`].

use crate::consts::{EDGE_TINT_MAX_STRENGTH, mat};
use crate::topo::edge_coords;
use crate::world::{Cell, EdgeKind};
use serde::{Deserialize, Serialize};

/// Emissive tint of the frame around an edge's opening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameTint {
    /// Linear RGB colour, each channel `0..=1` (stored on the GPU as 2/3/2 bits).
    pub rgb: [f32; 3],
    /// Emission strength `0..=EDGE_TINT_MAX_STRENGTH` (stored on the GPU in 15 steps).
    pub strength: f32,
}

/// Per-edge visual overrides. The default (`EdgeVisuals::NONE`) changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeVisuals {
    /// Material id (`0..128`) of this edge's wall slab (jambs, sill, lintel, or the whole wall),
    /// replacing [`Cell::wall_mat`] for this edge only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_mat: Option<u8>,
    /// Emissive tint of the frame around this edge's opening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_tint: Option<FrameTint>,
}

impl EdgeVisuals {
    pub const NONE: EdgeVisuals = EdgeVisuals {
        wall_mat: None,
        frame_tint: None,
    };

    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }

    /// Reject values that cannot be packed: a material id outside `0..128`, or a non-finite
    /// colour or strength.
    pub fn check(&self) -> Result<(), String> {
        if let Some(m) = self.wall_mat
            && m >= mat::COUNT
        {
            return Err(format!("edge wall material id {m} is not a wall material (0..{})", mat::COUNT));
        }
        if let Some(t) = self.frame_tint
            && (!t.strength.is_finite() || t.rgb.iter().any(|c| !c.is_finite()))
        {
            return Err(format!("edge frame tint {t:?} is not finite"));
        }
        Ok(())
    }

    /// The value as the GPU sees it after quantisation (what [`decode`] returns).
    pub fn quantized(&self) -> EdgeVisuals {
        let (has_mat, mat_id, level, code) = encode(self);
        decode(has_mat, mat_id, level, code)
    }
}

/// Quantise to the packed fields: `(has_mat, mat_id 0..128, strength level 0..16, colour code 0..128)`.
pub fn encode(v: &EdgeVisuals) -> (bool, u32, u32, u32) {
    let (has_mat, mat_id) = match v.wall_mat {
        Some(m) => (true, (m & 0x7F) as u32),
        None => (false, 0),
    };
    let (level, code) = match v.frame_tint {
        Some(t) if t.strength.is_finite() => {
            let level = ((t.strength / EDGE_TINT_MAX_STRENGTH) * 15.0).round().clamp(0.0, 15.0) as u32;
            let q = |c: f32, max: f32| (c.clamp(0.0, 1.0) * max).round() as u32;
            let code = q(t.rgb[0], 3.0) | (q(t.rgb[1], 7.0) << 2) | (q(t.rgb[2], 3.0) << 5);
            if level == 0 { (0, 0) } else { (level, code) }
        }
        _ => (0, 0),
    };
    (has_mat, mat_id, level, code)
}

/// Inverse of [`encode`].
pub fn decode(has_mat: bool, mat_id: u32, level: u32, code: u32) -> EdgeVisuals {
    EdgeVisuals {
        wall_mat: has_mat.then_some((mat_id & 0x7F) as u8),
        frame_tint: (level > 0).then(|| FrameTint {
            rgb: [
                (code & 3) as f32 / 3.0,
                ((code >> 2) & 7) as f32 / 7.0,
                ((code >> 5) & 3) as f32 / 3.0,
            ],
            strength: (level & 15) as f32 / 15.0 * EDGE_TINT_MAX_STRENGTH,
        }),
    }
}

/// Store a payload `p < 2^28` in an `f32` slot as a positive normal number (or `0.0`).
pub fn pack_word(p: u32) -> f32 {
    debug_assert!(p < 1 << 28);
    if p == 0 {
        return 0.0;
    }
    f32::from_bits((p & 0x7F_FFFF) | (1 << 23) | ((p >> 23) << 24))
}

/// Inverse of [`pack_word`].
pub fn unpack_word(v: f32) -> u32 {
    let w = v.to_bits();
    if w == 0 {
        return 0;
    }
    (w & 0x7F_FFFF) | (((w >> 24) & 0x1F) << 23)
}

/// Width (cell units) of the tinted frame band around an opening on the wall face.
pub const FRAME_BAND: f32 = 0.05;

/// CPU twin of the WGSL `edge_frame_weight`: `1.0` if chart point `p` on edge `e`'s slab lies
/// within [`FRAME_BAND`] of the opening outline (this includes the reveal faces inside the
/// wall), `0.0` otherwise or if the edge has no opening.
pub fn frame_weight(cell: &Cell, e: u8, p: [f32; 3]) -> f32 {
    let kind: EdgeKind = cell.edges[e as usize].kind;
    let Some(o) = kind.opening() else {
        return 0.0;
    };
    let (depth, f) = edge_coords(e, [p[0], p[1]]);
    let zr = p[2] - crate::solid::edge_floor_z(cell, e);
    let in_f = f >= o.f0 - FRAME_BAND && f <= o.f1 + FRAME_BAND;
    let in_z = zr >= o.z0 - FRAME_BAND && zr <= o.z1 + FRAME_BAND;
    if in_f && in_z && depth <= crate::consts::WALL_T + 1.0e-3 {
        1.0
    } else {
        0.0
    }
}

/// CPU twin of the WGSL `edge_panel_frame_weight`: `1.0` if chart point `p` on the exit panel of
/// edge `e` (which fills the edge's opening) lies within [`FRAME_BAND`] of the opening's sides or
/// top (or of its bottom when the opening starts above the floor), `0.0` in the panel's interior
/// or if the edge has no opening. [`frame_weight`] cannot serve here: the panel lies inside the
/// wall's depth, so it would be `1.0` on the whole panel.
pub fn panel_frame_weight(cell: &Cell, e: u8, p: [f32; 3]) -> f32 {
    let kind: EdgeKind = cell.edges[e as usize].kind;
    let Some(o) = kind.opening() else {
        return 0.0;
    };
    let (_, f) = edge_coords(e, [p[0], p[1]]);
    let zr = p[2] - crate::solid::edge_floor_z(cell, e);
    let near_side = f < o.f0 + FRAME_BAND || f > o.f1 - FRAME_BAND;
    let near_top = zr > o.z1 - FRAME_BAND;
    let near_bottom = o.z0 > 0.0 && zr < o.z0 + FRAME_BAND;
    if near_side || near_top || near_bottom {
        1.0
    } else {
        0.0
    }
}

impl crate::world::World {
    /// Set the visuals of edge `edge` of `cell`; with `both_faces`, also of the face it is glued
    /// to (if linked). Returns the cells whose packed GPU record changed (sorted, unique), or
    /// `Err` for a bad cell or edge or a value that cannot be packed.
    ///
    /// If the edge belongs to an open runtime portal, [`crate::world::World::unglue`] later
    /// restores the visuals the edge had when the portal was glued.
    pub fn set_edge_visuals(
        &mut self,
        cell: crate::world::CellId,
        edge: u8,
        visuals: EdgeVisuals,
        both_faces: bool,
    ) -> Result<Vec<crate::world::CellId>, String> {
        if (cell as usize) >= self.len() {
            return Err(format!("set_edge_visuals: cell {cell} is out of range (cells={})", self.len()));
        }
        if edge > 3 {
            return Err(format!("set_edge_visuals: edge {edge} is not 0..=3"));
        }
        visuals.check()?;
        let mut faces = vec![(cell, edge)];
        let e = self.cell(cell).edges[edge as usize];
        if both_faces && e.linked() && (e.to as usize) < self.len() && e.to_edge <= 3 {
            faces.push((e.to, e.to_edge));
        }
        let mut changed = Vec::new();
        for (c, k) in faces {
            let slot = &mut self.cell_mut(c).edges[k as usize].visuals;
            if *slot != visuals {
                *slot = visuals;
                changed.push(c);
            }
        }
        changed.sort_unstable();
        changed.dedup();
        Ok(changed)
    }

    /// Remove the visuals of an edge (and, with `both_faces`, of its glued face).
    pub fn clear_edge_visuals(
        &mut self,
        cell: crate::world::CellId,
        edge: u8,
        both_faces: bool,
    ) -> Result<Vec<crate::world::CellId>, String> {
        self.set_edge_visuals(cell, edge, EdgeVisuals::NONE, both_faces)
    }
}
