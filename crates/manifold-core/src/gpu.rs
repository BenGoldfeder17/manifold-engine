//! Fixed-size GPU storage record packing for manifold cells and baked portal light references.

use crate::rng::hash2;
use crate::world::{CellId, NO_CELL, World};
use bytemuck::{Pod, Zeroable};

pub const LIGHTS_PER_CELL: usize = 4;

/// 224-byte GPU cell record matching `struct Cell` in [`crate::wgsl::prelude`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCell {
    pub e_to: [u32; 4],
    pub e_info: [u32; 4],
    pub e_dz: [f32; 4],
    pub floor: [f32; 4],
    pub ceil: [f32; 4],
    pub info: [u32; 4],
    pub ambient: [f32; 4],
    pub lights: [[f32; 4]; LIGHTS_PER_CELL],
    pub light_src: [u32; 4],
    /// The cell's [`crate::world::FloorBlend`] in `x..z` (all zero without one or with one that
    /// fails its check): `x` bits 0-7 material, bit 8 enabled, bits 16-23 width as
    /// `round(width / 0.5 * 255)`; `y` the line normal `(cos angle, sin angle)` as two snorm16
    /// values (low 16 bits x); `z` the offset's `f32` bits. `w` = UV origin ([`pack_uv_origin`]:
    /// bits 0-7 x, 8-15 y, 16-17 turn, 18 mirror, 19-31 zero). Bits 9-15 and 24-31 of `x` are
    /// reserved and written 0.
    ///
    /// A cell with a valid [`crate::world::FloorSplat`] packs that instead (`x` bit 9 set, which
    /// no floor blend sets): `x` bits 0-7 layer 0's material, bit 8 set when layer 1 is corner
    /// weights and clear when it is a line layer ([`crate::world::FloorLine`]), bits 10-15
    /// noise as `round(noise * 63)`, bits 16-23 sharpness as `round(sharpness * 255)`, bits
    /// 24-31 layer 1's material; `y` the four corner weights of layer 0 (corner `k` in byte
    /// `k`); `z` those of layer 1, or its line word ([`crate::splat::unpack_line_t`]). `w` is
    /// the UV origin as above, except that bits 24-31 hold the splat's height-blend strength as
    /// `round(height_blend * 255)` ([`crate::world::FloorSplat::height_blend`]; zero without
    /// height blending).
    pub floor_blend: [u32; 4],
    /// The cell's [`crate::world::WaterSurface`] (all zero without one or with one that fails its
    /// check): `x`, `y`, `z` the `f32` bits of the plane's `z`, `gx`, `gy`; `w` bits 0-7 the
    /// deep-water material, bit 8 enabled, bits 16-23 clarity as `round(clarity * 32)` (1..=255),
    /// bits 24-31 ripple as `round(ripple * 255)`; bits 9-15 are reserved and written 0.
    pub water: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightRef {
    pub pos: [f32; 3],
    pub strength: f32,
    pub src: CellId,
}

impl LightRef {
    pub const NONE: LightRef = LightRef { pos: [0.0; 3], strength: 0.0, src: NO_CELL };
}

/// Pack a luminaire source cell id (bits `0..16`) and 16-bit profile index (bits `16..32`) into
/// `GpuCell::light_src[k]`, keeping [`NO_CELL`] (`0xFFFF_FFFF`) as the empty sentinel.
#[inline]
pub const fn pack_light_src(src: CellId, profile: u16) -> u32 {
    if src == NO_CELL {
        return NO_CELL;
    }
    let packed = (src & 0xFFFF) | ((profile as u32) << 16);
    if packed == NO_CELL { (src & 0xFFFF) | (0xFFFEu32 << 16) } else { packed }
}

/// Unpack `(src_cell, profile_id)` from `GpuCell::light_src[k]`, or `None` when [`NO_CELL`].
#[inline]
pub const fn unpack_light_src(raw: u32) -> Option<(CellId, u16)> {
    if raw == NO_CELL { None } else { Some((raw & 0xFFFF, (raw >> 16) as u16)) }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LightBake {
    pub lights: Vec<[LightRef; LIGHTS_PER_CELL]>,
    pub ambient: Vec<[f32; 4]>,
}

impl LightBake {
    pub fn flat(cells: usize, ambient: f32) -> Self {
        Self { lights: vec![[LightRef::NONE; LIGHTS_PER_CELL]; cells], ambient: vec![[ambient; 4]; cells] }
    }
}

pub fn pack_cell(world: &World, bake: &LightBake, id: CellId) -> GpuCell {
    let c = world.cell(id);
    let mut g = GpuCell::zeroed();
    let (mut mat_word, mut tint_word) = (0u32, 0u32);
    for e in 0..4 {
        let edge = &c.edges[e];
        let (has_mat, mat_id, level, code) = crate::visuals::encode(&edge.visuals);
        g.e_to[e] = edge.to;
        g.e_info[e] = (edge.to_edge as u32 & 3)
            | ((edge.flip as u32) << 2)
            | ((has_mat as u32) << 3)
            | (level << 4)
            | ((edge.kind as u32) << 8)
            | ((edge.decor as u32) << 16)
            | ((edge.decor_seed as u32) << 24);
        g.e_dz[e] = edge.dz;
        mat_word |= mat_id << (7 * e);
        tint_word |= code << (7 * e);
    }
    let floor_w = crate::visuals::pack_word(mat_word);
    let ceil_w = crate::visuals::pack_word(tint_word);
    g.floor = [c.floor.z, c.floor.gx, c.floor.gy, floor_w];
    g.ceil = [c.ceil.z, c.ceil.gx, c.ceil.gy, ceil_w];
    g.info = [
        (c.floor_mat as u32) | ((c.ceil_mat as u32) << 8) | ((c.wall_mat as u32) << 16) | ((c.zone as u32) << 24),
        (c.pillars as u32) | ((c.light as u32) << 8) | ((c.prop as u32) << 16) | ((c.prop_seed as u32) << 24),
        (c.decal as u32) | ((c.decal_seed as u32) << 8) | ((c.flags as u32) << 16),
        hash2(id, (world.meta.seed as u32) ^ ((world.meta.seed >> 32) as u32)),
    ];
    let i = id as usize;
    g.ambient = bake.ambient.get(i).copied().unwrap_or([0.15; 4]);
    let lights = bake.lights.get(i).copied().unwrap_or([LightRef::NONE; LIGHTS_PER_CELL]);
    for (k, l) in lights.iter().enumerate() {
        g.lights[k] = [l.pos[0], l.pos[1], l.pos[2], l.strength];
        let profile =
            if l.src != NO_CELL && (l.src as usize) < world.len() { world.cell(l.src).light_profile } else { 0 };
        g.light_src[k] = pack_light_src(l.src, profile);
    }
    g.floor_blend[..3].copy_from_slice(&crate::splat::floor_words(c));
    g.floor_blend[3] = crate::splat::floor_word_w(c);
    if let Some(w) = c.water.filter(|w| w.check().is_ok()) {
        g.water = w.pack();
    }
    g
}

/// Read back the per-edge visuals of edge `e` from a packed cell (the CPU twin of the WGSL
/// `edge_wall_mat` / `edge_frame_tint` helpers); equals `EdgeVisuals::quantized()` of the source.
pub fn unpack_edge_visuals(g: &GpuCell, e: usize) -> crate::visuals::EdgeVisuals {
    let info = g.e_info[e];
    let shift = 7 * e as u32;
    crate::visuals::decode(
        info & 8 != 0,
        (crate::visuals::unpack_word(g.floor[3]) >> shift) & 0x7F,
        (info >> 4) & 0xF,
        (crate::visuals::unpack_word(g.ceil[3]) >> shift) & 0x7F,
    )
}

/// Weight of a packed cell's second floor material at cell-local floor point `p`: 0 = the
/// cell's `floor_mat`, 1 = the blend's material (the CPU twin of the WGSL `cell_floor_blend_t`,
/// computed from the packed words). 0 everywhere for a cell without a blend, and for a cell
/// with a floor splat (read those with [`unpack_floor_weights`], which covers both).
pub fn unpack_floor_blend_t(g: &GpuCell, p: [f32; 2]) -> f32 {
    let [x, y, z, _] = g.floor_blend;
    if x & 0x300 != 0x100 {
        return 0.0;
    }
    let snorm = |v: u32| (v as u16 as i16 as f32 / 32767.0).max(-1.0);
    let n = [snorm(y & 0xFFFF), snorm(y >> 16)];
    let w = ((x >> 16) & 0xFF) as f32 / 255.0 * 0.5;
    let d = (p[0] - 0.5) * n[0] + (p[1] - 0.5) * n[1] - f32::from_bits(z);
    if w > 0.0 {
        let t = ((d + 0.5 * w) / w).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    } else if d > 0.0 {
        1.0
    } else {
        0.0
    }
}

pub use crate::splat::{unpack_floor_mat_at, unpack_floor_weights};
pub use crate::water::unpack_water;

/// `floor_blend.w` of a packed cell: bits 0-7 origin x, 8-15 origin y, 16-17 quarter turn
/// (`turn & 3`), 18 mirror, 19-31 zero.
pub fn pack_uv_origin(o: &crate::world::UvOrigin) -> u32 {
    (o.x as u32) | ((o.y as u32) << 8) | (((o.turn & 3) as u32) << 16) | ((o.mirror as u32) << 18)
}

/// CPU twin of the WGSL accessors: the origin packed in `g.floor_blend[3]`.
pub fn unpack_uv_origin(g: &GpuCell) -> crate::world::UvOrigin {
    let w = g.floor_blend[3];
    crate::world::UvOrigin {
        x: (w & 0xFF) as u8,
        y: ((w >> 8) & 0xFF) as u8,
        turn: ((w >> 16) & 3) as u8,
        mirror: ((w >> 18) & 1) != 0,
    }
}

pub fn pack_cells(world: &World, bake: &LightBake) -> Vec<GpuCell> {
    (0..world.len() as CellId).map(|id| pack_cell(world, bake, id)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_light_src_avoids_no_cell_sentinel_collision() {
        assert_eq!(unpack_light_src(pack_light_src(NO_CELL, 0)), None);
        assert_eq!(unpack_light_src(pack_light_src(42, 7)), Some((42, 7)));
        let unpacked = unpack_light_src(pack_light_src(65535, 65535));
        assert!(unpacked.is_some());
        assert_eq!(unpacked, Some((65535, 65534)));
    }
}
