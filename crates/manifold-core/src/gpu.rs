//! Fixed-size GPU storage record packing for manifold cells and baked portal light references.

use crate::rng::hash2;
use crate::world::{CellId, NO_CELL, World};
use bytemuck::{Pod, Zeroable};

pub const LIGHTS_PER_CELL: usize = 4;

/// 192-byte GPU cell record matching `struct Cell` in [`crate::wgsl::prelude`].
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
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightRef {
    pub pos: [f32; 3],
    pub strength: f32,
    pub src: CellId,
}

impl LightRef {
    pub const NONE: LightRef = LightRef {
        pos: [0.0; 3],
        strength: 0.0,
        src: NO_CELL,
    };
}

#[derive(Clone, Debug, PartialEq)]
pub struct LightBake {
    pub lights: Vec<[LightRef; LIGHTS_PER_CELL]>,
    pub ambient: Vec<[f32; 4]>,
}

impl LightBake {
    pub fn flat(cells: usize, ambient: f32) -> Self {
        Self {
            lights: vec![[LightRef::NONE; LIGHTS_PER_CELL]; cells],
            ambient: vec![[ambient; 4]; cells],
        }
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
        (c.floor_mat as u32)
            | ((c.ceil_mat as u32) << 8)
            | ((c.wall_mat as u32) << 16)
            | ((c.zone as u32) << 24),
        (c.pillars as u32)
            | ((c.light as u32) << 8)
            | ((c.prop as u32) << 16)
            | ((c.prop_seed as u32) << 24),
        (c.decal as u32) | ((c.decal_seed as u32) << 8) | ((c.flags as u32) << 16),
        hash2(
            id,
            (world.meta.seed as u32) ^ ((world.meta.seed >> 32) as u32),
        ),
    ];
    let i = id as usize;
    g.ambient = bake.ambient.get(i).copied().unwrap_or([0.15; 4]);
    let lights = bake
        .lights
        .get(i)
        .copied()
        .unwrap_or([LightRef::NONE; LIGHTS_PER_CELL]);
    for (k, l) in lights.iter().enumerate() {
        g.lights[k] = [l.pos[0], l.pos[1], l.pos[2], l.strength];
        g.light_src[k] = l.src;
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

pub fn pack_cells(world: &World, bake: &LightBake) -> Vec<GpuCell> {
    (0..world.len() as CellId)
        .map(|id| pack_cell(world, bake, id))
        .collect()
}
