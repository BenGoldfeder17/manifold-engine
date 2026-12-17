//! Per-vertex base colour of a mesh triangle, carried inside the 96-byte [`GpuMeshTri`].
//!
//! A triangle with [`TRI_FLAG_VERTEX_COLOR`] set in `GpuMeshTri::material` stores the colours of
//! its three vertices as 3 x RGB777 (sRGB-encoded like `GpuMeshTri::rgba`, 7 bits per channel) in
//! the two words that otherwise hold the opacity micro-map (`uv2[2]`) and the packed vertex
//! tangents (`uv2[3]`):
//!
//! - vertex 0: bits 0-20 of `uv2[2]`;
//! - vertex 1: bits 21-31 of `uv2[2]` (its low 11 bits) and bits 0-9 of `uv2[3]` (its high 10);
//! - vertex 2: bits 10-30 of `uv2[3]`.
//!
//! Bit 31 of `uv2[3]` ([`crate::TANGENT_PRESENT_BIT`]) stays clear, so every tangent reader sees
//! "no tangents". A triangle is given vertex colours only when it needs neither word: its part has
//! no vertex tangents and it is not a textured cut-out (see [`vertex_color_eligible`]).
//! `GpuMeshTri::rgba` keeps the triangle's flat colour and its alpha, which every reader that wants
//! one colour per triangle (emitter extraction, cut-outs, the stylised bounce) still uses.
//!
//! Each vertex is quantised on its own, so a vertex shared by several triangles has the same colour
//! in all of them. Colours are interpolated in the sRGB-encoded space they are stored in. The
//! shader twin is `mesh_tri_color` in `march.wgsl`.

use crate::bvh::{GpuMeshTri, NO_MESH_TEX, TRI_FLAG_VERTEX_COLOR};
use crate::math::unpack_rgba8;

/// Bits per colour channel of a packed vertex colour.
pub const VERTEX_COLOR_BITS: u32 = 7;
/// Largest value of one packed channel (`127`).
pub const VERTEX_COLOR_MAX: u32 = (1 << VERTEX_COLOR_BITS) - 1;

#[inline]
fn quantise(c: [f32; 3]) -> u32 {
    let q = |v: f32| {
        let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        (v * VERTEX_COLOR_MAX as f32).round() as u32
    };
    q(c[0]) | (q(c[1]) << VERTEX_COLOR_BITS) | (q(c[2]) << (2 * VERTEX_COLOR_BITS))
}

#[inline]
fn dequantise(p: u32) -> [f32; 3] {
    let d = |s: u32| ((p >> s) & VERTEX_COLOR_MAX) as f32 / VERTEX_COLOR_MAX as f32;
    [d(0), d(VERTEX_COLOR_BITS), d(2 * VERTEX_COLOR_BITS)]
}

/// Pack the sRGB-encoded colours (`0..=1` per channel) of vertices 0, 1 and 2 into the
/// `(uv2[2], uv2[3])` words of a [`GpuMeshTri`]. Non-finite channels pack as 0.
pub fn pack_vertex_colors(colors: [[f32; 3]; 3]) -> (u32, u32) {
    let [c0, c1, c2] = colors.map(quantise);
    (c0 | (c1 << 21), (c1 >> 11) | (c2 << 10))
}

/// Inverse of [`pack_vertex_colors`]: the three vertex colours, each channel a multiple of `1/127`.
pub fn unpack_vertex_colors(word0: u32, word1: u32) -> [[f32; 3]; 3] {
    let c0 = word0 & 0x1F_FFFF;
    let c1 = (word0 >> 21) | ((word1 & 0x3FF) << 11);
    let c2 = (word1 >> 10) & 0x1F_FFFF;
    [dequantise(c0), dequantise(c1), dequantise(c2)]
}

/// Whether a triangle with the packed `material` word and absolute `tex_layer`, in a part with or
/// without vertex tangents, can carry vertex colours: it must not need the tangent word (no vertex
/// tangents) nor the opacity micro-map word (not a textured cut-out).
#[inline]
pub fn vertex_color_eligible(material: u32, tex_layer: u32, part_has_tangents: bool) -> bool {
    let cut_out = ((material >> 8) & 0xFF) != 0;
    !part_has_tangents && !(cut_out && tex_layer != NO_MESH_TEX)
}

impl GpuMeshTri {
    /// `true` when this triangle carries per-vertex colours ([`TRI_FLAG_VERTEX_COLOR`]).
    #[inline]
    pub fn has_vertex_colors(&self) -> bool {
        (self.material & TRI_FLAG_VERTEX_COLOR) != 0
    }

    /// The sRGB-encoded colours of vertices 0, 1 and 2, or `None` for a flat-coloured triangle.
    pub fn vertex_colors(&self) -> Option<[[f32; 3]; 3]> {
        self.has_vertex_colors().then(|| unpack_vertex_colors(self.uv2[2].to_bits(), self.uv2[3].to_bits()))
    }

    /// Store per-vertex colours (sRGB-encoded) and set [`TRI_FLAG_VERTEX_COLOR`]. This overwrites
    /// the micro-map and tangent words, so call it only for a triangle that passes
    /// [`vertex_color_eligible`].
    pub fn set_vertex_colors(&mut self, colors: [[f32; 3]; 3]) {
        let (w0, w1) = pack_vertex_colors(colors);
        self.uv2[2] = f32::from_bits(w0);
        self.uv2[3] = f32::from_bits(w1);
        self.material |= TRI_FLAG_VERTEX_COLOR;
    }

    /// sRGB-encoded base colour at barycentrics `(u, v)` (weights of vertices 1 and 2): the vertex
    /// colours interpolated, or `rgba`'s colour for a flat-coloured triangle. CPU twin of
    /// `mesh_tri_color` in `march.wgsl`.
    pub fn color_at(&self, u: f32, v: f32) -> [f32; 3] {
        match self.vertex_colors() {
            Some([c0, c1, c2]) => {
                let w = 1.0 - u - v;
                [0, 1, 2].map(|k| c0[k] * w + c1[k] * u + c2[k] * v)
            }
            None => {
                let c = unpack_rgba8(self.rgba);
                [c[0], c[1], c[2]]
            }
        }
    }
}
