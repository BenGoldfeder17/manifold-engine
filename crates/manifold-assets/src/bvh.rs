//! Stackless threaded skip-pointer SAH BVH for GPU ray tracing of 3D meshes across portals.

use crate::math::{
    cross3, dot3, normalize3, oct_decode_snorm16, srgb_to_linear, sub3, unpack_rgba8, unpack_rough_emit,
    unpack_tri_material,
};
use crate::mesh_material::{GpuMeshMaterial, MESH_MAT_DOUBLE_SIDED, MESH_MAT_NO_LIGHT, MESH_MAT_SAMPLED_EMITTER};
use bytemuck::{Pod, Zeroable};
use manifold_core::topo::{pass_sight, unfold_all};
use manifold_core::world::{CellId, Pose, World};

pub const MESH_TEX_SIZE: u32 = 256;
pub const NO_MESH_TEX: u32 = 0xFFFF_FFFF;
pub const BVH_SENTINEL: u32 = 0xFFFF_FFFF;

pub const INST_FLAG_MIRRORED: u32 = 1 << 0;
pub const INST_FLAG_HIGHLIGHTED: u32 = 1 << 1;
pub const INST_FLAG_PORTAL_DUP: u32 = 1 << 2;
/// First-person view-model instance (`INST_FLAG_VIEWMODEL` in `march.wgsl`): tested only by
/// primary rays in the camera's own cell, out to [`VIEW_MODEL_REACH`] through walls; skipped by
/// shadow, reflection and GI rays; zero motion vectors. See [`place_view_model_instance`].
pub const INST_FLAG_VIEWMODEL: u32 = 1 << 3;
/// The instance casts no shadow (`INST_FLAG_NO_SHADOW` in `march.wgsl`): skipped by the shadow
/// rays of area lights and the sun, still hit by camera, reflection and GI rays. Set from
/// `MeshPlacement::casts_shadow`.
pub const INST_FLAG_NO_SHADOW: u32 = 1 << 4;
/// The instance is tested by shadow rays only (`INST_FLAG_SHADOW_ONLY` in `march.wgsl`).
pub const INST_FLAG_SHADOW_ONLY: u32 = 1 << 5;
/// The instance is skipped by secondary reflection and GI rays (`INST_FLAG_NO_SECONDARY` in `march.wgsl`).
pub const INST_FLAG_NO_SECONDARY: u32 = 1 << 6;
/// The instance carries a sampled emitter material (`INST_FLAG_SAMPLED_EMITTER` in `march.wgsl`).
pub const INST_FLAG_SAMPLED_EMITTER: u32 = 1 << 7;
/// The instance is skipped by camera (G-buffer) rays (`INST_FLAG_NO_PRIMARY` in `march.wgsl`) and
/// by nothing else: shadow, reflection and GI rays still test it unless their own bit says otherwise.
pub const INST_FLAG_NO_PRIMARY: u32 = 1 << 12;
/// The instance's BVH is direction-ordered (`INST_FLAG_ORDERED_BVH` in `march.wgsl`): its
/// `meta[1]` nodes are [`crate::bvh_ordered::BVH_ORDER_VARIANTS`] copies of one tree, and a walk
/// enters the copy for the ray's octant ([`crate::bvh_ordered::ordered_bvh_entry`]).
pub const INST_FLAG_ORDERED_BVH: u32 = 1 << 13;
/// With [`INST_FLAG_ORDERED_BVH`]: the instance's BVH is [`crate::bvh_clip::CLIPPED_BVH_COPIES`]
/// copies, eight whose boxes are clipped to where its alpha-cut triangles can stop a ray, then
/// eight with full boxes for walks at coarse cut-out levels (`INST_FLAG_CLIPPED_BVH` in
/// `march.wgsl`; see [`crate::bvh_clip`]).
pub const INST_FLAG_CLIPPED_BVH: u32 = 1 << 14;
/// Shift of the 4-bit cutout mip level inside `GpuMeshInst::meta[2]` (bits 8-11; bit 12 is
/// [`INST_FLAG_NO_PRIMARY`], bit 13 [`INST_FLAG_ORDERED_BVH`], bit 14 [`INST_FLAG_CLIPPED_BVH`];
/// bits 15-31 free).
pub const INST_CUTOUT_LEVEL_SHIFT: u32 = 8;
/// Mask of the 4-bit cutout mip level after shifting (`GpuMeshInst::meta[2]`; bits 15-31 free).
pub const INST_CUTOUT_LEVEL_MASK: u32 = 0xF;
/// Instance-flag bits a placement's ray mask and `casts_shadow` own (4-6 and 12). The frame
/// builder assigns exactly these bits on every instance of a world placement.
pub const INST_RAY_MASK_BITS: u32 =
    INST_FLAG_NO_SHADOW | INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY | INST_FLAG_NO_PRIMARY;

/// Which rays see a mesh placement ([`crate::starter::MeshPlacement::ray_mask`]). Default: all.
/// The three ray kinds are independent, so every combination is a distinct mask: e.g.
/// [`RayMask::SECONDARY_ONLY`] is a stand-in only reflections and GI see, and
/// [`RayMask::PRIMARY_ONLY`] a camera-only mesh. A mask with no ray at all places nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RayMask {
    /// Camera (G-buffer) rays.
    pub primary: bool,
    /// Shadow rays of lights and the sun.
    pub shadow: bool,
    /// Reflection, GI, near-field and transmission rays (and probe rays).
    pub secondary: bool,
}

impl Default for RayMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl RayMask {
    pub const ALL: Self = Self { primary: true, shadow: true, secondary: true };
    pub const SHADOW_ONLY: Self = Self { primary: false, shadow: true, secondary: false };
    pub const NO_SHADOW: Self = Self { primary: true, shadow: false, secondary: true };
    pub const NO_SECONDARY: Self = Self { primary: true, shadow: true, secondary: false };
    /// Hidden from the camera, seen by shadow, reflection and GI rays: a cheap stand-in for a
    /// mesh placed [`RayMask::PRIMARY_ONLY`].
    pub const NO_PRIMARY: Self = Self { primary: false, shadow: true, secondary: true };
    /// Seen by reflection, GI, near-field, transmission and probe rays only: a cheap stand-in
    /// for a mesh placed [`RayMask::NO_SECONDARY`].
    pub const SECONDARY_ONLY: Self = Self { primary: false, shadow: false, secondary: true };
    /// Seen by the camera only (no shadow, absent from reflections and bounce light).
    pub const PRIMARY_ONLY: Self = Self { primary: true, shadow: false, secondary: false };

    /// `INST_FLAG_*` bits for this mask: `!shadow` -> [`INST_FLAG_NO_SHADOW`]; `!secondary` ->
    /// [`INST_FLAG_NO_SECONDARY`]; `!primary` -> [`INST_FLAG_NO_PRIMARY`]. The one exception is
    /// exactly [`RayMask::SHADOW_ONLY`], which keeps its older encoding [`INST_FLAG_SHADOW_ONLY`] |
    /// [`INST_FLAG_NO_SECONDARY`] (the same rays, and the flag the renderer keys shadow proxies on).
    pub fn inst_flags(self) -> u32 {
        if self == Self::SHADOW_ONLY {
            return INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY;
        }
        let mut flags = 0u32;
        if !self.shadow {
            flags |= INST_FLAG_NO_SHADOW;
        }
        if !self.secondary {
            flags |= INST_FLAG_NO_SECONDARY;
        }
        if !self.primary {
            flags |= INST_FLAG_NO_PRIMARY;
        }
        flags
    }

    /// `false` when no ray sees it (the frame builder skips the placement).
    pub fn any(self) -> bool {
        self.primary || self.shadow || self.secondary
    }
}

/// Ray kinds of the walks (`JOB_KIND_*` in `march.wgsl`: 0 primary, 1 shadow, 2 secondary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RayKind {
    Primary,
    Shadow,
    Secondary,
}

impl RayKind {
    pub fn job_kind(self) -> u32 {
        match self {
            Self::Primary => 0,
            Self::Shadow => 1,
            Self::Secondary => 2,
        }
    }
}

/// CPU twin of `inst_passes_filter` in `march.wgsl` for instance flags `flags` (`meta[2]`):
/// primary rays skip [`INST_FLAG_SHADOW_ONLY`] and [`INST_FLAG_NO_PRIMARY`]; shadow rays skip [`INST_FLAG_VIEWMODEL`] and
/// [`INST_FLAG_NO_SHADOW`]; secondary rays skip [`INST_FLAG_VIEWMODEL`],
/// [`INST_FLAG_NO_SECONDARY`] and [`INST_FLAG_SHADOW_ONLY`]. (View models for primary rays are
/// the G-buffer's separate phase, [`cpu_ray_view_model`].)
pub fn inst_passes_filter(flags: u32, kind: RayKind) -> bool {
    let reject = match kind {
        RayKind::Primary => INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_PRIMARY,
        RayKind::Shadow => INST_FLAG_VIEWMODEL | INST_FLAG_NO_SHADOW,
        RayKind::Secondary => INST_FLAG_VIEWMODEL | INST_FLAG_NO_SECONDARY | INST_FLAG_SHADOW_ONLY,
    };
    (flags & reject) == 0
}
/// Shift of the 10-bit mesh material index inside `GpuMeshTri::material` (bits 16-25).
pub const TRI_MATERIAL_SHIFT: u32 = 16;
/// Mask of the 10-bit mesh material index inside `GpuMeshTri::material`: every entry of the
/// [`crate::MESH_MATERIAL_COUNT`]-entry table fits.
pub const TRI_MATERIAL_MASK: u32 = 0x3FF;
const _: () = assert!(TRI_MATERIAL_MASK as usize + 1 >= crate::mesh_material::MESH_MATERIAL_COUNT);
/// Shadow rays pass through the triangle (`GpuMeshTri::material` bit 26), set from
/// [`crate::MeshMaterial::casts_shadow`]`: false`. The per-material twin of [`INST_FLAG_NO_SHADOW`].
pub const TRI_FLAG_NO_SHADOW: u32 = 1 << 26;
/// Reflection, GI and probe rays pass through the triangle (`GpuMeshTri::material` bit 27), set
/// from [`crate::MeshMaterial::visible_to_secondary`]`: false`. The per-material twin of
/// [`INST_FLAG_NO_SECONDARY`].
pub const TRI_FLAG_NO_SECONDARY: u32 = 1 << 27;
/// Triangle belongs to a transmissive material (`GpuMeshTri::material` bit 28).
pub const TRI_FLAG_TRANSMISSIVE: u32 = 1 << 28;
/// Triangle whose coverage of a pixel is resolved by the renderer, not by its geometry
/// (`GpuMeshTri::material` bit 29): the faces of a line's proxy prisms ([`crate::line::TRI_FLAG_LINE`]
/// is this bit; see [`crate::line`]).
pub const TRI_FLAG_HASHED_ALPHA: u32 = 1 << 29;
/// Triangle is a two-sided sheet (`GpuMeshTri::material` bit 30): its back is a real surface, not
/// the inside of a solid. Set from [`crate::PartSurface::double_sided`] or the part's
/// [`crate::MeshMaterial::double_sided`]. Every mesh triangle is drawn from both sides anyway (the
/// shading normal is turned toward the ray); the bit tells light probes that a ray reaching the
/// back has not entered geometry.
pub const TRI_FLAG_DOUBLE_SIDED: u32 = 1 << 30;
/// Triangle carries per-vertex colours in `GpuMeshTri::uv2[2..4]` (`GpuMeshTri::material` bit 31;
/// see [`crate::vertex_color`]).
pub const TRI_FLAG_VERTEX_COLOR: u32 = 1 << 31;

/// CPU twin of the ray-kind part of `leaf_accept` in `march.wgsl`: whether a ray of `kind` can
/// stop at a triangle whose `GpuMeshTri::material` word is `material` ([`TRI_FLAG_NO_SHADOW`],
/// [`TRI_FLAG_NO_SECONDARY`]). Camera rays see every triangle.
pub fn tri_passes_filter(material: u32, kind: RayKind) -> bool {
    let reject = match kind {
        RayKind::Primary => 0,
        RayKind::Shadow => TRI_FLAG_NO_SHADOW,
        RayKind::Secondary => TRI_FLAG_NO_SECONDARY,
    };
    (material & reject) == 0
}
/// How far (cells, along the primary ray from the eye) a view-model instance is drawn
/// (`VIEW_MODEL_REACH` in `march.wgsl`). Its hits within this distance win over any wall.
pub const VIEW_MODEL_REACH: f32 = 1.5;

/// Pitch and roll of a mesh instance in radians, applied after its yaw: yaw about `+z`, then
/// pitch about the instance's left axis, then roll about its forward axis. Rotation is about
/// the instance origin (the centre of the mesh's base).
///
/// - Positive `pitch` raises the forward axis (nose up), the same sign as
///   `manifold_core::view::Camera::pitch`, so `pitch = camera.pitch` makes a held model follow
///   the view up and down.
/// - Positive `roll` raises the instance's right side and lowers its left side, the same sign as
///   `Camera::roll` (a camera with roll `r` sees a model with roll `r` upright).
///
/// In a mirrored chart (`Pose::mirror`) the instance is the mirror image of the unmirrored one:
/// pitch is unchanged and roll still lowers the mesh's own left side.
///
/// Tilt is visual only: physics colliders (actor and NPC hitboxes) do not rotate.
///
/// Angles smaller than [`MESH_TILT_EPSILON`] count as zero: such an instance is placed and
/// traced exactly as an upright one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshTilt {
    pub pitch: f32,
    pub roll: f32,
}

/// Largest pitch or roll (radians, about 0.006 degrees) that still counts as upright in
/// [`MeshTilt::is_none`], so floating-point noise does not send an upright instance down the
/// tilted path.
pub const MESH_TILT_EPSILON: f32 = 1.0e-4;

impl MeshTilt {
    /// No tilt (the default).
    pub const NONE: Self = Self { pitch: 0.0, roll: 0.0 };

    pub const fn new(pitch: f32, roll: f32) -> Self {
        Self { pitch, roll }
    }

    /// `true` when both angles are smaller than [`MESH_TILT_EPSILON`] in magnitude (an upright
    /// instance, placed exactly as with [`MeshTilt::NONE`]). `false` when either is NaN.
    pub fn is_none(&self) -> bool {
        self.pitch.abs() < MESH_TILT_EPSILON && self.roll.abs() < MESH_TILT_EPSILON
    }
}

/// Most instances one frame can shade: the G-buffer stores a 16-bit instance index.
pub const MAX_FRAME_INSTANCES: usize = 1 << 16;
/// Most triangles one posed mesh can have: the G-buffer stores a 19-bit triangle index relative
/// to the instance's first triangle.
pub const MAX_MESH_TRIS: usize = 1 << 19;
/// Most triangles one frame can hold: BVH leaves address triangles with 24 bits.
pub const MAX_FRAME_TRIS: usize = 1 << 24;

pub(crate) const AABB_PAD: f32 = 1.0e-5;
const RAY_T_MIN: f32 = 1.0e-5;

/// 32-byte stackless pre-order BVH node (`miss_skip` rope eliminates GPU thread-local traversal stacks).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub leaf_info: u32,
    pub aabb_max: [f32; 3],
    pub miss_skip: u32,
}

/// 96-byte posed local-space triangle for ray tracing (`struct GpuMeshTri` in `march.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuMeshTri {
    pub v0: [f32; 3],
    /// Absolute layer in the GPU mesh texture array, or [`NO_MESH_TEX`].
    pub tex_layer: u32,
    pub e1: [f32; 3],
    /// sRGB-encoded base colour and alpha (RGBA8), multiplied with the texture.
    pub rgba: u32,
    pub e2: [f32; 3],
    pub rough_emit: u32,
    /// Octahedral snorm16 normals of vertices 0, 1, 2 (all equal on a flat-shaded triangle).
    pub normals: [u32; 3],
    /// Metallic and alpha-cutout threshold, see [`crate::math::pack_tri_material`].
    pub material: u32,
    /// Texture coordinates `(u0, v0, u1, v1)`, not wrapped (tiling survives interpolation; the
    /// shader wraps per sample).
    pub uv01: [f32; 4],
    /// Texture coordinates of vertex 2 in `[0..2]`; `[2]` = packed opacity micro-map (`u32` bits);
    /// `[3]` = packed vertex tangents (`u32` bits, see [`crate::tangents`]). With
    /// [`TRI_FLAG_VERTEX_COLOR`] set in `material`, `[2]` and `[3]` hold the three vertex colours
    /// instead (see [`crate::vertex_color`]).
    pub uv2: [f32; 4],
}

impl PartialEq for GpuMeshTri {
    fn eq(&self, other: &Self) -> bool {
        self.v0 == other.v0
            && self.tex_layer == other.tex_layer
            && self.e1 == other.e1
            && self.rgba == other.rgba
            && self.e2 == other.e2
            && self.rough_emit == other.rough_emit
            && self.normals == other.normals
            && self.material == other.material
            && self.uv01 == other.uv01
            && self.uv2[0] == other.uv2[0]
            && self.uv2[1] == other.uv2[1]
            && self.uv2[2].to_bits() == other.uv2[2].to_bits()
            && self.uv2[3].to_bits() == other.uv2[3].to_bits()
    }
}

impl GpuMeshTri {
    /// `true` when all three vertex normals are the same (flat shading).
    #[inline]
    pub fn is_flat(&self) -> bool {
        self.normals[0] == self.normals[1] && self.normals[1] == self.normals[2]
    }

    /// Local-space shading normal at barycentrics `(u, v)` (weights of vertices 1 and 2).
    pub fn normal_at(&self, u: f32, v: f32) -> [f32; 3] {
        let n0 = oct_decode_snorm16(self.normals[0]);
        if self.is_flat() {
            return n0;
        }
        let n1 = oct_decode_snorm16(self.normals[1]);
        let n2 = oct_decode_snorm16(self.normals[2]);
        let w = 1.0 - u - v;
        normalize3([0, 1, 2].map(|k| n0[k] * w + n1[k] * u + n2[k] * v))
    }

    /// Texture coordinate at barycentrics `(u, v)`, not wrapped.
    pub fn uv_at(&self, u: f32, v: f32) -> [f32; 2] {
        let w = 1.0 - u - v;
        [
            self.uv01[0] * w + self.uv01[2] * u + self.uv2[0] * v,
            self.uv01[1] * w + self.uv01[3] * u + self.uv2[1] * v,
        ]
    }

    /// Alpha-cutout threshold (`0` = opaque).
    #[inline]
    pub fn alpha_cutoff(&self) -> f32 {
        unpack_tri_material(self.material).1
    }

    #[inline]
    pub fn aabb(&self) -> ([f32; 3], [f32; 3]) {
        let v1 = [self.v0[0] + self.e1[0], self.v0[1] + self.e1[1], self.v0[2] + self.e1[2]];
        let v2 = [self.v0[0] + self.e2[0], self.v0[1] + self.e2[1], self.v0[2] + self.e2[2]];
        (
            [
                self.v0[0].min(v1[0]).min(v2[0]) - AABB_PAD,
                self.v0[1].min(v1[1]).min(v2[1]) - AABB_PAD,
                self.v0[2].min(v1[2]).min(v2[2]) - AABB_PAD,
            ],
            [
                self.v0[0].max(v1[0]).max(v2[0]) + AABB_PAD,
                self.v0[1].max(v1[1]).max(v2[1]) + AABB_PAD,
                self.v0[2].max(v1[2]).max(v2[2]) + AABB_PAD,
            ],
        )
    }

    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        [
            self.v0[0] + (self.e1[0] + self.e2[0]) * (1.0 / 3.0),
            self.v0[1] + (self.e1[1] + self.e2[1]) * (1.0 / 3.0),
            self.v0[2] + (self.e1[2] + self.e2[2]) * (1.0 / 3.0),
        ]
    }
}

/// 112-byte cell-local 3D mesh instance referencing a posed BVH in [`MeshGpuFrame`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshInst {
    pub cell_aabb_min: [f32; 3],
    pub cell: u32,
    pub cell_aabb_max: [f32; 3],
    pub bvh_root: u32,
    pub c2l_row0: [f32; 4],
    pub c2l_row1: [f32; 4],
    pub c2l_row2: [f32; 4],
    /// `[mesh_id, bvh node count, INST_FLAG_* bits, index of the instance's first triangle in
    /// the frame]` (`inst_info` in WGSL).
    pub meta: [u32; 4],
    /// Per-instance words (`inst_extra` in WGSL); all zero is the neutral value. `[0]` is the
    /// packed tint and opacity ([`crate::inst_tint::pack_inst_tint`]; `0` = untinted, opaque);
    /// `[1..4]` are reserved and must be zero.
    pub extra: [u32; 4],
}

/// Triangle count and BVH-to-mesh permutation for one dynamic-tail posed BVH referenced by a
/// tracked (`motion_key != 0`) placement. Allows the renderer to align previous-frame deformed
/// triangles with the current frame's BVH triangle order even across SAH topology rebuilds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeformBvhMeta {
    /// Frame-global index of the BVH's first triangle (`GpuMeshInst::meta[3]`).
    pub first_tri: u32,
    /// Number of triangles in this posed BVH.
    pub tri_count: u32,
    /// For each BVH-order triangle `k` in `0..tri_count`, its original mesh-order triangle index
    /// (`BuiltBvh::order[k]`).
    pub order: Vec<u32>,
}

/// Minimum emitted luminance (cd/m2) for automatic extraction of an emissive mesh placement
/// into a fitted physical area light (unless `MESH_MAT_SAMPLED_EMITTER` opts in explicitly).
pub const EMISSIVE_MESH_THRESHOLD_NITS: f32 = 50.0;

/// Fitted geometric shape of an area light automatically extracted from an emissive mesh placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmissiveLightShape {
    Sphere,
    Rect,
    Disc,
}

/// Fitted physical area light extracted from an emissive mesh placement in its placement cell's
/// chart (merged into the dynamic-light table in physical mode only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmissiveMeshLight {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    pub half_size: [f32; 2],
    /// Normalised linear RGB colour (peak channel = 1.0 when non-zero).
    pub color: [f32; 3],
    /// Total luminous flux in lumens (`color * lumens` equals integrated spectral flux).
    pub lumens: f32,
    pub shape: EmissiveLightShape,
    pub two_sided: bool,
}

/// Local-space (unit-scale) fitted emitter extracted from a mesh's triangles, cached per static
/// mesh and transformed into each placement's cell chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EmissiveMeshLocal {
    pub(crate) center: [f32; 3],
    pub(crate) normal: [f32; 3],
    pub(crate) axis_u: [f32; 3],
    pub(crate) axis_v: [f32; 3],
    pub(crate) half_size: [f32; 2],
    pub(crate) face_offset_cells: f32,
    pub(crate) color: [f32; 3],
    pub(crate) lumens_unit_scale: f32,
    pub(crate) shape: EmissiveLightShape,
    pub(crate) two_sided: bool,
}

/// Per-frame GPU upload bundle containing all active BVH nodes, triangles, and cell-local instances.
///
/// Frames produced by [`crate::AssetRegistry::build_gpu_frame_with_clips`] store static meshes once
/// in a shared [`MeshPool`] (`pool: Some(..)`) at global indices `0..dynamic_base()`, while `nodes`
/// and `tris` hold only this frame's dynamic tail (posed, animated meshes) starting at
/// [`MeshGpuFrame::dynamic_base`]. Hand-built frames (`pool: None`) store everything in `nodes` and
/// `tris`. Use [`MeshGpuFrame::node`], [`MeshGpuFrame::tri`], [`MeshGpuFrame::node_count`],
/// [`MeshGpuFrame::tri_count`], [`MeshGpuFrame::node_slice`], and [`MeshGpuFrame::tri_slice`] to
/// read frame-global indices uniformly.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshGpuFrame {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuMeshTri>,
    pub instances: Vec<GpuMeshInst>,
    /// Static geometry this frame shares with other frames (`AssetRegistry` frames always have
    /// one). `None` (hand-built frames): `nodes` / `tris` hold everything, as before. With a pool,
    /// `nodes` / `tris` are this frame's own part (posed meshes) and start at
    /// [`MeshGpuFrame::dynamic_base`]; read frame-global indices with [`MeshGpuFrame::node`] /
    /// [`MeshGpuFrame::tri`].
    pub pool: Option<std::sync::Arc<MeshPool>>,
    /// Per-instance persistent motion key parallel to `instances` (`0` = untracked/static).
    /// Empty when no instance in this frame carries a non-zero motion key.
    pub instance_motion_keys: Vec<u64>,
    /// Triangle-order metadata for dynamic-tail posed BVHs referenced by tracked
    /// (`motion_key != 0`) animated/skinned placements. Empty when none exist.
    pub deform_bvhs: Vec<DeformBvhMeta>,
    /// Fitted physical area lights automatically extracted from emissive mesh placements whose
    /// instances carry [`INST_FLAG_SAMPLED_EMITTER`]. Consumed by the physical renderer only;
    /// ignored in stylised mode.
    pub emissive_lights: Vec<EmissiveMeshLight>,
}

impl MeshGpuFrame {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Global `(node_base, tri_base)` where this frame's own dynamic tail (`nodes`, `tris`) begins.
    /// `(0, 0)` when `pool` is `None`.
    #[inline]
    pub fn dynamic_base(&self) -> (u32, u32) {
        match &self.pool {
            Some(p) => (p.nodes().len() as u32, p.tris().len() as u32),
            None => (0, 0),
        }
    }

    /// Total frame-global BVH node count (shared pool plus dynamic tail).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.pool_nodes().len() + self.nodes.len()
    }

    /// Total frame-global triangle count (shared pool plus dynamic tail).
    #[inline]
    pub fn tri_count(&self) -> usize {
        self.pool_tris().len() + self.tris.len()
    }

    /// Borrow BVH node at frame-global index `i`.
    #[inline]
    pub fn node(&self, i: u32) -> Option<&GpuBvhNode> {
        let idx = i as usize;
        let pn = self.pool_nodes();
        if idx < pn.len() { pn.get(idx) } else { self.nodes.get(idx - pn.len()) }
    }

    /// Borrow triangle at frame-global index `i`.
    #[inline]
    pub fn tri(&self, i: u32) -> Option<&GpuMeshTri> {
        let idx = i as usize;
        let pt = self.pool_tris();
        if idx < pt.len() { pt.get(idx) } else { self.tris.get(idx - pt.len()) }
    }

    /// Borrow a contiguous slice of BVH nodes starting at frame-global index `first` when the range
    /// lies entirely inside the pool or entirely inside the dynamic tail; `None` if out of bounds
    /// or straddling the boundary.
    #[inline]
    pub fn node_slice(&self, first: u32, count: u32) -> Option<&[GpuBvhNode]> {
        let start = first as usize;
        let end = start.checked_add(count as usize)?;
        let pn = self.pool_nodes();
        if end <= pn.len() {
            Some(&pn[start..end])
        } else if start >= pn.len() {
            let rel_s = start - pn.len();
            let rel_e = end - pn.len();
            self.nodes.get(rel_s..rel_e)
        } else {
            None
        }
    }

    /// Borrow a contiguous slice of triangles starting at frame-global index `first` when the range
    /// lies entirely inside the pool or entirely inside the dynamic tail; `None` if out of bounds
    /// or straddling the boundary.
    #[inline]
    pub fn tri_slice(&self, first: u32, count: u32) -> Option<&[GpuMeshTri]> {
        let start = first as usize;
        let end = start.checked_add(count as usize)?;
        let pt = self.pool_tris();
        if end <= pt.len() {
            Some(&pt[start..end])
        } else if start >= pt.len() {
            let rel_s = start - pt.len();
            let rel_e = end - pt.len();
            self.tris.get(rel_s..rel_e)
        } else {
            None
        }
    }

    /// Shared static pool BVH nodes (empty when `pool` is `None`).
    #[inline]
    pub fn pool_nodes(&self) -> &[GpuBvhNode] {
        self.pool.as_deref().map_or(&[], MeshPool::nodes)
    }

    /// Shared static pool triangles (empty when `pool` is `None`).
    #[inline]
    pub fn pool_tris(&self) -> &[GpuMeshTri] {
        self.pool.as_deref().map_or(&[], MeshPool::tris)
    }

    /// Identity key of the attached static pool, if any.
    #[inline]
    pub fn pool_key(&self) -> Option<PoolKey> {
        self.pool.as_deref().map(MeshPool::key)
    }

    /// Persistent motion key of instance `i` (`0` = untracked/static).
    #[inline]
    pub fn instance_motion_key(&self, i: usize) -> u64 {
        self.instance_motion_keys.get(i).copied().unwrap_or(0)
    }

    /// Materialise a flat pool-less copy (`pool: None`) with pool arrays followed by dynamic tail
    /// arrays and identical instances and frame-global indices. For tests and tools.
    pub fn to_flat(&self) -> MeshGpuFrame {
        let pn = self.pool_nodes();
        let pt = self.pool_tris();
        let mut nodes = Vec::with_capacity(pn.len() + self.nodes.len());
        nodes.extend_from_slice(pn);
        nodes.extend_from_slice(&self.nodes);
        let mut tris = Vec::with_capacity(pt.len() + self.tris.len());
        tris.extend_from_slice(pt);
        tris.extend_from_slice(&self.tris);
        MeshGpuFrame {
            nodes,
            tris,
            instances: self.instances.clone(),
            pool: None,
            instance_motion_keys: self.instance_motion_keys.clone(),
            deform_bvhs: self.deform_bvhs.clone(),
            emissive_lights: self.emissive_lights.clone(),
        }
    }

    /// Problems that make this frame render incorrectly: more than [`MAX_FRAME_INSTANCES`]
    /// instances, more than [`MAX_FRAME_TRIS`] triangles, or a posed mesh with more than
    /// [`MAX_MESH_TRIS`] triangles. Empty when the frame is within limits.
    pub fn limit_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.instances.len() > MAX_FRAME_INSTANCES {
            out.push(format!(
                "{} mesh instances in one frame; only {MAX_FRAME_INSTANCES} can be shaded correctly",
                self.instances.len()
            ));
        }
        let total_tris = self.tri_count();
        if total_tris > MAX_FRAME_TRIS {
            out.push(format!("{total_tris} mesh triangles in one frame; BVH leaves address at most {MAX_FRAME_TRIS}"));
        }
        if total_tris > MAX_MESH_TRIS {
            // Only then can a single mesh be too large: measure each distinct BVH's triangle span.
            let mut seen = std::collections::HashSet::new();
            for inst in &self.instances {
                if !seen.insert(inst.bvh_root) {
                    continue;
                }
                let end_tri = self
                    .node_slice(inst.bvh_root, inst.meta[1])
                    .unwrap_or(&[])
                    .iter()
                    .filter(|n| n.leaf_info >> 24 > 0)
                    .map(|n| (n.leaf_info & 0x00FF_FFFF) + (n.leaf_info >> 24))
                    .max()
                    .unwrap_or(0);
                let span = end_tri.saturating_sub(inst.meta[3]) as usize;
                if span > MAX_MESH_TRIS {
                    out.push(format!(
                        "mesh {} has {span} triangles; only the first {MAX_MESH_TRIS} can be shaded correctly",
                        inst.meta[0]
                    ));
                }
            }
        }
        out
    }

    /// Keep only what fits buffers of `max_nodes` BVH nodes, `max_tris` triangles and
    /// `max_instances` instances: instances whose BVH (`bvh_root .. bvh_root + node count`) or
    /// triangle span lies beyond a cap are removed, then this frame's own `nodes`/`tris` (the
    /// dynamic tail) are truncated to the remaining room above `dynamic_base()` and `instances` to
    /// `max_instances`. The shared `pool` `Arc` is never mutated or truncated (the renderer uploads
    /// at most the cap of it). Returns how many instances were removed. Instances that stay are
    /// unchanged (their indices into nodes and triangles stay valid).
    ///
    /// Which instances go: over the node or triangle cap, those whose BVH lies latest in the
    /// frame. [`crate::AssetRegistry::build_gpu_frame_with_clips`] appends each posed BVH where its
    /// pose first appears in the placement list and lets later placements in that pose share it,
    /// so these are the placements whose pose first appears latest; a late placement that shares
    /// an earlier pose stays. Over the instance cap, the last instances go. Put what matters most
    /// (the player, the kart, view models) first, as for sprites, animated meshes especially (each
    /// clip and animation time is a pose of its own).
    ///
    /// A BVH's triangles end at the larger of its leaves' highest triangle and the instance's
    /// first triangle (`meta[3]`) plus its leaves' triangle count: leaves store 24-bit triangle
    /// indices, so past [`MAX_FRAME_TRIS`] only the second is right.
    pub fn truncate_to_fit(&mut self, max_nodes: usize, max_tris: usize, max_instances: usize) -> usize {
        let before = self.instances.len();
        let (base_n, base_t) = self.dynamic_base();
        let total_n = self.node_count();
        let total_t = self.tri_count();
        if total_n > max_nodes || total_t > max_tris {
            // Whether each distinct BVH fits, measured once per BVH.
            let mut fits = std::collections::HashMap::new();
            let pool_nodes = self.pool.as_deref().map_or(&[][..], MeshPool::nodes);
            let own_nodes = &self.nodes;
            let node_slice = |first: u32, count: u32| -> Option<&[GpuBvhNode]> {
                let s = first as usize;
                let e = s.checked_add(count as usize)?;
                if e <= pool_nodes.len() {
                    Some(&pool_nodes[s..e])
                } else if s >= pool_nodes.len() {
                    own_nodes.get(s - pool_nodes.len()..e - pool_nodes.len())
                } else {
                    None
                }
            };
            let has_keys = !self.instance_motion_keys.is_empty();
            let mut keep_idx = 0usize;
            let mut new_keys = if has_keys { Vec::with_capacity(self.instances.len()) } else { Vec::new() };
            self.instances.retain(|inst| {
                let keep = *fits.entry((inst.bvh_root, inst.meta[3])).or_insert_with(|| {
                    let (root, count) = (inst.bvh_root as usize, inst.meta[1] as usize);
                    let node_end = root.saturating_add(count);
                    if node_end > max_nodes || node_end > total_n {
                        return false;
                    }
                    let Some(slice) = node_slice(inst.bvh_root, inst.meta[1]) else {
                        return false;
                    };
                    let (mut leaf_end, mut leaf_tris) = (0usize, 0usize);
                    for n in slice {
                        let leaf = (n.leaf_info >> 24) as usize;
                        if leaf > 0 {
                            leaf_end = leaf_end.max((n.leaf_info & 0x00FF_FFFF) as usize + leaf);
                            leaf_tris += leaf;
                        }
                    }
                    // Every direction-ordered (or clipped) copy of the tree names each leaf once.
                    leaf_tris /= crate::bvh_clip::bvh_copies(inst.meta[2]) as usize;
                    leaf_end.max(inst.meta[3] as usize + leaf_tris) <= max_tris
                });
                if has_keys && keep {
                    new_keys.push(self.instance_motion_keys.get(keep_idx).copied().unwrap_or(0));
                }
                keep_idx += 1;
                keep
            });
            if has_keys {
                self.instance_motion_keys = new_keys;
            }
            self.nodes.truncate(max_nodes.saturating_sub(base_n as usize));
            self.tris.truncate(max_tris.saturating_sub(base_t as usize));
        }
        self.instances.truncate(max_instances);
        if !self.instance_motion_keys.is_empty() {
            self.instance_motion_keys.truncate(self.instances.len());
        }
        if !self.deform_bvhs.is_empty() {
            let cur_tris = self.tri_count();
            self.deform_bvhs.retain(|d| (d.first_tri as usize).saturating_add(d.tri_count as usize) <= cur_tris);
        }
        before - self.instances.len()
    }
}

#[derive(Clone, Debug)]
pub struct BuiltBvh {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuMeshTri>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    /// For each triangle of `tris` (BVH order), its index in the slice given to [`build_bvh`]
    /// (mesh order). Empty for an empty BVH. [`refit_bvh`] uses it.
    pub order: Vec<u32>,
}

impl BuiltBvh {
    /// An empty BVH with zero nodes, triangles, and order entries.
    pub fn empty() -> Self {
        Self { nodes: Vec::new(), tris: Vec::new(), aabb_min: [0.0; 3], aabb_max: [0.0; 3], order: Vec::new() }
    }

    /// Half surface area (`dx*dy + dy*dz + dz*dx`) of the root AABB, or `0.0` when empty.
    #[inline]
    pub fn root_half_area(&self) -> f32 {
        if self.nodes.is_empty() { 0.0 } else { half_area(self.aabb_min, self.aabb_max) }
    }
}

struct BuildNode {
    lo: [f32; 3],
    hi: [f32; 3],
    first: u32,
    count: u32,
    left: u32,
    right: u32,
}

/// Bins per axis of the SAH split search.
const SAH_BINS: usize = 16;
/// Largest leaf the SAH may keep when splitting does not pay off (the shaders test up to this many
/// triangles per leaf; see `MAX_LEAF_TRIS` in `march.wgsl`).
pub const MAX_LEAF_TRIS: u32 = 4;

#[inline]
fn union_aabb(a_lo: [f32; 3], a_hi: [f32; 3], b_lo: [f32; 3], b_hi: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [a_lo[0].min(b_lo[0]), a_lo[1].min(b_lo[1]), a_lo[2].min(b_lo[2])],
        [a_hi[0].max(b_hi[0]), a_hi[1].max(b_hi[1]), a_hi[2].max(b_hi[2])],
    )
}

#[inline]
fn half_area(lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let d = [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)];
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

const EMPTY_LO: [f32; 3] = [f32::INFINITY; 3];
const EMPTY_HI: [f32; 3] = [f32::NEG_INFINITY; 3];

/// Build a stackless pre-order binary BVH with `miss_skip` ropes using a binned surface-area
/// heuristic (16 bins on each axis, leaves of at most 4 triangles, median split when the
/// centroids coincide). The build is iterative and deterministic: the same triangles in the same
/// order always give the same tree.
pub fn build_bvh(tris: &[GpuMeshTri]) -> BuiltBvh {
    if tris.is_empty() {
        return BuiltBvh::empty();
    }
    let boxes: Vec<([f32; 3], [f32; 3])> = tris.iter().map(|t| t.aabb()).collect();
    let cents: Vec<[f32; 3]> = tris.iter().map(|t| t.centroid()).collect();
    build_bvh_over_boxes(tris, &boxes, cents)
}

/// [`build_bvh`] with `boxes[i]` and `cents[i]` standing for triangle `i`'s box and centroid
/// (`crate::bvh_clip` passes the part of each triangle a ray can stop on). An empty box (`min >
/// max`) adds nothing to its leaf's box.
pub(crate) fn build_bvh_over_boxes(
    tris: &[GpuMeshTri],
    boxes: &[([f32; 3], [f32; 3])],
    mut cents: Vec<[f32; 3]>,
) -> BuiltBvh {
    if tris.is_empty() {
        return BuiltBvh::empty();
    }
    // Non-finite centroids (degenerate input) are pinned to 0 so they cannot poison the bins.
    for c in &mut cents {
        *c = c.map(|v| if v.is_finite() { v } else { 0.0 });
    }
    let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
    let mut arena: Vec<BuildNode> = Vec::with_capacity(tris.len() * 2);
    arena.push(BuildNode { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0, left: 0, right: 0 });
    let mut work: Vec<(usize, usize, usize)> = vec![(0, 0, tris.len())];
    let mut scratch: Vec<u32> = Vec::with_capacity(tris.len());

    while let Some((ni, start, count)) = work.pop() {
        let slice = &mut indices[start..start + count];
        let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
        let (mut c_lo, mut c_hi) = (EMPTY_LO, EMPTY_HI);
        for &i in slice.iter() {
            let (blo, bhi) = boxes[i as usize];
            (lo, hi) = union_aabb(lo, hi, blo, bhi);
            (c_lo, c_hi) = union_aabb(c_lo, c_hi, cents[i as usize], cents[i as usize]);
        }
        arena[ni].lo = lo;
        arena[ni].hi = hi;
        arena[ni].first = start as u32;
        arena[ni].count = count as u32;
        if count <= 2 {
            continue;
        }

        // Best binned SAH split over the three axes: (cost, axis, first bin of the right side).
        let mut best: Option<(f32, usize, usize)> = None;
        for axis in 0..3 {
            let ext = c_hi[axis] - c_lo[axis];
            if ext.is_nan() || ext <= 1.0e-12 {
                continue;
            }
            let scale = SAH_BINS as f32 / ext;
            let bin_of = |c: f32| (((c - c_lo[axis]) * scale) as usize).min(SAH_BINS - 1);
            let mut bin_n = [0u32; SAH_BINS];
            let mut bin_b = [(EMPTY_LO, EMPTY_HI); SAH_BINS];
            for &i in slice.iter() {
                let b = bin_of(cents[i as usize][axis]);
                bin_n[b] += 1;
                let (blo, bhi) = boxes[i as usize];
                bin_b[b] = union_aabb(bin_b[b].0, bin_b[b].1, blo, bhi);
            }
            // Prefix (left) and suffix (right) sweeps.
            let mut left_area = [0.0f32; SAH_BINS];
            let mut left_n = [0u32; SAH_BINS];
            let (mut l_lo, mut l_hi, mut n) = (EMPTY_LO, EMPTY_HI, 0u32);
            for b in 0..SAH_BINS {
                (l_lo, l_hi) = union_aabb(l_lo, l_hi, bin_b[b].0, bin_b[b].1);
                n += bin_n[b];
                left_area[b] = half_area(l_lo, l_hi);
                left_n[b] = n;
            }
            let (mut r_lo, mut r_hi, mut rn) = (EMPTY_LO, EMPTY_HI, 0u32);
            for split in (1..SAH_BINS).rev() {
                (r_lo, r_hi) = union_aabb(r_lo, r_hi, bin_b[split].0, bin_b[split].1);
                rn += bin_n[split];
                let ln = left_n[split - 1];
                if ln == 0 || rn == 0 {
                    continue;
                }
                let cost = left_area[split - 1] * ln as f32 + half_area(r_lo, r_hi) * rn as f32;
                if best.is_none_or(|(c, _, _)| cost < c) {
                    best = Some((cost, axis, split));
                }
            }
        }

        let parent_area = half_area(lo, hi).max(1.0e-30);
        let split_at = match best {
            Some((cost, axis, split)) => {
                let sah = 1.0 + cost / parent_area;
                if count as u32 <= MAX_LEAF_TRIS && sah >= count as f32 {
                    continue; // a leaf is cheaper
                }
                let scale = SAH_BINS as f32 / (c_hi[axis] - c_lo[axis]);
                let goes_left =
                    |i: u32| (((cents[i as usize][axis] - c_lo[axis]) * scale) as usize).min(SAH_BINS - 1) < split;
                // Stable partition keeps the order deterministic.
                scratch.clear();
                scratch.extend(slice.iter().copied().filter(|&i| goes_left(i)));
                let n_left = scratch.len();
                scratch.extend(slice.iter().copied().filter(|&i| !goes_left(i)));
                slice.copy_from_slice(&scratch);
                n_left
            }
            None => {
                // All centroids coincide: any split is as good as another.
                if count as u32 <= MAX_LEAF_TRIS {
                    continue;
                }
                count / 2
            }
        };

        let left = arena.len();
        arena.push(BuildNode { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0, left: 0, right: 0 });
        let right = arena.len();
        arena.push(BuildNode { lo: EMPTY_LO, hi: EMPTY_HI, first: 0, count: 0, left: 0, right: 0 });
        arena[ni].count = 0;
        arena[ni].left = left as u32;
        arena[ni].right = right as u32;
        work.push((right, start + split_at, count - split_at));
        work.push((left, start, split_at));
    }

    // Children always come after their parent in the arena, so a reverse sweep sizes subtrees.
    let mut size = vec![1u32; arena.len()];
    for i in (0..arena.len()).rev() {
        if arena[i].count == 0 {
            size[i] = 1 + size[arena[i].left as usize] + size[arena[i].right as usize];
        }
    }

    let mut ordered_tris = Vec::with_capacity(tris.len());
    let mut order = Vec::with_capacity(tris.len());
    let mut gpu_nodes = Vec::with_capacity(arena.len());
    let mut stack: Vec<(usize, u32)> = vec![(0, BVH_SENTINEL)];
    while let Some((ai, miss_skip)) = stack.pop() {
        let n = &arena[ai];
        let my_idx = gpu_nodes.len() as u32;
        if n.count > 0 {
            let first_tri = ordered_tris.len() as u32;
            for k in 0..n.count {
                let orig = indices[(n.first + k) as usize];
                ordered_tris.push(tris[orig as usize]);
                order.push(orig);
            }
            gpu_nodes.push(GpuBvhNode {
                aabb_min: n.lo,
                leaf_info: ((n.count & 0xFF) << 24) | (first_tri & 0x00FF_FFFF),
                aabb_max: n.hi,
                miss_skip,
            });
        } else {
            gpu_nodes.push(GpuBvhNode { aabb_min: n.lo, leaf_info: 0, aabb_max: n.hi, miss_skip });
            let right_out = my_idx + 1 + size[n.left as usize];
            stack.push((n.right as usize, miss_skip));
            stack.push((n.left as usize, right_out));
        }
    }

    BuiltBvh { nodes: gpu_nodes, tris: ordered_tris, aabb_min: arena[0].lo, aabb_max: arena[0].hi, order }
}

/// A refit BVH may grow its root's surface area to this multiple of the topology's own before the
/// pose is rebuilt with the SAH instead.
pub const REFIT_MAX_AREA_GROWTH: f32 = 2.0;

/// Refit `bvh` to the same triangles re-posed. `posed` is in the order the triangles were given to
/// [`build_bvh`] (mesh order, e.g. [`crate::MeshAsset::posed_triangles`]). Sets `bvh.tris[k] =
/// posed[bvh.order[k]]`, each leaf box to the union of its triangles' boxes
/// (`GpuMeshTri::aabb`, padded as the build pads them), each inner box to the union of its two
/// children (left `i + 1`, right `nodes[i + 1].miss_skip`), sweeping `i` from the last node to the
/// first, and `aabb_min`/`aabb_max` to node 0's box. `leaf_info`, `miss_skip` and `order` are
/// unchanged. Returns `false` and changes nothing when `posed.len() != bvh.order.len()` or
/// `bvh.nodes` is empty.
pub fn refit_bvh(bvh: &mut BuiltBvh, posed: &[GpuMeshTri]) -> bool {
    if bvh.nodes.is_empty() || posed.len() != bvh.order.len() {
        return false;
    }
    if bvh.order.iter().any(|&idx| idx as usize >= posed.len()) {
        return false;
    }
    bvh.tris.clear();
    bvh.tris.reserve(bvh.order.len());
    for &orig in &bvh.order {
        bvh.tris.push(posed[orig as usize]);
    }
    for i in (0..bvh.nodes.len()).rev() {
        let count = bvh.nodes[i].leaf_info >> 24;
        if count > 0 {
            let first = (bvh.nodes[i].leaf_info & 0x00FF_FFFF) as usize;
            let (mut lo, mut hi) = (EMPTY_LO, EMPTY_HI);
            for t in &bvh.tris[first..first + count as usize] {
                let (blo, bhi) = t.aabb();
                (lo, hi) = union_aabb(lo, hi, blo, bhi);
            }
            bvh.nodes[i].aabb_min = lo;
            bvh.nodes[i].aabb_max = hi;
        } else {
            let left = i + 1;
            let right = bvh.nodes[left].miss_skip as usize;
            let (lo, hi) = union_aabb(
                bvh.nodes[left].aabb_min,
                bvh.nodes[left].aabb_max,
                bvh.nodes[right].aabb_min,
                bvh.nodes[right].aabb_max,
            );
            bvh.nodes[i].aabb_min = lo;
            bvh.nodes[i].aabb_max = hi;
        }
    }
    bvh.aabb_min = bvh.nodes[0].aabb_min;
    bvh.aabb_max = bvh.nodes[0].aabb_max;
    true
}

/// `topology` (any BVH with an `order`) refit to `posed`, or `None` when [`refit_bvh`] refuses or
/// the refit root's half area is not `<= max_area_growth * topology.root_half_area()` (`NaN`
/// counts as too large; a zero source area allows only a zero result). Clones `nodes` and `order`
/// only.
pub fn refit_bvh_from(topology: &BuiltBvh, posed: &[GpuMeshTri], max_area_growth: f32) -> Option<BuiltBvh> {
    let mut out = BuiltBvh::empty();
    refit_bvh_into(topology, posed, max_area_growth, &mut out).then_some(out)
}

/// [`refit_bvh_from`] written over `out`, reusing its allocations. Returns `false` where
/// [`refit_bvh_from`] gives `None`; `out` is then unspecified (but a valid value to overwrite).
pub(crate) fn refit_bvh_into(
    topology: &BuiltBvh,
    posed: &[GpuMeshTri],
    max_area_growth: f32,
    out: &mut BuiltBvh,
) -> bool {
    if topology.nodes.is_empty() || posed.len() != topology.order.len() {
        return false;
    }
    out.nodes.clone_from(&topology.nodes);
    out.order.clone_from(&topology.order);
    out.aabb_min = topology.aabb_min;
    out.aabb_max = topology.aabb_max;
    if !refit_bvh(out, posed) {
        return false;
    }
    let src_area = topology.root_half_area();
    let dst_area = out.root_half_area();
    let limit = if src_area == 0.0 { 0.0 } else { max_area_growth * src_area };
    dst_area.is_finite()
        && !limit.is_nan()
        && dst_area <= limit
        && out.aabb_min.iter().chain(&out.aabb_max).all(|v| v.is_finite())
}

/// `n` with its skip pointer rebased by `node_base` and its leaf triangle index by `tri_base`.
#[inline]
fn rebased_node(n: &GpuBvhNode, node_base: u32, tri_base: u32) -> GpuBvhNode {
    let count = n.leaf_info >> 24;
    let leaf_info =
        if count > 0 { (count << 24) | (((n.leaf_info & 0x00FF_FFFF) + tri_base) & 0x00FF_FFFF) } else { 0 };
    let miss_skip = if n.miss_skip == BVH_SENTINEL { BVH_SENTINEL } else { n.miss_skip + node_base };
    GpuBvhNode { aabb_min: n.aabb_min, leaf_info, aabb_max: n.aabb_max, miss_skip }
}

/// Append `bvh` onto `nodes` / `tris`, rebasing node skip pointers by `node_base` and leaf triangle
/// indices by `tri_base`.
fn append_rebased(
    nodes: &mut Vec<GpuBvhNode>,
    tris: &mut Vec<GpuMeshTri>,
    node_base: u32,
    tri_base: u32,
    bvh: &BuiltBvh,
) {
    tris.extend_from_slice(&bvh.tris);
    nodes.extend(bvh.nodes.iter().map(|n| rebased_node(n, node_base, tri_base)));
}

/// [`append_rebased`] over slices that already have `bvh`'s node and triangle counts (so several
/// BVHs can be written into one frame at once).
pub(crate) fn write_rebased(
    nodes: &mut [GpuBvhNode],
    tris: &mut [GpuMeshTri],
    node_base: u32,
    tri_base: u32,
    bvh: &BuiltBvh,
) {
    tris.copy_from_slice(&bvh.tris);
    for (dst, n) in nodes.iter_mut().zip(&bvh.nodes) {
        *dst = rebased_node(n, node_base, tri_base);
    }
}

/// Append a posed [`BuiltBvh`] into a [`MeshGpuFrame`]'s dynamic tail, returning
/// `(bvh_root_idx, node_count)` at frame-global indices (after any attached [`MeshPool`]).
pub fn append_bvh_to_frame(frame: &mut MeshGpuFrame, bvh: &BuiltBvh) -> (u32, u32) {
    let node_base = frame.node_count() as u32;
    let tri_base = frame.tri_count() as u32;
    append_rebased(&mut frame.nodes, &mut frame.tris, node_base, tri_base, bvh);
    (node_base, bvh.nodes.len() as u32)
}

/// Dead triangle threshold above which [`MeshPool`] compaction runs when `dead_tris > live_tris`.
pub const POOL_COMPACT_MIN_DEAD_TRIS: usize = 65_536;

static NEXT_POOL_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_pool_uid() -> u64 {
    NEXT_POOL_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Where one static mesh's rest BVH sits in a [`MeshPool`] (frame-global indices).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolEntry {
    pub root: u32,
    pub node_count: u32,
    pub first_tri: u32,
    pub tri_count: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

/// Identity of a [`MeshPool`]'s contents for GPU uploaders: `uid` names one pool value (clones and
/// copy-on-write copies receive a fresh `uid`), `generation` increments when existing entries move
/// (compaction), and `revision` increments on every insert or compaction. Within one
/// `(uid, generation)` the arrays only grow, so an uploader holding the first `n` elements needs
/// only `n..len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PoolKey {
    pub uid: u64,
    pub generation: u64,
    pub revision: u64,
}

/// Persistent static geometry shared by every frame one [`crate::AssetRegistry`] builds: each
/// static mesh's rest BVH, appended once at frame-global indices (`miss_skip` and leaf triangle
/// indices already offset, as [`append_bvh_to_frame`] writes them). Frames reference it through
/// [`MeshGpuFrame::pool`].
pub struct MeshPool {
    nodes: Vec<GpuBvhNode>,
    tris: Vec<GpuMeshTri>,
    entries: Vec<Option<PoolEntry>>,
    live_tris: usize,
    dead_tris: usize,
    revision: u64,
    generation: u64,
    uid: u64,
}

impl Default for MeshPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MeshPool {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            tris: self.tris.clone(),
            entries: self.entries.clone(),
            live_tris: self.live_tris,
            dead_tris: self.dead_tris,
            revision: self.revision,
            generation: self.generation,
            uid: next_pool_uid(),
        }
    }
}

impl PartialEq for MeshPool {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes && self.tris == other.tris && self.entries == other.entries
    }
}

impl std::fmt::Debug for MeshPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MeshPool {{ nodes: {}, tris: {}, entries: {}, live_tris: {}, dead_tris: {}, key: {:?} }}",
            self.nodes.len(),
            self.tris.len(),
            self.entries.iter().filter(|e| e.is_some()).count(),
            self.live_tris,
            self.dead_tris,
            self.key()
        )
    }
}

impl MeshPool {
    /// Create an empty pool with a fresh uploader `uid`.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            tris: Vec::new(),
            entries: Vec::new(),
            live_tris: 0,
            dead_tris: 0,
            revision: 0,
            generation: 0,
            uid: next_pool_uid(),
        }
    }

    /// All BVH nodes currently stored in the pool (frame-global indices `0..nodes().len()`).
    #[inline]
    pub fn nodes(&self) -> &[GpuBvhNode] {
        &self.nodes
    }

    /// All triangles currently stored in the pool (frame-global indices `0..tris().len()`).
    #[inline]
    pub fn tris(&self) -> &[GpuMeshTri] {
        &self.tris
    }

    /// Live pool entry for registry mesh index `mesh`, if present.
    #[inline]
    pub fn entry(&self, mesh: usize) -> Option<PoolEntry> {
        self.entries.get(mesh).copied().flatten()
    }

    /// Identity key tracking pool allocation, compaction generation, and append revision.
    #[inline]
    pub fn key(&self) -> PoolKey {
        PoolKey { uid: self.uid, generation: self.generation, revision: self.revision }
    }

    /// Triangles belonging to live entries.
    #[inline]
    pub fn live_tris(&self) -> usize {
        self.live_tris
    }

    /// Triangles left behind by invalidated entries awaiting compaction.
    #[inline]
    pub fn dead_tris(&self) -> usize {
        self.dead_tris
    }

    /// Append `bvh` for registry mesh `mesh` and return its [`PoolEntry`].
    ///
    /// Invalidates any previous entry for `mesh` first. Returns `None` when `bvh.nodes` is empty
    /// or appending would exceed [`MAX_FRAME_TRIS`] triangles.
    pub fn insert(&mut self, mesh: usize, bvh: &BuiltBvh) -> Option<PoolEntry> {
        if bvh.nodes.is_empty() || self.tris.len().saturating_add(bvh.tris.len()) > MAX_FRAME_TRIS {
            return None;
        }
        if self.entry(mesh).is_some() {
            self.invalidate(mesh);
        }
        let node_base = self.nodes.len() as u32;
        let tri_base = self.tris.len() as u32;
        append_rebased(&mut self.nodes, &mut self.tris, node_base, tri_base, bvh);
        let entry = PoolEntry {
            root: node_base,
            node_count: bvh.nodes.len() as u32,
            first_tri: tri_base,
            tri_count: bvh.tris.len() as u32,
            aabb_min: bvh.aabb_min,
            aabb_max: bvh.aabb_max,
        };
        if mesh >= self.entries.len() {
            self.entries.resize(mesh + 1, None);
        }
        self.entries[mesh] = Some(entry);
        self.live_tris += bvh.tris.len();
        self.revision += 1;
        Some(entry)
    }

    /// Mark registry mesh `mesh`'s entry dead without moving existing data (no revision bump).
    /// Returns `true` if a live entry was removed.
    pub fn invalidate(&mut self, mesh: usize) -> bool {
        let Some(slot) = self.entries.get_mut(mesh) else {
            return false;
        };
        let Some(entry) = slot.take() else {
            return false;
        };
        let n = entry.tri_count as usize;
        self.live_tris = self.live_tris.saturating_sub(n);
        self.dead_tris += n;
        true
    }

    /// Rebuild `nodes` and `tris` keeping only live entries for which `keep(mesh)` returns `true`,
    /// ordered by ascending old `root` (deterministic), rebasing every subtree's skip pointers and
    /// leaf triangle indices. Bumps `generation` and `revision` and returns the number of triangles
    /// freed.
    pub fn compact(&mut self, keep: impl Fn(usize) -> bool) -> usize {
        let old_tri_len = self.tris.len();
        let mut kept: Vec<(usize, PoolEntry)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(m, e)| e.filter(|_| keep(m)).map(|entry| (m, entry)))
            .collect();
        kept.sort_unstable_by_key(|(_, e)| e.root);

        let total_nodes: usize = kept.iter().map(|(_, e)| e.node_count as usize).sum();
        let total_tris: usize = kept.iter().map(|(_, e)| e.tri_count as usize).sum();
        let mut new_nodes = Vec::with_capacity(total_nodes);
        let mut new_tris = Vec::with_capacity(total_tris);
        let mut new_entries = vec![None; self.entries.len()];

        for (mesh, old) in kept {
            let new_root = new_nodes.len() as u32;
            let new_first_tri = new_tris.len() as u32;
            let t_start = old.first_tri as usize;
            let t_end = t_start + old.tri_count as usize;
            new_tris.extend_from_slice(&self.tris[t_start..t_end]);

            let n_start = old.root as usize;
            let n_end = n_start + old.node_count as usize;
            for n in &self.nodes[n_start..n_end] {
                let count = n.leaf_info >> 24;
                let leaf_info = if count > 0 {
                    let old_leaf_first = n.leaf_info & 0x00FF_FFFF;
                    let rel = old_leaf_first.saturating_sub(old.first_tri);
                    (count << 24) | ((new_first_tri + rel) & 0x00FF_FFFF)
                } else {
                    0
                };
                let miss_skip = if n.miss_skip == BVH_SENTINEL {
                    BVH_SENTINEL
                } else {
                    new_root + n.miss_skip.saturating_sub(old.root)
                };
                new_nodes.push(GpuBvhNode { aabb_min: n.aabb_min, leaf_info, aabb_max: n.aabb_max, miss_skip });
            }

            new_entries[mesh] = Some(PoolEntry {
                root: new_root,
                node_count: old.node_count,
                first_tri: new_first_tri,
                tri_count: old.tri_count,
                aabb_min: old.aabb_min,
                aabb_max: old.aabb_max,
            });
        }

        while new_entries.last().is_some_and(Option::is_none) {
            new_entries.pop();
        }
        let freed = old_tri_len.saturating_sub(new_tris.len());
        self.nodes = new_nodes;
        self.tris = new_tris;
        self.entries = new_entries;
        self.live_tris = self.tris.len();
        self.dead_tris = 0;
        self.generation += 1;
        self.revision += 1;
        freed
    }
}

/// Most portal steps [`place_bvh_instance_in_world`] walks from a mesh's pivot cell to copy it
/// into the cells its footprint overlaps (see [`instance_unfold_limits`]). A mesh reaching
/// further than about 16 cells from its pivot is still cut off beyond this.
pub const MAX_INSTANCE_COPY_STEPS: u32 = 32;

/// Portal steps and cell cap of the flood (`unfold_all`) that finds the cells a mesh instance at
/// `(x, y)` in its pivot cell, with horizontal footprint radius `horiz_r` (cells, see
/// [`footprint_radius_tilted`]), may be copied into: every cell its footprint square overlaps.
/// The placement then keeps a copy only where the mesh's posed box reaches into the cell.
///
/// On a square grid of cells around the pivot cell, the square `[x - r, x + r] x [y - r, y + r]`
/// overlaps cells at most `max(east, west) + max(north, south)` steps away, where `east =
/// floor(x + r)` and `west = floor(r + 1 - x)` (the same inclusive overlap test the placement
/// uses), likewise north and south. When that is 2 or less (every mesh whose footprint radius is
/// at most 1 cell, and larger ones placed so that they reach no further), the result is the
/// historical `(2, 16)`. Otherwise the depth is that step count (at most
/// [`MAX_INSTANCE_COPY_STEPS`]) and the cap is the number of grid cells within it
/// (`2d^2 + 2d + 1`). Portal layouts that are not grid-like can need more steps or cells than
/// this estimate; a footprint that wraps round a portal loop onto its own cell is drawn there
/// once per image, as for small meshes.
pub fn instance_unfold_limits(x: f32, y: f32, horiz_r: f32) -> (u32, usize) {
    // NaN becomes 0 (`f32::max` ignores NaN); infinity is clamped by the step limit below.
    let r = horiz_r.max(0.0);
    let reach = |p: f32| (p + r).floor().max((r + 1.0 - p).floor()).max(0.0);
    let steps = (reach(x) + reach(y)).min(MAX_INSTANCE_COPY_STEPS as f32) as u32;
    if steps <= 2 {
        return (2, 16);
    }
    let d = steps as usize;
    (steps, 2 * d * d + 2 * d + 1)
}

/// Whether the horizontal footprint of the box `local_min..local_max`, posed at `pos` with the
/// instance axes `axes` (see [`mesh_axes`]) and `scale`, overlaps the cell square `[0, 1]^2`
/// (boundary included). A separating-axis test on the cell's axes and the horizontal directions
/// of the mesh's forward and left axes: exact for an upright mesh, conservative (may report an
/// overlap that is not there, never the reverse) for a tilted one.
fn posed_box_overlaps_cell(
    pos: [f32; 2],
    axes: [[f32; 3]; 3],
    scale: f32,
    local_min: [f32; 3],
    local_max: [f32; 3],
) -> bool {
    let corners: [[f32; 2]; 8] = std::array::from_fn(|c| {
        let l = [0, 1, 2].map(|k| if c & (1 << k) == 0 { local_min[k] } else { local_max[k] });
        [0, 1].map(|j| pos[j] + scale * (l[0] * axes[0][j] + l[1] * axes[1][j] + l[2] * axes[2][j]))
    });
    let square = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let pad = AABB_PAD;
    let separated = |a: [f32; 2]| {
        let len = a[0].hypot(a[1]);
        if len < 1.0e-6 {
            return false;
        }
        let proj = |p: &[f32; 2]| (p[0] * a[0] + p[1] * a[1]) / len;
        let (bl, bh) =
            corners.iter().map(proj).fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
        let (sl, sh) =
            square.iter().map(proj).fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
        bh + pad < sl || bl - pad > sh
    };
    let fwd = [axes[0][0], axes[0][1]];
    let left = [axes[1][0], axes[1][1]];
    ![[1.0, 0.0], [0.0, 1.0], fwd, left].into_iter().any(separated)
}

/// Instantiate a posed [`BuiltBvh`] (appended to `frame` with its first triangle at frame-global
/// index `first_tri`, i.e. `frame.tri_count()` before [`append_bvh_to_frame`]) inside `world` at `(pose, z_base, scale)`, automatically
/// duplicating the instance into every neighbouring cell (across portals too) that its posed
/// box overlaps, so a flat 2-cell piece lying along a row is copied into 2 neighbours, not the
/// 8 its footprint radius reaches. The copies reach as many portal steps as the footprint needs
/// ([`instance_unfold_limits`]): 2 for meshes up to about 2 cells across, more for larger ones,
/// so a wall-sized mesh is drawn in every cell it overlaps.
#[allow(clippy::too_many_arguments)]
pub fn place_bvh_instance_in_world(
    frame: &mut MeshGpuFrame,
    world: &World,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    bvh_aabb_min: [f32; 3],
    bvh_aabb_max: [f32; 3],
    mesh_id: u16,
    pose: Pose,
    z_base: f32,
    scale: f32,
    highlighted: bool,
) {
    place_bvh_instance_in_world_tilted(
        frame,
        world,
        bvh_root,
        node_count,
        first_tri,
        bvh_aabb_min,
        bvh_aabb_max,
        mesh_id,
        pose,
        z_base,
        scale,
        MeshTilt::NONE,
        highlighted,
    );
}

/// [`place_bvh_instance_in_world`] with a pitch and roll (see [`MeshTilt`]). Every instance
/// needs the square of the footprint radius ([`footprint_radius_tilted`]) to reach its cell; the
/// pivot cell's instance (first) needs nothing more, so a mesh whose box misses its own origin
/// does not vanish, and every other copy also needs the posed box to overlap its cell. The box
/// test is exact for an upright mesh and conservative for a tilted one, so a tilted mesh is
/// still copied into every neighbour its rotated bounds reach. A copy left out could never be
/// hit there: a ray inside a cell stays inside the cell's square. With a tilt that
/// [`MeshTilt::is_none`] accepts the instances are bit-identical to the untilted function's.
#[allow(clippy::too_many_arguments)]
pub fn place_bvh_instance_in_world_tilted(
    frame: &mut MeshGpuFrame,
    world: &World,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    bvh_aabb_min: [f32; 3],
    bvh_aabb_max: [f32; 3],
    mesh_id: u16,
    pose: Pose,
    z_base: f32,
    scale: f32,
    tilt: MeshTilt,
    highlighted: bool,
) {
    let mut visited = Vec::new();
    place_bvh_instance_in_world_tilted_visited(
        frame,
        world,
        bvh_root,
        node_count,
        first_tri,
        bvh_aabb_min,
        bvh_aabb_max,
        mesh_id,
        pose,
        z_base,
        scale,
        tilt,
        highlighted,
        &mut visited,
    );
}

/// Like [`place_bvh_instance_in_world_tilted`], also recording every cell `unfold_all` visited
/// (including the pivot cell and cells whose copy was rejected) into `visited` for instance-cache
/// invalidation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_bvh_instance_in_world_tilted_visited(
    frame: &mut MeshGpuFrame,
    world: &World,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    bvh_aabb_min: [f32; 3],
    bvh_aabb_max: [f32; 3],
    mesh_id: u16,
    pose: Pose,
    z_base: f32,
    scale: f32,
    tilt: MeshTilt,
    highlighted: bool,
    visited: &mut Vec<CellId>,
) {
    visited.clear();
    if node_count == 0 || (pose.cell as usize) >= world.len() {
        return;
    }
    let scale = scale.max(0.05);
    // A tilt that counts as upright is upright everywhere below, the box test included.
    let tilt = if tilt.is_none() { MeshTilt::NONE } else { tilt };
    let floor_z = world.cell(pose.cell).floor.at(pose.x, pose.y) + z_base;

    // Emit primary cell instance + any portal-overlapping neighbor appearances.
    let horiz_r = footprint_radius_tilted(bvh_aabb_min, bvh_aabb_max, scale, tilt);

    let (steps, max_cells) = instance_unfold_limits(pose.x, pose.y, horiz_r);
    let unfolded = unfold_all(world, pose.cell, steps, max_cells, pass_sight);
    visited.reserve(unfolded.len());
    for u in &unfolded {
        visited.push(u.cell);
    }
    for (idx, u) in unfolded.iter().enumerate() {
        // Transform `pose` (in `pose.cell` == `root`) into `u.cell`'s frame using `u.to_root.inverse()`.
        let root_to_u = u.to_root.inverse();
        let center_xy = root_to_u.point([pose.x, pose.y]);
        if center_xy[0] + horiz_r < 0.0
            || center_xy[0] - horiz_r > 1.0
            || center_xy[1] + horiz_r < 0.0
            || center_xy[1] - horiz_r > 1.0
        {
            continue;
        }
        let yaw = root_to_u.yaw(pose.yaw);
        let mirrored = pose.mirror ^ root_to_u.mirror;
        let inst_z = floor_z + root_to_u.dz;
        let mut flags = 0u32;
        if mirrored {
            flags |= INST_FLAG_MIRRORED;
        }
        if highlighted {
            flags |= INST_FLAG_HIGHLIGHTED;
        }
        if idx > 0 {
            flags |= INST_FLAG_PORTAL_DUP;
        }

        let inst = make_gpu_mesh_inst_tilted(
            u.cell,
            [center_xy[0], center_xy[1], inst_z],
            yaw,
            tilt,
            scale,
            mirrored,
            bvh_root,
            node_count,
            first_tri,
            bvh_aabb_min,
            bvh_aabb_max,
            mesh_id,
            flags,
        );
        // Every copy but the pivot cell's also needs the mesh's posed box (much tighter than the
        // radius square, e.g. for a flat piece lying along a row) to reach into the cell.
        if idx > 0
            && !posed_box_overlaps_cell(
                [center_xy[0], center_xy[1]],
                mesh_axes(yaw, tilt, mirrored),
                scale,
                bvh_aabb_min,
                bvh_aabb_max,
            )
        {
            continue;
        }
        frame.instances.push(inst);
    }
}

/// Invert `inst`'s cell-to-local affine rows (`c2l_row0..2`) to local-to-cell rows
/// (`[row0, row1, row2]`, where `row_k.xyz` is linear row `k` and `row_k.w` is translation `k`
/// in `inst.cell`'s chart). Returns `None` if the linear 3x3 is singular or non-finite.
pub fn invert_c2l(inst: &GpuMeshInst) -> Option<[[f32; 4]; 3]> {
    let r0 = inst.c2l_row0;
    let r1 = inst.c2l_row1;
    let r2 = inst.c2l_row2;
    let (m00, m01, m02) = (r0[0] as f64, r0[1] as f64, r0[2] as f64);
    let (m10, m11, m12) = (r1[0] as f64, r1[1] as f64, r1[2] as f64);
    let (m20, m21, m22) = (r2[0] as f64, r2[1] as f64, r2[2] as f64);

    let c00 = m11 * m22 - m12 * m21;
    let c01 = -(m10 * m22 - m12 * m20);
    let c02 = m10 * m21 - m11 * m20;
    let det = m00 * c00 + m01 * c01 + m02 * c02;
    if !det.is_finite() || det.abs() < 1.0e-18 {
        return None;
    }
    let inv_det = 1.0 / det;

    let i00 = c00 * inv_det;
    let i01 = -(m01 * m22 - m02 * m21) * inv_det;
    let i02 = (m01 * m12 - m02 * m11) * inv_det;
    let i10 = c01 * inv_det;
    let i11 = (m00 * m22 - m02 * m20) * inv_det;
    let i12 = -(m00 * m12 - m02 * m10) * inv_det;
    let i20 = c02 * inv_det;
    let i21 = -(m00 * m21 - m01 * m20) * inv_det;
    let i22 = (m00 * m11 - m01 * m10) * inv_det;

    let (t0, t1, t2) = (r0[3] as f64, r1[3] as f64, r2[3] as f64);
    let tx = -(i00 * t0 + i01 * t1 + i02 * t2);
    let ty = -(i10 * t0 + i11 * t1 + i12 * t2);
    let tz = -(i20 * t0 + i21 * t1 + i22 * t2);

    let out = [
        [i00 as f32, i01 as f32, i02 as f32, tx as f32],
        [i10 as f32, i11 as f32, i12 as f32, ty as f32],
        [i20 as f32, i21 as f32, i22 as f32, tz as f32],
    ];
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

#[allow(clippy::too_many_arguments)]
pub fn make_gpu_mesh_inst(
    cell: CellId,
    pos: [f32; 3],
    yaw: f32,
    scale: f32,
    mirrored: bool,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    local_min: [f32; 3],
    local_max: [f32; 3],
    mesh_id: u16,
    flags: u32,
) -> GpuMeshInst {
    let inv_s = 1.0 / scale.max(1.0e-4);
    let (sy, cy) = yaw.sin_cos();
    let side = if mirrored { -1.0 } else { 1.0 };

    // Local-to-cell:
    // fwd = (cy, sy, 0), left = (-sy * side, cy * side, 0), up = (0, 0, 1)
    // p_cell = pos + scale * (x_l * fwd + y_l * left + z_l * up)
    // Cell-to-local (`c2l`):
    // x_l = dot(p_cell - pos, fwd) / scale
    // y_l = dot(p_cell - pos, left) / scale
    // z_l = (p_cell.z - pos.z) / scale
    let r0 = [cy * inv_s, sy * inv_s, 0.0];
    let r1 = [-sy * side * inv_s, cy * side * inv_s, 0.0];
    let r2 = [0.0, 0.0, inv_s];

    let t0 = -(r0[0] * pos[0] + r0[1] * pos[1] + r0[2] * pos[2]);
    let t1 = -(r1[0] * pos[0] + r1[1] * pos[1] + r1[2] * pos[2]);
    let t2 = -(r2[0] * pos[0] + r2[1] * pos[1] + r2[2] * pos[2]);

    // Compute world/cell-space AABB enclosing all 8 corners of `local_min..local_max`.
    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    for ix in 0..2 {
        let lx = if ix == 0 { local_min[0] } else { local_max[0] };
        for iy in 0..2 {
            let ly = if iy == 0 { local_min[1] } else { local_max[1] };
            for iz in 0..2 {
                let lz = if iz == 0 { local_min[2] } else { local_max[2] };
                let cx = pos[0] + scale * (lx * cy - ly * sy * side);
                let cy_p = pos[1] + scale * (lx * sy + ly * cy * side);
                let cz = pos[2] + scale * lz;
                c_min[0] = c_min[0].min(cx);
                c_min[1] = c_min[1].min(cy_p);
                c_min[2] = c_min[2].min(cz);
                c_max[0] = c_max[0].max(cx);
                c_max[1] = c_max[1].max(cy_p);
                c_max[2] = c_max[2].max(cz);
            }
        }
    }

    GpuMeshInst {
        cell_aabb_min: [c_min[0] - AABB_PAD, c_min[1] - AABB_PAD, c_min[2] - AABB_PAD],
        cell,
        cell_aabb_max: [c_max[0] + AABB_PAD, c_max[1] + AABB_PAD, c_max[2] + AABB_PAD],
        bvh_root,
        c2l_row0: [r0[0], r0[1], r0[2], t0],
        c2l_row1: [r1[0], r1[1], r1[2], t1],
        c2l_row2: [r2[0], r2[1], r2[2], t2],
        meta: [mesh_id as u32, node_count, flags, first_tri],
        extra: [0; 4],
    }
}

/// Unit axes `[forward, left, up]` of a mesh instance in its cell chart (the images of the mesh's
/// local `+x`, `+y`, `+z`): yaw about `+z`, then pitch about the left axis, then roll about the
/// forward axis (see [`MeshTilt`]). In a mirrored chart the left axis is negated before tilting.
pub fn mesh_axes(yaw: f32, tilt: MeshTilt, mirrored: bool) -> [[f32; 3]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let side = if mirrored { -1.0 } else { 1.0 };
    let left0 = [-sy * side, cy * side, 0.0];
    let (sp, cp) = tilt.pitch.sin_cos();
    let fwd = [cy * cp, sy * cp, sp];
    let up1 = [-cy * sp, -sy * sp, cp];
    let (sr, cr) = tilt.roll.sin_cos();
    let left = [left0[0] * cr - up1[0] * sr, left0[1] * cr - up1[1] * sr, -up1[2] * sr];
    let up = [up1[0] * cr + left0[0] * sr, up1[1] * cr + left0[1] * sr, up1[2] * cr];
    [fwd, left, up]
}

/// [`make_gpu_mesh_inst`] with a pitch and roll (see [`MeshTilt`]). The cell-to-local rows are
/// the instance axes of [`mesh_axes`] divided by `scale`, and the cell AABB encloses all eight
/// rotated corners of `local_min..local_max`. With [`MeshTilt::NONE`] the result is bit-identical
/// to [`make_gpu_mesh_inst`].
#[allow(clippy::too_many_arguments)]
pub fn make_gpu_mesh_inst_tilted(
    cell: CellId,
    pos: [f32; 3],
    yaw: f32,
    tilt: MeshTilt,
    scale: f32,
    mirrored: bool,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    local_min: [f32; 3],
    local_max: [f32; 3],
    mesh_id: u16,
    flags: u32,
) -> GpuMeshInst {
    if tilt.is_none() {
        return make_gpu_mesh_inst(
            cell, pos, yaw, scale, mirrored, bvh_root, node_count, first_tri, local_min, local_max, mesh_id, flags,
        );
    }
    let inv_s = 1.0 / scale.max(1.0e-4);
    let axes = mesh_axes(yaw, tilt, mirrored);
    let rows = axes.map(|a| [a[0] * inv_s, a[1] * inv_s, a[2] * inv_s]);
    let t = rows.map(|r| -(r[0] * pos[0] + r[1] * pos[1] + r[2] * pos[2]));

    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    for corner in 0..8 {
        let l = [0, 1, 2].map(|k| if corner & (1 << k) == 0 { local_min[k] } else { local_max[k] });
        for k in 0..3 {
            let c = pos[k] + scale * (l[0] * axes[0][k] + l[1] * axes[1][k] + l[2] * axes[2][k]);
            c_min[k] = c_min[k].min(c);
            c_max[k] = c_max[k].max(c);
        }
    }

    GpuMeshInst {
        cell_aabb_min: c_min.map(|v| v - AABB_PAD),
        cell,
        cell_aabb_max: c_max.map(|v| v + AABB_PAD),
        bvh_root,
        c2l_row0: [rows[0][0], rows[0][1], rows[0][2], t[0]],
        c2l_row1: [rows[1][0], rows[1][1], rows[1][2], t[1]],
        c2l_row2: [rows[2][0], rows[2][1], rows[2][2], t[2]],
        meta: [mesh_id as u32, node_count, flags, first_tri],
        extra: [0; 4],
    }
}

/// Add a first-person view-model instance to `frame`: exactly one instance in `cell` at the
/// absolute position `pos` of that cell's chart (not a height above the floor: a held model can
/// reach past the cell's walls), flagged [`INST_FLAG_VIEWMODEL`] (and [`INST_FLAG_MIRRORED`] when
/// `mirrored`). It is never duplicated across portals and never culled for overlapping the cell
/// edge. The renderer draws it only for primary rays starting in `cell` (the camera's cell), out
/// to [`VIEW_MODEL_REACH`] and in front of every wall; no shadow, reflection or GI ray sees it.
#[allow(clippy::too_many_arguments)]
pub fn place_view_model_instance(
    frame: &mut MeshGpuFrame,
    cell: CellId,
    pos: [f32; 3],
    yaw: f32,
    tilt: MeshTilt,
    mirrored: bool,
    scale: f32,
    bvh_root: u32,
    node_count: u32,
    first_tri: u32,
    bvh_aabb_min: [f32; 3],
    bvh_aabb_max: [f32; 3],
    mesh_id: u16,
) {
    if node_count == 0 {
        return;
    }
    let mut flags = INST_FLAG_VIEWMODEL;
    if mirrored {
        flags |= INST_FLAG_MIRRORED;
    }
    frame.instances.push(make_gpu_mesh_inst_tilted(
        cell,
        pos,
        yaw,
        tilt,
        scale.max(0.05),
        mirrored,
        bvh_root,
        node_count,
        first_tri,
        bvh_aabb_min,
        bvh_aabb_max,
        mesh_id,
        flags,
    ));
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuMeshHit {
    pub t: f32,
    /// Shading normal in the cell chart, facing the ray.
    pub normal: [f32; 3],
    /// sRGB-encoded base colour factor at the hit (per vertex where the triangle has vertex
    /// colours, [`GpuMeshTri::color_at`]), times the instance's tint.
    pub albedo: [f32; 3],
    pub rough: f32,
    pub emissive: f32,
    pub inst_idx: u32,
    /// Frame index of the triangle that was hit.
    pub tri_idx: u32,
    /// Barycentrics `(u, v)` of the hit (weights of vertices 1 and 2).
    pub bary: [f32; 2],
}

/// Alpha of a triangle at barycentrics `(u, v)`: base-colour alpha times the texel alpha of its
/// texture layer (`textures` = the GPU texture array, indexed by absolute layer), sampled like
/// `mesh_tri_alpha` in `march.wgsl`: wrapped UV, nearest texel.
pub fn tri_alpha<L: AsRef<[u8]>>(tri: &GpuMeshTri, textures: &[L], u: f32, v: f32) -> f32 {
    let empty: &[L] = &[];
    tri_alpha_layers(tri, textures, empty, u, v)
}

/// Like [`tri_alpha`] with both texture arrays: `textures` (`256x256` layers) and `large`
/// (`1024x1024` layers, for a `tex_layer` with [`crate::mesh_texture::MESH_TEX_LARGE_BIT`]).
pub fn tri_alpha_layers<L: AsRef<[u8]>>(tri: &GpuMeshTri, textures: &[L], large: &[L], u: f32, v: f32) -> f32 {
    tri_alpha_layers_stored(tri, textures, large, crate::mesh_texture::LARGE_MESH_TEX_SIZE, u, v)
}

/// Like [`tri_alpha_layers`] for a renderer that stores large layers at side `large_size`
/// (`manifold_render::Renderer::large_mesh_texture_size`: 256 on a baseline-limits device). A
/// reduced layer's alpha is that of the level-0 texel under each stored texel's centre (see
/// [`crate::mesh_texture::reduce_large_layer`]), so this agrees with that device's cutouts.
pub fn tri_alpha_layers_stored<L: AsRef<[u8]>>(
    tri: &GpuMeshTri,
    textures: &[L],
    large: &[L],
    large_size: u32,
    u: f32,
    v: f32,
) -> f32 {
    if crate::mesh_texture::is_large_layer(tri.tex_layer) && large_size < crate::mesh_texture::LARGE_MESH_TEX_SIZE {
        let Some(layer) =
            large.get((tri.tex_layer & !crate::mesh_texture::MESH_TEX_LARGE_BIT) as usize).map(AsRef::as_ref)
        else {
            return unpack_rgba8(tri.rgba)[3];
        };
        let uv = tri.uv_at(u, v);
        let s = large_size.max(1) as f32;
        let texel = |c: f32| {
            crate::mesh_texture::stored_texel_source(
                ((c - c.floor()) * s).floor().clamp(0.0, s - 1.0) as u32,
                large_size,
            )
        };
        let i = (texel(uv[1]) * crate::mesh_texture::LARGE_MESH_TEX_SIZE + texel(uv[0])) as usize * 4 + 3;
        return unpack_rgba8(tri.rgba)[3] * layer.get(i).map_or(1.0, |&a| a as f32 / 255.0);
    }
    let base = unpack_rgba8(tri.rgba)[3];
    let (layer, size) = if crate::mesh_texture::is_large_layer(tri.tex_layer) {
        let i = tri.tex_layer & !crate::mesh_texture::MESH_TEX_LARGE_BIT;
        (large.get(i as usize).map(AsRef::as_ref), crate::mesh_texture::LARGE_MESH_TEX_SIZE)
    } else {
        (textures.get(tri.tex_layer as usize).map(AsRef::as_ref), MESH_TEX_SIZE)
    };
    let Some(layer) = layer else {
        return base;
    };
    if layer.len() < (size * size * 4) as usize {
        return base;
    }
    let uv = tri.uv_at(u, v);
    let n = size as f32;
    let tx = ((uv[0] - uv[0].floor()) * n).floor().clamp(0.0, n - 1.0) as usize;
    let ty = ((uv[1] - uv[1].floor()) * n).floor().clamp(0.0, n - 1.0) as usize;
    base * layer[(ty * size as usize + tx) * 4 + 3] as f32 / 255.0
}

/// Cut-out mip level stamped in instance flags `flags` (`meta[2]` bits 8-11).
#[inline]
pub fn inst_cutout_level(flags: u32) -> u32 {
    (flags >> INST_CUTOUT_LEVEL_SHIFT) & INST_CUTOUT_LEVEL_MASK
}

/// Like [`tri_alpha_layers_stored`] at cut-out `level`: base alpha times the texel alpha of
/// `alpha.alpha_at(tri.tex_layer, uv, level)` (base alpha alone when that is `None`).
pub fn tri_alpha_at_level(
    tri: &GpuMeshTri,
    alpha: &crate::mesh_texture::CutoutAlpha,
    u: f32,
    v: f32,
    level: u32,
) -> f32 {
    let base = unpack_rgba8(tri.rgba)[3];
    let Some(a) = alpha.alpha_at(tri.tex_layer, tri.uv_at(u, v), level) else {
        return base;
    };
    base * (a as f32 / 255.0)
}

/// Opacity micro-map decision for `tri` at barycentrics `(u, v)` and cut-out `level`:
/// `Some(true)` = cut out (transparent), `Some(false)` = kept (opaque), `None` = unknown,
/// non-cutout, or `level > OMM_MAX_LEVEL`.
#[inline]
pub fn omm_cut_out(tri: &GpuMeshTri, u: f32, v: f32, level: u32) -> Option<bool> {
    if level > crate::opacity_micromap::OMM_MAX_LEVEL
        || ((tri.material >> 8) & 0xFF) == 0
        || (tri.material & TRI_FLAG_VERTEX_COLOR) != 0
    {
        return None;
    }
    match crate::opacity_micromap::omm_state(tri, u, v) {
        crate::opacity_micromap::OMM_OPAQUE => Some(false),
        crate::opacity_micromap::OMM_TRANSPARENT => Some(true),
        _ => None,
    }
}

#[inline]
fn has_layer_in_slices<L: AsRef<[u8]>>(tex_layer: u32, textures: &[L], large: &[L]) -> bool {
    match crate::mesh_texture::mesh_tex_class(tex_layer) {
        Some(crate::mesh_texture::MeshTexClass::Standard) => textures
            .get(crate::mesh_texture::mesh_tex_index(tex_layer) as usize)
            .is_some_and(|l| l.as_ref().len() >= (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize),
        Some(crate::mesh_texture::MeshTexClass::Large) => large
            .get(crate::mesh_texture::mesh_tex_index(tex_layer) as usize)
            .is_some_and(|l| l.as_ref().len() >= crate::mesh_texture::LARGE_MESH_TEX_BYTES),
        _ => false,
    }
}

#[inline]
fn tri_cut_out_layers<L: AsRef<[u8]>>(tri: &GpuMeshTri, textures: &[L], large: &[L], u: f32, v: f32) -> bool {
    let cutoff = tri.alpha_cutoff();
    if cutoff <= 0.0 {
        return false;
    }
    if has_layer_in_slices(tri.tex_layer, textures, large)
        && let Some(decided) = omm_cut_out(tri, u, v, 0)
    {
        return decided;
    }
    tri_alpha_layers(tri, textures, large, u, v) < cutoff
}

#[inline]
fn tri_cut_out_at_level(
    tri: &GpuMeshTri,
    alpha: &crate::mesh_texture::CutoutAlpha,
    u: f32,
    v: f32,
    level: u32,
) -> bool {
    let cutoff = tri.alpha_cutoff();
    if cutoff <= 0.0 {
        return false;
    }
    if alpha.has_layer(tri.tex_layer)
        && let Some(decided) = omm_cut_out(tri, u, v, level)
    {
        return decided;
    }
    tri_alpha_at_level(tri, alpha, u, v, level) < cutoff
}

/// CPU ray-BVH intersection inside `cell` (mathematical twin of GPU BVH traversal), without
/// textures: alpha cutouts use the base-colour alpha only (but the clipped boxes of a pooled
/// alpha-card mesh, [`crate::bvh_clip`], still leave out the parts its texture makes transparent).
/// See [`cpu_ray_mesh_in_cell_textured`].
pub fn cpu_ray_mesh_in_cell(
    frame: &MeshGpuFrame,
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
) -> Option<CpuMeshHit> {
    let empty: &[&[u8]] = &[];
    cpu_ray_mesh_in_cell_textured(frame, empty, cell, ray_o, ray_d, t_max)
}

/// CPU twin of the GPU mesh traversal, including alpha cutouts against `textures` (the mesh
/// texture array, indexed by absolute layer) and smooth-normal interpolation. View-model
/// instances ([`INST_FLAG_VIEWMODEL`]) are skipped, as every GPU ray but the camera's own
/// primary-ray test skips them; see [`cpu_ray_view_model`].
pub fn cpu_ray_mesh_in_cell_textured<L: AsRef<[u8]>>(
    frame: &MeshGpuFrame,
    textures: &[L],
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
) -> Option<CpuMeshHit> {
    let empty: &[L] = &[];
    cpu_ray_mesh_in_cell_layers(frame, textures, empty, cell, ray_o, ray_d, t_max)
}

/// Like [`cpu_ray_mesh_in_cell_textured`] with the large texture array too (`large`, indexed
/// by the bits under [`crate::mesh_texture::MESH_TEX_LARGE_BIT`]), see [`tri_alpha_layers`].
/// View-model instances are skipped, as in [`cpu_ray_mesh_in_cell_textured`].
pub fn cpu_ray_mesh_in_cell_layers<L: AsRef<[u8]>>(
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
) -> Option<CpuMeshHit> {
    cpu_ray_instances(
        frame,
        ray_o,
        ray_d,
        t_max,
        |inst| {
            inst.cell == cell
                && inst.meta[2] & INST_FLAG_VIEWMODEL == 0
                && inst_passes_filter(inst.meta[2], RayKind::Primary)
        },
        |tri, _inst, u, v| tri_cut_out_layers(tri, textures, large, u, v),
    )
}

/// Nearest mesh hit in `cell` for a ray of `kind` ([`inst_passes_filter`]). For [`RayKind::Primary`]
/// this matches [`cpu_ray_mesh_in_cell_layers`] (view models are tested separately by
/// [`cpu_ray_view_model_layers`]).
#[allow(clippy::too_many_arguments)]
pub fn cpu_ray_mesh_in_cell_kind<L: AsRef<[u8]>>(
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
    kind: RayKind,
) -> Option<CpuMeshHit> {
    cpu_ray_instances(
        frame,
        ray_o,
        ray_d,
        t_max,
        |inst| inst.cell == cell && inst.meta[2] & INST_FLAG_VIEWMODEL == 0 && inst_passes_filter(inst.meta[2], kind),
        |tri, _inst, u, v| !tri_passes_filter(tri.material, kind) || tri_cut_out_layers(tri, textures, large, u, v),
    )
}

/// CPU twin of a walk's mesh test in `cell` for ray kind `kind`, using each instance's stamped
/// cut-out level (`meta[2]` bits 8-11) against physical [`crate::mesh_texture::CutoutAlpha`]
/// planes (with level 0 everywhere matching stylised).
pub fn cpu_ray_mesh_in_cell_cutout(
    frame: &MeshGpuFrame,
    alpha: &crate::mesh_texture::CutoutAlpha,
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
    kind: RayKind,
) -> Option<CpuMeshHit> {
    cpu_ray_instances(
        frame,
        ray_o,
        ray_d,
        t_max,
        |inst| inst.cell == cell && inst.meta[2] & INST_FLAG_VIEWMODEL == 0 && inst_passes_filter(inst.meta[2], kind),
        |tri, inst, u, v| {
            !tri_passes_filter(tri.material, kind)
                || tri_cut_out_at_level(tri, alpha, u, v, inst_cutout_level(inst.meta[2]))
        },
    )
}

/// CPU twin of the G-buffer's view-model test: the nearest hit on a view-model instance of
/// `cell` (the camera's cell) within [`VIEW_MODEL_REACH`] of the eye `ray_o`, ignoring walls and
/// everything else in the world. A primary ray that gets `Some` here ends at that hit.
pub fn cpu_ray_view_model<L: AsRef<[u8]>>(
    frame: &MeshGpuFrame,
    textures: &[L],
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
) -> Option<CpuMeshHit> {
    let empty: &[L] = &[];
    cpu_ray_view_model_layers(frame, textures, empty, cell, ray_o, ray_d)
}

/// Like [`cpu_ray_view_model`] with the large texture array too (`large`, indexed by the bits
/// under [`crate::mesh_texture::MESH_TEX_LARGE_BIT`]), see [`tri_alpha_layers`].
pub fn cpu_ray_view_model_layers<L: AsRef<[u8]>>(
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
) -> Option<CpuMeshHit> {
    cpu_ray_instances(
        frame,
        ray_o,
        ray_d,
        VIEW_MODEL_REACH,
        |inst| inst.cell == cell && inst.meta[2] & INST_FLAG_VIEWMODEL != 0,
        |tri, _inst, u, v| tri_cut_out_layers(tri, textures, large, u, v),
    )
}

fn cpu_ray_instances(
    frame: &MeshGpuFrame,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
    keep: impl Fn(&GpuMeshInst) -> bool,
    cut_out: impl Fn(&GpuMeshTri, &GpuMeshInst, f32, f32) -> bool,
) -> Option<CpuMeshHit> {
    let mut best_t = t_max;
    let mut best: Option<CpuMeshHit> = None;

    for (inst_i, inst) in frame.instances.iter().enumerate() {
        if !keep(inst) || !crate::inst_tint::inst_is_solid(inst) {
            continue;
        }
        if !ray_aabb_intersects(ray_o, ray_d, inst.cell_aabb_min, inst.cell_aabb_max, best_t) {
            continue;
        }
        let row = |r: &[f32; 4], p: [f32; 3], w: f32| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3] * w;
        let lo = [
            row(&inst.c2l_row0, ray_o, 1.0),
            row(&inst.c2l_row1, ray_o, 1.0),
            row(&inst.c2l_row2, ray_o, 1.0),
        ];
        let ld = [
            row(&inst.c2l_row0, ray_d, 0.0),
            row(&inst.c2l_row1, ray_d, 0.0),
            row(&inst.c2l_row2, ray_d, 0.0),
        ];
        // Local-to-cell transform of a normal: transpose of the cell-to-local rows.
        let to_cell = |n: [f32; 3]| {
            normalize3([
                inst.c2l_row0[0] * n[0] + inst.c2l_row1[0] * n[1] + inst.c2l_row2[0] * n[2],
                inst.c2l_row0[1] * n[0] + inst.c2l_row1[1] * n[1] + inst.c2l_row2[1] * n[2],
                inst.c2l_row0[2] * n[0] + inst.c2l_row1[2] * n[1] + inst.c2l_row2[2] * n[2],
            ])
        };

        let mut node_idx = crate::bvh_ordered::ordered_bvh_entry(inst, ld);
        while node_idx != BVH_SENTINEL && (node_idx as usize) < frame.node_count() {
            let Some(node) = frame.node(node_idx) else {
                break;
            };
            if !ray_aabb_intersects(lo, ld, node.aabb_min, node.aabb_max, best_t) {
                node_idx = node.miss_skip;
                continue;
            }
            let tri_count = (node.leaf_info >> 24).min(MAX_LEAF_TRIS);
            if tri_count == 0 {
                node_idx += 1;
                continue;
            }
            let first_tri = node.leaf_info & 0x00FF_FFFF;
            for ti in 0..tri_count {
                let tri_idx = first_tri + ti;
                let Some(tri) = frame.tri(tri_idx) else {
                    continue;
                };
                let Some((t_face, u, v)) = ray_tri_hit_uv(lo, ld, tri.v0, tri.e1, tri.e2, best_t) else {
                    continue;
                };
                // A line triangle stands for its segment's capsule at the true radius (the CPU
                // twins never widen a line to the pixel, unlike the G-buffer's camera rays).
                let line_hit = match crate::line::line_segment(tri) {
                    Some(seg) => match crate::line::ray_line_hit(&seg, seg.radius, lo, ld, t_face, RAY_T_MIN, best_t) {
                        Some(hit) => Some(hit),
                        None => continue,
                    },
                    None => None,
                };
                // A line triangle has no cut-out (its cutoff is 0), so for it `cut_out` is only the
                // ray-kind filter of its material ([`tri_passes_filter`]), which still applies.
                if cut_out(tri, inst, u, v) {
                    continue;
                }
                let t_hit = line_hit.map_or(t_face, |h| h.0);
                best_t = t_hit;
                let normal = match line_hit {
                    Some((_, n_local)) => to_cell(n_local),
                    None => shading_normal_facing(tri, u, v, ray_d, to_cell),
                };
                // Per vertex where the triangle has vertex colours, as `mesh_tri_color` on the GPU.
                let rgb = tri.color_at(u, v);
                let (rough, emissive) = unpack_rough_emit(tri.rough_emit);
                best = Some(CpuMeshHit {
                    t: t_hit,
                    normal,
                    albedo: crate::inst_tint::tinted_rgb(inst, rgb),
                    rough,
                    emissive,
                    inst_idx: inst_i as u32,
                    tri_idx,
                    bary: [u, v],
                });
            }
            node_idx = node.miss_skip;
        }
    }
    best
}

/// Shading normal in the cell chart facing the ray, as the shaders compute it: a flat triangle
/// keeps its normal flipped toward the ray; a smooth one is oriented by its geometric normal.
fn shading_normal_facing(
    tri: &GpuMeshTri,
    u: f32,
    v: f32,
    ray_d: [f32; 3],
    to_cell: impl Fn([f32; 3]) -> [f32; 3],
) -> [f32; 3] {
    let neg = |n: [f32; 3]| [-n[0], -n[1], -n[2]];
    if tri.is_flat() {
        let n = to_cell(oct_decode_snorm16(tri.normals[0]));
        return if dot3(n, ray_d) > 0.0 { neg(n) } else { n };
    }
    let mut ng = to_cell(cross3(tri.e1, tri.e2));
    if dot3(ng, ray_d) > 0.0 {
        ng = neg(ng);
    }
    let ns = to_cell(tri.normal_at(u, v));
    if dot3(ns, ng) < 0.0 { neg(ns) } else { ns }
}

fn ray_aabb_intersects(o: [f32; 3], d: [f32; 3], lo: [f32; 3], hi: [f32; 3], t_max: f32) -> bool {
    let mut t0 = RAY_T_MIN;
    let mut t1 = t_max;
    for i in 0..3 {
        if d[i].abs() < 1.0e-9 {
            if o[i] < lo[i] || o[i] > hi[i] {
                return false;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut a = (lo[i] - o[i]) * inv;
            let mut b = (hi[i] - o[i]) * inv;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

const EMISSIVE_STYL_TO_NITS: f32 = 614.4;
const EMISSIVE_CELL_AREA_M2: f32 = 4.0;
const EMISSIVE_FACE_OFFSET_CELLS: f32 = 0.005;
/// Flux-weighted mean cosine between the voting emissive triangles' normals and their offsets
/// from the emitter's centroid below which a 3D emitter counts as an inward-facing shell.
const EMISSIVE_HOLLOW_MEAN_COS: f64 = -0.25;
/// `|cos|` between a double-sided emissive triangle's normal and its offset from the emitter's
/// centroid below which its plane counts as passing through the centroid (a crossed card), so it
/// does not vote in the hollow-shell test.
const EMISSIVE_CARD_MAX_COS: f32 = 0.5;
/// Share of the directions from the centroid (weighted by solid angle) that the faces voting
/// inward must block, beyond which a shell the vote calls hollow is an enclosure. One plane
/// never blocks more than half.
const EMISSIVE_ENCLOSURE_COVERAGE: f32 = 0.5;
/// Distance from the emitter's centroid to an inward-voting triangle's plane, as a share of the
/// emitter's circumscribing radius, below which the triangle blocks no direction in the coverage
/// test (seen from just beside it, a card through the centroid would fill half the sphere).
const EMISSIVE_CARD_PLANE_SHARE: f32 = 0.1;
/// Grid size of the octahedral direction table of the coverage test (`n x n` directions).
const EMISSIVE_COVERAGE_GRID: usize = 16;
/// Positions closer than this (cells, per axis) are welded when emissive triangles are joined
/// along shared edges to find free-standing cards.
const EMISSIVE_WELD_CELLS: f32 = 1.0e-5;
/// `|cos|` between two edge-sharing triangles' normals at or above which they lie in one plane
/// (one card).
const EMISSIVE_COPLANAR_COS: f32 = 0.9995;

/// Directions of the coverage test with their solid-angle weights (summing to 1), ordered by
/// falling `z`. They come from an octahedral mapping of an `n x n` grid, built with `+ - * /` and
/// `sqrt` only, so they are the same on every platform. A grid cell's solid angle is
/// proportional to `1 / |p|^3` for its point `p` on the octahedron `|x| + |y| + |z| = 1`.
fn coverage_dirs() -> &'static [([f32; 3], f32)] {
    static DIRS: std::sync::OnceLock<Vec<([f32; 3], f32)>> = std::sync::OnceLock::new();
    DIRS.get_or_init(|| {
        let n = EMISSIVE_COVERAGE_GRID;
        let mut out = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                let u = (2 * i + 1) as f32 / n as f32 - 1.0;
                let v = (2 * j + 1) as f32 / n as f32 - 1.0;
                let z = 1.0 - u.abs() - v.abs();
                let (x, y) =
                    if z >= 0.0 { (u, v) } else { ((1.0 - v.abs()) * u.signum(), (1.0 - u.abs()) * v.signum()) };
                let len = (x * x + y * y + z * z).sqrt();
                out.push(([x / len, y / len, z / len], 1.0 / (len * len * len)));
            }
        }
        let total: f32 = out.iter().map(|d| d.1).sum();
        for d in &mut out {
            d.1 /= total;
        }
        out.sort_by(|a, b| b.0[2].total_cmp(&a.0[2]));
        out
    })
}

/// Solid-angle share of the directions from the origin blocked by the triangles `tris` (vertices
/// relative to the origin), counted until it exceeds `stop` (the returned share is then above
/// `stop` but may be short of the full value). A triangle whose plane passes through the origin
/// blocks nothing.
fn blocked_share(tris: &[[[f32; 3]; 3]], stop: f32) -> f32 {
    let dirs = coverage_dirs();
    let n = dirs.len();
    let mut covered = vec![false; n];
    let mut share = 0.0f32;
    for p in tris {
        let lens = [vec3_len(p[0]), vec3_len(p[1]), vec3_len(p[2])];
        if lens.iter().any(|&l| l <= 1.0e-6) {
            continue;
        }
        let det = dot3(p[0], cross3(p[1], p[2]));
        if det.abs() <= 1.0e-6 * lens[0] * lens[1] * lens[2] {
            continue;
        }
        let s = det.signum();
        let edges = [cross3(p[0], p[1]), cross3(p[1], p[2]), cross3(p[2], p[0])];
        // Only directions within the triangle's bounding cap can hit it: limit the scan to the
        // cap's band of `z` (exact arithmetic, no trigonometry).
        let units = [0, 1, 2].map(|k| [p[k][0] / lens[k], p[k][1] / lens[k], p[k][2] / lens[k]]);
        let sum = [0, 1, 2].map(|c| units[0][c] + units[1][c] + units[2][c]);
        let (mut z_lo, mut z_hi) = (-2.0f32, 2.0f32);
        if vec3_len(sum) > 1.0e-4 {
            let a = normalize3(sum);
            let cos_cap = units.iter().map(|&u| dot3(u, a)).fold(1.0f32, f32::min).min(1.0);
            if cos_cap > 0.0 {
                let sin_cap = (1.0 - cos_cap * cos_cap).max(0.0).sqrt();
                let sin_a = (1.0 - a[2] * a[2]).max(0.0).sqrt();
                z_hi = if a[2] >= cos_cap { 2.0 } else { a[2] * cos_cap + sin_a * sin_cap + 1.0e-4 };
                z_lo = if cos_cap <= -a[2] { -2.0 } else { a[2] * cos_cap - sin_a * sin_cap - 1.0e-4 };
            }
        }
        let first = dirs.partition_point(|d| d.0[2] > z_hi);
        let last = dirs.partition_point(|d| d.0[2] >= z_lo);
        for (i, (d, w)) in dirs.iter().enumerate().take(last).skip(first) {
            if !covered[i]
                && s * dot3(*d, edges[0]) >= 0.0
                && s * dot3(*d, edges[1]) >= 0.0
                && s * dot3(*d, edges[2]) >= 0.0
            {
                covered[i] = true;
                share += w;
            }
        }
        if share > stop {
            break;
        }
    }
    share
}

/// 64-bit key of a position welded to a grid of [`EMISSIVE_WELD_CELLS`] (splitmix64 of the grid
/// coordinates: two different grid points share a key with negligible probability).
fn weld_key(p: [f32; 3]) -> u64 {
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    p.iter().fold(0x9e37_79b9_7f4a_7c15u64, |h, &c| mix(h ^ ((c / EMISSIVE_WELD_CELLS).round() as i64 as u64)))
}

/// For each triangle of `tris` (positions), whether it belongs to a free-standing card: a maximal
/// set of coplanar double-sided triangles joined along shared edges (positions welded within
/// [`EMISSIVE_WELD_CELLS`]), none of whose edges is shared with a triangle of `tris` outside the
/// set. Double-sided triangles joined along edges into a folded surface (a box lining, a dome, a
/// shade, a bulb) are not cards. Single-sided triangles are never cards.
fn free_standing_cards(tris: &[[[f32; 3]; 3]], double_sided: &[bool]) -> Vec<bool> {
    debug_assert_eq!(tris.len(), double_sided.len());
    let count = tris.len();
    // Edges keyed by their two welded end points, sorted so that triangles sharing one are
    // adjacent.
    let mut edges: Vec<(u64, u32)> = Vec::with_capacity(count * 3);
    for (t, tri) in tris.iter().enumerate() {
        let k = tri.map(weld_key);
        for e in 0..3 {
            let (a, b) = (k[e], k[(e + 1) % 3]);
            if a != b {
                let (lo, hi) = (a.min(b), a.max(b));
                edges.push((lo.rotate_left(17) ^ hi.wrapping_mul(0x2545_f491_4f6c_dd1d), t as u32));
            }
        }
    }
    edges.sort_unstable();
    let normal = |t: usize| normalize3(cross3(sub3(tris[t][1], tris[t][0]), sub3(tris[t][2], tris[t][0])));
    let normals: Vec<[f32; 3]> = (0..count).map(normal).collect();
    let coplanar = |a: usize, b: usize| dot3(normals[a], normals[b]).abs() >= EMISSIVE_COPLANAR_COS;
    let mut parent: Vec<u32> = (0..count as u32).collect();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let groups: Vec<&[(u64, u32)]> = edges.chunk_by(|a, b| a.0 == b.0).collect();
    for g in &groups {
        for (x, &(_, a)) in g.iter().enumerate() {
            for &(_, b) in &g[x + 1..] {
                let (a, b) = (a as usize, b as usize);
                if double_sided[a] && double_sided[b] && coplanar(a, b) {
                    let (ra, rb) = (find(&mut parent, a as u32), find(&mut parent, b as u32));
                    parent[ra as usize] = rb;
                }
            }
        }
    }
    // A set with an edge shared with a triangle outside it is part of a folded surface, and so is
    // one that bends (pairwise-coplanar neighbours of a finely tessellated curve chain into one set).
    let mut folded = vec![false; count];
    for t in 0..count {
        let root = find(&mut parent, t as u32) as usize;
        if dot3(normals[t], normals[root]).abs() < EMISSIVE_COPLANAR_COS {
            folded[root] = true;
        }
    }
    for g in &groups {
        for (x, &(_, a)) in g.iter().enumerate() {
            for &(_, b) in &g[x + 1..] {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    folded[ra as usize] = true;
                    folded[rb as usize] = true;
                }
            }
        }
    }
    (0..count).map(|t| double_sided[t] && !folded[find(&mut parent, t as u32) as usize]).collect()
}

fn vec3_len(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn orthonormal_frame_from_n(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u = normalize3(cross3(up, n));
    let v = normalize3(cross3(n, u));
    (u, v)
}

/// Eigenvectors of a symmetric 3x3 matrix via 12-sweep Jacobi rotation (returns 3 unit columns).
fn jacobi_3x3_axes(mut a: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    let mut v = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1.0e-14 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    [
        normalize3([v[0][0] as f32, v[1][0] as f32, v[2][0] as f32]),
        normalize3([v[0][1] as f32, v[1][1] as f32, v[2][1] as f32]),
        normalize3([v[0][2] as f32, v[1][2] as f32, v[2][2] as f32]),
    ]
}

/// Emitted radiance of one triangle in cd/m2, whether it is an explicit sampled emitter, whether
/// it emits from both sides, and whether its material carries `MESH_MAT_NO_LIGHT` (never fitted
/// into a light). A two-sided triangle is either marked itself ([`TRI_FLAG_DOUBLE_SIDED`], set
/// from the part or its material) or has a double-sided table material, so a procedural sheet
/// marked with `PartBuilder::set_double_sided` is the same light before and after a glTF round
/// trip (which turns the part flag into a `doubleSided` material).
fn tri_emission_nits(
    tri: &GpuMeshTri,
    materials: &[GpuMeshMaterial],
    tex_mean: &mut impl FnMut(u32) -> [f32; 3],
) -> ([f32; 3], bool, bool, bool) {
    let tri_double_sided = (tri.material & TRI_FLAG_DOUBLE_SIDED) != 0;
    let mat_id = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
    if mat_id != 0 && (mat_id as usize) < materials.len() {
        let m = materials[mat_id as usize];
        let explicit = (m.flags[0] & MESH_MAT_SAMPLED_EMITTER) != 0;
        let double_sided = tri_double_sided || (m.flags[0] & MESH_MAT_DOUBLE_SIDED) != 0;
        let no_light = (m.flags[0] & MESH_MAT_NO_LIGHT) != 0;
        let mut e = [
            if m.emissive[0].is_finite() { m.emissive[0].max(0.0) } else { 0.0 },
            if m.emissive[1].is_finite() { m.emissive[1].max(0.0) } else { 0.0 },
            if m.emissive[2].is_finite() { m.emissive[2].max(0.0) } else { 0.0 },
        ];
        if e[0] <= 0.0 && e[1] <= 0.0 && e[2] <= 0.0 {
            return ([0.0; 3], explicit, double_sided, no_light);
        }
        if m.layers[3] != NO_MESH_TEX {
            let tm = tex_mean(m.layers[3]);
            e = [e[0] * tm[0], e[1] * tm[1], e[2] * tm[2]];
        }
        (
            [
                e[0] * EMISSIVE_STYL_TO_NITS,
                e[1] * EMISSIVE_STYL_TO_NITS,
                e[2] * EMISSIVE_STYL_TO_NITS,
            ],
            explicit,
            double_sided,
            no_light,
        )
    } else {
        let (_, emit_s) = unpack_rough_emit(tri.rough_emit);
        if !emit_s.is_finite() || emit_s <= 0.0 {
            return ([0.0; 3], false, tri_double_sided, false);
        }
        let rgba = unpack_rgba8(tri.rgba);
        let mut lin = [srgb_to_linear(rgba[0]), srgb_to_linear(rgba[1]), srgb_to_linear(rgba[2])];
        if tri.tex_layer != NO_MESH_TEX {
            let tm = tex_mean(tri.tex_layer);
            lin = [lin[0] * tm[0], lin[1] * tm[1], lin[2] * tm[2]];
        }
        let scale = emit_s * 1.35 * EMISSIVE_STYL_TO_NITS;
        ([lin[0] * scale, lin[1] * scale, lin[2] * scale], false, tri_double_sided, false)
    }
}

/// Analyse `tris` in local mesh coordinates and fit one or two [`EmissiveMeshLocal`] area lights
/// when the mesh has emissive triangles exceeding [`EMISSIVE_MESH_THRESHOLD_NITS`] or carrying
/// [`MESH_MAT_SAMPLED_EMITTER`]. Triangles of a `MESH_MAT_NO_LIGHT` material are never fitted;
/// [`EmissiveFit::suppressed`] reports that the mesh has some.
pub(crate) fn analyze_emissive_mesh_tris(
    tris: &[GpuMeshTri],
    materials: &[GpuMeshMaterial],
    tex_mean: &mut impl FnMut(u32) -> [f32; 3],
) -> EmissiveFit {
    let mut any_emitter = false;
    let mut suppressed = false;
    let lights = fit_emissive_mesh_tris(tris, materials, tex_mean, &mut any_emitter, &mut suppressed);
    EmissiveFit { lights, any_emitter, suppressed }
}

fn fit_emissive_mesh_tris(
    tris: &[GpuMeshTri],
    materials: &[GpuMeshMaterial],
    tex_mean: &mut impl FnMut(u32) -> [f32; 3],
    any_emitter: &mut bool,
    any_suppressed: &mut bool,
) -> Vec<EmissiveMeshLocal> {
    struct EmTri {
        v: [[f32; 3]; 3],
        c: [f32; 3],
        n: [f32; 3],
        w: f64,
        double_sided: bool,
    }
    let mut tris_em: Vec<EmTri> = Vec::new();
    let mut total_flux_rgb = [0.0f64; 3];
    let mut total_weight = 0.0f64;
    let mut weighted_pos = [0.0f64; 3];
    let mut weighted_n = [0.0f64; 3];
    let mut any_double_sided = false;

    for tri in tris {
        let (emit_nits, explicit, double_sided, no_light) = tri_emission_nits(tri, materials, tex_mean);
        let lum = 0.2126 * emit_nits[0] + 0.7152 * emit_nits[1] + 0.0722 * emit_nits[2];
        if !(lum.is_finite() && (lum > EMISSIVE_MESH_THRESHOLD_NITS || (explicit && lum > 1.0e-3))) {
            continue;
        }
        // A glowing line counts as glowing (so a placement's `emits_light = false` still drops
        // its glow from bounce light), but its proxy prism is far wider than the line: it is
        // never fitted into an area light.
        *any_emitter = true;
        if no_light {
            *any_suppressed = true;
            continue;
        }
        if tri.material & crate::line::TRI_FLAG_LINE != 0 {
            continue;
        }
        let cr = cross3(tri.e1, tri.e2);
        let area_cells2 = 0.5 * vec3_len(cr);
        if !area_cells2.is_finite() || area_cells2 <= 1.0e-10 {
            continue;
        }
        let v0 = tri.v0;
        let v1 = [v0[0] + tri.e1[0], v0[1] + tri.e1[1], v0[2] + tri.e1[2]];
        let v2 = [v0[0] + tri.e2[0], v0[1] + tri.e2[1], v0[2] + tri.e2[2]];
        let c = [
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
            (v0[2] + v1[2] + v2[2]) / 3.0,
        ];

        let n0 = oct_decode_snorm16(tri.normals[0]);
        let n1 = oct_decode_snorm16(tri.normals[1]);
        let n2 = oct_decode_snorm16(tri.normals[2]);
        let nv = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
        let n_tri = if dot3(nv, nv) > 1.0e-10 { normalize3(nv) } else { normalize3(cr) };

        let area_m2 = f64::from(area_cells2) * f64::from(EMISSIVE_CELL_AREA_M2);
        let sides = if double_sided { 2.0f64 } else { 1.0f64 };
        let coeff = std::f64::consts::PI * area_m2 * sides;
        let w = f64::from(lum) * coeff;
        for ch in 0..3 {
            total_flux_rgb[ch] += f64::from(emit_nits[ch]) * coeff;
            weighted_pos[ch] += f64::from(c[ch]) * w;
            if !double_sided {
                weighted_n[ch] += f64::from(n_tri[ch]) * w;
            }
        }
        total_weight += w;
        any_double_sided |= double_sided;
        tris_em.push(EmTri { v: [v0, v1, v2], c, n: n_tri, w, double_sided });
    }

    if tris_em.is_empty() || total_weight <= 1.0e-6 {
        return Vec::new();
    }
    let peak = total_flux_rgb[0].max(total_flux_rgb[1]).max(total_flux_rgb[2]);
    if !peak.is_finite() || peak <= 1.0e-4 {
        return Vec::new();
    }
    let color = [
        (total_flux_rgb[0] / peak) as f32,
        (total_flux_rgb[1] / peak) as f32,
        (total_flux_rgb[2] / peak) as f32,
    ];
    let lumens_unit_scale = peak as f32;
    let centroid = [
        (weighted_pos[0] / total_weight) as f32,
        (weighted_pos[1] / total_weight) as f32,
        (weighted_pos[2] / total_weight) as f32,
    ];
    let n_mag = (weighted_n[0] * weighted_n[0] + weighted_n[1] * weighted_n[1] + weighted_n[2] * weighted_n[2]).sqrt();
    let coherence = if any_double_sided { 0.0 } else { n_mag / total_weight };

    // Helper: decide Disc vs Rect from in-plane extents and max vertex radius.
    let classify_planar = |hu: f32, hv: f32, max_r: f32| -> (EmissiveLightShape, [f32; 2]) {
        let major = hu.max(hv);
        let minor = hu.min(hv);
        if major > 1.0e-4 && minor >= 0.85 * major && max_r <= 1.15 * major {
            let r = 0.5 * (hu + hv);
            (EmissiveLightShape::Disc, [r, r])
        } else {
            (EmissiveLightShape::Rect, [hu.max(0.005), hv.max(0.005)])
        }
    };

    // Exact degree-2 edge-midpoint quadrature: triangulation-invariant continuous surface moments.
    let tri_midpoints = |v: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        [
            [0.5 * (v[0][0] + v[1][0]), 0.5 * (v[0][1] + v[1][1]), 0.5 * (v[0][2] + v[1][2])],
            [0.5 * (v[1][0] + v[2][0]), 0.5 * (v[1][1] + v[2][1]), 0.5 * (v[1][2] + v[2][2])],
            [0.5 * (v[2][0] + v[0][0]), 0.5 * (v[2][1] + v[0][1]), 0.5 * (v[2][2] + v[0][2])],
        ]
    };

    if coherence >= 0.70 {
        let n = normalize3([weighted_n[0] as f32, weighted_n[1] as f32, weighted_n[2] as f32]);
        let (t0, b0) = orthonormal_frame_from_n(n);
        let (mut cxx, mut cxy, mut cyy) = (0.0f64, 0.0f64, 0.0f64);
        for t in &tris_em {
            let wm = t.w / 3.0;
            for m in tri_midpoints(t.v) {
                let d = sub3(m, centroid);
                let x = f64::from(dot3(d, t0));
                let y = f64::from(dot3(d, b0));
                cxx += wm * x * x;
                cxy += wm * x * y;
                cyy += wm * y * y;
            }
        }
        let theta = if cxy.abs() <= 1.0e-12 * (cxx + cyy).max(1.0e-12)
            && (cxx - cyy).abs() <= 1.0e-12 * (cxx + cyy).max(1.0e-12)
        {
            0.0
        } else {
            0.5 * (2.0 * cxy).atan2(cxx - cyy)
        };
        let (st, ct) = (theta.sin() as f32, theta.cos() as f32);
        let u = normalize3([t0[0] * ct + b0[0] * st, t0[1] * ct + b0[1] * st, t0[2] * ct + b0[2] * st]);
        let v = normalize3(cross3(n, u));
        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_n, mut max_n) = (f32::INFINITY, f32::NEG_INFINITY);
        for t in &tris_em {
            for p in t.v {
                let d = sub3(p, centroid);
                let pu = dot3(d, u);
                let pv = dot3(d, v);
                let pn = dot3(d, n);
                min_u = min_u.min(pu);
                max_u = max_u.max(pu);
                min_v = min_v.min(pv);
                max_v = max_v.max(pv);
                min_n = min_n.min(pn);
                max_n = max_n.max(pn);
            }
        }
        let hu = 0.5 * (max_u - min_u);
        let hv = 0.5 * (max_v - min_v);
        let hn = 0.5 * (max_n - min_n);
        if hn <= 0.35 * hu.max(hv).max(0.05) {
            let mid_u = 0.5 * (min_u + max_u);
            let mid_v = 0.5 * (min_v + max_v);
            let mut max_r = 0.0f32;
            for t in &tris_em {
                for p in t.v {
                    let d = sub3(p, centroid);
                    let du = dot3(d, u) - mid_u;
                    let dv = dot3(d, v) - mid_v;
                    max_r = max_r.max((du * du + dv * dv).sqrt());
                }
            }
            let (shape, half_size) = classify_planar(hu, hv, max_r);
            let center = [
                centroid[0] + u[0] * mid_u + v[0] * mid_v + n[0] * max_n,
                centroid[1] + u[1] * mid_u + v[1] * mid_v + n[1] * max_n,
                centroid[2] + u[2] * mid_u + v[2] * mid_v + n[2] * max_n,
            ];
            return vec![EmissiveMeshLocal {
                center,
                normal: n,
                axis_u: u,
                axis_v: v,
                half_size,
                face_offset_cells: EMISSIVE_FACE_OFFSET_CELLS,
                color,
                lumens_unit_scale,
                shape,
                two_sided: false,
            }];
        }
    }

    // Two-sided planar slab/sheet or 3D omnidirectional volume: fit 3D principal axes.
    let mut cov = [[0.0f64; 3]; 3];
    for t in &tris_em {
        let wm = t.w / 3.0;
        for m in tri_midpoints(t.v) {
            let d = sub3(m, centroid);
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += wm * f64::from(d[r]) * f64::from(d[c]);
                }
            }
        }
    }
    let axes = jacobi_3x3_axes(cov);
    let mut bounds = [(f32::INFINITY, f32::NEG_INFINITY); 3];
    for t in &tris_em {
        for p in t.v {
            let d = sub3(p, centroid);
            for k in 0..3 {
                let proj = dot3(d, axes[k]);
                bounds[k].0 = bounds[k].0.min(proj);
                bounds[k].1 = bounds[k].1.max(proj);
            }
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| {
        let ea = bounds[a].1 - bounds[a].0;
        let eb = bounds[b].1 - bounds[b].0;
        eb.total_cmp(&ea)
    });
    let u = axes[order[0]];
    let v = axes[order[1]];
    let mut n = axes[order[2]];
    if dot3(cross3(u, v), n) < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    let (min_u, max_u) = bounds[order[0]];
    let (min_v, max_v) = bounds[order[1]];
    let (mut min_n, mut max_n) = (f32::INFINITY, f32::NEG_INFINITY);
    for t in &tris_em {
        for p in t.v {
            let pn = dot3(sub3(p, centroid), n);
            min_n = min_n.min(pn);
            max_n = max_n.max(pn);
        }
    }
    let hu = 0.5 * (max_u - min_u);
    let hv = 0.5 * (max_v - min_v);
    let hn = 0.5 * (max_n - min_n);

    if hn <= 0.25 * hu.max(0.05) && hv >= 0.005 {
        let mid_u = 0.5 * (min_u + max_u);
        let mid_v = 0.5 * (min_v + max_v);
        let mut max_r = 0.0f32;
        for t in &tris_em {
            for p in t.v {
                let d = sub3(p, centroid);
                let du = dot3(d, u) - mid_u;
                let dv = dot3(d, v) - mid_v;
                max_r = max_r.max((du * du + dv * dv).sqrt());
            }
        }
        let (shape, half_size) = classify_planar(hu, hv, max_r);
        let pos_face = [
            centroid[0] + u[0] * mid_u + v[0] * mid_v + n[0] * max_n,
            centroid[1] + u[1] * mid_u + v[1] * mid_v + n[1] * max_n,
            centroid[2] + u[2] * mid_u + v[2] * mid_v + n[2] * max_n,
        ];
        let neg_face = [
            centroid[0] + u[0] * mid_u + v[0] * mid_v + n[0] * min_n,
            centroid[1] + u[1] * mid_u + v[1] * mid_v + n[1] * min_n,
            centroid[2] + u[2] * mid_u + v[2] * mid_v + n[2] * min_n,
        ];
        // Emit two opposing one-sided face emitters (half flux each) so both sides radiate from
        // their outer surface with zero self-shadowing and zero self-illumination.
        return vec![
            EmissiveMeshLocal {
                center: pos_face,
                normal: n,
                axis_u: u,
                axis_v: v,
                half_size,
                face_offset_cells: EMISSIVE_FACE_OFFSET_CELLS,
                color,
                lumens_unit_scale: lumens_unit_scale * 0.5,
                shape,
                two_sided: false,
            },
            EmissiveMeshLocal {
                center: neg_face,
                normal: [-n[0], -n[1], -n[2]],
                axis_u: u,
                axis_v: [-v[0], -v[1], -v[2]],
                half_size,
                face_offset_cells: EMISSIVE_FACE_OFFSET_CELLS,
                color,
                lumens_unit_scale: lumens_unit_scale * 0.5,
                shape,
                two_sided: false,
            },
        ];
    }

    // 3D emissive volume: a circumscribing sphere light only models an outward-radiating emitter
    // (orb, bulb, lantern). Inward-facing hollow enclosures (normals pointing toward the centroid,
    // such as glowing cavities or furnace shells) cannot be represented by an outward sphere at
    // their centre; leave them un-extracted so bounce and reflection hits keep their true geometry.
    //
    // 1. The vote. Every emitting triangle votes the cosine between its authored normal and its
    //    offset from the centroid, weighted by flux, and the emitter is hollow when voters exist
    //    and the mean is below `EMISSIVE_HOLLOW_MEAN_COS`. Two kinds of double-sided triangle
    //    abstain, because their authored normal does not show: one whose plane passes near the
    //    centroid (`EMISSIVE_CARD_MAX_COS`: a crossed card through the fire's middle), and one of a
    //    free-standing card ([`free_standing_cards`]: flame cards in a ring or an A-frame, a
    //    double-sided ember quad). Double-sided triangles joined along edges into a folded surface
    //    (a box lining, a dome, a lamp shade, a bulb, cards welded edge to edge) vote by their
    //    winding, which on a closed surface is the author's intent: outward for an object seen from
    //    outside, inward for a lining seen from inside.
    // 2. An enclosure surrounds its centroid. A verdict of hollow stands only when the triangles
    //    that voted inward block more than `EMISSIVE_ENCLOSURE_COVERAGE` of the directions from the
    //    centroid ([`blocked_share`]). One plane never blocks more than half, so a flat ember quad
    //    under crossed cards does not hide the fire, while a lining with a door still encloses.
    // A closed double-sided shell of mixed winding votes near 0 and is fitted, lighting its cavity
    // twice; AGENTS.md tells the author how to fix such a model.
    let mut vote_cos: Vec<Option<f32>> = vec![None; tris_em.len()];
    let mut fixed_g = 0.0f64;
    let (mut cand_lo, mut any_cand) = (0.0f64, false);
    for (i, t) in tris_em.iter().enumerate() {
        let d = sub3(t.c, centroid);
        let d_len = vec3_len(d);
        if d_len <= 1.0e-5 {
            continue;
        }
        let cos = dot3(t.n, d) / d_len;
        if t.double_sided && cos.abs() < EMISSIVE_CARD_MAX_COS {
            continue;
        }
        vote_cos[i] = Some(cos);
        let g = t.w * (f64::from(cos) - EMISSIVE_HOLLOW_MEAN_COS);
        if t.double_sided {
            any_cand = true;
            cand_lo += g.min(0.0);
        } else {
            fixed_g += g;
        }
    }
    // Free-standing cards matter only when the emitter can come out hollow: when there are
    // double-sided voters and dropping some of them could give a mean below the line. Otherwise
    // the analysis is skipped and the vote is the same as with all of them voting.
    let never_hollow = fixed_g + cand_lo >= 0.0;
    let cards = if any_cand && !never_hollow {
        let pos: Vec<[[f32; 3]; 3]> = tris_em.iter().map(|t| t.v).collect();
        let ds: Vec<bool> = tris_em.iter().map(|t| t.double_sided).collect();
        free_standing_cards(&pos, &ds)
    } else {
        Vec::new()
    };
    let mut outward_sum = 0.0f64;
    let mut outward_weight = 0.0f64;
    for (i, t) in tris_em.iter().enumerate() {
        if cards.get(i).copied().unwrap_or(false) {
            vote_cos[i] = None;
        }
        if let Some(cos) = vote_cos[i] {
            outward_sum += t.w * f64::from(cos);
            outward_weight += t.w;
        }
    }

    let mut r_sphere = 0.0f32;
    for t in &tris_em {
        for p in t.v {
            r_sphere = r_sphere.max(vec3_len(sub3(p, centroid)));
        }
    }
    let r = r_sphere.max(0.01);

    if outward_weight > 0.0 && outward_sum < EMISSIVE_HOLLOW_MEAN_COS * outward_weight {
        let inward: Vec<[[f32; 3]; 3]> = tris_em
            .iter()
            .zip(&vote_cos)
            .filter(|(_, c)| c.is_some_and(|c| c < 0.0))
            .map(|(t, _)| [sub3(t.v[0], centroid), sub3(t.v[1], centroid), sub3(t.v[2], centroid)])
            .filter(|p| {
                let pn = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
                let pn_len = vec3_len(pn);
                pn_len > 1.0e-12 && dot3(pn, p[0]).abs() >= EMISSIVE_CARD_PLANE_SHARE * r * pn_len
            })
            .collect();
        if blocked_share(&inward, EMISSIVE_ENCLOSURE_COVERAGE) > EMISSIVE_ENCLOSURE_COVERAGE {
            return Vec::new();
        }
    }

    vec![EmissiveMeshLocal {
        center: centroid,
        normal: [0.0, 0.0, -1.0],
        axis_u: [1.0, 0.0, 0.0],
        axis_v: [0.0, 1.0, 0.0],
        half_size: [r, 0.0],
        face_offset_cells: 0.0,
        color,
        lumens_unit_scale,
        shape: EmissiveLightShape::Sphere,
        two_sided: false,
    }]
}

/// Result of [`analyze_emissive_mesh_tris`] for one mesh.
#[derive(Clone, Debug, Default)]
pub(crate) struct EmissiveFit {
    /// The fitted area lights (none, one, or the two faces of a two-sided panel).
    pub lights: Vec<EmissiveMeshLocal>,
    /// The mesh has triangles bright enough to be fitted (whether or not a light came of them).
    pub any_emitter: bool,
    /// Some of those triangles belong to a `MESH_MAT_NO_LIGHT` material and were left out.
    pub suppressed: bool,
}

impl EmissiveFit {
    /// Instances of the mesh carry [`INST_FLAG_SAMPLED_EMITTER`], which drops their emission on
    /// diffuse bounce, rough-reflection and probe hits: when lights were fitted (they carry the
    /// light instead), when a material opted out, or when the placement opted out
    /// (`emits_light` false) and the mesh glows at all.
    pub fn flags_instances(&self, emits_light: bool) -> bool {
        !self.lights.is_empty() || self.suppressed || (!emits_light && self.any_emitter)
    }
}

/// Transform a local-space [`EmissiveMeshLocal`] emitter into a placement cell's chart.
pub(crate) fn transform_emissive_local(
    local: &EmissiveMeshLocal,
    cell: CellId,
    origin: [f32; 3],
    axes: [[f32; 3]; 3],
    scale: f32,
) -> EmissiveMeshLight {
    let xform_dir = |v: [f32; 3]| -> [f32; 3] {
        normalize3([
            v[0] * axes[0][0] + v[1] * axes[1][0] + v[2] * axes[2][0],
            v[0] * axes[0][1] + v[1] * axes[1][1] + v[2] * axes[2][1],
            v[0] * axes[0][2] + v[1] * axes[1][2] + v[2] * axes[2][2],
        ])
    };
    let normal = xform_dir(local.normal);
    let axis_u = xform_dir(local.axis_u);
    let axis_v = xform_dir(local.axis_v);
    let pos = [
        origin[0]
            + scale * (local.center[0] * axes[0][0] + local.center[1] * axes[1][0] + local.center[2] * axes[2][0])
            + normal[0] * local.face_offset_cells,
        origin[1]
            + scale * (local.center[0] * axes[0][1] + local.center[1] * axes[1][1] + local.center[2] * axes[2][1])
            + normal[1] * local.face_offset_cells,
        origin[2]
            + scale * (local.center[0] * axes[0][2] + local.center[1] * axes[1][2] + local.center[2] * axes[2][2])
            + normal[2] * local.face_offset_cells,
    ];
    EmissiveMeshLight {
        cell,
        pos,
        normal,
        axis_u,
        axis_v,
        half_size: [local.half_size[0] * scale, local.half_size[1] * scale],
        color: local.color,
        lumens: local.lumens_unit_scale * scale * scale,
        shape: local.shape,
        two_sided: local.two_sided,
    }
}

/// Extract fitted area lights for a hand-built [`MeshGpuFrame`] and stamp
/// [`INST_FLAG_SAMPLED_EMITTER`] on matching instances. Frames built by
/// [`crate::AssetRegistry::build_gpu_frame_with_clips`] populate `emissive_lights` automatically.
/// A hand-built frame has no placements, so `MeshPlacement::emits_light` does not exist here:
/// the per-material switch (`MeshMaterial::emits_light`) is honoured, and an instance that
/// should give no light can be flagged `INST_FLAG_NO_SECONDARY` (skipped below).
pub fn extract_emissive_lights_for_frame(frame: &mut MeshGpuFrame, materials: &[GpuMeshMaterial]) {
    // As the frame builder: only a placement seen by camera and secondary rays is a sampled light.
    const EMITTER_SKIP_FLAGS: u32 =
        INST_FLAG_VIEWMODEL | INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY | INST_FLAG_NO_PRIMARY;
    frame.emissive_lights.clear();
    let total_tris = frame.tri_count();
    let mut no_tex = |_: u32| [1.0f32; 3];
    // Map (bvh_root, first_tri) -> local emitters so portal duplicates share analysis.
    let mut by_bvh: std::collections::HashMap<(u32, u32), EmissiveFit> = std::collections::HashMap::new();
    for inst in &frame.instances {
        let flags = inst.meta[2];
        if (flags & EMITTER_SKIP_FLAGS) != 0 {
            continue;
        }
        let bvh_root = inst.bvh_root;
        let node_count = inst.meta[1];
        let first_tri = inst.meta[3];
        by_bvh.entry((bvh_root, first_tri)).or_insert_with(|| {
            let mut tri_buf: Vec<GpuMeshTri> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for n_off in 0..node_count {
                let Some(node) = frame.node(bvh_root.saturating_add(n_off)) else {
                    break;
                };
                let tri_count = node.leaf_info >> 24;
                let leaf_first = node.leaf_info & 0x00FF_FFFF;
                if tri_count > 0 {
                    for k in 0..tri_count {
                        let tid = leaf_first.saturating_add(k);
                        if (tid as usize) < total_tris
                            && seen.insert(tid)
                            && let Some(t) = frame.tri(tid)
                        {
                            tri_buf.push(*t);
                        }
                    }
                }
            }
            analyze_emissive_mesh_tris(&tri_buf, materials, &mut no_tex)
        });
    }
    for inst in &mut frame.instances {
        inst.meta[2] &= !INST_FLAG_SAMPLED_EMITTER;
        let flags = inst.meta[2];
        if (flags & EMITTER_SKIP_FLAGS) != 0 {
            continue;
        }
        let Some(fit) = by_bvh.get(&(inst.bvh_root, inst.meta[3])) else {
            continue;
        };
        if !fit.flags_instances(true) {
            continue;
        }
        let locals = &fit.lights;
        inst.meta[2] |= INST_FLAG_SAMPLED_EMITTER;
        if (flags & INST_FLAG_PORTAL_DUP) != 0 {
            continue;
        }
        let Some(l2c) = invert_c2l(inst) else {
            continue;
        };
        let col0 = [l2c[0][0], l2c[1][0], l2c[2][0]];
        let col1 = [l2c[0][1], l2c[1][1], l2c[2][1]];
        let col2 = [l2c[0][2], l2c[1][2], l2c[2][2]];
        let scale = vec3_len(col0).max(1.0e-4);
        let axes = [normalize3(col0), normalize3(col1), normalize3(col2)];
        let origin = [l2c[0][3], l2c[1][3], l2c[2][3]];
        for loc in locals {
            frame.emissive_lights.push(transform_emissive_local(loc, inst.cell, origin, axes, scale));
        }
    }
}

#[cfg(test)]
fn ray_tri_moller_trumbore(
    o: [f32; 3],
    d: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    t_max: f32,
) -> Option<f32> {
    ray_tri_hit_uv(o, d, v0, e1, e2, t_max).map(|h| h.0)
}

/// Small barycentric tolerance so shared quad diagonals stay watertight across CPU and GPU
/// (matches `TRI_EDGE_EPS` in `march.wgsl`).
const TRI_EDGE_EPS: f32 = 1.0e-5;

/// Möller-Trumbore hit: `(t, u, v)` with `u`, `v` the weights of vertices 1 and 2.
fn ray_tri_hit_uv(
    o: [f32; 3],
    d: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let pvec = cross3(d, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1.0e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if u < -TRI_EDGE_EPS || u > 1.0 + TRI_EDGE_EPS {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(d, qvec) * inv_det;
    if v < -TRI_EDGE_EPS || u + v > 1.0 + TRI_EDGE_EPS {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= RAY_T_MIN && t < t_max {
        let cu = u.clamp(0.0, 1.0);
        let cv = v.clamp(0.0, 1.0 - cu);
        Some((t, cu, cv))
    } else {
        None
    }
}

/// Radius around the instance origin that contains the mesh footprint at every yaw: the
/// distance to the farthest corner of the local X/Y bounds (not the largest single coordinate,
/// which misses corners of a rotated mesh).
pub fn footprint_radius(local_min: [f32; 3], local_max: [f32; 3], scale: f32) -> f32 {
    let x = local_min[0].abs().max(local_max[0].abs());
    let y = local_min[1].abs().max(local_max[1].abs());
    x.hypot(y) * scale
}

/// Like [`footprint_radius`] for a tilted instance: the largest horizontal distance from the
/// instance origin of any corner of `local_min..local_max` after pitch and roll, in either
/// chirality (portal images may be mirrored). Yaw does not change it, so it holds for every
/// image of the instance. Equal to [`footprint_radius`] for [`MeshTilt::NONE`].
pub fn footprint_radius_tilted(local_min: [f32; 3], local_max: [f32; 3], scale: f32, tilt: MeshTilt) -> f32 {
    if tilt.is_none() {
        return footprint_radius(local_min, local_max, scale);
    }
    let mut r2 = 0.0f32;
    for mirrored in [false, true] {
        let a = mesh_axes(0.0, tilt, mirrored);
        for corner in 0..8 {
            let l = [0, 1, 2].map(|k| if corner & (1 << k) == 0 { local_min[k] } else { local_max[k] });
            let x = l[0] * a[0][0] + l[1] * a[1][0] + l[2] * a[2][0];
            let y = l[0] * a[0][1] + l[1] * a[1][1] + l[2] * a[2][1];
            r2 = r2.max(x * x + y * y);
        }
    }
    r2.sqrt() * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> GpuMeshTri {
        GpuMeshTri {
            v0,
            tex_layer: NO_MESH_TEX,
            e1: sub3(v1, v0),
            rgba: 0xFFFF_FFFF,
            e2: sub3(v2, v0),
            ..GpuMeshTri::zeroed()
        }
    }

    fn lcg(s: &mut u32) -> f32 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*s >> 8) as f32 / 16_777_216.0
    }

    fn random_tris(n: usize, seed: u32) -> Vec<GpuMeshTri> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                let c = [lcg(&mut s) * 2.0 - 1.0, lcg(&mut s) * 2.0 - 1.0, lcg(&mut s)];
                let p = |s: &mut u32| {
                    [
                        c[0] + (lcg(s) - 0.5) * 0.2,
                        c[1] + (lcg(s) - 0.5) * 0.2,
                        c[2] + (lcg(s) - 0.5) * 0.2,
                    ]
                };
                let (a, b, d) = (p(&mut s), p(&mut s), p(&mut s));
                tri(a, b, d)
            })
            .collect()
    }

    /// Every node visited exactly once when every box is "hit", and every triangle referenced
    /// by exactly one leaf.
    fn check_structure(b: &BuiltBvh, n_tris: usize) {
        let mut visited = vec![false; b.nodes.len()];
        let mut seen_tris = vec![false; b.tris.len()];
        let mut idx = 0u32;
        while idx != BVH_SENTINEL {
            assert!(!visited[idx as usize], "node {idx} visited twice");
            visited[idx as usize] = true;
            let node = &b.nodes[idx as usize];
            let count = node.leaf_info >> 24;
            if count == 0 {
                idx += 1;
            } else {
                let first = node.leaf_info & 0x00FF_FFFF;
                for k in first..first + count {
                    assert!(!seen_tris[k as usize]);
                    seen_tris[k as usize] = true;
                }
                idx = node.miss_skip;
            }
        }
        assert!(visited.iter().all(|&v| v), "unreachable nodes");
        assert!(seen_tris.iter().all(|&v| v));
        assert_eq!(b.tris.len(), n_tris);
    }

    #[test]
    fn empty_single_and_degenerate_inputs() {
        let e = build_bvh(&[]);
        assert!(e.nodes.is_empty() && e.tris.is_empty());
        let one = build_bvh(&[tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])]);
        assert_eq!(one.nodes.len(), 1);
        assert_eq!(one.nodes[0].miss_skip, BVH_SENTINEL);
        check_structure(&one, 1);
        // 100 identical zero-area triangles: all centroids coincide.
        let same: Vec<_> = (0..100).map(|_| tri([0.5; 3], [0.5; 3], [0.5; 3])).collect();
        check_structure(&build_bvh(&same), 100);
        // NaN vertices must not break the build.
        let mut with_nan = random_tris(50, 3);
        with_nan.push(tri([f32::NAN; 3], [0.0; 3], [1.0; 3]));
        check_structure(&build_bvh(&with_nan), 51);
    }

    #[test]
    fn sah_bvh_is_deterministic_well_formed_and_finds_the_nearest_hit() {
        let tris = random_tris(3000, 42);
        let a = build_bvh(&tris);
        let b = build_bvh(&tris);
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.tris, b.tris);
        check_structure(&a, tris.len());

        let mut frame = MeshGpuFrame::new();
        let (root, count) = append_bvh_to_frame(&mut frame, &a);
        frame
            .instances
            .push(make_gpu_mesh_inst(0, [0.0; 3], 0.0, 1.0, false, root, count, 0, a.aabb_min, a.aabb_max, 0, 0));
        let mut s = 7u32;
        for _ in 0..300 {
            let o = [lcg(&mut s) * 3.0 - 1.5, lcg(&mut s) * 3.0 - 1.5, 2.0];
            let d = normalize3([lcg(&mut s) - 0.5, lcg(&mut s) - 0.5, -1.0]);
            let brute = tris
                .iter()
                .filter_map(|t| ray_tri_moller_trumbore(o, d, t.v0, t.e1, t.e2, 1.0e9))
                .fold(None, |m: Option<f32>, t| Some(m.map_or(t, |m| m.min(t))));
            let hit = cpu_ray_mesh_in_cell(&frame, 0, o, d, 1.0e9).map(|h| h.t);
            match (brute, hit) {
                (None, None) => {}
                (Some(x), Some(y)) => assert!((x - y).abs() < 1e-5, "{x} vs {y}"),
                other => panic!("BVH and brute force disagree: {other:?}"),
            }
        }
    }

    #[test]
    fn cpu_twin_skips_cut_out_texels_and_interpolates_smooth_normals() {
        // Unit quad in the XY plane at z = 0, UV = (x, y); texture layer 0 is transparent for
        // u < 0.5. Alpha cutoff 0.5.
        let mut a = tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]);
        let mut b = tri([0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        for (t, uvs) in [
            (&mut a, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
            (&mut b, [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        ] {
            t.tex_layer = 0;
            t.material = crate::math::pack_tri_material(0.0, 0.5);
            t.uv01 = [uvs[0][0], uvs[0][1], uvs[1][0], uvs[1][1]];
            t.uv2 = [uvs[2][0], uvs[2][1], 0.0, 0.0];
            let up = crate::math::oct_encode_snorm16([0.0, 0.0, 1.0]);
            t.normals = [up; 3];
        }
        let mut layer = vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize];
        for y in 0..MESH_TEX_SIZE as usize {
            for x in 0..(MESH_TEX_SIZE / 2) as usize {
                layer[(y * MESH_TEX_SIZE as usize + x) * 4 + 3] = 0;
            }
        }
        let bvh = build_bvh(&[a, b]);
        let mut frame = MeshGpuFrame::new();
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        frame.instances.push(make_gpu_mesh_inst(
            0,
            [0.0; 3],
            0.0,
            1.0,
            false,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            0,
            0,
        ));
        let textures = vec![layer];
        let down = [0.0, 0.0, -1.0];
        let hit = |x: f32| cpu_ray_mesh_in_cell_textured(&frame, &textures, 0, [x, 0.4, 1.0], down, 10.0);
        assert!(hit(0.25).is_none(), "transparent texel was hit");
        assert!(hit(0.75).is_some(), "opaque texel was missed");
        // Without textures only the base alpha (opaque) counts.
        assert!(cpu_ray_mesh_in_cell(&frame, 0, [0.25, 0.4, 1.0], down, 10.0).is_some());

        // Smooth normals: tilted vertex normals interpolate; flat ones do not.
        let mut s = tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        s.normals = [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.6, 0.8]].map(crate::math::oct_encode_snorm16);
        let n = s.normal_at(0.5, 0.0);
        assert!((n[0] - 0.316).abs() < 0.01 && n[2] > 0.9, "{n:?}");
        assert!(!s.is_flat());
    }

    /// `place_bvh_instance_in_world` as it was before tilt existed (and before large footprints
    /// reached further than 2 portal steps), plus the posed-box test that every copy but the
    /// pivot cell's now passes, kept to prove the untilted path still produces exactly the same
    /// instances wherever 2 steps hold the footprint.
    #[allow(clippy::too_many_arguments)]
    fn legacy_place(
        frame: &mut MeshGpuFrame,
        world: &World,
        bvh_root: u32,
        node_count: u32,
        first_tri: u32,
        lo: [f32; 3],
        hi: [f32; 3],
        mesh_id: u16,
        pose: Pose,
        z_base: f32,
        scale: f32,
        highlighted: bool,
    ) {
        if node_count == 0 || (pose.cell as usize) >= world.len() {
            return;
        }
        let scale = scale.max(0.05);
        let floor_z = world.cell(pose.cell).floor.at(pose.x, pose.y) + z_base;
        let horiz_r = footprint_radius(lo, hi, scale);
        for (idx, u) in unfold_all(world, pose.cell, 2, 16, pass_sight).iter().enumerate() {
            let root_to_u = u.to_root.inverse();
            let c = root_to_u.point([pose.x, pose.y]);
            if c[0] + horiz_r < 0.0 || c[0] - horiz_r > 1.0 || c[1] + horiz_r < 0.0 || c[1] - horiz_r > 1.0 {
                continue;
            }
            let mirrored = pose.mirror ^ root_to_u.mirror;
            if idx > 0
                && !posed_box_overlaps_cell(
                    c,
                    mesh_axes(root_to_u.yaw(pose.yaw), MeshTilt::NONE, mirrored),
                    scale,
                    lo,
                    hi,
                )
            {
                continue;
            }
            let mut flags = 0u32;
            if mirrored {
                flags |= INST_FLAG_MIRRORED;
            }
            if highlighted {
                flags |= INST_FLAG_HIGHLIGHTED;
            }
            if idx > 0 {
                flags |= INST_FLAG_PORTAL_DUP;
            }
            frame.instances.push(make_gpu_mesh_inst(
                u.cell,
                [c[0], c[1], floor_z + root_to_u.dz],
                root_to_u.yaw(pose.yaw),
                scale,
                mirrored,
                bvh_root,
                node_count,
                first_tri,
                lo,
                hi,
                mesh_id,
                flags,
            ));
        }
    }

    /// A 3x3 room plus a mirrored portal, so placements near edges are copied into neighbours.
    fn test_world() -> World {
        use manifold_core::consts::{CEIL, mat};
        use manifold_core::world::{EdgeKind, LevelMeta};
        let mut b = manifold_core::WorldBuilder::new();
        let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let other = b.euclidean_room(1, 1, 0.1, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
        b.link_ex(room.at(2, 1), 0, other.at(0, 0), 3, EdgeKind::Open, true, 0.1);
        b.finish(LevelMeta::default())
    }

    fn bytes(f: &MeshGpuFrame) -> &[u8] {
        bytemuck::cast_slice(&f.instances)
    }

    #[test]
    fn untilted_placement_is_bit_identical_to_the_pre_tilt_function() {
        let world = test_world();
        let mut s = 11u32;
        let (mut checked, mut copied, mut reaching) = (0, 0, 0);
        for i in 0..400 {
            let cell = (lcg(&mut s) * world.len() as f32) as u32 % world.len() as u32;
            let mut pose = Pose::new(cell, lcg(&mut s), lcg(&mut s), lcg(&mut s) * 20.0 - 10.0);
            pose.mirror = i % 3 == 0;
            let lo = [-0.3 - lcg(&mut s), -0.2 - lcg(&mut s) * 0.5, 0.0];
            let hi = [0.1 + lcg(&mut s), 0.2 + lcg(&mut s), 0.4 + lcg(&mut s)];
            let (scale, z, hl) = (0.02 + lcg(&mut s) * 2.0, lcg(&mut s) * 0.3, i % 2 == 0);
            let mut old = MeshGpuFrame::new();
            legacy_place(&mut old, &world, 7, 9, 3, lo, hi, 5, pose, z, scale, hl);
            let mut new = MeshGpuFrame::new();
            place_bvh_instance_in_world(&mut new, &world, 7, 9, 3, lo, hi, 5, pose, z, scale, hl);
            let mut tilted = MeshGpuFrame::new();
            place_bvh_instance_in_world_tilted(
                &mut tilted,
                &world,
                7,
                9,
                3,
                lo,
                hi,
                5,
                pose,
                z,
                scale,
                MeshTilt::NONE,
                hl,
            );
            assert_eq!(bytes(&new), bytes(&tilted), "placement {i}");
            let r = footprint_radius(lo, hi, scale.max(0.05));
            if instance_unfold_limits(pose.x, pose.y, r) == (2, 16) {
                assert_eq!(bytes(&old), bytes(&new), "placement {i}");
                checked += old.instances.len();
                copied += (old.instances.len() > 1) as usize;
            } else {
                // A footprint reaching more than 2 portal steps gets further copies: every old
                // instance is still there, in the same order.
                let mut rest = new.instances.iter();
                assert!(old.instances.iter().all(|o| rest.any(|n| n == o)), "placement {i}");
                reaching += 1;
            }
        }
        assert!(checked >= 200 && copied > 40, "too few portal copies compared ({checked}, {copied})");
        assert!(reaching > 40, "too few far-reaching placements ({reaching})");
    }

    fn reflect(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
        let k = 2.0 * dot3(v, n);
        [v[0] - k * n[0], v[1] - k * n[1], v[2] - k * n[2]]
    }

    fn close(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() <= eps)
    }

    #[test]
    fn tilt_signs_follow_the_camera_and_mirror_as_a_mirror_image() {
        use manifold_core::view::Camera;
        let mut s = 5u32;
        for _ in 0..200 {
            let yaw = lcg(&mut s) * 12.0 - 6.0;
            let tilt = MeshTilt::new(lcg(&mut s) * 2.4 - 1.2, lcg(&mut s) * 3.0 - 1.5);
            for mirror in [false, true] {
                let [f, l, u] = mesh_axes(yaw, tilt, mirror);
                // Orthonormal, and right-handed exactly when unmirrored.
                for a in [f, l, u] {
                    assert!((dot3(a, a) - 1.0).abs() < 1e-5);
                }
                assert!(dot3(f, l).abs() < 1e-5 && dot3(f, u).abs() < 1e-5 && dot3(l, u).abs() < 1e-5);
                let hand = dot3(cross3(f, l), u);
                assert!((hand - if mirror { -1.0 } else { 1.0 }).abs() < 1e-4);
                // Same basis as a camera with the same yaw, pitch, roll and mirror flag, so
                // `tilt = (camera.pitch, camera.roll)` makes a held model follow the view.
                let cam = Camera { yaw, pitch: tilt.pitch, roll: tilt.roll, mirror, ..Camera::default() };
                let (cf, cr, cu) = cam.basis();
                assert!(close(f, cf, 1e-5) && close(u, cu, 1e-5));
                assert!(close(l, [-cr[0], -cr[1], -cr[2]], 1e-5));
            }
            // The mirrored instance is the unmirrored one reflected in the vertical plane through
            // its forward direction.
            let n = [-yaw.sin(), yaw.cos(), 0.0];
            let a = mesh_axes(yaw, tilt, false);
            let m = mesh_axes(yaw, tilt, true);
            for k in 0..3 {
                assert!(close(m[k], reflect(a[k], n), 1e-5), "axis {k}");
            }
        }
        // Signs, spelled out: positive pitch raises the nose, positive roll lowers the left side.
        let [f, l, _] = mesh_axes(0.7, MeshTilt::new(0.3, 0.0), false);
        assert!(f[2] > 0.29);
        let [_, l2, _] = mesh_axes(0.7, MeshTilt::new(0.0, 0.3), false);
        assert!(l2[2] < -0.29 && l[2].abs() < 1e-6);
        let [_, lm, _] = mesh_axes(0.7, MeshTilt::new(0.0, 0.3), true);
        assert!(lm[2] < -0.29, "roll lowers the mesh's own left side in a mirrored chart too");
    }

    #[test]
    fn tilted_instance_maps_local_points_and_its_aabb_holds_every_corner() {
        let mut s = 9u32;
        for i in 0..200 {
            let yaw = lcg(&mut s) * 7.0;
            let tilt = MeshTilt::new(lcg(&mut s) * 3.0 - 1.5, lcg(&mut s) * 3.0 - 1.5);
            let mirror = i % 2 == 1;
            let scale = 0.3 + lcg(&mut s) * 2.0;
            let pos = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
            let (lo, hi) = ([-0.4, -0.1, 0.0], [0.2, 0.5, 0.9]);
            let inst = make_gpu_mesh_inst_tilted(3, pos, yaw, tilt, scale, mirror, 0, 1, 0, lo, hi, 0, 0);
            let axes = mesh_axes(yaw, tilt, mirror);
            let to_cell = |l: [f32; 3]| {
                [0, 1, 2].map(|k| pos[k] + scale * (l[0] * axes[0][k] + l[1] * axes[1][k] + l[2] * axes[2][k]))
            };
            let row = |r: &[f32; 4], p: [f32; 3]| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3];
            let (mut tight_lo, mut tight_hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for corner in 0..8 {
                let l = [0, 1, 2].map(|k| if corner & (1 << k) == 0 { lo[k] } else { hi[k] });
                let p = to_cell(l);
                let back = [row(&inst.c2l_row0, p), row(&inst.c2l_row1, p), row(&inst.c2l_row2, p)];
                assert!(close(back, l, 1e-4), "cell-to-local does not invert local-to-cell");
                for k in 0..3 {
                    assert!(p[k] >= inst.cell_aabb_min[k] && p[k] <= inst.cell_aabb_max[k]);
                    tight_lo[k] = tight_lo[k].min(p[k]);
                    tight_hi[k] = tight_hi[k].max(p[k]);
                }
            }
            // ...and the box is the tight one around the rotated corners, not a loose sphere.
            for k in 0..3 {
                assert!((inst.cell_aabb_min[k] - tight_lo[k]).abs() < 1e-4);
                assert!((inst.cell_aabb_max[k] - tight_hi[k]).abs() < 1e-4);
            }
            // The portal-overlap radius holds every rotated corner at any yaw, either chirality.
            let r = footprint_radius_tilted(lo, hi, scale, tilt);
            for m in [false, true] {
                let a = mesh_axes(lcg(&mut s) * 7.0, tilt, m);
                for corner in 0..8 {
                    let l = [0, 1, 2].map(|k| if corner & (1 << k) == 0 { lo[k] } else { hi[k] });
                    let x = scale * (l[0] * a[0][0] + l[1] * a[1][0] + l[2] * a[2][0]);
                    let y = scale * (l[0] * a[0][1] + l[1] * a[1][1] + l[2] * a[2][1]);
                    assert!(x.hypot(y) <= r + 1e-4);
                }
            }
        }
        // A mesh lying on its side reaches further than its upright footprint.
        let (lo, hi) = ([-0.1, -0.1, 0.0], [0.1, 0.1, 0.85]);
        assert!(footprint_radius_tilted(lo, hi, 1.0, MeshTilt::new(1.5, 0.0)) > 0.8);
        assert_eq!(footprint_radius_tilted(lo, hi, 1.0, MeshTilt::NONE), footprint_radius(lo, hi, 1.0));
    }

    #[test]
    fn tilted_mesh_near_a_portal_is_copied_into_the_neighbour() {
        let world = test_world();
        // A tall thin mesh 0.3 cells from the east edge of the middle cell: upright it stays in
        // its cell; lying down (pitched 90 degrees, nose east) it reaches into the next cell.
        let cell = world.cell(world.meta.spawn.cell).edges[0].to; // any interior cell works
        let pose = Pose::new(cell, 0.7, 0.5, 0.0);
        let (lo, hi) = ([-0.05, -0.05, 0.0], [0.05, 0.05, 0.6]);
        let count = |tilt| {
            let mut f = MeshGpuFrame::new();
            place_bvh_instance_in_world_tilted(&mut f, &world, 0, 1, 0, lo, hi, 0, pose, 0.0, 1.0, tilt, false);
            f.instances.len()
        };
        assert_eq!(count(MeshTilt::NONE), 1);
        assert!(count(MeshTilt::new(-1.5, 0.0)) >= 2, "a pitched mesh across the edge must be copied");
    }

    /// Asymmetric test mesh: an L of two triangles at different heights and sides.
    fn asym_frame(
        cell: CellId,
        pos: [f32; 3],
        yaw: f32,
        tilt: MeshTilt,
        mirror: bool,
        flags: u32,
    ) -> (MeshGpuFrame, BuiltBvh) {
        let mut tris = vec![
            tri([0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.25, 0.0]),
            tri([0.0, 0.0, 0.1], [0.0, -0.1, 0.5], [0.3, 0.0, 0.3]),
        ];
        for t in &mut tris {
            t.normals = [crate::math::oct_encode_snorm16(normalize3(cross3(t.e1, t.e2))); 3];
        }
        let bvh = build_bvh(&tris);
        let mut frame = MeshGpuFrame::new();
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        frame.instances.push(make_gpu_mesh_inst_tilted(
            cell,
            pos,
            yaw,
            tilt,
            1.0,
            mirror,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            0,
            flags,
        ));
        (frame, bvh)
    }

    #[test]
    fn cpu_twin_hits_tilted_triangles_where_the_axes_put_them() {
        let mut s = 21u32;
        for i in 0..100 {
            let (yaw, tilt, mirror) =
                (lcg(&mut s) * 6.0, MeshTilt::new(lcg(&mut s) * 2.0 - 1.0, lcg(&mut s) * 2.0 - 1.0), i % 2 == 0);
            let pos = [0.5, 0.5, 0.3];
            let (frame, bvh) = asym_frame(0, pos, yaw, tilt, mirror, 0);
            let axes = mesh_axes(yaw, tilt, mirror);
            for (ti, t) in bvh.tris.iter().enumerate() {
                // Aim at the triangle's centroid from 2 cells away along its normal side.
                let c = t.centroid();
                let p = [0, 1, 2].map(|k| pos[k] + c[0] * axes[0][k] + c[1] * axes[1][k] + c[2] * axes[2][k]);
                let n = normalize3(cross3(t.e1, t.e2));
                let nc = [0, 1, 2].map(|k| n[0] * axes[0][k] + n[1] * axes[1][k] + n[2] * axes[2][k]);
                let o = [p[0] + nc[0] * 2.0, p[1] + nc[1] * 2.0, p[2] + nc[2] * 2.0];
                let d = [-nc[0], -nc[1], -nc[2]];
                let hit = cpu_ray_mesh_in_cell(&frame, 0, o, d, 10.0).expect("tilted triangle missed");
                assert_eq!(hit.tri_idx as usize, ti);
                assert!((hit.t - 2.0).abs() < 1e-3, "t = {}", hit.t);
                // The shading normal faces the ray and is the rotated triangle normal.
                assert!(close(hit.normal, nc, 1e-3));
            }
        }
    }

    #[test]
    fn view_model_is_one_instance_seen_only_by_the_view_model_test() {
        let world = test_world();
        let cell = world.meta.spawn.cell;
        // At the cell edge and partly outside it: never copied, never culled.
        let mut frame = MeshGpuFrame::new();
        let bvh = build_bvh(&[tri([0.0, -0.2, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.4])]);
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        place_view_model_instance(
            &mut frame,
            cell,
            [1.1, 0.5, 0.6],
            0.0,
            MeshTilt::NONE,
            true,
            1.0,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            4,
        );
        assert_eq!(frame.instances.len(), 1);
        let inst = frame.instances[0];
        assert_eq!(inst.cell, cell);
        assert_eq!(inst.meta[2], INST_FLAG_VIEWMODEL | INST_FLAG_MIRRORED);
        assert!(inst.cell_aabb_max[0] > 1.0);
        // An ordinary placement near the same edge, turned so the triangle reaches over it
        // (x 0.75 .. 1.15), is copied east.
        let mut ordinary = MeshGpuFrame::new();
        place_bvh_instance_in_world(
            &mut ordinary,
            &world,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            4,
            Pose::new(cell, 0.95, 0.5, std::f32::consts::FRAC_PI_2),
            0.0,
            1.0,
            false,
        );
        assert!(ordinary.instances.len() >= 2);

        let (o, d) = ([0.5, 0.5, 0.7], [1.0, 0.0, 0.0]);
        let no_tex: &[&[u8]] = &[];
        assert!(cpu_ray_mesh_in_cell(&frame, cell, o, d, 10.0).is_none(), "the world tracer must skip view models");
        let hit = cpu_ray_view_model(&frame, no_tex, cell, o, d).expect("view model within reach");
        assert!((hit.t - 0.6).abs() < 1e-4);
        assert!(cpu_ray_view_model(&frame, no_tex, cell + 1, o, d).is_none(), "only the camera's cell");
        // Beyond the reach it is not drawn.
        assert!(cpu_ray_view_model(&frame, no_tex, cell, [1.1 - VIEW_MODEL_REACH - 0.01, 0.5, 0.7], d).is_none());
    }

    #[test]
    fn view_model_cutouts_read_the_large_texture_array() {
        // A view-model quad facing -x whose large layer 0 is transparent for u < 0.5.
        let world = test_world();
        let cell = world.meta.spawn.cell;
        let mut a = tri([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]);
        let mut b = tri([0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]);
        for (t, uvs) in [
            (&mut a, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
            (&mut b, [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        ] {
            t.tex_layer = crate::mesh_texture::MESH_TEX_LARGE_BIT;
            t.material = crate::math::pack_tri_material(0.0, 0.5);
            t.uv01 = [uvs[0][0], uvs[0][1], uvs[1][0], uvs[1][1]];
            t.uv2 = [uvs[2][0], uvs[2][1], 0.0, 0.0];
        }
        let n = crate::mesh_texture::LARGE_MESH_TEX_SIZE as usize;
        let mut layer = vec![255u8; n * n * 4];
        for y in 0..n {
            for x in 0..n / 2 {
                layer[(y * n + x) * 4 + 3] = 0;
            }
        }
        let large = vec![layer];
        let bvh = build_bvh(&[a, b]);
        let mut frame = MeshGpuFrame::new();
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        place_view_model_instance(
            &mut frame,
            cell,
            [0.9, 0.0, 0.0],
            0.0,
            MeshTilt::NONE,
            false,
            1.0,
            root,
            count,
            0,
            bvh.aabb_min,
            bvh.aabb_max,
            4,
        );
        let d = [1.0, 0.0, 0.0];
        let at = |y: f32| [0.5, y, 0.5];
        let no_tex: &[&[u8]] = &[];
        // Without the large array only the base alpha counts: both halves are hit.
        assert!(cpu_ray_view_model(&frame, no_tex, cell, at(0.25), d).is_some());
        assert!(cpu_ray_view_model(&frame, no_tex, cell, at(0.75), d).is_some());
        // With it the transparent half is cut out, as on the GPU.
        assert!(
            cpu_ray_view_model_layers(&frame, &[], &large, cell, at(0.25), d).is_none(),
            "transparent large texel was hit"
        );
        assert!(
            cpu_ray_view_model_layers(&frame, &[], &large, cell, at(0.75), d).is_some(),
            "opaque large texel was missed"
        );
    }

    #[test]
    fn footprint_radius_covers_every_yaw() {
        let (lo, hi) = ([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]);
        let r = footprint_radius(lo, hi, 2.0);
        for i in 0..64 {
            let yaw = i as f32 / 64.0 * std::f32::consts::TAU;
            let (s, c) = yaw.sin_cos();
            for (x, y) in [(lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1])] {
                let (rx, ry) = ((x * c - y * s) * 2.0, (x * s + y * c) * 2.0);
                assert!(rx.hypot(ry) <= r + 1e-5, "corner at yaw {yaw} outside radius");
            }
        }
    }

    #[test]
    fn invert_c2l_round_trips_arbitrary_poses() {
        let cases = [
            ([0.3, 0.7, 0.25], 0.0f32, MeshTilt::NONE, 1.0f32, false),
            ([0.4, 0.6, 1.1], 1.23, MeshTilt::new(0.35, -0.42), 2.5, false),
            ([-0.2, 1.4, 0.5], -2.1, MeshTilt::new(-0.25, 0.61), 0.35, true),
        ];
        let p_local = [0.42f32, -0.31, 0.87];
        for (pos, yaw, tilt, scale, mirrored) in cases {
            let inst =
                make_gpu_mesh_inst_tilted(0, pos, yaw, tilt, scale, mirrored, 0, 1, 0, [-1.0; 3], [1.0; 3], 0, 0);
            let l2c = invert_c2l(&inst).expect("invertible c2l");
            let p_cell = [
                l2c[0][0] * p_local[0] + l2c[0][1] * p_local[1] + l2c[0][2] * p_local[2] + l2c[0][3],
                l2c[1][0] * p_local[0] + l2c[1][1] * p_local[1] + l2c[1][2] * p_local[2] + l2c[1][3],
                l2c[2][0] * p_local[0] + l2c[2][1] * p_local[1] + l2c[2][2] * p_local[2] + l2c[2][3],
            ];
            let back = [
                inst.c2l_row0[0] * p_cell[0]
                    + inst.c2l_row0[1] * p_cell[1]
                    + inst.c2l_row0[2] * p_cell[2]
                    + inst.c2l_row0[3],
                inst.c2l_row1[0] * p_cell[0]
                    + inst.c2l_row1[1] * p_cell[1]
                    + inst.c2l_row1[2] * p_cell[2]
                    + inst.c2l_row1[3],
                inst.c2l_row2[0] * p_cell[0]
                    + inst.c2l_row2[1] * p_cell[1]
                    + inst.c2l_row2[2] * p_cell[2]
                    + inst.c2l_row2[3],
            ];
            for k in 0..3 {
                assert!(
                    (back[k] - p_local[k]).abs() < 1e-5,
                    "round-trip axis {k} mismatch: got {} expected {}",
                    back[k],
                    p_local[k]
                );
            }
        }
        let singular = GpuMeshInst {
            cell_aabb_min: [0.0; 3],
            cell: 0,
            cell_aabb_max: [0.0; 3],
            bvh_root: 0,
            c2l_row0: [0.0; 4],
            c2l_row1: [0.0; 4],
            c2l_row2: [0.0; 4],
            meta: [0; 4],
            extra: [0; 4],
        };
        assert!(invert_c2l(&singular).is_none());
    }

    #[test]
    fn truncate_to_fit_keeps_motion_keys_aligned() {
        let bvh_a = build_bvh(&[tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])]);
        let bvh_b = build_bvh(&[
            tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            tri([0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]),
        ]);
        let mut frame = MeshGpuFrame::new();
        let (ra, ca) = append_bvh_to_frame(&mut frame, &bvh_a);
        let first_b = frame.tri_count() as u32;
        let (rb, cb) = append_bvh_to_frame(&mut frame, &bvh_b);
        let mk = |cell, root, cnt, ft| {
            make_gpu_mesh_inst(cell, [0.5; 3], 0.0, 1.0, false, root, cnt, ft, [0.0; 3], [1.0; 3], 0, 0)
        };
        frame.instances = vec![mk(0, ra, ca, 0), mk(1, rb, cb, first_b), mk(2, ra, ca, 0)];
        frame.instance_motion_keys = vec![10, 20, 30];
        let dropped = frame.truncate_to_fit(100, 1, 10);
        assert_eq!(dropped, 1);
        assert_eq!(frame.instances.len(), 2);
        assert_eq!(frame.instance_motion_keys, vec![10, 30]);
        frame.truncate_to_fit(100, 100, 1);
        assert_eq!(frame.instance_motion_keys, vec![10]);
    }

    #[test]
    fn truncate_to_fit_compacts_partial_motion_keys() {
        let bvh_a = build_bvh(&[tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])]);
        let bvh_b = build_bvh(&[
            tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            tri([0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]),
        ]);
        let mut frame = MeshGpuFrame::new();
        let (ra, ca) = append_bvh_to_frame(&mut frame, &bvh_a);
        let first_b = frame.tri_count() as u32;
        let (rb, cb) = append_bvh_to_frame(&mut frame, &bvh_b);
        let mk = |cell, root, cnt, ft| {
            make_gpu_mesh_inst(cell, [0.5; 3], 0.0, 1.0, false, root, cnt, ft, [0.0; 3], [1.0; 3], 0, 0)
        };
        frame.instances = vec![mk(0, rb, cb, first_b), mk(1, ra, ca, 0), mk(2, ra, ca, 0)];
        frame.instance_motion_keys = vec![10, 20];
        let dropped = frame.truncate_to_fit(100, 1, 10);
        assert_eq!(dropped, 1);
        assert_eq!(frame.instances.len(), 2);
        assert_eq!(frame.instance_motion_keys, vec![20, 0]);
    }

    #[test]
    fn refit_bvh_from_rejects_non_finite_area_and_bounds() {
        let rest = [tri([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])];
        let topo = build_bvh(&rest);

        let huge = [tri([0.0, 0.0, 0.0], [1.0e25, 0.0, 0.0], [0.0, 1.0e25, 0.0])];
        assert!(refit_bvh_from(&topo, &huge, f32::INFINITY).is_none());

        let nan_tri = [tri([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])];
        assert!(refit_bvh_from(&topo, &nan_tri, REFIT_MAX_AREA_GROWTH).is_none());
    }

    #[test]
    fn shared_quad_diagonal_is_watertight() {
        let hy = 0.45f32;
        let h = 0.90f32;
        let p0 = [0.0, -hy, 0.0];
        let p1 = [0.0, hy, 0.0];
        let p2 = [0.0, hy, h];
        let p3 = [0.0, -hy, h];
        let t0 = tri(p0, p1, p2);
        let t1 = tri(p0, p2, p3);
        let o = [-0.65f32, 0.0, 0.45];
        for i in -32..=32 {
            let s = i as f32 * 0.01;
            let raw = [0.65, s, s];
            let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            let d = [raw[0] / len, raw[1] / len, raw[2] / len];
            let h0 = ray_tri_hit_uv(o, d, t0.v0, t0.e1, t0.e2, 10.0);
            let h1 = ray_tri_hit_uv(o, d, t1.v0, t1.e1, t1.e2, 10.0);
            assert!(h0.is_some() || h1.is_some(), "pinhole miss along shared quad diagonal at s={s}");
            if let Some((_, u, v)) = h0.or(h1) {
                assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) && u + v <= 1.0 + 1.0e-6);
            }
        }
    }
}
