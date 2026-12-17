//! 3D mesh assets: node hierarchy, TRS animation clips (LINEAR / STEP / CUBICSPLINE), per-mesh
//! texture layers, normalisation into Manifold cell units, posed-BVH evaluation, and the
//! procedural primitive builder used by the Starter Content catalog and the Asset Forge.
//!
//! The glTF 2.0 importer lives in [`crate::gltf_import`] and the binary `.glb` exporter in
//! [`crate::gltf_export`]; both are re-exported here.

use crate::bvh::{BuiltBvh, GpuMeshTri, MESH_TEX_SIZE, NO_MESH_TEX, build_bvh};
use crate::math::{
    MAT4_IDENTITY, Mat4, QUAT_IDENTITY, Quat, cross3, dot3, lerp3, mat4_from_trs, mat4_mul, mat4_transform_dir,
    mat4_transform_point, normalize3, oct_decode_snorm16, oct_encode_snorm16, pack_rgba_f32, pack_rough_emit,
    pack_tri_material, quat_normalize, quat_slerp, sub3,
};
use crate::mesh_texture::{HUGE_MESH_TEX_BYTES, LARGE_MESH_TEX_BYTES, MeshTexClass, mesh_tex_class, mesh_tex_index};
use crate::opacity_micromap::pack_opacity_micromap;
use crate::tangents::pack_tri_tangents;
use crate::tri_material_bits::pack_material_bits;
use crate::vertex_color::vertex_color_eligible;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

pub use crate::gltf_export::export_glb;
pub use crate::gltf_import::{
    ImportLimits, ImportReport, MAX_SPLIT_EXTENT_CELLS, SplitLimits, load_gltf_bytes,
    load_gltf_bytes_split_with_limits, load_gltf_bytes_split_with_report, load_gltf_bytes_with_limits,
    load_gltf_bytes_with_options, load_gltf_bytes_with_options_and_limits, load_gltf_bytes_with_report,
    load_gltf_from_bytes, load_gltf_from_path, load_gltf_path, load_gltf_path_split_with_limits,
    load_gltf_path_split_with_report, load_gltf_path_with_options, load_gltf_path_with_report, split_mesh_asset,
};

/// Size in bytes of one `256x256` RGBA8 mesh texture layer.
pub const MESH_TEX_BYTES: usize = (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordSpace {
    GltfYUp,
    ManifoldZUp,
}

/// Target height used when a requested one is not a positive finite number (zero, negative, NaN,
/// infinite). Any positive finite height is used as given, however small.
pub const FALLBACK_TARGET_HEIGHT: f32 = 0.05;

/// How a mesh's authored units become cells (see [`MeshAsset::norm_scale`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeshSizing {
    /// Scale uniformly so the height over the whole animation equals this many cells (for a flat
    /// model, whose height is below 1/1000 of its largest extent, the largest extent instead).
    /// The importer's historical behaviour.
    TargetHeight(f32),
    /// Authored units are metres (the glTF unit): one cell is
    /// [`manifold_core::consts::CELL_METERS`] metres, so a 2 cm part is 0.01 cells.
    RealScale,
    /// Authored units times this factor are cells (a factor that is not a positive finite number
    /// is taken as 1).
    Scale(f32),
}

/// Where a mesh's local origin (its pivot when placed) ends up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshOrigin {
    /// Centred on X/Y with the lowest point over the whole animation at `z = 0`. The importer's
    /// historical behaviour.
    #[default]
    Grounded,
    /// The authored origin stays the pivot: no offset, only the axis change and the scale.
    Authored,
}

/// Largest layer class the importer gives a mesh's images (`texture_size` in `assets.toml` and
/// recipes, `--texture-size` on `asset import`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureSize {
    /// Every image in a `256x256` layer (the default).
    #[default]
    S256,
    /// Images larger than 256 on a side in `1024x1024` layers.
    S1024,
    /// Images larger than 1024 in `2048x2048` layers, larger than 256 in `1024x1024` layers.
    S2048,
    /// Per map: opaque base colour and normal maps up to `2048x2048`; ORM, emissive and cut-out
    /// base colour up to `1024x1024`.
    Auto,
}

impl TextureSize {
    /// Resolve a numeric texture size: below 1024 = `S256`, below 2048 = `S1024`, else `S2048`.
    pub fn from_side(side: u32) -> Self {
        if side < crate::mesh_texture::LARGE_MESH_TEX_SIZE {
            Self::S256
        } else if side < 2048 {
            Self::S1024
        } else {
            Self::S2048
        }
    }

    /// The largest side this option allows (`256`, `1024`, `2048`; `Auto` allows `2048`).
    pub fn max_side(self) -> u32 {
        match self {
            Self::S256 => MESH_TEX_SIZE,
            Self::S1024 => crate::mesh_texture::LARGE_MESH_TEX_SIZE,
            Self::S2048 | Self::Auto => 2048,
        }
    }
}

impl From<u32> for TextureSize {
    fn from(s: u32) -> Self {
        Self::from_side(s)
    }
}

/// The manifest / recipe form of [`TextureSize`]: a number or a name (`texture_size = 1024` or
/// `"auto"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TextureSizeKey {
    Side(u32),
    Name(String),
}

impl TextureSizeKey {
    /// Resolve to `(size, warning)`: `Side(256 | 1024 | 2048)` is exact; another number uses
    /// [`TextureSize::from_side`] with a warning; `Name("auto")` (any case) is `Auto`; another
    /// name is `S256` with a warning.
    pub fn resolve(&self) -> (TextureSize, Option<String>) {
        match self {
            Self::Side(256) => (TextureSize::S256, None),
            Self::Side(1024) => (TextureSize::S1024, None),
            Self::Side(2048) => (TextureSize::S2048, None),
            Self::Side(n) => {
                let sz = TextureSize::from_side(*n);
                (sz, Some(format!("texture_size = {n} is not 256, 1024, 2048 or \"auto\"; using {}", sz.max_side())))
            }
            Self::Name(s) if s.eq_ignore_ascii_case("auto") => (TextureSize::Auto, None),
            Self::Name(s) => (
                TextureSize::S256,
                Some(format!("texture_size = \"{s}\" is not 256, 1024, 2048 or \"auto\"; using 256")),
            ),
        }
    }

    /// Key to serialise into a manifest or recipe (`None` for the default `S256`, omitting the
    /// key).
    pub fn from_size(size: TextureSize) -> Option<Self> {
        match size {
            TextureSize::S256 => None,
            TextureSize::S1024 => Some(Self::Side(1024)),
            TextureSize::S2048 => Some(Self::Side(2048)),
            TextureSize::Auto => Some(Self::Name("auto".into())),
        }
    }
}

/// Sizing, origin, texture and split options for importing or finishing a mesh. The defaults
/// ([`MeshImportOptions::target_height`]) reproduce the historical import exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshImportOptions {
    pub sizing: MeshSizing,
    pub origin: MeshOrigin,
    /// Largest texture layer class the importer gives a mesh's images (`S256` by default;
    /// see [`TextureSize`]).
    pub texture_size: TextureSize,
    /// Automatically split oversized meshes (exceeding `MAX_MESH_TRIS` or the 32-step copy extent
    /// limit) into `<slug>__0`, `<slug>__1`, ... chunks (`true` by default). When `false`,
    /// importing an oversized mesh returns an error naming the limit.
    pub split: bool,
}

impl MeshImportOptions {
    /// Scaled to `height` cells and grounded (the historical behaviour).
    pub fn target_height(height: f32) -> Self {
        Self {
            sizing: MeshSizing::TargetHeight(height),
            origin: MeshOrigin::Grounded,
            texture_size: TextureSize::S256,
            split: true,
        }
    }

    /// Metres to cells, grounded.
    pub fn real_scale() -> Self {
        Self { sizing: MeshSizing::RealScale, ..Self::target_height(1.0) }
    }

    /// Authored units times `factor` are cells, grounded.
    pub fn scale(factor: f32) -> Self {
        Self { sizing: MeshSizing::Scale(factor), ..Self::target_height(1.0) }
    }

    /// The same sizing with the authored origin kept as the pivot.
    pub fn keep_origin(mut self) -> Self {
        self.origin = MeshOrigin::Authored;
        self
    }

    /// Options from the `assets.toml` / recipe keys: `scale` wins, then `real_scale`, otherwise
    /// `TargetHeight(height)`; `keep_origin` keeps the authored origin. `height` must already be
    /// resolved (each caller keeps its own fallback: the manifest uses `fallback_height`, recipes
    /// clamp to 4 cells). A `scale` that is not a finite positive number is ignored here; recipes
    /// reject it before calling. The texture size is the default; callers set theirs with
    /// [`MeshImportOptions::with_texture_size`].
    pub fn from_keys(scale: Option<f32>, real_scale: bool, height: f32, keep_origin: bool) -> Self {
        let sizing = match scale {
            Some(k) if k.is_finite() && k > 0.0 => MeshSizing::Scale(k),
            _ if real_scale => MeshSizing::RealScale,
            _ => MeshSizing::TargetHeight(height),
        };
        let origin = if keep_origin { MeshOrigin::Authored } else { MeshOrigin::Grounded };
        Self { sizing, origin, texture_size: TextureSize::S256, split: true }
    }

    /// The same options with images kept up to `size` (`256`, `1024`, `2048`, or [`TextureSize`]).
    pub fn with_texture_size(mut self, size: impl Into<TextureSize>) -> Self {
        self.texture_size = size.into();
        self
    }

    /// The same options with automatic oversized-mesh splitting enabled (`true`) or refused
    /// (`false`, making oversized meshes an error).
    pub fn with_split(mut self, split: bool) -> Self {
        self.split = split;
        self
    }

    /// `true` when images larger than 256 on a side leave the `256x256` class (`S1024`, `S2048`
    /// or `Auto`).
    pub fn wants_large_textures(&self) -> bool {
        self.texture_size != TextureSize::S256
    }

    /// `true` for target-height sizing with a grounded origin (what the loaders without options
    /// do), whatever the texture size.
    pub fn is_default_sizing(&self) -> bool {
        matches!(self.sizing, MeshSizing::TargetHeight(_)) && self.origin == MeshOrigin::Grounded
    }
}

/// `height` when it is a positive finite number, else [`FALLBACK_TARGET_HEIGHT`].
fn valid_target_height(height: f32) -> f32 {
    if height.is_finite() && height > 0.0 { height } else { FALLBACK_TARGET_HEIGHT }
}

/// Keyframe interpolation of an [`AnimChannel`] (glTF `sampler.interpolation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    #[default]
    Linear,
    Step,
    /// Cubic Hermite spline: the channel stores three values per key, in the glTF order
    /// `(in-tangent, value, out-tangent)`.
    CubicSpline,
}

impl Interpolation {
    pub fn as_gltf_str(self) -> &'static str {
        match self {
            Interpolation::Linear => "LINEAR",
            Interpolation::Step => "STEP",
            Interpolation::CubicSpline => "CUBICSPLINE",
        }
    }
}

#[derive(Clone, Debug)]
pub enum ChannelValues {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<Quat>),
    Scale(Vec<[f32; 3]>),
}

impl ChannelValues {
    pub fn len(&self) -> usize {
        match self {
            ChannelValues::Translation(v) | ChannelValues::Scale(v) => v.len(),
            ChannelValues::Rotation(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug)]
pub struct AnimChannel {
    pub node_idx: usize,
    pub times: Vec<f32>,
    pub values: ChannelValues,
    pub interpolation: Interpolation,
}

impl AnimChannel {
    /// A linearly interpolated channel (one value per key).
    pub fn linear(node_idx: usize, times: Vec<f32>, values: ChannelValues) -> Self {
        Self { node_idx, times, values, interpolation: Interpolation::Linear }
    }

    /// `true` when the number of values matches the keys for this interpolation mode.
    pub fn is_well_formed(&self) -> bool {
        let per_key = if self.interpolation == Interpolation::CubicSpline { 3 } else { 1 };
        !self.times.is_empty() && self.values.len() == self.times.len() * per_key
    }
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    /// Clip name (glTF `animation.name`); unnamed clips are called `clip<N>`.
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimChannel>,
}

impl AnimationClip {
    pub fn new(duration: f32, channels: Vec<AnimChannel>) -> Self {
        Self { name: String::new(), duration, channels }
    }

    pub fn named(name: impl Into<String>, duration: f32, channels: Vec<AnimChannel>) -> Self {
        Self { name: name.into(), duration, channels }
    }

    fn is_playable(&self) -> bool {
        !self.channels.is_empty() && self.duration > 1.0e-5
    }

    /// `time_secs` wrapped to the clip's duration (0 when that is not finite): the time a pose of
    /// this clip is sampled at.
    fn wrapped_time(&self, time_secs: f32) -> f32 {
        let t = time_secs.rem_euclid(self.duration);
        if !t.is_finite() || t == 0.0 { 0.0 } else { t }
    }
}

#[derive(Clone, Debug)]
pub struct MeshNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub base_matrix: Option<Mat4>,
    pub translation: [f32; 3],
    pub rotation: Quat,
    pub scale: [f32; 3],
}

impl MeshNode {
    pub fn from_trs(
        name: impl Into<String>,
        parent: Option<usize>,
        translation: [f32; 3],
        rotation: Quat,
        scale: [f32; 3],
    ) -> Self {
        Self { name: name.into(), parent, children: Vec::new(), base_matrix: None, translation, rotation, scale }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Vertex colour and alpha. Drawn per vertex only in a part whose
    /// [`PartSurface::vertex_colors`] is set, where it is sRGB-encoded like [`StaticTri::rgba`];
    /// otherwise the triangle's `rgba` is the colour drawn and this is only kept as authored
    /// (linear for an imported glTF part, which the importer bakes into a texture or averages).
    pub color: [f32; 4],
}

/// One triangle of a [`MeshPart`]. Positions, normals and texture coordinates come from the
/// part's vertices (`indices`); the rest is per triangle.
#[derive(Clone, Copy, Debug)]
pub struct StaticTri {
    pub indices: [u32; 3],
    /// Index into [`MeshAsset::textures`]; with [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] set,
    /// the other bits index [`MeshAsset::large_textures`]; or [`NO_MESH_TEX`].
    pub tex_layer: u32,
    /// sRGB-encoded base colour and alpha (RGBA8), multiplied with the texture.
    pub rgba: u32,
    pub rough_emit: u32,
    /// Metallic factor `0..1` (8 bits on the GPU).
    pub metallic: f32,
    /// Alpha-cutout threshold `0..1`: texels whose alpha (times `rgba` alpha) is below it are
    /// not hit by any ray. `0` = opaque (glTF `OPAQUE`; `MASK` uses `alphaCutoff`, `BLEND` 0.5).
    pub alpha_cutoff: f32,
}

#[derive(Clone, Debug)]
pub struct MeshPart {
    pub node_idx: usize,
    pub vertices: Vec<MeshVertex>,
    pub tris: Vec<StaticTri>,
    /// See [`PartSurface`].
    pub surface: PartSurface,
}

/// Per-part surface data beyond the base attributes: its material reference and vertex tangents,
/// filled by the importer's `read_surface_attributes`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartSurface {
    /// 1-based index into [`MeshAsset::materials`]; `0` = none (procedural parts, or primitives
    /// with the glTF default material). When that material is in the GPU material table
    /// ([`crate::MeshMaterial::needs_table_entry`]), physical shading takes roughness, metallic and
    /// emission from the material and ignores the triangles' own values ([`StaticTri::rough_emit`]
    /// and [`StaticTri::metallic`]), on primary hits, reflections, bounce light and probes alike; the
    /// triangle colour and base texture still apply, and nothing is multiplied together (see
    /// [`crate::MeshMaterial`]). A material that is not in the table is not used.
    pub material: u16,
    /// Per-vertex `TANGENT` attributes in glTF space before the node transform (`w` = bitangent
    /// sign); empty, or exactly `MeshPart::vertices.len()` entries.
    pub tangents: Vec<[f32; 4]>,
    /// `true` when the imported primitive had no `TEXCOORD` accessor for its material's UV set.
    pub uvs_missing: bool,
    /// The part is a two-sided sheet (cloth, a leaf card, a sign): its triangles get
    /// [`crate::TRI_FLAG_DOUBLE_SIDED`]. Every mesh triangle is drawn from both sides whatever this
    /// says (the shading normal is turned toward the viewer); the flag tells light probes that the
    /// back of the sheet is a real surface and not the inside of a solid, so a probe next to it is
    /// not treated as buried. A part whose [`crate::MeshMaterial::double_sided`] is set counts too.
    /// Set it with [`PartBuilder::set_double_sided`].
    pub double_sided: bool,
    /// Draw [`MeshVertex::color`] per vertex, interpolated across each triangle, instead of one
    /// colour per triangle. The vertex colours are then sRGB-encoded like [`StaticTri::rgba`], which
    /// stays the triangle's flat colour for the readers that want one (emitters, cut-out alpha).
    /// Stored at 7 bits per channel (see [`crate::vertex_color`]). A triangle keeps its flat colour
    /// when the part has vertex tangents or the triangle is a textured cut-out, because those need
    /// the same storage. Set by [`PartBuilder::add_tri_colors`] / [`PartBuilder::add_quad_colors`].
    pub vertex_colors: bool,
    /// The part is a line (wires, strings, stitching): its triangles are the faces of thin proxy
    /// prisms around the line's segments, each vertex's `uv` holding the line's true radius and the
    /// prism's circumradius, and rays test each segment's capsule instead of the faces (drawn at
    /// least one traced pixel wide for camera rays and blended by its coverage in physical
    /// shading). Built by [`crate::line::LineBuilder`]; see [`crate::line`].
    pub line: bool,
}

/// Most joint influences per vertex (glTF `JOINTS_0` / `WEIGHTS_0`).
pub const MAX_SKIN_INFLUENCES: usize = 4;

/// One glTF skin: its joints (indices into [`MeshAsset::nodes`]) and their inverse bind matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    pub name: String,
    pub joints: Vec<usize>,
    /// One per joint, column-major, in the file's space (glTF Y-up for imported meshes); the
    /// identity for every joint when the file gives none.
    pub inverse_bind: Vec<Mat4>,
}

/// Skinning of one [`MeshPart`]: one entry per vertex of the part.
#[derive(Clone, Debug, PartialEq)]
pub struct PartSkin {
    /// Index into [`MeshSkin::skins`].
    pub skin: usize,
    /// Indices into that skin's `joints` (not node indices).
    pub joints: Vec<[u16; 4]>,
    /// Finite, non-negative, summing to 1 (normalised at import / checked by [`MeshAsset::with_skin`]).
    pub weights: Vec<[f32; 4]>,
}

/// How a pose was produced during a frame build (statistics and per-clip topology policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoseKind {
    Rigid,
    Refit,
    Rebuilt,
}

/// Skinning data of a mesh ([`MeshAsset::skin`]).
///
/// Invariant: `parts.len() == MeshAsset::parts.len()` and `parts[i]` corresponds to
/// `MeshAsset::parts[i]`. Any code that adds, removes, splits, or reorders `MeshAsset::parts`
/// must keep `MeshSkin::parts` aligned.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshSkin {
    pub skins: Vec<Skin>,
    /// One entry per [`MeshAsset::parts`] entry, in the same order; `None` = rigid part (posed by
    /// its node, as before).
    pub parts: Vec<Option<PartSkin>>,
    /// What the importer repaired or ignored, one line each, in file order (for example,
    /// `"mesh 'body' primitive 2: 14 vertices had weights summing to 0 and follow their first joint"`).
    pub notes: Vec<String>,
}

/// Complete 3D model (imported from `.glb`/`.gltf` or procedurally constructed) with TRS animation.
#[derive(Clone, Debug)]
pub struct MeshAsset {
    pub id: String,
    pub category: String,
    pub description: String,
    pub coord_space: CoordSpace,
    pub nodes: Vec<MeshNode>,
    pub roots: Vec<usize>,
    pub parts: Vec<MeshPart>,
    /// Every animation clip; clip 0 is what [`MeshAsset::pose_bvh`] plays.
    pub animations: Vec<AnimationClip>,
    /// The mesh's own `256x256` RGBA8 texture layers (shared with [`crate::AssetRegistry`] via
    /// `Arc` so adding a mesh or cloning a registry copies pointers, not bytes);
    /// [`StaticTri::tex_layer`] indexes this list.
    pub textures: Vec<Arc<[u8]>>,
    /// Offset of `textures[0]` in the GPU texture array; set by `AssetRegistry::add_mesh` (or by the
    /// legacy loaders that append to a caller-provided list). When `textures` is empty, triangle
    /// layers are taken as absolute GPU layers plus this offset.
    pub tex_base: u32,
    /// The mesh's own `1024x1024` RGBA8 layers for the large texture array (shared with
    /// [`crate::AssetRegistry`] via `Arc`); a triangle whose `tex_layer` has
    /// [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] set indexes this list.
    pub large_textures: Vec<Arc<[u8]>>,
    /// Offset of `large_textures[0]` in the GPU large texture array (set by
    /// `AssetRegistry::add_mesh`, like [`MeshAsset::tex_base`]).
    pub large_tex_base: u32,
    /// The mesh's own `2048x2048` RGBA8 layers for the huge texture array (shared with
    /// [`crate::AssetRegistry`] via `Arc`); a layer word with
    /// [`crate::mesh_texture::MESH_TEX_HUGE_BITS`] indexes this list.
    pub huge_textures: Vec<Arc<[u8]>>,
    /// Offset of `huge_textures[0]` in the GPU huge texture array (set by
    /// `AssetRegistry::add_mesh`, like [`MeshAsset::tex_base`]).
    pub huge_tex_base: u32,
    /// Resolved glTF materials of this mesh, indexed 1-based by [`PartSurface::material`].
    pub materials: Vec<crate::mesh_material::MeshMaterial>,
    /// Global [`crate::AssetRegistry::mesh_materials`] table id per local material (`0` = no
    /// entry); populated by `AssetRegistry::add_mesh`.
    pub material_ids: Vec<u16>,
    /// Offset added to an authored point, after the axis change, before [`MeshAsset::norm_scale`].
    ///
    /// The full chain from the file's coordinate space (glTF Y-up scene space after the node
    /// hierarchy, for an imported mesh; the builder's Z-up space for a procedural one) to the
    /// mesh's local engine space (cells, Z-up, the space placements position and rotate) is
    /// `local = (A * p + norm_offset) * norm_scale`, where `A` is the axis change
    /// `(x, y, z) -> (z, x, y)` for [`CoordSpace::GltfYUp`] and the identity for
    /// [`CoordSpace::ManifoldZUp`]. [`MeshAsset::authored_to_local`] and
    /// [`MeshAsset::local_to_authored`] apply it. With [`MeshOrigin::Grounded`] the offset centres
    /// the model on X/Y and puts its lowest point at `z = 0`; with [`MeshOrigin::Authored`] it is
    /// zero.
    pub norm_offset: [f32; 3],
    /// Uniform scale from authored units to cells (see [`MeshAsset::norm_offset`] for the chain).
    pub norm_scale: f32,
    /// Height in cells: the requested height for [`MeshSizing::TargetHeight`], otherwise the
    /// height the model came out at (its extent along Z over the animation, in cells; for a
    /// flat model its largest extent, as target-height sizing does).
    pub target_height: f32,
    /// The sizing and origin options the mesh was normalised with (exported files re-import
    /// identically with them).
    pub import: MeshImportOptions,
    pub rest_bvh: BuiltBvh,
    /// Optional linear-blend skinning data (per-skin joints/IBMs and per-part vertex influences).
    /// When `Some`, `skin.parts.len() == self.parts.len()` and each skinned part ignores its node's
    /// own transform (glTF 2.0 rule).
    pub skin: Option<MeshSkin>,
}

/// Normalised rest-pose bounding box and centroid of one triangle in local engine cells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TriBounds {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub centroid: [f32; 3],
}

/// How many uniform time samples (besides every keyframe time) are used per clip when sizing a
/// model over its animation.
const BOUNDS_UNIFORM_SAMPLES: usize = 24;
/// Upper bound on the time samples per clip used for sizing.
const BOUNDS_MAX_SAMPLES: usize = 256;

impl MeshAsset {
    pub fn finish(
        id: impl Into<String>,
        coord_space: CoordSpace,
        nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animation: Option<AnimationClip>,
        target_height: f32,
    ) -> Self {
        Self::finish_with_meta(id, "general", "3D Mesh Asset", coord_space, nodes, parts, animation, target_height)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_with_meta(
        id: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
        coord_space: CoordSpace,
        nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animation: Option<AnimationClip>,
        target_height: f32,
    ) -> Self {
        Self::finish_full(
            id,
            category,
            description,
            coord_space,
            nodes,
            parts,
            animation.into_iter().collect(),
            Vec::new(),
            target_height,
        )
    }

    /// Build a mesh from nodes, parts, any number of animation clips and its own texture layers,
    /// then size and ground it.
    ///
    /// Sizing rule: the bounds are taken over the whole animation (every clip, sampled at each
    /// keyframe time plus 24 uniform times, at most 256 samples per clip), or over the rest pose
    /// when there is no animation. The model is centred on X/Y, its lowest point is put at `z = 0`,
    /// and it is scaled so its height equals `target_height`; when the height is degenerate (below
    /// 1/1000 of the largest extent, e.g. a flat plane) the largest extent is scaled to
    /// `target_height` instead. Any positive finite height is honoured, however small; zero,
    /// negative or non-finite heights use [`FALLBACK_TARGET_HEIGHT`]. Same as
    /// [`MeshAsset::finish_full_with_options`] with [`MeshImportOptions::target_height`].
    #[allow(clippy::too_many_arguments)]
    pub fn finish_full(
        id: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
        coord_space: CoordSpace,
        nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animations: Vec<AnimationClip>,
        textures: Vec<Vec<u8>>,
        target_height: f32,
    ) -> Self {
        Self::finish_full_with_options(
            id,
            category,
            description,
            coord_space,
            nodes,
            parts,
            animations,
            textures,
            MeshImportOptions::target_height(target_height),
        )
    }

    /// Like [`MeshAsset::finish_full`], with explicit sizing and origin options: bounds are taken
    /// over the whole animation as described there; [`MeshSizing`] picks the scale and
    /// [`MeshOrigin`] whether the model is grounded and centred or keeps its authored origin.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_full_with_options(
        id: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
        coord_space: CoordSpace,
        nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animations: Vec<AnimationClip>,
        textures: Vec<Vec<u8>>,
        options: MeshImportOptions,
    ) -> Self {
        let mut tmp = Self::finish_full_without_bvh(
            id,
            category,
            description,
            coord_space,
            nodes,
            parts,
            animations,
            textures,
            options,
        );
        tmp.rest_bvh = tmp.compute_rest_bvh();
        tmp
    }

    /// Like [`MeshAsset::finish_full_with_options`], computing normalisation (`norm_offset`,
    /// `norm_scale`, `target_height`) without building [`MeshAsset::rest_bvh`] yet (used by the
    /// importer so split meshes only build BVHs for their final chunks).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_full_without_bvh(
        id: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
        coord_space: CoordSpace,
        mut nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        mut animations: Vec<AnimationClip>,
        textures: Vec<Vec<u8>>,
        options: MeshImportOptions,
    ) -> Self {
        for n in &mut nodes {
            n.children.clear();
        }
        let n_nodes = nodes.len();
        for (idx, node) in nodes.iter_mut().enumerate() {
            if node.parent.is_some_and(|p| p >= n_nodes || p == idx) {
                node.parent = None;
            }
        }
        // Break any remaining parent cycles in O(n) time so every node is reachable from `roots`.
        let mut stamp = vec![0usize; n_nodes];
        let mut cur_stamp = 0usize;
        for start in 0..n_nodes {
            if stamp[start] != 0 {
                continue;
            }
            cur_stamp += 1;
            let mut cur = start;
            while stamp[cur] == 0 {
                stamp[cur] = cur_stamp;
                let Some(p) = nodes[cur].parent else {
                    break;
                };
                if stamp[p] == cur_stamp {
                    nodes[cur].parent = None;
                    break;
                }
                cur = p;
            }
        }
        let mut roots = Vec::new();
        for idx in 0..n_nodes {
            if let Some(p) = nodes[idx].parent {
                nodes[p].children.push(idx);
            } else {
                roots.push(idx);
            }
        }
        for (i, clip) in animations.iter_mut().enumerate() {
            if clip.name.trim().is_empty() {
                clip.name = format!("clip{i}");
            }
        }

        let mut tmp = Self {
            id: id.into(),
            category: category.into(),
            description: description.into(),
            coord_space,
            nodes,
            roots,
            parts,
            animations,
            textures: textures.into_iter().map(Arc::from).collect(),
            tex_base: 0,
            large_textures: Vec::new(),
            large_tex_base: 0,
            huge_textures: Vec::new(),
            huge_tex_base: 0,
            materials: Vec::new(),
            material_ids: Vec::new(),
            norm_offset: [0.0; 3],
            norm_scale: 1.0,
            target_height: match options.sizing {
                MeshSizing::TargetHeight(h) => h,
                _ => 0.0,
            },
            import: options,
            rest_bvh: BuiltBvh::empty(),
            skin: None,
        };

        tmp.compute_normalization();
        tmp
    }

    /// Recompute [`MeshAsset::norm_offset`], [`MeshAsset::norm_scale`], [`MeshAsset::target_height`]
    /// over the mesh's animation (with skinning applied if present), without rebuilding `rest_bvh`.
    pub(crate) fn compute_normalization(&mut self) {
        self.norm_offset = [0.0; 3];
        self.norm_scale = 1.0;
        self.target_height = match self.import.sizing {
            MeshSizing::TargetHeight(h) => h,
            _ => 0.0,
        };
        if let Some((lo, hi)) = self.raw_bounds_over_animation() {
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let ext_max = ext[0].max(ext[1]).max(ext[2]);
            self.norm_scale = match self.import.sizing {
                MeshSizing::TargetHeight(h) => {
                    let target = valid_target_height(h);
                    if ext_max <= 1.0e-9 || !ext_max.is_finite() {
                        1.0
                    } else if ext[2] < ext_max * 1.0e-3 {
                        target / ext_max
                    } else {
                        target / ext[2]
                    }
                }
                MeshSizing::RealScale => 1.0 / manifold_core::consts::CELL_METERS,
                MeshSizing::Scale(k) => {
                    if k.is_finite() && k > 0.0 {
                        k
                    } else {
                        1.0
                    }
                }
            };
            self.norm_offset = match self.import.origin {
                MeshOrigin::Grounded => [-(lo[0] + hi[0]) * 0.5, -(lo[1] + hi[1]) * 0.5, -lo[2]],
                MeshOrigin::Authored => [0.0; 3],
            };
            if !matches!(self.import.sizing, MeshSizing::TargetHeight(_)) {
                // The height it came out at; a flat mesh uses its largest extent, as
                // target-height sizing does (gameplay multiplies by this).
                let h = if ext[2] < ext_max * 1.0e-3 { ext_max } else { ext[2] } * self.norm_scale;
                self.target_height = if h.is_finite() && h > 0.0 { h } else { FALLBACK_TARGET_HEIGHT };
            }
        }
    }

    /// Map a point from the file's coordinate space (glTF Y-up scene space, after the node
    /// hierarchy, for an imported mesh; the builder's Z-up space for a procedural one) to the
    /// mesh's local engine space in cells (Z-up; a placement then rotates, scales and positions
    /// that space). See [`MeshAsset::norm_offset`] for the chain. Use it to place hands on a
    /// grip, a magazine in its well or a muzzle flash at the barrel from points read in the
    /// authoring tool.
    pub fn authored_to_local(&self, p: [f32; 3]) -> [f32; 3] {
        let q = self.authored_dir_to_local(p);
        let (o, s) = (self.norm_offset, self.norm_scale);
        [(q[0] + o[0]) * s, (q[1] + o[1]) * s, (q[2] + o[2]) * s]
    }

    /// Inverse of [`MeshAsset::authored_to_local`]: a local engine-space point (cells) in the
    /// file's coordinate space.
    pub fn local_to_authored(&self, p: [f32; 3]) -> [f32; 3] {
        let (o, s) = (self.norm_offset, self.norm_scale);
        let s = if s != 0.0 && s.is_finite() { s } else { 1.0 };
        let q = [p[0] / s - o[0], p[1] / s - o[1], p[2] / s - o[2]];
        match self.coord_space {
            CoordSpace::GltfYUp => [q[1], q[2], q[0]],
            CoordSpace::ManifoldZUp => q,
        }
    }

    /// Map a direction from the file's coordinate space to the mesh's local engine space (the
    /// axis change only: the uniform scale does not change directions, and the offset does not
    /// apply). Not normalised.
    pub fn authored_dir_to_local(&self, d: [f32; 3]) -> [f32; 3] {
        match self.coord_space {
            CoordSpace::GltfYUp => [d[2], d[0], d[1]],
            CoordSpace::ManifoldZUp => d,
        }
    }

    /// Rest-pose BVH; recompute it (into `rest_bvh`) whenever `tex_base` changes, since its
    /// triangles carry absolute texture layers.
    pub(crate) fn compute_rest_bvh(&self) -> BuiltBvh {
        if self.is_animated() {
            build_bvh(&self.posed_triangles(0, 0.0))
        } else {
            let mut tris = self.normalized(self.evaluate_raw_tris(None, 0.0));
            pack_opacity_micromap(&mut tris, self);
            build_bvh(&tris)
        }
    }

    /// Attach skinning data (from the importer, or built in code) and size the mesh again over its
    /// animation, skinning applied. Call after every other `with_*` that changes triangles or
    /// textures, as this recomputes [`MeshAsset::rest_bvh`].
    ///
    /// Errors (without leaving the mesh half-modified) when `skin.parts.len() != self.parts.len()`;
    /// a part skin's `joints` / `weights` do not have one entry per vertex of its part; a `skin`
    /// index, a joint index (with a non-zero weight), or a joint node is out of range;
    /// `inverse_bind.len() != joints.len()`; or any matrix entry or weight is non-finite or a
    /// weight is negative. Weights are not renormalised here (the importer does it).
    pub fn with_skin(self, skin: MeshSkin) -> Result<Self, String> {
        let mut out = self.with_skin_without_bvh(skin)?;
        out.rest_bvh = out.compute_rest_bvh();
        Ok(out)
    }

    pub(crate) fn with_skin_without_bvh(mut self, skin: MeshSkin) -> Result<Self, String> {
        if skin.parts.len() != self.parts.len() {
            return Err(format!(
                "mesh '{}': skin.parts has {} entries but mesh has {} parts",
                self.id,
                skin.parts.len(),
                self.parts.len()
            ));
        }
        for (si, s) in skin.skins.iter().enumerate() {
            if s.inverse_bind.len() != s.joints.len() {
                return Err(format!(
                    "mesh '{}': skin #{si} ('{}') has {} inverse bind matrices for {} joints",
                    self.id,
                    s.name,
                    s.inverse_bind.len(),
                    s.joints.len()
                ));
            }
            for (ji, &node_idx) in s.joints.iter().enumerate() {
                if node_idx >= self.nodes.len() {
                    return Err(format!(
                        "mesh '{}': skin #{si} ('{}') joint {ji} names node {node_idx} (mesh has {} nodes)",
                        self.id,
                        s.name,
                        self.nodes.len()
                    ));
                }
            }
            for (ji, ibm) in s.inverse_bind.iter().enumerate() {
                if !ibm.iter().flatten().all(|v| v.is_finite()) {
                    return Err(format!(
                        "mesh '{}': skin #{si} ('{}') inverse bind matrix {ji} contains a non-finite value",
                        self.id, s.name
                    ));
                }
            }
        }
        for (pi, opt_ps) in skin.parts.iter().enumerate() {
            let Some(ps) = opt_ps else {
                continue;
            };
            let Some(s) = skin.skins.get(ps.skin) else {
                return Err(format!(
                    "mesh '{}': part {pi} references skin {} (only {} skins)",
                    self.id,
                    ps.skin,
                    skin.skins.len()
                ));
            };
            let vcount = self.parts[pi].vertices.len();
            if ps.joints.len() != vcount || ps.weights.len() != vcount {
                return Err(format!(
                    "mesh '{}': part {pi} has {vcount} vertices but skin has {} joints and {} weights",
                    self.id,
                    ps.joints.len(),
                    ps.weights.len()
                ));
            }
            let njoints = s.joints.len();
            for (vi, (js, ws)) in ps.joints.iter().zip(&ps.weights).enumerate() {
                for k in 0..MAX_SKIN_INFLUENCES {
                    let w = ws[k];
                    if !w.is_finite() || w < 0.0 {
                        return Err(format!(
                            "mesh '{}': part {pi} vertex {vi} influence {k} has invalid weight {w}",
                            self.id
                        ));
                    }
                    if w != 0.0 && (js[k] as usize) >= njoints {
                        return Err(format!(
                            "mesh '{}': part {pi} vertex {vi} names joint {} but skin '{}' has {njoints} joints",
                            self.id, js[k], s.name
                        ));
                    }
                }
            }
        }
        self.skin = Some(skin);
        self.compute_normalization();
        Ok(self)
    }

    /// Normalised rest-pose `(aabb_min, aabb_max, centroid)` in local engine cells for every
    /// triangle of every part (matching `evaluate_raw_tris` + `normalized`).
    pub(crate) fn rest_tri_bounds_by_part(&self) -> Vec<Vec<TriBounds>> {
        let world_mats = self.node_world_matrices(None, 0.0);
        let s = self.norm_scale;
        let off = self.norm_offset;
        let to_local = |p: [f32; 3]| -> [f32; 3] {
            let q = match self.coord_space {
                CoordSpace::GltfYUp => [p[2], p[0], p[1]],
                CoordSpace::ManifoldZUp => p,
            };
            [(q[0] + off[0]) * s, (q[1] + off[1]) * s, (q[2] + off[2]) * s]
        };
        let joint_mats: Vec<Vec<Mat4>> = match &self.skin {
            Some(mesh_skin) => mesh_skin
                .skins
                .iter()
                .map(|sk| {
                    sk.joints
                        .iter()
                        .zip(&sk.inverse_bind)
                        .map(|(&jn, ibm)| {
                            let gw = world_mats.get(jn).copied().unwrap_or(MAT4_IDENTITY);
                            mat4_mul(&gw, ibm)
                        })
                        .collect()
                })
                .collect(),
            None => Vec::new(),
        };

        let mut per_part = Vec::with_capacity(self.parts.len());
        for (part_idx, part) in self.parts.iter().enumerate() {
            let part_skin = self.skin.as_ref().and_then(|sk| sk.parts.get(part_idx)).and_then(Option::as_ref);
            let posed_pos: Vec<[f32; 3]> = if let Some(ps) = part_skin
                && let Some(jm) = joint_mats.get(ps.skin)
            {
                part.vertices
                    .iter()
                    .enumerate()
                    .map(|(vi, v)| {
                        let js = ps.joints[vi];
                        let ws = ps.weights[vi];
                        let mut m: Mat4 = [[0.0; 4]; 4];
                        let mut w_sum = 0.0f32;
                        for k in 0..MAX_SKIN_INFLUENCES {
                            let w = ws[k];
                            if !w.is_finite() || w <= 0.0 {
                                continue;
                            }
                            w_sum += w;
                            let g = &jm[js[k] as usize];
                            for c in 0..4 {
                                for r in 0..4 {
                                    m[c][r] += w * g[c][r];
                                }
                            }
                        }
                        if w_sum <= 1.0e-6 {
                            m = MAT4_IDENTITY;
                        }
                        to_local(mat4_transform_point(&m, v.pos))
                    })
                    .collect()
            } else {
                let m = world_mats.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
                part.vertices.iter().map(|v| to_local(mat4_transform_point(&m, v.pos))).collect()
            };

            let mut tri_info = Vec::with_capacity(part.tris.len());
            for st in &part.tris {
                let [i0, i1, i2] = st.indices.map(|i| i as usize);
                if i0 >= posed_pos.len() || i1 >= posed_pos.len() || i2 >= posed_pos.len() {
                    tri_info.push(TriBounds { lo: [0.0; 3], hi: [0.0; 3], centroid: [0.0; 3] });
                    continue;
                }
                let p0 = posed_pos[i0];
                let p1 = posed_pos[i1];
                let p2 = posed_pos[i2];
                let lo = [
                    p0[0].min(p1[0]).min(p2[0]),
                    p0[1].min(p1[1]).min(p2[1]),
                    p0[2].min(p1[2]).min(p2[2]),
                ];
                let hi = [
                    p0[0].max(p1[0]).max(p2[0]),
                    p0[1].max(p1[1]).max(p2[1]),
                    p0[2].max(p1[2]).max(p2[2]),
                ];
                let centroid = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                tri_info.push(TriBounds { lo, hi, centroid });
            }
            per_part.push(tri_info);
        }
        per_part
    }

    /// `true` when at least one part of this mesh is skinned.
    pub fn is_skinned(&self) -> bool {
        self.skin.as_ref().is_some_and(|s| s.parts.iter().any(Option::is_some))
    }

    /// Union of the raw (un-normalised) triangle bounds over the animation, or the rest pose.
    fn raw_bounds_over_animation(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut acc: Option<([f32; 3], [f32; 3])> = None;
        let mut add = |tris: &[GpuMeshTri]| {
            for t in tris {
                let (tlo, thi) = t.aabb();
                if !(tlo.iter().chain(thi.iter()).all(|v| v.is_finite())) {
                    continue;
                }
                acc = Some(match acc {
                    None => (tlo, thi),
                    Some((lo, hi)) => (
                        [lo[0].min(tlo[0]), lo[1].min(tlo[1]), lo[2].min(tlo[2])],
                        [hi[0].max(thi[0]), hi[1].max(thi[1]), hi[2].max(thi[2])],
                    ),
                });
            }
        };
        if self.is_animated() {
            for (ci, clip) in self.animations.iter().enumerate() {
                if !clip.is_playable() {
                    continue;
                }
                for t in clip_sample_times(clip) {
                    add(&self.evaluate_raw_tris(Some(ci), t));
                }
            }
        } else {
            add(&self.evaluate_raw_tris(None, 0.0));
        }
        acc
    }

    pub fn is_animated(&self) -> bool {
        self.animations.iter().any(|a| a.is_playable())
    }

    /// Number of animation clips.
    pub fn clip_count(&self) -> usize {
        self.animations.len()
    }

    /// Name of clip `clip`, if it exists.
    pub fn clip_name(&self, clip: usize) -> Option<&str> {
        self.animations.get(clip).map(|c| c.name.as_str())
    }

    /// Index of the clip called `name`.
    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.animations.iter().position(|c| c.name == name)
    }

    /// Duration in seconds of clip `clip` (0 when it does not exist).
    pub fn clip_duration(&self, clip: usize) -> f32 {
        self.animations.get(clip).map(|c| c.duration).unwrap_or(0.0)
    }

    /// Posed BVH of clip 0 at `time_secs` (the rest pose when the mesh is not animated).
    pub fn pose_bvh(&self, time_secs: f32) -> BuiltBvh {
        self.pose_bvh_clip(0, time_secs)
    }

    /// Posed BVH of clip `clip` at `time_secs` (wrapped to the clip duration). A clip index that
    /// does not exist, or a mesh without animation, gives the rest pose.
    ///
    /// Skinned meshes refit the rest BVH (rebuilt with the SAH when the root's surface area more
    /// than doubles, [`crate::REFIT_MAX_AREA_GROWTH`]); other animated meshes are rebuilt with the
    /// SAH.
    pub fn pose_bvh_clip(&self, clip: usize, time_secs: f32) -> BuiltBvh {
        if let Some(rest) = self.rest_bvh_ref() {
            return rest.clone();
        }
        let posed = self.posed_triangles(clip, time_secs);
        if self.is_skinned()
            && let Some(refit) = crate::bvh::refit_bvh_from(&self.rest_bvh, &posed, crate::bvh::REFIT_MAX_AREA_GROWTH)
        {
            return refit;
        }
        build_bvh(&posed)
    }

    /// Frame builder posing: rigid animated meshes are rebuilt with the SAH (as
    /// [`MeshAsset::pose_bvh_clip`]); a skinned mesh refits `topology` (or its rest BVH when
    /// `None`) unless `rebuild` is set or the refit root grows past [`crate::REFIT_MAX_AREA_GROWTH`]
    /// times the topology's own half area, in which case it is rebuilt with the SAH.
    pub(crate) fn pose_for_frame(
        &self,
        clip: usize,
        time_secs: f32,
        topology: Option<&BuiltBvh>,
        rebuild: bool,
    ) -> (BuiltBvh, PoseKind) {
        let posed = self.posed_triangles(clip, time_secs);
        if !self.is_skinned() {
            return (build_bvh(&posed), PoseKind::Rigid);
        }
        if !rebuild
            && let Some(refit) = crate::bvh::refit_bvh_from(
                topology.unwrap_or(&self.rest_bvh),
                &posed,
                crate::bvh::REFIT_MAX_AREA_GROWTH,
            )
        {
            return (refit, PoseKind::Refit);
        }
        (build_bvh(&posed), PoseKind::Rebuilt)
    }

    /// The cached rest-pose BVH when this mesh has no playable animation (what
    /// [`MeshAsset::pose_bvh_clip`] clones in that case); `None` for animated meshes and for a
    /// mesh whose rest BVH is empty.
    pub fn rest_bvh_ref(&self) -> Option<&BuiltBvh> {
        (!self.rest_bvh.nodes.is_empty() && !self.is_animated()).then_some(&self.rest_bvh)
    }

    /// Key of the pose [`MeshAsset::pose_bvh_clip`] gives for `clip` at `time_secs`: equal keys
    /// give the same BVH. `(u32::MAX, 0)` for a mesh without animation; `(u32::MAX - 1, 0)` for a
    /// clip the mesh does not have or cannot play (the rest pose, whatever the time); otherwise
    /// the clip and the bits of the wrapped time (exact, so no two different poses share a key).
    pub(crate) fn pose_key(&self, clip: usize, time_secs: f32) -> (u32, u32) {
        if !self.is_animated() {
            return (u32::MAX, 0);
        }
        match self.animations.get(clip).filter(|c| c.is_playable()) {
            Some(c) => {
                let t = c.wrapped_time(time_secs);
                let canon = if t == 0.0 { 0.0_f32 } else { t };
                (clip as u32, canon.to_bits())
            }
            None => (u32::MAX - 1, 0),
        }
    }

    /// Normalised posed triangles of clip `clip` at `time_secs`, in the mesh's own order (before
    /// BVH reordering). An unknown clip gives the rest pose.
    pub fn posed_triangles(&self, clip: usize, time_secs: f32) -> Vec<GpuMeshTri> {
        let clip = self.animations.get(clip).filter(|c| c.is_playable()).map(|_| clip);
        self.normalized(self.evaluate_raw_tris(clip, time_secs))
    }

    fn normalized(&self, mut tris: Vec<GpuMeshTri>) -> Vec<GpuMeshTri> {
        let s = self.norm_scale;
        let off = self.norm_offset;
        for t in &mut tris {
            t.v0 = [(t.v0[0] + off[0]) * s, (t.v0[1] + off[1]) * s, (t.v0[2] + off[2]) * s];
            t.e1 = [t.e1[0] * s, t.e1[1] * s, t.e1[2] * s];
            t.e2 = [t.e2[0] * s, t.e2[1] * s, t.e2[2] * s];
            crate::line::scale_line_radii(t, s);
        }
        tris
    }

    /// World matrix of every node for clip `clip` at `time_secs` (`None` = rest pose).
    pub fn node_world_matrices(&self, clip: Option<usize>, time_secs: f32) -> Vec<Mat4> {
        let mut local_t: Vec<[f32; 3]> = self.nodes.iter().map(|n| n.translation).collect();
        let mut local_r: Vec<Quat> = self.nodes.iter().map(|n| n.rotation).collect();
        let mut local_s: Vec<[f32; 3]> = self.nodes.iter().map(|n| n.scale).collect();
        let mut animated_flag = vec![false; self.nodes.len()];

        if let Some(clip) = clip.and_then(|c| self.animations.get(c))
            && clip.is_playable()
        {
            let t = clip.wrapped_time(time_secs);
            for ch in &clip.channels {
                if ch.node_idx >= self.nodes.len() || !ch.is_well_formed() {
                    continue;
                }
                let n = ch.node_idx;
                match &ch.values {
                    ChannelValues::Translation(v) => {
                        local_t[n] = sample_vec3(&ch.times, v, ch.interpolation, t);
                    }
                    ChannelValues::Rotation(v) => {
                        local_r[n] = sample_quat(&ch.times, v, ch.interpolation, t);
                    }
                    ChannelValues::Scale(v) => {
                        local_s[n] = sample_vec3(&ch.times, v, ch.interpolation, t);
                    }
                }
                animated_flag[n] = true;
            }
        }

        let mut world = vec![MAT4_IDENTITY; self.nodes.len()];
        // Iterative depth-first walk (hostile files can nest nodes very deeply).
        let mut stack: Vec<(usize, Mat4)> = self.roots.iter().rev().map(|&r| (r, MAT4_IDENTITY)).collect();
        let mut visited = vec![false; self.nodes.len()];
        while let Some((idx, parent)) = stack.pop() {
            if idx >= self.nodes.len() || visited[idx] {
                continue;
            }
            visited[idx] = true;
            let node = &self.nodes[idx];
            let local = match node.base_matrix {
                Some(m) if !animated_flag[idx] => m,
                _ => mat4_from_trs(local_t[idx], local_r[idx], local_s[idx]),
            };
            let w = mat4_mul(&parent, &local);
            world[idx] = w;
            for &ch in node.children.iter().rev() {
                stack.push((ch, w));
            }
        }
        world
    }

    /// Raw (un-normalised) posed triangles in Manifold Z-up space.
    fn evaluate_raw_tris(&self, clip: Option<usize>, time_secs: f32) -> Vec<GpuMeshTri> {
        let world_mats = self.node_world_matrices(clip, time_secs);
        let map_p = |p: [f32; 3]| -> [f32; 3] {
            match self.coord_space {
                CoordSpace::GltfYUp => [p[2], p[0], p[1]],
                CoordSpace::ManifoldZUp => p,
            }
        };

        let joint_mats: Vec<Vec<Mat4>> = match &self.skin {
            Some(mesh_skin) => mesh_skin
                .skins
                .iter()
                .map(|s| {
                    s.joints
                        .iter()
                        .zip(&s.inverse_bind)
                        .map(|(&jn, ibm)| {
                            let gw = world_mats.get(jn).copied().unwrap_or(MAT4_IDENTITY);
                            mat4_mul(&gw, ibm)
                        })
                        .collect()
                })
                .collect(),
            None => Vec::new(),
        };

        let pack_uv2_w = |n_enc: [u32; 3], t0: [f32; 4], t1: [f32; 4], t2: [f32; 4]| -> f32 {
            let n0 = oct_decode_snorm16(n_enc[0]);
            let n1 = oct_decode_snorm16(n_enc[1]);
            let n2 = oct_decode_snorm16(n_enc[2]);
            let valid = |n: [f32; 3], t: [f32; 4]| -> bool {
                if !t.iter().all(|v| v.is_finite()) {
                    return false;
                }
                let tv = [t[0], t[1], t[2]];
                let nt = dot3(n, tv);
                let ox = tv[0] - n[0] * nt;
                let oy = tv[1] - n[1] * nt;
                let oz = tv[2] - n[2] * nt;
                (ox * ox + oy * oy + oz * oz) > 1.0e-12
            };
            if valid(n0, t0) && valid(n1, t1) && valid(n2, t2) {
                let sign = if t0[3] + t1[3] + t2[3] >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                let packed = pack_tri_tangents(
                    [n0, n1, n2],
                    [[t0[0], t0[1], t0[2]], [t1[0], t1[1], t1[2]], [t2[0], t2[1], t2[2]]],
                    sign,
                );
                f32::from_bits(packed)
            } else {
                0.0
            }
        };

        let mut out = Vec::with_capacity(self.parts.iter().map(|p| p.tris.len()).sum());
        for (part_idx, part) in self.parts.iter().enumerate() {
            let has_tangents = !part.surface.tangents.is_empty() && part.surface.tangents.len() == part.vertices.len();
            let vertex_colors = part.surface.vertex_colors;
            let rgb = |v: &MeshVertex| [v.color[0], v.color[1], v.color[2]];
            let part_skin = self.skin.as_ref().and_then(|s| s.parts.get(part_idx)).and_then(Option::as_ref);
            if let Some(ps) = part_skin
                && let Some(jm) = joint_mats.get(ps.skin)
            {
                let mut posed_pos: Vec<[f32; 3]> = Vec::with_capacity(part.vertices.len());
                let mut posed_nrm: Vec<[f32; 3]> = Vec::with_capacity(part.vertices.len());
                let mut posed_scale: Vec<f32> = Vec::new();
                let mut posed_tan: Vec<[f32; 4]> =
                    if has_tangents { Vec::with_capacity(part.vertices.len()) } else { Vec::new() };
                for (vi, v) in part.vertices.iter().enumerate() {
                    let js = ps.joints[vi];
                    let ws = ps.weights[vi];
                    let mut m: Mat4 = [[0.0; 4]; 4];
                    let mut w_sum = 0.0f32;
                    for k in 0..MAX_SKIN_INFLUENCES {
                        let w = ws[k];
                        if !w.is_finite() || w <= 0.0 {
                            continue;
                        }
                        w_sum += w;
                        let g = &jm[js[k] as usize];
                        for c in 0..4 {
                            for r in 0..4 {
                                m[c][r] += w * g[c][r];
                            }
                        }
                    }
                    if w_sum <= 1.0e-6 {
                        m = MAT4_IDENTITY;
                    }
                    let nmat = normal_matrix(&m);
                    if part.surface.line {
                        posed_scale.push(crate::line::matrix_scale(&m));
                    }
                    posed_pos.push(map_p(mat4_transform_point(&m, v.pos)));
                    posed_nrm.push(map_p(mat3_mul_vec(&nmat, v.normal)));
                    if has_tangents {
                        let t = part.surface.tangents[vi];
                        let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                        posed_tan.push([td[0], td[1], td[2], t[3]]);
                    }
                }
                for (tri_idx, st) in part.tris.iter().enumerate() {
                    let [i0, i1, i2] = st.indices.map(|i| i as usize);
                    let (Some(va), Some(vb), Some(vc)) =
                        (part.vertices.get(i0), part.vertices.get(i1), part.vertices.get(i2))
                    else {
                        continue;
                    };
                    let p0 = posed_pos[i0];
                    let p1 = posed_pos[i1];
                    let p2 = posed_pos[i2];
                    let e1 = sub3(p1, p0);
                    let e2 = sub3(p2, p0);
                    let face_n = normalize3(cross3(e1, e2));
                    let vn = |n_raw: [f32; 3]| {
                        if (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]) > 1e-12 {
                            oct_encode_snorm16(normalize3(n_raw))
                        } else {
                            oct_encode_snorm16(face_n)
                        }
                    };
                    let normals = [vn(posed_nrm[i0]), vn(posed_nrm[i1]), vn(posed_nrm[i2])];
                    let uv2_w = if has_tangents {
                        pack_uv2_w(normals, posed_tan[i0], posed_tan[i1], posed_tan[i2])
                    } else {
                        0.0
                    };
                    let tex_layer = self.absolute_layer(st.tex_layer);
                    let mut tri = GpuMeshTri {
                        v0: p0,
                        tex_layer,
                        e1,
                        rgba: st.rgba,
                        e2,
                        rough_emit: st.rough_emit,
                        normals,
                        material: pack_tri_material(st.metallic, st.alpha_cutoff)
                            | pack_material_bits(self, part_idx, tri_idx),
                        uv01: [va.uv[0], va.uv[1], vb.uv[0], vb.uv[1]],
                        uv2: [vc.uv[0], vc.uv[1], 0.0, uv2_w],
                    };
                    if vertex_colors && vertex_color_eligible(tri.material, tri.tex_layer, has_tangents) {
                        tri.set_vertex_colors([rgb(va), rgb(vb), rgb(vc)]);
                    }
                    if part.surface.line {
                        crate::line::scale_line_radii(&mut tri, posed_scale.get(i0).copied().unwrap_or(1.0));
                    }
                    out.push(tri);
                }
                continue;
            }
            let m = world_mats.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
            let nmat = normal_matrix(&m);
            let posed_tan: Vec<[f32; 4]> = if has_tangents {
                part.surface
                    .tangents
                    .iter()
                    .map(|t| {
                        let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                        [td[0], td[1], td[2], t[3]]
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (tri_idx, st) in part.tris.iter().enumerate() {
                let [i0, i1, i2] = st.indices.map(|i| i as usize);
                let (Some(va), Some(vb), Some(vc)) =
                    (part.vertices.get(i0), part.vertices.get(i1), part.vertices.get(i2))
                else {
                    continue;
                };
                let p0 = map_p(mat4_transform_point(&m, va.pos));
                let p1 = map_p(mat4_transform_point(&m, vb.pos));
                let p2 = map_p(mat4_transform_point(&m, vc.pos));
                let e1 = sub3(p1, p0);
                let e2 = sub3(p2, p0);
                let face_n = normalize3(cross3(e1, e2));
                // Per-vertex normals; a vertex without one uses the face normal. Equal vertex
                // normals (the usual case for procedural meshes) keep the triangle flat-shaded.
                let vn = |v: &MeshVertex| {
                    let n_raw = map_p(mat3_mul_vec(&nmat, v.normal));
                    if (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]) > 1e-12 {
                        oct_encode_snorm16(normalize3(n_raw))
                    } else {
                        oct_encode_snorm16(face_n)
                    }
                };
                let normals = [vn(va), vn(vb), vn(vc)];
                let uv2_w =
                    if has_tangents { pack_uv2_w(normals, posed_tan[i0], posed_tan[i1], posed_tan[i2]) } else { 0.0 };
                let tex_layer = self.absolute_layer(st.tex_layer);
                let mut tri = GpuMeshTri {
                    v0: p0,
                    tex_layer,
                    e1,
                    rgba: st.rgba,
                    e2,
                    rough_emit: st.rough_emit,
                    normals,
                    material: pack_tri_material(st.metallic, st.alpha_cutoff)
                        | pack_material_bits(self, part_idx, tri_idx),
                    uv01: [va.uv[0], va.uv[1], vb.uv[0], vb.uv[1]],
                    uv2: [vc.uv[0], vc.uv[1], 0.0, uv2_w],
                };
                if vertex_colors && vertex_color_eligible(tri.material, tri.tex_layer, has_tangents) {
                    tri.set_vertex_colors([rgb(va), rgb(vb), rgb(vc)]);
                }
                if part.surface.line {
                    crate::line::scale_line_radii(&mut tri, crate::line::matrix_scale(&m));
                }
                out.push(tri);
            }
        }
        out
    }

    /// Binary glTF 2.0 (`.glb`) of this mesh; see [`crate::gltf_export::export_glb`].
    pub fn export_glb_bytes(&self) -> Vec<u8> {
        export_glb(self)
    }

    /// Append a `256x256` RGBA8 texture layer to this mesh and return its local layer index (for
    /// [`PartBuilder::set_texture`]).
    pub fn push_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        if rgba.len() != MESH_TEX_BYTES {
            return Err(format!(
                "mesh texture layers must be 256x256 RGBA8 ({MESH_TEX_BYTES} bytes), got {} bytes",
                rgba.len()
            ));
        }
        self.textures.push(Arc::from(rgba));
        Ok((self.textures.len() - 1) as u32)
    }

    /// Append a `1024x1024` RGBA8 layer for the large texture array and return the value to
    /// give [`PartBuilder::set_texture`] (its local index with
    /// [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] set).
    pub fn push_large_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        if rgba.len() != LARGE_MESH_TEX_BYTES {
            return Err(format!(
                "large mesh texture layers must be 1024x1024 RGBA8 ({LARGE_MESH_TEX_BYTES} bytes), got {} bytes",
                rgba.len()
            ));
        }
        self.large_textures.push(Arc::from(rgba));
        Ok(MeshTexClass::Large.word((self.large_textures.len() - 1) as u32))
    }

    /// Append a `2048x2048` RGBA8 layer for the huge texture array and return its class-`11`
    /// layer word (for [`PartBuilder::set_texture`] or [`crate::MeshMaterial`]).
    pub fn push_huge_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        if rgba.len() != HUGE_MESH_TEX_BYTES {
            return Err(format!(
                "huge mesh texture layers must be 2048x2048 RGBA8 ({HUGE_MESH_TEX_BYTES} bytes), got {} bytes",
                rgba.len()
            ));
        }
        self.huge_textures.push(Arc::from(rgba));
        Ok(MeshTexClass::Huge.word((self.huge_textures.len() - 1) as u32))
    }

    /// The same mesh with `large` as its large texture layers (for builders that pick layer
    /// indices with [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] before finishing the mesh).
    pub fn with_large_textures(mut self, large: Vec<Vec<u8>>) -> Self {
        if !self.large_textures.is_empty() || !large.is_empty() {
            self.large_textures = large.into_iter().map(Arc::from).collect();
            crate::opacity_micromap::clear_micromaps(&mut self.rest_bvh.tris);
        }
        self
    }

    /// The same mesh with `huge` as its huge (`2048x2048`) texture layers (for builders that pick
    /// layer words with [`crate::mesh_texture::MESH_TEX_HUGE_BITS`] before finishing the mesh).
    pub fn with_huge_textures(mut self, huge: Vec<Vec<u8>>) -> Self {
        self.huge_textures = huge.into_iter().map(Arc::from).collect();
        self
    }

    /// The same mesh with `materials` as its resolved material list.
    pub fn with_materials(mut self, materials: Vec<crate::mesh_material::MeshMaterial>) -> Self {
        self.materials = materials;
        self
    }

    /// Kind of each of [`MeshAsset::textures`], [`MeshAsset::large_textures`] and
    /// [`MeshAsset::huge_textures`] (same lengths), derived from [`MeshAsset::materials`]: a layer
    /// named as `normal_layer` by any material is [`crate::MeshLayerKind::Normal`], else as
    /// `orm_layer` [`crate::MeshLayerKind::Data`], else [`crate::MeshLayerKind::Colour`].
    pub fn texture_kinds(&self) -> (Vec<crate::MeshLayerKind>, Vec<crate::MeshLayerKind>, Vec<crate::MeshLayerKind>) {
        use crate::MeshLayerKind;
        let mut small = vec![MeshLayerKind::Colour; self.textures.len()];
        let mut large = vec![MeshLayerKind::Colour; self.large_textures.len()];
        let mut huge = vec![MeshLayerKind::Colour; self.huge_textures.len()];
        let mut mark = |word: u32, kind: MeshLayerKind| {
            let idx = mesh_tex_index(word) as usize;
            match mesh_tex_class(word) {
                Some(MeshTexClass::Standard) => {
                    if let Some(slot) = small.get_mut(idx) {
                        *slot = kind;
                    }
                }
                Some(MeshTexClass::Large) => {
                    if let Some(slot) = large.get_mut(idx) {
                        *slot = kind;
                    }
                }
                Some(MeshTexClass::Huge) => {
                    if let Some(slot) = huge.get_mut(idx) {
                        *slot = kind;
                    }
                }
                None => {}
            }
        };
        for m in &self.materials {
            mark(m.orm_layer, MeshLayerKind::Data);
        }
        for m in &self.materials {
            mark(m.normal_layer, MeshLayerKind::Normal);
        }
        (small, large, huge)
    }

    /// Global material table id of part `part`'s material (`parts[part].surface.material`, through
    /// [`MeshAsset::material_ids`]) and whether it is transmissive; `(0, false)` for a part
    /// without a material, a material without a table entry, or a mesh not yet in a registry.
    pub fn part_material(&self, part: usize) -> (u16, bool) {
        let Some(p) = self.parts.get(part) else {
            return (0, false);
        };
        let local = p.surface.material;
        if local == 0 {
            return (0, false);
        }
        let idx = (local - 1) as usize;
        let id = self.material_ids.get(idx).copied().unwrap_or(0);
        let transmissive =
            id != 0 && self.materials.get(idx).is_some_and(|m| m.transmission.is_finite() && m.transmission > 0.0);
        (id, transmissive)
    }

    /// Convert a local texture layer word of this mesh to an absolute registry layer word
    /// (`tex_base` / `large_tex_base` / `huge_tex_base` added, index clamped to
    /// `MESH_TEX_INDEX_MASK - 1`, matching triangle packing). [`NO_MESH_TEX`] and reserved words
    /// are returned unchanged.
    pub fn absolute_layer(&self, word: u32) -> u32 {
        match mesh_tex_class(word) {
            None => word,
            Some(MeshTexClass::Standard) => {
                MeshTexClass::Standard.word(mesh_tex_index(word).saturating_add(self.tex_base))
            }
            Some(MeshTexClass::Large) => {
                MeshTexClass::Large.word(mesh_tex_index(word).saturating_add(self.large_tex_base))
            }
            Some(MeshTexClass::Huge) => {
                MeshTexClass::Huge.word(mesh_tex_index(word).saturating_add(self.huge_tex_base))
            }
        }
    }
}

/// Times used to size a model over clip `clip`: every keyframe time plus uniform samples.
fn clip_sample_times(clip: &AnimationClip) -> Vec<f32> {
    let d = clip.duration;
    let mut ts: Vec<f32> = (0..=BOUNDS_UNIFORM_SAMPLES).map(|i| d * i as f32 / BOUNDS_UNIFORM_SAMPLES as f32).collect();
    for ch in &clip.channels {
        ts.extend(ch.times.iter().copied().filter(|t| t.is_finite() && *t >= 0.0 && *t <= d));
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup();
    if ts.len() > BOUNDS_MAX_SAMPLES {
        let n = ts.len();
        ts = (0..BOUNDS_MAX_SAMPLES).map(|i| ts[i * (n - 1) / (BOUNDS_MAX_SAMPLES - 1)]).collect();
    }
    // Sampling at exactly `d` wraps to 0; sample just before the end instead.
    ts.into_iter().map(|t| if t >= d { (d * (1.0 - 1.0e-6)).max(0.0) } else { t }).collect()
}

/// Cofactor (adjugate-transpose) 3x3 of the upper-left of `m`: transforms normals correctly
/// under non-uniform scale.
fn normal_matrix(m: &Mat4) -> [[f32; 3]; 3] {
    // a[r][c] = element at row r, column c.
    let a = |r: usize, c: usize| m[c][r];
    let mut out = [[0.0f32; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
            let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
            *v = a(r1, c1) * a(r2, c2) - a(r1, c2) * a(r2, c1);
        }
    }
    out
}

fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Keyframe cursor: `(k0, k1, s, dt)` with `s` in `[0, 1]` between keys `k0` and `k1`.
fn key_cursor(times: &[f32], t: f32) -> (usize, usize, f32, f32) {
    let last = times.len() - 1;
    if times.len() == 1 || t <= times[0] {
        return (0, 0, 0.0, 0.0);
    }
    if t >= times[last] {
        return (last, last, 0.0, 0.0);
    }
    let k0 = times.partition_point(|&kt| kt <= t).saturating_sub(1).min(last);
    let k1 = (k0 + 1).min(last);
    let dt = times[k1] - times[k0];
    if dt.is_nan() || dt <= 1.0e-9 {
        return (k1, k1, 0.0, 0.0);
    }
    (k0, k1, ((t - times[k0]) / dt).clamp(0.0, 1.0), dt)
}

fn hermite<const N: usize>(p0: [f32; N], m0: [f32; N], p1: [f32; N], m1: [f32; N], s: f32, dt: f32) -> [f32; N] {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = h00 * p0[i] + h10 * dt * m0[i] + h01 * p1[i] + h11 * dt * m1[i];
    }
    out
}

fn sample_vec3(times: &[f32], v: &[[f32; 3]], interp: Interpolation, t: f32) -> [f32; 3] {
    let (k0, k1, s, dt) = key_cursor(times, t);
    match interp {
        Interpolation::Linear => lerp3(v[k0], v[k1], s),
        Interpolation::Step => v[k0],
        Interpolation::CubicSpline => {
            if k0 == k1 {
                v[3 * k0 + 1]
            } else {
                hermite(v[3 * k0 + 1], v[3 * k0 + 2], v[3 * k1 + 1], v[3 * k1], s, dt)
            }
        }
    }
}

fn sample_quat(times: &[f32], v: &[Quat], interp: Interpolation, t: f32) -> Quat {
    let (k0, k1, s, dt) = key_cursor(times, t);
    match interp {
        Interpolation::Linear => quat_slerp(v[k0], v[k1], s),
        Interpolation::Step => quat_normalize(v[k0]),
        Interpolation::CubicSpline => {
            if k0 == k1 {
                quat_normalize(v[3 * k0 + 1])
            } else {
                quat_normalize(hermite(v[3 * k0 + 1], v[3 * k0 + 2], v[3 * k1 + 1], v[3 * k1], s, dt))
            }
        }
    }
}

// ============================================================================
// PROCEDURAL PRIMITIVE BUILDER
// ============================================================================

/// Multi-primitive procedural 3D mesh builder (boxes, cylinders, cones, frusta, spheres, tori,
/// prisms) with per-shape texture coordinates.
///
/// UV conventions: box faces and quads map `0..1` across each face; cylinders, cones and frusta
/// map `u` around the circumference (`i / sides`) and `v` up the side (`0` at the bottom), with
/// caps mapped planar around `(0.5, 0.5)`; spheres map `u` around and `v` from the top pole (`0`)
/// to the bottom pole (`1`); tori map `u` around the ring and `v` around the tube; wires map `u`
/// along the line and `v` around it.
///
/// The `rough` and `emit` arguments and [`PartBuilder::set_metallic`] are per-triangle values. If
/// the finished part is later given a material that is in the material table
/// ([`PartSurface::material`], see [`crate::MeshMaterial`]), physical shading takes roughness,
/// metallic and emission from that material and ignores these.
pub struct PartBuilder {
    node_idx: usize,
    vertices: Vec<MeshVertex>,
    tris: Vec<StaticTri>,
    tex_layer: u32,
    metallic: f32,
    alpha_cutoff: f32,
    double_sided: bool,
    vertex_colors: bool,
}

impl PartBuilder {
    pub fn new(node_idx: usize) -> Self {
        Self {
            node_idx,
            vertices: Vec::new(),
            tris: Vec::new(),
            tex_layer: NO_MESH_TEX,
            metallic: 0.0,
            alpha_cutoff: 0.0,
            double_sided: false,
            vertex_colors: false,
        }
    }

    /// Mark the whole part as a two-sided sheet ([`PartSurface::double_sided`]): for cloth, flags,
    /// leaf cards and other surfaces made of single triangles seen from both sides. It does not
    /// change how the triangles are drawn (both sides always are); it stops light probes near the
    /// sheet from treating its back as the inside of a solid.
    pub fn set_double_sided(&mut self, double_sided: bool) {
        self.double_sided = double_sided;
    }

    /// Alpha-cutout threshold used by the triangles added from now on (`0` = opaque).
    pub fn set_alpha_cutoff(&mut self, cutoff: f32) {
        self.alpha_cutoff = if cutoff.is_finite() { cutoff.clamp(0.0, 1.0) } else { 0.0 };
    }

    /// Texture layer (local to the mesh's [`MeshAsset::textures`]) used by the triangles added
    /// from now on; [`NO_MESH_TEX`] for untextured.
    pub fn set_texture(&mut self, layer: u32) {
        self.tex_layer = layer;
    }

    /// Metallic factor used by the triangles added from now on (ignored, like `rough` and `emit`,
    /// when the part gets a material that is in the material table; see the type's documentation).
    pub fn set_metallic(&mut self, metallic: f32) {
        self.metallic = metallic.clamp(0.0, 1.0);
    }

    /// Number of triangles added so far.
    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    fn push_tri(
        &mut self,
        pts: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        normal: [f32; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        self.push_tri_full(pts, uvs, [normal; 3], [color; 3], color, rough, emit);
    }

    /// One triangle with its own normal and colour per vertex; `flat` is the triangle's
    /// [`StaticTri::rgba`].
    #[allow(clippy::too_many_arguments)]
    fn push_tri_full(
        &mut self,
        pts: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        normals: [[f32; 3]; 3],
        colors: [[f32; 4]; 3],
        flat: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let base = self.vertices.len() as u32;
        for i in 0..3 {
            self.vertices.push(MeshVertex { pos: pts[i], normal: normals[i], uv: uvs[i], color: colors[i] });
        }
        self.tris.push(StaticTri {
            indices: [base, base + 1, base + 2],
            tex_layer: self.tex_layer,
            rgba: pack_rgba_f32(flat),
            rough_emit: pack_rough_emit(rough, emit),
            metallic: self.metallic,
            alpha_cutoff: self.alpha_cutoff,
        });
    }

    /// Triangle with a colour per corner (sRGB-encoded like every builder colour), interpolated
    /// across the face: weathering gradients and smooth vertex shading without extra triangles or
    /// a texture. The finished part gets [`PartSurface::vertex_colors`]; the triangle's flat colour
    /// (used where one colour per triangle is wanted, and its alpha everywhere) is the mean of the
    /// three. See [`PartSurface::vertex_colors`] for when a triangle falls back to the flat colour.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tri_colors(
        &mut self,
        pts: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        normal: [f32; 3],
        colors: [[f32; 4]; 3],
        rough: f32,
        emit: f32,
    ) {
        let flat = [0, 1, 2, 3].map(|k| (colors[0][k] + colors[1][k] + colors[2][k]) / 3.0);
        self.vertex_colors = true;
        self.push_tri_full(pts, uvs, [normal; 3], colors, flat, rough, emit);
    }

    /// Quad with a colour per corner, split into `(0,1,2)` and `(0,2,3)`; see
    /// [`PartBuilder::add_tri_colors`].
    #[allow(clippy::too_many_arguments)]
    pub fn add_quad_colors(
        &mut self,
        quad: [[f32; 3]; 4],
        uvs: [[f32; 2]; 4],
        normal: [f32; 3],
        colors: [[f32; 4]; 4],
        rough: f32,
        emit: f32,
    ) {
        self.add_tri_colors(
            [quad[0], quad[1], quad[2]],
            [uvs[0], uvs[1], uvs[2]],
            normal,
            [colors[0], colors[1], colors[2]],
            rough,
            emit,
        );
        self.add_tri_colors(
            [quad[0], quad[2], quad[3]],
            [uvs[0], uvs[2], uvs[3]],
            normal,
            [colors[0], colors[2], colors[3]],
            rough,
            emit,
        );
    }

    /// Quad with explicit per-corner UVs, split into `(0,1,2)` and `(0,2,3)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_quad_uv(
        &mut self,
        quad: [[f32; 3]; 4],
        uvs: [[f32; 2]; 4],
        normal: [f32; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        self.push_tri([quad[0], quad[1], quad[2]], [uvs[0], uvs[1], uvs[2]], normal, color, rough, emit);
        self.push_tri([quad[0], quad[2], quad[3]], [uvs[0], uvs[2], uvs[3]], normal, color, rough, emit);
    }

    pub fn add_quad(&mut self, quad: [[f32; 3]; 4], normal: [f32; 3], color: [f32; 4], rough: f32, emit: f32) {
        self.add_quad_uv(quad, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], normal, color, rough, emit);
    }

    /// Triangle with explicit per-corner UVs.
    pub fn add_tri_uv(
        &mut self,
        pts: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        normal: [f32; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        self.push_tri(pts, uvs, normal, color, rough, emit);
    }

    pub fn add_tri(&mut self, pts: [[f32; 3]; 3], normal: [f32; 3], color: [f32; 4], rough: f32, emit: f32) {
        self.push_tri(pts, [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], normal, color, rough, emit);
    }

    pub fn add_box(&mut self, lo: [f32; 3], hi: [f32; 3], color: [f32; 4], rough: f32, emit: f32) {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [1.0, 0.0, 0.0],
                [
                    [hi[0], lo[1], lo[2]],
                    [hi[0], hi[1], lo[2]],
                    [hi[0], hi[1], hi[2]],
                    [hi[0], lo[1], hi[2]],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [lo[0], hi[1], lo[2]],
                    [lo[0], lo[1], lo[2]],
                    [lo[0], lo[1], hi[2]],
                    [lo[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [hi[0], hi[1], lo[2]],
                    [lo[0], hi[1], lo[2]],
                    [lo[0], hi[1], hi[2]],
                    [hi[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [lo[0], lo[1], lo[2]],
                    [hi[0], lo[1], lo[2]],
                    [hi[0], lo[1], hi[2]],
                    [lo[0], lo[1], hi[2]],
                ],
            ),
            (
                [0.0, 0.0, 1.0],
                [
                    [lo[0], lo[1], hi[2]],
                    [hi[0], lo[1], hi[2]],
                    [hi[0], hi[1], hi[2]],
                    [lo[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [lo[0], hi[1], lo[2]],
                    [hi[0], hi[1], lo[2]],
                    [hi[0], lo[1], lo[2]],
                    [lo[0], lo[1], lo[2]],
                ],
            ),
        ];
        for (n, q) in faces {
            self.add_quad(q, n, color, rough, emit);
        }
    }

    /// Vertical frustum / cylinder / cone along `+Z` from `(cx, cy, z0)` (`r0`) to `(cx, cy, z1)` (`r1`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_frustum_z(
        &mut self,
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        r0: f32,
        r1: f32,
        sides: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let n_sides = sides.max(3);
        let dz = (z1 - z0).max(1e-5);
        let slope_z = (r0 - r1) / dz;
        for i in 0..n_sides {
            let a0 = (i as f32 / n_sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / n_sides as f32) * TAU;
            let (u0, u1) = (i as f32 / n_sides as f32, (i + 1) as f32 / n_sides as f32);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let am = 0.5 * (a0 + a1);
            let (sm, cm) = am.sin_cos();
            let side_n = normalize3([cm, sm, slope_z]);

            let p00 = [center_xy[0] + c0 * r0, center_xy[1] + s0 * r0, z0];
            let p10 = [center_xy[0] + c1 * r0, center_xy[1] + s1 * r0, z0];
            let p11 = [center_xy[0] + c1 * r1, center_xy[1] + s1 * r1, z1];
            let p01 = [center_xy[0] + c0 * r1, center_xy[1] + s0 * r1, z1];
            let cap = |c: f32, s: f32| [0.5 + 0.5 * c, 0.5 + 0.5 * s];

            if r1 <= 1e-4 {
                self.add_tri_uv(
                    [p00, p10, [center_xy[0], center_xy[1], z1]],
                    [[u0, 0.0], [u1, 0.0], [0.5 * (u0 + u1), 1.0]],
                    side_n,
                    color,
                    rough,
                    emit,
                );
            } else {
                self.add_quad_uv(
                    [p00, p10, p11, p01],
                    [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]],
                    side_n,
                    color,
                    rough,
                    emit,
                );
                self.add_tri_uv(
                    [[center_xy[0], center_xy[1], z1], p01, p11],
                    [[0.5, 0.5], cap(c0, s0), cap(c1, s1)],
                    [0.0, 0.0, 1.0],
                    color,
                    rough,
                    emit,
                );
            }
            if r0 > 1e-4 {
                self.add_tri_uv(
                    [[center_xy[0], center_xy[1], z0], p10, p00],
                    [[0.5, 0.5], cap(c1, s1), cap(c0, s0)],
                    [0.0, 0.0, -1.0],
                    color,
                    rough,
                    emit,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_cylinder_x(
        &mut self,
        x0: f32,
        x1: f32,
        cy: f32,
        cz: f32,
        radius: f32,
        sides: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let n_sides = sides.max(4);
        for i in 0..n_sides {
            let a0 = (i as f32 / n_sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / n_sides as f32) * TAU;
            let (u0, u1) = (i as f32 / n_sides as f32, (i + 1) as f32 / n_sides as f32);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let (sm, cm) = (0.5 * (a0 + a1)).sin_cos();
            let p00 = [x0, cy + c0 * radius, cz + s0 * radius];
            let p10 = [x0, cy + c1 * radius, cz + s1 * radius];
            let p11 = [x1, cy + c1 * radius, cz + s1 * radius];
            let p01 = [x1, cy + c0 * radius, cz + s0 * radius];
            let cap = |c: f32, s: f32| [0.5 + 0.5 * c, 0.5 + 0.5 * s];
            self.add_quad_uv(
                [p00, p01, p11, p10],
                [[u0, 0.0], [u0, 1.0], [u1, 1.0], [u1, 0.0]],
                [0.0, cm, sm],
                color,
                rough,
                emit,
            );
            self.add_tri_uv(
                [[x1, cy, cz], p01, p11],
                [[0.5, 0.5], cap(c0, s0), cap(c1, s1)],
                [1.0, 0.0, 0.0],
                color,
                rough,
                emit,
            );
            self.add_tri_uv(
                [[x0, cy, cz], p10, p00],
                [[0.5, 0.5], cap(c1, s1), cap(c0, s0)],
                [-1.0, 0.0, 0.0],
                color,
                rough,
                emit,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_uv_sphere(
        &mut self,
        center: [f32; 3],
        radius: f32,
        rings: usize,
        sectors: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let nr = rings.max(4);
        let ns = sectors.max(6);
        for r in 0..nr {
            let v0 = (r as f32 / nr as f32) * PI;
            let v1 = ((r + 1) as f32 / nr as f32) * PI;
            let (tv0, tv1) = (r as f32 / nr as f32, (r + 1) as f32 / nr as f32);
            let (sv0, cv0) = v0.sin_cos();
            let (sv1, cv1) = v1.sin_cos();
            for s in 0..ns {
                let u0 = (s as f32 / ns as f32) * TAU;
                let u1 = ((s + 1) as f32 / ns as f32) * TAU;
                let (tu0, tu1) = (s as f32 / ns as f32, (s + 1) as f32 / ns as f32);
                let (su0, cu0) = u0.sin_cos();
                let (su1, cu1) = u1.sin_cos();

                let pt = |sv: f32, cv: f32, su: f32, cu: f32| -> ([f32; 3], [f32; 3]) {
                    let n = [sv * cu, sv * su, cv];
                    ([center[0] + radius * n[0], center[1] + radius * n[1], center[2] + radius * n[2]], n)
                };
                let (p00, n00) = pt(sv0, cv0, su0, cu0);
                let (p10, _) = pt(sv0, cv0, su1, cu1);
                let (p11, n11) = pt(sv1, cv1, su1, cu1);
                let (p01, _) = pt(sv1, cv1, su0, cu0);
                let avg_n = normalize3([n00[0] + n11[0], n00[1] + n11[1], n00[2] + n11[2]]);
                self.add_quad_uv(
                    [p00, p01, p11, p10],
                    [[tu0, tv0], [tu0, tv1], [tu1, tv1], [tu1, tv0]],
                    avg_n,
                    color,
                    rough,
                    emit,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_torus_z(
        &mut self,
        center: [f32; 3],
        major_r: f32,
        minor_r: f32,
        major_segs: usize,
        minor_segs: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let nm = major_segs.max(6);
        let nn = minor_segs.max(4);
        for i in 0..nm {
            let a0 = (i as f32 / nm as f32) * TAU;
            let a1 = ((i + 1) as f32 / nm as f32) * TAU;
            let (tu0, tu1) = (i as f32 / nm as f32, (i + 1) as f32 / nm as f32);
            let (sa0, ca0) = a0.sin_cos();
            let (sa1, ca1) = a1.sin_cos();
            for j in 0..nn {
                let b0 = (j as f32 / nn as f32) * TAU;
                let b1 = ((j + 1) as f32 / nn as f32) * TAU;
                let (tv0, tv1) = (j as f32 / nn as f32, (j + 1) as f32 / nn as f32);
                let pt = |sa: f32, ca: f32, b: f32| -> ([f32; 3], [f32; 3]) {
                    let (sb, cb) = b.sin_cos();
                    let rad = major_r + minor_r * cb;
                    ([center[0] + rad * ca, center[1] + rad * sa, center[2] + minor_r * sb], [cb * ca, cb * sa, sb])
                };
                let (p00, n00) = pt(sa0, ca0, b0);
                let (p10, _) = pt(sa1, ca1, b0);
                let (p11, n11) = pt(sa1, ca1, b1);
                let (p01, _) = pt(sa0, ca0, b1);
                let n = normalize3([n00[0] + n11[0], n00[1] + n11[1], n00[2] + n11[2]]);
                self.add_quad_uv(
                    [p00, p10, p11, p01],
                    [[tu0, tv0], [tu1, tv0], [tu1, tv1], [tu0, tv1]],
                    n,
                    color,
                    rough,
                    emit,
                );
            }
        }
    }

    /// A wire, rope or string: a tube of `radius` along the polyline `points`, with 4 sides
    /// ([`PartBuilder::add_wire_sides`] chooses the count). Returns the number of triangles added.
    pub fn add_wire(&mut self, points: &[[f32; 3]], radius: f32, color: [f32; 4], rough: f32, emit: f32) -> usize {
        self.add_wire_sides(points, radius, 4, color, rough, emit)
    }

    /// A tube of `radius` and `sides` sides (clamped to `3..=32`) along the polyline `points`: one
    /// ring per point, mitred at the bends (the mitre is limited to 4 radii at a sharp turn), closed
    /// with a flat cap at each end, smooth-shaded around the tube. `u` runs `0..1` along the line by
    /// length and `v` around it. Points with a non-finite coordinate and points closer than `1e-6`
    /// to the one before are skipped; fewer than two points left, or a radius that is not a positive
    /// number, adds nothing. Returns the number of triangles added:
    /// `2 * sides * segments + 2 * sides`.
    ///
    /// Geometry thinner than about one traced pixel is hit by some camera rays and missed by
    /// others, so it breaks into dots; keep a wire's radius at or above half of
    /// `manifold_render::pixel_footprint` at the distance it is seen from.
    #[allow(clippy::too_many_arguments)]
    pub fn add_wire_sides(
        &mut self,
        points: &[[f32; 3]],
        radius: f32,
        sides: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) -> usize {
        if !(radius.is_finite() && radius > 0.0) {
            return 0;
        }
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(points.len());
        for p in points {
            if !p.iter().all(|c| c.is_finite()) {
                continue;
            }
            if let Some(last) = pts.last() {
                let d = sub3(*p, *last);
                if dot3(d, d) < 1.0e-12 {
                    continue;
                }
            }
            pts.push(*p);
        }
        if pts.len() < 2 {
            return 0;
        }
        let n = sides.clamp(3, 32);
        let before = self.tris.len();
        let segs: Vec<[f32; 3]> = pts.windows(2).map(|w| normalize3(sub3(w[1], w[0]))).collect();
        let lens: Vec<f32> = pts
            .windows(2)
            .map(|w| {
                let d = sub3(w[1], w[0]);
                dot3(d, d).sqrt()
            })
            .collect();
        let total: f32 = lens.iter().sum();

        // A frame (a, b) across the first segment, carried along the line by projecting it onto
        // the plane across each next segment, so the tube does not twist.
        let perp = |d: [f32; 3], hint: [f32; 3]| -> [f32; 3] {
            let h = sub3(hint, [d[0] * dot3(hint, d), d[1] * dot3(hint, d), d[2] * dot3(hint, d)]);
            if dot3(h, h) > 1.0e-8 {
                return normalize3(h);
            }
            let axis = if d[0].abs() <= d[1].abs() && d[0].abs() <= d[2].abs() {
                [1.0, 0.0, 0.0]
            } else if d[1].abs() <= d[2].abs() {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            normalize3(cross3(d, axis))
        };
        let mut a = perp(segs[0], [0.0; 3]);
        let mut rings: Vec<Vec<([f32; 3], [f32; 3])>> = Vec::with_capacity(pts.len());
        for (i, p) in pts.iter().enumerate() {
            // The segment whose frame makes this ring, and the plane the ring lies in (across the
            // line at an end, the bisector of the two segments at a bend).
            let d = segs[i.min(segs.len() - 1)];
            if i > 0 {
                a = perp(d, a);
            }
            let b = cross3(d, a);
            let plane = if i == 0 || i == segs.len() {
                d
            } else {
                let s = [segs[i - 1][0] + d[0], segs[i - 1][1] + d[1], segs[i - 1][2] + d[2]];
                if dot3(s, s) > 1.0e-8 { normalize3(s) } else { d }
            };
            let along = dot3(d, plane).max(0.25);
            let ring = (0..n)
                .map(|j| {
                    let (s, c) = (j as f32 / n as f32 * TAU).sin_cos();
                    let o = [0, 1, 2].map(|k| (a[k] * c + b[k] * s) * radius);
                    // Slide the point along the segment onto the ring's plane (the mitre).
                    let slide = dot3(o, plane) / along;
                    let m = [0, 1, 2].map(|k| o[k] - d[k] * slide);
                    ([p[0] + m[0], p[1] + m[1], p[2] + m[2]], normalize3(m))
                })
                .collect();
            rings.push(ring);
        }

        let mut run = 0.0f32;
        for i in 0..segs.len() {
            let (u0, u1) = (run / total, (run + lens[i]) / total);
            run += lens[i];
            for j in 0..n {
                let k = (j + 1) % n;
                let (v0, v1) = (j as f32 / n as f32, (j + 1) as f32 / n as f32);
                let (p00, n00) = rings[i][j];
                let (p01, n01) = rings[i][k];
                let (p10, n10) = rings[i + 1][j];
                let (p11, n11) = rings[i + 1][k];
                self.push_tri_full(
                    [p00, p01, p11],
                    [[u0, v0], [u0, v1], [u1, v1]],
                    [n00, n01, n11],
                    [color; 3],
                    color,
                    rough,
                    emit,
                );
                self.push_tri_full(
                    [p00, p11, p10],
                    [[u0, v0], [u1, v1], [u1, v0]],
                    [n00, n11, n10],
                    [color; 3],
                    color,
                    rough,
                    emit,
                );
            }
        }
        let last = pts.len() - 1;
        let back = [-segs[0][0], -segs[0][1], -segs[0][2]];
        for j in 0..n {
            let k = (j + 1) % n;
            let uv = |j: usize| {
                let (s, c) = (j as f32 / n as f32 * TAU).sin_cos();
                [0.5 + 0.5 * c, 0.5 + 0.5 * s]
            };
            self.push_tri([pts[0], rings[0][k].0, rings[0][j].0], [[0.5, 0.5], uv(k), uv(j)], back, color, rough, emit);
            self.push_tri(
                [pts[last], rings[last][j].0, rings[last][k].0],
                [[0.5, 0.5], uv(j), uv(k)],
                segs[last - 1],
                color,
                rough,
                emit,
            );
        }
        self.tris.len() - before
    }

    pub fn finish(self) -> MeshPart {
        MeshPart {
            node_idx: self.node_idx,
            vertices: self.vertices,
            tris: self.tris,
            surface: PartSurface {
                double_sided: self.double_sided,
                vertex_colors: self.vertex_colors,
                ..PartSurface::default()
            },
        }
    }
}

/// Identity quaternion, re-exported for catalog builders.
pub const IDENTITY_ROTATION: Quat = QUAT_IDENTITY;

pub use crate::mesh_catalog::{
    builtin_cargo_crate, builtin_column_pillar, builtin_mesh_catalog, builtin_obelisk_core, builtin_sentinel_construct,
    builtin_survey_drone,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;

    #[test]
    fn step_interpolation_holds_the_previous_key() {
        let times = [0.0, 1.0];
        let v = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert_eq!(sample_vec3(&times, &v, Interpolation::Step, 0.75)[0], 0.0);
        assert!((sample_vec3(&times, &v, Interpolation::Linear, 0.75)[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn cubic_spline_uses_values_not_tangents() {
        // Two keys: (in, value, out) triples. Zero tangents => smoothstep between the values.
        let times = [0.0, 1.0];
        let v = [
            [9.0, 9.0, 9.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [9.0, 9.0, 9.0],
        ];
        let at0 = sample_vec3(&times, &v, Interpolation::CubicSpline, 0.0);
        let mid = sample_vec3(&times, &v, Interpolation::CubicSpline, 0.5);
        let end = sample_vec3(&times, &v, Interpolation::CubicSpline, 1.0);
        assert_eq!(at0, [0.0, 0.0, 0.0]);
        assert!((mid[0] - 2.0).abs() < 1e-5 && mid[1].abs() < 1e-6);
        assert_eq!(end, [4.0, 0.0, 0.0]);

        let q0 = quat_from_axis_angle([0.0, 0.0, 1.0], 0.0);
        let q1 = quat_from_axis_angle([0.0, 0.0, 1.0], 1.0);
        let z = [0.0; 4];
        let qv = [z, q0, z, z, q1, z];
        let q = sample_quat(&times, &qv, Interpolation::CubicSpline, 1.0);
        assert!((q[2] - q1[2]).abs() < 1e-6 && (q[3] - q1[3]).abs() < 1e-6);
    }

    fn flat_plane(id: &str) -> MeshAsset {
        let mut pb = PartBuilder::new(0);
        pb.add_quad(
            [[-2.0, -1.0, 0.0], [2.0, -1.0, 0.0], [2.0, 1.0, 0.0], [-2.0, 1.0, 0.0]],
            [0.0, 0.0, 1.0],
            [1.0; 4],
            0.5,
            0.0,
        );
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.8)
    }

    #[test]
    fn flat_mesh_is_sized_by_its_largest_extent() {
        let m = flat_plane("plane");
        // 4 units wide, scaled so the 4-unit extent becomes 0.8.
        assert!((m.norm_scale - 0.2).abs() < 1e-4, "scale {}", m.norm_scale);
        let b = &m.rest_bvh;
        assert!(b.aabb_max[0] - b.aabb_min[0] < 0.81);
    }

    #[test]
    fn sizing_and_grounding_use_the_whole_animation() {
        // A unit box on a node that bobs from z=0 up to z=1: bounds over the clip span z 0..2.
        let mut pb = PartBuilder::new(1);
        pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
        let nodes = vec![
            MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
            MeshNode::from_trs("bob", Some(0), [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        ];
        let clip = AnimationClip::new(
            2.0,
            vec![AnimChannel::linear(
                1,
                vec![0.0, 1.0, 2.0],
                ChannelValues::Translation(vec![[0.0; 3], [0.0, 0.0, 1.0], [0.0; 3]]),
            )],
        );
        let m = MeshAsset::finish("bobber", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], Some(clip), 1.0);
        assert!((m.norm_scale - 0.5).abs() < 1e-4, "scale {}", m.norm_scale);
        let top = m.pose_bvh(1.0);
        assert!((top.aabb_max[2] - 1.0).abs() < 1e-3, "top {:?}", top.aabb_max);
        let rest = m.pose_bvh(0.0);
        assert!(rest.aabb_min[2].abs() < 1e-3);
    }

    #[test]
    fn uvs_reach_the_gpu_unwrapped_so_tiling_survives() {
        // A quad tiling a texture 4x: corner UVs 0..4 must arrive as 0..4 (the shader wraps per
        // sample); wrapping per vertex would turn 4.0 into 0 and smear the whole quad.
        let mut pb = PartBuilder::new(0);
        pb.add_quad_uv(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.5,
            0.0,
        );
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let m = MeshAsset::finish("tiles", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0);
        let t = &m.posed_triangles(0, 0.0)[0];
        assert_eq!(t.uv01, [0.0, 0.0, 4.0, 0.0]);
        assert_eq!(&t.uv2[..2], &[4.0, 4.0]);
        assert_eq!(t.uv_at(0.5, 0.25), [3.0, 1.0]);
        // Same vertex normals: flat-shaded.
        assert!(t.is_flat());
    }

    #[test]
    fn distinct_vertex_normals_make_a_smooth_triangle() {
        let mut part = PartBuilder::new(0).finish();
        let n = [[0.0, -1.0, 0.0], [0.6, -0.8, 0.0], [-0.6, -0.8, 0.0]];
        for (i, p) in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]].into_iter().enumerate() {
            part.vertices.push(MeshVertex { pos: p, normal: n[i], uv: [0.0; 2], color: [1.0; 4] });
        }
        part.tris.push(StaticTri {
            indices: [0, 1, 2],
            tex_layer: NO_MESH_TEX,
            rgba: 0xFFFF_FFFF,
            rough_emit: 0,
            metallic: 0.75,
            alpha_cutoff: 0.5,
        });
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let m = MeshAsset::finish("smooth", CoordSpace::ManifoldZUp, nodes, vec![part], None, 1.0);
        let t = &m.posed_triangles(0, 0.0)[0];
        assert!(!t.is_flat());
        let mid = t.normal_at(0.5, 0.0);
        assert!((mid[0] - 0.316).abs() < 0.01 && (mid[1] + 0.949).abs() < 0.01, "{mid:?}");
        let (metal, cut) = crate::math::unpack_tri_material(t.material);
        assert!((metal - 0.75).abs() < 0.01 && (cut - 0.5).abs() < 0.01);
    }

    #[test]
    fn deep_node_chains_do_not_overflow_the_stack() {
        let n = 200_000;
        let mut nodes = Vec::with_capacity(n);
        for i in 0..n {
            nodes.push(MeshNode::from_trs(
                "n",
                if i == 0 { None } else { Some(i - 1) },
                [0.0; 3],
                QUAT_IDENTITY,
                [1.0; 3],
            ));
        }
        let mut pb = PartBuilder::new(n - 1);
        pb.add_box([0.0; 3], [1.0; 3], [1.0; 4], 0.5, 0.0);
        let m = MeshAsset::finish("chain", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0);
        assert_eq!(m.rest_bvh.tris.len(), 12);
    }

    #[test]
    fn pose_key_canonicalizes_negative_zero() {
        let mut pb = PartBuilder::new(0);
        pb.add_box([0.0; 3], [1.0; 3], [1.0; 4], 0.5, 0.0);
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let clip = AnimationClip::new(
            2.0,
            vec![AnimChannel::linear(
                0,
                vec![0.0, 2.0],
                ChannelValues::Translation(vec![[0.0; 3], [0.0, 0.0, 1.0]]),
            )],
        );
        let m = MeshAsset::finish("neg_zero", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], Some(clip), 1.0);
        assert_eq!(m.pose_key(0, -0.0), m.pose_key(0, 0.0));
        assert_eq!(m.pose_key(0, -0.0).1, 0.0_f32.to_bits());
    }

    #[test]
    fn zero_skin_weights_preserve_unskinned_vertices() {
        let mut pb = PartBuilder::new(0);
        pb.add_tri([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], [0.0, 0.0, 1.0], [1.0; 4], 0.5, 0.0);
        let nodes = vec![MeshNode::from_trs("joint0", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let mesh = MeshAsset::finish_full_with_options(
            "zero_weights",
            "",
            "",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![pb.finish()],
            Vec::new(),
            Vec::new(),
            MeshImportOptions::scale(1.0).keep_origin(),
        )
        .with_skin(MeshSkin {
            skins: vec![Skin { name: "s".into(), joints: vec![0], inverse_bind: vec![MAT4_IDENTITY] }],
            parts: vec![Some(PartSkin { skin: 0, joints: vec![[0; 4]; 3], weights: vec![[0.0; 4]; 3] })],
            notes: Vec::new(),
        })
        .unwrap();

        let t = &mesh.posed_triangles(0, 0.0)[0];
        assert_eq!(t.v0, [1.0, 2.0, 3.0]);
        assert_eq!(t.e1, [1.0, 0.0, 0.0]);
        assert_eq!(t.e2, [0.0, 1.0, 0.0]);
        let bounds = mesh.rest_tri_bounds_by_part();
        assert_eq!(bounds[0][0].lo, [1.0, 2.0, 3.0]);
        assert_eq!(bounds[0][0].hi, [2.0, 3.0, 3.0]);
    }

    #[test]
    fn cyclic_node_parents_are_broken_instead_of_freezing_at_identity() {
        let mut pb = PartBuilder::new(0);
        pb.add_box([0.0; 3], [1.0; 3], [1.0; 4], 0.5, 0.0);
        let nodes = vec![
            MeshNode::from_trs("a", Some(1), [1.0, 0.0, 0.0], QUAT_IDENTITY, [1.0; 3]),
            MeshNode::from_trs("b", Some(0), [0.0, 2.0, 0.0], QUAT_IDENTITY, [1.0; 3]),
        ];
        let mesh = MeshAsset::finish_full_with_options(
            "cycle",
            "",
            "",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![pb.finish()],
            Vec::new(),
            Vec::new(),
            MeshImportOptions::scale(1.0).keep_origin(),
        );
        assert_eq!(mesh.roots, [1]);
        assert_eq!(mesh.nodes[1].parent, None);
        assert_eq!(mesh.nodes[0].parent, Some(1));
        let wm = mesh.node_world_matrices(None, 0.0);
        assert_eq!([wm[1][3][0], wm[1][3][1], wm[1][3][2]], [0.0, 2.0, 0.0]);
        assert_eq!([wm[0][3][0], wm[0][3][1], wm[0][3][2]], [1.0, 2.0, 0.0]);
    }
}
