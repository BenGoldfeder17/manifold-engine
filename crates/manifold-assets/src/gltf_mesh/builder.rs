//! [`MeshBuilder`]: every input of a code-built mesh in one place, checked and measured once.

use super::{
    AnimationClip, CoordSpace, MESH_TEX_BYTES, MeshAsset, MeshBounds, MeshImportOptions, MeshNode, MeshPart, MeshSkin,
};
use crate::bvh::NO_MESH_TEX;
use crate::mesh_material::MeshMaterial;
use crate::mesh_texture::{
    HUGE_MESH_TEX_BYTES, LARGE_MESH_TEX_BYTES, MeshTexClass, is_shared_layer, mesh_tex_class, mesh_tex_index,
};
use std::sync::Arc;

/// Builds a [`MeshAsset`] from code: nodes, parts, any number of clips, texture layers of every
/// class (`256`, `1024` and `2048` on a side), materials and a skin, in any order.
///
/// [`MeshBuilder::build`] checks the inputs, measures the sizing bounds once (with the skin
/// applied) and builds the rest BVH once. The older route (`MeshAsset::finish_full_with_options`,
/// then `with_large_textures`, `with_materials`, `with_skin` in that order) gives the same mesh;
/// it measures a skinned mesh twice and accepts only `256x256` layers in the call itself.
///
/// ```
/// use manifold_assets::{CoordSpace, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, PartBuilder};
/// use manifold_assets::math::QUAT_IDENTITY;
///
/// let mut b = MeshAsset::builder("signpost")
///     .coord_space(CoordSpace::ManifoldZUp)
///     .options(MeshImportOptions::scale(1.0).keep_origin())
///     .generate_tangents(true);
/// // Layers are added first, so parts and materials can name them by the returned words.
/// let face = b.add_large_texture(vec![200; 1024 * 1024 * 4]).unwrap();
/// let bumps = b.add_texture(vec![128; 256 * 256 * 4]).unwrap();
/// let material = b.add_material(MeshMaterial { base_layer: face, normal_layer: bumps, ..MeshMaterial::default() });
/// let node = b.add_node(MeshNode::from_trs("post", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]));
/// let mut part = PartBuilder::new(node);
/// part.set_texture(face);
/// part.add_box([-0.4, -0.02, 0.0], [0.4, 0.02, 0.6], [1.0; 4], 0.7, 0.0);
/// let mut part = part.finish();
/// part.surface.material = material;
/// b.add_part(part);
/// let mesh = b.build().unwrap();
/// assert_eq!(mesh.large_textures.len(), 1);
/// assert!(!mesh.parts[0].surface.tangents.is_empty());
/// ```
#[derive(Clone, Debug)]
pub struct MeshBuilder {
    id: String,
    category: String,
    description: String,
    coord_space: CoordSpace,
    nodes: Vec<MeshNode>,
    parts: Vec<MeshPart>,
    animations: Vec<AnimationClip>,
    options: MeshImportOptions,
    textures: Vec<Vec<u8>>,
    large_textures: Vec<Vec<u8>>,
    huge_textures: Vec<Vec<u8>>,
    materials: Vec<MeshMaterial>,
    skin: Option<MeshSkin>,
    generate_tangents: bool,
    bounds: MeshBounds,
}

impl MeshAsset {
    /// A [`MeshBuilder`] for a mesh called `id`.
    pub fn builder(id: impl Into<String>) -> MeshBuilder {
        MeshBuilder::new(id)
    }
}

impl MeshBuilder {
    /// A builder with the defaults: category `"general"`, coordinates in Manifold's Z-up space,
    /// no nodes, parts, clips, layers, materials or skin, and
    /// [`MeshImportOptions::scale`]`(1.0)` (authored units are cells; grounded and centred).
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            category: "general".into(),
            description: "3D Mesh Asset".into(),
            coord_space: CoordSpace::ManifoldZUp,
            nodes: Vec::new(),
            parts: Vec::new(),
            animations: Vec::new(),
            options: MeshImportOptions::scale(1.0),
            textures: Vec::new(),
            large_textures: Vec::new(),
            huge_textures: Vec::new(),
            materials: Vec::new(),
            skin: None,
            generate_tangents: false,
            bounds: MeshBounds::Animation,
        }
    }

    pub fn category(mut self, category: impl Into<String>) -> Self {
        self.category = category.into();
        self
    }

    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// The space the vertices, nodes and inverse bind matrices are written in.
    pub fn coord_space(mut self, coord_space: CoordSpace) -> Self {
        self.coord_space = coord_space;
        self
    }

    /// Sizing, origin and texture options ([`MeshImportOptions`]).
    pub fn options(mut self, options: MeshImportOptions) -> Self {
        self.options = options;
        self
    }

    /// Shortcut for `options(MeshImportOptions::target_height(height))`: scaled to `height` cells
    /// and grounded.
    pub fn target_height(self, height: f32) -> Self {
        self.options(MeshImportOptions::target_height(height))
    }

    /// Measure the sizing bounds over the rest pose only ([`MeshBounds::RestPose`]): one pose
    /// instead of up to 256 per clip. Right for a mesh whose clips stay near its rest pose, or
    /// whose options (`scale(k).keep_origin()`) use the bounds only for
    /// [`MeshAsset::target_height`]; motion outside the rest pose's box is then not accounted for
    /// in the scale, the grounding or `target_height`. A glTF export does not record this choice, so
    /// importing the exported file measures over the animation again.
    pub fn rest_pose_bounds(self) -> Self {
        self.sizing_bounds(MeshBounds::RestPose)
    }

    /// Which poses the sizing bounds are measured over ([`MeshBounds::Animation`] by default).
    pub fn sizing_bounds(mut self, bounds: MeshBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Replace the node list. A node's `children` need not be filled: they are rebuilt from the
    /// parents.
    pub fn nodes(mut self, nodes: Vec<MeshNode>) -> Self {
        self.nodes = nodes;
        self
    }

    /// Append a node and return its index (for [`super::PartBuilder::new`], a child's `parent`,
    /// an [`super::AnimChannel`] or a [`super::Skin`]'s joints).
    pub fn add_node(&mut self, node: MeshNode) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Replace the part list.
    pub fn parts(mut self, parts: Vec<MeshPart>) -> Self {
        self.parts = parts;
        self
    }

    /// Append a part and return its index (the index of its entry in [`MeshSkin::parts`]).
    pub fn add_part(&mut self, part: MeshPart) -> usize {
        self.parts.push(part);
        self.parts.len() - 1
    }

    /// Replace the clip list. Clip 0 is the default clip.
    pub fn animations(mut self, animations: Vec<AnimationClip>) -> Self {
        self.animations = animations;
        self
    }

    /// Append a clip and return its index.
    pub fn add_animation(&mut self, clip: AnimationClip) -> usize {
        self.animations.push(clip);
        self.animations.len() - 1
    }

    /// Replace the `256x256` RGBA8 layers; layer `i` is named by the word `i`.
    pub fn textures(mut self, textures: Vec<Vec<u8>>) -> Self {
        self.textures = textures;
        self
    }

    /// Replace the `1024x1024` RGBA8 layers; layer `i` is named by the word
    /// `i | MESH_TEX_LARGE_BIT`.
    pub fn large_textures(mut self, large: Vec<Vec<u8>>) -> Self {
        self.large_textures = large;
        self
    }

    /// Replace the `2048x2048` RGBA8 layers; layer `i` is named by the word
    /// `i | MESH_TEX_HUGE_BITS`.
    pub fn huge_textures(mut self, huge: Vec<Vec<u8>>) -> Self {
        self.huge_textures = huge;
        self
    }

    /// Append a `256x256` RGBA8 layer and return its layer word (for
    /// [`super::PartBuilder::set_texture`] or a [`MeshMaterial`] layer field).
    pub fn add_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        check_layer_bytes(&self.id, MeshTexClass::Standard, self.textures.len(), rgba.len())?;
        self.textures.push(rgba);
        Ok(MeshTexClass::Standard.word((self.textures.len() - 1) as u32))
    }

    /// Append a `1024x1024` RGBA8 layer and return its layer word (its index with
    /// [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] set).
    pub fn add_large_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        check_layer_bytes(&self.id, MeshTexClass::Large, self.large_textures.len(), rgba.len())?;
        self.large_textures.push(rgba);
        Ok(MeshTexClass::Large.word((self.large_textures.len() - 1) as u32))
    }

    /// Append a `2048x2048` RGBA8 layer and return its layer word (its index with
    /// [`crate::mesh_texture::MESH_TEX_HUGE_BITS`] set).
    pub fn add_huge_texture(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        check_layer_bytes(&self.id, MeshTexClass::Huge, self.huge_textures.len(), rgba.len())?;
        self.huge_textures.push(rgba);
        Ok(MeshTexClass::Huge.word((self.huge_textures.len() - 1) as u32))
    }

    /// Replace the material list; `PartSurface::material` names entry `i` as `i + 1`.
    pub fn materials(mut self, materials: Vec<MeshMaterial>) -> Self {
        self.materials = materials;
        self
    }

    /// Append a material and return the value for [`super::PartSurface::material`] (1-based).
    /// More than 65 535 materials is an error at [`MeshBuilder::build`].
    pub fn add_material(&mut self, material: MeshMaterial) -> u16 {
        self.materials.push(material);
        u16::try_from(self.materials.len()).unwrap_or(u16::MAX)
    }

    /// Skinning data: one [`MeshSkin::parts`] entry per part, in the parts' order.
    pub fn skin(mut self, skin: MeshSkin) -> Self {
        self.skin = Some(skin);
        self
    }

    /// With `true`, [`MeshBuilder::build`] generates tangents
    /// ([`crate::tangents::generate_part_tangents`]) for every part that has none and whose
    /// material has a normal map. Off by default.
    pub fn generate_tangents(mut self, generate: bool) -> Self {
        self.generate_tangents = generate;
        self
    }

    /// Check the inputs and build the mesh: sized and grounded by the options, with its rest BVH.
    ///
    /// Errors (each names the mesh and the part, vertex, triangle, material, node or clip):
    /// - a layer with the wrong number of bytes for its class;
    /// - a triangle index outside its part's vertices;
    /// - a triangle or material layer word that names no layer of the mesh, in a class the mesh
    ///   has layers of (a class without own layers may name registry layers from
    ///   `AssetRegistry::add_texture_layer`, and a word made with [`crate::shared_layer`] names a
    ///   registry layer in any class; `add_mesh` checks both), or a reserved word;
    /// - a part's `surface.material` above the number of materials, or tangents that are neither
    ///   empty nor one per vertex;
    /// - a non-finite vertex position, normal, texture coordinate, colour or tangent, and
    ///   everything [`MeshAsset::validate`] and [`MeshAsset::with_skin`] refuse.
    pub fn build(self) -> Result<MeshAsset, String> {
        let id = self.id;
        if self.materials.len() > usize::from(u16::MAX) {
            return Err(format!("mesh '{id}': {} materials (at most 65535)", self.materials.len()));
        }
        for (class, layers) in [
            (MeshTexClass::Standard, &self.textures),
            (MeshTexClass::Large, &self.large_textures),
            (MeshTexClass::Huge, &self.huge_textures),
        ] {
            for (i, layer) in layers.iter().enumerate() {
                check_layer_bytes(&id, class, i, layer.len())?;
            }
        }
        let own = [self.textures.len(), self.large_textures.len(), self.huge_textures.len()];
        let check_word = |word: u32, what: &dyn Fn() -> String| -> Result<(), String> {
            // A shared word names a registry layer whatever the mesh owns; `add_mesh` checks it.
            if word == NO_MESH_TEX || is_shared_layer(word) {
                return Ok(());
            }
            let Some(class) = mesh_tex_class(word) else {
                return Err(format!("mesh '{id}': {} has the reserved layer word {word:#010x}", what()));
            };
            let (count, name) = match class {
                MeshTexClass::Standard => (own[0], "256x256"),
                MeshTexClass::Large => (own[1], "1024x1024"),
                MeshTexClass::Huge => (own[2], "2048x2048"),
            };
            let index = mesh_tex_index(word) as usize;
            if count > 0 && index >= count {
                return Err(format!(
                    "mesh '{id}': {} names {name} layer {index}, but the mesh has {count} such layer(s)",
                    what()
                ));
            }
            Ok(())
        };
        for (mi, m) in self.materials.iter().enumerate() {
            for (word, slot) in [
                (m.base_layer, "base_layer"),
                (m.normal_layer, "normal_layer"),
                (m.orm_layer, "orm_layer"),
                (m.emissive_layer, "emissive_layer"),
            ] {
                check_word(word, &|| format!("material {} ('{}') {slot}", mi + 1, m.name))?;
            }
        }
        for (pi, part) in self.parts.iter().enumerate() {
            let n = part.vertices.len();
            if usize::from(part.surface.material) > self.materials.len() {
                return Err(format!(
                    "mesh '{id}': part {pi} names material {} but the mesh has {} material(s)",
                    part.surface.material,
                    self.materials.len()
                ));
            }
            if !part.surface.tangents.is_empty() && part.surface.tangents.len() != n {
                return Err(format!(
                    "mesh '{id}': part {pi} has {} tangents for {n} vertices (none, or one per vertex)",
                    part.surface.tangents.len()
                ));
            }
            for (vi, v) in part.vertices.iter().enumerate() {
                let what = if !v.normal.iter().all(|x| x.is_finite()) {
                    "normal"
                } else if !v.uv.iter().all(|x| x.is_finite()) {
                    "texture coordinate"
                } else if !v.color.iter().all(|x| x.is_finite()) {
                    "colour"
                } else if part.surface.tangents.get(vi).is_some_and(|t| !t.iter().all(|x| x.is_finite())) {
                    "tangent"
                } else {
                    continue;
                };
                return Err(format!("mesh '{id}': part {pi} vertex {vi} has a non-finite {what}"));
            }
            for (ti, tri) in part.tris.iter().enumerate() {
                if let Some(bad) = tri.indices.iter().find(|&&i| i as usize >= n) {
                    return Err(format!(
                        "mesh '{id}': part {pi} triangle {ti} names vertex {bad} but the part has {n} vertices"
                    ));
                }
                check_word(tri.tex_layer, &|| format!("part {pi} triangle {ti}"))?;
            }
        }

        let mut mesh = MeshAsset::assemble(
            id,
            self.category,
            self.description,
            self.coord_space,
            self.nodes,
            self.parts,
            self.animations,
            self.textures,
            self.options,
        );
        mesh.large_textures = self.large_textures.into_iter().map(Arc::from).collect();
        mesh.huge_textures = self.huge_textures.into_iter().map(Arc::from).collect();
        mesh.materials = self.materials;
        mesh.sizing_bounds = self.bounds;
        if let Some(skin) = self.skin {
            mesh.check_skin(&skin, true)?;
            mesh.skin = Some(skin);
        }
        mesh.validate_source()?;
        mesh.validate_rest_pose()?;
        if self.generate_tangents {
            for pi in 0..mesh.parts.len() {
                let part = &mesh.parts[pi];
                let has_normal_map = part
                    .surface
                    .material
                    .checked_sub(1)
                    .and_then(|i| mesh.materials.get(usize::from(i)))
                    .is_some_and(|m| m.normal_layer != NO_MESH_TEX);
                if has_normal_map && part.surface.tangents.is_empty() {
                    let tangents = crate::tangents::generate_part_tangents(part);
                    mesh.parts[pi].surface.tangents = tangents;
                }
            }
        }
        mesh.compute_normalization();
        mesh.validate_norm()?;
        mesh.rest_bvh = mesh.compute_rest_bvh();
        Ok(mesh)
    }
}

fn check_layer_bytes(id: &str, class: MeshTexClass, index: usize, bytes: usize) -> Result<(), String> {
    let (expected, name) = match class {
        MeshTexClass::Standard => (MESH_TEX_BYTES, "256x256"),
        MeshTexClass::Large => (LARGE_MESH_TEX_BYTES, "1024x1024"),
        MeshTexClass::Huge => (HUGE_MESH_TEX_BYTES, "2048x2048"),
    };
    if bytes != expected {
        return Err(format!(
            "mesh '{id}': {name} texture layer {index} must be {name} RGBA8 ({expected} bytes), got {bytes} bytes"
        ));
    }
    Ok(())
}
