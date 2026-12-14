//! glTF 2.0 / `.glb` importer.
//!
//! Malformed or hostile files return `Err`, never panic and never allocate without bound: every
//! accessor is checked (element count limit, stride, range inside its buffer view and buffer,
//! matching attribute counts, no sparse data) before it is read, animation samplers must have as
//! many outputs as inputs (three per input for `CUBICSPLINE`) with finite, non-decreasing times,
//! the node hierarchy is walked iteratively, images are decoded with dimension and memory limits,
//! and the total triangle, node, image and clip counts are capped (see [`ImportLimits`]). Any
//! panic left inside the `gltf` crate on input it does not validate is caught and reported as an
//! error.
//!
//! What is imported: the nodes of the default scene (or of the first scene; all nodes when the file
//! has no scene) with their hierarchy and TRS / matrix transforms; triangle, triangle-strip and
//! triangle-fan primitives (point and line primitives are skipped; a file with only those is an
//! error); per-vertex colour times `baseColorFactor` (both linear in glTF; averaged per triangle
//! and stored sRGB-encoded like every albedo in the engine, alpha kept); per-vertex normals
//! (smooth shading; a primitive without normals is flat-shaded) and texture coordinates (not
//! wrapped, so tiling survives); roughness, metallic, emission (`emissiveFactor` x
//! `KHR_materials_emissive_strength`) and `alphaMode` (`MASK` cuts out below `alphaCutoff`,
//! `BLEND` is treated as `MASK` at 0.5) per material; the base-colour texture (sRGB, on the
//! texture-coordinate set it names) as a `256x256` RGBA8 layer, or with
//! [`MeshImportOptions::texture_size`] 1024 and an image larger than 256 on a side as a
//! `1024x1024` large layer (larger images are reduced with an area filter, smaller ones enlarged
//! nearest-neighbour); skins (4 influences per vertex via `JOINTS_0` / `WEIGHTS_0`, up to
//! [`ImportLimits::max_joints`] joints per skin, node transform of a skinned mesh ignored as glTF
//! requires, repairs and ignored influence sets listed in [`crate::MeshSkin::notes`]); and every
//! animation clip with its name and interpolation mode.
//!
//! Not imported: morph targets, cameras, lights, normal / occlusion / metallic-roughness textures,
//! `KHR_texture_transform`.
//!
//! The importer is a sequence of readers (`read_nodes`, `read_materials`, ...) over one `ImportCx`;
//! see `import_inner`.

use crate::bvh::{MESH_TEX_SIZE, NO_MESH_TEX};
use crate::gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, Interpolation, MAX_SKIN_INFLUENCES, MeshAsset,
    MeshImportOptions, MeshNode, MeshPart, MeshSkin, MeshVertex, PartSkin, PartSurface, Skin, StaticTri,
};
use crate::math::{MAT4_IDENTITY, Mat4, linear_to_srgb, pack_rgba_f32, pack_rough_emit};
use crate::mesh_texture::{LARGE_MESH_TEX_SIZE, MESH_TEX_LARGE_BIT, resample_rgba_box};
use gltf::mesh::Mode;
use std::path::Path;

/// Resource limits applied while importing a glTF file.
#[derive(Clone, Copy, Debug)]
pub struct ImportLimits {
    /// Maximum elements in any accessor (vertices, indices, keyframes).
    pub max_accessor_elements: usize,
    /// Maximum triangles in the whole model.
    pub max_triangles: usize,
    /// Maximum nodes.
    pub max_nodes: usize,
    /// Maximum base-colour images decoded.
    pub max_images: usize,
    /// Maximum image width and height in pixels.
    pub max_image_dimension: u32,
    /// Maximum bytes the image decoder may allocate for one image.
    pub max_image_alloc: u64,
    /// Maximum animation clips.
    pub max_animations: usize,
    /// Maximum joints in one skin.
    pub max_joints: usize,
}

impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_accessor_elements: 4_000_000,
            max_triangles: 2_000_000,
            max_nodes: 100_000,
            max_images: 64,
            max_image_dimension: 8192,
            max_image_alloc: 256 << 20,
            max_animations: 256,
            max_joints: 256,
        }
    }
}

/// Import a `.glb` / `.gltf` from memory. External file references are not allowed (embed them
/// or use [`load_gltf_path`]). Texture layers are kept in [`MeshAsset::textures`].
pub fn load_gltf_bytes(id: impl Into<String>, bytes: &[u8], target_height: f32) -> Result<MeshAsset, String> {
    load_gltf_bytes_with_options(id, bytes, &MeshImportOptions::target_height(target_height))
}

/// Like [`load_gltf_bytes`], with explicit sizing and origin options (see [`MeshImportOptions`]).
pub fn load_gltf_bytes_with_options(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
) -> Result<MeshAsset, String> {
    import_guarded(id.into(), bytes, None, options, &ImportLimits::default())
        .map_err(|e| format!("failed to import glTF bytes: {e}"))
}

/// Import a `.glb` / `.gltf` file; relative buffer and image URIs resolve next to the file.
pub fn load_gltf_path(id: impl Into<String>, path: &Path, target_height: f32) -> Result<MeshAsset, String> {
    load_gltf_path_with_options(id, path, &MeshImportOptions::target_height(target_height))
}

/// Like [`load_gltf_path`], with explicit sizing and origin options (see [`MeshImportOptions`]).
pub fn load_gltf_path_with_options(
    id: impl Into<String>,
    path: &Path,
    options: &MeshImportOptions,
) -> Result<MeshAsset, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    import_guarded(id.into(), &bytes, Some(base), options, &ImportLimits::default())
        .map_err(|e| format!("failed to import glTF '{}': {e}", path.display()))
}

/// Import with explicit [`ImportLimits`].
pub fn load_gltf_bytes_with_limits(
    id: impl Into<String>,
    bytes: &[u8],
    target_height: f32,
    limits: &ImportLimits,
) -> Result<MeshAsset, String> {
    import_guarded(id.into(), bytes, None, &MeshImportOptions::target_height(target_height), limits)
}

/// Import with explicit options and [`ImportLimits`].
pub fn load_gltf_bytes_with_options_and_limits(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<MeshAsset, String> {
    import_guarded(id.into(), bytes, None, options, limits)
}

/// Legacy entry point: like [`load_gltf_bytes`], and also appends the mesh's texture layers to
/// `textures` and sets [`MeshAsset::tex_base`] to where they start.
pub fn load_gltf_from_bytes(
    id: impl Into<String>,
    bytes: &[u8],
    target_height: f32,
    textures: &mut Vec<Vec<u8>>,
) -> Result<MeshAsset, String> {
    let mut asset = load_gltf_bytes(id, bytes, target_height)?;
    asset.tex_base = textures.len() as u32;
    asset.rest_bvh = asset.compute_rest_bvh();
    textures.extend(asset.textures.iter().cloned());
    Ok(asset)
}

/// Legacy entry point: like [`load_gltf_path`], plus the texture-list behaviour of
/// [`load_gltf_from_bytes`].
pub fn load_gltf_from_path(
    id: impl Into<String>,
    path: &Path,
    target_height: f32,
    textures: &mut Vec<Vec<u8>>,
) -> Result<MeshAsset, String> {
    let mut asset = load_gltf_path(id, path, target_height)?;
    asset.tex_base = textures.len() as u32;
    asset.rest_bvh = asset.compute_rest_bvh();
    textures.extend(asset.textures.iter().cloned());
    Ok(asset)
}

fn import_guarded(
    id: String,
    bytes: &[u8],
    base: Option<&Path>,
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<MeshAsset, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| import_inner(id, bytes, base, options, limits))) {
        Ok(r) => r,
        Err(_) => Err("malformed glTF (the glTF reader rejected the file's data layout)".into()),
    }
}

/// Validate an accessor before any reader touches it.
fn check_accessor(
    acc: &gltf::Accessor<'_>,
    buffers: &[gltf::buffer::Data],
    max: usize,
    what: &str,
) -> Result<usize, String> {
    let count = acc.count();
    if count == 0 {
        return Err(format!("{what} accessor #{} is empty", acc.index()));
    }
    if count > max {
        return Err(format!("{what} accessor #{} has {count} elements (limit {max})", acc.index()));
    }
    if acc.sparse().is_some() {
        return Err(format!("{what} accessor #{} uses sparse storage, which is not supported", acc.index()));
    }
    let view = acc.view().ok_or_else(|| format!("{what} accessor #{} has no bufferView", acc.index()))?;
    let elem = acc.size();
    let stride = view.stride().unwrap_or(elem);
    if elem == 0 || stride < elem {
        return Err(format!(
            "{what} accessor #{} has byteStride {stride} smaller than its {elem}-byte element",
            acc.index()
        ));
    }
    let bad = || format!("{what} accessor #{} reaches past the end of its bufferView", acc.index());
    let need = stride
        .checked_mul(count - 1)
        .and_then(|v| v.checked_add(elem))
        .and_then(|v| v.checked_add(acc.offset()))
        .ok_or_else(bad)?;
    if need > view.length() {
        return Err(bad());
    }
    let view_end = view
        .offset()
        .checked_add(view.length())
        .ok_or_else(|| format!("bufferView #{} is out of range", view.index()))?;
    let buf_len = buffers.get(view.buffer().index()).map(|d| d.0.len()).unwrap_or(0);
    if view_end > buf_len {
        return Err(format!("bufferView #{} reaches past the end of buffer #{}", view.index(), view.buffer().index()));
    }
    Ok(count)
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        let v = val(c).ok_or("invalid base64 data URI")?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Bytes of image `index` (embedded view, data URI, or file next to the glTF).
fn image_bytes(
    doc: &gltf::Document,
    index: usize,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    limits: &ImportLimits,
) -> Result<Vec<u8>, String> {
    let ji = doc.as_json().images.get(index).ok_or_else(|| format!("image #{index} does not exist"))?;
    if let Some(bv) = &ji.buffer_view {
        let view = doc.views().nth(bv.value()).ok_or_else(|| format!("image #{index} names a missing bufferView"))?;
        let data =
            buffers.get(view.buffer().index()).ok_or_else(|| format!("image #{index} names a missing buffer"))?;
        let start = view.offset();
        let end = start.checked_add(view.length()).ok_or("image bufferView out of range")?;
        return data
            .0
            .get(start..end)
            .map(|s| s.to_vec())
            .ok_or_else(|| format!("image #{index} reaches past the end of its buffer"));
    }
    let uri = ji.uri.as_deref().ok_or_else(|| format!("image #{index} has neither a uri nor a bufferView"))?;
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(";base64,")
            .ok_or_else(|| format!("image #{index}: only base64 data URIs are supported"))?;
        return base64_decode(b64);
    }
    let base = base.ok_or_else(|| {
        format!("image #{index} references the external file '{uri}', which in-memory import cannot read")
    })?;
    let rel = percent_decode(uri);
    let rel_path = Path::new(&rel);
    if rel.contains("://") || rel_path.is_absolute() || rel_path.has_root() {
        return Err(format!("image #{index}: only relative file URIs are supported ('{uri}')"));
    }
    let path = base.join(rel_path);
    let meta = std::fs::metadata(&path).map_err(|e| format!("image '{}': {e}", path.display()))?;
    if meta.len() > limits.max_image_alloc {
        return Err(format!("image '{}' is larger than {} bytes", path.display(), limits.max_image_alloc));
    }
    std::fs::read(&path).map_err(|e| format!("image '{}': {e}", path.display()))
}

/// Decode (PNG or JPEG, any bit depth or channel count) and resample to `256x256` RGBA8.
#[cfg(test)]
fn decode_image_256(bytes: &[u8], limits: &ImportLimits) -> Result<Vec<u8>, String> {
    decode_image(bytes, limits, false).map(|(rgba, _)| rgba)
}

/// Decode (PNG or JPEG, any bit depth or channel count) into a square RGBA8 layer: `1024x1024`
/// when `large` is allowed and the image is larger than 256 on a side, else `256x256`. Larger
/// images are reduced with an area (box) filter. Returns the layer and whether it is large.
fn decode_image(bytes: &[u8], limits: &ImportLimits, large: bool) -> Result<(Vec<u8>, bool), String> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("image format: {e}"))?;
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(limits.max_image_dimension);
    lim.max_image_height = Some(limits.max_image_dimension);
    lim.max_alloc = Some(limits.max_image_alloc);
    reader.limits(lim);
    let img = reader.decode().map_err(|e| format!("image decode: {e}"))?.to_rgba8();
    let is_large = large && img.width().max(img.height()) > MESH_TEX_SIZE;
    let side = if is_large { LARGE_MESH_TEX_SIZE } else { MESH_TEX_SIZE };
    Ok((resample_rgba_box(img.width(), img.height(), img.as_raw(), side), is_large))
}

/// Nearest-neighbour resample of an RGBA8 image to `256x256` (identity for `256x256` input).
/// The importer itself reduces images with an area filter ([`resample_rgba_box`]).
pub fn resample_rgba_256(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let dst = MESH_TEX_SIZE as usize;
    let mut out = vec![255u8; dst * dst * 4];
    let sw = w.max(1) as usize;
    let sh = h.max(1) as usize;
    if rgba.len() < sw * sh * 4 {
        return out;
    }
    for y in 0..dst {
        let sy = (y * sh / dst).min(sh - 1);
        for x in 0..dst {
            let sx = (x * sw / dst).min(sw - 1);
            let si = (sy * sw + sx) * 4;
            let di = (y * dst + x) * 4;
            out[di..di + 4].copy_from_slice(&rgba[si..si + 4]);
        }
    }
    out
}

/// What every reader of one import shares. Readers take `&mut ImportCx` so a later reader can
/// record things without changing any signature.
struct ImportCx<'a> {
    doc: &'a gltf::Document,
    buffers: &'a [gltf::buffer::Data],
    base: Option<&'a Path>,
    options: &'a MeshImportOptions,
    limits: &'a ImportLimits,
    /// Node `i` is reachable from the displayed scene (all nodes when the file has no scene).
    in_scene: Vec<bool>,
    /// Triangles of the primitives read so far, against `limits.max_triangles`.
    tri_total: usize,
    // Reserved for the import report field.
}

impl<'a> ImportCx<'a> {
    fn new(
        doc: &'a gltf::Document,
        buffers: &'a [gltf::buffer::Data],
        base: Option<&'a Path>,
        options: &'a MeshImportOptions,
        limits: &'a ImportLimits,
    ) -> Self {
        let node_total = doc.nodes().len();
        let scene = doc.default_scene().or_else(|| doc.scenes().next());
        let mut in_scene = vec![scene.is_none(); node_total];
        if let Some(sc) = scene {
            let mut stack: Vec<usize> = sc.nodes().map(|n| n.index()).collect();
            while let Some(i) = stack.pop() {
                if i >= node_total || in_scene[i] {
                    continue;
                }
                in_scene[i] = true;
                if let Some(n) = doc.nodes().nth(i) {
                    stack.extend(n.children().map(|c| c.index()));
                }
            }
        }
        Self {
            doc,
            buffers,
            base,
            options,
            limits,
            in_scene,
            tri_total: 0,
            // Reserved for the import report initialiser.
        }
    }
}

/// Skin import state threaded through the readers separately from [`ImportCx`].
#[derive(Debug, Default)]
struct SkinImport {
    skins: Vec<Skin>,
    /// Map from glTF skin index to local index in `skins`.
    by_gltf_index: Vec<Option<usize>>,
    /// One entry per pushed `MeshPart`, in part order.
    part_skins: Vec<Option<PartSkin>>,
    /// Repairs and ignored attributes, one line per event in file order.
    notes: Vec<String>,
}

/// One glTF material as the importer uses it.
#[derive(Clone, Debug, PartialEq)]
struct ImportedMaterial {
    base_color_factor: [f32; 4],
    roughness: f32,
    metallic: f32,
    /// 0 = opaque; `MASK`: `alphaCutoff` (0.5 when absent); `BLEND`: 0.5.
    alpha_cutoff: f32,
    /// Largest component of `emissiveFactor` x `KHR_materials_emissive_strength` (1 when absent).
    emit: f32,
    /// Base-colour texture: (glTF image index, texture-coordinate set).
    base_color: Option<(usize, u32)>,
}

impl ImportedMaterial {
    fn from_gltf(material: &gltf::Material<'_>) -> Self {
        let pbr = material.pbr_metallic_roughness();
        let alpha_cutoff = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => 0.0,
            gltf::material::AlphaMode::Mask => material.alpha_cutoff().unwrap_or(0.5),
            gltf::material::AlphaMode::Blend => 0.5,
        };
        let ev = material.emissive_factor();
        let emit = ev[0].max(ev[1]).max(ev[2]) * material.emissive_strength().unwrap_or(1.0);
        let base_color = pbr.base_color_texture().map(|info| (info.texture().source().index(), info.tex_coord()));
        Self {
            base_color_factor: pbr.base_color_factor(),
            roughness: pbr.roughness_factor(),
            metallic: pbr.metallic_factor(),
            alpha_cutoff,
            emit,
            base_color,
        }
    }

    /// glTF's default material (factors 1, roughness 1, metallic 1, opaque, no emission, no
    /// texture): `gltf::Material::default` is crate-private, so the values are written out and
    /// checked by unit test against `from_gltf(&prim.material())`.
    fn gltf_default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            roughness: 1.0,
            metallic: 1.0,
            alpha_cutoff: 0.0,
            emit: 0.0,
            base_color: None,
        }
    }
}

/// Every document material (index = glTF material index) and the glTF default material.
struct ImportedMaterials {
    list: Vec<ImportedMaterial>,
    default: ImportedMaterial,
}

impl ImportedMaterials {
    /// The material of `prim`: `list[i]` for material index `i` (indexing so an impossible index
    /// panics into `import_guarded`'s error, as `Primitive::material` does), else `default`.
    fn of(&self, prim: &gltf::Primitive<'_>) -> &ImportedMaterial {
        match prim.material().index() {
            Some(i) => &self.list[i],
            None => &self.default,
        }
    }
}

/// Decoded texture layers and where each used glTF image went.
struct ImportedImages {
    textures: Vec<Vec<u8>>,
    large_textures: Vec<Vec<u8>>,
    /// Sorted, deduplicated glTF image indices that were decoded.
    used: Vec<usize>,
    /// Their layer values (a `textures` index, or a `large_textures` index | `MESH_TEX_LARGE_BIT`).
    layers: Vec<u32>,
}

impl ImportedImages {
    fn layer_of_image(&self, img: usize) -> Option<u32> {
        self.used.binary_search(&img).ok().map(|i| self.layers[i])
    }
}

/// What `read_primitive` made of one primitive.
enum PrimitiveRead {
    Part(MeshPart),
    NoTriangles,
    SkippedMode(&'static str),
}

/// `POSITION`, `NORMAL`, the base texture's `TEXCOORD` set and `COLOR_0`, read and length-checked.
struct BaseAttributes {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
}

fn import_inner(
    id: String,
    bytes: &[u8],
    base: Option<&Path>,
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<MeshAsset, String> {
    let gltf::Gltf { document: doc, blob } = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    check_document_limits(&doc, limits)?;
    let buffers = gltf::import_buffers(&doc, base, blob).map_err(|e| e.to_string())?;
    let mut cx = ImportCx::new(&doc, &buffers, base, options, limits);
    let nodes = read_nodes(&mut cx);
    let mut skins = read_skins(&mut cx)?;
    let mut materials = read_materials(&mut cx);
    let mut images = read_base_color_images(&mut cx, &materials)?;
    read_material_maps(&mut cx, &mut materials, &mut images)?;
    let parts = read_primitives(&mut cx, &materials, &images, &mut skins)?;
    let clips = read_animations(&mut cx)?;
    let mut asset = MeshAsset::finish_full_with_options(
        id,
        "general",
        "3D Mesh Asset",
        CoordSpace::GltfYUp,
        nodes,
        parts,
        clips,
        images.textures,
        *options,
    )
    .with_large_textures(images.large_textures);
    finish_materials(&mut cx, &materials, &mut asset)?;
    let asset = finish_skins(&mut cx, skins, asset)?;
    Ok(asset)
}

fn check_document_limits(doc: &gltf::Document, limits: &ImportLimits) -> Result<(), String> {
    let node_total = doc.nodes().len();
    if node_total > limits.max_nodes {
        return Err(format!("{node_total} nodes (limit {})", limits.max_nodes));
    }
    if doc.animations().len() > limits.max_animations {
        return Err(format!("{} animations (limit {})", doc.animations().len(), limits.max_animations));
    }
    Ok(())
}

fn read_nodes(cx: &mut ImportCx<'_>) -> Vec<MeshNode> {
    let mut nodes: Vec<MeshNode> = cx
        .doc
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            let base_matrix = match n.transform() {
                gltf::scene::Transform::Matrix { matrix } => Some(matrix),
                gltf::scene::Transform::Decomposed { .. } => None,
            };
            MeshNode {
                name: n.name().unwrap_or("node").to_string(),
                parent: None,
                children: Vec::new(),
                base_matrix,
                translation: t,
                rotation: r,
                scale: s,
            }
        })
        .collect();
    for n in cx.doc.nodes() {
        for ch in n.children() {
            if ch.index() < nodes.len() && ch.index() != n.index() {
                nodes[ch.index()].parent = Some(n.index());
            }
        }
    }
    nodes
}

/// The skins of in-scene nodes (joint nodes, inverse bind matrices), read before the primitives so
/// their `JOINTS_0` / `WEIGHTS_0` can be checked against them.
fn read_skins(cx: &mut ImportCx<'_>) -> Result<SkinImport, String> {
    let mut used: Vec<usize> = Vec::new();
    for node in cx.doc.nodes() {
        if !cx.in_scene[node.index()] || node.mesh().is_none() {
            continue;
        }
        if let Some(skin) = node.skin() {
            used.push(skin.index());
        }
    }
    used.sort_unstable();
    used.dedup();
    let mut out = SkinImport {
        skins: Vec::with_capacity(used.len()),
        by_gltf_index: vec![None; cx.doc.skins().len()],
        part_skins: Vec::new(),
        notes: Vec::new(),
    };
    let node_total = cx.doc.nodes().len();
    for &gltf_idx in &used {
        let gskin = cx.doc.skins().nth(gltf_idx).ok_or_else(|| format!("skin #{gltf_idx} does not exist"))?;
        let name = gskin.name().map(str::to_string).unwrap_or_else(|| format!("skin{gltf_idx}"));
        let joints: Vec<usize> = gskin.joints().map(|n| n.index()).collect();
        if joints.is_empty() {
            return Err(format!("skin '{name}' has no joints"));
        }
        if joints.len() > cx.limits.max_joints {
            return Err(format!("skin '{name}' has {} joints (limit {})", joints.len(), cx.limits.max_joints));
        }
        for &jn in &joints {
            if jn >= node_total {
                return Err(format!("skin '{name}' references out-of-range joint node {jn}"));
            }
        }
        let inverse_bind: Vec<Mat4> = match gskin.inverse_bind_matrices() {
            Some(acc) => {
                let count = check_accessor(&acc, cx.buffers, cx.limits.max_accessor_elements, "inverseBindMatrices")?;
                if acc.data_type() != gltf::accessor::DataType::F32
                    || acc.dimensions() != gltf::accessor::Dimensions::Mat4
                {
                    return Err(format!("skin '{name}': inverseBindMatrices must be float MAT4"));
                }
                if count < joints.len() {
                    return Err(format!(
                        "skin '{name}': inverseBindMatrices has {count} matrices but skin has {} joints",
                        joints.len()
                    ));
                }
                let reader = gskin.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
                let mats: Vec<Mat4> = reader
                    .read_inverse_bind_matrices()
                    .ok_or_else(|| format!("skin '{name}': failed to read inverseBindMatrices"))?
                    .take(joints.len())
                    .collect();
                if mats.len() != joints.len() {
                    return Err(format!(
                        "skin '{name}': inverseBindMatrices yielded {} matrices for {} joints",
                        mats.len(),
                        joints.len()
                    ));
                }
                if mats.iter().any(|m| !m.iter().flatten().all(|v| v.is_finite())) {
                    return Err(format!("skin '{name}': inverseBindMatrices contains a non-finite value"));
                }
                mats
            }
            None => vec![MAT4_IDENTITY; joints.len()],
        };
        let local_idx = out.skins.len();
        out.skins.push(Skin { name, joints, inverse_bind });
        out.by_gltf_index[gltf_idx] = Some(local_idx);
    }
    Ok(out)
}

fn read_materials(cx: &mut ImportCx<'_>) -> ImportedMaterials {
    let list = cx.doc.materials().map(|m| ImportedMaterial::from_gltf(&m)).collect();
    ImportedMaterials { list, default: ImportedMaterial::gltf_default() }
}

fn read_base_color_images(cx: &mut ImportCx<'_>, materials: &ImportedMaterials) -> Result<ImportedImages, String> {
    let mut used: Vec<usize> = Vec::new();
    for node in cx.doc.nodes().filter(|n| cx.in_scene[n.index()]) {
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                if let Some((img, _)) = materials.of(&prim).base_color {
                    used.push(img);
                }
            }
        }
    }
    used.sort_unstable();
    used.dedup();
    if used.len() > cx.limits.max_images {
        return Err(format!("{} textures (limit {})", used.len(), cx.limits.max_images));
    }
    let mut textures: Vec<Vec<u8>> = Vec::with_capacity(used.len());
    let mut large_textures: Vec<Vec<u8>> = Vec::new();
    // Layer value of each used image: an index into `textures`, or into `large_textures` with
    // MESH_TEX_LARGE_BIT set.
    let mut layers: Vec<u32> = Vec::with_capacity(used.len());
    for &img in &used {
        let raw = image_bytes(cx.doc, img, cx.buffers, cx.base, cx.limits)?;
        let (rgba, is_large) = decode_image(&raw, cx.limits, cx.options.wants_large_textures())
            .map_err(|e| format!("image #{img}: {e}"))?;
        if is_large {
            layers.push(large_textures.len() as u32 | MESH_TEX_LARGE_BIT);
            large_textures.push(rgba);
        } else {
            layers.push(textures.len() as u32);
            textures.push(rgba);
        }
    }
    Ok(ImportedImages { textures, large_textures, used, layers })
}

/// Normal, occlusion, metallic-roughness and emissive maps and their transforms (not read yet).
fn read_material_maps(
    _cx: &mut ImportCx<'_>,
    _materials: &mut ImportedMaterials,
    _images: &mut ImportedImages,
) -> Result<(), String> {
    Ok(())
}

fn read_primitives(
    cx: &mut ImportCx<'_>,
    materials: &ImportedMaterials,
    images: &ImportedImages,
    skins: &mut SkinImport,
) -> Result<Vec<MeshPart>, String> {
    let mut parts = Vec::new();
    let mut skipped_modes: Vec<&'static str> = Vec::new();
    for node in cx.doc.nodes() {
        if !cx.in_scene[node.index()] {
            continue;
        }
        let Some(mesh) = node.mesh() else { continue };
        for prim in mesh.primitives() {
            let material = materials.of(&prim);
            match read_primitive(cx, &node, &mesh, &prim, material, images, skins)? {
                PrimitiveRead::Part(part) => parts.push(part),
                PrimitiveRead::NoTriangles => {}
                PrimitiveRead::SkippedMode(name) => skipped_modes.push(name),
            }
        }
    }
    if parts.is_empty() {
        return Err(if skipped_modes.is_empty() {
            "glTF contained zero triangle primitives".into()
        } else {
            format!(
                "glTF contained only {} primitives, which cannot be ray traced (triangles, strips and fans are supported)",
                skipped_modes.join("/")
            )
        });
    }
    Ok(parts)
}

fn read_primitive(
    cx: &mut ImportCx<'_>,
    node: &gltf::Node<'_>,
    mesh: &gltf::Mesh<'_>,
    prim: &gltf::Primitive<'_>,
    material: &ImportedMaterial,
    images: &ImportedImages,
    skins: &mut SkinImport,
) -> Result<PrimitiveRead, String> {
    let mode = prim.mode();
    if !matches!(mode, Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan) {
        return Ok(PrimitiveRead::SkippedMode(match mode {
            Mode::Points => "POINTS",
            Mode::Lines => "LINES",
            Mode::LineLoop => "LINE_LOOP",
            _ => "LINE_STRIP",
        }));
    }
    let pos_acc = prim
        .get(&gltf::Semantic::Positions)
        .ok_or_else(|| format!("mesh '{}' has a primitive without POSITION", mesh.name().unwrap_or("?")))?;
    let vcount = check_accessor(&pos_acc, cx.buffers, cx.limits.max_accessor_elements, "POSITION")?;

    let tc_set = material.base_color.map(|(_, tc)| tc).unwrap_or(0);
    let attrs = read_base_attributes(cx, prim, tc_set, vcount)?;

    let factor = material.base_color_factor;
    let rough = material.roughness;
    let metallic = material.metallic;
    let alpha_cutoff = material.alpha_cutoff;
    let emit = material.emit;
    let tex_layer = material.base_color.and_then(|(img, _)| images.layer_of_image(img)).unwrap_or(NO_MESH_TEX);

    let vertices: Vec<MeshVertex> = (0..attrs.positions.len())
        .map(|i| MeshVertex {
            pos: attrs.positions[i],
            normal: attrs.normals[i],
            uv: attrs.uvs[i],
            color: [
                attrs.colors[i][0] * factor[0],
                attrs.colors[i][1] * factor[1],
                attrs.colors[i][2] * factor[2],
                attrs.colors[i][3] * factor[3],
            ],
        })
        .collect();

    let raw_indices: Vec<u32> = match prim.indices() {
        Some(acc) => {
            check_accessor(&acc, cx.buffers, cx.limits.max_accessor_elements, "indices")?;
            let reader = prim.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
            reader.read_indices().ok_or("unsupported index type")?.into_u32().collect()
        }
        None => (0..attrs.positions.len() as u32).collect(),
    };
    let tri_indices: Vec<[u32; 3]> = match mode {
        Mode::TriangleStrip => (0..raw_indices.len().saturating_sub(2))
            .map(|i| {
                if i % 2 == 0 {
                    [raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]]
                } else {
                    [raw_indices[i + 1], raw_indices[i], raw_indices[i + 2]]
                }
            })
            .collect(),
        Mode::TriangleFan => (1..raw_indices.len().saturating_sub(1))
            .map(|i| [raw_indices[0], raw_indices[i], raw_indices[i + 1]])
            .collect(),
        _ => raw_indices.as_chunks::<3>().0.to_vec(),
    };
    cx.tri_total += tri_indices.len();
    if cx.tri_total > cx.limits.max_triangles {
        return Err(format!("more than {} triangles", cx.limits.max_triangles));
    }

    let mut tris = Vec::with_capacity(tri_indices.len());
    for idx in tri_indices {
        let [i0, i1, i2] = idx.map(|i| i as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let avg = |c: usize| (vertices[i0].color[c] + vertices[i1].color[c] + vertices[i2].color[c]) / 3.0;
        // glTF colours are linear; the engine stores albedo sRGB-encoded (decoded once
        // in the resolve pass, like textures and procedural materials).
        let enc = |c: usize| linear_to_srgb(avg(c));
        tris.push(StaticTri {
            indices: idx,
            tex_layer,
            rgba: pack_rgba_f32([enc(0), enc(1), enc(2), avg(3)]),
            rough_emit: pack_rough_emit(rough, emit),
            metallic,
            alpha_cutoff,
        });
    }
    if tris.is_empty() {
        return Ok(PrimitiveRead::NoTriangles);
    }
    let mut part = MeshPart { node_idx: node.index(), vertices, tris, surface: PartSurface::default() };
    read_surface_attributes(cx, node, prim, material, &mut part)?;
    read_skin_attributes(cx, node, prim, &part, skins)?;
    Ok(PrimitiveRead::Part(part))
}

fn read_base_attributes(
    cx: &mut ImportCx<'_>,
    prim: &gltf::Primitive<'_>,
    tc_set: u32,
    vcount: usize,
) -> Result<BaseAttributes, String> {
    for (sem, what) in [
        (gltf::Semantic::Normals, "NORMAL"),
        (gltf::Semantic::TexCoords(tc_set), "TEXCOORD"),
        (gltf::Semantic::Colors(0), "COLOR_0"),
    ] {
        if let Some(acc) = prim.get(&sem) {
            let n = check_accessor(&acc, cx.buffers, cx.limits.max_accessor_elements, what)?;
            if n != vcount {
                return Err(format!("{what} has {n} elements but POSITION has {vcount}"));
            }
        }
    }

    let reader = prim.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
    let positions: Vec<[f32; 3]> = reader.read_positions().ok_or("POSITION must be float VEC3")?.collect();
    let normals: Vec<[f32; 3]> = match prim.get(&gltf::Semantic::Normals) {
        Some(_) => reader.read_normals().ok_or("NORMAL must be float VEC3")?.collect(),
        None => vec![[0.0; 3]; positions.len()],
    };
    let uvs: Vec<[f32; 2]> = match prim.get(&gltf::Semantic::TexCoords(tc_set)) {
        Some(_) => reader.read_tex_coords(tc_set).ok_or("unsupported TEXCOORD type")?.into_f32().collect(),
        None => vec![[0.0; 2]; positions.len()],
    };
    let colors: Vec<[f32; 4]> = match prim.get(&gltf::Semantic::Colors(0)) {
        Some(_) => reader.read_colors(0).ok_or("unsupported COLOR_0 type")?.into_rgba_f32().collect(),
        None => vec![[1.0; 4]; positions.len()],
    };
    if normals.len() != positions.len() || uvs.len() != positions.len() || colors.len() != positions.len() {
        return Err("vertex attribute arrays have different lengths".into());
    }
    Ok(BaseAttributes { positions, normals, uvs, colors })
}

/// Tangents, the second texture-coordinate set and texture transforms, into `part.surface` (not
/// read yet: a primitive keeps its base attributes only).
fn read_surface_attributes(
    _cx: &mut ImportCx<'_>,
    _node: &gltf::Node<'_>,
    _prim: &gltf::Primitive<'_>,
    _material: &ImportedMaterial,
    _part: &mut MeshPart,
) -> Result<(), String> {
    Ok(())
}

/// `JOINTS_0` and `WEIGHTS_0` of the part's primitive, recorded in `skins` (one entry per call, so
/// entries stay in part order).
fn read_skin_attributes(
    cx: &mut ImportCx<'_>,
    node: &gltf::Node<'_>,
    prim: &gltf::Primitive<'_>,
    part: &MeshPart,
    skins: &mut SkinImport,
) -> Result<(), String> {
    let mesh_name = node.mesh().and_then(|m| m.name()).unwrap_or("?");
    let prim_idx = prim.index();
    let local_skin = node.skin().and_then(|s| skins.by_gltf_index.get(s.index()).copied().flatten());
    let joints0_acc = prim.get(&gltf::Semantic::Joints(0));
    let weights0_acc = prim.get(&gltf::Semantic::Weights(0));

    let Some(skin_idx) = local_skin else {
        if joints0_acc.is_some() || weights0_acc.is_some() {
            skins.notes.push(format!(
                "mesh '{mesh_name}' primitive {prim_idx}: JOINTS_0/WEIGHTS_0 on a node without a skin: drawn rigid"
            ));
        }
        skins.part_skins.push(None);
        return Ok(());
    };
    let (Some(j_acc), Some(w_acc)) = (joints0_acc, weights0_acc) else {
        skins.notes.push(format!(
            "mesh '{mesh_name}' primitive {prim_idx}: has a skin but no JOINTS_0/WEIGHTS_0: drawn rigid"
        ));
        skins.part_skins.push(None);
        return Ok(());
    };

    let vcount = part.vertices.len();
    let nj = check_accessor(&j_acc, cx.buffers, cx.limits.max_accessor_elements, "JOINTS_0")?;
    if nj != vcount {
        return Err(format!("JOINTS_0 has {nj} elements but POSITION has {vcount}"));
    }
    let nw = check_accessor(&w_acc, cx.buffers, cx.limits.max_accessor_elements, "WEIGHTS_0")?;
    if nw != vcount {
        return Err(format!("WEIGHTS_0 has {nw} elements but POSITION has {vcount}"));
    }

    if !matches!(j_acc.data_type(), gltf::accessor::DataType::U8 | gltf::accessor::DataType::U16)
        || j_acc.dimensions() != gltf::accessor::Dimensions::Vec4
    {
        return Err(format!("mesh '{mesh_name}' primitive {prim_idx}: JOINTS_0 must be unsigned byte or short VEC4"));
    }
    let w_type_ok = w_acc.dimensions() == gltf::accessor::Dimensions::Vec4
        && (w_acc.data_type() == gltf::accessor::DataType::F32
            || (matches!(w_acc.data_type(), gltf::accessor::DataType::U8 | gltf::accessor::DataType::U16)
                && w_acc.normalized()));
    if !w_type_ok {
        return Err(format!(
            "mesh '{mesh_name}' primitive {prim_idx}: WEIGHTS_0 must be float VEC4 or normalized unsigned byte/short VEC4"
        ));
    }

    let reader = prim.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
    let mut joints: Vec<[u16; 4]> = reader.read_joints(0).ok_or("unsupported JOINTS_0 type")?.into_u16().collect();
    let mut weights: Vec<[f32; 4]> = reader.read_weights(0).ok_or("unsupported WEIGHTS_0 type")?.into_f32().collect();
    if joints.len() != vcount || weights.len() != vcount {
        return Err("JOINTS_0/WEIGHTS_0 lengths do not match POSITION".into());
    }

    let skin_name = skins.skins[skin_idx].name.clone();
    let njoints = skins.skins[skin_idx].joints.len();
    let mut zero_sum_count = 0usize;
    let mut renorm_count = 0usize;
    for (js, ws) in joints.iter_mut().zip(weights.iter_mut()) {
        for w in ws.iter_mut() {
            if !w.is_finite() || *w < 0.0 {
                *w = 0.0;
            }
        }
        let s = ws[0] + ws[1] + ws[2] + ws[3];
        if s <= 1.0e-6 {
            *ws = [1.0, 0.0, 0.0, 0.0];
            zero_sum_count += 1;
        } else if (s - 1.0).abs() > 1.0e-5 {
            let inv = 1.0 / s;
            for w in ws.iter_mut() {
                *w *= inv;
            }
            renorm_count += 1;
        }
        for k in 0..MAX_SKIN_INFLUENCES {
            if ws[k] != 0.0 {
                if (js[k] as usize) >= njoints {
                    return Err(format!(
                        "mesh '{mesh_name}': JOINTS_0 names joint {} but skin '{skin_name}' has {njoints} joints",
                        js[k]
                    ));
                }
            } else {
                js[k] = 0;
            }
        }
    }

    if prim.get(&gltf::Semantic::Joints(1)).is_some() || prim.get(&gltf::Semantic::Weights(1)).is_some() {
        skins.notes.push(format!(
            "mesh '{mesh_name}' primitive {prim_idx}: more than 4 influences: JOINTS_1/WEIGHTS_1 ignored"
        ));
    }
    if zero_sum_count > 0 {
        skins.notes.push(format!(
            "mesh '{mesh_name}' primitive {prim_idx}: {zero_sum_count} vertices had weights summing to 0 and follow their first joint"
        ));
    }
    if renorm_count > 0 {
        skins
            .notes
            .push(format!("mesh '{mesh_name}' primitive {prim_idx}: {renorm_count} vertices had weights renormalised"));
    }

    skins.part_skins.push(Some(PartSkin { skin: skin_idx, joints, weights }));
    Ok(())
}

fn read_animations(cx: &mut ImportCx<'_>) -> Result<Vec<AnimationClip>, String> {
    let mut clips = Vec::new();
    for anim in cx.doc.animations() {
        let mut duration = 0.0f32;
        let mut channels = Vec::new();
        for ch in anim.channels() {
            let node_idx = ch.target().node().index();
            let sampler = ch.sampler();
            let n_in =
                check_accessor(&sampler.input(), cx.buffers, cx.limits.max_accessor_elements, "animation input")?;
            let n_out =
                check_accessor(&sampler.output(), cx.buffers, cx.limits.max_accessor_elements, "animation output")?;
            let interpolation = match sampler.interpolation() {
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };
            if matches!(ch.target().property(), gltf::animation::Property::MorphTargetWeights) {
                continue;
            }
            let per_key = if interpolation == Interpolation::CubicSpline { 3 } else { 1 };
            if n_out != n_in * per_key {
                return Err(format!(
                    "animation '{}' sampler has {n_in} keyframes but {n_out} output values ({} expected for {})",
                    anim.name().unwrap_or(""),
                    n_in * per_key,
                    interpolation.as_gltf_str()
                ));
            }
            let reader = ch.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
            let times: Vec<f32> = reader.read_inputs().ok_or("animation input must be float")?.collect();
            if times.iter().any(|t| !t.is_finite() || *t < 0.0) || times.windows(2).any(|w| w[1] < w[0]) {
                return Err(format!("animation '{}' has invalid keyframe times", anim.name().unwrap_or("")));
            }
            let values = match reader.read_outputs().ok_or("unsupported animation output type")? {
                gltf::animation::util::ReadOutputs::Translations(it) => ChannelValues::Translation(it.collect()),
                gltf::animation::util::ReadOutputs::Rotations(it) => ChannelValues::Rotation(it.into_f32().collect()),
                gltf::animation::util::ReadOutputs::Scales(it) => ChannelValues::Scale(it.collect()),
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            let channel = AnimChannel { node_idx, times, values, interpolation };
            if !channel.is_well_formed() {
                return Err("animation channel value count does not match its keyframes".into());
            }
            if let Some(&last) = channel.times.last() {
                duration = duration.max(last);
            }
            channels.push(channel);
        }
        clips.push(AnimationClip::named(anim.name().unwrap_or(""), duration, channels));
    }
    Ok(clips)
}

/// Builds the mesh's material table from `materials` (not yet: materials live in per-triangle
/// values).
fn finish_materials(
    _cx: &mut ImportCx<'_>,
    _materials: &ImportedMaterials,
    _asset: &mut MeshAsset,
) -> Result<(), String> {
    Ok(())
}

/// Attaches the skins and per-part skin data to the finished mesh.
fn finish_skins(_cx: &mut ImportCx<'_>, skins: SkinImport, asset: MeshAsset) -> Result<MeshAsset, String> {
    if skins.part_skins.iter().any(Option::is_some) || !skins.notes.is_empty() {
        asset.with_skin(MeshSkin { skins: skins.skins, parts: skins.part_skins, notes: skins.notes })
    } else {
        Ok(asset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf_mesh::FALLBACK_TARGET_HEIGHT;
    use serde_json::{Value, json};

    fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut j = serde_json::to_vec(json).unwrap();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let mut b = bin.to_vec();
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
        let total = 12 + 8 + j.len() + 8 + b.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&b);
        out
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    /// One triangle: bufferView 0 = 3 positions (36 bytes), view 1 = 3 normals (36 bytes).
    fn triangle_doc(normal_count: usize, extra: Value) -> (Value, Vec<u8>) {
        let mut bin = floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        bin.extend(floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
        bin.extend(floats(&[0.0, 1.0, 2.0])); // times (view 2)
        bin.extend(floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0])); // 2 translations (view 3)
        let mut doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 } }] }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 72, "byteLength": 12 },
                { "buffer": 0, "byteOffset": 84, "byteLength": 24 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                  "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": normal_count, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0] },
                { "bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC3" }
            ]
        });
        if let Value::Object(map) = extra {
            for (k, v) in map {
                doc[k] = v;
            }
        }
        (doc, bin)
    }

    /// Non-indexed triangle list from glTF (Y-up) positions, in one node at the origin.
    fn tris_glb(positions: &[[f32; 3]]) -> Vec<u8> {
        let flat: Vec<f32> = positions.iter().flatten().copied().collect();
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let bin = floats(&flat);
        let doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": positions.len(),
                            "type": "VEC3", "min": lo, "max": hi }]
        });
        glb(&doc, &bin)
    }

    /// A 2 cm tall, 1 cm wide card standing on the authored origin (Y-up, metres).
    fn shell_glb() -> Vec<u8> {
        let (w, h) = (0.005, 0.02);
        tris_glb(&[
            [-w, 0.0, 0.0],
            [w, 0.0, 0.0],
            [w, h, 0.0],
            [-w, 0.0, 0.0],
            [w, h, 0.0],
            [-w, h, 0.0],
        ])
    }

    /// A unit card off the origin: authored x 2..3, y 0.5..1.5, z = -1 (Y-up). Its first vertex,
    /// (2, 0.5, -1), is the marker.
    const MARKER: [f32; 3] = [2.0, 0.5, -1.0];
    fn offset_card_glb() -> Vec<u8> {
        tris_glb(&[
            MARKER,
            [3.0, 0.5, -1.0],
            [3.0, 1.5, 0.0],
            MARKER,
            [3.0, 1.5, 0.0],
            [2.0, 1.5, 0.0],
        ])
    }

    /// Height of the rest pose from its vertices (the BVH bounds are padded by 1e-5).
    fn height(m: &MeshAsset) -> f32 {
        let z: Vec<f32> = vertices(m).iter().map(|v| v[2]).collect();
        z.iter().copied().fold(f32::MIN, f32::max) - z.iter().copied().fold(f32::MAX, f32::min)
    }

    /// Lowest and highest vertex coordinates of the rest pose.
    fn bounds(m: &MeshAsset) -> ([f32; 3], [f32; 3]) {
        let v = vertices(m);
        (
            std::array::from_fn(|k| v.iter().map(|p| p[k]).fold(f32::MAX, f32::min)),
            std::array::from_fn(|k| v.iter().map(|p| p[k]).fold(f32::MIN, f32::max)),
        )
    }

    /// Every vertex of the rest pose, in local engine space.
    fn vertices(m: &MeshAsset) -> Vec<[f32; 3]> {
        let mut v = Vec::new();
        for t in &m.rest_bvh.tris {
            v.push(t.v0);
            v.push(std::array::from_fn(|k| t.v0[k] + t.e1[k]));
            v.push(std::array::from_fn(|k| t.v0[k] + t.e2[k]));
        }
        v
    }

    fn has_vertex(m: &MeshAsset, p: [f32; 3]) -> bool {
        vertices(m).iter().any(|v| (0..3).all(|k| (v[k] - p[k]).abs() < 1e-5))
    }

    #[test]
    fn small_target_heights_are_not_inflated() {
        // (Sizing measures the triangle bounds, which are padded by 1e-5: 0.1% on 2 cm.)
        let m = load_gltf_bytes("shell", &shell_glb(), 0.01).unwrap();
        assert!((height(&m) - 0.01).abs() < 2e-5, "height {}", height(&m));
        // Only a height that is not a positive number falls back.
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let m = load_gltf_bytes("shell", &shell_glb(), bad).unwrap();
            assert!((height(&m) - FALLBACK_TARGET_HEIGHT).abs() < 1e-4, "{bad}: height {}", height(&m));
        }
    }

    #[test]
    fn real_scale_turns_metres_into_cells() {
        let m = load_gltf_bytes_with_options("shell", &shell_glb(), &MeshImportOptions::real_scale()).unwrap();
        assert!((height(&m) - 0.01).abs() < 1e-7, "a 2 cm shell is 0.01 cells tall, got {}", height(&m));
        assert!((m.target_height - 0.01).abs() < 2e-5, "{}", m.target_height);
        assert_eq!(m.norm_scale, 0.5);
        // Explicit scale: authored units times the factor.
        let m = load_gltf_bytes_with_options("shell", &shell_glb(), &MeshImportOptions::scale(10.0)).unwrap();
        assert!((height(&m) - 0.2).abs() < 1e-6, "{}", height(&m));
        // Still grounded and centred by default.
        let (lo, hi) = bounds(&m);
        assert!(lo[2].abs() < 2e-4 && (lo[1] + hi[1]).abs() < 1e-6, "{lo:?} {hi:?}");
    }

    #[test]
    fn authored_origin_keeps_a_marker_vertex_at_its_mapped_position() {
        let opts = MeshImportOptions::real_scale().keep_origin();
        let m = load_gltf_bytes_with_options("card", &offset_card_glb(), &opts).unwrap();
        assert_eq!(m.norm_offset, [0.0; 3]);
        // Y-up (x, y, z) metres -> Z-up (z, x, y) / 2.
        let want = [-0.5, 1.0, 0.25];
        let got = m.authored_to_local(MARKER);
        assert!((0..3).all(|k| (got[k] - want[k]).abs() < 1e-6), "{got:?}");
        assert!(has_vertex(&m, want), "marker not at {want:?}: {:?}", vertices(&m));
        // The model is not grounded: it floats where it was authored.
        assert_eq!(bounds(&m).0[2], 0.25);
        // The mapping is exact for the default import too, and inverts.
        for opts in [
            MeshImportOptions::target_height(0.5),
            MeshImportOptions::scale(3.0).keep_origin(),
        ] {
            let m = load_gltf_bytes_with_options("card", &offset_card_glb(), &opts).unwrap();
            let p = m.authored_to_local(MARKER);
            assert!(has_vertex(&m, p), "{opts:?}: {p:?} is not a vertex");
            let back = m.local_to_authored(p);
            assert!((0..3).all(|k| (back[k] - MARKER[k]).abs() < 1e-5), "{back:?}");
            let d = m.authored_dir_to_local([0.0, 1.0, 0.0]);
            assert_eq!(d, [0.0, 0.0, 1.0], "glTF up is engine up");
        }
    }

    #[test]
    fn the_default_import_is_unchanged() {
        // Authored Y-up bounds x 2..3, y 0.5..1.5, z -1..0 are Z-up x -1..0, y 2..3, z 0.5..1.5:
        // scaled by 0.5 / 1 and moved by (0.5, -2.5, -0.5) to sit centred on the floor.
        // (The measured bounds carry the 1e-5 triangle padding.)
        let m = load_gltf_bytes("card", &offset_card_glb(), 0.5).unwrap();
        assert_eq!(m.import, MeshImportOptions::target_height(0.5));
        assert_eq!(m.target_height, 0.5);
        let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 2e-5);
        assert!((m.norm_scale - 0.5).abs() < 2e-5, "{}", m.norm_scale);
        assert!(near(m.norm_offset, [0.5, -2.5, -0.5]), "{:?}", m.norm_offset);
        let (lo, hi) = bounds(&m);
        assert!(near(lo, [-0.25, -0.25, 0.0]) && near(hi, [0.25, 0.25, 0.5]), "{lo:?} {hi:?}");
        // The marker (authored x 2, y 0.5, z -1) is the low corner.
        let p = m.authored_to_local(MARKER);
        assert!(near(p, [-0.25, -0.25, 0.0]) && has_vertex(&m, p), "{p:?}");
    }

    #[test]
    fn well_formed_triangle_imports() {
        let (doc, bin) = triangle_doc(3, json!({}));
        let m = load_gltf_bytes("tri", &glb(&doc, &bin), 1.0).expect("valid file");
        assert_eq!(m.rest_bvh.tris.len(), 1);
    }

    #[test]
    fn linear_colour_factors_are_stored_srgb_and_alpha_modes_become_cutoffs() {
        let mesh = |material: Value| {
            json!({
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 }, "material": 0 }] }],
                "materials": [material],
            })
        };
        let import = |extra: Value| {
            let (doc, bin) = triangle_doc(3, extra);
            load_gltf_bytes("m", &glb(&doc, &bin), 1.0).expect("valid file").rest_bvh.tris[0]
        };
        // Linear 0.2 grey is sRGB 124/255; alpha 0.9 stays linear.
        let t = import(mesh(json!({
            "pbrMetallicRoughness": { "baseColorFactor": [0.2, 0.2, 0.2, 0.9], "metallicFactor": 0.6 },
            "alphaMode": "MASK", "alphaCutoff": 0.3
        })));
        let c = crate::math::unpack_rgba8(t.rgba);
        assert_eq!((c[0] * 255.0).round() as u32, 124, "{c:?}");
        assert!((c[3] - 0.9).abs() < 1.0 / 255.0, "{c:?}");
        let (metal, cut) = crate::math::unpack_tri_material(t.material);
        assert!((metal - 0.6).abs() < 0.01 && (cut - 0.3).abs() < 0.01, "{metal} {cut}");
        let blend = import(mesh(json!({ "alphaMode": "BLEND" })));
        assert!((crate::math::unpack_tri_material(blend.material).1 - 0.5).abs() < 0.01);
        let opaque = import(mesh(json!({})));
        assert_eq!(crate::math::unpack_tri_material(opaque.material).1, 0.0);
    }

    #[test]
    fn short_attribute_accessor_is_an_error_not_a_panic() {
        let (doc, bin) = triangle_doc(2, json!({}));
        let err = load_gltf_bytes("bad", &glb(&doc, &bin), 1.0).unwrap_err();
        assert!(err.contains("NORMAL"), "{err}");
    }

    #[test]
    fn short_animation_output_is_an_error_not_a_panic() {
        let (doc, bin) = triangle_doc(
            3,
            json!({
                "animations": [{
                    "samplers": [{ "input": 2, "output": 3 }],
                    "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
                }]
            }),
        );
        let err = load_gltf_bytes("bad_anim", &glb(&doc, &bin), 1.0).unwrap_err();
        assert!(err.contains("keyframes"), "{err}");
    }

    #[test]
    fn hostile_accessors_are_rejected_without_huge_allocations() {
        // Element count far beyond the data, stride smaller than an element, and no bufferView.
        for acc in [
            json!({ "bufferView": 1, "componentType": 5126, "count": 4_000_000_000u64, "type": "VEC3" }),
            json!({ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "byteOffset": 32 }),
            json!({ "componentType": 5126, "count": 3_000_000_000u64, "type": "VEC3" }),
        ] {
            let (mut doc, bin) = triangle_doc(3, json!({}));
            doc["accessors"][1] = acc;
            assert!(load_gltf_bytes("hostile", &glb(&doc, &bin), 1.0).is_err());
        }
        let (mut doc, bin) = triangle_doc(3, json!({}));
        doc["bufferViews"][1]["byteStride"] = json!(4);
        assert!(load_gltf_bytes("stride", &glb(&doc, &bin), 1.0).is_err());
        let (mut doc, bin) = triangle_doc(3, json!({}));
        doc["bufferViews"][1]["byteLength"] = json!(1_000_000);
        assert!(load_gltf_bytes("view", &glb(&doc, &bin), 1.0).is_err());
    }

    #[test]
    fn image_without_source_and_line_only_files_are_errors() {
        let (doc, bin) = triangle_doc(
            3,
            json!({
                "images": [{}],
                "textures": [{ "source": 0 }],
                "materials": [{ "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }]
            }),
        );
        let mut doc = doc;
        doc["meshes"][0]["primitives"][0]["material"] = json!(0);
        assert!(load_gltf_bytes("noimg", &glb(&doc, &bin), 1.0).is_err());

        let (mut doc, bin) = triangle_doc(3, json!({}));
        doc["meshes"][0]["primitives"][0]["mode"] = json!(1);
        let err = load_gltf_bytes("lines", &glb(&doc, &bin), 1.0).unwrap_err();
        assert!(err.contains("LINES"), "{err}");
    }

    #[test]
    fn triangle_strips_and_fans_are_triangulated() {
        for mode in [5, 6] {
            let (mut doc, bin) = triangle_doc(3, json!({}));
            doc["meshes"][0]["primitives"][0]["mode"] = json!(mode);
            let m = load_gltf_bytes("strip", &glb(&doc, &bin), 1.0).unwrap();
            assert_eq!(m.rest_bvh.tris.len(), 1);
        }
    }

    #[test]
    fn grey_and_16_bit_png_textures_decode() {
        for (color, depth) in [
            (png::ColorType::Grayscale, png::BitDepth::Eight),
            (png::ColorType::Rgba, png::BitDepth::Sixteen),
        ] {
            let mut buf = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut buf, 4, 4);
                enc.set_color(color);
                enc.set_depth(depth);
                let n = 16 * color.samples() * if depth == png::BitDepth::Sixteen { 2 } else { 1 };
                enc.write_header().unwrap().write_image_data(&vec![100u8; n]).unwrap();
            }
            let rgba = decode_image_256(&buf, &ImportLimits::default()).unwrap();
            assert_eq!(rgba.len(), 256 * 256 * 4);
            assert_eq!(rgba[0], 100);
        }
    }

    #[test]
    fn default_material_matches_the_gltf_crate() {
        let (doc, bin) = triangle_doc(3, json!({}));
        let bytes = glb(&doc, &bin);
        let gltf::Gltf { document, .. } = gltf::Gltf::from_slice(&bytes).unwrap();
        let prim = document.meshes().next().unwrap().primitives().next().unwrap();
        assert_eq!(prim.material().index(), None);
        assert_eq!(ImportedMaterial::from_gltf(&prim.material()), ImportedMaterial::gltf_default());
    }
}
