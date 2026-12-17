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
//! error); per-vertex colour times `baseColorFactor` (both linear in glTF; when colours vary
//! inside a triangle and the material's UVs lie in `0..1` without overlapping differently coloured
//! triangles, baked into a copy of the base-colour texture layer with linear-light multiplication
//! and clamped gutter dilation, leaving the triangle tint white; otherwise averaged per triangle
//! and stored sRGB-encoded like every albedo in the engine, alpha kept, with the reason recorded
//! in the import report); per-vertex normals
//! (smooth shading; a primitive without normals is flat-shaded), texture coordinates (not wrapped,
//! so tiling survives, with one `KHR_texture_transform` per material baked into the vertex UVs)
//! and vertex tangents (`TANGENT`, kept where a material keeps a normal map without a rotating or
//! mirroring UV transform, otherwise generated with the MikkTSpace-equivalent generator whenever
//! a normal map and UVs are present); roughness, metallic, full linear RGB emission (`emissiveFactor` x
//! `KHR_materials_emissive_strength`), `doubleSided` and `alphaMode` (`MASK` cuts out below
//! `alphaCutoff`, `BLEND` is treated as `MASK` at 0.5) per material; core PBR textures
//! (`baseColorTexture`, `normalTexture` + `scale`, `metallicRoughnessTexture` and
//! `occlusionTexture` + `strength` packed into one ORM layer, `emissiveTexture`) as `256x256`
//! RGBA8 layers, or with [`MeshImportOptions::texture_size`] 1024 and an image larger than 256 on
//! a side as `1024x1024` large layers (colour reduced with linear-light box filter, ORM with
//! linear byte box filter, normals with vector-averaging box filter storing Toksvig mean length in
//! alpha; smaller images enlarged nearest-neighbour); skins (4 influences per vertex via
//! `JOINTS_0` / `WEIGHTS_0`, up to [`ImportLimits::max_joints`] joints per skin, node transform of
//! a skinned mesh ignored as glTF requires, repairs and ignored influence sets listed in
//! [`crate::MeshSkin::notes`]); and every animation clip with its name and interpolation mode.
//!
//! Not imported: morph targets, cameras, lights, additional UV sets beyond one per material,
//! extensions other than `KHR_materials_emissive_strength` and `KHR_texture_transform`.
//!
//! The importer is a sequence of readers (`read_nodes`, `read_materials`, ...) over one `ImportCx`;
//! see `import_inner`.

use crate::bvh::{BuiltBvh, MAX_MESH_TRIS, MESH_TEX_SIZE, NO_MESH_TEX};
use crate::gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, Interpolation, MAX_SKIN_INFLUENCES, MeshAsset,
    MeshImportOptions, MeshNode, MeshOrigin, MeshPart, MeshSizing, MeshSkin, MeshVertex, PartSkin, PartSurface, Skin,
    StaticTri, TextureSize, TriBounds,
};
use crate::math::{MAT4_IDENTITY, Mat4, linear_to_srgb, pack_rgba_f32, pack_rough_emit};
use crate::mesh_material::MeshMaterial;
use crate::mesh_texture::{
    HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE, MeshTexClass, mesh_tex_class, mesh_tex_index, resample_data_box,
    resample_normal_box, resample_rgba_box,
};
use crate::vertex_colour_bake::{BakeRefusal, bake_vertex_colours};
use gltf::mesh::Mode;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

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

/// Maximum bounding-box extent (cells) allowed for one mesh chunk before automatic splitting
/// (`R16`), staying within [`crate::MAX_INSTANCE_COPY_STEPS`] (32 portal copy steps).
pub const MAX_SPLIT_EXTENT_CELLS: f32 = 30.0;

/// Per-chunk limits applied by automatic oversized-mesh splitting (`R16`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitLimits {
    /// Maximum triangles in one split chunk (default [`MAX_MESH_TRIS`] = 524,288).
    pub max_tris_per_part: usize,
    /// Maximum bounding-box extent in cells along any axis (default [`MAX_SPLIT_EXTENT_CELLS`] = 30.0).
    pub max_extent_cells: f32,
}

impl Default for SplitLimits {
    fn default() -> Self {
        Self { max_tris_per_part: MAX_MESH_TRIS, max_extent_cells: MAX_SPLIT_EXTENT_CELLS }
    }
}

/// What an import kept, reduced, split or dropped, one line per item, in file order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImportReport {
    pub kept: Vec<String>,
    pub reduced: Vec<String>,
    /// Populated by automatic mesh splitting (`R16`).
    pub split: Vec<String>,
    pub dropped: Vec<String>,
}

impl ImportReport {
    pub fn is_empty(&self) -> bool {
        self.kept.is_empty() && self.reduced.is_empty() && self.split.is_empty() && self.dropped.is_empty()
    }

    /// `reduced`, `split` and `dropped` lines, each prefixed with its category, in that order.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.reduced.len() + self.split.len() + self.dropped.len());
        for l in &self.reduced {
            out.push(format!("reduced: {l}"));
        }
        for l in &self.split {
            out.push(format!("split: {l}"));
        }
        for l in &self.dropped {
            out.push(format!("dropped: {l}"));
        }
        out
    }

    /// Every report line (`kept: ` first, then [`ImportReport::problems`]), for printing.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.kept.len() + self.reduced.len() + self.split.len() + self.dropped.len());
        for l in &self.kept {
            out.push(format!("kept: {l}"));
        }
        out.extend(self.problems());
        out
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
    load_gltf_bytes_with_report(id, bytes, options).map(|(asset, _)| asset)
}

/// Like [`load_gltf_bytes_with_options`], also returning what was kept, reduced and dropped.
pub fn load_gltf_bytes_with_report(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
) -> Result<(MeshAsset, ImportReport), String> {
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
    load_gltf_path_with_report(id, path, options).map(|(asset, _)| asset)
}

/// Like [`load_gltf_path_with_options`], also returning what was kept, reduced and dropped.
pub fn load_gltf_path_with_report(
    id: impl Into<String>,
    path: &Path,
    options: &MeshImportOptions,
) -> Result<(MeshAsset, ImportReport), String> {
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
        .map(|(asset, _)| asset)
}

/// Import with explicit options and [`ImportLimits`].
pub fn load_gltf_bytes_with_options_and_limits(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<MeshAsset, String> {
    import_guarded(id.into(), bytes, None, options, limits).map(|(asset, _)| asset)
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
    textures.extend(asset.textures.iter().map(|t| t.to_vec()));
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
    textures.extend(asset.textures.iter().map(|t| t.to_vec()));
    Ok(asset)
}

/// Like [`load_gltf_bytes_with_report`], automatically splitting oversized meshes (exceeding
/// [`MAX_MESH_TRIS`] or [`MAX_SPLIT_EXTENT_CELLS`]) into `<id>__0`, `<id>__1`, ... chunks when
/// `options.split` is `true`, or returning an error naming the limit when `options.split` is
/// `false`. Models within limits return a single-element `Vec` with `asset.id == id`.
pub fn load_gltf_bytes_split_with_report(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
) -> Result<(Vec<MeshAsset>, ImportReport), String> {
    load_gltf_bytes_split_with_limits(id, bytes, options, &ImportLimits::default(), SplitLimits::default())
}

/// Like [`load_gltf_bytes_split_with_report`], with explicit [`ImportLimits`] and [`SplitLimits`].
pub fn load_gltf_bytes_split_with_limits(
    id: impl Into<String>,
    bytes: &[u8],
    options: &MeshImportOptions,
    limits: &ImportLimits,
    split_limits: SplitLimits,
) -> Result<(Vec<MeshAsset>, ImportReport), String> {
    import_split_guarded(id.into(), bytes, None, options, limits, split_limits)
        .map_err(|e| format!("failed to import glTF bytes: {e}"))
}

/// Like [`load_gltf_path_with_report`], automatically splitting oversized meshes into `<id>__0`,
/// `<id>__1`, ... chunks when `options.split` is `true`, or returning an error when
/// `options.split` is `false`.
pub fn load_gltf_path_split_with_report(
    id: impl Into<String>,
    path: &Path,
    options: &MeshImportOptions,
) -> Result<(Vec<MeshAsset>, ImportReport), String> {
    load_gltf_path_split_with_limits(id, path, options, &ImportLimits::default(), SplitLimits::default())
}

/// Like [`load_gltf_path_split_with_report`], with explicit [`ImportLimits`] and [`SplitLimits`].
pub fn load_gltf_path_split_with_limits(
    id: impl Into<String>,
    path: &Path,
    options: &MeshImportOptions,
    limits: &ImportLimits,
    split_limits: SplitLimits,
) -> Result<(Vec<MeshAsset>, ImportReport), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    import_split_guarded(id.into(), &bytes, Some(base), options, limits, split_limits)
        .map_err(|e| format!("failed to import glTF '{}': {e}", path.display()))
}

fn import_guarded(
    id: String,
    bytes: &[u8],
    base: Option<&Path>,
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<(MeshAsset, ImportReport), String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (mut asset, report) = import_inner_no_bvh(id, bytes, base, options, limits)?;
        if !options.split {
            let tri_bounds = asset.rest_tri_bounds_by_part();
            let (total_tris, max_ext) = mesh_tri_count_and_extent(&tri_bounds);
            if let Some(err) = oversized_error(&asset.id, total_tris, max_ext, SplitLimits::default()) {
                return Err(err);
            }
        }
        asset.rest_bvh = asset.compute_rest_bvh();
        Ok((asset, report))
    })) {
        Ok(r) => r,
        Err(_) => Err("malformed glTF (the glTF reader rejected the file's data layout)".into()),
    }
}

fn import_split_guarded(
    id: String,
    bytes: &[u8],
    base: Option<&Path>,
    options: &MeshImportOptions,
    limits: &ImportLimits,
    split_limits: SplitLimits,
) -> Result<(Vec<MeshAsset>, ImportReport), String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (mut asset, mut report) = import_inner_no_bvh(id, bytes, base, options, limits)?;
        let tri_bounds = asset.rest_tri_bounds_by_part();
        let (total_tris, max_ext) = mesh_tri_count_and_extent(&tri_bounds);
        if let Some(err) = oversized_error(&asset.id, total_tris, max_ext, split_limits) {
            if !options.split {
                return Err(err);
            }
            let chunks = split_mesh_with_bounds(asset, &tri_bounds, split_limits, Some(&mut report));
            return Ok((chunks, report));
        }
        asset.rest_bvh = asset.compute_rest_bvh();
        Ok((vec![asset], report))
    })) {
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

pub(crate) fn percent_decode(s: &str) -> String {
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

/// Decode raw PNG/JPEG image bytes into `(width, height, rgba8)` under [`ImportLimits`].
fn decode_rgba_raw(bytes: &[u8], limits: &ImportLimits) -> Result<(u32, u32, Vec<u8>), String> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("image format: {e}"))?;
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(limits.max_image_dimension);
    lim.max_image_height = Some(limits.max_image_dimension);
    lim.max_alloc = Some(limits.max_image_alloc);
    reader.limits(lim);
    let img = reader.decode().map_err(|e| format!("image decode: {e}"))?.to_rgba8();
    let (w, h) = (img.width(), img.height());
    Ok((w, h, img.into_raw()))
}

/// Role of an imported PBR image, which decides its layer-class cap under [`TextureSize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapRole {
    BaseColour,
    Normal,
    Orm,
    Emissive,
}

/// Largest layer side allowed for `role` under `size`. Cut-out base colour never exceeds `1024`.
fn class_cap(size: TextureSize, role: MapRole, cut_out: bool) -> u32 {
    match size {
        TextureSize::S256 => MESH_TEX_SIZE,
        TextureSize::S1024 => LARGE_MESH_TEX_SIZE,
        TextureSize::S2048 => {
            if role == MapRole::BaseColour && cut_out {
                LARGE_MESH_TEX_SIZE
            } else {
                HUGE_MESH_TEX_SIZE
            }
        }
        TextureSize::Auto => match role {
            MapRole::BaseColour if !cut_out => HUGE_MESH_TEX_SIZE,
            MapRole::Normal => HUGE_MESH_TEX_SIZE,
            MapRole::BaseColour | MapRole::Orm | MapRole::Emissive => LARGE_MESH_TEX_SIZE,
        },
    }
}

/// Layer class for an image whose larger side is `max_dim`, capped at `cap` (`256`, `1024`, `2048`).
fn target_class_for_dim(max_dim: u32, cap: u32) -> MeshTexClass {
    if cap >= HUGE_MESH_TEX_SIZE && max_dim > LARGE_MESH_TEX_SIZE {
        MeshTexClass::Huge
    } else if cap >= LARGE_MESH_TEX_SIZE && max_dim > MESH_TEX_SIZE {
        MeshTexClass::Large
    } else {
        MeshTexClass::Standard
    }
}

/// Decode (PNG or JPEG, any bit depth or channel count) and resample to `256x256` RGBA8.
#[cfg(test)]
fn decode_image_256(bytes: &[u8], limits: &ImportLimits) -> Result<Vec<u8>, String> {
    decode_image(bytes, limits, MESH_TEX_SIZE).map(|(rgba, _, _, _)| rgba)
}

/// Decode (PNG or JPEG, any bit depth or channel count) into a square RGBA8 layer capped at `cap`:
/// `2048` when `cap >= 2048` and the larger side `> 1024`; else `1024` when `cap >= 1024` and
/// `> 256`; else `256`. Returns `(layer, side, src_w, src_h)`.
fn decode_image(bytes: &[u8], limits: &ImportLimits, cap: u32) -> Result<(Vec<u8>, u32, u32, u32), String> {
    let (w, h, raw) = decode_rgba_raw(bytes, limits)?;
    let side = target_class_for_dim(w.max(h), cap).side();
    Ok((resample_rgba_box(w, h, &raw, side), side, w, h))
}

fn image_label(doc: &gltf::Document, index: usize) -> &str {
    let Some(ji) = doc.as_json().images.get(index) else {
        return "embedded";
    };
    if let Some(name) = ji.name.as_deref().filter(|s| !s.is_empty()) {
        return name;
    }
    if let Some(uri) = ji.uri.as_deref().filter(|s| !s.is_empty() && !s.starts_with("data:")) {
        return uri;
    }
    "embedded"
}

fn report_image_reduction(cx: &mut ImportCx<'_>, img: usize, w: u32, h: u32, side: u32, role: &str, mat_name: &str) {
    if w > side || h > side || w != h {
        let label = image_label(cx.doc, img);
        cx.report
            .reduced
            .push(format!("image #{img} '{label}' {w}x{h} stored at {side}x{side} ({role} of material '{mat_name}')"));
    }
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
    /// Import report accumulated across readers.
    report: ImportReport,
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
        Self { doc, buffers, base, options, limits, in_scene, tri_total: 0, report: ImportReport::default() }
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

#[derive(Clone, Copy, Debug, PartialEq)]
struct TexTransform {
    offset: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

impl TexTransform {
    fn non_identity(offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> Option<Self> {
        if offset == [0.0, 0.0] && rotation == 0.0 && scale == [1.0, 1.0] {
            None
        } else {
            Some(Self { offset, rotation, scale })
        }
    }

    fn preserves_tangents(self) -> bool {
        self.rotation == 0.0 && self.scale[0] > 0.0 && self.scale[1] > 0.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct UvChoice {
    set: u32,
    transform: Option<TexTransform>,
}

/// One map reference as the file gives it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MapRef {
    image: usize,
    uv: UvChoice,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ParsedMapRef {
    Valid(MapRef),
    InvalidTransform,
}

fn uv_from_info(info: &gltf::texture::Info<'_>) -> UvChoice {
    let base_tc = info.tex_coord();
    match info.texture_transform() {
        Some(tt) => UvChoice {
            set: tt.tex_coord().unwrap_or(base_tc),
            transform: TexTransform::non_identity(tt.offset(), tt.rotation(), tt.scale()),
        },
        None => UvChoice { set: base_tc, transform: None },
    }
}

fn parse_json_vec2(val: &serde_json::Value) -> Option<[f32; 2]> {
    let arr = val.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let a = arr[0].as_f64()? as f32;
    let b = arr[1].as_f64()? as f32;
    (a.is_finite() && b.is_finite()).then_some([a, b])
}

fn parse_json_vec3(val: &serde_json::Value) -> Option<[f32; 3]> {
    let arr = val.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let a = arr[0].as_f64()? as f32;
    let b = arr[1].as_f64()? as f32;
    let c = arr[2].as_f64()? as f32;
    (a.is_finite() && b.is_finite() && c.is_finite()).then_some([a, b, c])
}

/// Extract each glTF material's raw `"extensions"` JSON object directly from `.glb` or `.gltf`
/// bytes so `KHR_materials_transmission`, `KHR_materials_diffuse_transmission`, `KHR_materials_ior`,
/// and `KHR_materials_volume` are
/// read without enabling extra `gltf-json` crate features.
fn raw_material_extensions(bytes: &[u8]) -> Vec<Option<serde_json::Value>> {
    let json_slice = if bytes.len() >= 20 && &bytes[0..4] == b"glTF" && &bytes[16..20] == b"JSON" {
        let len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        match bytes.get(20..20 + len) {
            Some(s) => s,
            None => return Vec::new(),
        }
    } else {
        bytes
    };
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(json_slice) else {
        return Vec::new();
    };
    let Some(mats) = root.get("materials").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    mats.iter().map(|m| m.get("extensions").cloned()).collect()
}

fn parse_json_texture_transform(base_tc: u32, ext: Option<&serde_json::Value>) -> Option<UvChoice> {
    let Some(val) = ext else {
        return Some(UvChoice { set: base_tc, transform: None });
    };
    let map = val.as_object()?;
    let offset = match map.get("offset") {
        Some(v) => parse_json_vec2(v)?,
        None => [0.0, 0.0],
    };
    let rotation = match map.get("rotation") {
        Some(v) => {
            let r = v.as_f64()? as f32;
            if !r.is_finite() {
                return None;
            }
            r
        }
        None => 0.0,
    };
    let scale = match map.get("scale") {
        Some(v) => parse_json_vec2(v)?,
        None => [1.0, 1.0],
    };
    let set = match map.get("texCoord") {
        Some(v) => u32::try_from(v.as_u64()?).ok()?,
        None => base_tc,
    };
    Some(UvChoice { set, transform: TexTransform::non_identity(offset, rotation, scale) })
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
    /// Base-colour texture: (glTF image index, effective texture-coordinate set).
    base_color: Option<(usize, u32)>,
    name: String,
    base_uv: Option<UvChoice>,
    normal: Option<(ParsedMapRef, f32)>,
    metallic_roughness: Option<MapRef>,
    occlusion: Option<(ParsedMapRef, f32)>,
    emissive_map: Option<MapRef>,
    emissive_rgb: [f32; 3],
    double_sided: bool,
    transmission: f32,
    /// `KHR_materials_diffuse_transmission.diffuseTransmissionFactor` in `0..=1` (0 when absent).
    translucency: f32,
    ior: f32,
    thickness: f32,
    attenuation_distance: f32,
    attenuation_color: [f32; 3],
    uv: UvChoice,
    local: u16,
    mesh_material: MeshMaterial,
}

impl ImportedMaterial {
    fn from_gltf(material: &gltf::Material<'_>, raw_exts: Option<&serde_json::Value>) -> Self {
        let pbr = material.pbr_metallic_roughness();
        let ext_val = |name: &str| raw_exts.and_then(|e| e.get(name)).or_else(|| material.extension_value(name));
        let transmission = ext_val("KHR_materials_transmission")
            .and_then(|v| v.get("transmissionFactor"))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .filter(|f| f.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let translucency = ext_val("KHR_materials_diffuse_transmission")
            .and_then(|v| v.get("diffuseTransmissionFactor"))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .filter(|f| f.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let ior = ext_val("KHR_materials_ior")
            .and_then(|v| v.get("ior"))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .filter(|f| f.is_finite() && *f >= 1.0001)
            .unwrap_or(1.5);
        let vol = ext_val("KHR_materials_volume");
        let thickness = vol
            .and_then(|v| v.get("thicknessFactor"))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(0.0);
        let attenuation_distance = vol
            .and_then(|v| v.get("attenuationDistance"))
            .and_then(serde_json::Value::as_f64)
            .map(|f| f as f32)
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(f32::INFINITY);
        let attenuation_color = vol
            .and_then(|v| v.get("attenuationColor"))
            .and_then(parse_json_vec3)
            .map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)])
            .unwrap_or([1.0, 1.0, 1.0]);
        let alpha_cutoff = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => 0.0,
            gltf::material::AlphaMode::Mask => material.alpha_cutoff().unwrap_or(0.5),
            gltf::material::AlphaMode::Blend => {
                if transmission > 0.0 {
                    0.0
                } else {
                    0.5
                }
            }
        };
        let ev = material.emissive_factor();
        let es = material.emissive_strength().unwrap_or(1.0);
        let emissive_rgb = [ev[0] * es, ev[1] * es, ev[2] * es];
        let emit = emissive_rgb[0].max(emissive_rgb[1]).max(emissive_rgb[2]);
        let (base_color, base_uv) = match pbr.base_color_texture() {
            Some(info) => {
                let uv = uv_from_info(&info);
                (Some((info.texture().source().index(), uv.set)), Some(uv))
            }
            None => (None, None),
        };
        let name = match material.name() {
            Some(n) => n.to_string(),
            None => match material.index() {
                Some(i) => format!("material{i}"),
                None => String::new(),
            },
        };
        let normal = material.normal_texture().map(|nt| {
            let parsed = match parse_json_texture_transform(nt.tex_coord(), nt.extension_value("KHR_texture_transform"))
            {
                Some(uv) => ParsedMapRef::Valid(MapRef { image: nt.texture().source().index(), uv }),
                None => ParsedMapRef::InvalidTransform,
            };
            (parsed, nt.scale())
        });
        let metallic_roughness = pbr
            .metallic_roughness_texture()
            .map(|info| MapRef { image: info.texture().source().index(), uv: uv_from_info(&info) });
        let occlusion = material.occlusion_texture().map(|ot| {
            let parsed = match parse_json_texture_transform(ot.tex_coord(), ot.extension_value("KHR_texture_transform"))
            {
                Some(uv) => ParsedMapRef::Valid(MapRef { image: ot.texture().source().index(), uv }),
                None => ParsedMapRef::InvalidTransform,
            };
            (parsed, ot.strength())
        });
        let emissive_map = material
            .emissive_texture()
            .map(|info| MapRef { image: info.texture().source().index(), uv: uv_from_info(&info) });
        Self {
            base_color_factor: pbr.base_color_factor(),
            roughness: pbr.roughness_factor(),
            metallic: pbr.metallic_factor(),
            alpha_cutoff,
            emit,
            base_color,
            name,
            base_uv,
            normal,
            metallic_roughness,
            occlusion,
            emissive_map,
            emissive_rgb,
            double_sided: material.double_sided(),
            transmission,
            translucency,
            ior,
            thickness,
            attenuation_distance,
            attenuation_color,
            uv: UvChoice::default(),
            local: 0,
            mesh_material: MeshMaterial::default(),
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
            name: String::new(),
            base_uv: None,
            normal: None,
            metallic_roughness: None,
            occlusion: None,
            emissive_map: None,
            emissive_rgb: [0.0; 3],
            double_sided: false,
            transmission: 0.0,
            translucency: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_distance: f32::INFINITY,
            attenuation_color: [1.0, 1.0, 1.0],
            uv: UvChoice::default(),
            local: 0,
            mesh_material: MeshMaterial::default(),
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
    huge_textures: Vec<Vec<u8>>,
    /// Sorted, deduplicated glTF image indices that were decoded.
    used: Vec<usize>,
    /// Their layer words (`MeshTexClass::word`).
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

fn import_inner_no_bvh(
    id: String,
    bytes: &[u8],
    base: Option<&Path>,
    options: &MeshImportOptions,
    limits: &ImportLimits,
) -> Result<(MeshAsset, ImportReport), String> {
    let gltf::Gltf { document: doc, blob } = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    check_document_limits(&doc, limits)?;
    let buffers = gltf::import_buffers(&doc, base, blob).map_err(|e| e.to_string())?;
    let raw_mat_exts = raw_material_extensions(bytes);
    let mut cx = ImportCx::new(&doc, &buffers, base, options, limits);
    let nodes = read_nodes(&mut cx);
    let mut skins = read_skins(&mut cx)?;
    let mut materials = read_materials(&mut cx, &raw_mat_exts);
    let mut images = read_base_color_images(&mut cx, &materials)?;
    read_material_maps(&mut cx, &mut materials, &mut images)?;
    let parts = read_primitives(&mut cx, &materials, &images, &mut skins)?;
    let clips = read_animations(&mut cx)?;
    // Not sized yet: `finish_skins` sizes the mesh once, with its skin applied.
    let mut asset = MeshAsset::assemble(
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
    .with_large_textures(images.large_textures)
    .with_huge_textures(images.huge_textures);
    finish_materials(&mut cx, &materials, &mut asset)?;
    let asset = finish_skins(&mut cx, skins, asset)?;
    Ok((asset, cx.report))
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

fn read_materials(cx: &mut ImportCx<'_>, raw_mat_exts: &[Option<serde_json::Value>]) -> ImportedMaterials {
    for ext in cx.doc.extensions_used() {
        if !matches!(
            ext,
            "KHR_materials_emissive_strength"
                | "KHR_texture_transform"
                | "KHR_materials_transmission"
                | "KHR_materials_diffuse_transmission"
                | "KHR_materials_ior"
                | "KHR_materials_volume"
        ) {
            cx.report.dropped.push(format!("extension {ext} is not read"));
        }
    }
    let list = cx
        .doc
        .materials()
        .map(|m| {
            let exts = m.index().and_then(|i| raw_mat_exts.get(i)).and_then(Option::as_ref);
            ImportedMaterial::from_gltf(&m, exts)
        })
        .collect();
    ImportedMaterials { list, default: ImportedMaterial::gltf_default() }
}

fn read_base_color_images(cx: &mut ImportCx<'_>, materials: &ImportedMaterials) -> Result<ImportedImages, String> {
    let mut used: Vec<usize> = Vec::new();
    let mut first_mat: BTreeMap<usize, String> = BTreeMap::new();
    let mut cut_out_img: BTreeSet<usize> = BTreeSet::new();
    for node in cx.doc.nodes().filter(|n| cx.in_scene[n.index()]) {
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                let mat = materials.of(&prim);
                if let Some((img, _)) = mat.base_color {
                    used.push(img);
                    first_mat.entry(img).or_insert_with(|| mat.name.clone());
                    if mat.alpha_cutoff > 0.0 {
                        cut_out_img.insert(img);
                    }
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
    let mut huge_textures: Vec<Vec<u8>> = Vec::new();
    let mut layers: Vec<u32> = Vec::with_capacity(used.len());
    for &img in &used {
        let raw = image_bytes(cx.doc, img, cx.buffers, cx.base, cx.limits)?;
        let cap = class_cap(cx.options.texture_size, MapRole::BaseColour, cut_out_img.contains(&img));
        let (rgba, side, w, h) = decode_image(&raw, cx.limits, cap).map_err(|e| format!("image #{img}: {e}"))?;
        let mat_name = first_mat.get(&img).map(String::as_str).unwrap_or("");
        report_image_reduction(cx, img, w, h, side, "baseColorTexture", mat_name);
        match side {
            HUGE_MESH_TEX_SIZE => {
                layers.push(MeshTexClass::Huge.word(huge_textures.len() as u32));
                huge_textures.push(rgba);
            }
            LARGE_MESH_TEX_SIZE => {
                layers.push(MeshTexClass::Large.word(large_textures.len() as u32));
                large_textures.push(rgba);
            }
            _ => {
                layers.push(MeshTexClass::Standard.word(textures.len() as u32));
                textures.push(rgba);
            }
        }
    }
    Ok(ImportedImages { textures, large_textures, huge_textures, used, layers })
}

/// Normal, occlusion, metallic-roughness and emissive maps, UV-set selection, and layer packing.
fn read_material_maps(
    cx: &mut ImportCx<'_>,
    materials: &mut ImportedMaterials,
    images: &mut ImportedImages,
) -> Result<(), String> {
    let mut used_mat = vec![false; materials.list.len()];
    for node in cx.doc.nodes().filter(|n| cx.in_scene[n.index()]) {
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                if let Some(mi) = prim.material().index() {
                    used_mat[mi] = true;
                }
            }
        }
    }

    // 1. Assign local 1-based material IDs, pick each used material's single UV set + transform,
    //    and drop maps that use another UV set, another transform, or an invalid transform.
    struct KeptPlan {
        normal: Option<(usize, f32)>,
        mr: Option<usize>,
        occ: Option<(usize, f32)>,
        emissive: Option<usize>,
    }
    let mut plans: Vec<Option<KeptPlan>> = Vec::with_capacity(materials.list.len());
    let mut distinct_images: BTreeSet<usize> = images.used.iter().copied().collect();
    let mut next_local: u16 = 1;

    for (mi, mat) in materials.list.iter_mut().enumerate() {
        if !used_mat[mi] {
            plans.push(None);
            continue;
        }
        mat.local = next_local;
        next_local = next_local.saturating_add(1);

        let valid_normal = match mat.normal {
            Some((ParsedMapRef::Valid(r), scale)) => Some((r, scale)),
            Some((ParsedMapRef::InvalidTransform, _)) => {
                cx.report.dropped.push(format!(
                    "material '{}': normalTexture has an invalid KHR_texture_transform and was dropped",
                    mat.name
                ));
                None
            }
            None => None,
        };
        let valid_occ = match mat.occlusion {
            Some((ParsedMapRef::Valid(r), strength)) => Some((r, strength)),
            Some((ParsedMapRef::InvalidTransform, _)) => {
                cx.report.dropped.push(format!(
                    "material '{}': occlusionTexture has an invalid KHR_texture_transform and was dropped",
                    mat.name
                ));
                None
            }
            None => None,
        };

        let chosen_uv = mat
            .base_uv
            .or_else(|| valid_normal.map(|(r, _)| r.uv))
            .or_else(|| mat.metallic_roughness.map(|r| r.uv))
            .or_else(|| valid_occ.map(|(r, _)| r.uv))
            .or_else(|| mat.emissive_map.map(|r| r.uv))
            .unwrap_or_default();
        mat.uv = chosen_uv;

        let mut check_map = |slot: &str, mref: MapRef| -> Option<usize> {
            if mref.uv == chosen_uv {
                distinct_images.insert(mref.image);
                Some(mref.image)
            } else {
                if mref.uv.transform != chosen_uv.transform {
                    cx.report.dropped.push(format!(
                        "material '{}': {slot} uses TEXCOORD_{} with a different KHR_texture_transform; the engine samples one UV set per material",
                        mat.name, mref.uv.set
                    ));
                } else {
                    cx.report.dropped.push(format!(
                        "material '{}': {slot} uses TEXCOORD_{}; the engine samples one UV set per material",
                        mat.name, mref.uv.set
                    ));
                }
                None
            }
        };

        let normal = valid_normal.and_then(|(r, scale)| check_map("normalTexture", r).map(|img| (img, scale)));
        let mr = mat.metallic_roughness.and_then(|r| check_map("metallicRoughnessTexture", r));
        let occ = valid_occ.and_then(|(r, strength)| check_map("occlusionTexture", r).map(|img| (img, strength)));
        let emissive = mat.emissive_map.and_then(|r| check_map("emissiveTexture", r));

        plans.push(Some(KeptPlan { normal, mr, occ, emissive }));
    }

    if distinct_images.len() > cx.limits.max_images {
        return Err(format!("{} textures (limit {})", distinct_images.len(), cx.limits.max_images));
    }

    // 2. Decode, pack and deduplicate layers in ascending material index order.
    let tex_size = cx.options.texture_size;
    let normal_cap = class_cap(tex_size, MapRole::Normal, false);
    let orm_cap = class_cap(tex_size, MapRole::Orm, false);
    let emissive_cap = class_cap(tex_size, MapRole::Emissive, false);
    let from_our_exporter = cx.doc.as_json().asset.generator.as_deref() == Some("Manifold Engine glTF exporter");
    let mut normal_cache: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
    let mut orm_cache: BTreeMap<(Option<usize>, Option<usize>), (u32, u32)> = BTreeMap::new();
    let mut emissive_cache: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
    type RawImageCache = BTreeMap<usize, Result<(u32, u32, Vec<u8>), String>>;
    let mut raw_cache: RawImageCache = BTreeMap::new();

    let push_layer = |images: &mut ImportedImages, data: Vec<u8>, class: MeshTexClass| -> u32 {
        match class {
            MeshTexClass::Huge => {
                let word = MeshTexClass::Huge.word(images.huge_textures.len() as u32);
                images.huge_textures.push(data);
                word
            }
            MeshTexClass::Large => {
                let word = MeshTexClass::Large.word(images.large_textures.len() as u32);
                images.large_textures.push(data);
                word
            }
            MeshTexClass::Standard => {
                let word = MeshTexClass::Standard.word(images.textures.len() as u32);
                images.textures.push(data);
                word
            }
        }
    };

    let fetch_raw = |cache: &mut RawImageCache, cx: &ImportCx<'_>, img: usize| -> Result<(), String> {
        cache.entry(img).or_insert_with(|| {
            image_bytes(cx.doc, img, cx.buffers, cx.base, cx.limits).and_then(|raw| decode_rgba_raw(&raw, cx.limits))
        });
        match &cache[&img] {
            Ok(_) => Ok(()),
            Err(e) => Err(e.clone()),
        }
    };

    for (mat, plan_opt) in materials.list.iter_mut().zip(plans) {
        let Some(plan) = plan_opt else {
            continue;
        };
        let base_layer = mat.base_color.and_then(|(img, _)| images.layer_of_image(img)).unwrap_or(NO_MESH_TEX);

        // Normal layer.
        let mut normal_layer = NO_MESH_TEX;
        let mut normal_scale = 1.0f32;
        let mut normal_kept: Option<(usize, u32)> = None;
        if let Some((img, scale)) = plan.normal {
            if let Some(&(layer, side)) = normal_cache.get(&img) {
                normal_layer = layer;
                normal_scale = scale;
                normal_kept = Some((img, side));
            } else {
                match fetch_raw(&mut raw_cache, cx, img) {
                    Ok(()) => {
                        let (w, h, raw) = raw_cache[&img].as_ref().unwrap();
                        let (w, h) = (*w, *h);
                        let class = target_class_for_dim(w.max(h), normal_cap);
                        let side = class.side();
                        let layer_data = if from_our_exporter && w == side && h == side {
                            raw.clone()
                        } else {
                            let mut opaque = raw.clone();
                            for px in opaque.as_chunks_mut::<4>().0 {
                                px[3] = 255;
                            }
                            resample_normal_box(w, h, &opaque, side)
                        };
                        report_image_reduction(cx, img, w, h, side, "normalTexture", &mat.name);
                        let layer = push_layer(images, layer_data, class);
                        normal_cache.insert(img, (layer, side));
                        normal_layer = layer;
                        normal_scale = scale;
                        normal_kept = Some((img, side));
                    }
                    Err(msg) => {
                        cx.report.dropped.push(format!(
                            "material '{}': normalTexture (image #{img}) could not be decoded ({msg})",
                            mat.name
                        ));
                    }
                }
            }
        }

        // ORM layer (occlusion in R, roughness in G, metallic in B, alpha 255).
        let mut orm_layer = NO_MESH_TEX;
        let mut occlusion_strength = 1.0f32;
        let mut orm_kept: Option<(Option<usize>, Option<usize>, u32)> = None;
        let mr_req = plan.mr;
        let occ_req = plan.occ.map(|(img, _)| img);
        let occ_strength_req = plan.occ.map_or(1.0, |(_, s)| s);

        if mr_req.is_some() || occ_req.is_some() {
            if let Some(img) = mr_req
                && mr_req == occ_req
            {
                let key = (Some(img), Some(img));
                if let Some(&(layer, side)) = orm_cache.get(&key) {
                    orm_layer = layer;
                    occlusion_strength = occ_strength_req;
                    orm_kept = Some((Some(img), Some(img), side));
                } else {
                    match fetch_raw(&mut raw_cache, cx, img) {
                        Ok(()) => {
                            let (w, h, raw) = raw_cache[&img].as_ref().unwrap();
                            let (w, h) = (*w, *h);
                            let class = target_class_for_dim(w.max(h), orm_cap);
                            let side = class.side();
                            let mut layer_data = resample_data_box(w, h, raw, side);
                            for px in layer_data.as_chunks_mut::<4>().0 {
                                px[3] = 255;
                            }
                            report_image_reduction(cx, img, w, h, side, "metallicRoughnessTexture", &mat.name);
                            let layer = push_layer(images, layer_data, class);
                            orm_cache.insert(key, (layer, side));
                            orm_layer = layer;
                            occlusion_strength = occ_strength_req;
                            orm_kept = Some((Some(img), Some(img), side));
                        }
                        Err(msg) => {
                            cx.report.dropped.push(format!(
                                "material '{}': metallicRoughnessTexture (image #{img}) could not be decoded ({msg})",
                                mat.name
                            ));
                            cx.report.dropped.push(format!(
                                "material '{}': occlusionTexture (image #{img}) could not be decoded ({msg})",
                                mat.name
                            ));
                        }
                    }
                }
            } else {
                let mr_ok = match mr_req {
                    Some(img) => match fetch_raw(&mut raw_cache, cx, img) {
                        Ok(()) => Some(img),
                        Err(msg) => {
                            cx.report.dropped.push(format!(
                                "material '{}': metallicRoughnessTexture (image #{img}) could not be decoded ({msg})",
                                mat.name
                            ));
                            None
                        }
                    },
                    None => None,
                };
                let occ_ok = match occ_req {
                    Some(img) => match fetch_raw(&mut raw_cache, cx, img) {
                        Ok(()) => Some(img),
                        Err(msg) => {
                            cx.report.dropped.push(format!(
                                "material '{}': occlusionTexture (image #{img}) could not be decoded ({msg})",
                                mat.name
                            ));
                            None
                        }
                    },
                    None => None,
                };
                if mr_ok.is_some() || occ_ok.is_some() {
                    let key = (mr_ok, occ_ok);
                    if let Some(&(layer, side)) = orm_cache.get(&key) {
                        orm_layer = layer;
                        if occ_ok.is_some() {
                            occlusion_strength = occ_strength_req;
                        }
                        orm_kept = Some((mr_ok, occ_ok, side));
                    } else {
                        let mr_dim = mr_ok.map_or(0, |img| {
                            let (w, h, _) = raw_cache[&img].as_ref().unwrap();
                            (*w).max(*h)
                        });
                        let occ_dim = occ_ok.map_or(0, |img| {
                            let (w, h, _) = raw_cache[&img].as_ref().unwrap();
                            (*w).max(*h)
                        });
                        let class = target_class_for_dim(mr_dim.max(occ_dim), orm_cap);
                        let side = class.side();
                        let mr_res = mr_ok.map(|img| {
                            let (w, h, raw) = raw_cache[&img].as_ref().unwrap();
                            report_image_reduction(cx, img, *w, *h, side, "metallicRoughnessTexture", &mat.name);
                            resample_data_box(*w, *h, raw, side)
                        });
                        let occ_res = occ_ok.map(|img| {
                            let (w, h, raw) = raw_cache[&img].as_ref().unwrap();
                            report_image_reduction(cx, img, *w, *h, side, "occlusionTexture", &mat.name);
                            resample_data_box(*w, *h, raw, side)
                        });
                        let n_px = (side * side) as usize;
                        let mut packed = vec![255u8; n_px * 4];
                        if let Some(occ_buf) = &occ_res {
                            for i in 0..n_px {
                                packed[i * 4] = occ_buf[i * 4];
                            }
                        }
                        if let Some(mr_buf) = &mr_res {
                            for i in 0..n_px {
                                packed[i * 4 + 1] = mr_buf[i * 4 + 1];
                                packed[i * 4 + 2] = mr_buf[i * 4 + 2];
                            }
                        }
                        let layer = push_layer(images, packed, class);
                        orm_cache.insert(key, (layer, side));
                        orm_layer = layer;
                        if occ_ok.is_some() {
                            occlusion_strength = occ_strength_req;
                        }
                        orm_kept = Some((mr_ok, occ_ok, side));
                    }
                }
            }
        }

        // Emissive layer (reuses base-colour layer of the same image if present).
        let mut emissive_layer = NO_MESH_TEX;
        let mut emissive_kept: Option<(usize, u32)> = None;
        if let Some(img) = plan.emissive {
            if let Some(layer) = images.layer_of_image(img) {
                let side = mesh_tex_class(layer).map_or(MESH_TEX_SIZE, MeshTexClass::side);
                emissive_layer = layer;
                emissive_kept = Some((img, side));
            } else if let Some(&(layer, side)) = emissive_cache.get(&img) {
                emissive_layer = layer;
                emissive_kept = Some((img, side));
            } else {
                match fetch_raw(&mut raw_cache, cx, img) {
                    Ok(()) => {
                        let (w, h, raw) = raw_cache[&img].as_ref().unwrap();
                        let (w, h) = (*w, *h);
                        let class = target_class_for_dim(w.max(h), emissive_cap);
                        let side = class.side();
                        let mut layer_data = resample_rgba_box(w, h, raw, side);
                        for px in layer_data.as_chunks_mut::<4>().0 {
                            px[3] = 255;
                        }
                        report_image_reduction(cx, img, w, h, side, "emissiveTexture", &mat.name);
                        let layer = push_layer(images, layer_data, class);
                        emissive_cache.insert(img, (layer, side));
                        emissive_layer = layer;
                        emissive_kept = Some((img, side));
                    }
                    Err(msg) => {
                        cx.report.dropped.push(format!(
                            "material '{}': emissiveTexture (image #{img}) could not be decoded ({msg})",
                            mat.name
                        ));
                    }
                }
            }
        }

        mat.mesh_material = MeshMaterial {
            name: mat.name.clone(),
            base_layer,
            normal_layer,
            orm_layer,
            emissive_layer,
            emissive: mat.emissive_rgb,
            normal_scale,
            roughness: mat.roughness,
            metallic: mat.metallic,
            occlusion_strength,
            alpha_cutoff: mat.alpha_cutoff,
            double_sided: mat.double_sided,
            transmission: mat.transmission,
            translucency: mat.translucency,
            ior: mat.ior,
            thickness: mat.thickness,
            attenuation_distance: mat.attenuation_distance,
            attenuation_color: mat.attenuation_color,
            ..MeshMaterial::default()
        };

        let mut kept_parts: Vec<String> = Vec::new();
        if let Some((img, side)) = normal_kept {
            kept_parts.push(format!("normal map (image #{img}, {side}x{side})"));
        }
        if let Some((mr_opt, occ_opt, side)) = orm_kept {
            match (occ_opt, mr_opt) {
                (Some(o), Some(m)) if o != m => {
                    kept_parts.push(format!("ORM (images #{o}/#{m}, {side}x{side})"));
                }
                (Some(i), _) | (_, Some(i)) => {
                    kept_parts.push(format!("ORM (image #{i}, {side}x{side})"));
                }
                (None, None) => {}
            }
        }
        if let Some((img, side)) = emissive_kept {
            kept_parts.push(format!("emissive map (image #{img}, {side}x{side})"));
        }
        if !kept_parts.is_empty() {
            cx.report.kept.push(format!("material '{}': {}", mat.name, kept_parts.join(", ")));
        }
    }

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

    let tc_set = material.uv.set;
    let attrs = read_base_attributes(cx, prim, tc_set, vcount)?;

    let factor = material.base_color_factor;
    let rough = material.roughness;
    // A factor that overflowed `f32` in the file would make `add_mesh` refuse the mesh.
    let metallic = if material.metallic.is_finite() { material.metallic } else { 1.0 };
    let alpha_cutoff = if material.alpha_cutoff.is_finite() { material.alpha_cutoff } else { 0.0 };
    let emit = material.emit;
    let tex_layer = material.base_color.and_then(|(img, _)| images.layer_of_image(img)).unwrap_or(NO_MESH_TEX);

    let mut vertices: Vec<MeshVertex> = (0..attrs.positions.len())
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
    sanitize_vertex_attributes(cx, node, prim, &mut vertices);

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
    sanitize_unused_positions(cx, node, prim, &mut vertices, &tris);
    let mut part = MeshPart { node_idx: node.index(), vertices, tris, surface: PartSurface::default() };
    read_surface_attributes(cx, node, prim, material, &mut part)?;
    read_skin_attributes(cx, node, prim, &part, skins)?;
    Ok(PrimitiveRead::Part(part))
}

/// Replace NaN and infinite texture coordinates (with `(0, 0)`) and colours (with white) and
/// say so in the report: `AssetRegistry::add_mesh` refuses such values ([`MeshAsset::validate`]),
/// and a file should not fail to load over an attribute that does not shape it. Positions are
/// left alone here (a non-finite position of a vertex a triangle uses is refused, naming the mesh,
/// part and vertex; [`sanitize_unused_positions`] handles the ones no triangle uses).
fn sanitize_vertex_attributes(
    cx: &mut ImportCx<'_>,
    node: &gltf::Node<'_>,
    prim: &gltf::Primitive<'_>,
    vertices: &mut [MeshVertex],
) {
    let (mut bad_uvs, mut bad_colors) = (0usize, 0usize);
    for v in vertices.iter_mut() {
        if !v.uv.iter().all(|x| x.is_finite()) {
            v.uv = [0.0; 2];
            bad_uvs += 1;
        }
        if !v.color.iter().all(|x| x.is_finite()) {
            v.color = [1.0; 4];
            bad_colors += 1;
        }
    }
    let mesh_name = node.mesh().and_then(|m| m.name()).unwrap_or("?");
    for (count, what, with) in [
        (bad_uvs, "texture coordinate", "(0, 0)"),
        (bad_colors, "vertex colour", "white"),
    ] {
        if count > 0 {
            cx.report.dropped.push(format!(
                "mesh '{mesh_name}' primitive {}: {count} non-finite {what}(s) replaced with {with}",
                prim.index()
            ));
        }
    }
}

/// Replace a NaN or infinite position of a vertex that no triangle uses (with the origin) and say
/// so in the report: such a vertex shapes nothing, so a file that has one still loads, as it did
/// before `AssetRegistry::add_mesh` started to check every vertex ([`MeshAsset::validate`]).
fn sanitize_unused_positions(
    cx: &mut ImportCx<'_>,
    node: &gltf::Node<'_>,
    prim: &gltf::Primitive<'_>,
    vertices: &mut [MeshVertex],
    tris: &[StaticTri],
) {
    if vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())) {
        return;
    }
    let mut used = vec![false; vertices.len()];
    for st in tris {
        for i in st.indices {
            if let Some(u) = used.get_mut(i as usize) {
                *u = true;
            }
        }
    }
    let mut count = 0usize;
    for (v, &u) in vertices.iter_mut().zip(&used) {
        if !u && !v.pos.iter().all(|x| x.is_finite()) {
            v.pos = [0.0; 3];
            count += 1;
        }
    }
    if count > 0 {
        let mesh_name = node.mesh().and_then(|m| m.name()).unwrap_or("?");
        cx.report.dropped.push(format!(
            "mesh '{mesh_name}' primitive {}: {count} non-finite position(s) of vertices no triangle uses replaced with (0, 0, 0)",
            prim.index()
        ));
    }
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

/// Material index, baked `KHR_texture_transform`, missing `TEXCOORD` report, and `TANGENT`
/// attribute into `part.surface`.
fn read_surface_attributes(
    cx: &mut ImportCx<'_>,
    node: &gltf::Node<'_>,
    prim: &gltf::Primitive<'_>,
    material: &ImportedMaterial,
    part: &mut MeshPart,
) -> Result<(), String> {
    part.surface.material = material.local;
    let mesh_name = node.mesh().and_then(|m| m.name()).unwrap_or("?");
    let prim_idx = prim.index();

    let uvs_missing = prim.get(&gltf::Semantic::TexCoords(material.uv.set)).is_none();
    part.surface.uvs_missing = uvs_missing;
    let needs_uvs = material.mesh_material.base_layer != NO_MESH_TEX || material.mesh_material.has_maps();
    if needs_uvs && uvs_missing {
        cx.report.dropped.push(format!(
            "mesh '{mesh_name}' primitive {prim_idx}: no TEXCOORD_{} for material '{}'",
            material.uv.set, material.name
        ));
    }

    if let Some(tr) = material.uv.transform {
        let (s, c) = tr.rotation.sin_cos();
        let [ox, oy] = tr.offset;
        let [sx, sy] = tr.scale;
        for v in &mut part.vertices {
            let [u, w] = v.uv;
            v.uv = [ox + c * sx * u + s * sy * w, oy - s * sx * u + c * sy * w];
        }
    }

    if let Some(tan_acc) = prim.get(&gltf::Semantic::Tangents) {
        let vcount = part.vertices.len();
        let n = check_accessor(&tan_acc, cx.buffers, cx.limits.max_accessor_elements, "TANGENT")?;
        if n != vcount {
            return Err(format!("TANGENT has {n} elements but POSITION has {vcount}"));
        }
        if material.mesh_material.normal_layer != NO_MESH_TEX {
            let preserves = material.uv.transform.is_none_or(TexTransform::preserves_tangents);
            if !preserves {
                cx.report.dropped.push(format!(
                    "mesh '{mesh_name}' primitive {prim_idx}: TANGENT not kept (KHR_texture_transform rotates or mirrors the UVs; tangents will be rebuilt)"
                ));
            } else {
                let reader = prim.reader(|buf| cx.buffers.get(buf.index()).map(|d| &d.0[..]));
                let tangents: Vec<[f32; 4]> = reader.read_tangents().ok_or("TANGENT must be float VEC4")?.collect();
                if tangents.len() != vcount {
                    return Err("TANGENT length does not match POSITION".into());
                }
                if tangents.iter().flatten().all(|x| x.is_finite()) {
                    part.surface.tangents = tangents;
                } else {
                    cx.report.dropped.push(format!(
                        "mesh '{mesh_name}' primitive {prim_idx}: TANGENT not kept (it holds non-finite values; tangents will be rebuilt)"
                    ));
                }
            }
        }
    }

    if material.mesh_material.normal_layer != NO_MESH_TEX
        && part.surface.tangents.is_empty()
        && !part.surface.uvs_missing
    {
        part.surface.tangents = crate::tangents::generate_part_tangents(part);
    }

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

/// Replace every keyframe value that holds a NaN or an infinity with the value of the key before
/// it (for the first key: the identity of the channel's kind). A CUBICSPLINE channel stores an
/// in-tangent, a value and an out-tangent per key: a bad value is replaced the same way and a bad
/// tangent with zero (a flat tangent). `AssetRegistry::add_mesh` refuses a clip with such a value
/// ([`MeshAsset::validate`]), and a file should not fail to load over one broken key. Returns how
/// many numbers were replaced.
fn replace_non_finite_keys(values: &mut ChannelValues, interpolation: Interpolation) -> usize {
    fn fix<const N: usize>(v: &mut [[f32; N]], identity: [f32; N], cubic: bool) -> usize {
        let mut count = 0;
        let mut last = identity;
        for (i, k) in v.iter_mut().enumerate() {
            let is_value = !cubic || i % 3 == 1;
            if k.iter().all(|x| x.is_finite()) {
                if is_value {
                    last = *k;
                }
            } else {
                *k = if is_value { last } else { [0.0; N] };
                count += 1;
            }
        }
        count
    }
    let cubic = interpolation == Interpolation::CubicSpline;
    match values {
        ChannelValues::Translation(v) => fix(v, [0.0; 3], cubic),
        ChannelValues::Scale(v) => fix(v, [1.0; 3], cubic),
        ChannelValues::Rotation(v) => fix(v, [0.0, 0.0, 0.0, 1.0], cubic),
    }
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
            let mut values = match reader.read_outputs().ok_or("unsupported animation output type")? {
                gltf::animation::util::ReadOutputs::Translations(it) => ChannelValues::Translation(it.collect()),
                gltf::animation::util::ReadOutputs::Rotations(it) => ChannelValues::Rotation(it.into_f32().collect()),
                gltf::animation::util::ReadOutputs::Scales(it) => ChannelValues::Scale(it.collect()),
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            let replaced = replace_non_finite_keys(&mut values, interpolation);
            if replaced > 0 {
                cx.report.dropped.push(format!(
                    "animation '{}' (node {node_idx}): {replaced} non-finite keyframe value(s) replaced with the previous key's value (the first key: the identity; a bad CUBICSPLINE tangent: zero)",
                    anim.name().unwrap_or("")
                ));
            }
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

/// Stores the used glTF materials on the finished mesh in `local` (1-based) order, and bakes any
/// primitive whose vertex colours vary inside a triangle into a base-colour texture layer over
/// its UVs.
fn finish_materials(cx: &mut ImportCx<'_>, materials: &ImportedMaterials, asset: &mut MeshAsset) -> Result<(), String> {
    let mut mats = Vec::new();
    for m in &materials.list {
        if m.local != 0 {
            debug_assert_eq!(m.local as usize, mats.len() + 1);
            mats.push(m.mesh_material.clone());
        }
    }
    asset.materials = mats;

    const VARY_EPS: f32 = 0.5 / 255.0;
    let white_rgba = pack_rgba_f32([1.0, 1.0, 1.0, 1.0]);
    let mut baked_layers = 0usize;
    let mut any_baked = false;
    let asset_id = asset.id.clone();

    for (part_idx, part) in asset.parts.iter_mut().enumerate() {
        let varies_in = |channels: std::ops::Range<usize>| {
            part.tris.iter().any(|st| {
                let [i0, i1, i2] = st.indices.map(|i| i as usize);
                let (Some(v0), Some(v1), Some(v2)) =
                    (part.vertices.get(i0), part.vertices.get(i1), part.vertices.get(i2))
                else {
                    return false;
                };
                channels.clone().any(|c| {
                    (v0.color[c] - v1.color[c]).abs() > VARY_EPS
                        || (v0.color[c] - v2.color[c]).abs() > VARY_EPS
                        || (v1.color[c] - v2.color[c]).abs() > VARY_EPS
                })
            })
        };
        let (rgb_varies, alpha_varies) = (varies_in(0..3), varies_in(3..4));
        if !rgb_varies && !alpha_varies {
            continue;
        }
        let node_name = asset.nodes.get(part.node_idx).map(|n| n.name.as_str()).unwrap_or("?");
        // A part that cannot be baked keeps its colours per vertex on the GPU where its triangles
        // have room for them, and only otherwise falls back to one colour per triangle. Per-vertex
        // drawing carries the colour only: alpha stays per triangle (averaged), and a part whose
        // colours vary in alpha alone gains nothing from it.
        let mut not_baked = |part: &mut MeshPart, reason: String| {
            let head = format!("mesh '{asset_id}' part {part_idx} (node '{node_name}')");
            if !rgb_varies {
                cx.report.dropped.push(format!("{head}: vertex alpha averaged per triangle ({reason})"));
            } else if use_gpu_vertex_colours(part) {
                let alpha = if alpha_varies { "; vertex alpha averaged per triangle" } else { "" };
                cx.report.kept.push(format!("{head}: vertex colours drawn per vertex, not baked ({reason}){alpha}"));
            } else {
                cx.report.dropped.push(format!("{head}: vertex colours averaged per triangle ({reason})"));
            }
        };
        if part.surface.uvs_missing {
            not_baked(part, BakeRefusal::NoUvs.reason().to_string());
            continue;
        }
        if baked_layers >= cx.limits.max_images {
            not_baked(part, format!("the model already has {} baked layers", cx.limits.max_images));
            continue;
        }

        let base_word = part.tris.first().map_or(NO_MESH_TEX, |t| t.tex_layer);
        let (class, base_slice): (MeshTexClass, Option<&[u8]>) = match mesh_tex_class(base_word) {
            None => {
                let c = if cx.options.wants_large_textures() { MeshTexClass::Large } else { MeshTexClass::Standard };
                (c, None)
            }
            Some(MeshTexClass::Standard) => {
                let idx = mesh_tex_index(base_word) as usize;
                (MeshTexClass::Standard, asset.textures.get(idx).map(AsRef::as_ref))
            }
            Some(MeshTexClass::Large) => {
                let idx = mesh_tex_index(base_word) as usize;
                (MeshTexClass::Large, asset.large_textures.get(idx).map(AsRef::as_ref))
            }
            Some(MeshTexClass::Huge) => {
                let idx = mesh_tex_index(base_word) as usize;
                (MeshTexClass::Huge, asset.huge_textures.get(idx).map(AsRef::as_ref))
            }
        };
        let side = class.side();

        let tri_indices: Vec<[u32; 3]> = part.tris.iter().map(|t| t.indices).collect();
        let uvs: Vec<[f32; 2]> = part.vertices.iter().map(|v| v.uv).collect();
        let colours: Vec<[f32; 4]> = part.vertices.iter().map(|v| v.color).collect();

        match bake_vertex_colours(&tri_indices, &uvs, &colours, base_slice, side) {
            Ok(layer_data) => {
                let new_word = match class {
                    MeshTexClass::Huge => {
                        let w = MeshTexClass::Huge.word(asset.huge_textures.len() as u32);
                        asset.huge_textures.push(Arc::from(layer_data));
                        w
                    }
                    MeshTexClass::Large => {
                        let w = MeshTexClass::Large.word(asset.large_textures.len() as u32);
                        asset.large_textures.push(Arc::from(layer_data));
                        w
                    }
                    MeshTexClass::Standard => {
                        let w = MeshTexClass::Standard.word(asset.textures.len() as u32);
                        asset.textures.push(Arc::from(layer_data));
                        w
                    }
                };
                for st in &mut part.tris {
                    st.tex_layer = new_word;
                    st.rgba = white_rgba;
                }
                baked_layers += 1;
                any_baked = true;
                cx.report.kept.push(format!(
                    "mesh '{asset_id}' part {part_idx} (node '{node_name}'): vertex colours baked into a {side}x{side} layer"
                ));
            }
            Err(refusal) => not_baked(part, refusal.reason().to_string()),
        }
    }

    let _ = any_baked;
    Ok(())
}

/// Switch an imported part to per-vertex colours on the GPU ([`PartSurface::vertex_colors`]):
/// its vertex colours, linear as glTF stores them, become sRGB-encoded like `StaticTri::rgba`.
/// Returns `false` and changes nothing when the part's triangles have no room for them (vertex
/// tangents, or a textured cut-out; see [`crate::vertex_color`]).
fn use_gpu_vertex_colours(part: &mut MeshPart) -> bool {
    let has_tangents = !part.surface.tangents.is_empty();
    if has_tangents || part.tris.iter().any(|t| t.alpha_cutoff > 0.0 && t.tex_layer != NO_MESH_TEX) {
        return false;
    }
    for v in &mut part.vertices {
        for c in v.color.iter_mut().take(3) {
            *c = linear_to_srgb(if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 });
        }
    }
    part.surface.vertex_colors = true;
    true
}

/// Attaches the skins and per-part skin data to the assembled mesh, copying any skin notes into
/// the import report, and sizes the mesh (once, with the skin applied).
fn finish_skins(cx: &mut ImportCx<'_>, skins: SkinImport, asset: MeshAsset) -> Result<MeshAsset, String> {
    cx.report.dropped.extend(skins.notes.iter().cloned());
    let skin = (skins.part_skins.iter().any(Option::is_some) || !skins.notes.is_empty()).then_some(MeshSkin {
        skins: skins.skins,
        parts: skins.part_skins,
        notes: skins.notes,
    });
    asset.sized_with_skin_without_bvh(skin)
}

// ============================================================================
// AUTOMATIC OVERSIZED MESH SPLITTING (R16)
// ============================================================================

#[derive(Clone, Copy)]
struct Aabb {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3] }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            lo: [
                self.lo[0].min(other.lo[0]),
                self.lo[1].min(other.lo[1]),
                self.lo[2].min(other.lo[2]),
            ],
            hi: [
                self.hi[0].max(other.hi[0]),
                self.hi[1].max(other.hi[1]),
                self.hi[2].max(other.hi[2]),
            ],
        }
    }

    #[inline]
    fn max_extent(self) -> f32 {
        if !self.lo[0].is_finite() || !self.hi[0].is_finite() {
            return 0.0;
        }
        (self.hi[0] - self.lo[0]).max(self.hi[1] - self.lo[1]).max(self.hi[2] - self.lo[2]).max(0.0)
    }
}

struct SplitBin {
    parts: Vec<usize>,
    tris: usize,
    aabb: Aabb,
}

fn part_aabb(tris: &[TriBounds]) -> Aabb {
    let mut b = Aabb::empty();
    for t in tris {
        b = b.union(Aabb { lo: t.lo, hi: t.hi });
    }
    b
}

fn mesh_tri_count_and_extent(tri_bounds: &[Vec<TriBounds>]) -> (usize, f32) {
    let mut total_tris = 0usize;
    let mut b = Aabb::empty();
    for part in tri_bounds {
        total_tris += part.len();
        b = b.union(part_aabb(part));
    }
    (total_tris, b.max_extent())
}

fn oversized_error(id: &str, total_tris: usize, max_ext: f32, split_limits: SplitLimits) -> Option<String> {
    let max_tris = split_limits.max_tris_per_part.max(1);
    let max_ext_lim = split_limits.max_extent_cells;
    let over_tris = total_tris > max_tris;
    let over_ext = max_ext_lim.is_finite() && max_ext_lim > 0.0 && max_ext > max_ext_lim;
    match (over_tris, over_ext) {
        (false, false) => None,
        (true, false) => Some(format!(
            "mesh '{id}' has {total_tris} triangles, exceeding the per-mesh limit of {max_tris} (enable split = true to split automatically)"
        )),
        (false, true) => Some(format!(
            "mesh '{id}' spans {max_ext:.2} cells, exceeding the {max_ext_lim:.1}-cell extent limit (32-step copy limit; enable split = true to split automatically)"
        )),
        (true, true) => Some(format!(
            "mesh '{id}' has {total_tris} triangles (limit {max_tris}) and spans {max_ext:.2} cells (limit {max_ext_lim:.1} cells; enable split = true to split automatically)"
        )),
    }
}

/// Split an oversized [`MeshAsset`] into `<id>__0`, `<id>__1`, ... chunks keeping the authored
/// origin and exact vertex positions (no vertex moves). Returns `[asset]` unchanged when the mesh
/// already fits within `split_limits`.
pub fn split_mesh_asset(mut asset: MeshAsset, split_limits: SplitLimits) -> Vec<MeshAsset> {
    let tri_bounds = asset.rest_tri_bounds_by_part();
    let (total_tris, max_ext) = mesh_tri_count_and_extent(&tri_bounds);
    if oversized_error(&asset.id, total_tris, max_ext, split_limits).is_none() {
        if asset.rest_bvh.tris.is_empty() && total_tris > 0 {
            asset.rest_bvh = asset.compute_rest_bvh();
        }
        return vec![asset];
    }
    split_mesh_with_bounds(asset, &tri_bounds, split_limits, None)
}

fn greedy_pack_units(units: Vec<SplitBin>, max_tris: usize, max_extent: f32) -> Vec<SplitBin> {
    let mut bins: Vec<SplitBin> = Vec::new();
    for unit in units {
        if let Some(last) = bins.last_mut() {
            let merged_tris = last.tris + unit.tris;
            let merged_aabb = last.aabb.union(unit.aabb);
            let merged_ext = merged_aabb.max_extent();
            let fits_ext = !(max_extent.is_finite() && max_extent > 0.0) || merged_ext <= max_extent;
            if merged_tris <= max_tris && fits_ext {
                last.parts.extend(unit.parts);
                last.tris = merged_tris;
                last.aabb = merged_aabb;
                continue;
            }
        }
        bins.push(unit);
    }
    bins
}

fn split_tris_median(
    mut tri_list: Vec<usize>,
    tri_info: &[TriBounds],
    max_tris: usize,
    max_extent: f32,
    out: &mut Vec<Vec<usize>>,
) {
    if tri_list.is_empty() {
        return;
    }
    let mut aabb = Aabb::empty();
    let mut c_lo = [f32::INFINITY; 3];
    let mut c_hi = [f32::NEG_INFINITY; 3];
    for &ti in &tri_list {
        let t = tri_info[ti];
        aabb = aabb.union(Aabb { lo: t.lo, hi: t.hi });
        for k in 0..3 {
            c_lo[k] = c_lo[k].min(t.centroid[k]);
            c_hi[k] = c_hi[k].max(t.centroid[k]);
        }
    }
    let ext = [
        (aabb.hi[0] - aabb.lo[0]).max(0.0),
        (aabb.hi[1] - aabb.lo[1]).max(0.0),
        (aabb.hi[2] - aabb.lo[2]).max(0.0),
    ];
    let max_ext = ext[0].max(ext[1]).max(ext[2]);
    let check_ext = max_extent.is_finite() && max_extent > 0.0;
    let over_tris = tri_list.len() > max_tris;
    let over_ext = check_ext && max_ext > max_extent;
    if tri_list.len() <= 1 || (!over_tris && !over_ext) {
        tri_list.sort_unstable();
        out.push(tri_list);
        return;
    }

    // Choose longest bounding-box axis (deterministic tie-break X < Y < Z). When splitting solely
    // for extent, require non-degenerate centroid spread on the chosen axis (trying fallback axes
    // that also exceed `max_extent` before giving up on un-splittable co-located triangles).
    let mut axes = [0usize, 1, 2];
    axes.sort_by(|&a, &b| ext[b].total_cmp(&ext[a]).then_with(|| a.cmp(&b)));
    let axis = if over_tris {
        axes[0]
    } else {
        match axes.into_iter().find(|&ax| ext[ax] > max_extent && (c_hi[ax] - c_lo[ax]) > 1.0e-6) {
            Some(ax) => ax,
            None => {
                tri_list.sort_unstable();
                out.push(tri_list);
                return;
            }
        }
    };

    let mid = tri_list.len() / 2;
    tri_list.select_nth_unstable_by(mid, |&a, &b| {
        tri_info[a].centroid[axis].total_cmp(&tri_info[b].centroid[axis]).then_with(|| a.cmp(&b))
    });
    let right = tri_list.split_off(mid);
    split_tris_median(tri_list, tri_info, max_tris, max_extent, out);
    split_tris_median(right, tri_info, max_tris, max_extent, out);
}

fn compact_part_subset(
    part: &MeshPart,
    part_skin: Option<&PartSkin>,
    tri_indices: &[usize],
) -> (MeshPart, Option<PartSkin>) {
    let mut used = vec![false; part.vertices.len()];
    for &ti in tri_indices {
        for &vi in &part.tris[ti].indices {
            if let Some(slot) = used.get_mut(vi as usize) {
                *slot = true;
            }
        }
    }
    let mut remap = vec![u32::MAX; part.vertices.len()];
    let mut vertices = Vec::new();
    let has_tangents = part.surface.tangents.len() == part.vertices.len() && !part.surface.tangents.is_empty();
    let mut tangents = Vec::new();
    let mut skin_joints = Vec::new();
    let mut skin_weights = Vec::new();

    for (old_vi, &keep) in used.iter().enumerate() {
        if !keep {
            continue;
        }
        let new_vi = vertices.len() as u32;
        remap[old_vi] = new_vi;
        vertices.push(part.vertices[old_vi]);
        if has_tangents {
            tangents.push(part.surface.tangents[old_vi]);
        }
        if let Some(ps) = part_skin {
            skin_joints.push(ps.joints[old_vi]);
            skin_weights.push(ps.weights[old_vi]);
        }
    }

    let mut tris = Vec::with_capacity(tri_indices.len());
    for &ti in tri_indices {
        let mut st = part.tris[ti];
        st.indices = [
            remap[st.indices[0] as usize],
            remap[st.indices[1] as usize],
            remap[st.indices[2] as usize],
        ];
        tris.push(st);
    }

    let out_part = MeshPart {
        node_idx: part.node_idx,
        vertices,
        tris,
        surface: PartSurface {
            material: part.surface.material,
            tangents,
            uvs_missing: part.surface.uvs_missing,
            double_sided: part.surface.double_sided,
            vertex_colors: part.surface.vertex_colors,
            line: part.surface.line,
        },
    };
    let out_skin = part_skin.map(|ps| PartSkin { skin: ps.skin, joints: skin_joints, weights: skin_weights });
    (out_part, out_skin)
}

fn split_mesh_with_bounds(
    mut asset: MeshAsset,
    tri_bounds: &[Vec<TriBounds>],
    split_limits: SplitLimits,
    report: Option<&mut ImportReport>,
) -> Vec<MeshAsset> {
    let max_tris = split_limits.max_tris_per_part.max(1);
    let max_extent = split_limits.max_extent_cells;
    let (total_tris, total_ext) = mesh_tri_count_and_extent(tri_bounds);

    let part_stats: Vec<(usize, Aabb)> = tri_bounds.iter().map(|tb| (tb.len(), part_aabb(tb))).collect();

    // Stage 1a: group parts by scene node (first-appearance order) and greedily pack nodes that fit.
    let mut node_order: Vec<usize> = Vec::new();
    let mut node_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (pi, part) in asset.parts.iter().enumerate() {
        node_map
            .entry(part.node_idx)
            .or_insert_with(|| {
                node_order.push(part.node_idx);
                Vec::new()
            })
            .push(pi);
    }
    let node_units: Vec<SplitBin> = node_order
        .into_iter()
        .map(|ni| {
            let parts = node_map.remove(&ni).unwrap_or_default();
            let mut tris = 0usize;
            let mut aabb = Aabb::empty();
            for &pi in &parts {
                tris += part_stats[pi].0;
                aabb = aabb.union(part_stats[pi].1);
            }
            SplitBin { parts, tris, aabb }
        })
        .collect();
    let node_bins = greedy_pack_units(node_units, max_tris, max_extent);

    // Stage 1b: if a multi-part node bin still exceeds limits, split by part and greedily pack.
    let mut part_bins: Vec<SplitBin> = Vec::new();
    for bin in node_bins {
        let ext = bin.aabb.max_extent();
        let fits_ext = !(max_extent.is_finite() && max_extent > 0.0) || ext <= max_extent;
        if bin.parts.len() > 1 && (bin.tris > max_tris || !fits_ext) {
            let sub_units = bin
                .parts
                .into_iter()
                .map(|pi| SplitBin { parts: vec![pi], tris: part_stats[pi].0, aabb: part_stats[pi].1 })
                .collect();
            part_bins.extend(greedy_pack_units(sub_units, max_tris, max_extent));
        } else {
            part_bins.push(bin);
        }
    }

    // Stage 2: recursively median-split any single part that still exceeds limits.
    let mut chunk_specs: Vec<Vec<(MeshPart, Option<PartSkin>)>> = Vec::new();
    for bin in part_bins {
        let ext = bin.aabb.max_extent();
        let fits_ext = !(max_extent.is_finite() && max_extent > 0.0) || ext <= max_extent;
        if bin.parts.len() == 1 && (bin.tris > max_tris || !fits_ext) {
            let pi = bin.parts[0];
            let part = &asset.parts[pi];
            let pskin = asset.skin.as_ref().and_then(|s| s.parts.get(pi)).and_then(Option::as_ref);
            let all_tris: Vec<usize> = (0..part.tris.len()).collect();
            let mut subsets: Vec<Vec<usize>> = Vec::new();
            split_tris_median(all_tris, &tri_bounds[pi], max_tris, max_extent, &mut subsets);
            for sub in subsets {
                chunk_specs.push(vec![compact_part_subset(part, pskin, &sub)]);
            }
        } else {
            let mut items = Vec::with_capacity(bin.parts.len());
            for pi in bin.parts {
                let pskin = asset.skin.as_ref().and_then(|s| s.parts.get(pi)).and_then(|o| o.clone());
                items.push((asset.parts[pi].clone(), pskin));
            }
            chunk_specs.push(items);
        }
    }

    if chunk_specs.len() <= 1 {
        asset.rest_bvh = asset.compute_rest_bvh();
        return vec![asset];
    }

    let orig_id = asset.id.clone();
    let chunk_sizing = match asset.import.sizing {
        MeshSizing::TargetHeight(_) => MeshSizing::Scale(asset.norm_scale),
        other => other,
    };
    let chunk_import = MeshImportOptions {
        sizing: chunk_sizing,
        origin: MeshOrigin::Authored,
        texture_size: asset.import.texture_size,
        split: asset.import.split,
    };

    let mut out = Vec::with_capacity(chunk_specs.len());
    let mut chunk_names = Vec::with_capacity(chunk_specs.len());
    for (k, items) in chunk_specs.into_iter().enumerate() {
        let chunk_id = format!("{orig_id}__{k}");
        chunk_names.push(chunk_id.clone());
        let mut parts = Vec::with_capacity(items.len());
        let mut part_skins = Vec::with_capacity(items.len());
        for (p, ps) in items {
            parts.push(p);
            part_skins.push(ps);
        }
        let skin = asset.skin.as_ref().map(|s| MeshSkin {
            skins: s.skins.clone(),
            parts: part_skins,
            notes: if k == 0 { s.notes.clone() } else { Vec::new() },
        });
        let mut chunk = MeshAsset {
            id: chunk_id,
            category: asset.category.clone(),
            description: asset.description.clone(),
            coord_space: asset.coord_space,
            nodes: asset.nodes.clone(),
            roots: asset.roots.clone(),
            parts,
            animations: asset.animations.clone(),
            textures: asset.textures.clone(),
            tex_base: asset.tex_base,
            large_textures: asset.large_textures.clone(),
            large_tex_base: asset.large_tex_base,
            huge_textures: asset.huge_textures.clone(),
            huge_tex_base: asset.huge_tex_base,
            materials: asset.materials.clone(),
            material_ids: asset.material_ids.clone(),
            norm_offset: asset.norm_offset,
            norm_scale: asset.norm_scale,
            target_height: asset.target_height,
            import: chunk_import,
            rest_bvh: BuiltBvh::empty(),
            skin,
            sizing_bounds: asset.sizing_bounds,
            sized_stamp: asset.sized_stamp,
        };
        if !asset.needs_refresh() {
            // A chunk may hold only rigid parts of a skinned mesh: it is sized like its source.
            chunk.sized_stamp = chunk.sizing_stamp();
        }
        chunk.rest_bvh = chunk.compute_rest_bvh();
        out.push(chunk);
    }

    if let Some(rep) = report {
        let names_summary = if chunk_names.len() <= 8 {
            chunk_names.join(", ")
        } else {
            format!("{}..{}", chunk_names[0], chunk_names[chunk_names.len() - 1])
        };
        rep.split.push(format!(
            "mesh '{orig_id}' ({total_tris} tris, max extent {total_ext:.2} cells) split into {} chunks ({names_summary})",
            out.len()
        ));
    }
    out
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
        assert_eq!(ImportedMaterial::from_gltf(&prim.material(), None), ImportedMaterial::gltf_default());
    }
}
