//! Opacity micro-maps: conservative per-triangle cut-out summaries encoded as 16 sub-triangles x 2
//! bits in `GpuMeshTri::uv2[2]` (`f32::to_bits` / `bitcast<u32>`).
//!
//! States: `0` unknown (fetch texel), `1` opaque (never cut out), `2` transparent (always cut out);
//! `3` is never written, so the word is never a NaN or infinity bit pattern.

use crate::bvh::{GpuMeshTri, MESH_TEX_SIZE, NO_MESH_TEX};
use crate::gltf_mesh::{MESH_TEX_BYTES, MeshAsset};
use crate::mesh_texture::{
    LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MeshLayerKind, MeshTexClass, cutout_alpha_planes_from_alpha_up_to,
    cutout_alpha_planes_up_to, is_shared_layer, mesh_tex_class, mesh_tex_index, stored_texel_source,
};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub const OMM_UNKNOWN: u32 = 0;
pub const OMM_OPAQUE: u32 = 1;
pub const OMM_TRANSPARENT: u32 = 2;
/// Highest cut-out level the micro-map words are classified for (`OMM_MAX_LEVEL` in `march.wgsl`).
pub const OMM_MAX_LEVEL: u32 = 1;

/// Sub-triangle index `0..=15` (level-2 barycentric subdivision: rows of 7, 5, 3, 1) holding
/// barycentrics `(u, v)` (weights of vertices 1 and 2). Matches `omm_sub_triangle` in `march.wgsl`.
#[inline]
pub fn omm_sub_triangle(u: f32, v: f32) -> u32 {
    let fu = if u.is_finite() { u.clamp(0.0, 1.0) * 4.0 } else { 0.0 };
    let fv = if v.is_finite() { v.clamp(0.0, 1.0) * 4.0 } else { 0.0 };
    let iv = (fv.floor() as u32).min(3);
    let iu = (fu.floor() as u32).min(3 - iv);
    let inverted = u32::from((fu - iu as f32) + (fv - iv as f32) > 1.0 && iu + iv < 3);
    iv * (8 - iv) + 2 * iu + inverted
}

/// Micro-map state (`OMM_UNKNOWN`, `OMM_OPAQUE`, or `OMM_TRANSPARENT`) of the sub-triangle holding
/// barycentrics `(u, v)` in `tri`'s `uv2[2]` word.
#[inline]
pub fn omm_state(tri: &GpuMeshTri, u: f32, v: f32) -> u32 {
    let k = omm_sub_triangle(u, v);
    (tri.uv2[2].to_bits() >> (2 * k)) & 3
}

/// Set every micro-map word in `tris` to 0 (`OMM_UNKNOWN` everywhere). Triangles that carry vertex
/// colours in that word ([`crate::TRI_FLAG_VERTEX_COLOR`]) are left alone.
pub fn clear_micromaps(tris: &mut [GpuMeshTri]) {
    for tri in tris {
        if !tri.has_vertex_colors() {
            tri.uv2[2] = 0.0;
        }
    }
}

/// Writes the opacity micro-map of every triangle of `tris` (see [`fill_micromaps`]). Called once
/// per static rest pose by `MeshAsset::compute_rest_bvh`, and by `MeshAsset::rest_pose_bvh` on
/// every call for an animated mesh's rest pose (a fixed pose; it reads the mesh's own layers only).
/// The per-frame poses of animated meshes carry none.
pub fn pack_opacity_micromap(tris: &mut [GpuMeshTri], asset: &MeshAsset) {
    fill_micromaps(tris, asset);
}

/// Fill `uv2[2]` of every triangle of `tris` (a static mesh's packed rest-pose triangles, absolute
/// layers) from `mesh`'s own layers; every other triangle gets `0.0`. Words depend only on UVs,
/// the cut-off and base-alpha bytes, and the layers' pixels, never on vertex positions.
///
/// Triangles on shared registry layers ([`crate::shared_layer`]) get `0.0` here, because a mesh
/// alone does not hold their pixels; `AssetRegistry::add_mesh` fills them from the registry.
pub fn fill_micromaps(tris: &mut [GpuMeshTri], mesh: &MeshAsset) {
    fill_micromaps_up_to(tris, mesh, OMM_MAX_LEVEL);
}

/// [`fill_micromaps`] classified conservatively for levels `0..=max_level` (for tests and
/// comparison only; words classified for any level other than [`OMM_MAX_LEVEL`] must never reach a
/// renderer).
#[doc(hidden)]
pub fn fill_micromaps_up_to(tris: &mut [GpuMeshTri], mesh: &MeshAsset, max_level: u32) {
    // Fast bail when the mesh owns neither small nor large textures.
    if mesh.textures.is_empty() && mesh.large_textures.is_empty() {
        clear_micromaps(tris);
        return;
    }
    // Absolute words of the shared layers the mesh names: before registration (base 0) such a
    // word can equal the word of an own layer, so it is never resolved against the own lists.
    let shared: HashSet<u32> = mesh
        .parts
        .iter()
        .flat_map(|p| p.tris.iter())
        .filter(|t| is_shared_layer(t.tex_layer))
        .map(|t| mesh.absolute_layer(t.tex_layer))
        .collect();
    let mut pyramids_cache: HashMap<u32, Vec<MinMaxPyramid>> = HashMap::new();
    fill_with(tris, |word, uvs, base_a, cutoff| {
        if shared.contains(&word) {
            return None;
        }
        let pyramids = match pyramids_cache.entry(word) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(build_layer_pyramids(resolve_owned_layer(word, mesh)?, max_level)),
        };
        Some(classify_triangle(pyramids, uvs, base_a, cutoff))
    });
}

/// The registry's layer lists, for filling micro-maps by absolute layer word (own and shared
/// layers alike).
pub(crate) struct LayerSource<'a> {
    pub std: &'a [Arc<[u8]>],
    pub std_kinds: &'a [MeshLayerKind],
    pub large: &'a [Arc<[u8]>],
    pub large_kinds: &'a [MeshLayerKind],
}

impl LayerSource<'_> {
    /// Pixels of the registry layer `word`, when it is a colour layer of the standard or large
    /// array (the renderer builds cut-out alpha mips for colour layers only; huge layers are never
    /// cut out).
    fn resolve(&self, word: u32) -> Option<(&Arc<[u8]>, LayerBytes<'_>)> {
        let index = mesh_tex_index(word) as usize;
        let colour = |kinds: &[MeshLayerKind]| kinds.get(index).is_none_or(|k| *k == MeshLayerKind::Colour);
        match mesh_tex_class(word)? {
            MeshTexClass::Standard => {
                let arc = self.std.get(index)?;
                (colour(self.std_kinds) && arc.len() == MESH_TEX_BYTES).then(|| (arc, LayerBytes::Standard(arc)))
            }
            MeshTexClass::Large => {
                let arc = self.large.get(index)?;
                (colour(self.large_kinds) && arc.len() == LARGE_MESH_TEX_BYTES).then(|| (arc, LayerBytes::Large(arc)))
            }
            MeshTexClass::Huge => None,
        }
    }
}

/// Most layers whose alpha pyramids [`PyramidCache`] keeps (a few MiB each for a large layer).
const PYRAMID_CACHE_LAYERS: usize = 8;

/// One cached layer: its absolute word, the pixels it was built from and their pyramids.
type CachedLayer = (u32, Arc<[u8]>, Arc<Vec<MinMaxPyramid>>);

/// Alpha min/max pyramids of the registry layers that were classified last, so that many meshes
/// sharing one atlas build them once. An entry is valid only for the very `Arc` it was built
/// from, which it keeps alive (so the address cannot be reused by other pixels). When full, the
/// layer used least recently goes, so an atlas that meshes keep coming back to stays while
/// meshes with layers of their own pass through.
#[derive(Clone, Default)]
pub(crate) struct PyramidCache {
    /// Least recently used first.
    entries: Vec<CachedLayer>,
}

impl std::fmt::Debug for PyramidCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyramidCache").field("layers", &self.entries.len()).finish()
    }
}

impl PyramidCache {
    fn get(&mut self, word: u32, src: &LayerSource<'_>) -> Option<Arc<Vec<MinMaxPyramid>>> {
        let (arc, bytes) = src.resolve(word)?;
        if let Some(pos) = self.entries.iter().position(|(w, _, _)| *w == word) {
            let entry = self.entries.remove(pos);
            if Arc::ptr_eq(&entry.1, arc) {
                let pyramids = entry.2.clone();
                self.entries.push(entry);
                return Some(pyramids);
            }
        }
        let pyramids = Arc::new(build_layer_pyramids(bytes, OMM_MAX_LEVEL));
        if self.entries.len() >= PYRAMID_CACHE_LAYERS {
            self.entries.remove(0);
        }
        self.entries.push((word, arc.clone(), pyramids.clone()));
        Some(pyramids)
    }
}

/// [`fill_micromaps`] for a mesh of a registry: every triangle's layer is looked up by its
/// absolute word in the registry's lists `src`, so cut-out triangles on shared layers are
/// classified exactly like those on the mesh's own layers.
pub(crate) fn fill_micromaps_from(tris: &mut [GpuMeshTri], src: &LayerSource<'_>, cache: &mut PyramidCache) {
    let mut local: HashMap<u32, Option<Arc<Vec<MinMaxPyramid>>>> = HashMap::new();
    fill_with(tris, |word, uvs, base_a, cutoff| {
        let pyramids = local.entry(word).or_insert_with(|| cache.get(word, src)).as_ref()?;
        Some(classify_triangle(pyramids, uvs, base_a, cutoff))
    });
}

/// The classification loop shared by the fills: `classify(word, uvs, base_alpha, cutoff)` gives the
/// micro-map word of a triangle on the layer an absolute word names, or `None` when the layer's
/// pixels are not known.
fn fill_with(tris: &mut [GpuMeshTri], mut classify: impl FnMut(u32, [f32; 6], u8, u8) -> Option<u32>) {
    let mut word_memo: HashMap<(u32, [u32; 6], u8, u8), u32> = HashMap::new();

    for tri in tris.iter_mut() {
        if tri.has_vertex_colors() {
            // The word holds vertex colours; such a triangle is never a textured cut-out.
            continue;
        }
        let cutoff = ((tri.material >> 8) & 0xFF) as u8;
        if cutoff == 0 || tri.tex_layer == NO_MESH_TEX {
            tri.uv2[2] = 0.0;
            continue;
        }
        let uvs = [tri.uv01[0], tri.uv01[1], tri.uv01[2], tri.uv01[3], tri.uv2[0], tri.uv2[1]];
        if !uvs.iter().all(|v| v.is_finite() && v.abs() <= 4096.0) {
            tri.uv2[2] = 0.0;
            continue;
        }

        let base_a = (tri.rgba >> 24) as u8;
        let uv_bits = uvs.map(f32::to_bits);
        let memo_key = (tri.tex_layer, uv_bits, base_a, cutoff);
        if let Some(&word) = word_memo.get(&memo_key) {
            tri.uv2[2] = f32::from_bits(word);
            continue;
        }
        let Some(word) = classify(tri.tex_layer, uvs, base_a, cutoff) else {
            tri.uv2[2] = 0.0;
            continue;
        };
        word_memo.insert(memo_key, word);
        tri.uv2[2] = f32::from_bits(word);
    }
}

impl MeshAsset {
    /// Recompute the micro-maps of the cached rest pose (static meshes; call after changing the
    /// pixels of a layer in place on a mesh not yet in a registry; `AssetRegistry::add_mesh` does
    /// it automatically, and for a mesh already in a registry
    /// `AssetRegistry::refresh_mesh_micromaps` does it, shared layers included). Animated meshes'
    /// rest BVHs carry no micro-maps.
    pub fn refresh_micromaps(&mut self) {
        self.rest_bvh = self.compute_rest_bvh();
    }
}

#[derive(Clone, Copy)]
enum LayerBytes<'a> {
    Standard(&'a [u8]),
    Large(&'a [u8]),
}

fn resolve_owned_layer(tex_layer: u32, mesh: &MeshAsset) -> Option<LayerBytes<'_>> {
    match mesh_tex_class(tex_layer)? {
        MeshTexClass::Standard => {
            if mesh.textures.is_empty() {
                return None;
            }
            let local = mesh_tex_index(tex_layer).checked_sub(mesh.tex_base)? as usize;
            let bytes = mesh.textures.get(local)?.as_ref();
            (bytes.len() == MESH_TEX_BYTES).then_some(LayerBytes::Standard(bytes))
        }
        MeshTexClass::Large => {
            if mesh.large_textures.is_empty() {
                return None;
            }
            let local = mesh_tex_index(tex_layer).checked_sub(mesh.large_tex_base)? as usize;
            let bytes = mesh.large_textures.get(local)?.as_ref();
            (bytes.len() == LARGE_MESH_TEX_BYTES).then_some(LayerBytes::Large(bytes))
        }
        MeshTexClass::Huge => None,
    }
}

struct MinMaxPyramid {
    side: u32,
    base: Vec<u8>,
    /// Coarser levels `p = 1..=top_p` (`levels[p - 1]` has `side >> p` blocks).
    levels: Vec<(u32, Vec<u8>, Vec<u8>)>,
}

#[derive(Clone, Copy)]
struct RectQuery {
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    b: u32,
    rhs: u32,
}

impl MinMaxPyramid {
    fn from_plane(base: Vec<u8>, side: u32) -> Self {
        let mut levels: Vec<(u32, Vec<u8>, Vec<u8>)> = Vec::new();
        if side > 1 {
            // Level 1 directly from `base` (no duplicate copy of level 0).
            let next_s = side / 2;
            let ps = side as usize;
            let ns = next_s as usize;
            let mut nmin = vec![255u8; ns * ns];
            let mut nmax = vec![0u8; ns * ns];
            for y in 0..ns {
                let r0 = (2 * y) * ps;
                let r1 = (2 * y + 1) * ps;
                let dst_row = y * ns;
                for x in 0..ns {
                    let a0 = base[r0 + 2 * x];
                    let a1 = base[r0 + 2 * x + 1];
                    let a2 = base[r1 + 2 * x];
                    let a3 = base[r1 + 2 * x + 1];
                    nmin[dst_row + x] = a0.min(a1).min(a2).min(a3);
                    nmax[dst_row + x] = a0.max(a1).max(a2).max(a3);
                }
            }
            levels.push((next_s, nmin, nmax));
            let mut cur_s = next_s;
            while cur_s > 1 {
                let next_s = cur_s / 2;
                let (_, prev_min, prev_max) = levels.last().unwrap();
                let ps = cur_s as usize;
                let ns = next_s as usize;
                let mut nmin = vec![255u8; ns * ns];
                let mut nmax = vec![0u8; ns * ns];
                for y in 0..ns {
                    let r0 = (2 * y) * ps;
                    let r1 = (2 * y + 1) * ps;
                    let dst_row = y * ns;
                    for x in 0..ns {
                        let c0 = 2 * x;
                        let c1 = c0 + 1;
                        nmin[dst_row + x] =
                            prev_min[r0 + c0].min(prev_min[r0 + c1]).min(prev_min[r1 + c0]).min(prev_min[r1 + c1]);
                        nmax[dst_row + x] =
                            prev_max[r0 + c0].max(prev_max[r0 + c1]).max(prev_max[r1 + c0]).max(prev_max[r1 + c1]);
                    }
                }
                levels.push((next_s, nmin, nmax));
                cur_s = next_s;
            }
        }
        Self { side, base, levels }
    }

    /// Exact conservative classification of `q`'s texel rectangle against `b * alpha > rhs`
    /// (opaque) / `b * alpha < rhs` (transparent), pruning uniform subtrees and aborting as soon
    /// as both possibilities are ruled out.
    fn classify_rect(&self, q: RectQuery, can_opaque: &mut bool, can_trans: &mut bool) {
        let top_p = self.levels.len();
        self.visit_node(top_p, 0, 0, q, can_opaque, can_trans);
    }

    fn visit_node(&self, p: usize, bx: u32, by: u32, q: RectQuery, can_opaque: &mut bool, can_trans: &mut bool) {
        if !*can_opaque && !*can_trans {
            return;
        }
        let nx0 = bx << p;
        let nx1 = ((bx + 1) << p) - 1;
        let ny0 = by << p;
        let ny1 = ((by + 1) << p) - 1;
        if nx1 < q.x0 || nx0 > q.x1 || ny1 < q.y0 || ny0 > q.y1 {
            return;
        }
        let (nmin, nmax) = if p == 0 {
            let a = self.base[(by as usize) * (self.side as usize) + (bx as usize)] as u32;
            (a, a)
        } else {
            let (side_p, mins, maxs) = &self.levels[p - 1];
            let idx = (by as usize) * (*side_p as usize) + (bx as usize);
            (mins[idx] as u32, maxs[idx] as u32)
        };
        if q.b * nmin > q.rhs {
            *can_trans = false;
            return;
        }
        if q.b * nmax < q.rhs {
            *can_opaque = false;
            return;
        }
        if p == 0 || (nx0 >= q.x0 && nx1 <= q.x1 && ny0 >= q.y0 && ny1 <= q.y1) {
            *can_opaque = false;
            *can_trans = false;
            return;
        }
        let cp = p - 1;
        let cx = bx << 1;
        let cy = by << 1;
        self.visit_node(cp, cx, cy, q, can_opaque, can_trans);
        self.visit_node(cp, cx + 1, cy, q, can_opaque, can_trans);
        self.visit_node(cp, cx, cy + 1, q, can_opaque, can_trans);
        self.visit_node(cp, cx + 1, cy + 1, q, can_opaque, can_trans);
    }
}

fn build_layer_pyramids(owned: LayerBytes<'_>, max_level: u32) -> Vec<MinMaxPyramid> {
    let mut out = Vec::new();
    match owned {
        LayerBytes::Standard(bytes) => {
            let planes = cutout_alpha_planes_up_to(bytes, MESH_TEX_SIZE, max_level);
            for (lvl, plane) in planes.into_iter().enumerate() {
                let side = (MESH_TEX_SIZE >> lvl).max(1);
                out.push(MinMaxPyramid::from_plane(plane, side));
            }
        }
        LayerBytes::Large(bytes) => {
            // 1. Full 1024x1024 planes (levels 0..=max_level).
            let planes_1024 = cutout_alpha_planes_up_to(bytes, LARGE_MESH_TEX_SIZE, max_level);
            for (lvl, plane) in planes_1024.into_iter().enumerate() {
                let side = (LARGE_MESH_TEX_SIZE >> lvl).max(1);
                out.push(MinMaxPyramid::from_plane(plane, side));
            }
            // 2. Baseline-device stored-256 planes (point-sampled alpha identical to
            //    `reduce_large_layer(bytes, 256)`, without the unused colour box resample).
            let s = MESH_TEX_SIZE;
            let large = LARGE_MESH_TEX_SIZE as usize;
            let mut reduced_a = Vec::with_capacity((s * s) as usize);
            for y in 0..s {
                let sy = stored_texel_source(y, s) as usize;
                let row = sy * large;
                for x in 0..s {
                    let sx = stored_texel_source(x, s) as usize;
                    reduced_a.push(bytes[(row + sx) * 4 + 3]);
                }
            }
            let planes_256 = cutout_alpha_planes_from_alpha_up_to(reduced_a, s, max_level);
            for (lvl, plane) in planes_256.into_iter().enumerate() {
                let side = (s >> lvl).max(1);
                out.push(MinMaxPyramid::from_plane(plane, side));
            }
        }
    }
    out
}

/// Split an inclusive integer interval `[a0, a1]` wrapped modulo `side` into 1 or 2 ranges inside
/// `0..side`.
fn wrapped_ranges(a0: i64, a1: i64, side: u32) -> ([(u32, u32); 2], usize) {
    let s = side as i64;
    if a1 - a0 + 1 >= s {
        return ([(0, side - 1), (0, 0)], 1);
    }
    let r0 = a0.rem_euclid(s) as u32;
    let r1 = a1.rem_euclid(s) as u32;
    if r0 <= r1 { ([(r0, r1), (0, 0)], 1) } else { ([(r0, side - 1), (0, r1)], 2) }
}

/// Barycentric corners `[(u, v); 3]` of each sub-triangle `k in 0..16` (in quarter-units `0..=4`).
const SUB_TRI_CORNERS: [[(u8, u8); 3]; 16] = {
    let mut table = [[(0u8, 0u8); 3]; 16];
    let mut iv = 0u8;
    while iv < 4 {
        let mut iu = 0u8;
        while iu < 4 - iv {
            let k_up = (iv as usize) * (8 - iv as usize) + 2 * (iu as usize);
            table[k_up] = [(iu, iv), (iu + 1, iv), (iu, iv + 1)];
            if iu + iv < 3 {
                table[k_up + 1] = [(iu + 1, iv), (iu, iv + 1), (iu + 1, iv + 1)];
            }
            iu += 1;
        }
        iv += 1;
    }
    table
};

fn classify_triangle(pyramids: &[MinMaxPyramid], uvs: [f32; 6], base_a: u8, cutoff: u8) -> u32 {
    let u0 = uvs[0] as f64;
    let v0 = uvs[1] as f64;
    let u1 = uvs[2] as f64;
    let v1 = uvs[3] as f64;
    let u2 = uvs[4] as f64;
    let v2 = uvs[5] as f64;
    let b = base_a as u32;
    let rhs = 255u32 * cutoff as u32;

    let mut word = 0u32;
    for (k, corners) in SUB_TRI_CORNERS.iter().enumerate() {
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &(qu, qv) in corners {
            let bu = qu as f64 * 0.25;
            let bv = qv as f64 * 0.25;
            let bw = 1.0 - bu - bv;
            let cu = u0 * bw + u1 * bu + u2 * bv;
            let cv = v0 * bw + v1 * bu + v2 * bv;
            min_u = min_u.min(cu);
            max_u = max_u.max(cu);
            min_v = min_v.min(cv);
            max_v = max_v.max(cv);
        }

        let mut can_opaque = true;
        let mut can_trans = true;
        for pyr in pyramids {
            let s = pyr.side as f64;
            let x0 = (min_u * s).floor() as i64 - 1;
            let x1 = (max_u * s).floor() as i64 + 1;
            let y0 = (min_v * s).floor() as i64 - 1;
            let y1 = (max_v * s).floor() as i64 + 1;
            let (xs, xn) = wrapped_ranges(x0, x1, pyr.side);
            let (ys, yn) = wrapped_ranges(y0, y1, pyr.side);
            for &(ry0, ry1) in &ys[..yn] {
                for &(rx0, rx1) in &xs[..xn] {
                    pyr.classify_rect(
                        RectQuery { x0: rx0, x1: rx1, y0: ry0, y1: ry1, b, rhs },
                        &mut can_opaque,
                        &mut can_trans,
                    );
                    if !can_opaque && !can_trans {
                        break;
                    }
                }
                if !can_opaque && !can_trans {
                    break;
                }
            }
            if !can_opaque && !can_trans {
                break;
            }
        }
        let state = if can_opaque && !can_trans {
            OMM_OPAQUE
        } else if can_trans && !can_opaque {
            OMM_TRANSPARENT
        } else {
            OMM_UNKNOWN
        };
        word |= state << (2 * k);
    }
    word
}
