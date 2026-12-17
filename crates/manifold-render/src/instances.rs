//! Per-frame mesh instance preparation hook: stamps per-instance cut-out mip levels
//! (`meta[2]` bits 8-11) in physical mode from portal-unfolded distance and triangle texel density.

use crate::{RenderConfig, Renderer, ShadingModel};
use manifold_assets::mesh_texture::{MeshTexClass, mesh_tex_class};
use manifold_assets::{
    DeformBvhMeta, GpuBvhNode, GpuMeshInst, GpuMeshTri, INST_CUTOUT_LEVEL_MASK, INST_CUTOUT_LEVEL_SHIFT,
    INST_FLAG_NO_PRIMARY, INST_FLAG_SHADOW_ONLY, INST_FLAG_VIEWMODEL, MAX_LEAF_TRIS, MESH_TEX_SIZE, MeshGpuFrame,
    invert_c2l,
};
use manifold_core::topo::{pass_sight, unfold_within};
use manifold_core::view::Camera;
use manifold_core::world::World;
use std::collections::HashMap;

/// Cells around the camera within which instance distances are measured through portals
/// ([`unfold_within`]); farther or unreachable instances use this distance.
pub(crate) const CUTOUT_LOD_RANGE: f32 = 48.0;
/// Most cells the distance flood visits per view.
pub(crate) const CUTOUT_LOD_MAX_CELLS: usize = 8192;
/// Highest level the 4-bit field holds ([`INST_CUTOUT_LEVEL_MASK`]); the shader clamps to the
/// texture array's last level.
pub(crate) const CUTOUT_LEVEL_MAX: u32 = INST_CUTOUT_LEVEL_MASK;

const CLEAR_LEVEL_MASK: u32 = !(INST_CUTOUT_LEVEL_MASK << INST_CUTOUT_LEVEL_SHIFT);

/// Sentinel stored in `mesh_prev[i*4 + 3].y` (`0.0_f32`) when instance `i` has rigid motion
/// only (no previous deformed triangle slice).
pub(crate) const PREV_TRI_NONE: u32 = 0;

/// Largest previous-frame triangle base offset (`vec4` index) representable by [`pack_prev_tri_base`].
const PREV_TRI_BASE_MAX: u32 = (1 << 28) - 2;

/// Encode a `mesh_prev` deformed-triangle base offset (`vec4` index) as a positive normal `f32`
/// via `manifold_core::visuals::pack_word(base_vec4 + 1)`, so GPUs with FTZ never flush small
/// offsets to zero and `0.0_f32` unambiguously denotes [`PREV_TRI_NONE`].
#[inline]
pub(crate) fn pack_prev_tri_base(base_vec4: u32) -> f32 {
    manifold_core::visuals::pack_word(base_vec4 + 1)
}

/// Inverse of [`pack_prev_tri_base`], matching the unpack logic in `gbuffer.wgsl`.
#[cfg(test)]
fn unpack_prev_tri_base(v: f32) -> Option<u32> {
    let raw = v.to_bits();
    if raw == 0 || raw == 0xFFFF_FFFF || (raw & 0x7F80_0000) == 0x7F80_0000 || (raw & 0x0080_0000) == 0 {
        return None;
    }
    let p = (raw & 0x007F_FFFF) | (((raw >> 24) & 0x1F) << 23);
    p.checked_sub(1)
}

#[derive(Clone, Copy)]
struct PrevRigidPose {
    mesh_id: u32,
    c2l: [[f32; 4]; 3],
    l2c: [[f32; 4]; 3],
}

enum PrevPoseSlot {
    Single(PrevRigidPose),
    Multi(Vec<PrevRigidPose>),
}

impl PrevPoseSlot {
    fn push(&mut self, pose: PrevRigidPose) {
        match self {
            Self::Single(first) => {
                let f = *first;
                *self = Self::Multi(vec![f, pose]);
            }
            Self::Multi(list) => list.push(pose),
        }
    }

    fn best_match(&self, mesh_id: u32, cur_l2c: &[[f32; 4]; 3]) -> Option<PrevRigidPose> {
        match self {
            Self::Single(p) => (p.mesh_id == mesh_id).then_some(*p),
            Self::Multi(list) => {
                let mut best: Option<(f32, PrevRigidPose)> = None;
                for &p in list {
                    if p.mesh_id != mesh_id {
                        continue;
                    }
                    let dx = p.l2c[0][3] - cur_l2c[0][3];
                    let dy = p.l2c[1][3] - cur_l2c[1][3];
                    let dz = p.l2c[2][3] - cur_l2c[2][3];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if best.is_none_or(|(bd2, _)| d2 < bd2) {
                        best = Some((d2, p));
                    }
                }
                best.map(|(_, p)| p)
            }
        }
    }
}

/// Inputs of the instance-preparation hook for one frame (built in `upload_frame_instances`).
#[allow(dead_code)]
pub(crate) struct InstanceCtx<'a> {
    pub camera: Camera,
    pub config: RenderConfig,
    /// Effective model of this frame (Physical only when the physical set is prepared).
    pub shading: ShadingModel,
    pub render_size: (u32, u32),
    pub output_size: (u32, u32),
    /// `scene.world`.
    pub world: Option<&'a World>,
    /// The mesh frame whose instances were sorted.
    pub frame: &'a MeshGpuFrame,
    /// `Renderer::large_mesh_texture_size()`.
    pub large_tex_size: u32,
    /// `scene.reset_history`.
    pub reset: bool,
}

/// Level for an instance `distance` cells away (closest approach in the camera's unfolded chart)
/// whose cut-out triangles have `texels_per_cell` level-0 texels per cell:
/// `floor(log2(texels per output pixel))`, clamped to `0..=CUTOUT_LEVEL_MAX`; `0` for any
/// non-finite or non-positive input. Texels per pixel =
/// `texels_per_cell * distance * 2 * tan_half_fov / output_height`.
pub(crate) fn cutout_level(distance: f32, texels_per_cell: f32, tan_half_fov: f32, output_height: u32) -> u32 {
    if !distance.is_finite()
        || distance <= 0.0
        || !texels_per_cell.is_finite()
        || texels_per_cell <= 0.0
        || !tan_half_fov.is_finite()
        || tan_half_fov <= 0.0
        || output_height == 0
    {
        return 0;
    }
    let tpp = texels_per_cell * distance * 2.0 * tan_half_fov / output_height as f32;
    if !tpp.is_finite() || tpp <= 1.0 {
        return 0;
    }
    tpp.log2().floor().clamp(0.0, CUTOUT_LEVEL_MAX as f32) as u32
}

/// Median, over the cut-out textured triangles `tris` (cutoff byte `> 0`, `tex_layer` of class `00`
/// or `10`), of `sqrt(uv_area / geo_area) * side` texels per local unit (`side` = `256` for class
/// `00` and `large_size` for class `10`, without instance scale). `None` when there is no such
/// triangle or no finite positive density.
pub(crate) fn cutout_texel_density(tris: &[GpuMeshTri], large_size: u32) -> Option<f32> {
    let mut vals: Vec<f32> = Vec::new();
    let large_side = large_size.max(1) as f32;
    for tri in tris {
        if ((tri.material >> 8) & 0xFF) == 0 {
            continue;
        }
        let side = match mesh_tex_class(tri.tex_layer) {
            Some(MeshTexClass::Standard) => MESH_TEX_SIZE as f32,
            Some(MeshTexClass::Large) => large_side,
            Some(MeshTexClass::Huge) | None => continue,
        };
        let e1 = tri.e1;
        let e2 = tri.e2;
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let geo2 = (cx * cx + cy * cy + cz * cz).sqrt();
        if !geo2.is_finite() || geo2 <= 1.0e-12 {
            continue;
        }
        let du1 = tri.uv01[2] - tri.uv01[0];
        let dv1 = tri.uv01[3] - tri.uv01[1];
        let du2 = tri.uv2[0] - tri.uv01[0];
        let dv2 = tri.uv2[1] - tri.uv01[1];
        let uv2 = (du1 * dv2 - dv1 * du2).abs();
        if !uv2.is_finite() || uv2 <= 0.0 {
            continue;
        }
        let d = (uv2 / geo2).sqrt() * side;
        if d.is_finite() && d > 0.0 {
            vals.push(d);
        }
    }
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) { Some(0.5 * (vals[mid - 1] + vals[mid])) } else { Some(vals[mid]) }
}

fn frame_nodes(f: &MeshGpuFrame, first: u32, count: u32) -> Option<&[GpuBvhNode]> {
    f.node_slice(first, count)
}

fn frame_tris(f: &MeshGpuFrame, first: u32, count: u32) -> Option<&[GpuMeshTri]> {
    f.tri_slice(first, count)
}

fn instance_cutout_density(frame: &MeshGpuFrame, inst: &GpuMeshInst, large_tex_size: u32) -> Option<f32> {
    let nodes = frame_nodes(frame, inst.bvh_root, inst.meta[1])?;
    let first_tri = inst.meta[3];
    let mut end_tri = first_tri;
    for node in nodes {
        let tri_cnt = (node.leaf_info >> 24).min(MAX_LEAF_TRIS);
        if tri_cnt > 0 {
            let tri_first = node.leaf_info & 0x00FF_FFFF;
            end_tri = end_tri.max(tri_first.saturating_add(tri_cnt));
        }
    }
    let tri_count = end_tri.saturating_sub(first_tri);
    if tri_count == 0 {
        return None;
    }
    let tris = frame_tris(frame, first_tri, tri_count)?;
    cutout_texel_density(tris, large_tex_size)
}

type MeshTriGeom = [[f32; 3]; 3];

struct PrevDeformMesh {
    /// Mesh-order triangles `[v0, e1, e2]` from the previous frame.
    tris: Vec<MeshTriGeom>,
}

/// Extract `[v0, e1, e2]` in mesh order from a posed BVH's triangle slice using `meta.order`.
fn extract_mesh_order_tris(frame: &MeshGpuFrame, meta: &DeformBvhMeta) -> Option<Vec<MeshTriGeom>> {
    let n = meta.tri_count as usize;
    if n == 0 || meta.order.len() != n {
        return None;
    }
    let slice = frame.tri_slice(meta.first_tri, meta.tri_count)?;
    if meta.order.iter().any(|&orig| orig as usize >= n) {
        return None;
    }
    let mut out = vec![[[0.0f32; 3]; 3]; n];
    for (k, &orig) in meta.order.iter().enumerate() {
        let t = &slice[k];
        out[orig as usize] = [t.v0, t.e1, t.e2];
    }
    Some(out)
}

/// Persistent CPU state for per-view instance preparation (cut-out mip-level density cache,
/// scratch buffers for portal unfolding, previous-frame object motion history, and test override).
#[derive(Default)]
pub(crate) struct InstancePrep {
    density: HashMap<(u32, u32, u32), Option<f32>>,
    pub(crate) override_level: Option<u32>,
    unfold_order: Vec<(u32, u32, u32)>,
    cell_spans: Vec<(u32, u32)>,
    inst_densities: Vec<Option<f32>>,
    last_unfold_cells: usize,
    prev_poses: HashMap<(u64, u32), PrevPoseSlot>,
    next_poses: HashMap<(u64, u32), PrevPoseSlot>,
    prev_deform: HashMap<(u64, u32), PrevDeformMesh>,
    next_deform: HashMap<(u64, u32), PrevDeformMesh>,
}

impl InstancePrep {
    /// Drop all retained per-object motion history (called when a frame has no mesh instances).
    pub(crate) fn clear_motion_history(&mut self) {
        self.prev_poses.clear();
        self.next_poses.clear();
        self.prev_deform.clear();
        self.next_deform.clear();
    }

    /// Build the `mesh_prev` storage-buffer payload (4 `vec4<f32>` per sorted instance, followed
    /// by previous-frame deformed `(v0, e1, e2)` triples of 3 `vec4<f32>` per triangle for
    /// tracked deforming meshes) and advance retained previous-frame poses and deformed geometry.
    /// Returns `true` when at least one instance carries a valid previous-frame pose (`out_prev`
    /// is non-empty); returns `false` and clears `out_prev` when every instance falls back to
    /// camera motion.
    pub(crate) fn prepare_motion(
        &mut self,
        sorted_insts: &[GpuMeshInst],
        orig_order: &[usize],
        frame: &MeshGpuFrame,
        reset: bool,
        max_prev_vec4s: usize,
        out_prev: &mut Vec<[f32; 4]>,
    ) -> bool {
        out_prev.clear();
        if frame.instance_motion_keys.is_empty() || sorted_insts.is_empty() {
            self.prev_poses.clear();
            self.prev_deform.clear();
            return false;
        }
        debug_assert_eq!(sorted_insts.len(), orig_order.len());

        let header_len = sorted_insts.len().saturating_mul(4);
        if header_len > max_prev_vec4s {
            self.prev_poses.clear();
            self.prev_deform.clear();
            return false;
        }

        let none_bits = f32::from_bits(PREV_TRI_NONE);
        debug_assert_eq!(PREV_TRI_NONE, 0);
        out_prev.resize(header_len, [0.0; 4]);

        // Map `first_tri -> index` in `frame.deform_bvhs` and lazily extract mesh-order triangles.
        let mut deform_by_first: HashMap<u32, usize> = HashMap::new();
        let mut cur_deform_cache: Vec<Option<Option<Vec<MeshTriGeom>>>> = Vec::new();
        if !frame.deform_bvhs.is_empty() {
            deform_by_first.reserve(frame.deform_bvhs.len());
            for (idx, meta) in frame.deform_bvhs.iter().enumerate() {
                deform_by_first.insert(meta.first_tri, idx);
            }
            cur_deform_cache.resize_with(frame.deform_bvhs.len(), || None);
        }
        let mut uploaded_deform_base: HashMap<(u64, u32), u32> = HashMap::new();

        self.next_poses.clear();
        self.next_deform.clear();
        let mut any_valid = false;

        for (sorted_idx, (inst, &orig_idx)) in sorted_insts.iter().zip(orig_order.iter()).enumerate() {
            let key = frame.instance_motion_key(orig_idx);
            if key == 0 || (inst.meta[2] & (INST_FLAG_VIEWMODEL | INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_PRIMARY)) != 0 {
                continue;
            }
            let Some(cur_l2c) = invert_c2l(inst) else {
                continue;
            };
            let cur_c2l = [inst.c2l_row0, inst.c2l_row1, inst.c2l_row2];
            let entry = PrevRigidPose { mesh_id: inst.meta[0], c2l: cur_c2l, l2c: cur_l2c };
            self.next_poses
                .entry((key, inst.cell))
                .and_modify(|slot| slot.push(entry))
                .or_insert(PrevPoseSlot::Single(entry));

            let deform_idx = deform_by_first.get(&inst.meta[3]).copied();
            if let Some(d_idx) = deform_idx {
                let meta = &frame.deform_bvhs[d_idx];
                let cur_tris_opt = cur_deform_cache[d_idx].get_or_insert_with(|| extract_mesh_order_tris(frame, meta));
                let deform_key = (key, inst.meta[0]);
                if let Some(cur_tris) = cur_tris_opt.as_ref()
                    && !self.next_deform.contains_key(&deform_key)
                {
                    self.next_deform.insert(deform_key, PrevDeformMesh { tris: cur_tris.clone() });
                }
            }

            if reset {
                continue;
            }
            let Some(slot) = self.prev_poses.get(&(key, inst.cell)) else {
                continue;
            };
            let Some(prev) = slot.best_match(inst.meta[0], &cur_l2c) else {
                continue;
            };
            let rigid_changed = prev.c2l != cur_c2l;

            let mut deform_changed = false;
            let mut prev_tri_base: Option<u32> = None;
            if let Some(d_idx) = deform_idx {
                let meta = &frame.deform_bvhs[d_idx];
                if let Some(prev_def) = self.prev_deform.get(&(key, inst.meta[0]))
                    && prev_def.tris.len() == meta.tri_count as usize
                    && let Some(Some(Some(cur_tris))) = cur_deform_cache.get(d_idx)
                    && prev_def.tris != *cur_tris
                {
                    deform_changed = true;
                    if let Some(&existing_base) = uploaded_deform_base.get(&(key, meta.first_tri)) {
                        prev_tri_base = Some(existing_base);
                    } else {
                        let need = meta.tri_count as usize * 3;
                        if out_prev.len().saturating_add(need) <= max_prev_vec4s
                            && let Ok(base_vec4) = u32::try_from(out_prev.len())
                            && base_vec4 <= PREV_TRI_BASE_MAX
                        {
                            out_prev.reserve(need);
                            for &orig in &meta.order {
                                let [v0, e1, e2] = prev_def.tris[orig as usize];
                                out_prev.push([v0[0], v0[1], v0[2], 0.0]);
                                out_prev.push([e1[0], e1[1], e1[2], 0.0]);
                                out_prev.push([e2[0], e2[1], e2[2], 0.0]);
                            }
                            uploaded_deform_base.insert((key, meta.first_tri), base_vec4);
                            prev_tri_base = Some(base_vec4);
                        }
                    }
                }
            }

            if !rigid_changed && !deform_changed {
                // Stationary and un-deformed: exact fallback to static camera motion (0 delta).
                continue;
            }
            let base = sorted_idx * 4;
            out_prev[base] = prev.l2c[0];
            out_prev[base + 1] = prev.l2c[1];
            out_prev[base + 2] = prev.l2c[2];
            let tri_base_f32 = prev_tri_base.map_or(none_bits, pack_prev_tri_base);
            out_prev[base + 3] = [1.0, tri_base_f32, 0.0, 0.0];
            any_valid = true;
        }

        std::mem::swap(&mut self.prev_poses, &mut self.next_poses);
        self.next_poses.clear();
        std::mem::swap(&mut self.prev_deform, &mut self.next_deform);
        self.next_deform.clear();
        if !any_valid {
            out_prev.clear();
        }
        any_valid
    }

    pub(crate) fn prepare(&mut self, insts: &mut [GpuMeshInst], ctx: &InstanceCtx<'_>) {
        if ctx.shading != ShadingModel::Physical {
            return;
        }
        if let Some(level) = self.override_level {
            let lv = level.min(CUTOUT_LEVEL_MAX);
            for inst in insts {
                if inst.meta[2] & INST_FLAG_VIEWMODEL != 0 {
                    inst.meta[2] &= CLEAR_LEVEL_MASK;
                } else {
                    inst.meta[2] = (inst.meta[2] & CLEAR_LEVEL_MASK) | (lv << INST_CUTOUT_LEVEL_SHIFT);
                }
            }
            return;
        }
        if ctx.reset || self.density.len() > 4_096 {
            self.density.clear();
        }
        let Some(world) = ctx.world else {
            for inst in insts {
                inst.meta[2] &= CLEAR_LEVEL_MASK;
            }
            return;
        };

        // 1. Resolve cut-out texel density per mesh instance (cached by mesh id, node count, first_tri).
        self.inst_densities.clear();
        self.inst_densities.reserve(insts.len());
        let mut any_cutout = false;
        for inst in insts.iter() {
            if inst.meta[2] & INST_FLAG_VIEWMODEL != 0 {
                self.inst_densities.push(None);
                continue;
            }
            let key = (inst.meta[0], inst.meta[1], inst.meta[3]);
            let d = *self
                .density
                .entry(key)
                .or_insert_with(|| instance_cutout_density(ctx.frame, inst, ctx.large_tex_size));
            if d.is_some() {
                any_cutout = true;
            }
            self.inst_densities.push(d);
        }
        if !any_cutout {
            for inst in insts {
                inst.meta[2] &= CLEAR_LEVEL_MASK;
            }
            return;
        }

        // 2. Unfold portal-visible cells around the camera and index entries by cell id.
        let cam_xy = [ctx.camera.pos[0], ctx.camera.pos[1]];
        let unfolded =
            unfold_within(world, ctx.camera.cell, cam_xy, CUTOUT_LOD_RANGE, CUTOUT_LOD_MAX_CELLS, pass_sight);
        self.last_unfold_cells = unfolded.len();

        self.unfold_order.clear();
        self.unfold_order.reserve(unfolded.len());
        for (idx, u) in unfolded.iter().enumerate() {
            self.unfold_order.push((u.cell, u.depth, idx as u32));
        }
        self.unfold_order.sort_unstable();

        self.cell_spans.clear();
        self.cell_spans.resize(world.len(), (0, 0));
        let mut i = 0usize;
        while i < self.unfold_order.len() {
            let cell = self.unfold_order[i].0 as usize;
            let start = i as u32;
            while i < self.unfold_order.len() && self.unfold_order[i].0 as usize == cell {
                i += 1;
            }
            if let Some(slot) = self.cell_spans.get_mut(cell) {
                *slot = (start, i as u32 - start);
            }
        }

        // 3. Stamp level per instance from closest unfolded horizontal distance and instance scale.
        let tan_half_fov = (ctx.camera.fov_y * 0.5).tan();
        let out_h = ctx.output_size.1;
        for (inst, &dens) in insts.iter_mut().zip(self.inst_densities.iter()) {
            let Some(density) = dens else {
                inst.meta[2] &= CLEAR_LEVEL_MASK;
                continue;
            };
            let cx = 0.5 * (inst.cell_aabb_min[0] + inst.cell_aabb_max[0]);
            let cy = 0.5 * (inst.cell_aabb_min[1] + inst.cell_aabb_max[1]);
            let dx_box = (inst.cell_aabb_max[0] - inst.cell_aabb_min[0]).max(0.0);
            let dy_box = (inst.cell_aabb_max[1] - inst.cell_aabb_min[1]).max(0.0);
            let half_diag = 0.5 * dx_box.hypot(dy_box);

            let (start, count) = self.cell_spans.get(inst.cell as usize).copied().unwrap_or((0, 0));
            let mut min_dist = if count == 0 { CUTOUT_LOD_RANGE } else { f32::INFINITY };
            for &(_, _, u_idx) in &self.unfold_order[start as usize..(start + count) as usize] {
                let p = unfolded[u_idx as usize].to_root.point([cx, cy]);
                let d = ((p[0] - cam_xy[0]).hypot(p[1] - cam_xy[1]) - half_diag).max(0.0);
                min_dist = min_dist.min(d);
            }

            let scale_inv = (inst.c2l_row0[0] * inst.c2l_row0[0]
                + inst.c2l_row0[1] * inst.c2l_row0[1]
                + inst.c2l_row0[2] * inst.c2l_row0[2])
                .sqrt();
            let lv = cutout_level(min_dist, density * scale_inv, tan_half_fov, out_h);
            inst.meta[2] = (inst.meta[2] & CLEAR_LEVEL_MASK) | (lv << INST_CUTOUT_LEVEL_SHIFT);
        }
    }
}

impl Renderer {
    /// Override the cut-out mip level stamped onto non-view-model instances in physical mode
    /// (`None` restores automatic distance-based selection). Ignored in stylised mode.
    #[doc(hidden)]
    pub fn set_cutout_level_override(&mut self, level: Option<u32>) {
        self.instances.override_level = level;
    }

    /// Sorted mesh instances as last prepared and uploaded to the GPU (indexed by G-buffer mesh
    /// hits).
    #[doc(hidden)]
    pub fn prepared_mesh_instances(&self) -> &[GpuMeshInst] {
        &self.mesh_insts_sorted
    }

    /// Number of portal-unfolded cell images visited by the last automatic cut-out level pass.
    #[doc(hidden)]
    pub fn last_cutout_unfold_cells(&self) -> usize {
        self.instances.last_unfold_cells
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_assets::NO_MESH_TEX;
    use manifold_assets::math::pack_tri_material;

    fn card_tri(tex_layer: u32, cutoff: f32) -> GpuMeshTri {
        GpuMeshTri {
            v0: [0.0, 0.0, 0.0],
            tex_layer,
            e1: [1.0, 0.0, 0.0],
            rgba: 0xFFFF_FFFF,
            e2: [0.0, 0.0, 1.0],
            rough_emit: 0,
            normals: [0; 3],
            material: pack_tri_material(0.0, cutoff),
            uv01: [0.0, 0.0, 1.0, 0.0],
            uv2: [0.0, 1.0, 0.0, 0.0],
        }
    }

    #[test]
    fn level_follows_the_footprint() {
        let tan30 = 30.0_f32.to_radians().tan();
        assert_eq!(cutout_level(0.0, 256.0, tan30, 1080), 0);
        assert_eq!(cutout_level(-5.0, 256.0, tan30, 1080), 0);
        assert_eq!(cutout_level(f32::NAN, 256.0, tan30, 1080), 0);
        assert_eq!(cutout_level(f32::INFINITY, 256.0, tan30, 1080), 0);
        assert_eq!(cutout_level(10.0, f32::NAN, tan30, 1080), 0);
        assert_eq!(cutout_level(10.0, 0.0, tan30, 1080), 0);
        assert_eq!(cutout_level(10.0, 256.0, 0.0, 1080), 0);
        assert_eq!(cutout_level(10.0, 256.0, tan30, 0), 0);

        // Hand-computed point: 256-texel card of 1 cell at 32 cells, fov 60 deg, 1080 output rows.
        // tpp = 256 * 32 * 2 * tan(30 deg) / 1080 = 8.760 -> floor(log2(8.760)) = 3.
        assert_eq!(cutout_level(32.0, 256.0, tan30, 1080), 3);
        // Very far -> clamped at CUTOUT_LEVEL_MAX (15).
        assert_eq!(cutout_level(1.0e9, 1024.0, tan30, 1080), CUTOUT_LEVEL_MAX);

        // Non-decreasing in distance and in texel density.
        let mut prev_d = 0;
        for d in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 256.0] {
            let lv = cutout_level(d, 256.0, tan30, 1080);
            assert!(lv >= prev_d, "level decreased at distance {d}: {lv} < {prev_d}");
            prev_d = lv;
        }
        let mut prev_t = 0;
        for tpc in [16.0, 64.0, 256.0, 1024.0, 4096.0] {
            let lv = cutout_level(16.0, tpc, tan30, 1080);
            assert!(lv >= prev_t, "level decreased at density {tpc}: {lv} < {prev_t}");
            prev_t = lv;
        }
    }

    #[test]
    fn density_of_a_card() {
        let t = card_tri(MeshTexClass::Standard.word(0), 0.5);
        let d = cutout_texel_density(&[t, t], 1024).expect("cutout density");
        assert!((d - 256.0).abs() < 1.0e-3, "expected 256, got {d}");

        let t_large = card_tri(MeshTexClass::Large.word(0), 0.5);
        let dl = cutout_texel_density(&[t_large], 1024).expect("large cutout density");
        assert!((dl - 1024.0).abs() < 1.0e-3, "expected 1024, got {dl}");
        let dl_base = cutout_texel_density(&[t_large], 256).expect("reduced large cutout density");
        assert!((dl_base - 256.0).abs() < 1.0e-3, "expected 256, got {dl_base}");

        // Opaque mesh, huge class (11), and NO_MESH_TEX are ignored.
        let opaque = card_tri(MeshTexClass::Standard.word(0), 0.0);
        let huge = card_tri(MeshTexClass::Huge.word(0), 0.5);
        let untex = card_tri(NO_MESH_TEX, 0.5);
        assert_eq!(cutout_texel_density(&[opaque, huge, untex], 1024), None);
    }

    #[test]
    fn stylised_prepare_is_a_no_op() {
        let mut insts: [GpuMeshInst; 3] = std::array::from_fn(|i| GpuMeshInst {
            cell_aabb_min: [0.0; 3],
            cell: i as u32,
            cell_aabb_max: [1.0; 3],
            bvh_root: 0,
            c2l_row0: [1.0, 0.0, 0.0, 0.0],
            c2l_row1: [0.0, 1.0, 0.0, 0.0],
            c2l_row2: [0.0, 0.0, 1.0, 0.0],
            meta: [i as u32, 1, 0, 0],
            extra: [0; 4],
        });
        let before = bytemuck::cast_slice::<_, u8>(&insts).to_vec();
        let empty = MeshGpuFrame::default();
        let ctx = InstanceCtx {
            camera: Camera::default(),
            config: RenderConfig::default(),
            shading: ShadingModel::Stylised,
            render_size: (256, 144),
            output_size: (256, 144),
            world: None,
            frame: &empty,
            large_tex_size: MESH_TEX_SIZE,
            reset: true,
        };
        let mut prep = InstancePrep { override_level: Some(4), ..Default::default() };
        prep.prepare(&mut insts, &ctx);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&insts), before.as_slice());
    }

    #[test]
    fn rigid_motion_tracks_moves_resets_and_cell_changes() {
        use manifold_assets::{MeshTilt, make_gpu_mesh_inst_tilted};

        let make_inst = |cell: u32, pos: [f32; 3], yaw: f32| {
            make_gpu_mesh_inst_tilted(cell, pos, yaw, MeshTilt::NONE, 1.0, false, 0, 1, 0, [-0.2; 3], [0.2; 3], 7, 0)
        };

        let mut prep = InstancePrep::default();
        let mut out = Vec::new();

        // Frame 0: initial pose (no previous history -> invalid).
        let inst0 = make_inst(3, [0.4, 0.5, 0.0], 0.0);
        let f0 = MeshGpuFrame { instances: vec![inst0], instance_motion_keys: vec![42], ..MeshGpuFrame::new() };
        assert!(!prep.prepare_motion(&f0.instances, &[0], &f0, false, 4096, &mut out));
        assert!(out.is_empty());

        // Frame 1: exact same pose -> stationary shortcut, still falls back cleanly.
        assert!(!prep.prepare_motion(&f0.instances, &[0], &f0, false, 4096, &mut out));
        assert!(out.is_empty());

        // Frame 2: translated and rotated in the same cell -> valid with frame 1's l2c.
        let inst2 = make_inst(3, [0.6, 0.5, 0.1], 0.3);
        let f2 = MeshGpuFrame { instances: vec![inst2], instance_motion_keys: vec![42], ..MeshGpuFrame::new() };
        assert!(prep.prepare_motion(&f2.instances, &[0], &f2, false, 4096, &mut out));
        assert_eq!(out.len(), 4);
        let expect_l2c = invert_c2l(&inst0).unwrap();
        assert_eq!(out[0], expect_l2c[0]);
        assert_eq!(out[1], expect_l2c[1]);
        assert_eq!(out[2], expect_l2c[2]);
        assert_eq!(out[3][0], 1.0);
        assert_eq!(out[3][1].to_bits(), PREV_TRI_NONE);

        // Frame 3: reset = true -> invalid on this frame, but records frame 3's pose for frame 4.
        let inst3 = make_inst(3, [0.7, 0.5, 0.1], 0.5);
        let f3 = MeshGpuFrame { instances: vec![inst3], instance_motion_keys: vec![42], ..MeshGpuFrame::new() };
        assert!(!prep.prepare_motion(&f3.instances, &[0], &f3, true, 4096, &mut out));
        assert!(out.is_empty());

        // Frame 4: moved again -> valid with frame 3's pose.
        let inst4 = make_inst(3, [0.8, 0.5, 0.1], 0.6);
        let f4 = MeshGpuFrame { instances: vec![inst4], instance_motion_keys: vec![42], ..MeshGpuFrame::new() };
        assert!(prep.prepare_motion(&f4.instances, &[0], &f4, false, 4096, &mut out));
        assert_eq!(out[0], invert_c2l(&inst3).unwrap()[0]);

        // Frame 5: jumped to a different cell with no prior copy -> falls back to camera motion.
        let inst5 = make_inst(9, [0.5, 0.5, 0.0], 0.0);
        let f5 = MeshGpuFrame { instances: vec![inst5], instance_motion_keys: vec![42], ..MeshGpuFrame::new() };
        assert!(!prep.prepare_motion(&f5.instances, &[0], &f5, false, 4096, &mut out));
        assert!(out.is_empty());
    }

    #[test]
    fn deforming_motion_realigns_triangles_across_bvh_reorders_and_dedups_copies() {
        use manifold_assets::{MeshTilt, make_gpu_mesh_inst_tilted};

        let tri_at = |v0: [f32; 3], e1: [f32; 3], e2: [f32; 3]| GpuMeshTri {
            v0,
            tex_layer: NO_MESH_TEX,
            e1,
            rgba: 0xFFFF_FFFF,
            e2,
            rough_emit: 0,
            normals: [0; 3],
            material: 0,
            uv01: [0.0; 4],
            uv2: [0.0; 4],
        };
        let inst_in = |cell: u32| {
            make_gpu_mesh_inst_tilted(
                cell,
                [0.5, 0.5, 0.0],
                0.0,
                MeshTilt::NONE,
                1.0,
                false,
                0,
                1,
                0,
                [-0.5; 3],
                [0.5; 3],
                3,
                0,
            )
        };

        // Frame 0: two triangles in BVH order [mesh_tri 0, mesh_tri 1], two portal copies (cells 1 and 2).
        let t0_a = tri_at([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let t0_b = tri_at([0.0, 0.0, 1.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]);
        let f0 = MeshGpuFrame {
            tris: vec![t0_a, t0_b],
            instances: vec![inst_in(1), inst_in(2)],
            instance_motion_keys: vec![99, 99],
            deform_bvhs: vec![DeformBvhMeta { first_tri: 0, tri_count: 2, order: vec![0, 1] }],
            ..MeshGpuFrame::new()
        };

        let mut prep = InstancePrep::default();
        let mut out = Vec::new();
        assert!(!prep.prepare_motion(&f0.instances, &[0, 1], &f0, false, 4096, &mut out));

        // Frame 1: vertices deformed AND SAH rebuild swapped BVH order to [mesh_tri 1, mesh_tri 0]!
        let t1_b = tri_at([0.0, 0.0, 1.2], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]);
        let t1_a = tri_at([0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let f1 = MeshGpuFrame {
            tris: vec![t1_b, t1_a],
            instances: vec![inst_in(1), inst_in(2)],
            instance_motion_keys: vec![99, 99],
            deform_bvhs: vec![DeformBvhMeta { first_tri: 0, tri_count: 2, order: vec![1, 0] }],
            ..MeshGpuFrame::new()
        };
        assert!(prep.prepare_motion(&f1.instances, &[0, 1], &f1, false, 4096, &mut out));

        // Header = 2 instances * 4 = 8 vec4s; tail = 2 tris * 3 = 6 vec4s (deduplicated across both copies!).
        assert_eq!(out.len(), 8 + 6);
        assert_eq!(out[3][0], 1.0);
        assert_eq!(out[7][0], 1.0);
        let v3 = out[3][1];
        let v7 = out[7][1];
        assert!(!v3.is_subnormal() && v3.is_finite() && v3 > 0.0, "out[3][1] must be normal f32, got {v3:?}");
        assert!(!v7.is_subnormal() && v7.is_finite() && v7 > 0.0, "out[7][1] must be normal f32, got {v7:?}");
        assert_eq!(v3.to_bits(), pack_prev_tri_base(8).to_bits());
        assert_eq!(v7.to_bits(), pack_prev_tri_base(8).to_bits());
        assert_eq!(unpack_prev_tri_base(v3), Some(8));
        assert_eq!(unpack_prev_tri_base(v7), Some(8));
        // BVH slot 0 on frame 1 is mesh_tri 1 -> must hold frame 0's `t0_b`.
        assert_eq!(out[8], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(out[9], [0.5, 0.0, 0.0, 0.0]);
        assert_eq!(out[10], [0.0, 0.5, 0.0, 0.0]);
        // BVH slot 1 on frame 1 is mesh_tri 0 -> must hold frame 0's `t0_a`.
        assert_eq!(out[11], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out[12], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(out[13], [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn prev_tri_base_encoding_is_strictly_normal_and_round_trips() {
        for base in [0u32, 4, 8, 1024, 0x007F_FFFE, 0x007F_FFFF, PREV_TRI_BASE_MAX] {
            let v = pack_prev_tri_base(base);
            assert!(!v.is_subnormal() && v.is_finite() && v > 0.0, "base {base} encoded to non-normal {v:?}");
            assert_eq!(unpack_prev_tri_base(v), Some(base), "base {base} failed round-trip");
        }
        assert_eq!(unpack_prev_tri_base(f32::from_bits(PREV_TRI_NONE)), None);
        assert_eq!(unpack_prev_tri_base(f32::from_bits(0xFFFF_FFFF)), None);
        assert_eq!(unpack_prev_tri_base(f32::INFINITY), None);
        assert_eq!(unpack_prev_tri_base(f32::NAN), None);
        assert_eq!(unpack_prev_tri_base(f32::from_bits(8)), None);
    }
}
