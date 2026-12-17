//! Ray traversal for the CPU reference: cell-and-portal march, stackless BVH mesh traversal,
//! and visible area-light intersection.
//!
//! Geometry traversal mirrors `debug_cpu::trace_primary_with_mesh_layers` and the private BVH
//! intersection helpers in `manifold_assets::bvh` (`cpu_ray_instances`, `ray_aabb_intersects`,
//! `ray_tri_hit_uv`, `shading_normal_facing`, `tri_alpha_layers`).

use super::lights::{LightImage, image_overlaps_cell_column, intersect_visible_light, light_unfold_origin};
use super::sampling::{cross3, dot3, normalize3};
use super::scene::{REF_LIGHT_UNFOLD_MAX_CELLS, RefScene, RefTextures};
use super::textures;
use manifold_assets::math::{oct_decode_snorm16, sub3, unpack_rgba8};
use manifold_assets::{
    BVH_SENTINEL, GpuMeshInst, GpuMeshTri, INST_FLAG_NO_PRIMARY, INST_FLAG_NO_SECONDARY, INST_FLAG_NO_SHADOW,
    INST_FLAG_SHADOW_ONLY, INST_FLAG_VIEWMODEL, MAX_LEAF_TRIS, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW,
    VIEW_MODEL_REACH,
};
use manifold_core::consts::{EPS, mat};
use manifold_core::gpu::{GpuCell, LightBake, pack_cell};
use manifold_core::march::{Surf, entry_below_floor, march, snap_to_edge};
use manifold_core::solid::{SlabPart, Tag, open_boundary_edge, ray_solid_at};
use manifold_core::topo::{EDGE_N, Xf, pass_link, unfold_within, xf_of};
use manifold_core::world::CellId;

/// Minimum hit distance for mesh AABB and triangle intersection (copied from `manifold_assets::bvh::RAY_T_MIN`).
const RAY_T_MIN: f32 = 1.0e-5;

/// Class of ray being traced, controlling mesh instance flag filters and visible-light tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RayKind {
    Camera,
    /// Primary G-buffer alignment ray: same mesh filters as `Camera`, skips analytic visible lights
    /// so `RefAov` matches GPU `gbuffer.wgsl` geometry (cells and meshes only).
    CameraAov,
    Secondary,
    Shadow,
}

/// What a traced ray ended on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HitKind {
    Cell { surf: Surf, index: u8, part: SlabPart },
    Mesh { inst: u32, tri: u32, bary: [f32; 2] },
    Light { light: u32, front: bool, image_centre: [f32; 3] },
    Sky,
    Void,
    Reached,
    OutOfRange,
}

/// Full geometric state of a ray intersection in the hit cell's coordinate chart.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TraceHit {
    pub kind: HitKind,
    pub cell: CellId,
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub ng: [f32; 3],
    pub ns: [f32; 3],
    /// True when the ray hits the front (outward-normal) side of the surface (for solid glass entry/exit).
    pub entering: bool,
    pub t: f32,
    pub steps: u32,
    /// Rigid transform mapping the hit cell's chart into the root (camera-cell) chart.
    pub chart: Xf,
}

/// Per-render read-only acceleration tables built once before parallel rendering begins.
pub(crate) struct Prepared<'a> {
    pub scene: &'a RefScene<'a>,
    /// Instance indices into `RefMeshes::instances`, sorted by `(cell, original_index)`.
    pub inst_order: Vec<u32>,
    /// Per-cell `(start, count)` slice into `inst_order`.
    pub inst_range: Vec<(u32, u32)>,
    /// Packed `GpuCell` for cells with a valid `FloorBlend` (`None` otherwise).
    pub blended_cells: Vec<Option<GpuCell>>,
    /// Per-cell unfolded light images in deterministic unfold order (for NEE and MIS lookup).
    pub light_images: Vec<Vec<LightImage>>,
    /// Per-cell subset of `light_images` that are visible area shapes overlapping the cell column.
    pub visible_light_images: Vec<Vec<LightImage>>,
    pub light_images_built: u64,
    pub light_images_dropped: u64,
}

impl<'a> Prepared<'a> {
    pub(crate) fn build(scene: &'a RefScene<'a>) -> Self {
        let n_cells = scene.world.len();

        let mut inst_order: Vec<u32> = Vec::new();
        let mut inst_range = vec![(0u32, 0u32); n_cells];
        if let Some(meshes) = scene.meshes {
            let mut pairs: Vec<(u32, u32)> = meshes
                .instances
                .iter()
                .enumerate()
                .filter(|(_, inst)| (inst.cell as usize) < n_cells)
                .map(|(i, inst)| (inst.cell, i as u32))
                .collect();
            pairs.sort_unstable();
            inst_order.reserve(pairs.len());
            for (cell, orig_idx) in pairs {
                let c = cell as usize;
                let entry = &mut inst_range[c];
                if entry.1 == 0 {
                    entry.0 = inst_order.len() as u32;
                }
                entry.1 += 1;
                inst_order.push(orig_idx);
            }
        }

        let empty_bake = LightBake::flat(0, 0.0);
        let blended_cells = (0..n_cells)
            .map(|id| {
                let c = scene.world.cell(id as CellId);
                let blended = c.floor_blend.is_some_and(|b| b.check().is_ok());
                let splatted = c.floor_splat.is_some_and(|s| s.check().is_ok());
                (blended || splatted).then(|| pack_cell(scene.world, &empty_bake, id as CellId))
            })
            .collect();

        let mut light_images: Vec<Vec<LightImage>> = vec![Vec::new(); n_cells];
        let mut visible_light_images: Vec<Vec<LightImage>> = vec![Vec::new(); n_cells];
        let mut light_images_built = 0u64;
        let mut light_images_dropped = 0u64;
        for (light_idx, light) in scene.lights.iter().enumerate() {
            let (cell, pos, reach) = light_unfold_origin(light);
            let unfolded =
                unfold_within(scene.world, cell, [pos[0], pos[1]], reach, REF_LIGHT_UNFOLD_MAX_CELLS, pass_link);
            if unfolded.len() >= REF_LIGHT_UNFOLD_MAX_CELLS {
                light_images_dropped += 1;
            }
            for u in unfolded {
                let xf = u.to_root.inverse();
                let img = LightImage { light: light_idx as u32, xf };
                let c = u.cell as usize;
                if let Some(slot) = light_images.get_mut(c) {
                    slot.push(img);
                    light_images_built += 1;
                    if image_overlaps_cell_column(light, &xf) {
                        visible_light_images[c].push(img);
                    }
                }
            }
        }

        Self {
            scene,
            inst_order,
            inst_range,
            blended_cells,
            light_images,
            visible_light_images,
            light_images_built,
            light_images_dropped,
        }
    }
}

fn tag_hit(tag: Tag) -> (Surf, u8, SlabPart) {
    match tag {
        Tag::Slab { edge, part } => (Surf::Wall, edge, part),
        Tag::Pillar { corner } => (Surf::Pillar, corner, SlabPart::Whole),
        Tag::ExitPanel { edge } => (Surf::ExitPanel, edge, SlabPart::Whole),
        Tag::Prop { part } => (Surf::Prop, part, SlabPart::Whole),
    }
}

#[inline]
fn inst_passes_kind(inst: &GpuMeshInst, kind: RayKind) -> bool {
    let flags = inst.meta[2];
    if flags & INST_FLAG_VIEWMODEL != 0 {
        return false;
    }
    match kind {
        RayKind::Camera | RayKind::CameraAov => flags & (INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_PRIMARY) == 0,
        RayKind::Secondary => flags & (INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY) == 0,
        RayKind::Shadow => flags & INST_FLAG_NO_SHADOW == 0,
    }
}

/// `GpuMeshTri::material` bits a ray of `kind` passes through (per-material ray masks).
#[inline]
fn tri_reject_bits(kind: RayKind) -> u32 {
    match kind {
        RayKind::Camera | RayKind::CameraAov => 0,
        RayKind::Secondary => TRI_FLAG_NO_SECONDARY,
        RayKind::Shadow => TRI_FLAG_NO_SHADOW,
    }
}

/// Level-0 alpha cut-out test matching `manifold_assets::bvh::tri_alpha_layers`.
fn alpha_at(tri: &GpuMeshTri, textures: &RefTextures<'_>, u: f32, v: f32) -> f32 {
    let base = unpack_rgba8(tri.rgba)[3];
    let Some((layer, size)) = textures::layer(textures, tri.tex_layer) else {
        return base;
    };
    let uv = tri.uv_at(u, v);
    let n = size as f32;
    let tx = ((uv[0] - uv[0].floor()) * n).floor().clamp(0.0, n - 1.0) as usize;
    let ty = ((uv[1] - uv[1].floor()) * n).floor().clamp(0.0, n - 1.0) as usize;
    base * layer[(ty * size as usize + tx) * 4 + 3] as f32 / 255.0
}

/// Copied from `manifold_assets::bvh::ray_aabb_intersects`.
#[inline]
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

/// Copied from `manifold_assets::bvh::ray_tri_hit_uv`.
const TRI_EDGE_EPS: f32 = 1.0e-5;

#[inline]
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

/// Copied from `manifold_assets::bvh::shading_normal_facing`.
#[inline]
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

struct MeshCellHit {
    t: f32,
    inst: u32,
    tri: u32,
    bary: [f32; 2],
    ng: [f32; 3],
    ns: [f32; 3],
    entering: bool,
}

/// Stackless BVH scan over `cell`'s mesh instances (mirrors `manifold_assets::bvh::cpu_ray_instances`).
fn trace_meshes_in_cell(
    p: &Prepared<'_>,
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
    tri_reject: u32,
    keep: impl Fn(&GpuMeshInst) -> bool,
) -> Option<MeshCellHit> {
    let meshes = p.scene.meshes?;
    let &(start, count) = p.inst_range.get(cell as usize)?;
    if count == 0 {
        return None;
    }
    let mut best_t = t_max;
    let mut best: Option<MeshCellHit> = None;
    let run = &p.inst_order[start as usize..(start + count) as usize];

    for &inst_idx in run {
        let inst = &meshes.instances[inst_idx as usize];
        if !keep(inst) || !manifold_assets::inst_tint::inst_is_solid(inst) {
            continue;
        }
        if !ray_aabb_intersects(ray_o, ray_d, inst.cell_aabb_min, inst.cell_aabb_max, best_t) {
            continue;
        }
        let row = |r: &[f32; 4], pt: [f32; 3], w: f32| r[0] * pt[0] + r[1] * pt[1] + r[2] * pt[2] + r[3] * w;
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
        let to_cell = |n: [f32; 3]| {
            normalize3([
                inst.c2l_row0[0] * n[0] + inst.c2l_row1[0] * n[1] + inst.c2l_row2[0] * n[2],
                inst.c2l_row0[1] * n[0] + inst.c2l_row1[1] * n[1] + inst.c2l_row2[1] * n[2],
                inst.c2l_row0[2] * n[0] + inst.c2l_row1[2] * n[1] + inst.c2l_row2[2] * n[2],
            ])
        };

        let mut node_idx = manifold_assets::bvh_ordered::ordered_bvh_entry(inst, ld);
        while node_idx != BVH_SENTINEL && (node_idx as usize) < meshes.node_count() {
            let Some(node) = meshes.node(node_idx) else {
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
                let Some(tri) = meshes.tri(tri_idx) else {
                    continue;
                };
                let Some((t_face, u, v)) = ray_tri_hit_uv(lo, ld, tri.v0, tri.e1, tri.e2, best_t) else {
                    continue;
                };
                if tri.material & tri_reject != 0 {
                    continue;
                }
                // A line triangle stands for its segment's capsule at the true radius
                // (`manifold_assets::line`); the hit is on the capsule, its normal points away from
                // the segment.
                if let Some(seg) = manifold_assets::line::line_segment(tri) {
                    let Some((t_hit, n_local)) =
                        manifold_assets::line::ray_line_hit(&seg, seg.radius, lo, ld, t_face, 1.0e-5, best_t)
                    else {
                        continue;
                    };
                    best_t = t_hit;
                    let n = to_cell(n_local);
                    let ng = if dot3(n, ray_d) < 0.0 { n } else { [-n[0], -n[1], -n[2]] };
                    best = Some(MeshCellHit {
                        t: t_hit,
                        inst: inst_idx,
                        tri: tri_idx,
                        bary: [u, v],
                        ng,
                        ns: ng,
                        entering: true,
                    });
                    continue;
                }
                let t_hit = t_face;
                let cutoff = tri.alpha_cutoff();
                if cutoff > 0.0 && alpha_at(tri, &p.scene.textures, u, v) < cutoff {
                    continue;
                }
                best_t = t_hit;
                // Outward geometric normal (CCW front face in glTF, mirrored via C2L^T).
                let ng_out = to_cell(cross3(tri.e1, tri.e2));
                let entering = dot3(ng_out, ray_d) < 0.0;
                let ng = if entering { ng_out } else { [-ng_out[0], -ng_out[1], -ng_out[2]] };
                let ns = shading_normal_facing(tri, u, v, ray_d, to_cell);
                best = Some(MeshCellHit { t: t_hit, inst: inst_idx, tri: tri_idx, bary: [u, v], ng, ns, entering });
            }
            node_idx = node.miss_skip;
        }
    }
    best
}

fn trace_visible_lights_in_cell(
    p: &Prepared<'_>,
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
) -> Option<(f32, u32, bool, [f32; 3])> {
    let vis = p.visible_light_images.get(cell as usize)?;
    if vis.is_empty() {
        return None;
    }
    let mut best_t = t_max;
    let mut best: Option<(f32, u32, bool, [f32; 3])> = None;
    for img in vis {
        let light = &p.scene.lights[img.light as usize];
        if let Some((t, front, centre)) = intersect_visible_light(light, &img.xf, ray_o, ray_d, best_t) {
            best_t = t;
            best = Some((t, img.light, front, centre));
        }
    }
    best
}

/// View-model primary-ray test in the camera cell within [`VIEW_MODEL_REACH`].
pub(crate) fn trace_view_model(p: &Prepared<'_>, cell: CellId, o: [f32; 3], d: [f32; 3]) -> Option<TraceHit> {
    let m = trace_meshes_in_cell(p, cell, o, d, VIEW_MODEL_REACH, 0, |inst| inst.meta[2] & INST_FLAG_VIEWMODEL != 0)?;
    Some(TraceHit {
        kind: HitKind::Mesh { inst: m.inst, tri: m.tri, bary: m.bary },
        cell,
        pos: [o[0] + d[0] * m.t, o[1] + d[1] * m.t, o[2] + d[2] * m.t],
        dir: d,
        ng: m.ng,
        ns: m.ns,
        entering: m.entering,
        t: m.t,
        steps: 0,
        chart: Xf::IDENTITY,
    })
}

/// Trace a ray through cells, portals, mesh BVH instances, and visible area lights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace(
    p: &Prepared<'_>,
    mut cell: CellId,
    mut o: [f32; 3],
    mut d: [f32; 3],
    mut chart: Xf,
    t_max: f32,
    kind: RayKind,
    max_steps: u32,
) -> TraceHit {
    let world = p.scene.world;
    if (cell as usize) >= world.len() {
        return TraceHit {
            kind: HitKind::OutOfRange,
            cell,
            pos: o,
            dir: d,
            ng: [0.0; 3],
            ns: [0.0; 3],
            entering: true,
            t: 0.0,
            steps: 0,
            chart,
        };
    }

    let mut t_total = 0.0f32;
    let mut steps = 0u32;

    loop {
        let remaining = t_max - t_total;
        let in_cell = march(world, cell, o, d, remaining, 0);
        let t_axis = |pos_c: f32, dir_c: f32| {
            if dir_c > 0.0 {
                (1.0 - pos_c) / dir_c
            } else if dir_c < 0.0 {
                -pos_c / dir_c
            } else {
                f32::INFINITY
            }
        };
        let (tx, ty) = (t_axis(o[0], d[0]), t_axis(o[1], d[1]));
        let (t_exit, e) = if tx < ty {
            (tx.max(0.0), if d[0] > 0.0 { 0u8 } else { 2 })
        } else {
            (ty.max(0.0), if d[1] > 0.0 { 1u8 } else { 3 })
        };

        let surface_t = (in_cell.surf != Surf::Miss).then_some(in_cell.t);
        let limit = surface_t.unwrap_or(t_exit).min(remaining.max(0.0));

        let mesh_hit =
            trace_meshes_in_cell(p, cell, o, d, limit, tri_reject_bits(kind), |inst| inst_passes_kind(inst, kind));
        let light_limit = mesh_hit.as_ref().map_or(limit, |m| m.t);
        if matches!(kind, RayKind::Camera | RayKind::Secondary)
            && let Some((lt, light, front, image_centre)) = trace_visible_lights_in_cell(p, cell, o, d, light_limit)
        {
            return TraceHit {
                kind: HitKind::Light { light, front, image_centre },
                cell,
                pos: [o[0] + d[0] * lt, o[1] + d[1] * lt, o[2] + d[2] * lt],
                dir: d,
                ng: [0.0; 3],
                ns: [0.0; 3],
                entering: front,
                t: t_total + lt,
                steps,
                chart,
            };
        }

        if let Some(m) = mesh_hit {
            return TraceHit {
                kind: HitKind::Mesh { inst: m.inst, tri: m.tri, bary: m.bary },
                cell,
                pos: [o[0] + d[0] * m.t, o[1] + d[1] * m.t, o[2] + d[2] * m.t],
                dir: d,
                ng: m.ng,
                ns: m.ns,
                entering: m.entering,
                t: t_total + m.t,
                steps,
                chart,
            };
        }

        if let Some(st) = surface_t {
            let t_hit = t_total + st;
            return match in_cell.surf {
                Surf::Sky => TraceHit {
                    kind: HitKind::Sky,
                    cell,
                    pos: in_cell.pos,
                    dir: d,
                    ng: [0.0; 3],
                    ns: [0.0; 3],
                    entering: true,
                    t: t_hit,
                    steps,
                    chart,
                },
                Surf::Void => TraceHit {
                    kind: HitKind::Void,
                    cell,
                    pos: in_cell.pos,
                    dir: d,
                    ng: [0.0; 3],
                    ns: [0.0; 3],
                    entering: true,
                    t: t_hit,
                    steps,
                    chart,
                },
                surf => {
                    let ng = if dot3(in_cell.n, d) > 0.0 {
                        [-in_cell.n[0], -in_cell.n[1], -in_cell.n[2]]
                    } else {
                        in_cell.n
                    };
                    TraceHit {
                        kind: HitKind::Cell { surf, index: in_cell.index, part: in_cell.part },
                        cell,
                        pos: in_cell.pos,
                        dir: d,
                        ng,
                        ns: ng,
                        entering: true,
                        t: t_hit,
                        steps,
                        chart,
                    }
                }
            };
        }

        if !t_exit.is_finite() {
            return TraceHit {
                kind: HitKind::OutOfRange,
                cell,
                pos: o,
                dir: d,
                ng: [0.0; 3],
                ns: [0.0; 3],
                entering: true,
                t: t_total,
                steps,
                chart,
            };
        }
        if t_total + t_exit > t_max {
            let dt = (t_max - t_total).max(0.0);
            return TraceHit {
                kind: HitKind::Reached,
                cell,
                pos: [o[0] + d[0] * dt, o[1] + d[1] * dt, o[2] + d[2] * dt],
                dir: d,
                ng: [0.0; 3],
                ns: [0.0; 3],
                entering: true,
                t: t_max,
                steps,
                chart,
            };
        }
        if steps >= max_steps {
            return TraceHit {
                kind: HitKind::OutOfRange,
                cell,
                pos: o,
                dir: d,
                ng: [0.0; 3],
                ns: [0.0; 3],
                entering: true,
                t: t_total,
                steps,
                chart,
            };
        }

        t_total += t_exit;
        o = [o[0] + d[0] * t_exit, o[1] + d[1] * t_exit, o[2] + d[2] * t_exit];
        let c = world.cell(cell);
        let edge = &c.edges[e as usize];
        if !edge.linked() {
            let hit_kind = if open_boundary_edge(c, e) { HitKind::Sky } else { HitKind::Void };
            return TraceHit {
                kind: hit_kind,
                cell,
                pos: o,
                dir: d,
                ng: [0.0; 3],
                ns: [0.0; 3],
                entering: true,
                t: t_total,
                steps,
                chart,
            };
        }

        let x = xf_of(e, edge);
        let p_xy = snap_to_edge(x.point([o[0], o[1]]), edge.to_edge);
        let v_xy = x.dir([d[0], d[1]]);
        o = [p_xy[0], p_xy[1], o[2] + edge.dz];
        d = [v_xy[0], v_xy[1], d[2]];
        chart = x.inverse().then(&chart);
        cell = edge.to;
        steps += 1;

        let nc = world.cell(cell);
        let e2 = edge.to_edge;
        let back = [EDGE_N[e2 as usize][0], EDGE_N[e2 as usize][1], 0.0];
        let gap = nc.floor.at(o[0], o[1]) - o[2];
        let entry = if gap > EPS {
            // A riser, or the floor of a twist wedge (`entry_below_floor`).
            let (surf, n, index) = entry_below_floor(world, cell, e2, gap);
            Some((surf, index, SlabPart::Whole, n))
        } else if nc.ceil_mat != mat::SKY && o[2] > nc.ceil.at(o[0], o[1]) + EPS {
            Some((Surf::Soffit, e2, SlabPart::Whole, back))
        } else {
            ray_solid_at(nc, [o[0] - back[0] * EPS, o[1] - back[1] * EPS], o[2], o[2])
                .map(tag_hit)
                .map(|(surf, index, part)| (surf, index, part, back))
        };
        if let Some((surf, index, part, n)) = entry {
            return TraceHit {
                kind: HitKind::Cell { surf, index, part },
                cell,
                pos: o,
                dir: d,
                ng: n,
                ns: n,
                entering: true,
                t: t_total,
                steps,
                chart,
            };
        }
    }
}
