//! Unidirectional path-tracing integrator for the CPU reference.

use super::brdf::{self, BrdfInput};
use super::camera::{PixelFilter, RefCamera};
use super::render::{AOV_MISS, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, RefAov, RefConfig, RefStats};
use super::sampling::{cross3, dot3, normalize3, power_heuristic, sample_cone_f64};
use super::scene::{
    BsdfModel, REF_ARRIVAL_TOLERANCE, REF_MAX_LIGHT_IMAGES_PER_VERTEX, REF_RAY_OFFSET, RefCellOverride,
    RefConstMaterial, RefLight, RefScene, luminance,
};
use super::textures::{self, Encoding, green_axis, sample_bilinear};
use super::trace::{HitKind, Prepared, RayKind, TraceHit, trace, trace_view_model};
use manifold_assets::math::{srgb_to_linear, unpack_rgba8, unpack_rough_emit, unpack_tri_material};
use manifold_assets::{
    GpuMeshInst, GpuMeshTri, MESH_MAT_NORMAL_GREEN_DOWN, NO_MESH_TEX, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};
use manifold_core::consts::CELL_METERS;
use manifold_core::gpu::unpack_floor_blend_t;
use manifold_core::march::Surf;
use manifold_core::rng::Rng;
use manifold_core::topo::{EDGE_T, Xf, edge_coords, locate};
use manifold_core::world::{Cell, CellId};

const SURF_MISS_ID: u32 = 0;
const SURF_VOID_ID: u32 = 1;
const SURF_MESH_ID: u32 = 11;
const SURF_SKY_ID: u32 = 12;

/// Shaded surface properties at a hit point (structured for extension by R74b2).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RefSurfacePoint {
    pub brdf: BrdfInput,
    pub emission: [f32; 3],
    pub occlusion: f32,
    pub ng: [f32; 3],
    pub ns: [f32; 3],
    /// True when the surface fell back to `fallback_material`.
    pub unsupported: bool,
    /// True when the AOV should carry `AOV_UNSUPPORTED` on a first hit (missing cell material entry).
    pub aov_unsupported: bool,
    /// True when a mesh triangle referenced an out-of-range material id.
    pub material_fallback: bool,
    /// Count of texture words on this hit that named a missing or invalid layer.
    pub missing_layers: u32,
}

#[inline]
fn surface_from_const(m: RefConstMaterial, ng: [f32; 3], ns: [f32; 3], unsupported: bool) -> RefSurfacePoint {
    RefSurfacePoint {
        brdf: BrdfInput { base: m.base_color, roughness: m.roughness, metallic: m.metallic, model: m.model },
        emission: m.emission,
        occlusion: 1.0,
        ng,
        ns,
        unsupported,
        aov_unsupported: unsupported,
        material_fallback: false,
        missing_layers: 0,
    }
}

#[inline]
fn mix_surface_points(a: RefSurfacePoint, b: RefSurfacePoint, t: f32, ng: [f32; 3]) -> RefSurfacePoint {
    let lerp = |x: f32, y: f32| x + (y - x) * t;
    let model = if a.brdf.model == b.brdf.model || t < 0.5 { a.brdf.model } else { b.brdf.model };
    let ns_mix = [lerp(a.ns[0], b.ns[0]), lerp(a.ns[1], b.ns[1]), lerp(a.ns[2], b.ns[2])];
    let ns_len = dot3(ns_mix, ns_mix).sqrt();
    let ns = if ns_len > 1.0e-8 {
        let n = [ns_mix[0] / ns_len, ns_mix[1] / ns_len, ns_mix[2] / ns_len];
        if dot3(n, ng) > 0.0 { n } else { ng }
    } else {
        ng
    };
    RefSurfacePoint {
        brdf: BrdfInput {
            base: [
                lerp(a.brdf.base[0], b.brdf.base[0]),
                lerp(a.brdf.base[1], b.brdf.base[1]),
                lerp(a.brdf.base[2], b.brdf.base[2]),
            ],
            roughness: lerp(a.brdf.roughness, b.brdf.roughness),
            metallic: lerp(a.brdf.metallic, b.brdf.metallic),
            model,
        },
        emission: [
            lerp(a.emission[0], b.emission[0]),
            lerp(a.emission[1], b.emission[1]),
            lerp(a.emission[2], b.emission[2]),
        ],
        occlusion: lerp(a.occlusion, b.occlusion),
        ng,
        ns,
        unsupported: a.unsupported || b.unsupported,
        aov_unsupported: a.aov_unsupported || b.aov_unsupported,
        material_fallback: a.material_fallback || b.material_fallback,
        missing_layers: a.missing_layers + b.missing_layers,
    }
}

fn cell_surface_uv_and_basis(
    cell: &Cell,
    surf: Surf,
    index: u8,
    pos: [f32; 3],
    ng: [f32; 3],
) -> ([f32; 2], [f32; 3], [f32; 3]) {
    match surf {
        Surf::Floor => {
            ([pos[0] - pos[0].floor(), pos[1] - pos[1].floor()], [1.0, 0.0, cell.floor.gx], [0.0, 1.0, cell.floor.gy])
        }
        Surf::Ceil => {
            ([pos[0] - pos[0].floor(), pos[1] - pos[1].floor()], [1.0, 0.0, cell.ceil.gx], [0.0, 1.0, cell.ceil.gy])
        }
        Surf::Wall | Surf::ExitPanel | Surf::Riser | Surf::Soffit => {
            let e = index.min(3);
            let ec = edge_coords(e, [pos[0], pos[1]]);
            let u = ec.1.clamp(0.0, 1.0);
            let v = (pos[2] - cell.floor.at(pos[0], pos[1])).max(0.0);
            let et = EDGE_T[e as usize];
            ([u, v], [et[0], et[1], 0.0], [0.0, 0.0, 1.0])
        }
        Surf::Pillar | Surf::Prop => {
            let (u, dp_du) = if ng[0].abs() > 0.5 {
                (pos[1] - pos[1].floor(), [0.0, 1.0, 0.0])
            } else {
                let s = pos[0] + pos[1];
                let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
                (s - s.floor(), [inv_s2, inv_s2, 0.0])
            };
            let zv = (pos[2] - cell.floor.z).max(0.0);
            ([u, zv - zv.floor()], dp_du, [0.0, 0.0, 1.0])
        }
        Surf::Sky | Surf::Miss | Surf::Void => ([0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    }
}

fn apply_tangent_normal(
    n_base: [f32; 3],
    ng: [f32; 3],
    t_raw: [f32; 3],
    b_raw: [f32; 3],
    n_ts: [f32; 3],
    y_down: bool,
) -> [f32; 3] {
    let ndt = dot3(n_base, t_raw);
    let t_ortho = [
        t_raw[0] - n_base[0] * ndt,
        t_raw[1] - n_base[1] * ndt,
        t_raw[2] - n_base[2] * ndt,
    ];
    if dot3(t_ortho, t_ortho) <= 1.0e-12 {
        return n_base;
    }
    let t = normalize3(t_ortho);
    let c = cross3(n_base, t);
    let sign = if dot3(c, b_raw) < 0.0 { -1.0f32 } else { 1.0f32 };
    let b = [c[0] * sign, c[1] * sign, c[2] * sign];
    let g = green_axis(b, y_down);
    let mapped = normalize3([
        t[0] * n_ts[0] + g[0] * n_ts[1] + n_base[0] * n_ts[2],
        t[1] * n_ts[0] + g[1] * n_ts[1] + n_base[1] * n_ts[2],
        t[2] * n_ts[0] + g[2] * n_ts[1] + n_base[2] * n_ts[2],
    ]);
    if dot3(mapped, ng) > 0.0 { mapped } else { n_base }
}

fn eval_cell_override(
    ov: &RefCellOverride<'_>,
    cell: &Cell,
    surf: Surf,
    index: u8,
    pos: [f32; 3],
    ng: [f32; 3],
) -> RefSurfacePoint {
    let ([u, v], dp_du, mut dp_dv) = cell_surface_uv_and_basis(cell, surf, index, pos, ng);
    let mut ou = u / ov.scale;
    ou -= ou.floor();
    let mut ov_v = v / ov.scale;
    ov_v -= ov_v.floor();
    if ov.upright {
        ov_v = 1.0 - ov_v;
        dp_dv = [-dp_dv[0], -dp_dv[1], -dp_dv[2]];
    }
    let uv = [ou, ov_v];
    let alb = sample_bilinear(ov.albedo, ov.side, uv, Encoding::Srgb);
    let orm = sample_bilinear(ov.orm, ov.side, uv, Encoding::Linear);
    let ntex = sample_bilinear(ov.normal, ov.side, uv, Encoding::Linear);
    let n_ts = [ntex[0] * 2.0 - 1.0, ntex[1] * 2.0 - 1.0, ntex[2] * 2.0 - 1.0];
    let ns = apply_tangent_normal(ng, ng, dp_du, dp_dv, n_ts, ov.normal_y_down);
    let em_mask = orm[3];
    RefSurfacePoint {
        brdf: BrdfInput {
            base: [alb[0], alb[1], alb[2]],
            roughness: orm[1].clamp(0.0, 1.0),
            metallic: orm[2].clamp(0.0, 1.0),
            model: BsdfModel::Physical,
        },
        emission: [ov.emission[0] * em_mask, ov.emission[1] * em_mask, ov.emission[2] * em_mask],
        occlusion: orm[0].clamp(0.0, 1.0),
        ng,
        ns,
        unsupported: false,
        aov_unsupported: false,
        material_fallback: false,
        missing_layers: 0,
    }
}

fn eval_cell_material_id(
    scene: &RefScene<'_>,
    cell: &Cell,
    surf: Surf,
    index: u8,
    pos: [f32; 3],
    ng: [f32; 3],
    mat_id: u8,
) -> RefSurfacePoint {
    if let Some(ov) = &scene.cell_overrides[mat_id as usize] {
        return eval_cell_override(ov, cell, surf, index, pos, ng);
    }
    match scene.cell_materials[mat_id as usize] {
        Some(m) => surface_from_const(m, ng, ng, false),
        None => surface_from_const(scene.fallback_material, ng, ng, true),
    }
}

fn sample_mesh_layer(
    scene: &RefScene<'_>,
    word: u32,
    uv: [f32; 2],
    enc: Encoding,
    missing_layers: &mut u32,
) -> Option<[f32; 4]> {
    if word == NO_MESH_TEX {
        return None;
    }
    match textures::layer(&scene.textures, word) {
        Some((bytes, side)) => Some(sample_bilinear(bytes, side, uv, enc)),
        None => {
            *missing_layers += 1;
            None
        }
    }
}

fn mesh_tangent_vectors(inst: &GpuMeshInst, tri: &GpuMeshTri) -> Option<([f32; 3], [f32; 3])> {
    let duv1 = [tri.uv01[2] - tri.uv01[0], tri.uv01[3] - tri.uv01[1]];
    let duv2 = [tri.uv2[0] - tri.uv01[0], tri.uv2[1] - tri.uv01[1]];
    let det = duv1[0] * duv2[1] - duv1[1] * duv2[0];
    if det.abs() < 1.0e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let t_local = [
        (tri.e1[0] * duv2[1] - tri.e2[0] * duv1[1]) * inv_det,
        (tri.e1[1] * duv2[1] - tri.e2[1] * duv1[1]) * inv_det,
        (tri.e1[2] * duv2[1] - tri.e2[2] * duv1[1]) * inv_det,
    ];
    let b_local = [
        (tri.e2[0] * duv1[0] - tri.e1[0] * duv2[0]) * inv_det,
        (tri.e2[1] * duv1[0] - tri.e1[1] * duv2[0]) * inv_det,
        (tri.e2[2] * duv1[0] - tri.e1[2] * duv2[0]) * inv_det,
    ];
    let to_cell = |v: [f32; 3]| {
        normalize3([
            inst.c2l_row0[0] * v[0] + inst.c2l_row1[0] * v[1] + inst.c2l_row2[0] * v[2],
            inst.c2l_row0[1] * v[0] + inst.c2l_row1[1] * v[1] + inst.c2l_row2[1] * v[2],
            inst.c2l_row0[2] * v[0] + inst.c2l_row1[2] * v[1] + inst.c2l_row2[2] * v[2],
        ])
    };
    Some((to_cell(t_local), to_cell(b_local)))
}

/// Resolve material, normals, occlusion, and emission for any surface hit.
pub(crate) fn build_surface_point(p: &Prepared<'_>, hit: &TraceHit, view_dir: [f32; 3]) -> RefSurfacePoint {
    let scene = p.scene;
    let ng = hit.ng;
    let ns_interp = if dot3(hit.ns, view_dir) < 1.0e-4 { ng } else { hit.ns };

    let mut sp = match hit.kind {
        HitKind::Cell { surf, index, .. } => {
            let cell = scene.world.cell(hit.cell);
            match surf {
                Surf::Floor => {
                    if let (Some(packed), Some(fb)) = (&p.blended_cells[hit.cell as usize], cell.floor_blend) {
                        let t = unpack_floor_blend_t(packed, [hit.pos[0], hit.pos[1]]);
                        if t <= 0.0 {
                            eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.floor_mat)
                        } else if t >= 1.0 {
                            eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, fb.mat)
                        } else {
                            let s0 = eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.floor_mat);
                            let s1 = eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, fb.mat);
                            mix_surface_points(s0, s1, t, ng)
                        }
                    } else {
                        eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.floor_mat)
                    }
                }
                Surf::Ceil => eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.ceil_mat),
                Surf::Wall | Surf::ExitPanel => {
                    let mat_id = if (index as usize) < 4 {
                        cell.edges[index as usize].visuals.wall_mat.unwrap_or(cell.wall_mat)
                    } else {
                        cell.wall_mat
                    };
                    eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, mat_id)
                }
                Surf::Riser | Surf::Soffit | Surf::Pillar | Surf::Prop => {
                    eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.wall_mat)
                }
                Surf::Sky | Surf::Miss | Surf::Void => surface_from_const(scene.fallback_material, ng, ng, true),
            }
        }
        HitKind::Mesh { inst: inst_idx, tri: tri_idx, bary } => {
            let meshes = scene.meshes.expect("mesh hit requires meshes");
            let inst = &meshes.instances[inst_idx as usize];
            let tri = &meshes.tris[tri_idx as usize];
            let uv = tri.uv_at(bary[0], bary[1]);
            let mat_id = ((tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK) as usize;
            let mut missing_layers = 0u32;

            if mat_id == 0 || mat_id >= scene.mesh_materials.len() {
                let material_fallback = mat_id != 0;
                let rgba = unpack_rgba8(tri.rgba);
                let mut base = [srgb_to_linear(rgba[0]), srgb_to_linear(rgba[1]), srgb_to_linear(rgba[2])];
                if let Some(tex) = sample_mesh_layer(scene, tri.tex_layer, uv, Encoding::Srgb, &mut missing_layers) {
                    base = [base[0] * tex[0], base[1] * tex[1], base[2] * tex[2]];
                }
                let (roughness, emit_factor) = unpack_rough_emit(tri.rough_emit);
                let (metallic, _) = unpack_tri_material(tri.material);
                let emit_scale = emit_factor * scene.legacy_mesh_emission_nits;
                let emission = [base[0] * emit_scale, base[1] * emit_scale, base[2] * emit_scale];
                RefSurfacePoint {
                    brdf: BrdfInput { base, roughness, metallic, model: BsdfModel::Physical },
                    emission,
                    occlusion: 1.0,
                    ng,
                    ns: ns_interp,
                    unsupported: false,
                    aov_unsupported: false,
                    material_fallback,
                    missing_layers,
                }
            } else {
                let m = &scene.mesh_materials[mat_id];
                let rgba = unpack_rgba8(tri.rgba);
                let mut base = [srgb_to_linear(rgba[0]), srgb_to_linear(rgba[1]), srgb_to_linear(rgba[2])];
                let base_word = if m.layers[0] != NO_MESH_TEX { m.layers[0] } else { tri.tex_layer };
                if let Some(tex) = sample_mesh_layer(scene, base_word, uv, Encoding::Srgb, &mut missing_layers) {
                    base = [base[0] * tex[0], base[1] * tex[1], base[2] * tex[2]];
                }

                let orm = sample_mesh_layer(scene, m.layers[2], uv, Encoding::Linear, &mut missing_layers)
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let roughness = (m.params[0] * orm[1]).clamp(0.0, 1.0);
                let metallic = (m.params[1] * orm[2]).clamp(0.0, 1.0);
                let occlusion = (1.0 + m.params[2] * (orm[0] - 1.0)).clamp(0.0, 1.0);

                let em_tex = sample_mesh_layer(scene, m.layers[3], uv, Encoding::Srgb, &mut missing_layers)
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let emission = [
                    m.emissive[0].max(0.0) * em_tex[0] * scene.mesh_emission_nits,
                    m.emissive[1].max(0.0) * em_tex[1] * scene.mesh_emission_nits,
                    m.emissive[2].max(0.0) * em_tex[2] * scene.mesh_emission_nits,
                ];

                let mut ns = ns_interp;
                if let Some(ntex) = sample_mesh_layer(scene, m.layers[1], uv, Encoding::Linear, &mut missing_layers)
                    && let Some((t_c, b_c)) = mesh_tangent_vectors(inst, tri)
                {
                    let n_scale = m.emissive[3];
                    let n_ts = [
                        (ntex[0] * 2.0 - 1.0) * n_scale,
                        (ntex[1] * 2.0 - 1.0) * n_scale,
                        ntex[2] * 2.0 - 1.0,
                    ];
                    let y_down = (m.flags[0] & MESH_MAT_NORMAL_GREEN_DOWN) != 0;
                    ns = apply_tangent_normal(ns_interp, ng, t_c, b_c, n_ts, y_down);
                }

                RefSurfacePoint {
                    brdf: BrdfInput { base, roughness, metallic, model: BsdfModel::Physical },
                    emission,
                    occlusion,
                    ng,
                    ns,
                    unsupported: false,
                    aov_unsupported: false,
                    material_fallback: false,
                    missing_layers,
                }
            }
        }
        HitKind::Sky | HitKind::Void | HitKind::Reached | HitKind::OutOfRange => {
            surface_from_const(scene.fallback_material, ng, ng, true)
        }
    };

    if dot3(sp.ns, view_dir) < 1.0e-4 {
        sp.ns = ng;
    }
    sp
}

/// Deterministic per-pixel RNG stream (matches R74a specification).
#[inline]
pub(crate) fn pixel_rng(seed: u64, px: u32, py: u32) -> Rng {
    let mut h = Rng::new((u64::from(py) << 32) | u64::from(px));
    Rng::new(h.next_u64() ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03))
}

#[inline]
fn add_contrib(acc: &mut [f32; 3], mut c: [f32; 3], vertex_k: u32, clamp: Option<f32>) {
    if vertex_k >= 2
        && let Some(lim) = clamp
    {
        let l = luminance(c);
        if l > lim && l.is_finite() {
            let s = lim / l;
            c = [c[0] * s, c[1] * s, c[2] * s];
        }
    }
    acc[0] += c[0];
    acc[1] += c[1];
    acc[2] += c[2];
}

#[inline]
fn rehome_offset_ray(
    scene: &RefScene<'_>,
    cell: CellId,
    pos: [f32; 3],
    ng: [f32; 3],
    side: f32,
    dir: [f32; 3],
    chart: Xf,
) -> Option<(CellId, [f32; 3], [f32; 3], Xf)> {
    let o = [
        pos[0] + side * ng[0] * REF_RAY_OFFSET,
        pos[1] + side * ng[1] * REF_RAY_OFFSET,
        pos[2] + side * ng[2] * REF_RAY_OFFSET,
    ];
    if (0.0..=1.0).contains(&o[0]) && (0.0..=1.0).contains(&o[1]) {
        return Some((cell, o, dir, chart));
    }
    let located = locate(scene.world, cell, [o[0], o[1]])?;
    let new_o = [located.p[0], located.p[1], o[2] + located.xf.dz];
    let new_dir = located.xf.dir3(dir);
    let new_chart = located.xf.inverse().then(&chart);
    Some((located.cell, new_o, new_dir, new_chart))
}

/// Deterministic centre-ray AOV for alignment verification against the GPU G-buffer.
pub(crate) fn trace_pixel_aov(p: &Prepared<'_>, cam: &RefCamera, px: u32, py: u32, cfg: &RefConfig) -> RefAov {
    let sx = px as f32 + 0.5 + cam.jitter[0];
    let sy = py as f32 + 0.5 + cam.jitter[1];
    let d = cam.ray_dir(sx, sy);

    if let Some(vm) = trace_view_model(p, cam.camera.cell, cam.camera.pos, d) {
        let mesh = match vm.kind {
            HitKind::Mesh { inst, tri, .. } => Some((inst, tri)),
            _ => None,
        };
        return RefAov {
            t: vm.t,
            surf: SURF_MESH_ID,
            cell: vm.cell,
            normal: vm.ns,
            mesh,
            portal_steps: 0,
            flags: AOV_VIEW_MODEL,
        };
    }

    let hit = trace(
        p,
        cam.camera.cell,
        cam.camera.pos,
        d,
        Xf::IDENTITY,
        cfg.primary_range,
        RayKind::Camera,
        cfg.max_portal_steps,
    );

    match hit.kind {
        HitKind::Cell { surf, .. } => {
            let v = [-hit.dir[0], -hit.dir[1], -hit.dir[2]];
            let sp = build_surface_point(p, &hit, v);
            let flags = if sp.aov_unsupported { AOV_UNSUPPORTED } else { 0 };
            RefAov {
                t: hit.t,
                surf: crate::surf_to_gpu_id(surf),
                cell: hit.cell,
                normal: hit.ng,
                mesh: None,
                portal_steps: hit.steps,
                flags,
            }
        }
        HitKind::Mesh { inst, tri, .. } => RefAov {
            t: hit.t,
            surf: SURF_MESH_ID,
            cell: hit.cell,
            normal: hit.ns,
            mesh: Some((inst, tri)),
            portal_steps: hit.steps,
            flags: 0,
        },
        HitKind::Sky => {
            let dir_root = hit.chart.dir3(hit.dir);
            let sun_flag = if p.scene.sky.sun.is_some_and(|s| s.contains_dir(dir_root)) { AOV_SUN } else { 0 };
            RefAov {
                t: hit.t,
                surf: SURF_SKY_ID,
                cell: hit.cell,
                normal: [0.0; 3],
                mesh: None,
                portal_steps: hit.steps,
                flags: sun_flag,
            }
        }
        HitKind::Void => RefAov {
            t: hit.t,
            surf: SURF_VOID_ID,
            cell: hit.cell,
            normal: [0.0; 3],
            mesh: None,
            portal_steps: hit.steps,
            flags: AOV_MISS,
        },
        HitKind::Reached | HitKind::OutOfRange => RefAov {
            t: cfg.primary_range,
            surf: SURF_MISS_ID,
            cell: hit.cell,
            normal: [0.0; 3],
            mesh: None,
            portal_steps: hit.steps,
            flags: AOV_MISS,
        },
    }
}

/// Trace one camera path sample for pixel `(px, py)` and accumulate its statistics into `stats`.
pub(crate) fn trace_sample(
    p: &Prepared<'_>,
    cam: &RefCamera,
    px: u32,
    py: u32,
    cfg: &RefConfig,
    rng: &mut Rng,
    stats: &mut RefStats,
) -> [f32; 3] {
    stats.paths += 1;
    let (ox, oy) = match cfg.pixel_filter {
        PixelFilter::Box => (rng.f32(), rng.f32()),
        PixelFilter::Centre => (0.5, 0.5),
    };
    let d0 = cam.ray_dir(px as f32 + ox + cam.jitter[0], py as f32 + oy + cam.jitter[1]);

    if trace_view_model(p, cam.camera.cell, cam.camera.pos, d0).is_some() {
        stats.rays += 1;
        return [0.0; 3];
    }

    let scene = p.scene;
    let mut cell = cam.camera.cell;
    let mut o = cam.camera.pos;
    let mut d = d0;
    let mut chart = Xf::IDENTITY;
    let mut beta = [1.0f32; 3];
    let mut rad = [0.0f32; 3];
    let mut prev_bsdf_pdf = 0.0f32;
    let mut pending_ao = 1.0f32;

    for vertex_k in 1..=(cfg.max_bounces + 1) {
        let is_camera = vertex_k == 1;
        let t_max = if is_camera { cfg.primary_range } else { cfg.max_distance };
        let kind = if is_camera { RayKind::Camera } else { RayKind::Secondary };

        stats.rays += 1;
        let hit = trace(p, cell, o, d, chart, t_max, kind, cfg.max_portal_steps);

        match hit.kind {
            HitKind::Sky => {
                let dir_root = hit.chart.dir3(hit.dir);
                // Explicitly sampled emitter (sun disc) uses `beta` before `pending_ao`.
                if let Some(sun) = scene.sky.sun
                    && sun.contains_dir(dir_root)
                {
                    let w = if is_camera { 1.0 } else { power_heuristic(prev_bsdf_pdf, sun.cone_pdf()) };
                    add_contrib(
                        &mut rad,
                        [
                            beta[0] * sun.radiance[0] * w,
                            beta[1] * sun.radiance[1] * w,
                            beta[2] * sun.radiance[2] * w,
                        ],
                        vertex_k,
                        cfg.clamp,
                    );
                }
                // Environment dome is indirect lighting for the previous vertex: apply `pending_ao`.
                let env_beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
                let env = scene.sky.environment.radiance(dir_root);
                add_contrib(
                    &mut rad,
                    [env_beta[0] * env[0], env_beta[1] * env[1], env_beta[2] * env[2]],
                    vertex_k,
                    cfg.clamp,
                );
                break;
            }
            HitKind::Reached => {
                if is_camera {
                    add_contrib(&mut rad, cfg.miss_radiance, vertex_k, cfg.clamp);
                } else {
                    stats.out_of_range += 1;
                }
                break;
            }
            HitKind::OutOfRange => {
                stats.out_of_range += 1;
                break;
            }
            HitKind::Void => {
                break;
            }
            HitKind::Cell { .. } | HitKind::Mesh { .. } => {}
        }

        // Everything reaching a surface vertex from the previous bounce is indirect for the previous vertex.
        if !is_camera {
            beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
        }

        let v = [-hit.dir[0], -hit.dir[1], -hit.dir[2]];
        let sp = build_surface_point(p, &hit, v);
        if sp.unsupported {
            stats.unsupported_hits += 1;
        }
        if sp.material_fallback {
            stats.material_fallbacks += 1;
        }
        stats.missing_layers += u64::from(sp.missing_layers);

        if sp.emission[0] > 0.0 || sp.emission[1] > 0.0 || sp.emission[2] > 0.0 {
            add_contrib(
                &mut rad,
                [beta[0] * sp.emission[0], beta[1] * sp.emission[1], beta[2] * sp.emission[2]],
                vertex_k,
                cfg.clamp,
            );
        }

        let can_continue = vertex_k - 1 < cfg.max_bounces;

        // Next-event estimation: sun disc (never multiplied by this vertex's occlusion).
        if let Some(sun) = scene.sky.sun {
            let s_local = hit.chart.inverse().dir3(sun.dir_root);
            let u1 = rng.f32();
            let u2 = rng.f32();
            let (l, pdf_sun) = sample_cone_f64(s_local, sun.angular_radius, u1, u2);
            let ndl_g = dot3(l, sp.ng);
            let ndl_s = dot3(l, sp.ns);
            if ndl_g > 0.0
                && ndl_s > 0.0
                && let Some((scell, so, sd, schart)) =
                    rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, 1.0, l, hit.chart)
            {
                stats.rays += 1;
                stats.shadow_rays += 1;
                let sh = trace(p, scell, so, sd, schart, cfg.max_distance, RayKind::Shadow, cfg.max_portal_steps);
                if matches!(sh.kind, HitKind::Sky) {
                    let f = brdf::eval(&sp.brdf, sp.ns, v, l);
                    let w_sun = if can_continue {
                        let pdf_b = brdf::pdf(&sp.brdf, sp.ns, v, l);
                        power_heuristic(pdf_sun, pdf_b)
                    } else {
                        1.0
                    };
                    let scale = ndl_s / pdf_sun * w_sun;
                    add_contrib(
                        &mut rad,
                        [
                            beta[0] * f[0] * sun.radiance[0] * scale,
                            beta[1] * f[1] * sun.radiance[1] * scale,
                            beta[2] * f[2] * sun.radiance[2] * scale,
                        ],
                        vertex_k,
                        cfg.clamp,
                    );
                }
            }
        }

        // Next-event estimation: point-light portal images in the hit cell (never occluded by this vertex).
        let cell_images = &p.light_images[hit.cell as usize];
        if !cell_images.is_empty() {
            let x_off = [
                hit.pos[0] + sp.ng[0] * REF_RAY_OFFSET,
                hit.pos[1] + sp.ng[1] * REF_RAY_OFFSET,
                hit.pos[2] + sp.ng[2] * REF_RAY_OFFSET,
            ];
            let mut eval_image = |img_idx: usize, subset_scale: f32| {
                let img = cell_images[img_idx];
                let RefLight::Point { cell: light_cell, pos: light_pos, intensity, .. } = scene.lights[img.light];
                let w = [img.pos[0] - x_off[0], img.pos[1] - x_off[1], img.pos[2] - x_off[2]];
                let dist_sq = dot3(w, w);
                if dist_sq <= 1.0e-12 {
                    return;
                }
                let dist = dist_sq.sqrt();
                let l = [w[0] / dist, w[1] / dist, w[2] / dist];
                let ndl_g = dot3(l, sp.ng);
                let ndl_s = dot3(l, sp.ns);
                if ndl_g <= 0.0 || ndl_s <= 0.0 {
                    return;
                }
                let Some((scell, so, sd, schart)) =
                    rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, 1.0, l, hit.chart)
                else {
                    return;
                };
                stats.rays += 1;
                stats.shadow_rays += 1;
                let sh = trace(p, scell, so, sd, schart, dist, RayKind::Shadow, cfg.max_portal_steps);
                if matches!(sh.kind, HitKind::Reached) && sh.cell == light_cell {
                    let dx = sh.pos[0] - light_pos[0];
                    let dy = sh.pos[1] - light_pos[1];
                    let dz = sh.pos[2] - light_pos[2];
                    if dx * dx + dy * dy + dz * dz <= REF_ARRIVAL_TOLERANCE * REF_ARRIVAL_TOLERANCE {
                        let f = brdf::eval(&sp.brdf, sp.ns, v, l);
                        let dist_m = dist * CELL_METERS;
                        let inv_d2 = subset_scale * ndl_s / (dist_m * dist_m);
                        add_contrib(
                            &mut rad,
                            [
                                beta[0] * f[0] * intensity[0] * inv_d2,
                                beta[1] * f[1] * intensity[1] * inv_d2,
                                beta[2] * f[2] * intensity[2] * inv_d2,
                            ],
                            vertex_k,
                            cfg.clamp,
                        );
                    }
                }
            };

            let n = cell_images.len();
            if n <= REF_MAX_LIGHT_IMAGES_PER_VERTEX {
                for i in 0..n {
                    eval_image(i, 1.0);
                }
            } else {
                const K: usize = REF_MAX_LIGHT_IMAGES_PER_VERTEX;
                let mut chosen = [0usize; K];
                for (len, j) in ((n - K)..n).enumerate() {
                    let t = (rng.next_u64() % (j as u64 + 1)) as usize;
                    let pick = if chosen[..len].contains(&t) { j } else { t };
                    chosen[len] = pick;
                }
                let scale = n as f32 / K as f32;
                for &idx in &chosen {
                    eval_image(idx, scale);
                }
            }
        }

        if !can_continue {
            break;
        }

        // BSDF continuation.
        let u = [rng.f32(), rng.f32(), rng.f32()];
        let Some(bsdf_s) = brdf::sample(&sp.brdf, sp.ns, v, u) else {
            break;
        };
        if dot3(bsdf_s.l, sp.ng) <= 0.0 {
            break;
        }
        beta = [
            beta[0] * bsdf_s.weight[0],
            beta[1] * bsdf_s.weight[1],
            beta[2] * bsdf_s.weight[2],
        ];
        prev_bsdf_pdf = bsdf_s.pdf;
        pending_ao = if cfg.material_occlusion { sp.occlusion } else { 1.0 };

        if vertex_k >= cfg.rr_start {
            let max_b = beta[0].max(beta[1]).max(beta[2]);
            let p_survive = max_b.min(0.95);
            if p_survive <= 0.0 || rng.f32() >= p_survive {
                break;
            }
            let inv_p = 1.0 / p_survive;
            beta = [beta[0] * inv_p, beta[1] * inv_p, beta[2] * inv_p];
        }

        let Some((ncell, no, nd, nchart)) =
            rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, 1.0, bsdf_s.l, hit.chart)
        else {
            stats.out_of_range += 1;
            break;
        };
        cell = ncell;
        o = no;
        d = nd;
        chart = nchart;
    }

    rad
}
