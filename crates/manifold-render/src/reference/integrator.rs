//! Unidirectional path-tracing integrator for the CPU reference.

use super::brdf::{self, BrdfInput};
use super::camera::{PixelFilter, RefCamera};
use super::render::{AOV_MISS, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, RefAov, RefConfig, RefStats};
use super::sampling::{dot3, power_heuristic, sample_cone_f64};
use super::scene::{
    BsdfModel, REF_ARRIVAL_TOLERANCE, REF_MAX_LIGHT_IMAGES_PER_VERTEX, REF_RAY_OFFSET, RefConstMaterial, RefLight,
    RefScene, luminance,
};
use super::trace::{HitKind, Prepared, RayKind, TraceHit, trace, trace_view_model};
use manifold_assets::math::{srgb_to_linear, unpack_rgba8, unpack_rough_emit, unpack_tri_material};
use manifold_assets::{NO_MESH_TEX, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT};
use manifold_core::consts::CELL_METERS;
use manifold_core::gpu::unpack_floor_blend_t;
use manifold_core::march::Surf;
use manifold_core::rng::Rng;
use manifold_core::topo::{Xf, locate};
use manifold_core::world::CellId;

const SURF_MISS_ID: u32 = 0;
const SURF_VOID_ID: u32 = 1;
const SURF_MESH_ID: u32 = 11;
const SURF_SKY_ID: u32 = 12;

/// Shaded surface properties at a hit point (structured for extension by R74b1/R74b2).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RefSurfacePoint {
    pub brdf: BrdfInput,
    pub emission: [f32; 3],
    pub ng: [f32; 3],
    pub ns: [f32; 3],
    /// True when the surface fell back to `fallback_material` or used an unimplemented mesh feature.
    pub unsupported: bool,
    /// True when the AOV should carry `AOV_UNSUPPORTED` on a first hit (missing cell material entry).
    pub aov_unsupported: bool,
}

#[inline]
fn mix_const_mat(a: RefConstMaterial, b: RefConstMaterial, t: f32) -> RefConstMaterial {
    let lerp = |x: f32, y: f32| x + (y - x) * t;
    let model = if a.model == b.model || t < 0.5 { a.model } else { b.model };
    RefConstMaterial {
        base_color: [
            lerp(a.base_color[0], b.base_color[0]),
            lerp(a.base_color[1], b.base_color[1]),
            lerp(a.base_color[2], b.base_color[2]),
        ],
        roughness: lerp(a.roughness, b.roughness),
        metallic: lerp(a.metallic, b.metallic),
        emission: [
            lerp(a.emission[0], b.emission[0]),
            lerp(a.emission[1], b.emission[1]),
            lerp(a.emission[2], b.emission[2]),
        ],
        model,
    }
}

fn lookup_cell_material(scene: &RefScene<'_>, mat_id: u8) -> (RefConstMaterial, bool) {
    match scene.cell_materials[mat_id as usize] {
        Some(m) => (m, false),
        None => (scene.fallback_material, true),
    }
}

/// Resolve material, normals, and emission for any surface hit.
pub(crate) fn build_surface_point(p: &Prepared<'_>, hit: &TraceHit, view_dir: [f32; 3]) -> RefSurfacePoint {
    let scene = p.scene;
    let ng = hit.ng;
    let ns = if dot3(hit.ns, view_dir) < 1.0e-4 { ng } else { hit.ns };

    match hit.kind {
        HitKind::Cell { surf, index, .. } => {
            let cell = scene.world.cell(hit.cell);
            let (mat, unsupported) = match surf {
                Surf::Floor => {
                    if let (Some(packed), Some(fb)) = (&p.blended_cells[hit.cell as usize], cell.floor_blend) {
                        let t = unpack_floor_blend_t(packed, [hit.pos[0], hit.pos[1]]);
                        if t <= 0.0 {
                            lookup_cell_material(scene, cell.floor_mat)
                        } else if t >= 1.0 {
                            lookup_cell_material(scene, fb.mat)
                        } else {
                            let (m0, u0) = lookup_cell_material(scene, cell.floor_mat);
                            let (m1, u1) = lookup_cell_material(scene, fb.mat);
                            (mix_const_mat(m0, m1, t), u0 || u1)
                        }
                    } else {
                        lookup_cell_material(scene, cell.floor_mat)
                    }
                }
                Surf::Ceil => lookup_cell_material(scene, cell.ceil_mat),
                Surf::Wall | Surf::ExitPanel => {
                    let mat_id = if (index as usize) < 4 {
                        cell.edges[index as usize].visuals.wall_mat.unwrap_or(cell.wall_mat)
                    } else {
                        cell.wall_mat
                    };
                    lookup_cell_material(scene, mat_id)
                }
                Surf::Riser | Surf::Soffit | Surf::Pillar | Surf::Prop => lookup_cell_material(scene, cell.wall_mat),
                Surf::Sky | Surf::Miss | Surf::Void => (scene.fallback_material, true),
            };
            RefSurfacePoint {
                brdf: BrdfInput {
                    base: mat.base_color,
                    roughness: mat.roughness,
                    metallic: mat.metallic,
                    model: mat.model,
                },
                emission: mat.emission,
                ng,
                ns,
                unsupported,
                aov_unsupported: unsupported,
            }
        }
        HitKind::Mesh { tri: tri_idx, .. } => {
            let tri = &scene.meshes.expect("mesh hit requires meshes").tris[tri_idx as usize];
            let rgba = unpack_rgba8(tri.rgba);
            let base = [srgb_to_linear(rgba[0]), srgb_to_linear(rgba[1]), srgb_to_linear(rgba[2])];
            let (roughness, emit_factor) = unpack_rough_emit(tri.rough_emit);
            let (metallic, _) = unpack_tri_material(tri.material);
            let emit_scale = emit_factor * scene.legacy_mesh_emission_nits;
            let emission = [base[0] * emit_scale, base[1] * emit_scale, base[2] * emit_scale];
            let mat_idx = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
            let unsupported = tri.tex_layer != NO_MESH_TEX || mat_idx != 0;
            RefSurfacePoint {
                brdf: BrdfInput { base, roughness, metallic, model: BsdfModel::Physical },
                emission,
                ng,
                ns,
                unsupported,
                aov_unsupported: false,
            }
        }
        HitKind::Sky | HitKind::Void | HitKind::Reached | HitKind::OutOfRange => RefSurfacePoint {
            brdf: BrdfInput {
                base: scene.fallback_material.base_color,
                roughness: scene.fallback_material.roughness,
                metallic: scene.fallback_material.metallic,
                model: scene.fallback_material.model,
            },
            emission: [0.0; 3],
            ng,
            ns,
            unsupported: true,
            aov_unsupported: true,
        },
    }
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

    // View-model camera-ray check: hits end the path with zero radiance.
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

    for vertex_k in 1..=(cfg.max_bounces + 1) {
        let is_camera = vertex_k == 1;
        let t_max = if is_camera { cfg.primary_range } else { cfg.max_distance };
        let kind = if is_camera { RayKind::Camera } else { RayKind::Secondary };

        stats.rays += 1;
        let hit = trace(p, cell, o, d, chart, t_max, kind, cfg.max_portal_steps);

        match hit.kind {
            HitKind::Sky => {
                let dir_root = hit.chart.dir3(hit.dir);
                let env = scene.sky.environment.radiance(dir_root);
                add_contrib(&mut rad, [beta[0] * env[0], beta[1] * env[1], beta[2] * env[2]], vertex_k, cfg.clamp);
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

        let v = [-hit.dir[0], -hit.dir[1], -hit.dir[2]];
        let sp = build_surface_point(p, &hit, v);
        if sp.unsupported {
            stats.unsupported_hits += 1;
        }

        // Surface emission (no MIS; emissive surfaces are not sampled via NEE).
        if sp.emission[0] > 0.0 || sp.emission[1] > 0.0 || sp.emission[2] > 0.0 {
            add_contrib(
                &mut rad,
                [beta[0] * sp.emission[0], beta[1] * sp.emission[1], beta[2] * sp.emission[2]],
                vertex_k,
                cfg.clamp,
            );
        }

        let can_continue = vertex_k - 1 < cfg.max_bounces;

        // Next-event estimation: sun disc (with MIS when a BSDF continuation may also hit the disc).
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

        // Next-event estimation: point-light portal images in the hit cell.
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
                // Floyd's algorithm: uniform subset of `k` distinct indices without replacement.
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

        // Russian roulette starting at bounce `rr_start`.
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
