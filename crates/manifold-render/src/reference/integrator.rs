//! Unidirectional path-tracing integrator for the CPU reference: opaque BRDF, mesh/cell maps,
//! point/spot/rect/disc/sphere NEE with MIS, smooth thin/solid glass with Beer-Lambert absorption,
//! translucent leaves, and the softened diffuse of subsurface classes.

use super::brdf::{self, BrdfInput};
use super::camera::{PixelFilter, RefCamera};
use super::glass::{GlassParams, beer_lambert, fresnel_dielectric, ior_to_f0, refract, schlick_scalar};
use super::lights::{
    SampledLight, light_centre_local, light_image_pdf_omega, light_source_cell, sample_light_image,
    visible_light_emission,
};
use super::render::{
    AOV_MISS, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, LightSampling, RefAov, RefConfig, RefStats, SolidGlassShadows,
};
use super::sampling::{
    cosine_hemisphere, cross3, dot3, local_to_world, normalize3, onb, power_heuristic, reflect_about, sample_cone_f64,
};
use super::scene::{
    BsdfModel, REF_ARRIVAL_TOLERANCE, REF_MAX_GLASS_CROSSINGS, REF_MAX_LIGHT_IMAGES_PER_VERTEX, REF_RAY_OFFSET,
    RefCellOverride, RefCellWorldUv, RefConstMaterial, RefScene, luminance,
};
use super::textures::{self, Encoding, green_axis, sample_bilinear};
use super::trace::{HitKind, Prepared, RayKind, TraceHit, trace, trace_view_model};
use super::translate::wgsl_hash_f32;
use manifold_assets::math::{oct_decode_snorm16, srgb_to_linear, unpack_rgba8, unpack_rough_emit, unpack_tri_material};
use manifold_assets::tangents::unpack_tri_tangents;
use manifold_assets::{
    GpuMeshInst, GpuMeshMaterial, GpuMeshTri, INST_FLAG_SAMPLED_EMITTER, MESH_MAT_NORMAL_GREEN_DOWN, MESH_MAT_THIN,
    MESH_MAT_TRANSLUCENCY_SHIFT, MESH_MAT_TRANSLUCENT_FOLIAGE, MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE,
    NO_MESH_TEX, SubsurfaceClass, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};
use manifold_core::gpu::{unpack_floor_blend_t, unpack_floor_weights};
use manifold_core::march::{Surf, secondary_ray_base};
use manifold_core::rng::Rng;
use manifold_core::topo::{EDGE_T, Xf, edge_coords, locate};
use manifold_core::world::{Cell, CellId};
use std::f32::consts::FRAC_1_PI;

const SURF_MISS_ID: u32 = 0;
const SURF_VOID_ID: u32 = 1;
const SURF_MESH_ID: u32 = 11;
const SURF_SKY_ID: u32 = 12;

/// Shaded surface properties at a hit point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RefSurfacePoint {
    pub brdf: BrdfInput,
    pub emission: [f32; 3],
    pub occlusion: f32,
    pub ng: [f32; 3],
    pub ns: [f32; 3],
    pub glass: Option<GlassParams>,
    pub translucency: f32,
    /// Subsurface class: the diffuse lobe's response is `SubsurfaceClass::diffuse_response`.
    pub subsurface: SubsurfaceClass,
    pub unsupported: bool,
    pub aov_unsupported: bool,
    pub material_fallback: bool,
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
        glass: None,
        translucency: 0.0,
        subsurface: SubsurfaceClass::None,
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
        glass: None,
        translucency: 0.0,
        subsurface: SubsurfaceClass::None,
        unsupported: a.unsupported || b.unsupported,
        aov_unsupported: a.aov_unsupported || b.aov_unsupported,
        material_fallback: a.material_fallback || b.material_fallback,
        missing_layers: a.missing_layers + b.missing_layers,
    }
}

fn decode_glass(m: &GpuMeshMaterial) -> Option<GlassParams> {
    if m.flags[0] & MESH_MAT_TRANSMISSIVE == 0 {
        return None;
    }
    let transmission = ((m.flags[1] >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFF) as f32 / 255.0;
    if transmission <= 0.0 {
        return None;
    }
    let thin = (m.flags[0] & MESH_MAT_THIN) != 0;
    let ior = if m.params[3].is_finite() && m.params[3] >= 1.0001 { m.params[3] } else { 1.5 };
    let att_rgba = unpack_rgba8(m.flags[2]);
    let att_dist = f32::from_bits(m.flags[3]);
    let has_att_color = att_rgba[0] > 0.0 || att_rgba[1] > 0.0 || att_rgba[2] > 0.0;
    let sigma = if has_att_color && att_dist.is_finite() && att_dist > 0.0 {
        Some([
            -att_rgba[0].max(1.0e-4).ln() / att_dist,
            -att_rgba[1].max(1.0e-4).ln() / att_dist,
            -att_rgba[2].max(1.0e-4).ln() / att_dist,
        ])
    } else {
        None
    };
    Some(GlassParams { thin, transmission, ior, sigma })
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

fn world_vnoise(w: [f32; 2], spacing: f32, seed: u32) -> f32 {
    let mask = ((256.0 / spacing) as u32).saturating_sub(1);
    let sx = w[0] / spacing;
    let sy = w[1] / spacing;
    let ix = sx.floor();
    let iy = sy.floor();
    let fx = sx - ix;
    let fy = sy - iy;
    let ax = fx * fx * (3.0 - 2.0 * fx);
    let ay = fy * fy * (3.0 - 2.0 * fy);
    let x0 = (ix as i32 as u32) & mask;
    let x1 = x0.wrapping_add(1) & mask;
    let y0 = (iy as i32 as u32) & mask;
    let y1 = y0.wrapping_add(1) & mask;
    let v00 = wgsl_hash_f32(x0.wrapping_add(y0.wrapping_mul(1031)), seed);
    let v10 = wgsl_hash_f32(x1.wrapping_add(y0.wrapping_mul(1031)), seed);
    let v01 = wgsl_hash_f32(x0.wrapping_add(y1.wrapping_mul(1031)), seed);
    let v11 = wgsl_hash_f32(x1.wrapping_add(y1.wrapping_mul(1031)), seed);
    let top = v00 + (v10 - v00) * ax;
    let bot = v01 + (v11 - v01) * ax;
    top + (bot - top) * ay
}

fn world_macro_noise(w: [f32; 2], seed: u32) -> f32 {
    0.6 * world_vnoise(w, 32.0, seed) + 0.4 * world_vnoise(w, 8.0, seed ^ 0x9E37) - 0.5
}

/// CPU twin of `slot_macro_tint` in `light_surface.wgsl`: the warm / cool albedo multiplier of a
/// world-UV override slot with macro hue `hue` at texture-space point `w` (cells).
pub fn override_macro_tint(w: [f32; 2], hue: f32) -> [f32; 3] {
    let t = hue * 0.6 * world_macro_noise(w, 0x4855);
    [1.0 + t, 1.0 + 0.1 * t, 1.0 - t]
}

/// CPU twin of `slot_tiles` in `light_surface.wgsl`: the three sampling-coordinate offsets (in
/// image repeats) and blend weights of stochastic-tiling slot `m` (material id) with image size
/// `scale` cells and strength `strength`, at texture-space point `w` (cells).
pub fn override_slot_tiles(w: [f32; 2], scale: f32, strength: f32, m: u32) -> ([[f32; 2]; 3], [f32; 3]) {
    let h = (scale.max(1.0e-3).log2() + 1.0e-4).floor().exp2().clamp(0.125, 32.0);
    let mask = ((256.0 / h) as u32).saturating_sub(1);
    let g = [w[0] / h, w[1] / h];
    let i = [g[0].floor(), g[1].floor()];
    let f = [g[0] - i[0], g[1] - i[1]];
    let up = f[0] + f[1] > 1.0;
    let wv = if up { [f[0] + f[1] - 1.0, 1.0 - f[1], 1.0 - f[0]] } else { [1.0 - f[0] - f[1], f[0], f[1]] };
    let w4 = wv.map(|v| (v * v) * (v * v));
    let sum = (w4[0] + w4[1] + w4[2]).max(1.0e-12);
    let ip = [i[0] as i32, i[1] as i32];
    let offset = |dx: i32, dy: i32| {
        let k = ((ip[0].wrapping_add(dx) as u32) & mask)
            .wrapping_add(((ip[1].wrapping_add(dy) as u32) & mask).wrapping_mul(1031));
        [
            wgsl_hash_f32(k, 0x5431 + m * 2) * strength,
            wgsl_hash_f32(k, 0x5432 + m * 2) * strength,
        ]
    };
    let first = if up { offset(1, 1) } else { offset(0, 0) };
    ([first, offset(1, 0), offset(0, 1)], [w4[0] / sum, w4[1] / sum, w4[2] / sum])
}

fn slot_upright_signs(surf: Surf, ng: [f32; 3], upright: bool) -> [f32; 2] {
    if !upright {
        return [1.0, 1.0];
    }
    match surf {
        Surf::Floor => [1.0, -1.0],
        Surf::Ceil => [-1.0, -1.0],
        Surf::Pillar | Surf::Prop => {
            let flip_u = if ng[0].abs() > 0.5 { ng[0] < 0.0 } else { ng[1] > 0.0 };
            [if flip_u { -1.0 } else { 1.0 }, -1.0]
        }
        _ => [-1.0, -1.0],
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_cell_override(
    ov: &RefCellOverride<'_>,
    wuv: RefCellWorldUv,
    mat: u32,
    cell: &Cell,
    surf: Surf,
    index: u8,
    pos: [f32; 3],
    ng: [f32; 3],
) -> RefSurfacePoint {
    if wuv.triplanar
        && wuv.world_uv_scale > 0.0
        && matches!(surf, Surf::Floor | Surf::Ceil)
        && let Some(sp) = eval_cell_override_triplanar(ov, wuv, mat, cell, surf, pos, ng)
    {
        return sp;
    }
    let ([u, v], mut dp_du, mut dp_dv) = cell_surface_uv_and_basis(cell, surf, index, pos, ng);
    let (uv, world_coords) = if wuv.world_uv_scale > 0.0 {
        let w = match surf {
            Surf::Floor | Surf::Ceil => {
                let m = cell.uv_origin.matrix();
                // Inverse of orthogonal D4 matrix `m` is its transpose.
                let g = if surf == Surf::Floor { [cell.floor.gx, cell.floor.gy] } else { [cell.ceil.gx, cell.ceil.gy] };
                let du_xy = [m[0][0], m[0][1]];
                let dv_xy = [m[1][0], m[1][1]];
                dp_du = [du_xy[0], du_xy[1], g[0] * du_xy[0] + g[1] * du_xy[1]];
                dp_dv = [dv_xy[0], dv_xy[1], g[0] * dv_xy[0] + g[1] * dv_xy[1]];
                cell.uv_origin.apply([pos[0], pos[1]])
            }
            Surf::Wall | Surf::ExitPanel | Surf::Riser | Surf::Soffit => {
                let e = index.min(3);
                let m = cell.uv_origin.matrix();
                let et = EDGE_T[e as usize];
                let et_uv = [m[0][0] * et[0] + m[0][1] * et[1], m[1][0] * et[0] + m[1][1] * et[1]];
                let wxy = cell.uv_origin.apply([pos[0], pos[1]]);
                dp_du = [et[0], et[1], 0.0];
                dp_dv = [0.0, 0.0, 1.0];
                [wxy[0] * et_uv[0] + wxy[1] * et_uv[1], pos[2]]
            }
            _ => [u, v],
        };
        let sg = slot_upright_signs(surf, ng, ov.upright);
        dp_du = [dp_du[0] * sg[0], dp_du[1] * sg[0], dp_du[2] * sg[0]];
        dp_dv = [dp_dv[0] * sg[1], dp_dv[1] * sg[1], dp_dv[2] * sg[1]];
        let sc = ov.scale.max(1.0e-3);
        let ou = (w[0] * sg[0]) / sc;
        let ov_v = (w[1] * sg[1]) / sc;
        ([ou - ou.floor(), ov_v - ov_v.floor()], Some(w))
    } else {
        let mut ou = u / ov.scale;
        ou -= ou.floor();
        let mut ov_v = v / ov.scale;
        ov_v -= ov_v.floor();
        if ov.upright {
            ov_v = 1.0 - ov_v;
            dp_dv = [-dp_dv[0], -dp_dv[1], -dp_dv[2]];
        }
        ([ou, ov_v], None)
    };
    // Stochastic tiling blends three shifted copies of every map (world-UV slots only).
    let tiles = world_coords
        .filter(|_| wuv.anti_tiling > 0.0)
        .map(|w| override_slot_tiles(w, wuv.world_uv_scale, wuv.anti_tiling, mat));
    let sample = |layer: &[u8], enc: Encoding| -> [f32; 4] {
        let Some((offsets, weights)) = tiles else {
            return sample_bilinear(layer, ov.side, uv, enc);
        };
        let mut out = [0.0f32; 4];
        for (o, wt) in offsets.iter().zip(weights) {
            let s = sample_bilinear(layer, ov.side, [uv[0] + o[0], uv[1] + o[1]], enc);
            for (acc, v) in out.iter_mut().zip(s) {
                *acc += v * wt;
            }
        }
        out
    };
    let orm = sample(ov.orm, Encoding::Linear);
    let ntex = sample(ov.normal, Encoding::Linear);
    let n_ts = [ntex[0] * 2.0 - 1.0, ntex[1] * 2.0 - 1.0, ntex[2] * 2.0 - 1.0];
    let ns = apply_tangent_normal(ng, ng, dp_du, dp_dv, n_ts, ov.normal_y_down);
    let em_mask = orm[3];
    let (base, roughness) = if let (Some(w), true) = (world_coords, wuv.macro_strength > 0.0 || wuv.macro_hue > 0.0) {
        let alb_srgb = sample(ov.albedo, Encoding::Linear);
        let mul = 1.0 + wuv.macro_strength * 0.5 * world_macro_noise(w, 0x4D41);
        let tint = if wuv.macro_hue > 0.0 { override_macro_tint(w, wuv.macro_hue) } else { [1.0; 3] };
        let shade = |c: f32, tint: f32| {
            let c = (c * mul).clamp(0.02, 0.98);
            srgb_to_linear(if wuv.macro_hue > 0.0 { (c * tint).clamp(0.02, 0.98) } else { c })
        };
        let base = [
            shade(alb_srgb[0], tint[0]),
            shade(alb_srgb[1], tint[1]),
            shade(alb_srgb[2], tint[2]),
        ];
        let rough = (orm[1] + wuv.macro_strength * 0.2 * world_macro_noise(w, 0x5247)).clamp(0.04, 1.0);
        (base, rough)
    } else {
        let alb = sample(ov.albedo, Encoding::Srgb);
        ([alb[0], alb[1], alb[2]], orm[1].clamp(0.0, 1.0))
    };
    RefSurfacePoint {
        brdf: BrdfInput { base, roughness, metallic: orm[2].clamp(0.0, 1.0), model: BsdfModel::Physical },
        emission: [ov.emission[0] * em_mask, ov.emission[1] * em_mask, ov.emission[2] * em_mask],
        occlusion: orm[0].clamp(0.0, 1.0),
        ng,
        ns,
        glass: None,
        translucency: 0.0,
        subsurface: SubsurfaceClass::None,
        unsupported: false,
        aov_unsupported: false,
        material_fallback: false,
        missing_layers: 0,
    }
}

/// Floors and ceilings of a triplanar slot (`SurfaceLayout::triplanar`) where a side projection
/// has weight: the CPU twin of the projection loop in WGSL `eval_cell_surface`, with the weights
/// taken from the geometric normal. `None` where the surface is drawn from above only. Stochastic
/// tiling applies to every projection, on its own texture-space coordinates (`slot_tri_coords`
/// for the sides), as in the shader.
fn eval_cell_override_triplanar(
    ov: &RefCellOverride<'_>,
    wuv: RefCellWorldUv,
    mat: u32,
    cell: &Cell,
    surf: Surf,
    pos: [f32; 3],
    ng: [f32; 3],
) -> Option<RefSurfacePoint> {
    let m = cell.uv_origin.matrix();
    let n_tex = [m[0][0] * ng[0] + m[0][1] * ng[1], m[1][0] * ng[0] + m[1][1] * ng[1], ng[2]];
    let tw = crate::surface_params::tri_weights(n_tex);
    if tw[0] <= 0.0 && tw[1] <= 0.0 {
        return None;
    }
    let w = cell.uv_origin.apply([pos[0], pos[1]]);
    let sc = ov.scale.max(1.0e-3);
    let g = if surf == Surf::Floor { [cell.floor.gx, cell.floor.gy] } else { [cell.ceil.gx, cell.ceil.gy] };
    let hand = if cell.uv_origin.mirror { -1.0 } else { 1.0 };
    let side = if ov.upright { -1.0 } else { 1.0 };
    let mut alb = [0.0f32; 3];
    let mut orm = [0.0f32; 4];
    let mut ns = [0.0f32; 3];
    for (proj, wp) in [(0, tw[2]), (1, tw[0]), (2, tw[1])] {
        if wp <= 0.0 {
            continue;
        }
        // `tile_w`: the unscaled texture-space point the stochastic tiling grid is evaluated at.
        let (tile_w, coords, dp_du, dp_dv) = if proj == 0 {
            let sg = slot_upright_signs(surf, ng, ov.upright);
            // The inverse of the orthogonal matrix `m` is its transpose.
            let (du, dv) = ([m[0][0], m[0][1]], [m[1][0], m[1][1]]);
            (
                w,
                [w[0] * sg[0], w[1] * sg[1]],
                [du[0] * sg[0], du[1] * sg[0], (g[0] * du[0] + g[1] * du[1]) * sg[0]],
                [dv[0] * sg[1], dv[1] * sg[1], (g[0] * dv[0] + g[1] * dv[1]) * sg[1]],
            )
        } else {
            // WGSL `slot_tri_u_tex`: the texture-space axis u runs along, as on a riser or soffit
            // facing the same way.
            let (sx, sy) = (if n_tex[0] >= 0.0 { 1.0 } else { -1.0 }, if n_tex[1] >= 0.0 { 1.0 } else { -1.0 });
            let axis = if proj == 1 { [0.0, sx * hand] } else { [-sy * hand, 0.0] };
            let chart = [m[0][0] * axis[0] + m[1][0] * axis[1], m[0][1] * axis[0] + m[1][1] * axis[1]];
            let tw_side = [w[0] * axis[0] + w[1] * axis[1], pos[2]];
            (tw_side, [tw_side[0] * side, tw_side[1] * side], [chart[0] * side, chart[1] * side, 0.0], [0.0, 0.0, side])
        };
        let (ou, ov_v) = (coords[0] / sc, coords[1] / sc);
        let uv = [ou - ou.floor(), ov_v - ov_v.floor()];
        let tiles =
            (wuv.anti_tiling > 0.0).then(|| override_slot_tiles(tile_w, wuv.world_uv_scale, wuv.anti_tiling, mat));
        let sample = |layer: &[u8]| -> [f32; 4] {
            let Some((offsets, weights)) = tiles else {
                return sample_bilinear(layer, ov.side, uv, Encoding::Linear);
            };
            let mut out = [0.0f32; 4];
            for (o, wt) in offsets.iter().zip(weights) {
                let s = sample_bilinear(layer, ov.side, [uv[0] + o[0], uv[1] + o[1]], Encoding::Linear);
                for (acc, v) in out.iter_mut().zip(s) {
                    *acc += v * wt;
                }
            }
            out
        };
        let a = sample(ov.albedo);
        let o = sample(ov.orm);
        let ntex = sample(ov.normal);
        let n_ts = [ntex[0] * 2.0 - 1.0, ntex[1] * 2.0 - 1.0, ntex[2] * 2.0 - 1.0];
        let n_p = apply_tangent_normal(ng, ng, dp_du, dp_dv, n_ts, ov.normal_y_down);
        for k in 0..3 {
            alb[k] += a[k] * wp;
            ns[k] += n_p[k] * wp;
        }
        for k in 0..4 {
            orm[k] += o[k] * wp;
        }
    }
    // Macro variation (strength and hue) stays on the from-above coordinates, as in the shader.
    let (mul, rough_shift) = if wuv.macro_strength > 0.0 {
        (
            1.0 + wuv.macro_strength * 0.5 * world_macro_noise(w, 0x4D41),
            wuv.macro_strength * 0.2 * world_macro_noise(w, 0x5247),
        )
    } else {
        (1.0, 0.0)
    };
    let tint = if wuv.macro_hue > 0.0 { override_macro_tint(w, wuv.macro_hue) } else { [1.0; 3] };
    let base = [0, 1, 2].map(|k| {
        let c = (alb[k] * mul).clamp(0.02, 0.98);
        srgb_to_linear(if wuv.macro_hue > 0.0 { (c * tint[k]).clamp(0.02, 0.98) } else { c })
    });
    let ns = if dot3(ns, ns) > 1.0e-8 { normalize3(ns) } else { ng };
    Some(RefSurfacePoint {
        brdf: BrdfInput {
            base,
            roughness: (orm[1] + rough_shift).clamp(0.04, 1.0),
            metallic: orm[2].clamp(0.0, 1.0),
            model: BsdfModel::Physical,
        },
        emission: [ov.emission[0] * orm[3], ov.emission[1] * orm[3], ov.emission[2] * orm[3]],
        occlusion: orm[0].clamp(0.0, 1.0),
        ng,
        ns,
        glass: None,
        translucency: 0.0,
        subsurface: SubsurfaceClass::None,
        unsupported: false,
        aov_unsupported: false,
        material_fallback: false,
        missing_layers: 0,
    })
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
        let wuv = scene.cell_world_uv.get(mat_id as usize).copied().unwrap_or_default();
        return eval_cell_override(ov, wuv, mat_id as u32, cell, surf, index, pos, ng);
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

/// Linear base colour of a mesh triangle's sRGB-encoded colour `rgb` times `inst`'s tint, before
/// the base texture and the clamp (see [`clamp_albedo`]): a tint above 1 may take it past 1 here,
/// as in the shaders, which multiply colour, tint and texel and clamp the product to a valid albedo
/// (`light_mesh.wgsl`, `secondary_mesh_surface`, `glass_shadow_step`).
fn tinted_linear(inst: &GpuMeshInst, rgb: [f32; 3]) -> [f32; 3] {
    let t = manifold_assets::inst_tint::inst_tint(inst);
    [0, 1, 2].map(|k| {
        let c = (rgb[k] * t[k]).max(0.0);
        if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    })
}

/// A base colour clamped to `0..=1` after the tint and the texture were multiplied in.
fn clamp_albedo(base: [f32; 3]) -> [f32; 3] {
    base.map(|c| c.clamp(0.0, 1.0))
}

fn mesh_tangent_vectors(
    inst: &GpuMeshInst,
    tri: &GpuMeshTri,
    bary: [f32; 2],
    ns: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let to_cell = |v: [f32; 3]| {
        [
            inst.c2l_row0[0] * v[0] + inst.c2l_row1[0] * v[1] + inst.c2l_row2[0] * v[2],
            inst.c2l_row0[1] * v[0] + inst.c2l_row1[1] * v[1] + inst.c2l_row2[1] * v[2],
            inst.c2l_row0[2] * v[0] + inst.c2l_row1[2] * v[1] + inst.c2l_row2[2] * v[2],
        ]
    };

    // R52 packed per-vertex tangents in `tri.uv2[3]` (matches `light_mesh.wgsl::mesh_tangent_frame`).
    let packed = tri.uv2[3].to_bits();
    let n0 = oct_decode_snorm16(tri.normals[0]);
    let n1 = oct_decode_snorm16(tri.normals[1]);
    let n2 = oct_decode_snorm16(tri.normals[2]);
    if let Some(([t0, t1, t2], w_sign)) = unpack_tri_tangents([n0, n1, n2], packed) {
        let w0 = 1.0 - bary[0] - bary[1];
        let t_local = [
            t0[0] * w0 + t1[0] * bary[0] + t2[0] * bary[1],
            t0[1] * w0 + t1[1] * bary[0] + t2[1] * bary[1],
            t0[2] * w0 + t1[2] * bary[0] + t2[2] * bary[1],
        ];
        let t_c = to_cell(t_local);
        let ndt = dot3(ns, t_c);
        let t_ortho = [t_c[0] - ns[0] * ndt, t_c[1] - ns[1] * ndt, t_c[2] - ns[2] * ndt];
        let t_len = dot3(t_ortho, t_ortho).sqrt();
        if t_len > 1.0e-6 {
            let t = [t_ortho[0] / t_len, t_ortho[1] / t_len, t_ortho[2] / t_len];
            let nl = [
                n0[0] * w0 + n1[0] * bary[0] + n2[0] * bary[1],
                n0[1] * w0 + n1[1] * bary[0] + n2[1] * bary[1],
                n0[2] * w0 + n1[2] * bary[0] + n2[2] * bary[1],
            ];
            let n_raw_c = to_cell(nl);
            let r0 = [inst.c2l_row0[0], inst.c2l_row0[1], inst.c2l_row0[2]];
            let r1 = [inst.c2l_row1[0], inst.c2l_row1[1], inst.c2l_row1[2]];
            let r2 = [inst.c2l_row2[0], inst.c2l_row2[1], inst.c2l_row2[2]];
            let det_sign = if dot3(cross3(r0, r1), r2) < 0.0 { -1.0f32 } else { 1.0f32 };
            let face_sign = if dot3(n_raw_c, n_raw_c) > 1.0e-12 && dot3(ns, n_raw_c) < 0.0 { -1.0f32 } else { 1.0f32 };
            // `b_gl` points to image top (`-v`); `apply_tangent_normal` expects `+v` (`-b_gl`).
            let c = cross3(ns, t);
            let s = -(w_sign * det_sign * face_sign);
            let b_dpdv = [c[0] * s, c[1] * s, c[2] * s];
            return Some((t, b_dpdv));
        }
    }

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
    Some((normalize3(to_cell(t_local)), normalize3(to_cell(b_local))))
}

/// Resolve material, normals, occlusion, glass/translucency, and emission for any surface hit.
pub(crate) fn build_surface_point(p: &Prepared<'_>, hit: &TraceHit, view_dir: [f32; 3]) -> RefSurfacePoint {
    let scene = p.scene;
    let ng = hit.ng;
    let ns_interp = if dot3(hit.ns, view_dir) < 1.0e-4 { ng } else { hit.ns };

    let mut sp = match hit.kind {
        HitKind::Cell { surf, index, .. } => {
            let cell = scene.world.cell(hit.cell);
            match surf {
                Surf::Floor => {
                    let splat = cell.floor_splat.filter(|s| s.check().is_ok());
                    if let (Some(packed), Some(_)) = (&p.blended_cells[hit.cell as usize], splat) {
                        // Floor splat: the layers the shader mixes, by the same weights.
                        let layers = unpack_floor_weights(packed, [hit.pos[0], hit.pos[1]]);
                        let mut acc: Option<(RefSurfacePoint, f32)> = None;
                        for (mat_id, w) in layers {
                            if w <= 0.0 {
                                continue;
                            }
                            let s = eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, mat_id);
                            acc = Some(match acc {
                                None => (s, w),
                                Some((a, wa)) => (mix_surface_points(a, s, w / (wa + w), ng), wa + w),
                            });
                        }
                        match acc {
                            Some((s, _)) => s,
                            None => eval_cell_material_id(scene, cell, surf, index, hit.pos, ng, cell.floor_mat),
                        }
                    } else if let (Some(packed), Some(fb)) = (&p.blended_cells[hit.cell as usize], cell.floor_blend) {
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
            let tri = meshes.tri(tri_idx).expect("mesh hit triangle in range");
            let uv = tri.uv_at(bary[0], bary[1]);
            let mat_id = ((tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK) as usize;
            let mut missing_layers = 0u32;

            if mat_id == 0 || mat_id >= scene.mesh_materials.len() {
                let material_fallback = mat_id != 0;
                // Per-vertex colour where the triangle carries it (`mesh_tri_color` in `march.wgsl`),
                // times the instance tint and the base texture, clamped to a valid albedo.
                let mut base = tinted_linear(inst, tri.color_at(bary[0], bary[1]));
                if let Some(tex) = sample_mesh_layer(scene, tri.tex_layer, uv, Encoding::Srgb, &mut missing_layers) {
                    base = [base[0] * tex[0], base[1] * tex[1], base[2] * tex[2]];
                }
                let base = clamp_albedo(base);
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
                    glass: None,
                    translucency: 0.0,
                    subsurface: SubsurfaceClass::None,
                    unsupported: false,
                    aov_unsupported: false,
                    material_fallback,
                    missing_layers,
                }
            } else {
                let m = &scene.mesh_materials[mat_id];
                let mut base = tinted_linear(inst, tri.color_at(bary[0], bary[1]));
                let base_word = if m.layers[0] != NO_MESH_TEX { m.layers[0] } else { tri.tex_layer };
                if let Some(tex) = sample_mesh_layer(scene, base_word, uv, Encoding::Srgb, &mut missing_layers) {
                    base = [base[0] * tex[0], base[1] * tex[1], base[2] * tex[2]];
                }
                let base = clamp_albedo(base);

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
                    && let Some((t_c, b_c)) = mesh_tangent_vectors(inst, tri, bary, ns_interp)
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

                let glass = decode_glass(m);
                let translucency = if glass.is_none() && (m.flags[0] & MESH_MAT_TRANSLUCENT_FOLIAGE) != 0 {
                    ((m.flags[1] >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFF) as f32 / 255.0
                } else {
                    0.0
                };
                // As `shade_mesh_pbr`: the class applies to materials that are neither glass nor
                // translucent sheets.
                let subsurface =
                    if glass.is_none() && (m.flags[0] & (MESH_MAT_TRANSLUCENT_FOLIAGE | MESH_MAT_TRANSMISSIVE)) == 0 {
                        SubsurfaceClass::from_gpu_flags(m.flags[0])
                    } else {
                        SubsurfaceClass::None
                    };

                RefSurfacePoint {
                    brdf: BrdfInput { base, roughness, metallic, model: BsdfModel::Physical },
                    emission,
                    occlusion,
                    ng,
                    ns,
                    glass,
                    translucency,
                    subsurface,
                    unsupported: false,
                    aov_unsupported: false,
                    material_fallback: false,
                    missing_layers,
                }
            }
        }
        HitKind::Light { .. } | HitKind::Sky | HitKind::Void | HitKind::Reached | HitKind::OutOfRange => {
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
fn rehome_point_ray(
    scene: &RefScene<'_>,
    cell: CellId,
    o: [f32; 3],
    dir: [f32; 3],
    chart: Xf,
) -> Option<(CellId, [f32; 3], [f32; 3], Xf)> {
    if (0.0..=1.0).contains(&o[0]) && (0.0..=1.0).contains(&o[1]) {
        return Some((cell, o, dir, chart));
    }
    let located = locate(scene.world, cell, [o[0], o[1]])?;
    let new_o = [located.p[0], located.p[1], o[2] + located.xf.dz];
    let new_dir = located.xf.dir3(dir);
    let new_chart = located.xf.inverse().then(&chart);
    Some((located.cell, new_o, new_dir, new_chart))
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
    rehome_point_ray(scene, cell, o, dir, chart)
}

enum ShadowTarget {
    Sky,
    Point { cell: CellId, pos: [f32; 3] },
}

/// Trace a shadow ray from `(cell, o, d, chart)` up to `t_max`, transmitting through thin glass
/// (and solid glass in `SolidGlassShadows::Straight` mode with Beer-Lambert absorption).
/// Returns `Some(transmittance)` when unblocked, `None` when occluded.
#[allow(clippy::too_many_arguments)]
fn trace_shadow_transmittance(
    p: &Prepared<'_>,
    mut cell: CellId,
    mut o: [f32; 3],
    mut d: [f32; 3],
    mut chart: Xf,
    mut remaining: f32,
    target: ShadowTarget,
    cfg: &RefConfig,
    stats: &mut RefStats,
) -> Option<[f32; 3]> {
    let scene = p.scene;
    let mut tp = [1.0f32; 3];
    let mut inside_sigma: Option<[f32; 3]> = None;
    let mut crossings = 0u32;

    loop {
        stats.rays += 1;
        stats.shadow_rays += 1;
        let sh = trace(p, cell, o, d, chart, remaining, RayKind::Shadow, cfg.max_portal_steps);
        if let Some(sigma) = inside_sigma {
            let att = beer_lambert(sigma, sh.t);
            tp = [tp[0] * att[0], tp[1] * att[1], tp[2] * att[2]];
        }

        match (&target, sh.kind) {
            (ShadowTarget::Sky, HitKind::Sky) => return Some(tp),
            (ShadowTarget::Point { cell: lc, pos: lp }, HitKind::Reached) => {
                if sh.cell == *lc {
                    let dx = sh.pos[0] - lp[0];
                    let dy = sh.pos[1] - lp[1];
                    let dz = sh.pos[2] - lp[2];
                    if dx * dx + dy * dy + dz * dz <= REF_ARRIVAL_TOLERANCE * REF_ARRIVAL_TOLERANCE {
                        return Some(tp);
                    }
                }
                return None;
            }
            (_, HitKind::Mesh { inst: inst_idx, tri: tri_idx, bary }) => {
                let meshes = scene.meshes?;
                // Match GPU sampled-emitter shadow backoff (`0.025` cells in `light_phys_jobs.wgsl`)
                // so a fitted area light extracted from an emissive mesh does not self-shadow at its rim.
                if scene.exclude_sampled_emitter_emission
                    && matches!(target, ShadowTarget::Point { .. })
                    && (meshes.instances[inst_idx as usize].meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0
                    && (remaining - sh.t) <= 0.025
                {
                    return Some(tp);
                }
                let tri = meshes.tri(tri_idx)?;
                let mat_id = ((tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK) as usize;
                if mat_id == 0 || mat_id >= scene.mesh_materials.len() {
                    return None;
                }
                let m = &scene.mesh_materials[mat_id];
                let g = decode_glass(m)?;
                if !g.thin && cfg.solid_glass_shadows == SolidGlassShadows::Opaque {
                    return None;
                }
                crossings += 1;
                if crossings > REF_MAX_GLASS_CROSSINGS {
                    return None;
                }

                // Evaluate base colour (the colour the pane is drawn with, per vertex where the
                // triangle has it, x tint x optional base texture) at the hit UV.
                let mut base = tinted_linear(&meshes.instances[inst_idx as usize], tri.color_at(bary[0], bary[1]));
                let base_word = if m.layers[0] != NO_MESH_TEX { m.layers[0] } else { tri.tex_layer };
                if base_word != NO_MESH_TEX
                    && let Some((bytes, side)) = textures::layer(&scene.textures, base_word)
                {
                    let tex = sample_bilinear(bytes, side, tri.uv_at(bary[0], bary[1]), Encoding::Srgb);
                    base = [base[0] * tex[0], base[1] * tex[1], base[2] * tex[2]];
                }
                let base = clamp_albedo(base);

                let f0 = ior_to_f0(g.ior);
                let cos_i = dot3([-sh.dir[0], -sh.dir[1], -sh.dir[2]], sh.ng).clamp(0.0, 1.0);
                let pass = g.transmission * (1.0 - schlick_scalar(f0, cos_i));
                tp = [tp[0] * base[0] * pass, tp[1] * base[1] * pass, tp[2] * base[2] * pass];
                if tp[0] <= 1.0e-7 && tp[1] <= 1.0e-7 && tp[2] <= 1.0e-7 {
                    return None;
                }
                if !g.thin {
                    inside_sigma = if sh.entering { g.sigma } else { None };
                }

                let step_past = REF_RAY_OFFSET;
                let new_rem = remaining - sh.t - step_past;
                if new_rem <= 0.0 {
                    if let ShadowTarget::Point { cell: lc, pos: lp } = target
                        && sh.cell == lc
                    {
                        let dx = sh.pos[0] - lp[0];
                        let dy = sh.pos[1] - lp[1];
                        let dz = sh.pos[2] - lp[2];
                        if dx * dx + dy * dy + dz * dz <= REF_ARRIVAL_TOLERANCE * REF_ARRIVAL_TOLERANCE {
                            return Some(tp);
                        }
                    }
                    return None;
                }
                let next_o = [
                    sh.pos[0] + sh.dir[0] * step_past,
                    sh.pos[1] + sh.dir[1] * step_past,
                    sh.pos[2] + sh.dir[2] * step_past,
                ];
                let (nc, no, nd, nch) = rehome_point_ray(scene, sh.cell, next_o, sh.dir, sh.chart)?;
                cell = nc;
                o = no;
                d = nd;
                chart = nch;
                remaining = new_rem;
            }
            _ => return None,
        }
    }
}

/// What a subsurface class adds to the BRDF `f(v, l)` of `sp` for light at cosine `ndl` to its
/// shading normal: the diffuse part reweighted from Lambert's cosine to the class's response
/// (`SubsurfaceClass::diffuse_ratio`, as `subsurface_response` in the shaders). `None` without a class.
fn subsurface_extra(sp: &RefSurfacePoint, v: [f32; 3], ndl: f32) -> Option<[f32; 3]> {
    if sp.subsurface == SubsurfaceClass::None || ndl <= 0.0 || dot3(sp.ns, v) <= 0.0 {
        return None;
    }
    let fd = brdf::diffuse(&sp.brdf);
    let r = sp.subsurface.diffuse_ratio(ndl);
    Some([fd[0] * (r[0] - 1.0), fd[1] * (r[1] - 1.0), fd[2] * (r[2] - 1.0)])
}

/// Evaluate BSDF * |cos| and MIS PDF for an NEE direction `l` on any surface point (opaque,
/// transmissive opaque-remainder, or two-sided translucent). Returns `Some((f_cos, pdf_bsdf, side))`.
fn eval_nee_bsdf(sp: &RefSurfacePoint, v: [f32; 3], l: [f32; 3]) -> Option<([f32; 3], f32, f32)> {
    let ndl_g = dot3(l, sp.ng);
    if let Some(g) = sp.glass {
        // Transmissive surface: NEE only lights the opaque Lambert remainder on the front side.
        if g.transmission >= 1.0 || ndl_g <= 0.0 {
            return None;
        }
        let ndl_s = dot3(l, sp.ns);
        if ndl_s <= 0.0 {
            return None;
        }
        let f0 = ior_to_f0(g.ior);
        let ndv = dot3(v, sp.ng).clamp(0.0, 1.0);
        let f_s = schlick_scalar(f0, ndv);
        let rem = (1.0 - f_s) * (1.0 - g.transmission);
        let scale = rem * FRAC_1_PI * ndl_s;
        let f_cos = [sp.brdf.base[0] * scale, sp.brdf.base[1] * scale, sp.brdf.base[2] * scale];
        let pdf = rem * ndl_s * FRAC_1_PI;
        return Some((f_cos, pdf, 1.0));
    }

    if ndl_g > 0.0 {
        let ndl_s = dot3(l, sp.ns);
        if ndl_s <= 0.0 {
            return None;
        }
        let front_scale = 1.0 - sp.translucency;
        let mut f = brdf::eval(&sp.brdf, sp.ns, v, l);
        if let Some(x) = subsurface_extra(sp, v, ndl_s) {
            f = [f[0] + x[0], f[1] + x[1], f[2] + x[2]];
        }
        let pdf = brdf::pdf(&sp.brdf, sp.ns, v, l) * front_scale;
        let s = front_scale * ndl_s;
        Some(([f[0] * s, f[1] * s, f[2] * s], pdf, 1.0))
    } else if sp.translucency > 0.0 && ndl_g < 0.0 {
        let cos_back = -ndl_g;
        let s = sp.translucency * FRAC_1_PI * cos_back;
        let f_cos = [sp.brdf.base[0] * s, sp.brdf.base[1] * s, sp.brdf.base[2] * s];
        let pdf = sp.translucency * cos_back * FRAC_1_PI;
        Some((f_cos, pdf, -1.0))
    } else {
        None
    }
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
        RayKind::CameraAov,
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
        HitKind::Light { .. } => RefAov {
            t: hit.t,
            surf: SURF_MISS_ID,
            cell: hit.cell,
            normal: [0.0; 3],
            mesh: None,
            portal_steps: hit.steps,
            flags: AOV_MISS,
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

    let mut is_camera_ray = true;
    let mut bounces_done = 0u32; // non-glass bounces completed so far (0 at first non-glass vertex)
    let mut clamp_vertex_k = 1u32;
    let mut glass_crossings = 0u32;

    // MIS & indirect-occlusion state carried from the previous non-null vertex.
    let mut prev_is_camera = true;
    let mut prev_is_delta = false;
    let mut prev_bsdf_pdf = 0.0f32;
    let mut prev_vertex_cell = cam.camera.cell;
    let mut prev_vertex_x_off = cam.camera.pos;
    let mut prev_vertex_dir = d0;
    let mut prev_vertex_chart = Xf::IDENTITY;
    let mut prev_subset_prob = 1.0f32;
    let mut accum_seg_dist = 0.0f32;
    let mut pending_ao = 1.0f32;

    // Medium and caustic-guard state for solid refractive glass.
    let mut medium_sigma: Option<[f32; 3]> = None;
    let mut seen_non_delta = false;
    let mut refracted_solid = false;

    loop {
        let t_max = if is_camera_ray { cfg.primary_range } else { cfg.max_distance };
        let kind = if is_camera_ray { RayKind::Camera } else { RayKind::Secondary };

        stats.rays += 1;
        let mut hit = trace(p, cell, o, d, chart, t_max, kind, cfg.max_portal_steps);
        accum_seg_dist += hit.t;

        if let Some(sigma) = medium_sigma {
            let att = beer_lambert(sigma, hit.t);
            beta = [beta[0] * att[0], beta[1] * att[1], beta[2] * att[2]];
        }

        match hit.kind {
            HitKind::Sky => {
                let dir_root = hit.chart.dir3(hit.dir);
                if let Some(sun) = scene.sky.sun
                    && sun.contains_dir(dir_root)
                {
                    let suppress =
                        seen_non_delta && refracted_solid && cfg.solid_glass_shadows == SolidGlassShadows::Straight;
                    let w = if suppress {
                        0.0
                    } else if prev_is_camera || prev_is_delta {
                        1.0
                    } else {
                        power_heuristic(prev_bsdf_pdf, sun.cone_pdf())
                    };
                    if w > 0.0 {
                        add_contrib(
                            &mut rad,
                            [
                                beta[0] * sun.radiance[0] * w,
                                beta[1] * sun.radiance[1] * w,
                                beta[2] * sun.radiance[2] * w,
                            ],
                            clamp_vertex_k,
                            cfg.clamp,
                        );
                    }
                }
                let env_beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
                let env = scene.sky.environment.radiance(dir_root);
                add_contrib(
                    &mut rad,
                    [env_beta[0] * env[0], env_beta[1] * env[1], env_beta[2] * env[2]],
                    clamp_vertex_k,
                    cfg.clamp,
                );
                break;
            }
            HitKind::Light { light: light_idx, front, image_centre } => {
                stats.light_hits += 1;
                let light = &scene.lights[light_idx as usize];
                if let Some((l_rad, two_sided)) = visible_light_emission(light)
                    && (front || two_sided)
                {
                    let w = if prev_is_camera || prev_is_delta {
                        1.0
                    } else {
                        match cfg.light_sampling {
                            LightSampling::NeeOnly => 0.0,
                            LightSampling::BsdfOnly => 1.0,
                            LightSampling::Mis => {
                                let to_prev = hit.chart.then(&prev_vertex_chart.inverse());
                                let centre_prev = to_prev.point3(image_centre);
                                let local_c = light_centre_local(light);
                                let found = p.light_images[prev_vertex_cell as usize].iter().find(|img| {
                                    if img.light != light_idx {
                                        return false;
                                    }
                                    let c = img.xf.point3(local_c);
                                    let dx = c[0] - centre_prev[0];
                                    let dy = c[1] - centre_prev[1];
                                    let dz = c[2] - centre_prev[2];
                                    dx * dx + dy * dy + dz * dz <= 1.0e-6
                                });
                                if let Some(img) = found {
                                    let pdf_nee = light_image_pdf_omega(
                                        light,
                                        &img.xf,
                                        prev_vertex_x_off,
                                        prev_vertex_dir,
                                        accum_seg_dist,
                                    ) * prev_subset_prob;
                                    if pdf_nee > 0.0 { power_heuristic(prev_bsdf_pdf, pdf_nee) } else { 1.0 }
                                } else {
                                    1.0
                                }
                            }
                        }
                    };
                    if w > 0.0 {
                        // Light hits are explicitly sampled emitters: use `beta` before `pending_ao`.
                        add_contrib(
                            &mut rad,
                            [beta[0] * l_rad[0] * w, beta[1] * l_rad[1] * w, beta[2] * l_rad[2] * w],
                            clamp_vertex_k,
                            cfg.clamp,
                        );
                    }
                }
                break;
            }
            HitKind::Reached => {
                if is_camera_ray {
                    add_contrib(&mut rad, cfg.miss_radiance, clamp_vertex_k, cfg.clamp);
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
        // Rays leaving a twist-wedge floor hit start on the floor plane, as on the GPU.
        if let HitKind::Cell { surf, .. } = hit.kind {
            hit.pos = secondary_ray_base(scene.world.cell(hit.cell), surf, hit.pos);
        }

        let v = [-hit.dir[0], -hit.dir[1], -hit.dir[2]];
        let mut sp = build_surface_point(p, &hit, v);
        // Single-counting parity with GPU physical mode: non-delta secondary bounces exclude
        // surface emission on explicitly sampled emitters (`INST_FLAG_SAMPLED_EMITTER` meshes
        // and lit ceiling panels) already accounted for via NEE in `scene.lights`.
        if scene.exclude_sampled_emitter_emission && !prev_is_camera && !prev_is_delta {
            let is_sampled_emitter = match hit.kind {
                HitKind::Mesh { inst, .. } => {
                    scene.meshes.is_some_and(|m| (m.instances[inst as usize].meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0)
                }
                HitKind::Cell { surf: Surf::Ceil, .. } => scene.world.cell(hit.cell).light.lit(),
                _ => false,
            };
            if is_sampled_emitter {
                sp.emission = [0.0; 3];
            }
        }
        if sp.unsupported {
            stats.unsupported_hits += 1;
        }
        if sp.material_fallback {
            stats.material_fallbacks += 1;
        }
        stats.missing_layers += u64::from(sp.missing_layers);

        // Handle transmissive thin/solid glass vertices.
        if let Some(g) = sp.glass {
            glass_crossings += 1;
            if glass_crossings > REF_MAX_GLASS_CROSSINGS {
                stats.glass_cut += 1;
                break;
            }
            stats.glass_events += 1;

            let cos_i = dot3(v, sp.ng).clamp(0.0, 1.0);
            let f0 = ior_to_f0(g.ior);
            let eta = if hit.entering { 1.0 / g.ior } else { g.ior };
            let f_prob = if g.thin { schlick_scalar(f0, cos_i) } else { fresnel_dielectric(cos_i, eta) };
            let can_continue_non_glass = bounces_done < cfg.max_bounces;

            // If there is an opaque remainder (T < 1), evaluate emission and NEE for that remainder.
            if g.transmission < 1.0 {
                let occ_beta = if prev_is_camera {
                    beta
                } else {
                    [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao]
                };
                if sp.emission[0] > 0.0 || sp.emission[1] > 0.0 || sp.emission[2] > 0.0 {
                    add_contrib(
                        &mut rad,
                        [
                            occ_beta[0] * sp.emission[0],
                            occ_beta[1] * sp.emission[1],
                            occ_beta[2] * sp.emission[2],
                        ],
                        clamp_vertex_k,
                        cfg.clamp,
                    );
                }
                eval_nee_at_vertex(
                    p,
                    &hit,
                    &sp,
                    v,
                    occ_beta,
                    can_continue_non_glass,
                    clamp_vertex_k,
                    cfg,
                    rng,
                    stats,
                    &mut rad,
                );
            } else if sp.emission[0] > 0.0 || sp.emission[1] > 0.0 || sp.emission[2] > 0.0 {
                let occ_beta = if prev_is_camera {
                    beta
                } else {
                    [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao]
                };
                add_contrib(
                    &mut rad,
                    [
                        occ_beta[0] * sp.emission[0],
                        occ_beta[1] * sp.emission[1],
                        occ_beta[2] * sp.emission[2],
                    ],
                    clamp_vertex_k,
                    cfg.clamp,
                );
            }

            let u0 = rng.f32();
            if u0 < f_prob {
                // Smooth mirror reflection about `sp.ng` (delta).
                if !prev_is_camera {
                    beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
                }
                let l = reflect_about(v, sp.ng);
                let Some((nc, no, nd, nch)) = rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, 1.0, l, hit.chart)
                else {
                    stats.out_of_range += 1;
                    break;
                };
                cell = nc;
                o = no;
                d = nd;
                chart = nch;
                is_camera_ray = false;
                prev_is_camera = false;
                prev_is_delta = true;
                pending_ao = 1.0;
                accum_seg_dist = 0.0;
                clamp_vertex_k = clamp_vertex_k.saturating_add(1);
            } else {
                let u1 = (u0 - f_prob) / (1.0 - f_prob).max(1.0e-8);
                if u1 < g.transmission {
                    beta = [beta[0] * sp.brdf.base[0], beta[1] * sp.brdf.base[1], beta[2] * sp.brdf.base[2]];
                    if g.thin {
                        // Null-scattering straight transmission: preserve previous vertex's MIS and AO state.
                        let Some((nc, no, nd, nch)) =
                            rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, -1.0, hit.dir, hit.chart)
                        else {
                            stats.out_of_range += 1;
                            break;
                        };
                        cell = nc;
                        o = no;
                        d = nd;
                        chart = nch;
                        is_camera_ray = false;
                    } else {
                        // Solid glass Snell refraction (delta) + toggle medium.
                        if !prev_is_camera {
                            beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
                        }
                        let Some(l) = refract(v, sp.ng, eta) else {
                            break;
                        };
                        let Some((nc, no, nd, nch)) =
                            rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, -1.0, l, hit.chart)
                        else {
                            stats.out_of_range += 1;
                            break;
                        };
                        cell = nc;
                        o = no;
                        d = nd;
                        chart = nch;
                        medium_sigma = if hit.entering { g.sigma } else { None };
                        refracted_solid = true;
                        is_camera_ray = false;
                        prev_is_camera = false;
                        prev_is_delta = true;
                        pending_ao = 1.0;
                        accum_seg_dist = 0.0;
                        clamp_vertex_k = clamp_vertex_k.saturating_add(1);
                    }
                } else {
                    // Opaque Lambert remainder.
                    if !can_continue_non_glass {
                        break;
                    }
                    if !prev_is_camera {
                        beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
                    }
                    let (t_vec, b_vec) = onb(sp.ng);
                    let local_l = cosine_hemisphere(rng.f32(), rng.f32());
                    let l = normalize3(local_to_world(local_l, t_vec, b_vec, sp.ng));
                    let ndl = dot3(sp.ng, l);
                    if ndl <= 0.0 {
                        break;
                    }
                    beta = [beta[0] * sp.brdf.base[0], beta[1] * sp.brdf.base[1], beta[2] * sp.brdf.base[2]];
                    let n_imgs = p.light_images[hit.cell as usize].len();
                    prev_subset_prob = if n_imgs > REF_MAX_LIGHT_IMAGES_PER_VERTEX {
                        REF_MAX_LIGHT_IMAGES_PER_VERTEX as f32 / n_imgs as f32
                    } else {
                        1.0
                    };
                    prev_bsdf_pdf = (1.0 - f_prob) * (1.0 - g.transmission) * ndl * FRAC_1_PI;
                    prev_vertex_cell = hit.cell;
                    prev_vertex_x_off = [
                        hit.pos[0] + sp.ng[0] * REF_RAY_OFFSET,
                        hit.pos[1] + sp.ng[1] * REF_RAY_OFFSET,
                        hit.pos[2] + sp.ng[2] * REF_RAY_OFFSET,
                    ];
                    prev_vertex_dir = l;
                    prev_vertex_chart = hit.chart;
                    prev_is_camera = false;
                    prev_is_delta = false;
                    seen_non_delta = true;
                    refracted_solid = false;
                    pending_ao = if cfg.material_occlusion { sp.occlusion } else { 1.0 };
                    accum_seg_dist = 0.0;
                    bounces_done += 1;
                    clamp_vertex_k = clamp_vertex_k.saturating_add(1);
                    is_camera_ray = false;

                    if bounces_done >= cfg.rr_start {
                        let max_b = beta[0].max(beta[1]).max(beta[2]);
                        let p_surv = max_b.min(0.95);
                        if p_surv <= 0.0 || rng.f32() >= p_surv {
                            break;
                        }
                        let inv_p = 1.0 / p_surv;
                        beta = [beta[0] * inv_p, beta[1] * inv_p, beta[2] * inv_p];
                    }
                    let Some((nc, no, nd, nch)) = rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, 1.0, l, hit.chart)
                    else {
                        stats.out_of_range += 1;
                        break;
                    };
                    cell = nc;
                    o = no;
                    d = nd;
                    chart = nch;
                }
            }
            continue;
        }

        // Standard (opaque or translucent) surface vertex.
        if !prev_is_camera {
            beta = [beta[0] * pending_ao, beta[1] * pending_ao, beta[2] * pending_ao];
        }

        if sp.emission[0] > 0.0 || sp.emission[1] > 0.0 || sp.emission[2] > 0.0 {
            add_contrib(
                &mut rad,
                [beta[0] * sp.emission[0], beta[1] * sp.emission[1], beta[2] * sp.emission[2]],
                clamp_vertex_k,
                cfg.clamp,
            );
        }

        let can_continue = bounces_done < cfg.max_bounces;

        eval_nee_at_vertex(p, &hit, &sp, v, beta, can_continue, clamp_vertex_k, cfg, rng, stats, &mut rad);

        if !can_continue {
            break;
        }

        // Sample continuation direction (supporting two-sided translucency).
        let (l, weight, bsdf_pdf, side) = if sp.translucency > 0.0 {
            let u_tr = rng.f32();
            if u_tr < sp.translucency {
                let back_n = [-sp.ng[0], -sp.ng[1], -sp.ng[2]];
                let (t_vec, b_vec) = onb(back_n);
                let local_l = cosine_hemisphere(rng.f32(), rng.f32());
                let l = normalize3(local_to_world(local_l, t_vec, b_vec, back_n));
                let cos_back = dot3(back_n, l);
                if cos_back <= 0.0 {
                    break;
                }
                (l, sp.brdf.base, sp.translucency * cos_back * FRAC_1_PI, -1.0f32)
            } else {
                let u = [rng.f32(), rng.f32(), rng.f32()];
                let Some(s) = brdf::sample(&sp.brdf, sp.ns, v, u) else {
                    break;
                };
                if dot3(s.l, sp.ng) <= 0.0 {
                    break;
                }
                (s.l, s.weight, s.pdf * (1.0 - sp.translucency), 1.0f32)
            }
        } else {
            let u = [rng.f32(), rng.f32(), rng.f32()];
            let Some(mut s) = brdf::sample(&sp.brdf, sp.ns, v, u) else {
                break;
            };
            if dot3(s.l, sp.ng) <= 0.0 {
                break;
            }
            // A subsurface class reweights the diffuse part of the sampled direction (the sampling
            // density, and so the MIS weights, are unchanged).
            let ndl = dot3(sp.ns, s.l);
            if let Some(x) = subsurface_extra(&sp, v, ndl) {
                let k = ndl / s.pdf;
                s.weight = [s.weight[0] + x[0] * k, s.weight[1] + x[1] * k, s.weight[2] + x[2] * k];
            }
            (s.l, s.weight, s.pdf, 1.0f32)
        };

        beta = [beta[0] * weight[0], beta[1] * weight[1], beta[2] * weight[2]];

        let n_imgs = p.light_images[hit.cell as usize].len();
        prev_subset_prob = if n_imgs > REF_MAX_LIGHT_IMAGES_PER_VERTEX {
            REF_MAX_LIGHT_IMAGES_PER_VERTEX as f32 / n_imgs as f32
        } else {
            1.0
        };
        prev_bsdf_pdf = bsdf_pdf;
        prev_vertex_cell = hit.cell;
        prev_vertex_x_off = [
            hit.pos[0] + side * sp.ng[0] * REF_RAY_OFFSET,
            hit.pos[1] + side * sp.ng[1] * REF_RAY_OFFSET,
            hit.pos[2] + side * sp.ng[2] * REF_RAY_OFFSET,
        ];
        prev_vertex_dir = l;
        prev_vertex_chart = hit.chart;
        prev_is_camera = false;
        prev_is_delta = false;
        seen_non_delta = true;
        refracted_solid = false;
        pending_ao = if cfg.material_occlusion { sp.occlusion } else { 1.0 };
        accum_seg_dist = 0.0;
        bounces_done += 1;
        clamp_vertex_k = clamp_vertex_k.saturating_add(1);
        is_camera_ray = false;

        if bounces_done >= cfg.rr_start {
            let max_b = beta[0].max(beta[1]).max(beta[2]);
            let p_survive = max_b.min(0.95);
            if p_survive <= 0.0 || rng.f32() >= p_survive {
                break;
            }
            let inv_p = 1.0 / p_survive;
            beta = [beta[0] * inv_p, beta[1] * inv_p, beta[2] * inv_p];
        }

        let Some((ncell, no, nd, nchart)) = rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, side, l, hit.chart)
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

/// Evaluate sun NEE and scene-light-image NEE at a shading vertex.
#[allow(clippy::too_many_arguments)]
fn eval_nee_at_vertex(
    p: &Prepared<'_>,
    hit: &TraceHit,
    sp: &RefSurfacePoint,
    v: [f32; 3],
    beta: [f32; 3],
    can_continue: bool,
    clamp_vertex_k: u32,
    cfg: &RefConfig,
    rng: &mut Rng,
    stats: &mut RefStats,
    rad: &mut [f32; 3],
) {
    let scene = p.scene;

    // 1. Sun disc NEE (always runs even in BsdfOnly mode, since the sun is not an area RefLight).
    if let Some(sun) = scene.sky.sun {
        let s_local = hit.chart.inverse().dir3(sun.dir_root);
        let u1 = rng.f32();
        let u2 = rng.f32();
        let (l, pdf_sun) = sample_cone_f64(s_local, sun.angular_radius, u1, u2);
        if let Some((f_cos, pdf_b, side)) = eval_nee_bsdf(sp, v, l)
            && let Some((scell, so, sd, schart)) =
                rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, side, l, hit.chart)
            && let Some(tp) =
                trace_shadow_transmittance(p, scell, so, sd, schart, cfg.max_distance, ShadowTarget::Sky, cfg, stats)
        {
            let w_sun = if can_continue { power_heuristic(pdf_sun, pdf_b) } else { 1.0 };
            let scale = w_sun / pdf_sun;
            add_contrib(
                rad,
                [
                    beta[0] * tp[0] * f_cos[0] * sun.radiance[0] * scale,
                    beta[1] * tp[1] * f_cos[1] * sun.radiance[1] * scale,
                    beta[2] * tp[2] * f_cos[2] * sun.radiance[2] * scale,
                ],
                clamp_vertex_k,
                cfg.clamp,
            );
        }
    }

    // 2. Scene lights (Point, Spot, Rect, Disc, Sphere) across portal images.
    let cell_images = &p.light_images[hit.cell as usize];
    if cell_images.is_empty() {
        return;
    }

    let n = cell_images.len();
    let subset_prob =
        if n > REF_MAX_LIGHT_IMAGES_PER_VERTEX { REF_MAX_LIGHT_IMAGES_PER_VERTEX as f32 / n as f32 } else { 1.0 };
    let subset_scale = 1.0 / subset_prob;

    let mut eval_one = |img_idx: usize, rng: &mut Rng| {
        let img = cell_images[img_idx];
        let light = &scene.lights[img.light as usize];
        if cfg.light_sampling == LightSampling::BsdfOnly && visible_light_emission(light).is_some() {
            return;
        }
        let u1 = rng.f32();
        let u2 = rng.f32();
        let x_off_front = [
            hit.pos[0] + sp.ng[0] * REF_RAY_OFFSET,
            hit.pos[1] + sp.ng[1] * REF_RAY_OFFSET,
            hit.pos[2] + sp.ng[2] * REF_RAY_OFFSET,
        ];
        let mut sampled = match sample_light_image(light, &img.xf, x_off_front, u1, u2) {
            SampledLight::Sample(s) => s,
            SampledLight::Skip => return,
            SampledLight::InsideLight => {
                stats.inside_light += 1;
                return;
            }
        };
        let Some((mut f_cos, mut pdf_b, side)) = eval_nee_bsdf(sp, v, sampled.l) else {
            return;
        };
        if side < 0.0 {
            let x_off_back = [
                hit.pos[0] - sp.ng[0] * REF_RAY_OFFSET,
                hit.pos[1] - sp.ng[1] * REF_RAY_OFFSET,
                hit.pos[2] - sp.ng[2] * REF_RAY_OFFSET,
            ];
            sampled = match sample_light_image(light, &img.xf, x_off_back, u1, u2) {
                SampledLight::Sample(s) => s,
                SampledLight::Skip => return,
                SampledLight::InsideLight => {
                    stats.inside_light += 1;
                    return;
                }
            };
            let Some((fc, pb, s2)) = eval_nee_bsdf(sp, v, sampled.l) else {
                return;
            };
            if s2 >= 0.0 {
                return;
            }
            f_cos = fc;
            pdf_b = pb;
        }
        let Some((scell, so, sd, schart)) =
            rehome_offset_ray(scene, hit.cell, hit.pos, sp.ng, side, sampled.l, hit.chart)
        else {
            return;
        };
        let target = ShadowTarget::Point { cell: light_source_cell(light), pos: sampled.target_light_chart };
        let Some(tp) = trace_shadow_transmittance(p, scell, so, sd, schart, sampled.dist, target, cfg, stats) else {
            return;
        };

        let w = if sampled.is_visible_area && can_continue {
            match cfg.light_sampling {
                LightSampling::Mis => power_heuristic(sampled.pdf_omega * subset_prob, pdf_b),
                LightSampling::NeeOnly | LightSampling::BsdfOnly => 1.0,
            }
        } else {
            1.0
        };
        let scale = subset_scale * w;
        add_contrib(
            rad,
            [
                beta[0] * tp[0] * f_cos[0] * sampled.li_over_pdf[0] * scale,
                beta[1] * tp[1] * f_cos[1] * sampled.li_over_pdf[1] * scale,
                beta[2] * tp[2] * f_cos[2] * sampled.li_over_pdf[2] * scale,
            ],
            clamp_vertex_k,
            cfg.clamp,
        );
    };

    if n <= REF_MAX_LIGHT_IMAGES_PER_VERTEX {
        for i in 0..n {
            eval_one(i, rng);
        }
    } else {
        const K: usize = REF_MAX_LIGHT_IMAGES_PER_VERTEX;
        let mut chosen = [0usize; K];
        for (len, j) in ((n - K)..n).enumerate() {
            let t = (rng.next_u64() % (j as u64 + 1)) as usize;
            let pick = if chosen[..len].contains(&t) { j } else { t };
            chosen[len] = pick;
        }
        for &idx in &chosen {
            eval_one(idx, rng);
        }
    }
}

#[cfg(test)]
mod triplanar_tests {
    use super::*;
    use manifold_core::world::Plane;

    /// 8 x 8 maps: albedo rows alternate light and dark (the colour depends on v only).
    fn maps() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let albedo = (0..64).flat_map(|i| if (i / 8) % 2 == 0 { [230u8, 230, 230, 255] } else { [20u8, 20, 20, 255] });
        (albedo.collect(), [128u8, 128, 255, 255].repeat(64), [255u8, 200, 0, 255].repeat(64))
    }

    #[test]
    fn a_cliff_is_sampled_from_the_side() {
        let (albedo, normal, orm) = maps();
        let ov = RefCellOverride {
            albedo: &albedo,
            normal: &normal,
            orm: &orm,
            side: 8,
            scale: 1.0,
            emission: [0.0; 3],
            normal_y_down: true,
            upright: false,
        };
        let cell = Cell { floor: Plane::sloped(1.5, 3.0, 0.0), ..Cell::default() };
        let ng = normalize3([-3.0, 0.0, 1.0]);
        let at = |x: f32, y: f32| [x, y, cell.floor.at(x, y)];
        let light = |wuv: RefCellWorldUv, p: [f32; 3]| eval_cell_override(&ov, wuv, 7, &cell, Surf::Floor, 255, p, ng);
        let top = RefCellWorldUv { world_uv_scale: 1.0, ..RefCellWorldUv::default() };
        let tri = RefCellWorldUv { triplanar: true, ..top };

        // From above v is the plan y: the colour does not change up the slope.
        let (a, b) = (light(top, at(0.52, 0.3)), light(top, at(0.56, 0.3)));
        assert!((a.brdf.base[0] - b.brdf.base[0]).abs() < 1e-4, "{:?} {:?}", a.brdf.base, b.brdf.base);
        // Triplanar: v is the height, so 0.04 cells along x (0.12 up) crosses into the next row.
        // Heights 1.56 and 1.68 are rows 4 (light) and 5 (dark) of 8.
        let (a, b) = (light(tri, at(0.52, 0.3)), light(tri, at(0.56, 0.3)));
        assert!(a.brdf.base[0] > 0.6 && b.brdf.base[0] < 0.05, "{:?} {:?}", a.brdf.base, b.brdf.base);
        // ... and the plan y no longer matters.
        let c = light(tri, at(0.52, 0.8));
        assert!((a.brdf.base[0] - c.brdf.base[0]).abs() < 1e-4);
        // The shading normal stays the surface normal under a flat normal map.
        assert!(dot3(a.ns, ng) > 0.999, "{:?}", a.ns);

        // A level floor of a triplanar slot takes the ordinary path, bit for bit.
        let flat = Cell::default();
        let up = [0.0, 0.0, 1.0];
        let (p, q) = (
            eval_cell_override(&ov, top, 7, &flat, Surf::Floor, 255, [0.3, 0.7, 0.0], up),
            eval_cell_override(&ov, tri, 7, &flat, Surf::Floor, 255, [0.3, 0.7, 0.0], up),
        );
        assert_eq!((p.brdf.base, p.brdf.roughness, p.ns), (q.brdf.base, q.brdf.roughness, q.ns));
    }

    /// Stochastic tiling and macro hue (issue #130) reach a triplanar slot's side projections: the
    /// tiling grid is laid on the side projection's own coordinates (u along the texture axis, v =
    /// height), as on a riser facing the same way.
    #[test]
    fn tiling_and_hue_reach_the_side_projections() {
        let (albedo, normal, orm) = maps();
        let ov = RefCellOverride {
            albedo: &albedo,
            normal: &normal,
            orm: &orm,
            side: 8,
            scale: 1.0,
            emission: [0.0; 3],
            normal_y_down: true,
            upright: false,
        };
        let cell = Cell { floor: Plane::sloped(1.5, 3.0, 0.0), ..Cell::default() };
        let ng = normalize3([-3.0, 0.0, 1.0]);
        let at = |x: f32, y: f32| [x, y, cell.floor.at(x, y)];
        let mat = 7;
        let plain = RefCellWorldUv { world_uv_scale: 1.0, triplanar: true, ..RefCellWorldUv::default() };
        let tiled = RefCellWorldUv { anti_tiling: 1.0, ..plain };

        let mut moved = 0;
        for k in 0..8 {
            let p = at(0.2 + 0.08 * k as f32, 0.1 + 0.1 * k as f32);
            let a = eval_cell_override(&ov, tiled, mat, &cell, Surf::Floor, 255, p, ng);
            // By hand: a gradient-3 cliff facing -x is drawn from the side only, with u along
            // texture -y (as a riser facing west) and v the height.
            let tile_w = [-p[1], p[2]];
            let uv = [tile_w[0] - tile_w[0].floor(), tile_w[1] - tile_w[1].floor()];
            let (offsets, weights) = override_slot_tiles(tile_w, 1.0, 1.0, mat);
            let mut want = [0.0f32; 3];
            for (o, wt) in offsets.iter().zip(weights) {
                let s = sample_bilinear(&albedo, 8, [uv[0] + o[0], uv[1] + o[1]], Encoding::Linear);
                for c in 0..3 {
                    want[c] += s[c] * wt;
                }
            }
            let want = want.map(|c| srgb_to_linear(c.clamp(0.02, 0.98)));
            for c in 0..3 {
                assert!((a.brdf.base[c] - want[c]).abs() < 1e-5, "{k}: {:?} {want:?}", a.brdf.base);
            }
            let b = eval_cell_override(&ov, plain, mat, &cell, Surf::Floor, 255, p, ng);
            moved += usize::from((a.brdf.base[0] - b.brdf.base[0]).abs() > 1e-3);

            // Macro hue tints the cliff as it tints a level floor (red and blue move apart).
            let hue = RefCellWorldUv { macro_hue: 1.0, ..plain };
            let hued = eval_cell_override(&ov, hue, mat, &cell, Surf::Floor, 255, p, ng);
            let tint = override_macro_tint([p[0], p[1]], 1.0);
            if (tint[0] - 1.0).abs() > 0.02 {
                assert!((hued.brdf.base[0] - hued.brdf.base[2]).abs() > 1e-4, "{k}: {:?}", hued.brdf.base);
            }
        }
        assert!(moved > 0, "the tiling never changed the side projection");
    }
}
