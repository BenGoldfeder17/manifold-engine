//! Fractal-displaced icosphere rock generator and detail-normal/albedo/ORM baker.

use super::bake::{BakedMaps, bake_texels, dilate};
use super::geom::{MeshBuilder, bounds, generate_tangents};
use super::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitPrimitive, KitScene, write_glb};
use super::manifest::{KitImportHints, KitMeshEntry, round_1e6};
use super::noise::{tangent_basis, value_noise3};
use super::spheres::{decimated_sphere, smooth_sphere};
use super::{KitGroup, KitOptions, KitProfile, KitSink, group_rng};
use crate::math::{add3, cross3, dot3, linear_to_srgb, normalize3, sub3};
use std::collections::BTreeMap;
use std::ops::Range;

/// Icosahedron edge central angle (radians): `atan(2)`.
const ICO_EDGE_ANGLE: f32 = 1.107_149;

/// Chart triangle side length in UV space: `1 / (4 * sqrt(3) / 2)`.
const CHART_SIDE_UV: f32 = 0.288_675_13;

/// Fixed 20 outward-oriented (counter-clockwise) icosahedron faces over the 12 vertices
/// `(0, +-1, +-phi)`, `(+-1, +-phi, 0)`, `(+-phi, 0, +-1)`.
const ICO_FACES: [[usize; 3]; 20] = [
    [3, 11, 7],
    [3, 7, 5],
    [3, 5, 9],
    [3, 9, 1],
    [3, 1, 11],
    [0, 10, 6],
    [0, 6, 4],
    [0, 4, 8],
    [0, 8, 2],
    [0, 2, 10],
    [7, 11, 10],
    [5, 7, 2],
    [9, 5, 8],
    [1, 9, 4],
    [11, 1, 6],
    [6, 10, 11],
    [4, 6, 1],
    [8, 4, 9],
    [2, 8, 5],
    [10, 2, 7],
];

fn ico_vertices() -> [[f32; 3]; 12] {
    let phi = 0.5 * (1.0 + 5.0_f32.sqrt());
    let raw: [[f32; 3]; 12] = [
        [0.0, -1.0, -phi],
        [0.0, -1.0, phi],
        [0.0, 1.0, -phi],
        [0.0, 1.0, phi],
        [-1.0, -phi, 0.0],
        [-1.0, phi, 0.0],
        [1.0, -phi, 0.0],
        [1.0, phi, 0.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
    ];
    let mut out = [[0.0; 3]; 12];
    for i in 0..12 {
        out[i] = normalize3(raw[i]);
    }
    out
}

/// Parameters defining a procedural scanned-like rock mesh and its baked textures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockParams {
    pub name: &'static str,
    pub subdivisions: u32,
    pub radius_m: f32,
    pub squash: [f32; 3],
    pub map_size: u32,
    pub amplitude: f32,
    pub gain: f32,
    pub f0: f32,
    pub seed: u32,
}

impl RockParams {
    /// Default `kit_rock_a` parameters: Full = 122 subdivisions / 2048 maps; Quick = 12 / 128.
    pub fn rock_a(profile: KitProfile, seed: u32) -> Self {
        let (subdivisions, map_size) = match profile {
            KitProfile::Full => (122, 2048),
            KitProfile::Quick => (12, 128),
        };
        Self {
            name: "kit_rock_a",
            subdivisions,
            radius_m: 0.75,
            squash: [1.4, 1.0, 0.7],
            map_size,
            amplitude: 0.16,
            gain: 0.5,
            f0: 1.6,
            seed,
        }
    }

    /// Large rock (`1,200,500` triangles in Full, above `MAX_MESH_TRIS` for split testing):
    /// Full = 245 subdivisions / 2048 maps; Quick = 24 / 128; radius 1.5, squash (1.5, 1.1, 0.75).
    pub fn rock_large(profile: KitProfile, seed: u32) -> Self {
        let (subdivisions, map_size) = match profile {
            KitProfile::Full => (245, 2048),
            KitProfile::Quick => (24, 128),
        };
        Self {
            name: "kit_rock_large",
            subdivisions,
            radius_m: 1.5,
            squash: [1.5, 1.1, 0.75],
            map_size,
            amplitude: 0.16,
            gain: 0.5,
            f0: 1.6,
            seed,
        }
    }

    /// Additional 300k-class rock variants `'b'`, `'c'`, `'d'`.
    pub fn rock_variant(profile: KitProfile, which: char, seed: u32) -> Self {
        let (subdivisions, map_size) = match profile {
            KitProfile::Full => (122, 2048),
            KitProfile::Quick => (12, 128),
        };
        let (name, radius_m, squash, amplitude) = match which {
            'b' | 'B' => ("kit_rock_b", 0.5_f32, [1.2_f32, 1.0, 0.8], 0.18_f32),
            'c' | 'C' => ("kit_rock_c", 0.9, [1.6, 0.9, 0.6], 0.14),
            'd' | 'D' => ("kit_rock_d", 1.1, [1.1, 1.1, 0.9], 0.20),
            _ => ("kit_rock_b", 0.5, [1.2, 1.0, 0.8], 0.18),
        };
        Self { name, subdivisions, radius_m, squash, map_size, amplitude, gain: 0.5, f0: 1.6, seed }
    }

    /// Exact triangle count: `20 * subdivisions^2`.
    pub fn triangle_count(&self) -> u64 {
        let n = u64::from(self.subdivisions);
        20 * n * n
    }

    /// Exact vertex count (per-face UV charts): `20 * (n + 1)(n + 2) / 2`.
    pub fn vertex_count(&self) -> u64 {
        let n = u64::from(self.subdivisions);
        20 * (n + 1) * (n + 2) / 2
    }

    pub fn mesh_octaves(&self) -> Range<u32> {
        let theta_e = ICO_EDGE_ANGLE / self.subdivisions.max(1) as f32;
        let min_lambda = 3.0 * theta_e;
        let mut end = 0u32;
        while end < 12 {
            let lambda = 1.0 / (self.f0 * (1u32 << end) as f32);
            if lambda >= min_lambda {
                end += 1;
            } else {
                break;
            }
        }
        0..end
    }

    pub fn detail_octaves(&self) -> Range<u32> {
        let mesh = self.mesh_octaves();
        let a_px = CHART_SIDE_UV * self.map_size.max(1) as f32;
        let theta_t = ICO_EDGE_ANGLE / a_px;
        let min_lambda = 3.0 * theta_t;
        let mut end = mesh.end;
        while end < 12 {
            let lambda = 1.0 / (self.f0 * (1u32 << end) as f32);
            if lambda >= min_lambda {
                end += 1;
            } else {
                break;
            }
        }
        mesh.end..end
    }
}

/// Built rock mesh (already shifted to the ground line) and its three baked textures.
#[derive(Clone, Debug)]
pub struct Rock {
    pub params: RockParams,
    pub prim: KitPrimitive,
    /// `[base_color_srgb, normal, orm]`.
    pub maps: BakedMaps,
    pub ground_offset_m: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn ellipsoid_radius(d: [f32; 3], squash: [f32; 3]) -> f32 {
    let x = d[0] / squash[0];
    let y = d[1] / squash[1];
    let z = d[2] / squash[2];
    1.0 / (x * x + y * y + z * z).sqrt().max(1.0e-12)
}

#[inline]
fn rock_displacement(p: &RockParams, d: [f32; 3], octaves: Range<u32>) -> f32 {
    let mut sum = 0.0f32;
    for k in octaves {
        let freq = p.f0 * (1u32 << k) as f32;
        let raw = 2.0 * value_noise3([d[0] * freq, d[1] * freq, d[2] * freq], p.seed.wrapping_add(k)) - 1.0;
        let ridge = if k < 3 { raw } else { 1.0 - 2.0 * raw.abs() };
        sum += p.gain.powi(k as i32) * ridge;
    }
    p.amplitude * sum
}

#[inline]
fn rock_surface_point(p: &RockParams, d: [f32; 3], octaves: Range<u32>) -> [f32; 3] {
    let r = p.radius_m * ellipsoid_radius(d, p.squash) * (1.0 + rock_displacement(p, d, octaves));
    [d[0] * r, d[1] * r, d[2] * r]
}

fn rock_surface_normal(p: &RockParams, d: [f32; 3], octaves: Range<u32>, eps: f32) -> [f32; 3] {
    let d = normalize3(d);
    let (t1, t2) = tangent_basis(d);
    let step = |t: [f32; 3], sign: f32| {
        normalize3([d[0] + sign * eps * t[0], d[1] + sign * eps * t[1], d[2] + sign * eps * t[2]])
    };
    let p1p = rock_surface_point(p, step(t1, 1.0), octaves.clone());
    let p1m = rock_surface_point(p, step(t1, -1.0), octaves.clone());
    let p2p = rock_surface_point(p, step(t2, 1.0), octaves.clone());
    let p2m = rock_surface_point(p, step(t2, -1.0), octaves);
    let mut n = normalize3(cross3(sub3(p1p, p1m), sub3(p2p, p2m)));
    if dot3(n, d) < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    n
}

/// Full-detail outward surface normal of the rock at unit direction `d` (rock-centre frame).
pub fn rock_detail_normal(p: &RockParams, d: [f32; 3]) -> [f32; 3] {
    let detail_end = p.detail_octaves().end;
    let a_px = CHART_SIDE_UV * p.map_size.max(1) as f32;
    let theta_t = ICO_EDGE_ANGLE / a_px;
    rock_surface_normal(p, d, 0..detail_end, 0.5 * theta_t)
}

fn edge_dir(verts: &[[f32; 3]; 12], a: usize, b: usize, step: u32, n: u32) -> [f32; 3] {
    let (lo, hi, k) = if a < b { (a, b, step) } else { (b, a, n - step) };
    let t = k as f32 / n as f32;
    let va = verts[lo];
    let vb = verts[hi];
    normalize3([
        va[0] + t * (vb[0] - va[0]),
        va[1] + t * (vb[1] - va[1]),
        va[2] + t * (vb[2] - va[2]),
    ])
}

fn chart_corners(face: usize, map_size: u32, gutter_px: f32) -> [[f32; 2]; 3] {
    let row = (face / 5) as f32;
    let slot = (face % 5) as f32;
    let a = CHART_SIDE_UV;
    let h = 0.25_f32;
    let u0 = slot * a * 0.5;
    let v_top = row * h;
    let v_bot = (row + 1.0) * h;

    let raw = if (face % 5).is_multiple_of(2) {
        // Even slot: pointing up (base at bottom edge, apex at top edge).
        [[u0, v_bot], [u0 + a, v_bot], [u0 + 0.5 * a, v_top]]
    } else {
        // Odd slot: pointing down (180-degree rotation of up so every chart keeps w = +1).
        [[u0 + a, v_top], [u0, v_top], [u0 + 0.5 * a, v_bot]]
    };

    let cx = (raw[0][0] + raw[1][0] + raw[2][0]) / 3.0;
    let cy = (raw[0][1] + raw[1][1] + raw[2][1]) / 3.0;
    let a_px = a * map_size as f32;
    let inradius = a_px / (2.0 * 3.0_f32.sqrt());
    let shrink = (1.0 - gutter_px / inradius).clamp(0.1, 1.0);
    [
        [cx + (raw[0][0] - cx) * shrink, cy + (raw[0][1] - cy) * shrink],
        [cx + (raw[1][0] - cx) * shrink, cy + (raw[1][1] - cy) * shrink],
        [cx + (raw[2][0] - cx) * shrink, cy + (raw[2][1] - cy) * shrink],
    ]
}

/// Build a closed, seam-identical displaced icosphere of subdivision `n` per icosahedron edge
/// (`20 * n^2` triangles) with outward finite-difference normals computed with step `eps`.
pub fn displaced_icosphere(n: u32, surface: impl Fn([f32; 3]) -> [f32; 3], eps: f32) -> MeshBuilder {
    let n = n.max(1);
    let verts = ico_vertices();
    let total_verts = (20 * (n + 1) * (n + 2) / 2) as usize;
    let total_tris = (20 * n * n) as usize;
    let mut mb = MeshBuilder {
        positions: Vec::with_capacity(total_verts),
        normals: Vec::with_capacity(total_verts),
        uvs: Vec::with_capacity(total_verts),
        indices: Vec::with_capacity(total_tris * 3),
    };

    let grid_offset = |i: u32, j: u32| -> u32 { j * (2 * n + 3 - j) / 2 + i };

    let normal_at = |d: [f32; 3]| -> [f32; 3] {
        let d = normalize3(d);
        let (t1, t2) = tangent_basis(d);
        let step = |t: [f32; 3], sign: f32| {
            normalize3([d[0] + sign * eps * t[0], d[1] + sign * eps * t[1], d[2] + sign * eps * t[2]])
        };
        let p1p = surface(step(t1, 1.0));
        let p1m = surface(step(t1, -1.0));
        let p2p = surface(step(t2, 1.0));
        let p2m = surface(step(t2, -1.0));
        let mut nor = normalize3(cross3(sub3(p1p, p1m), sub3(p2p, p2m)));
        if dot3(nor, d) < 0.0 {
            nor = [-nor[0], -nor[1], -nor[2]];
        }
        nor
    };

    for (face_idx, &[ia, ib, ic]) in ICO_FACES.iter().enumerate() {
        let base = mb.positions.len() as u32;
        let va = verts[ia];
        let vb = verts[ib];
        let vc = verts[ic];
        let [uva, uvb, uvc] = chart_corners(face_idx, 256, 0.0);

        for j in 0..=n {
            for i in 0..=(n - j) {
                let d = if i == 0 && j == 0 {
                    va
                } else if i == n && j == 0 {
                    vb
                } else if i == 0 && j == n {
                    vc
                } else if j == 0 {
                    edge_dir(&verts, ia, ib, i, n)
                } else if i == 0 {
                    edge_dir(&verts, ia, ic, j, n)
                } else if i + j == n {
                    edge_dir(&verts, ib, ic, j, n)
                } else {
                    let s = i as f32 / n as f32;
                    let t = j as f32 / n as f32;
                    normalize3(add3(
                        va,
                        add3(
                            [s * (vb[0] - va[0]), s * (vb[1] - va[1]), s * (vb[2] - va[2])],
                            [t * (vc[0] - va[0]), t * (vc[1] - va[1]), t * (vc[2] - va[2])],
                        ),
                    ))
                };
                mb.positions.push(surface(d));
                mb.normals.push(normal_at(d));
                let s = i as f32 / n as f32;
                let t = j as f32 / n as f32;
                mb.uvs.push([
                    uva[0] + s * (uvb[0] - uva[0]) + t * (uvc[0] - uva[0]),
                    uva[1] + s * (uvb[1] - uva[1]) + t * (uvc[1] - uva[1]),
                ]);
            }
        }

        for j in 0..n {
            for i in 0..(n - j) {
                let a = base + grid_offset(i, j);
                let b = base + grid_offset(i + 1, j);
                let c = base + grid_offset(i, j + 1);
                mb.indices.extend_from_slice(&[a, b, c]);
                if i + j + 1 < n {
                    let d_idx = base + grid_offset(i + 1, j + 1);
                    mb.indices.extend_from_slice(&[b, d_idx, c]);
                }
            }
        }
    }
    mb
}

/// Build the displaced rock geometry, bake its base colour / normal / ORM maps, and shift to the
/// ground line.
pub fn build_rock(p: &RockParams) -> Result<Rock, String> {
    if p.subdivisions == 0 {
        return Err("RockParams::subdivisions must be >= 1".to_string());
    }
    let n = p.subdivisions;
    let verts = ico_vertices();
    let mesh_octs = p.mesh_octaves();
    let detail_octs = p.detail_octaves();
    let theta_e = ICO_EDGE_ANGLE / n as f32;
    let gutter_px = if p.map_size >= 512 { 4.0 } else { 2.0 };
    let dilate_passes = if p.map_size >= 512 { 4 } else { 2 };

    let total_verts = p.vertex_count() as usize;
    let total_tris = p.triangle_count() as usize;
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);
    let mut uvs = Vec::with_capacity(total_verts);
    let mut indices = Vec::with_capacity(total_tris * 3);

    let grid_offset = |i: u32, j: u32| -> u32 {
        // Row j has (n + 1 - j) points for i in 0..=(n - j).
        let prev_rows = j * (2 * n + 3 - j) / 2;
        prev_rows + i
    };

    for (face_idx, &[ia, ib, ic]) in ICO_FACES.iter().enumerate() {
        let base = positions.len() as u32;
        let va = verts[ia];
        let vb = verts[ib];
        let vc = verts[ic];
        let [uva, uvb, uvc] = chart_corners(face_idx, p.map_size, gutter_px);

        for j in 0..=n {
            for i in 0..=(n - j) {
                let d = if i == 0 && j == 0 {
                    va
                } else if i == n && j == 0 {
                    vb
                } else if i == 0 && j == n {
                    vc
                } else if j == 0 {
                    edge_dir(&verts, ia, ib, i, n)
                } else if i == 0 {
                    edge_dir(&verts, ia, ic, j, n)
                } else if i + j == n {
                    edge_dir(&verts, ib, ic, j, n)
                } else {
                    let s = i as f32 / n as f32;
                    let t = j as f32 / n as f32;
                    normalize3(add3(
                        va,
                        add3(
                            [s * (vb[0] - va[0]), s * (vb[1] - va[1]), s * (vb[2] - va[2])],
                            [t * (vc[0] - va[0]), t * (vc[1] - va[1]), t * (vc[2] - va[2])],
                        ),
                    ))
                };
                let pos = rock_surface_point(p, d, mesh_octs.clone());
                let nor = rock_surface_normal(p, d, mesh_octs.clone(), 0.25 * theta_e);
                let s = i as f32 / n as f32;
                let t = j as f32 / n as f32;
                let uv = [
                    uva[0] + s * (uvb[0] - uva[0]) + t * (uvc[0] - uva[0]),
                    uva[1] + s * (uvb[1] - uva[1]) + t * (uvc[1] - uva[1]),
                ];
                positions.push(pos);
                normals.push(nor);
                uvs.push(uv);
            }
        }

        for j in 0..n {
            for i in 0..(n - j) {
                let v00 = base + grid_offset(i, j);
                let v10 = base + grid_offset(i + 1, j);
                let v01 = base + grid_offset(i, j + 1);
                indices.extend_from_slice(&[v00, v10, v01]);
                if i + j + 1 < n {
                    let v11 = base + grid_offset(i + 1, j + 1);
                    indices.extend_from_slice(&[v10, v11, v01]);
                }
            }
        }
    }

    let tangents = generate_tangents(&positions, &normals, &uvs, &indices);
    let mut prim = KitPrimitive::new(0);
    prim.positions = positions;
    prim.normals = normals;
    prim.tangents = Some(tangents);
    prim.uvs = uvs;
    prim.indices = indices;

    // Precompute cavity normalisation denominator over detail octaves.
    let mut detail_amp_sum = 0.0f32;
    for k in detail_octs.clone() {
        detail_amp_sum += p.gain.powi(k as i32);
    }
    let cavity_denom = (p.amplitude * detail_amp_sum).max(1.0e-6);

    let mut maps = bake_texels(&prim, p.map_size, p.map_size, 3, |sample, out| {
        let d = normalize3(sample.pos);
        let nf = rock_detail_normal(p, d);

        // Normal map (OpenGL green up).
        let ts = normalize3([dot3(nf, sample.t), dot3(nf, sample.b), dot3(nf, sample.n)]);
        out[1] = [
            ((ts[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];

        // Cavity AO from detail octaves.
        let h_det = rock_displacement(p, d, detail_octs.clone());
        let c = (h_det / cavity_denom).clamp(-1.0, 1.0);
        let ao = (0.6 + 0.4 * smoothstep(-0.6, 0.6, c)).clamp(0.0, 1.0);

        // Linear albedo: granite base + fine speckle + upward-facing lichen patches.
        let tone_n = value_noise3([d[0] * 3.0, d[1] * 3.0, d[2] * 3.0], p.seed ^ 0xA1);
        let mut alb = [
            0.42 + (0.22 - 0.42) * tone_n,
            0.40 + (0.21 - 0.40) * tone_n,
            0.37 + (0.20 - 0.37) * tone_n,
        ];
        let speck = 1.0 + 0.06 * (2.0 * value_noise3([d[0] * 400.0, d[1] * 400.0, d[2] * 400.0], p.seed ^ 0xA2) - 1.0);
        for ch in &mut alb {
            *ch *= speck;
        }
        let lichen_n = value_noise3([d[0] * 5.0, d[1] * 5.0, d[2] * 5.0], p.seed ^ 0xA3);
        let mut has_lichen = false;
        if lichen_n > 0.68 && nf[2] > 0.3 {
            has_lichen = true;
            let w = smoothstep(0.68, 0.78, lichen_n);
            let lich = [0.32, 0.36, 0.18];
            for k in 0..3 {
                alb[k] = alb[k] + (lich[k] - alb[k]) * w;
            }
        }
        // Cavity occlusion goes into ORM.r only (the renderer applies it once), not the albedo.
        out[0] = [
            (linear_to_srgb(alb[0]) * 255.0).round() as u8,
            (linear_to_srgb(alb[1]) * 255.0).round() as u8,
            (linear_to_srgb(alb[2]) * 255.0).round() as u8,
            255,
        ];

        // ORM: R = AO, G = roughness, B = 0.
        let mut rough = 0.72 + 0.2 * value_noise3([d[0] * 8.0, d[1] * 8.0, d[2] * 8.0], p.seed ^ 0xA4);
        if has_lichen {
            rough += 0.06;
        }
        out[2] = [
            (ao * 255.0).round() as u8,
            (rough.clamp(0.0, 1.0) * 255.0).round() as u8,
            0,
            255,
        ];
    })?;

    dilate(&mut maps, dilate_passes, &[[128, 128, 128, 255], [128, 128, 255, 255], [255, 200, 0, 255]]);

    // Shift to the ground line so the bottom fifth sits below z = 0.
    let (bmin, bmax) = bounds(std::slice::from_ref(&prim));
    let ground_offset_m = -bmin[2] - 0.2 * (bmax[2] - bmin[2]);
    for pos in &mut prim.positions {
        pos[2] += ground_offset_m;
    }

    Ok(Rock { params: *p, prim, maps, ground_offset_m })
}

/// Package a built [`Rock`] into a [`KitScene`] ready for `write_glb`.
pub fn rock_scene(rock: &Rock) -> KitScene {
    let mut mat = KitMaterial::new(&format!("{}_mat", rock.params.name));
    mat.base_color_factor = [1.0, 1.0, 1.0, 1.0];
    mat.metallic_factor = 1.0;
    mat.roughness_factor = 1.0;
    mat.base_color_texture = Some(0);
    mat.normal_texture = Some(1);
    mat.normal_scale = 1.0;
    mat.orm_texture = Some(2);
    mat.occlusion_strength = 1.0;

    let sz = rock.params.map_size;
    let images = vec![
        KitImage {
            name: format!("{}_albedo", rock.params.name),
            width: sz,
            height: sz,
            rgba: rock.maps.maps[0].clone(),
        },
        KitImage {
            name: format!("{}_normal", rock.params.name),
            width: sz,
            height: sz,
            rgba: rock.maps.maps[1].clone(),
        },
        KitImage { name: format!("{}_orm", rock.params.name), width: sz, height: sz, rgba: rock.maps.maps[2].clone() },
    ];

    let mut scene = KitScene::new(rock.params.name);
    let mut root = KitNode::new(rock.params.name);
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: rock.params.name.to_string(), primitives: vec![rock.prim.clone()] });
    scene.materials.push(mat);
    scene.images = images;
    scene
}

/// Write a built [`Rock`] into `sink` and return its [`KitMeshEntry`].
pub(crate) fn emit_rock(
    rock: &Rock,
    group: KitGroup,
    tags: &[&str],
    notes: &str,
    sink: &mut dyn KitSink,
) -> Result<KitMeshEntry, String> {
    let scene = rock_scene(rock);
    let file = format!("meshes/{}.glb", rock.params.name);
    let glb = write_glb(&scene)?;
    sink.put(&file, &glb)?;

    let (bmin, bmax) = bounds(std::slice::from_ref(&rock.prim));
    let a_px = CHART_SIDE_UV * rock.params.map_size as f32;
    let theta_t = ICO_EDGE_ANGLE / a_px;
    let texel_mm = theta_t * rock.params.radius_m * 1000.0;

    let mut facts = BTreeMap::new();
    facts.insert("detail_octaves".to_string(), rock.params.detail_octaves().len() as f64);
    facts.insert("ground_offset_m".to_string(), round_1e6(rock.ground_offset_m));
    facts.insert("mesh_octaves".to_string(), rock.params.mesh_octaves().len() as f64);
    facts.insert("radius_m".to_string(), f64::from(rock.params.radius_m));
    facts.insert("subdivisions".to_string(), f64::from(rock.params.subdivisions));
    facts.insert("texel_mm".to_string(), round_1e6(texel_mm));

    Ok(KitMeshEntry {
        name: rock.params.name.to_string(),
        group: group.name().to_string(),
        file,
        triangles: scene.triangle_count(),
        vertices: scene.vertex_count(),
        primitives: 1,
        materials: 1,
        bounds_min_m: [round_1e6(bmin[0]), round_1e6(bmin[1]), round_1e6(bmin[2])],
        bounds_max_m: [round_1e6(bmax[0]), round_1e6(bmax[1]), round_1e6(bmax[2])],
        origin: "ground line".to_string(),
        import: KitImportHints { real_scale: true, keep_origin: true, texture_size: rock.params.map_size },
        maps: vec!["base_color".to_string(), "normal".to_string(), "orm".to_string()],
        tangents: true,
        tags: tags.iter().map(|s| (*s).to_string()).collect(),
        facts,
        clips: Vec::new(),
        notes: notes.to_string(),
    })
}

fn emit_sphere_scene(
    scene: &KitScene,
    tags: &[&str],
    facts: BTreeMap<String, f64>,
    notes: &str,
    sink: &mut dyn KitSink,
) -> Result<KitMeshEntry, String> {
    let file = format!("meshes/{}.glb", scene.name);
    let glb = write_glb(scene)?;
    sink.put(&file, &glb)?;

    let prims: Vec<_> = scene.meshes.iter().flat_map(|m| m.primitives.iter()).cloned().collect();
    let (bmin, bmax) = bounds(&prims);
    let largest_side = scene.images.iter().map(|i| i.width.max(i.height)).max().unwrap_or(256);
    let maps = if scene.materials.iter().any(|m| m.normal_texture.is_some()) {
        vec!["normal".to_string()]
    } else {
        Vec::new()
    };
    let tangents = prims.iter().all(|p| p.tangents.is_some());

    Ok(KitMeshEntry {
        name: scene.name.clone(),
        group: KitGroup::Rock.name().to_string(),
        file,
        triangles: scene.triangle_count(),
        vertices: scene.vertex_count(),
        primitives: prims.len() as u32,
        materials: scene.materials.len() as u32,
        bounds_min_m: [round_1e6(bmin[0]), round_1e6(bmin[1]), round_1e6(bmin[2])],
        bounds_max_m: [round_1e6(bmax[0]), round_1e6(bmax[1]), round_1e6(bmax[2])],
        origin: "base".to_string(),
        import: KitImportHints { real_scale: true, keep_origin: true, texture_size: largest_side },
        maps,
        tangents,
        tags: tags.iter().map(|s| (*s).to_string()).collect(),
        facts,
        clips: Vec::new(),
        notes: notes.to_string(),
    })
}

/// Generate the `rock` group (`kit_rock_a` plus the three tangent-test spheres).
pub fn generate_rock(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitMeshEntry>, String> {
    let mut rng = group_rng(opts.seed, KitGroup::Rock);
    let rock_seed = rng.next_u32();
    let mut entries = Vec::with_capacity(4);

    let params = RockParams::rock_a(opts.profile, rock_seed);
    let rock = build_rock(&params)?;
    entries.push(emit_rock(
        &rock,
        KitGroup::Rock,
        &["scan_like"],
        "Fractal-displaced icosphere with per-face UV charts and baked full-detail PBR maps.",
        sink,
    )?);

    let mut sp_facts = BTreeMap::new();
    sp_facts.insert("rings".to_string(), f64::from(super::spheres::DECIMATED_RINGS));
    sp_facts.insert("segments".to_string(), f64::from(super::spheres::DECIMATED_SEGMENTS));

    let (dec_t, _) = decimated_sphere(opts.profile, true)?;
    entries.push(emit_sphere_scene(
        &dec_t,
        &["tangent_test"],
        sp_facts.clone(),
        "flat-shaded on purpose: the map carries the curvature",
        sink,
    )?);

    let (dec_nt, _) = decimated_sphere(opts.profile, false)?;
    entries.push(emit_sphere_scene(
        &dec_nt,
        &["tangent_test"],
        sp_facts,
        "maps baked in the kit's tangent frame; a loader generating tangents must agree with it (MikkTSpace on (u, 1 - v) does on this mesh)",
        sink,
    )?);

    let smooth = smooth_sphere();
    entries.push(emit_sphere_scene(
        &smooth,
        &["tangent_test", "reference"],
        BTreeMap::new(),
        "128x64 smooth UV sphere reference for comparing against kit_decimated_sphere.",
        sink,
    )?);

    Ok(entries)
}
