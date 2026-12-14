//! Procedural mesh builders, tangent generation, and bounding boxes in the kit frame (Z-up, metres).

use super::gltf_writer::KitPrimitive;
use crate::math::{add3, cross3, dot3, normalize3, sub3};
use std::f32::consts::{PI, TAU};

/// Indexed triangle mesh builder in the kit frame (Z-up, metres, `+x` front).
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Axis-aligned box, 24 vertices, 12 triangles, outward normals; each face's UVs span
    /// `metres * uv_per_m` along the face (`+X`: u=+y, -v=+z; `-X`: u=-y, -v=+z; `+Y`: u=-x,
    /// -v=+z; `-Y`: u=+x, -v=+z; `+Z`: u=+x, -v=+y; `-Z`: u=+x, -v=-y).
    pub fn add_box(&mut self, min: [f32; 3], max: [f32; 3], uv_per_m: f32) {
        let dx = max[0] - min[0];
        let dy = max[1] - min[1];
        let dz = max[2] - min[2];
        // +X
        self.add_quad(
            [max[0], min[1], max[2]],
            [0.0, dy, 0.0],
            [0.0, 0.0, -dz],
            [0.0, 0.0],
            [dy * uv_per_m, dz * uv_per_m],
        );
        // -X
        self.add_quad(
            [min[0], max[1], max[2]],
            [0.0, -dy, 0.0],
            [0.0, 0.0, -dz],
            [0.0, 0.0],
            [dy * uv_per_m, dz * uv_per_m],
        );
        // +Y
        self.add_quad(
            [max[0], max[1], max[2]],
            [-dx, 0.0, 0.0],
            [0.0, 0.0, -dz],
            [0.0, 0.0],
            [dx * uv_per_m, dz * uv_per_m],
        );
        // -Y
        self.add_quad(
            [min[0], min[1], max[2]],
            [dx, 0.0, 0.0],
            [0.0, 0.0, -dz],
            [0.0, 0.0],
            [dx * uv_per_m, dz * uv_per_m],
        );
        // +Z
        self.add_quad(
            [min[0], max[1], max[2]],
            [dx, 0.0, 0.0],
            [0.0, -dy, 0.0],
            [0.0, 0.0],
            [dx * uv_per_m, dy * uv_per_m],
        );
        // -Z
        self.add_quad(
            [min[0], min[1], min[2]],
            [dx, 0.0, 0.0],
            [0.0, dy, 0.0],
            [0.0, 0.0],
            [dx * uv_per_m, dy * uv_per_m],
        );
    }

    /// UV sphere: `segments` around Z, `rings` from pole to pole (`rings >= 2`, `segments >= 3`),
    /// `u = longitude / 2pi` (seam duplicated), `v = colatitude / pi` (`v = 0` at the top pole);
    /// one pole vertex per segment (`u` at the segment centre).
    pub fn add_uv_sphere(&mut self, centre: [f32; 3], radius: f32, segments: u32, rings: u32) {
        let segs = segments.max(3);
        let rngs = rings.max(2);
        let stride = segs + 1;

        // Top pole vertices (one per segment, u at segment centre).
        let top_start = self.positions.len() as u32;
        for s in 0..segs {
            let u = (s as f32 + 0.5) / segs as f32;
            self.positions.push([centre[0], centre[1], centre[2] + radius]);
            self.normals.push([0.0, 0.0, 1.0]);
            self.uvs.push([u, 0.0]);
        }

        // Interior rings r = 1..rngs (excluding both poles).
        let ring_start = self.positions.len() as u32;
        for r in 1..rngs {
            let v = r as f32 / rngs as f32;
            let theta = v * PI;
            let (st, ct) = theta.sin_cos();
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let phi = u * TAU;
                let (sp, cp) = phi.sin_cos();
                let n = [st * cp, st * sp, ct];
                self.positions.push([centre[0] + radius * n[0], centre[1] + radius * n[1], centre[2] + radius * n[2]]);
                self.normals.push(n);
                self.uvs.push([u, v]);
            }
        }

        // Bottom pole vertices (one per segment, u at segment centre).
        let bot_start = self.positions.len() as u32;
        for s in 0..segs {
            let u = (s as f32 + 0.5) / segs as f32;
            self.positions.push([centre[0], centre[1], centre[2] - radius]);
            self.normals.push([0.0, 0.0, -1.0]);
            self.uvs.push([u, 1.0]);
        }

        // Top cap fan (top pole -> first interior ring).
        for s in 0..segs {
            let top = top_start + s;
            let b0 = ring_start + s;
            let b1 = b0 + 1;
            self.indices.extend_from_slice(&[top, b0, b1]);
        }

        // Interior bands.
        let interior_rings = rngs - 1;
        for r in 0..interior_rings.saturating_sub(1) {
            let row0 = ring_start + r * stride;
            let row1 = row0 + stride;
            for s in 0..segs {
                let p00 = row0 + s;
                let p10 = p00 + 1;
                let p01 = row1 + s;
                let p11 = p01 + 1;
                self.indices.extend_from_slice(&[p00, p01, p11, p00, p11, p10]);
            }
        }

        // Bottom cap fan (last interior ring -> bottom pole).
        let last_row = ring_start + (interior_rings - 1) * stride;
        for s in 0..segs {
            let t0 = last_row + s;
            let t1 = t0 + 1;
            let bot = bot_start + s;
            self.indices.extend_from_slice(&[t0, bot, t1]);
        }
    }

    /// Planar quad `p(s, t) = p00 + s * du + t * dv`, `s, t in [0, 1]`; `normal = normalize(cross(dv, du))`.
    pub fn add_quad(&mut self, p00: [f32; 3], du: [f32; 3], dv: [f32; 3], uv00: [f32; 2], uv11: [f32; 2]) {
        let normal = normalize3(cross3(dv, du));
        self.add_quad_with_normal(p00, du, dv, uv00, uv11, normal);
    }

    /// Planar quad with explicit unit `normal`, winding its two triangles counter-clockwise around
    /// `normal` (supports UV-mirrored quads where `cross(dv, du)` opposes `normal`).
    pub fn add_quad_with_normal(
        &mut self,
        p00: [f32; 3],
        du: [f32; 3],
        dv: [f32; 3],
        uv00: [f32; 2],
        uv11: [f32; 2],
        normal: [f32; 3],
    ) {
        let n = normalize3(normal);
        let base = self.positions.len() as u32;
        let v0 = p00;
        let v1 = add3(p00, du);
        let v2 = add3(p00, dv);
        let v3 = add3(v1, dv);
        self.positions.extend_from_slice(&[v0, v1, v2, v3]);
        self.normals.extend_from_slice(&[n, n, n, n]);
        self.uvs.extend_from_slice(&[uv00, [uv11[0], uv00[1]], [uv00[0], uv11[1]], uv11]);

        let face = cross3(dv, du);
        if dot3(face, n) >= 0.0 {
            self.indices.extend_from_slice(&[base, base + 2, base + 3, base, base + 3, base + 1]);
        } else {
            self.indices.extend_from_slice(&[base, base + 3, base + 2, base, base + 1, base + 3]);
        }
    }

    /// Closed surface of revolution about the Z axis through `centre`: `profile` = `(radius, z)`
    /// from bottom to top with first and last radius 0; vertex normals = normalised sum of the
    /// outward normals of the two profile segments meeting at a point; `u = angle / 2pi`, `v = 0`
    /// at the top pole.
    pub fn add_lathe(&mut self, centre: [f32; 3], profile: &[(f32, f32)], segments: u32) {
        if profile.len() < 3 {
            return;
        }
        let segs = segments.max(3);
        let stride = segs + 1;
        let m = profile.len();

        // Cumulative arc length from bottom (index 0) to top (index m - 1).
        let mut arc = vec![0.0f32; m];
        for k in 1..m {
            let dr = profile[k].0 - profile[k - 1].0;
            let dz = profile[k].1 - profile[k - 1].1;
            arc[k] = arc[k - 1] + (dr * dr + dz * dz).sqrt();
        }
        let total_arc = arc[m - 1].max(1.0e-6);

        // Outward unit normal of each profile segment in the (r, z) half-plane.
        let mut seg_n = Vec::with_capacity(m - 1);
        for k in 0..(m - 1) {
            let dr = profile[k + 1].0 - profile[k].0;
            let dz = profile[k + 1].1 - profile[k].1;
            let len = (dr * dr + dz * dz).sqrt();
            if len > 1.0e-8 {
                seg_n.push((dz / len, -dr / len));
            } else {
                seg_n.push((0.0, 0.0));
            }
        }

        // Per-point radial/vertical unit normal for interior rings 1..m-1.
        let mut pt_n = vec![(0.0f32, 0.0f32); m];
        pt_n[0] = (0.0, -1.0);
        pt_n[m - 1] = (0.0, 1.0);
        for k in 1..(m - 1) {
            let nr = seg_n[k - 1].0 + seg_n[k].0;
            let nz = seg_n[k - 1].1 + seg_n[k].1;
            let len = (nr * nr + nz * nz).sqrt();
            pt_n[k] = if len > 1.0e-8 { (nr / len, nz / len) } else { (1.0, 0.0) };
        }

        // Bottom pole vertices (one per segment, u at segment centre, v = 1).
        let bot_start = self.positions.len() as u32;
        for s in 0..segs {
            let u = (s as f32 + 0.5) / segs as f32;
            self.positions.push([centre[0], centre[1], centre[2] + profile[0].1]);
            self.normals.push([0.0, 0.0, -1.0]);
            self.uvs.push([u, 1.0]);
        }

        // Interior rings k = 1..(m - 1).
        let ring_start = self.positions.len() as u32;
        for k in 1..(m - 1) {
            let (rad, z) = profile[k];
            let (nr, nz) = pt_n[k];
            let v = (total_arc - arc[k]) / total_arc;
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let phi = u * TAU;
                let (sp, cp) = phi.sin_cos();
                self.positions.push([centre[0] + rad * cp, centre[1] + rad * sp, centre[2] + z]);
                self.normals.push(normalize3([nr * cp, nr * sp, nz]));
                self.uvs.push([u, v]);
            }
        }

        // Top pole vertices (one per segment, u at segment centre, v = 0).
        let top_start = self.positions.len() as u32;
        for s in 0..segs {
            let u = (s as f32 + 0.5) / segs as f32;
            self.positions.push([centre[0], centre[1], centre[2] + profile[m - 1].1]);
            self.normals.push([0.0, 0.0, 1.0]);
            self.uvs.push([u, 0.0]);
        }

        // Bottom cap fan (ring 1 -> bottom pole).
        for s in 0..segs {
            let r0 = ring_start + s;
            let r1 = r0 + 1;
            let bot = bot_start + s;
            self.indices.extend_from_slice(&[r0, bot, r1]);
        }

        // Interior bands: lower ring `k` -> upper ring `k + 1` (smaller `v` at `k + 1`).
        let interior = (m - 2) as u32;
        for k in 0..interior.saturating_sub(1) {
            let row_lo = ring_start + k * stride;
            let row_hi = row_lo + stride;
            for s in 0..segs {
                let p00 = row_hi + s;
                let p10 = p00 + 1;
                let p01 = row_lo + s;
                let p11 = p01 + 1;
                self.indices.extend_from_slice(&[p00, p01, p11, p00, p11, p10]);
            }
        }

        // Top cap fan (top pole -> last interior ring).
        let last_row = ring_start + (interior - 1) * stride;
        for s in 0..segs {
            let top = top_start + s;
            let r0 = last_row + s;
            let r1 = r0 + 1;
            self.indices.extend_from_slice(&[top, r0, r1]);
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Finish into a [`KitPrimitive`] with angle-weighted glTF tangents.
    pub fn finish(self, material: usize) -> KitPrimitive {
        let tangents = generate_tangents(&self.positions, &self.normals, &self.uvs, &self.indices);
        let mut p = KitPrimitive::new(material);
        p.positions = self.positions;
        p.normals = self.normals;
        p.tangents = Some(tangents);
        p.uvs = self.uvs;
        p.indices = self.indices;
        p
    }

    /// Finish into a [`KitPrimitive`] without a `TANGENT` attribute.
    pub fn finish_without_tangents(self, material: usize) -> KitPrimitive {
        let mut p = KitPrimitive::new(material);
        p.positions = self.positions;
        p.normals = self.normals;
        p.tangents = None;
        p.uvs = self.uvs;
        p.indices = self.indices;
        p
    }
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn orthogonal_fallback(n: [f32; 3]) -> [f32; 3] {
    let cx = cross3(n, [1.0, 0.0, 0.0]);
    let cy = cross3(n, [0.0, 1.0, 0.0]);
    if dot3(cx, cx) >= dot3(cy, cy) { normalize3(cx) } else { normalize3(cy) }
}

/// Angle-weighted per-vertex tangents in the glTF convention (`B = cross(N, T.xyz) * T.w` points to
/// `-v`, the image top).
pub fn generate_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let n = positions.len();
    let mut sum_t = vec![[0.0f32; 3]; n];
    let mut sum_b = vec![[0.0f32; 3]; n];

    for tri in indices.as_chunks::<3>().0 {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p = [positions[idx[0]], positions[idx[1]], positions[idx[2]]];
        let uv = [uvs[idx[0]], uvs[idx[1]], uvs[idx[2]]];

        let e1 = sub3(p[1], p[0]);
        let e2 = sub3(p[2], p[0]);
        let du1 = uv[1][0] - uv[0][0];
        let dv1 = uv[1][1] - uv[0][1];
        let du2 = uv[2][0] - uv[0][0];
        let dv2 = uv[2][1] - uv[0][1];
        let det = du1 * dv2 - dv1 * du2;
        if det.abs() < 1.0e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let dp_du = scale3(sub3(scale3(e1, dv2), scale3(e2, dv1)), inv_det);
        let dp_dv = scale3(sub3(scale3(e2, du1), scale3(e1, du2)), inv_det);

        for c in 0..3 {
            let vi = idx[c];
            let a = sub3(p[(c + 1) % 3], p[c]);
            let b = sub3(p[(c + 2) % 3], p[c]);
            let la = len3(a);
            let lb = len3(b);
            if la < 1.0e-12 || lb < 1.0e-12 {
                continue;
            }
            let cos_ang = (dot3(a, b) / (la * lb)).clamp(-1.0, 1.0);
            let angle = cos_ang.acos();
            if angle < 1.0e-12 {
                continue;
            }
            let vn = normalize3(normals[vi]);
            let proj_t = sub3(dp_du, scale3(vn, dot3(vn, dp_du)));
            let proj_b = sub3(dp_dv, scale3(vn, dot3(vn, dp_dv)));
            let lt = len3(proj_t);
            let lb2 = len3(proj_b);
            if lt > 1.0e-12 {
                sum_t[vi] = add3(sum_t[vi], scale3(proj_t, angle / lt));
            }
            if lb2 > 1.0e-12 {
                sum_b[vi] = add3(sum_b[vi], scale3(proj_b, angle / lb2));
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let vn = normalize3(normals[i]);
        let ortho = sub3(sum_t[i], scale3(vn, dot3(vn, sum_t[i])));
        let l = len3(ortho);
        let t = if l >= 1.0e-6 { scale3(ortho, 1.0 / l) } else { orthogonal_fallback(vn) };
        let neg_b = [-sum_b[i][0], -sum_b[i][1], -sum_b[i][2]];
        let w = if dot3(cross3(vn, t), neg_b) >= 0.0 { 1.0 } else { -1.0 };
        out.push([t[0], t[1], t[2], w]);
    }
    out
}

/// Axis-aligned bounding box of `prims` in the kit frame.
pub fn bounds(prims: &[KitPrimitive]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in prims {
        for &pos in &p.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(pos[k]);
                hi[k] = hi[k].max(pos[k]);
            }
        }
    }
    if !lo[0].is_finite() { ([0.0; 3], [0.0; 3]) } else { (lo, hi) }
}
