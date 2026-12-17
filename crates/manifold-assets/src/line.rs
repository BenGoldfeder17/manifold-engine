//! Lines: wires, strings, stitching and cables that stay at least one traced pixel wide at any
//! distance and fade by coverage instead of breaking into dots (issue #158).
//!
//! A line is a polyline with a true radius. [`LineBuilder`] turns each of its segments into a thin
//! four-sided prism, open at both ends, that encloses the segment's capsule at the widest radius
//! the line is ever drawn with ([`LineBuilder::set_max_width`]). The prism's triangles carry
//! [`TRI_FLAG_LINE`] (and [`crate::TRI_FLAG_DOUBLE_SIDED`]) and the two radii in their texture
//! coordinates (`uv01[0]` the true radius, `uv01[1]` the prism's circumradius); every vertex lies
//! the circumradius from its ring's centre along its normal, so the segment can be read back from
//! any one triangle ([`line_segment`]), also after skinning or a node animation moved it.
//!
//! A ray that reaches a prism face tests the capsule instead of the face:
//! - shadow, reflection, bounce and probe rays, and the CPU tracers, at the true radius, so a line
//!   casts its true shadow and is seen in mirrors at its true size;
//! - camera rays (the G-buffer) at the true radius widened to half a traced pixel at the hit's
//!   distance (at most what the prism holds), so a line is at least one traced pixel wide and every
//!   pixel along it is hit, in every frame: it never breaks into dots. Physical shading then blends
//!   the line's light with the light the probes hold behind it by the line's coverage of the pixel
//!   (`true radius / drawn radius`, [`line_drawn_radius`]), so a sub-pixel line is a continuous,
//!   steady line one pixel wide and as faint as its real coverage. Stylised shading draws it at
//!   full contrast.
//!
//! A hashed (stochastic) coverage test was tried first and dropped: the temporal upscaler's
//! neighbourhood clamp and its anti-flicker weighting of bright samples keep a pixel that a line
//! covers in only some frames from ever averaging up, so the line stayed dotted.
//!
//! The hit point is on the capsule and its normal points away from the segment, so a line is
//! shaded as a round cable. Limits: a line carries no texture and no per-vertex colour; it is not
//! extracted as an area light even when it glows (it shows its own emission only); the light
//! behind a sub-pixel line is the probes' blurred estimate, not the exact surface; beyond the
//! distance at which half a pixel is wider than its prism it is sub-pixel again; the glTF exporter
//! writes it as an ordinary tube of its true radius.

use crate::bvh::{GpuMeshTri, NO_MESH_TEX, TRI_FLAG_HASHED_ALPHA};
use crate::gltf_mesh::{MeshPart, MeshVertex, PartBuilder, PartSurface, StaticTri};
use crate::math::{oct_decode_snorm16, pack_rgba_f32, pack_rough_emit, unpack_rgba8, unpack_rough_emit};

/// `GpuMeshTri::material` bit 29 on the triangles of a line's proxy prisms (the bit reserved as
/// [`TRI_FLAG_HASHED_ALPHA`]: a line's coverage of a pixel is resolved by the renderer, not by its
/// geometry).
pub const TRI_FLAG_LINE: u32 = TRI_FLAG_HASHED_ALPHA;

/// The widest a line is drawn by default, in cells (10 cm): at the default `quality` preset in a
/// 1080p window (720 traced rows, 60-degree view) half a pixel reaches this at about 31 cells
/// (62 m).
pub const LINE_DEFAULT_MAX_WIDTH: f32 = 0.05;

/// The widest capsule radius that fits inside a proxy prism of circumradius `R` is
/// `LINE_PROXY_FIT * R` (the four-sided prism's apothem is `cos 45 deg = 0.7071` of `R`, less a
/// margin). `LINE_PROXY_FIT` in `march.wgsl`.
pub const LINE_PROXY_FIT: f32 = 0.7;

const PROXY_SIDES: usize = 4;

/// Builds one [`MeshPart`] of lines (see the module documentation). A line part holds lines only:
/// build other shapes with a [`PartBuilder`] of their own.
#[derive(Clone, Debug)]
pub struct LineBuilder {
    node_idx: usize,
    vertices: Vec<MeshVertex>,
    tris: Vec<StaticTri>,
    max_width: f32,
    metallic: f32,
}

impl LineBuilder {
    pub fn new(node_idx: usize) -> Self {
        Self { node_idx, vertices: Vec::new(), tris: Vec::new(), max_width: LINE_DEFAULT_MAX_WIDTH, metallic: 0.0 }
    }

    /// The widest the lines added from now on are ever drawn, in the part's units (cells for a
    /// mesh used at scale 1; default [`LINE_DEFAULT_MAX_WIDTH`]): the size of the proxy prism
    /// around each segment. Larger keeps a line a pixel wide further away and costs a little
    /// more (more rays reach a proxy). A value that is not a positive number restores the default.
    pub fn set_max_width(&mut self, width: f32) {
        self.max_width = if width.is_finite() && width > 0.0 { width } else { LINE_DEFAULT_MAX_WIDTH };
    }

    /// Metallic factor of the lines added from now on.
    pub fn set_metallic(&mut self, metallic: f32) {
        self.metallic = if metallic.is_finite() { metallic.clamp(0.0, 1.0) } else { 0.0 };
    }

    /// Number of triangles added so far.
    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    /// A line of true `radius` along the polyline `points` (joints and ends are round), in the
    /// sRGB-encoded `color` with roughness `rough` and emission `emit` (as [`PartBuilder`]'s).
    /// Points with a non-finite coordinate and points closer than `1e-6` to the one before are
    /// skipped; fewer than two points left, or a radius that is not a positive number, adds
    /// nothing. Returns the number of triangles added: 8 per segment.
    pub fn add_line(&mut self, points: &[[f32; 3]], radius: f32, color: [f32; 4], rough: f32, emit: f32) -> usize {
        if !(radius.is_finite() && radius > 0.0) {
            return 0;
        }
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(points.len());
        for p in points {
            if !p.iter().all(|c| c.is_finite()) {
                continue;
            }
            if let Some(last) = pts.last() {
                let d = sub3(*p, *last);
                if dot3(d, d) < 1.0e-12 {
                    continue;
                }
            }
            pts.push(*p);
        }
        if pts.len() < 2 {
            return 0;
        }
        let rc = radius.max(0.5 * self.max_width) / LINE_PROXY_FIT;
        let uv = [radius, rc];
        let rgba = pack_rgba_f32(color);
        let rough_emit = pack_rough_emit(rough, emit);
        let before = self.tris.len();
        for w in pts.windows(2) {
            let d = normalize3(sub3(w[1], w[0]));
            let (a, b) = perpendicular_frame(d);
            // The rings stand `rc` beyond the segment's ends, so the prism holds the end caps.
            let c0 = [w[0][0] - d[0] * rc, w[0][1] - d[1] * rc, w[0][2] - d[2] * rc];
            let c1 = [w[1][0] + d[0] * rc, w[1][1] + d[1] * rc, w[1][2] + d[2] * rc];
            let radial: Vec<[f32; 3]> = (0..PROXY_SIDES)
                .map(|j| {
                    let ang = (j as f32 + 0.5) / PROXY_SIDES as f32 * std::f32::consts::TAU;
                    let (s, c) = ang.sin_cos();
                    normalize3([a[0] * c + b[0] * s, a[1] * c + b[1] * s, a[2] * c + b[2] * s])
                })
                .collect();
            let at = |c: [f32; 3], n: [f32; 3]| [c[0] + n[0] * rc, c[1] + n[1] * rc, c[2] + n[2] * rc];
            for j in 0..PROXY_SIDES {
                let k = (j + 1) % PROXY_SIDES;
                let (nj, nk) = (radial[j], radial[k]);
                let quad = [(at(c0, nj), nj), (at(c0, nk), nk), (at(c1, nk), nk), (at(c1, nj), nj)];
                for tri in [[0usize, 1, 2], [0, 2, 3]] {
                    let base = self.vertices.len() as u32;
                    for &q in &tri {
                        self.vertices.push(MeshVertex { pos: quad[q].0, normal: quad[q].1, uv, color });
                    }
                    self.tris.push(StaticTri {
                        indices: [base, base + 1, base + 2],
                        tex_layer: NO_MESH_TEX,
                        rgba,
                        rough_emit,
                        metallic: self.metallic,
                        alpha_cutoff: 0.0,
                    });
                }
            }
        }
        self.tris.len() - before
    }

    /// The part: [`PartSurface::line`] and [`PartSurface::double_sided`] set.
    pub fn finish(self) -> MeshPart {
        MeshPart {
            node_idx: self.node_idx,
            vertices: self.vertices,
            tris: self.tris,
            surface: PartSurface { line: true, double_sided: true, ..PartSurface::default() },
        }
    }
}

/// One segment of a line, read back from a triangle of its proxy prism.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSegment {
    /// The segment's ends (the triangle's space).
    pub a: [f32; 3],
    pub b: [f32; 3],
    /// The line's true radius.
    pub radius: f32,
    /// The widest radius the proxy prism holds ([`LINE_PROXY_FIT`] times its circumradius).
    pub max_radius: f32,
}

/// The segment a line triangle (with [`TRI_FLAG_LINE`]) belongs to; `None` for any other
/// triangle. CPU twin of `line_tri_segment` in `march.wgsl`.
pub fn line_segment(tri: &GpuMeshTri) -> Option<LineSegment> {
    if tri.material & TRI_FLAG_LINE == 0 {
        return None;
    }
    let p = [tri.v0, add3(tri.v0, tri.e1), add3(tri.v0, tri.e2)];
    let n = tri.normals.map(oct_decode_snorm16);
    segment_from_corners(p, n, tri.uv01[0], tri.uv01[1])
}

fn segment_from_corners(p: [[f32; 3]; 3], n: [[f32; 3]; 3], radius: f32, rc: f32) -> Option<LineSegment> {
    if !(radius.is_finite() && radius > 0.0 && rc.is_finite() && rc > 0.0) {
        return None;
    }
    let c = [0, 1, 2].map(|k| [p[k][0] - n[k][0] * rc, p[k][1] - n[k][1] * rc, p[k][2] - n[k][2] * rc]);
    let dist2 = |i: usize, j: usize| {
        let d = sub3(c[j], c[i]);
        dot3(d, d)
    };
    let (d01, d02, d12) = (dist2(0, 1), dist2(0, 2), dist2(1, 2));
    let (a, b) = if d02 >= d01 && d02 >= d12 {
        (c[0], c[2])
    } else if d12 >= d01 && d12 >= d02 {
        (c[1], c[2])
    } else {
        (c[0], c[1])
    };
    let len = dot3(sub3(b, a), sub3(b, a)).sqrt();
    // The rings are `2 rc` further apart than the segment is long (NaN fails too).
    if len.partial_cmp(&(2.0 * rc)) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let u = normalize3(sub3(b, a));
    Some(LineSegment {
        a: [a[0] + u[0] * rc, a[1] + u[1] * rc, a[2] + u[2] * rc],
        b: [b[0] - u[0] * rc, b[1] - u[1] * rc, b[2] - u[2] * rc],
        radius,
        max_radius: LINE_PROXY_FIT * rc,
    })
}

/// Where the ray `o + t d` enters the capsule of `radius` around `seg`, as `t` (in units of `d`),
/// with the outward normal there; `None` when it misses, enters at or before `t_min`, or at or
/// after `t_max`. `t_face` is a `t` near the capsule (where the ray met the proxy prism): the
/// capsule is solved from there, which keeps the result exact for a radius far smaller than the
/// distance to `o`. CPU twin of `line_hit_t` / `line_normal` in `march.wgsl`.
pub fn ray_line_hit(
    seg: &LineSegment,
    radius: f32,
    o: [f32; 3],
    d: [f32; 3],
    t_face: f32,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, [f32; 3])> {
    let dl = dot3(d, d).sqrt();
    if !(dl > 0.0 && radius > 0.0) {
        return None;
    }
    let rd = [d[0] / dl, d[1] / dl, d[2] / dl];
    let start = [o[0] + d[0] * t_face, o[1] + d[1] * t_face, o[2] + d[2] * t_face];
    let tc = capsule_entry(start, rd, seg.a, seg.b, radius)?;
    let t = t_face + tc / dl;
    if !(t > t_min && t < t_max) {
        return None;
    }
    let p = [start[0] + rd[0] * tc, start[1] + rd[1] * tc, start[2] + rd[2] * tc];
    Some((t, capsule_normal(seg, p)))
}

/// Entry distance along the unit direction `rd` from `o` into the capsule of radius `r` around
/// `a`-`b` (negative when the entry is behind `o`); `None` when the line misses the capsule.
fn capsule_entry(o: [f32; 3], rd: [f32; 3], a: [f32; 3], b: [f32; 3], r: f32) -> Option<f32> {
    let ba = sub3(b, a);
    let len = dot3(ba, ba).sqrt();
    let u = [ba[0] / len, ba[1] / len, ba[2] / len];
    let oa = sub3(o, a);
    let ou = dot3(oa, u);
    let du = dot3(rd, u);
    // Across the axis: no cancellation between large terms.
    let op = [oa[0] - u[0] * ou, oa[1] - u[1] * ou, oa[2] - u[2] * ou];
    let dp = [rd[0] - u[0] * du, rd[1] - u[1] * du, rd[2] - u[2] * du];
    let qa = dot3(dp, dp);
    let qb = dot3(op, dp);
    let qc = dot3(op, op) - r * r;
    if qa > 1.0e-12 {
        let h = qb * qb - qa * qc;
        if h < 0.0 {
            return None;
        }
        let t = (-qb - h.sqrt()) / qa;
        let y = ou + t * du;
        if y > 0.0 && y < len {
            return Some(t);
        }
    }
    let sphere = |c: [f32; 3]| -> Option<f32> {
        let oc = sub3(o, c);
        let tb = dot3(rd, oc);
        let perp = [oc[0] - rd[0] * tb, oc[1] - rd[1] * tb, oc[2] - rd[2] * tb];
        let h = r * r - dot3(perp, perp);
        (h >= 0.0).then(|| -tb - h.sqrt())
    };
    match (sphere(a), sphere(b)) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

fn capsule_normal(seg: &LineSegment, p: [f32; 3]) -> [f32; 3] {
    let ba = sub3(seg.b, seg.a);
    let s = (dot3(sub3(p, seg.a), ba) / dot3(ba, ba)).clamp(0.0, 1.0);
    let q = [seg.a[0] + ba[0] * s, seg.a[1] + ba[1] * s, seg.a[2] + ba[2] * s];
    normalize3(sub3(p, q))
}

/// The radius a camera ray draws a line with at `distance` (in the line's units) when one traced
/// pixel there is `pixel` wide: half a pixel, at least `seg.radius`, at most `seg.max_radius`; and
/// the share of rays that keep the hit (`seg.radius` over that radius). The G-buffer's rule
/// (`line_hit_t` in `march.wgsl`).
pub fn line_drawn_radius(seg: &LineSegment, pixel: f32) -> (f32, f32) {
    let r = (0.5 * pixel).max(seg.radius).min(seg.max_radius.max(seg.radius));
    (r, seg.radius / r)
}

/// A line part (`part.surface.line`) as ordinary geometry: a capped six-sided tube of the true
/// radius along every segment, in the part's colour, roughness, emission and metallic. What the
/// glTF exporter writes for a line part, which a glTF file cannot mark. Any other part is
/// returned unchanged.
pub fn line_part_as_tube(part: &MeshPart) -> MeshPart {
    if !part.surface.line {
        return part.clone();
    }
    let mut pb = PartBuilder::new(part.node_idx);
    let mut seen: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let near = |x: [f32; 3], y: [f32; 3]| {
        let d = sub3(x, y);
        dot3(d, d) < 1.0e-10
    };
    for st in &part.tris {
        let v = st.indices.map(|i| part.vertices.get(i as usize));
        let [Some(v0), Some(v1), Some(v2)] = v else { continue };
        let Some(seg) = segment_from_corners(
            [v0.pos, v1.pos, v2.pos],
            [normalize3(v0.normal), normalize3(v1.normal), normalize3(v2.normal)],
            v0.uv[0],
            v0.uv[1],
        ) else {
            continue;
        };
        if seen.iter().any(|&(a, b)| (near(a, seg.a) && near(b, seg.b)) || (near(a, seg.b) && near(b, seg.a))) {
            continue;
        }
        seen.push((seg.a, seg.b));
        let (rough, emit) = unpack_rough_emit(st.rough_emit);
        pb.set_metallic(st.metallic);
        pb.add_wire_sides(&[seg.a, seg.b], seg.radius, 6, unpack_rgba8(st.rgba), rough, emit);
    }
    let mut out = pb.finish();
    out.surface = PartSurface { material: part.surface.material, ..PartSurface::default() };
    out
}

/// Scale the radii a line triangle carries in its texture coordinates by `k` (the posing or
/// normalising scale its corners were scaled by); any other triangle is left alone.
pub(crate) fn scale_line_radii(t: &mut GpuMeshTri, k: f32) {
    if t.material & TRI_FLAG_LINE == 0 || !(k.is_finite() && k > 0.0) {
        return;
    }
    let (r, rc) = (t.uv01[0] * k, t.uv01[1] * k);
    t.uv01 = [r, rc, r, rc];
    t.uv2[0] = r;
    t.uv2[1] = rc;
}

/// The uniform scale of a node or skinning matrix (the cube root of its 3x3 determinant).
pub(crate) fn matrix_scale(m: &crate::math::Mat4) -> f32 {
    let c = |i: usize| [m[i][0], m[i][1], m[i][2]];
    let det = dot3(c(0), cross3(c(1), c(2)));
    let k = det.abs().cbrt();
    if k.is_finite() && k > 0.0 { k } else { 1.0 }
}

/// Two unit vectors across `d` (unit) and across each other.
fn perpendicular_frame(d: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let axis = if d[0].abs() <= d[1].abs() && d[0].abs() <= d[2].abs() {
        [1.0, 0.0, 0.0]
    } else if d[1].abs() <= d[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let a = normalize3(cross3(d, axis));
    (a, cross3(d, a))
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 0.0 { [a[0] / l, a[1] / l, a[2] / l] } else { a }
}
