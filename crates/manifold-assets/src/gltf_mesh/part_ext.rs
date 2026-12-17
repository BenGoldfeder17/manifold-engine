//! [`PartBuilder`] extensions: a per-builder transform, indexed vertices with per-vertex normals,
//! smooth shading, and the lean primitives mesh recipes are built from (real apexes and poles,
//! caps of `n - 2` triangles, hemispherical capsule ends).

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use super::{MeshVertex, PartBuilder, StaticTri, mat3_mul_vec, normal_matrix};
use crate::math::{
    Mat4, Quat, add3, cross3, dot3, mat4_from_trs, mat4_mul, mat4_transform_point, normalize3, pack_rgba_f32,
    pack_rough_emit, sub3,
};

/// The transform a [`PartBuilder`] applies to what is added to it.
#[derive(Clone, Copy, Debug)]
pub(super) struct PartXf {
    m: Mat4,
    /// Cofactor matrix of `m` (normals).
    n: [[f32; 3]; 3],
    /// `m` mirrors (negative determinant): triangle winding is reversed to stay outward.
    flip: bool,
}

impl PartXf {
    fn new(m: Mat4) -> Self {
        let det = dot3([m[0][0], m[0][1], m[0][2]], cross3([m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]));
        Self { m, n: normal_matrix(&m), flip: det < 0.0 }
    }

    fn point(&self, p: [f32; 3]) -> [f32; 3] {
        mat4_transform_point(&self.m, p)
    }

    fn normal(&self, n: [f32; 3]) -> [f32; 3] {
        let mut v = mat3_mul_vec(&self.n, n);
        if self.flip {
            v = [-v[0], -v[1], -v[2]];
        }
        let l2 = dot3(v, v);
        if l2 > 1.0e-24 { normalize3(v) } else { [0.0; 3] }
    }
}

/// Right-handed local frame of a lean primitive: `o + u * x + v * y + w * z`.
#[derive(Clone, Copy)]
struct Frame {
    o: [f32; 3],
    u: [f32; 3],
    v: [f32; 3],
    w: [f32; 3],
}

impl Frame {
    fn z_up(o: [f32; 3]) -> Self {
        Self { o, u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], w: [0.0, 0.0, 1.0] }
    }

    /// Frame at `o` whose `w` axis is `dir` (unit length).
    fn along(o: [f32; 3], dir: [f32; 3]) -> Self {
        let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let u = normalize3(cross3(up, dir));
        let v = normalize3(cross3(dir, u));
        Self { o, u, v, w: dir }
    }

    fn dir(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        [
            self.u[0] * x + self.v[0] * y + self.w[0] * z,
            self.u[1] * x + self.v[1] * y + self.w[1] * z,
            self.u[2] * x + self.v[2] * y + self.w[2] * z,
        ]
    }

    fn pt(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        add3(self.o, self.dir(x, y, z))
    }

    /// The point `radius` from the origin along the local unit direction `(x, y, z)`, and that
    /// direction in the frame's parent space (the surface normal there).
    fn on_sphere(&self, x: f32, y: f32, z: f32, radius: f32) -> ([f32; 3], [f32; 3]) {
        let n = self.dir(x, y, z);
        (add3(self.o, [n[0] * radius, n[1] * radius, n[2] * radius]), n)
    }
}

/// Positions, texture coordinates and normals of a triangle's three corners.
type TriCorners = ([[f32; 3]; 3], [[f32; 2]; 3], [[f32; 3]; 3]);

/// What makes two corners one vertex: position bits, normal (`N`), texture coordinate and colour.
type VertexKey<N> = ([u32; 3], N, [u32; 2], [u32; 4]);

/// Angle in radians at `p` of the triangle `p, a, b` (0 for a triangle without area there).
fn corner_angle(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let (u, v) = (sub3(a, p), sub3(b, p));
    let (lu, lv) = (dot3(u, u).sqrt(), dot3(v, v).sqrt());
    if lu * lv > 1.0e-24 { (dot3(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos() } else { 0.0 }
}

fn bits3(v: [f32; 3]) -> [u32; 3] {
    // `-0.0` and `0.0` are the same coordinate.
    v.map(|c| if c == 0.0 { 0 } else { c.to_bits() })
}

/// A triangle with the angle it makes at one of its corners, and that corner's position.
type Corner = (usize, f32, [f32; 3]);

impl PartBuilder {
    // ------------------------------------------------------------------
    // Transform
    // ------------------------------------------------------------------

    /// Transform applied to everything added from now on (`None` = none, the default): positions
    /// go through `m`, normals through its cofactor matrix (correct under non-uniform scale), and
    /// a mirroring matrix reverses the triangle winding. The matrix is column-major
    /// ([`crate::math::mat4_from_trs`]) and maps the coordinates passed to the `add_*` methods to
    /// the part's node space. Vertices already added are not changed.
    pub fn set_transform(&mut self, m: Option<Mat4>) {
        self.xf = m.map(PartXf::new);
    }

    /// [`PartBuilder::set_transform`] with the rotation `q` about the point `pivot`.
    pub fn set_rotation_about(&mut self, pivot: [f32; 3], q: Quat) {
        let to_origin = mat4_from_trs([-pivot[0], -pivot[1], -pivot[2]], crate::math::QUAT_IDENTITY, [1.0; 3]);
        let back = mat4_from_trs(pivot, q, [1.0; 3]);
        self.set_transform(Some(mat4_mul(&back, &to_origin)));
    }

    /// Remove the transform: `set_transform(None)`.
    pub fn clear_transform(&mut self) {
        self.xf = None;
    }

    /// The current transform, if any.
    pub fn transform(&self) -> Option<Mat4> {
        self.xf.map(|x| x.m)
    }

    /// Apply the current transform to one triangle's corners (unchanged without a transform).
    pub(super) fn xf_corners(&self, pts: [[f32; 3]; 3], uvs: [[f32; 2]; 3], normals: [[f32; 3]; 3]) -> TriCorners {
        match &self.xf {
            None => (pts, uvs, normals),
            Some(x) => {
                let p = pts.map(|p| x.point(p));
                let n = normals.map(|n| x.normal(n));
                if x.flip { ([p[0], p[2], p[1]], [uvs[0], uvs[2], uvs[1]], [n[0], n[2], n[1]]) } else { (p, uvs, n) }
            }
        }
    }

    /// One triangle's corner colours in the order [`PartBuilder::xf_corners`] puts its corners.
    pub(super) fn xf_colors(&self, colors: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
        match &self.xf {
            Some(x) if x.flip => [colors[0], colors[2], colors[1]],
            _ => colors,
        }
    }

    // ------------------------------------------------------------------
    // Indexed vertices and per-vertex normals
    // ------------------------------------------------------------------

    /// Shade the curved surfaces of the primitives added from now on smoothly (default `false`:
    /// one normal per face). With `true`, the side walls of [`PartBuilder::add_frustum_z`],
    /// [`PartBuilder::add_cylinder_x`] and the lean primitives, and the whole of
    /// [`PartBuilder::add_uv_sphere`], [`PartBuilder::add_torus_z`], the lean spheres and capsule
    /// ends, get the surface's own normal at every vertex; caps and boxes stay flat. Positions
    /// and triangle counts do not change.
    pub fn set_smooth(&mut self, smooth: bool) {
        self.smooth = smooth;
    }

    /// Whether [`PartBuilder::set_smooth`] is on.
    pub fn is_smooth(&self) -> bool {
        self.smooth
    }

    /// Number of vertices added so far.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Add one vertex and return its index, for [`PartBuilder::add_indexed_tri`]. Any number of
    /// triangles may share it. `normal` need not be unit length; a zero normal makes every
    /// triangle that uses the vertex take its face normal there. `color` is the vertex colour
    /// stored in the part (the colour that is drawn is the triangle's, also in a part where
    /// [`PartBuilder::add_tri_colors`] makes other triangles draw per-vertex colours: when the
    /// part is finished, a triangle whose shared vertices hold another colour gets vertices of its
    /// own with the triangle's colour).
    pub fn add_vertex(&mut self, pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], color: [f32; 4]) -> u32 {
        let (pos, normal) = match &self.xf {
            None => (pos, normal),
            Some(x) => (x.point(pos), x.normal(normal)),
        };
        self.vertices.push(MeshVertex { pos, normal, uv, color });
        (self.vertices.len() - 1) as u32
    }

    /// Add a triangle over three vertices of this builder (from [`PartBuilder::add_vertex`] or any
    /// earlier `add_*` call), counter-clockwise seen from outside. It takes the builder's current
    /// texture, metallic factor and alpha cutoff. An index that is not a vertex of this builder is
    /// an error and adds nothing.
    pub fn add_indexed_tri(&mut self, indices: [u32; 3], color: [f32; 4], rough: f32, emit: f32) -> Result<(), String> {
        let count = self.vertices.len();
        if let Some(bad) = indices.iter().find(|&&i| i as usize >= count) {
            return Err(format!("vertex index {bad} is out of range (the builder has {count} vertices)"));
        }
        let indices = if self.xf.is_some_and(|x| x.flip) { [indices[0], indices[2], indices[1]] } else { indices };
        self.indexed_colors.push((self.tris.len(), color));
        self.push_indexed(indices, color, rough, emit);
        Ok(())
    }

    /// In a part that draws vertex colours, a triangle from [`PartBuilder::add_indexed_tri`] gets
    /// vertices of its own that carry the colour it was given, where the vertices it shares hold
    /// another colour: such a triangle is drawn in its own colour, as in a part without vertex
    /// colours. Triangles whose vertices already hold that colour are left on the shared vertices.
    pub(super) fn recolour_indexed_tris(&mut self) {
        for &(ti, color) in &self.indexed_colors {
            let Some(t) = self.tris.get_mut(ti) else { continue };
            let differs = t.indices.iter().any(|&i| {
                self.vertices.get(i as usize).is_some_and(|v| v.color.map(f32::to_bits) != color.map(f32::to_bits))
            });
            if !differs {
                continue;
            }
            for idx in &mut t.indices {
                let Some(&v) = self.vertices.get(*idx as usize) else { continue };
                self.vertices.push(MeshVertex { color, ..v });
                *idx = (self.vertices.len() - 1) as u32;
            }
        }
    }

    fn push_indexed(&mut self, indices: [u32; 3], color: [f32; 4], rough: f32, emit: f32) {
        self.tris.push(StaticTri {
            indices,
            tex_layer: self.tex_layer,
            rgba: pack_rgba_f32(color),
            rough_emit: pack_rough_emit(rough, emit),
            metallic: self.metallic,
            alpha_cutoff: self.alpha_cutoff,
        });
    }

    /// Triangle with its own three vertices and a normal per corner (a smooth-shaded triangle
    /// that shares no vertex).
    pub fn add_tri_smooth(
        &mut self,
        pts: [[f32; 3]; 3],
        normals: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let (pts, uvs, normals) = self.xf_corners(pts, uvs, normals);
        let base = self.vertices.len() as u32;
        for i in 0..3 {
            self.vertices.push(MeshVertex { pos: pts[i], normal: normals[i], uv: uvs[i], color });
        }
        self.push_indexed([base, base + 1, base + 2], color, rough, emit);
    }

    /// Add an indexed triangle list: `indices` are triples into `positions`. `normals` and `uvs`,
    /// when given, hold one entry per position; without `normals` every vertex gets the
    /// average of the normals of the faces that use it, weighted by each face's angle at the
    /// vertex (smooth shading), and without `uvs` every
    /// vertex gets `[0, 0]`. Errors (adding nothing): a `normals` or `uvs` list of another length
    /// than `positions`, or an index past the end of `positions`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_indexed_mesh(
        &mut self,
        positions: &[[f32; 3]],
        normals: Option<&[[f32; 3]]>,
        uvs: Option<&[[f32; 2]]>,
        indices: &[[u32; 3]],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) -> Result<(), String> {
        if let Some(n) = normals
            && n.len() != positions.len()
        {
            return Err(format!("{} normals for {} positions", n.len(), positions.len()));
        }
        if let Some(t) = uvs
            && t.len() != positions.len()
        {
            return Err(format!("{} uvs for {} positions", t.len(), positions.len()));
        }
        if let Some((ti, bad)) = indices
            .iter()
            .enumerate()
            .find_map(|(ti, tri)| tri.iter().find(|&&i| i as usize >= positions.len()).map(|&i| (ti, i)))
        {
            return Err(format!("triangle {ti}: vertex index {bad} is out of range ({} positions)", positions.len()));
        }
        let computed: Vec<[f32; 3]>;
        let normals = match normals {
            Some(n) => n,
            None => {
                let mut acc = vec![[0.0f32; 3]; positions.len()];
                for tri in indices {
                    let p = tri.map(|i| positions[i as usize]);
                    let face = cross3(sub3(p[1], p[0]), sub3(p[2], p[0]));
                    if dot3(face, face) <= 1.0e-24 {
                        continue;
                    }
                    let face = normalize3(face);
                    for c in 0..3 {
                        let w = corner_angle(p[c], p[(c + 1) % 3], p[(c + 2) % 3]);
                        let i = tri[c] as usize;
                        acc[i] = add3(acc[i], [face[0] * w, face[1] * w, face[2] * w]);
                    }
                }
                computed =
                    acc.into_iter().map(|n| if dot3(n, n) > 1.0e-24 { normalize3(n) } else { [0.0; 3] }).collect();
                &computed
            }
        };
        let base = self.vertices.len() as u32;
        for (i, &p) in positions.iter().enumerate() {
            self.add_vertex(p, normals[i], uvs.map_or([0.0, 0.0], |t| t[i]), color);
        }
        let flip = self.xf.is_some_and(|x| x.flip);
        for tri in indices {
            let t = if flip { [tri[0], tri[2], tri[1]] } else { *tri };
            self.push_indexed(t.map(|i| base + i), color, rough, emit);
        }
        Ok(())
    }

    /// Recompute the normals of everything added so far for smooth shading, and share vertices.
    ///
    /// Corners that lie at the same position (each coordinate within a hundred-thousandth of the
    /// builder's extent of the other's, however a rounding boundary falls between them) are
    /// treated as one point: a corner counts the triangles at every corner that close to it, so
    /// two corners that differ by float noise get the same normal. Each corner gets the average of the face normals of the
    /// triangles around that point whose faces are within `crease_angle_rad` of its own
    /// triangle's face, each weighted by the angle the triangle makes at the point. So `0` keeps every face flat, about 0.5 (30 degrees) rounds a
    /// sphere or a trunk while keeping the edges of a box sharp, and `PI` smooths everything. The
    /// angle is clamped to `0..=PI` (not finite counts as 0). Corners that end up with the same
    /// position, normal, texture coordinate and colour then share one vertex. Triangle order,
    /// positions and materials do not change; vertex indices returned by
    /// [`PartBuilder::add_vertex`] before the call are no longer valid.
    pub fn smooth_normals(&mut self, crease_angle_rad: f32) {
        let crease = if crease_angle_rad.is_finite() { crease_angle_rad.clamp(0.0, PI) } else { 0.0 };
        let cos_crease = crease.cos() - 1.0e-5;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for k in 0..3 {
                lo[k] = lo[k].min(v.pos[k]);
                hi[k] = hi[k].max(v.pos[k]);
            }
        }
        let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
        let extent = if extent.is_finite() && extent > 0.0 { extent } else { 1.0e-4 };
        // Corners closer than `tol` along every axis are one point. Points are binned in cells of
        // four times that, and a corner looks in every cell its `tol` box reaches, so two corners
        // within `tol` of each other meet however the cell borders fall between them.
        let tol = (extent * 1.0e-5) as f64;
        let cell = tol * 4.0;
        let corner = |t: &StaticTri, c: usize| self.vertices.get(t.indices[c] as usize).map(|v| v.pos);
        // Unit face normals; zero for a triangle narrower than a millionth of the extent (it has
        // no face to speak of); `None` for a triangle with a bad index.
        let faces: Vec<Option<[f32; 3]>> = self
            .tris
            .iter()
            .map(|t| {
                let (a, b, c) = (corner(t, 0)?, corner(t, 1)?, corner(t, 2)?);
                let (ab, ac, bc) = (sub3(b, a), sub3(c, a), sub3(c, b));
                let n = cross3(ab, ac);
                let longest = dot3(ab, ab).max(dot3(ac, ac)).max(dot3(bc, bc)).sqrt();
                Some(if dot3(n, n).sqrt() > 1.0e-6 * extent * longest { normalize3(n) } else { [0.0; 3] })
            })
            .collect();
        let key = |p: [f32; 3]| p.map(|c| (c as f64 / cell).floor() as i64);
        // The cells (per axis, first and last index) that hold every point within `tol` of `p`.
        let reach = |p: [f32; 3]| {
            p.map(|c| (((c as f64 - tol) / cell).floor() as i64, ((c as f64 + tol) / cell).floor() as i64))
        };
        // Triangles around each point (a `BTreeMap`, so the order never depends on hashing), each
        // with the angle it makes there, so a face counts the same however it is split, and the
        // corner's position.
        let mut around: BTreeMap<[i64; 3], Vec<Corner>> = BTreeMap::new();
        for (ti, t) in self.tris.iter().enumerate() {
            if faces[ti].is_none() {
                continue;
            }
            let p = t.indices.map(|i| self.vertices[i as usize].pos);
            for c in 0..3 {
                let angle = corner_angle(p[c], p[(c + 1) % 3], p[(c + 2) % 3]);
                around.entry(key(p[c])).or_default().push((ti, angle, p[c]));
            }
        }
        let mut vertices: Vec<MeshVertex> = Vec::with_capacity(self.vertices.len());
        let mut shared: BTreeMap<VertexKey<[i32; 3]>, u32> = BTreeMap::new();
        let mut tris = self.tris.clone();
        for (ti, t) in tris.iter_mut().enumerate() {
            let Some(unit) = faces[ti] else { continue };
            for c in 0..3 {
                let old = self.vertices[t.indices[c] as usize];
                let mut sum = [0.0f32; 3];
                let [rx, ry, rz] = reach(old.pos);
                let cells =
                    (rx.0..=rx.1).flat_map(|x| (ry.0..=ry.1).flat_map(move |y| (rz.0..=rz.1).map(move |z| [x, y, z])));
                for &(other, angle, at) in cells.filter_map(|k| around.get(&k)).flatten() {
                    if !(0..3).all(|k| (at[k] as f64 - old.pos[k] as f64).abs() <= tol) {
                        continue;
                    }
                    // A triangle without area has no face of its own: it takes every face.
                    if let Some(other_unit) = faces[other]
                        && (unit == [0.0; 3] || dot3(unit, other_unit) >= cos_crease)
                    {
                        sum = add3(sum, [other_unit[0] * angle, other_unit[1] * angle, other_unit[2] * angle]);
                    }
                }
                let normal = if dot3(sum, sum) > 1.0e-24 { normalize3(sum) } else { unit };
                let nkey = normal.map(|v| (v * 16384.0).round() as i32);
                let vkey = (bits3(old.pos), nkey, old.uv.map(f32::to_bits), old.color.map(f32::to_bits));
                t.indices[c] = *shared.entry(vkey).or_insert_with(|| {
                    vertices.push(MeshVertex { normal, ..old });
                    (vertices.len() - 1) as u32
                });
            }
        }
        // Triangles with a bad index are kept as they were, on vertices of their own.
        for (ti, t) in tris.iter_mut().enumerate() {
            if faces[ti].is_none() {
                for idx in &mut t.indices {
                    let fallback = MeshVertex { pos: [0.0; 3], normal: [0.0; 3], uv: [0.0; 2], color: [1.0; 4] };
                    vertices.push(self.vertices.get(*idx as usize).copied().unwrap_or(fallback));
                    *idx = (vertices.len() - 1) as u32;
                }
            }
        }
        self.vertices = vertices;
        self.tris = tris;
    }

    /// Share vertices: corners with exactly the same position, normal, texture coordinate and
    /// colour become one vertex, and vertices no triangle uses are dropped. Shading does not
    /// change; the part gets smaller. Returns the number of vertices removed. Vertex indices
    /// returned by [`PartBuilder::add_vertex`] before the call are no longer valid.
    pub fn weld_vertices(&mut self) -> usize {
        let before = self.vertices.len();
        let mut vertices: Vec<MeshVertex> = Vec::with_capacity(before);
        let mut shared: BTreeMap<VertexKey<[u32; 3]>, u32> = BTreeMap::new();
        let mut remap = vec![u32::MAX; before];
        for t in &mut self.tris {
            for idx in &mut t.indices {
                let Some(&v) = self.vertices.get(*idx as usize) else { continue };
                if remap[*idx as usize] == u32::MAX {
                    let vkey = (bits3(v.pos), bits3(v.normal), v.uv.map(f32::to_bits), v.color.map(f32::to_bits));
                    remap[*idx as usize] = *shared.entry(vkey).or_insert_with(|| {
                        vertices.push(v);
                        (vertices.len() - 1) as u32
                    });
                }
                *idx = remap[*idx as usize];
            }
        }
        self.vertices = vertices;
        before.saturating_sub(self.vertices.len())
    }

    /// Quad `(0,1,2)`, `(0,2,3)` that is flat (`flat_n`) or, with [`PartBuilder::set_smooth`],
    /// carries `corner_n`. The flat path is exactly [`PartBuilder::add_quad_uv`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn quad_sn(
        &mut self,
        quad: [[f32; 3]; 4],
        uvs: [[f32; 2]; 4],
        flat_n: [f32; 3],
        corner_n: [[f32; 3]; 4],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        if self.smooth {
            for [a, b, c] in [[0usize, 1, 2], [0, 2, 3]] {
                self.add_tri_smooth(
                    [quad[a], quad[b], quad[c]],
                    [corner_n[a], corner_n[b], corner_n[c]],
                    [uvs[a], uvs[b], uvs[c]],
                    color,
                    rough,
                    emit,
                );
            }
        } else {
            self.add_quad_uv(quad, uvs, flat_n, color, rough, emit);
        }
    }

    /// Triangle that is flat (`flat_n`) or, with [`PartBuilder::set_smooth`], carries `corner_n`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tri_sn(
        &mut self,
        pts: [[f32; 3]; 3],
        uvs: [[f32; 2]; 3],
        flat_n: [f32; 3],
        corner_n: [[f32; 3]; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        if self.smooth {
            self.add_tri_smooth(pts, corner_n, uvs, color, rough, emit);
        } else {
            self.add_tri_uv(pts, uvs, flat_n, color, rough, emit);
        }
    }

    // ------------------------------------------------------------------
    // Lean primitives
    // ------------------------------------------------------------------

    /// Frustum, cylinder or cone along `+Z` like [`PartBuilder::add_frustum_z`], with the fewest
    /// triangles: an end whose radius is at most `1e-4` is a real apex (one triangle per side,
    /// at either end), each cap is a fan from one rim vertex (`sides - 2` triangles in place of
    /// `sides`), and `cap0` (at `z0`) / `cap1` (at `z1`) leave a cap out when `false`. `sides` is
    /// at least 3. A cylinder costs `2 * sides` triangles plus `sides - 2` per cap, a cone
    /// `sides` plus its base. UVs are those of `add_frustum_z`. Nothing is added when both radii
    /// are at most `1e-4`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_frustum_lean(
        &mut self,
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        r0: f32,
        r1: f32,
        sides: usize,
        cap0: bool,
        cap1: bool,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let frame = Frame::z_up([center_xy[0], center_xy[1], 0.0]);
        self.frustum_in(&frame, z0, z1, r0, r1, sides, cap0, cap1, color, rough, emit);
    }

    #[allow(clippy::too_many_arguments)]
    fn frustum_in(
        &mut self,
        f: &Frame,
        mut z0: f32,
        mut z1: f32,
        mut r0: f32,
        mut r1: f32,
        sides: usize,
        mut cap0: bool,
        mut cap1: bool,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        if z1 < z0 {
            std::mem::swap(&mut z0, &mut z1);
            std::mem::swap(&mut r0, &mut r1);
            std::mem::swap(&mut cap0, &mut cap1);
        }
        let n = sides.max(3);
        let (point0, point1) = (r0 <= 1.0e-4, r1 <= 1.0e-4);
        if point0 && point1 {
            return;
        }
        let slope = (r0 - r1) / (z1 - z0).max(1.0e-5);
        let ring: Vec<(f32, f32)> = (0..=n).map(|i| ((i % n) as f32 / n as f32 * TAU).sin_cos()).collect();
        for i in 0..n {
            let (s0, c0) = ring[i];
            let (s1, c1) = ring[i + 1];
            let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
            let (sm, cm) = ((i as f32 + 0.5) / n as f32 * TAU).sin_cos();
            let flat_n = normalize3(f.dir(cm, sm, slope));
            let n0 = normalize3(f.dir(c0, s0, slope));
            let n1 = normalize3(f.dir(c1, s1, slope));
            let p00 = f.pt(c0 * r0, s0 * r0, z0);
            let p10 = f.pt(c1 * r0, s1 * r0, z0);
            let p11 = f.pt(c1 * r1, s1 * r1, z1);
            let p01 = f.pt(c0 * r1, s0 * r1, z1);
            let um = 0.5 * (u0 + u1);
            if point1 {
                let apex = f.pt(0.0, 0.0, z1);
                self.tri_sn(
                    [p00, p10, apex],
                    [[u0, 0.0], [u1, 0.0], [um, 1.0]],
                    flat_n,
                    [n0, n1, flat_n],
                    color,
                    rough,
                    emit,
                );
            } else if point0 {
                let apex = f.pt(0.0, 0.0, z0);
                self.tri_sn(
                    [apex, p11, p01],
                    [[um, 0.0], [u1, 1.0], [u0, 1.0]],
                    flat_n,
                    [flat_n, n1, n0],
                    color,
                    rough,
                    emit,
                );
            } else {
                self.quad_sn(
                    [p00, p10, p11, p01],
                    [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]],
                    flat_n,
                    [n0, n1, n1, n0],
                    color,
                    rough,
                    emit,
                );
            }
        }
        let cap_uv = |(s, c): (f32, f32)| [0.5 + 0.5 * c, 0.5 + 0.5 * s];
        let rim = |(s, c): (f32, f32), r: f32, z: f32| f.pt(c * r, s * r, z);
        for i in 1..n - 1 {
            if cap1 && !point1 {
                self.add_tri_uv(
                    [rim(ring[0], r1, z1), rim(ring[i], r1, z1), rim(ring[i + 1], r1, z1)],
                    [cap_uv(ring[0]), cap_uv(ring[i]), cap_uv(ring[i + 1])],
                    f.w,
                    color,
                    rough,
                    emit,
                );
            }
            if cap0 && !point0 {
                self.add_tri_uv(
                    [rim(ring[0], r0, z0), rim(ring[i + 1], r0, z0), rim(ring[i], r0, z0)],
                    [cap_uv(ring[0]), cap_uv(ring[i + 1]), cap_uv(ring[i])],
                    [-f.w[0], -f.w[1], -f.w[2]],
                    color,
                    rough,
                    emit,
                );
            }
        }
    }

    /// Bands `from..to` of a sphere cut into `rings` bands from the `+w` pole (`0`) to the `-w`
    /// pole (`rings`), with triangles at the poles.
    #[allow(clippy::too_many_arguments)]
    fn sphere_bands_in(
        &mut self,
        f: &Frame,
        radius: f32,
        from: usize,
        to: usize,
        rings: usize,
        sectors: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let ns = sectors.max(3);
        let ring: Vec<(f32, f32)> = (0..=ns).map(|i| ((i % ns) as f32 / ns as f32 * TAU).sin_cos()).collect();
        // Exact poles and equator, so neighbouring shapes meet without a gap.
        let polar = |r: usize| -> (f32, f32) {
            if r == 0 {
                (0.0, 1.0)
            } else if r == rings {
                (0.0, -1.0)
            } else if r * 2 == rings {
                (1.0, 0.0)
            } else {
                (r as f32 / rings as f32 * PI).sin_cos()
            }
        };
        for r in from..to.min(rings) {
            let (sv0, cv0) = polar(r);
            let (sv1, cv1) = polar(r + 1);
            let (tv0, tv1) = (r as f32 / rings as f32, (r + 1) as f32 / rings as f32);
            for s in 0..ns {
                let (su0, cu0) = ring[s];
                let (su1, cu1) = ring[s + 1];
                let (tu0, tu1) = (s as f32 / ns as f32, (s + 1) as f32 / ns as f32);
                let at = |sv: f32, cv: f32, su: f32, cu: f32| f.on_sphere(sv * cu, sv * su, cv, radius);
                let (p00, n00) = at(sv0, cv0, su0, cu0);
                let (p10, n10) = at(sv0, cv0, su1, cu1);
                let (p11, n11) = at(sv1, cv1, su1, cu1);
                let (p01, n01) = at(sv1, cv1, su0, cu0);
                let tum = 0.5 * (tu0 + tu1);
                if r == 0 {
                    let flat = normalize3(add3(add3(n00, n01), n11));
                    self.tri_sn(
                        [p00, p01, p11],
                        [[tum, tv0], [tu0, tv1], [tu1, tv1]],
                        flat,
                        [n00, n01, n11],
                        color,
                        rough,
                        emit,
                    );
                } else if r + 1 == rings {
                    let flat = normalize3(add3(add3(n00, n01), n10));
                    self.tri_sn(
                        [p00, p01, p10],
                        [[tu0, tv0], [tum, tv1], [tu1, tv0]],
                        flat,
                        [n00, n01, n10],
                        color,
                        rough,
                        emit,
                    );
                } else {
                    self.quad_sn(
                        [p00, p01, p11, p10],
                        [[tu0, tv0], [tu0, tv1], [tu1, tv1], [tu1, tv0]],
                        normalize3(add3(n00, n11)),
                        [n00, n01, n11, n10],
                        color,
                        rough,
                        emit,
                    );
                }
            }
        }
    }

    /// UV sphere like [`PartBuilder::add_uv_sphere`] with triangles at the poles and lower
    /// minimums: `rings` (pole to pole) is at least 2 and `sectors` (around) at least 3, and it
    /// costs `2 * sectors * (rings - 1)` triangles (6 at the least, a double pyramid; 120 for
    /// 12 sectors and 6 rings, where `add_uv_sphere` makes 144 with 24 of them empty).
    #[allow(clippy::too_many_arguments)]
    pub fn add_sphere_lean(
        &mut self,
        center: [f32; 3],
        radius: f32,
        rings: usize,
        sectors: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let rings = rings.max(2);
        self.sphere_bands_in(&Frame::z_up(center), radius, 0, rings, rings, sectors, color, rough, emit);
    }

    /// Open half sphere around `center` whose pole points along `axis_dir` (any length; a zero
    /// vector counts as `+Z`): `rings` bands from the pole down to the rim (at least 1) and
    /// `sectors` around (at least 3), `sectors * (2 * rings - 1)` triangles.
    #[allow(clippy::too_many_arguments)]
    pub fn add_hemisphere_lean(
        &mut self,
        center: [f32; 3],
        axis_dir: [f32; 3],
        radius: f32,
        rings: usize,
        sectors: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let rings = rings.max(1);
        let frame = Frame::along(center, normalize3(axis_dir));
        self.sphere_bands_in(&frame, radius, 0, rings, rings * 2, sectors, color, rough, emit);
    }

    /// Capsule from `p0` to `p1`: an open tube of `sides` quads (at least 3) closed by two half
    /// spheres of `cap_rings` bands each (at least 1) that share the tube's rims, so nothing is
    /// hidden inside: `2 * sides + 2 * sides * (2 * cap_rings - 1)` triangles (24 for 6 sides
    /// and 1 ring). When the two points coincide it is a sphere of `2 * cap_rings` rings. `u`
    /// runs around and `v` along the tube (`0` at `p0`); the ends map like sphere halves.
    #[allow(clippy::too_many_arguments)]
    pub fn add_capsule_lean(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        radius: f32,
        sides: usize,
        cap_rings: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let rings = cap_rings.max(1);
        let d = sub3(p1, p0);
        let len = dot3(d, d).sqrt();
        if len < 1.0e-4 {
            self.add_sphere_lean(p0, radius, rings * 2, sides, color, rough, emit);
            return;
        }
        let axis = [d[0] / len, d[1] / len, d[2] / len];
        let at0 = Frame::along(p0, axis);
        let at1 = Frame { o: p1, ..at0 };
        // The tube's rims are the half spheres' rims, bit for bit, so the surface is closed.
        let n = sides.max(3);
        let ring: Vec<(f32, f32)> = (0..=n).map(|i| ((i % n) as f32 / n as f32 * TAU).sin_cos()).collect();
        for i in 0..n {
            let ((s0, c0), (s1, c1)) = (ring[i], ring[i + 1]);
            let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
            let (sm, cm) = ((i as f32 + 0.5) / n as f32 * TAU).sin_cos();
            let (p00, n0) = at0.on_sphere(c0, s0, 0.0, radius);
            let (p10, n1) = at0.on_sphere(c1, s1, 0.0, radius);
            let (p11, _) = at1.on_sphere(c1, s1, 0.0, radius);
            let (p01, _) = at1.on_sphere(c0, s0, 0.0, radius);
            self.quad_sn(
                [p00, p10, p11, p01],
                [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]],
                normalize3(at0.dir(cm, sm, 0.0)),
                [n0, n1, n1, n0],
                color,
                rough,
                emit,
            );
        }
        self.sphere_bands_in(&at1, radius, 0, rings, rings * 2, sides, color, rough, emit);
        self.sphere_bands_in(&at0, radius, rings, rings * 2, rings * 2, sides, color, rough, emit);
    }

    /// Double pyramid (crystal, octahedron) along `+Z`: a ring of `facets` points (at least 3) of
    /// `radius` halfway between the tips at `z0` and `z1`, `2 * facets` triangles.
    #[allow(clippy::too_many_arguments)]
    pub fn add_bipyramid(
        &mut self,
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        radius: f32,
        facets: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let frame = Frame::z_up([center_xy[0], center_xy[1], 0.0]);
        let (lo, hi) = (z0.min(z1), z0.max(z1));
        let mid = 0.5 * (lo + hi);
        self.frustum_in(&frame, lo, mid, 0.0, radius, facets, false, false, color, rough, emit);
        self.frustum_in(&frame, mid, hi, radius, 0.0, facets, false, false, color, rough, emit);
    }
}
