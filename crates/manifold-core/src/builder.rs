//! Ergonomic builders for both Euclidean rooms/arenas and Non-Euclidean portal manifolds.

use crate::consts::{CEIL, mat};
use crate::rng::{Rng, hash2};
use crate::topo::{vertex_ring, xf_of};
use crate::world::{Cell, CellId, Edge, EdgeKind, LevelMeta, Light, NO_CELL, Plane, Pose, UvOrigin, World};

/// Salt of the per-patch texture-space offset; changing it moves every patch's images.
pub const UV_PATCH_SALT: u32 = 0x5556_4F52;

#[derive(Clone, Debug, Default)]
pub struct WorldBuilder {
    pub cells: Vec<Cell>,
    pub template: Cell,
}

impl WorldBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> u32 {
        self.cells.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub fn add_cell(&mut self) -> CellId {
        let mut c = self.template.clone();
        c.edges = [Edge::WALL; 4];
        c.pillars = 0;
        self.cells.push(c);
        self.cells.len() as CellId - 1
    }

    pub fn cell(&self, id: CellId) -> &Cell {
        &self.cells[id as usize]
    }

    pub fn cell_mut(&mut self, id: CellId) -> &mut Cell {
        &mut self.cells[id as usize]
    }

    pub fn edge(&self, cell: CellId, e: u8) -> &Edge {
        &self.cells[cell as usize].edges[e as usize]
    }

    /// Symmetric Euclidean/non-mirrored portal gluing between `(a, ea)` and `(b, eb)`.
    pub fn link(&mut self, a: CellId, ea: u8, b: CellId, eb: u8, kind: EdgeKind) {
        self.link_ex(a, ea, b, eb, kind, false, 0.0);
    }

    /// Symmetric portal gluing with optional orientation-reversing `flip` and vertical lift `dz`.
    /// Both edges stop being the world's edge of an open-sky area (their
    /// `flag::OPEN_BOUNDARY_EDGE0 << e` record from [`WorldBuilder::open_boundary`] is cleared).
    #[allow(clippy::too_many_arguments, reason = "established public positional API that games call")]
    pub fn link_ex(&mut self, a: CellId, ea: u8, b: CellId, eb: u8, kind: EdgeKind, flip: bool, dz: f32) {
        assert!(!(a == b && ea == eb && dz != 0.0), "cannot glue an edge to itself with nonzero lift dz={dz}");
        self.unlink(a, ea);
        self.unlink(b, eb);
        let (da, sa) = (self.edge(a, ea).decor, self.edge(a, ea).decor_seed);
        let va = self.edge(a, ea).visuals;
        let (db, sb) = (self.edge(b, eb).decor, self.edge(b, eb).decor_seed);
        let vb = self.edge(b, eb).visuals;
        self.cells[a as usize].edges[ea as usize] =
            Edge { to: b, to_edge: eb, flip, kind, dz, decor: da, decor_seed: sa, visuals: va, no_return: false };
        self.cells[b as usize].edges[eb as usize] =
            Edge { to: a, to_edge: ea, flip, kind, dz: -dz, decor: db, decor_seed: sb, visuals: vb, no_return: false };
        let rec = crate::consts::flag::OPEN_BOUNDARY_EDGE0;
        self.cells[a as usize].flags &= !(rec << ea);
        self.cells[b as usize].flags &= !(rec << eb);
    }

    /// Directed one-way portal: a body may walk from `a`'s edge `ea` into `b`'s edge `eb`, but not back.
    ///
    /// - If `b`'s edge is unlinked or already linked back to `(a, ea)`, it is linked back to `a`
    ///   with [`Edge::no_return`] set, so rays, light and sound still see through the doorway and
    ///   the arrival is seamless, but walking back is refused.
    /// - If `b`'s edge already leads somewhere else, it is left unchanged ("the door behind you
    ///   leads elsewhere"). Its kind must then match `kind`, or `validate` reports a mismatch.
    ///
    /// Like [`WorldBuilder::link_ex`], it clears the open-sky world-edge record of each edge it
    /// links.
    #[allow(clippy::too_many_arguments)]
    pub fn link_one_way(&mut self, a: CellId, ea: u8, b: CellId, eb: u8, kind: EdgeKind, flip: bool, dz: f32) {
        let far = *self.edge(b, eb);
        let far_points_to_a = far.linked() && far.to == a && far.to_edge == ea;
        if (!far.linked() || far_points_to_a) && !(a == b && ea == eb) {
            self.link_ex(a, ea, b, eb, kind, flip, dz);
            self.cells[b as usize].edges[eb as usize].no_return = true;
            return;
        }
        let near = *self.edge(a, ea);
        if near.linked() && !(near.to == b && near.to_edge == eb) {
            self.unlink(a, ea);
        }
        let (da, sa) = (self.edge(a, ea).decor, self.edge(a, ea).decor_seed);
        let va = self.edge(a, ea).visuals;
        self.cells[a as usize].edges[ea as usize] =
            Edge { to: b, to_edge: eb, flip, kind, dz, decor: da, decor_seed: sa, visuals: va, no_return: false };
        self.cells[a as usize].flags &= !(crate::consts::flag::OPEN_BOUNDARY_EDGE0 << ea);
    }

    pub fn is_symmetric(&self, a: CellId, ea: u8) -> bool {
        let e = self.edge(a, ea);
        if !e.linked() {
            return false;
        }
        let back = self.edge(e.to, e.to_edge);
        back.to == a && back.to_edge == ea && back.flip == e.flip
    }

    pub fn unlink(&mut self, a: CellId, ea: u8) {
        let e = *self.edge(a, ea);
        if e.linked() && self.is_symmetric(a, ea) {
            let far = &mut self.cells[e.to as usize].edges[e.to_edge as usize];
            far.to = NO_CELL;
            far.to_edge = 0;
            far.kind = EdgeKind::Wall;
            far.flip = false;
            far.dz = 0.0;
            far.no_return = false;
        }
        let near = &mut self.cells[a as usize].edges[ea as usize];
        near.to = NO_CELL;
        near.to_edge = 0;
        near.kind = EdgeKind::Wall;
        near.flip = false;
        near.dz = 0.0;
        near.no_return = false;
    }

    pub fn set_kind(&mut self, a: CellId, ea: u8, kind: EdgeKind) {
        let e = *self.edge(a, ea);
        if e.linked() && self.is_symmetric(a, ea) {
            self.cells[e.to as usize].edges[e.to_edge as usize].kind = kind;
        }
        self.cells[a as usize].edges[ea as usize].kind = kind;
    }

    pub fn set_decor(&mut self, a: CellId, ea: u8, decor: u8, seed: u8) {
        let e = &mut self.cells[a as usize].edges[ea as usize];
        e.decor = decor;
        e.decor_seed = seed;
    }

    /// Create an ordinary `w x h` Euclidean rectangular room walled around its perimeter.
    pub fn grid(&mut self, w: u32, h: u32) -> Patch {
        let base = self.len();
        for _ in 0..w * h {
            self.add_cell();
        }
        let patch = Patch { base, w, h };
        for y in 0..h {
            for x in 0..w {
                if x + 1 < w {
                    self.link(patch.at(x, y), 0, patch.at(x + 1, y), 2, EdgeKind::Open);
                }
                if y + 1 < h {
                    self.link(patch.at(x, y), 1, patch.at(x, y + 1), 3, EdgeKind::Open);
                }
            }
        }
        let uv_hash = hash2(base, UV_PATCH_SALT);
        let (ox, oy) = (uv_hash & 0xFF, (uv_hash >> 8) & 0xFF);
        for y in 0..h {
            for x in 0..w {
                self.cells[patch.at(x, y) as usize].uv_origin =
                    UvOrigin { x: ((ox + x) & 0xFF) as u8, y: ((oy + y) & 0xFF) as u8, turn: 0, mirror: false };
            }
        }
        patch
    }

    /// High-level Euclidean room helper configuring floor/ceiling height, materials, sky, and lights.
    #[allow(clippy::too_many_arguments)]
    pub fn euclidean_room(
        &mut self,
        w: u32,
        h: u32,
        floor_z: f32,
        ceil_z: f32,
        floor_mat: u8,
        wall_mat: u8,
        ceil_mat: u8,
        open_sky: bool,
        light_every: u32,
    ) -> Patch {
        let saved = self.template.clone();
        self.template.floor = Plane::flat(floor_z);
        self.template.ceil = Plane::flat(ceil_z);
        self.template.floor_mat = floor_mat;
        self.template.wall_mat = wall_mat;
        self.template.ceil_mat = if open_sky { mat::SKY } else { ceil_mat };
        let patch = self.grid(w, h);
        if !open_sky && light_every > 0 {
            for y in 0..h {
                for x in 0..w {
                    if x % light_every == 0 && y % light_every == 0 {
                        self.cell_mut(patch.at(x, y)).light = Light::On;
                    }
                }
            }
        }
        self.template = saved;
        patch
    }

    /// Mark `patch` as an open-sky area whose outer edges are the world's edge: on every cell of the
    /// patch whose ceiling is `mat::SKY`, set `flag::OPEN_BOUNDARY` and record as the world's edge
    /// (`flag::OPEN_BOUNDARY_EDGE0 << e`) exactly those edges on the patch's outer ring that are
    /// unlinked now. See the flag for what changes (rays only; bodies are still stopped). Unlinked
    /// inner edges stay walls, and so do edges unlinked later (the faces portals and links leave
    /// behind); linking an edge later (`link`, `link_ex`, `link_one_way`, `seam`) clears its
    /// record, so rooms may be joined to the area before or after this call. Call it before
    /// gluing portals on the seams between the area and other rooms: a later call records the ring
    /// as it is then, including the faces that portals left behind. Ray casts through `march`
    /// (physics, aiming) end on a boundary edge's plane as `Surf::Sky`, so a portal cannot be aimed
    /// at it.
    /// Ids of `patch` outside this builder are skipped. Returns how many cells were flagged (the
    /// patch's open-sky cells, including any that already had the flag).
    pub fn open_boundary(&mut self, patch: &Patch) -> usize {
        use crate::consts::flag::{OPEN_BOUNDARY, OPEN_BOUNDARY_EDGE0};
        let len = self.cells.len() as u64;
        let start = (patch.base as u64).min(len) as usize;
        let end = (patch.base as u64 + patch.w as u64 * patch.h as u64).min(len) as usize;
        let mut flagged = 0;
        for (i, c) in self.cells[start..end].iter_mut().enumerate() {
            if c.ceil_mat == mat::SKY {
                // Position in the patch (the range is empty unless it starts at `patch.base`).
                let (k, w) = (i as u64, patch.w as u64);
                let (x, y) = (k % w, k / w);
                let ring = [x + 1 == w, y + 1 == patch.h as u64, x == 0, y == 0];
                let mut flags = (c.flags & !(OPEN_BOUNDARY_EDGE0 * 0xF)) | OPEN_BOUNDARY;
                for (e, (&outer, edge)) in ring.iter().zip(&c.edges).enumerate() {
                    if outer && !edge.linked() {
                        flags |= OPEN_BOUNDARY_EDGE0 << e;
                    }
                }
                c.flags = flags;
                flagged += 1;
            }
        }
        flagged
    }

    /// Place a structural corner pillar on `(cell, corner)` and propagate across the entire vertex ring.
    pub fn pillar(&mut self, cell: CellId, corner: u8) {
        let (ring, _) = {
            let w = World {
                cells: std::mem::take(&mut self.cells),
                meta: LevelMeta::default(),
                runtime_portals: Vec::new(),
            };
            let r = vertex_ring(&w, cell, corner);
            self.cells = w.cells;
            r
        };
        for (c, k) in ring {
            self.cells[c as usize].pillars |= 1 << k;
        }
    }

    /// Fit every cell's floor plane of `patch` from corner heights: `heights` has
    /// `(patch.w + 1) * (patch.h + 1)` values, row-major from the south-west corner (corner `(i, j)`
    /// at patch x = i, y = j). Each cell gets the plane through the mean of its four corners with the
    /// mean slopes (exact for planar quads; twisted quads are approximated, so neighbours may differ
    /// by the twist at shared edges; edge midpoints, which `can_walk` checks, always agree; rays draw
    /// the wedge between two such planes as floor up to [`crate::consts::TWIST_RISER_MAX`], see
    /// [`crate::march::entry_below_floor`]). Checks
    /// every cell before changing any (all or nothing). Error for a wrong length, a non-finite height,
    /// or a non-sky cell whose ceiling would end up less than 0.3 cells above the floor.
    ///
    /// Heights are in cells (1 cell = 2 m). For a Euclidean patch laid out by [`Self::grid`] /
    /// [`Self::euclidean_room`]; the ceilings are not moved (fit them with
    /// [`Self::set_ceil_heights`]). Where two neighbours' floors differ at their shared edge, the
    /// step face (riser) is drawn with the higher cell's `wall_mat`, not a floor material: see
    /// [`Self::match_wall_mats_to_floor`].
    pub fn set_floor_heights(&mut self, patch: &Patch, heights: &[f32]) -> Result<(), String> {
        let planes = self.corner_planes("set_floor_heights", patch, heights)?;
        for (k, &(id, plane)) in planes.iter().enumerate() {
            let c = &self.cells[id as usize];
            if c.ceil_mat != mat::SKY {
                // The clearance `validate` requires, at the corners and the centre.
                for (px, py) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
                    let gap = c.ceil.at(px, py) - plane.at(px, py);
                    if gap < 0.3 {
                        let (x, y) = (k % patch.w as usize, k / patch.w as usize);
                        return Err(format!(
                            "set_floor_heights: cell {id} (patch ({x}, {y})) would have {gap:.3} cells under its ceiling at ({px}, {py}); at least 0.3 are needed"
                        ));
                    }
                }
            }
        }
        for (id, plane) in planes {
            self.cells[id as usize].floor = plane;
        }
        Ok(())
    }

    /// Fit every cell's ceiling plane of `patch` from corner heights, the ceiling twin of
    /// [`Self::set_floor_heights`]: the same `(patch.w + 1) * (patch.h + 1)` absolute heights in
    /// cells, row-major from the south-west corner, and the same fit ([`Plane::from_corners`]: exact
    /// for planar quads; a twisted quad is approximated, so neighbouring ceilings may differ by the
    /// twist along a shared edge while the edge midpoints agree). Works for ordinary ceilings and
    /// for sky lids (`ceil_mat == mat::SKY`), whose plane is where rising rays become sky.
    ///
    /// Checks every cell before changing any (all or nothing). Error for a wrong length, a
    /// non-finite height, a patch that reaches past the builder, or a non-sky cell whose new
    /// ceiling would be less than 0.3 cells above its floor at a corner or the centre (the clearance
    /// `validate` requires; sky-ceiling cells have no limit). Floors and `ceil_mat` are not touched.
    pub fn set_ceil_heights(&mut self, patch: &Patch, heights: &[f32]) -> Result<(), String> {
        let planes = self.corner_planes("set_ceil_heights", patch, heights)?;
        for (k, &(id, plane)) in planes.iter().enumerate() {
            let c = &self.cells[id as usize];
            if c.ceil_mat != mat::SKY {
                for (px, py) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
                    let gap = plane.at(px, py) - c.floor.at(px, py);
                    // A non-finite floor gives a NaN gap, which must not pass.
                    if gap.is_nan() || gap < 0.3 {
                        let (x, y) = (k % patch.w as usize, k / patch.w as usize);
                        return Err(format!(
                            "set_ceil_heights: cell {id} (patch ({x}, {y})) would have {gap:.3} cells above its floor at ({px}, {py}); at least 0.3 are needed"
                        ));
                    }
                }
            }
        }
        for (id, plane) in planes {
            self.cells[id as usize].ceil = plane;
        }
        Ok(())
    }

    /// The shared part of the corner-height functions: checks `heights` and `patch`, then fits one
    /// plane per cell of the patch (row-major). `what` is the calling function's name for messages.
    fn corner_planes(&self, what: &str, patch: &Patch, heights: &[f32]) -> Result<Vec<(CellId, Plane)>, String> {
        let (w, h) = (patch.w as usize, patch.h as usize);
        let want = (w + 1) * (h + 1);
        if heights.len() != want {
            return Err(format!(
                "{what}: {} heights for a {}x{} patch, which needs (w + 1) * (h + 1) = {want}",
                heights.len(),
                patch.w,
                patch.h
            ));
        }
        if let Some(k) = heights.iter().position(|v| !v.is_finite()) {
            return Err(format!("{what}: the height of corner ({}, {}) is {}", k % (w + 1), k / (w + 1), heights[k]));
        }
        if patch.base as usize + w * h > self.cells.len() {
            return Err(format!(
                "{what}: the {}x{} patch from cell {} reaches past the builder's {} cells",
                patch.w,
                patch.h,
                patch.base,
                self.cells.len()
            ));
        }
        let corner = |i: usize, j: usize| heights[j * (w + 1) + i];
        let mut planes = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let plane = Plane::from_corners(corner(x, y), corner(x + 1, y), corner(x, y + 1), corner(x + 1, y + 1));
                planes.push((patch.at(x as u32, y as u32), plane));
            }
        }
        Ok(planes)
    }

    /// Give every cell of `patch` its floor material as its wall material (`wall_mat = floor_mat`),
    /// so the step faces (risers) between terrain cells of different heights are drawn in the
    /// ground material instead of the default wall material: a riser takes the `wall_mat` of the
    /// higher cell. Cells whose floor is `mat::SKY` are skipped. Returns the number of cells
    /// changed, and 0 (changing nothing) for a patch that reaches past the builder. The cells'
    /// walls, pillars and soffits change with it, so call it on open terrain, not on rooms.
    pub fn match_wall_mats_to_floor(&mut self, patch: &Patch) -> usize {
        if patch.base as usize + patch.w as usize * patch.h as usize > self.cells.len() {
            return 0;
        }
        let mut changed = 0;
        for y in 0..patch.h {
            for x in 0..patch.w {
                let c = &mut self.cells[patch.at(x, y) as usize];
                if c.floor_mat != mat::SKY && c.wall_mat != c.floor_mat {
                    c.wall_mat = c.floor_mat;
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Paint a band `half_width` cells either side of the polyline `line` (patch coordinates) with
    /// floor material `mat`: cells whose floor lies wholly inside get `floor_mat = mat` and no blend;
    /// cells the band's edge crosses get a `FloorBlend` along the edge nearest their centre (`width`
    /// 0.05); others are untouched. Returns the number of cells changed. Euclidean patches only.
    /// Returns 0 and changes nothing for an empty polyline, a non-finite point, or a `half_width`
    /// that is not finite and positive.
    ///
    /// Patch coordinates put cell `(x, y)` of the patch at `x..x + 1`, `y..y + 1`. The band has
    /// round ends; a single point paints a disc. "Wholly inside" is judged on a 17 x 17 grid of
    /// points per cell (to 1/16 of a cell). A cell holds one straight blend line: where two band
    /// edges cross one cell (a band narrower than a cell, a sharp bend, two roads) only the edge
    /// nearest the centre is drawn, and a later call replaces an earlier call's blend. An edge cell
    /// that is already wholly `mat` is left as it is. Only the look changes: physics and
    /// footsteps use each cell's `floor_mat`.
    ///
    /// Over floor splats ([`crate::world::FloorSplat`], e.g. from [`Self::paint_floor_splat`]):
    /// cells wholly inside lose their splat with their blend, and in an edge cell with a valid
    /// splat the edge becomes the splat's line layer ([`crate::world::FloorLine`]), on top of its
    /// corner layers, instead of a floor blend (which the splat would hide); a second corner
    /// layer gives way (the lighter of the two is dropped).
    pub fn paint_floor_band(&mut self, patch: &Patch, line: &[[f32; 2]], half_width: f32, mat: u8) -> usize {
        type V2 = [f32; 2];
        fn closest_on_seg(p: V2, a: V2, b: V2) -> V2 {
            let ab = [b[0] - a[0], b[1] - a[1]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1];
            let t =
                if len2 > 0.0 { (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
            [a[0] + ab[0] * t, a[1] + ab[1] * t]
        }
        fn dist(p: V2, q: V2) -> f32 {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt()
        }
        // Distance from segment `ab` to the square `lo..lo + 1` (0 where they meet).
        fn seg_square_dist(a: V2, b: V2, lo: V2) -> f32 {
            let hi = [lo[0] + 1.0, lo[1] + 1.0];
            let (mut t0, mut t1, mut meets) = (0.0f32, 1.0f32, true);
            for k in 0..2 {
                let d = b[k] - a[k];
                if d == 0.0 {
                    meets &= a[k] >= lo[k] && a[k] <= hi[k];
                } else {
                    let (ta, tb) = ((lo[k] - a[k]) / d, (hi[k] - a[k]) / d);
                    t0 = t0.max(ta.min(tb));
                    t1 = t1.min(ta.max(tb));
                }
            }
            if meets && t0 <= t1 {
                return 0.0;
            }
            let in_square = |p: V2| [p[0].clamp(lo[0], hi[0]), p[1].clamp(lo[1], hi[1])];
            let corners = [lo, [hi[0], lo[1]], [lo[0], hi[1]], hi];
            corners
                .iter()
                .map(|&c| dist(c, closest_on_seg(c, a, b)))
                .chain([dist(a, in_square(a)), dist(b, in_square(b))])
                .fold(f32::MAX, f32::min)
        }

        let finite = line.iter().all(|p| p[0].is_finite() && p[1].is_finite());
        let (w, h) = (patch.w as usize, patch.h as usize);
        if line.is_empty()
            || !finite
            || !half_width.is_finite()
            || half_width <= 0.0
            || patch.base as usize + w * h > self.cells.len()
        {
            return 0;
        }
        let segs: Vec<(V2, V2)> =
            if line.len() == 1 { vec![(line[0], line[0])] } else { line.windows(2).map(|s| (s[0], s[1])).collect() };
        // The segments that may reach each cell: within `half_width` of some point of its square,
        // so within `half_width` + half a diagonal of its centre.
        let reach = half_width + 0.75;
        let mut near: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (k, &(a, b)) in segs.iter().enumerate() {
            let span = |i: usize| {
                let lo = (a[i].min(b[i]) - reach).floor().max(0.0);
                let hi = (a[i].max(b[i]) + reach).ceil().min([w, h][i] as f32);
                (lo as usize, (hi as usize).max(lo as usize))
            };
            let ((x0, x1), (y0, y1)) = (span(0), span(1));
            for y in y0..y1 {
                for x in x0..x1 {
                    let centre = [x as f32 + 0.5, y as f32 + 0.5];
                    if dist(centre, closest_on_seg(centre, a, b)) < reach {
                        near.entry(y * w + x).or_default().push(k);
                    }
                }
            }
        }

        let mut changed = 0;
        for (i, ks) in near {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let band_dist =
                |p: V2| ks.iter().map(|&k| dist(p, closest_on_seg(p, segs[k].0, segs[k].1))).fold(f32::MAX, f32::min);
            let wholly_inside =
                (0..17 * 17).all(|s| band_dist([x + (s % 17) as f32 / 16.0, y + (s / 17) as f32 / 16.0]) <= half_width);
            let reached =
                ks.iter().map(|&k| seg_square_dist(segs[k].0, segs[k].1, [x, y])).fold(f32::MAX, f32::min) < half_width;
            let id = patch.at(i as u32 % patch.w, i as u32 / patch.w) as usize;
            let c = &mut self.cells[id];
            let before = (c.floor_mat, c.floor_blend, c.floor_splat);
            if wholly_inside {
                c.floor_mat = mat;
                c.floor_blend = None;
                c.floor_splat = None;
            } else if reached && !(c.floor_mat == mat && c.floor_blend.is_none() && c.floor_splat.is_none()) {
                // The band edge nearest the centre: `half_width` from the closest point `q` of the
                // line, on the centre's side; the blend line is its tangent there.
                let centre = [x + 0.5, y + 0.5];
                let (mut q, mut seg, mut r) = ([0.0; 2], segs[ks[0]], f32::MAX);
                for &k in &ks {
                    let qk = closest_on_seg(centre, segs[k].0, segs[k].1);
                    if dist(centre, qk) < r {
                        (q, seg, r) = (qk, segs[k], dist(centre, qk));
                    }
                }
                // `u` points from the line towards the centre (across the line, for a centre on it).
                let u = if r > 1.0e-6 {
                    [(centre[0] - q[0]) / r, (centre[1] - q[1]) / r]
                } else {
                    let t = [seg.1[0] - seg.0[0], seg.1[1] - seg.0[1]];
                    let len = (t[0] * t[0] + t[1] * t[1]).sqrt();
                    if len > 0.0 { [-t[1] / len, t[0] / len] } else { [1.0, 0.0] }
                };
                let (angle, offset) = ((-u[1]).atan2(-u[0]), r - half_width);
                if c.floor_splat.is_some_and(|s| s.check().is_ok()) {
                    // A splat would hide a floor blend: the edge becomes its line layer, on top.
                    crate::splat::put_line_layer(c, mat, crate::world::FloorLine::edge(angle, offset, 0.05));
                } else {
                    c.floor_blend = Some(crate::world::FloorBlend { mat, angle, offset, width: 0.05 });
                }
            }
            if (c.floor_mat, c.floor_blend, c.floor_splat) != before {
                changed += 1;
            }
        }
        changed
    }

    /// Paint floor material `mat` over `patch` from a corner weight field, as a floor splat
    /// ([`crate::world::FloorSplat`]): `corner_weights` has `(patch.w + 1) * (patch.h + 1)` values
    /// in `0..=1`, row-major from the south-west corner like [`Self::set_floor_heights`] (1 =
    /// wholly `mat` at that corner). The material's border runs where the interpolated weight
    /// crosses one half, through cells at any angle and with as many bends as the field has, and
    /// is continuous from cell to cell because neighbours share their corner values.
    ///
    /// Per cell: all four corners 1 makes the cell wholly `mat` (`floor_mat = mat`, no splat, no
    /// floor blend); all four 0 removes a corner layer of `mat` painted earlier and changes nothing
    /// else; otherwise the cell gets `mat` as a splat layer over what it shows now (its
    /// `floor_mat` and any earlier layer). A cell holds two layers: a layer already holding `mat`
    /// is repainted; when both hold other materials the one with the smaller corner weights is
    /// dropped. A road's edge stays on top: a valid floor blend (from
    /// [`Self::paint_floor_band`]) becomes the splat's line layer ([`crate::world::FloorLine`])
    /// with the same line and width, and next to a line layer (a road's edge or a strip from
    /// [`Self::paint_floor_strip`]) `mat` takes the one corner layer, under the line. A cell whose
    /// `floor_mat` is already `mat` and that has no splat is left as it is. New splats take the
    /// default border ([`crate::world::FloorSplat::DEFAULT_SHARPNESS`], `DEFAULT_NOISE`) and no
    /// height blending; change the border on `cell_mut(id).floor_splat` and add height blending
    /// over the patch with [`Self::set_floor_height_blend`] (repainting keeps both).
    ///
    /// Returns the number of cells changed. Error (changing nothing) for a wrong length, a weight
    /// that is not finite or outside `0..=1`, or a patch that reaches past the builder. Only the
    /// look changes: physics and footsteps use each cell's `floor_mat`.
    pub fn paint_floor_splat(&mut self, patch: &Patch, mat: u8, corner_weights: &[f32]) -> Result<usize, String> {
        use crate::world::FloorSplat;
        let (w, h) = (patch.w as usize, patch.h as usize);
        let want = (w + 1) * (h + 1);
        if corner_weights.len() != want {
            return Err(format!(
                "paint_floor_splat: {} weights for a {}x{} patch, which needs (w + 1) * (h + 1) = {want}",
                corner_weights.len(),
                patch.w,
                patch.h
            ));
        }
        if let Some(k) = corner_weights.iter().position(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
            return Err(format!(
                "paint_floor_splat: the weight of corner ({}, {}) is {}, outside 0..=1",
                k % (w + 1),
                k / (w + 1),
                corner_weights[k]
            ));
        }
        if patch.base as usize + w * h > self.cells.len() {
            return Err(format!(
                "paint_floor_splat: the {}x{} patch from cell {} reaches past the builder's {} cells",
                patch.w,
                patch.h,
                patch.base,
                self.cells.len()
            ));
        }
        let corner = |i: usize, j: usize| (corner_weights[j * (w + 1) + i] * 255.0).round() as u8;
        let mut changed = 0;
        for y in 0..h {
            for x in 0..w {
                // The engine's corner order: SE, NE, NW, SW.
                let wts = [corner(x + 1, y), corner(x + 1, y + 1), corner(x, y + 1), corner(x, y)];
                let c = &mut self.cells[patch.at(x as u32, y as u32) as usize];
                let before = (c.floor_mat, c.floor_blend, c.floor_splat);
                if wts == [255; 4] {
                    c.floor_mat = mat;
                    c.floor_blend = None;
                    c.floor_splat = None;
                } else if wts == [0; 4] {
                    // No `mat` here: take back a corner layer of it painted earlier.
                    if let Some(mut s) = c.floor_splat {
                        if s.line.is_none() && s.layer_used(1) && s.mats[1] == mat {
                            s.weights[1] = [0; 4];
                        } else if s.layer_used(0) && s.mats[0] == mat {
                            if s.line.is_none() {
                                (s.mats[0], s.weights[0]) = (s.mats[1], s.weights[1]);
                                s.weights[1] = [0; 4];
                            } else {
                                s.weights[0] = [0; 4];
                            }
                        }
                        c.floor_splat = (s.layer_used(0) || s.layer_used(1)).then_some(s);
                    }
                } else if !(c.floor_mat == mat && c.floor_splat.is_none()) {
                    let mut s = c.floor_splat.unwrap_or_else(|| FloorSplat::new(mat, [0; 4]));
                    // A floor blend (a road's edge) stays drawn, as the splat's line layer.
                    if c.floor_splat.is_none()
                        && let Some(fb) = c.floor_blend.filter(|fb| fb.check().is_ok())
                    {
                        s = s.with_line(fb.mat, crate::world::FloorLine::edge(fb.angle, fb.offset, fb.width));
                    }
                    let sum = |k: usize| s.weights[k].iter().map(|&v| v as u32).sum::<u32>();
                    if s.line.is_some() {
                        // The line layer stays on top: `mat` takes the one corner layer.
                        (s.mats[0], s.weights[0]) = (mat, wts);
                    } else if s.layer_used(1) && s.mats[1] == mat {
                        s.weights[1] = wts;
                    } else if !s.layer_used(1) && (!s.layer_used(0) || s.mats[0] == mat) {
                        (s.mats[0], s.weights[0]) = (mat, wts);
                    } else {
                        // `mat` goes on top; of two other layers the lighter one is dropped.
                        if s.layer_used(1) && (s.mats[0] == mat || sum(0) <= sum(1)) {
                            (s.mats[0], s.weights[0]) = (s.mats[1], s.weights[1]);
                        }
                        (s.mats[1], s.weights[1]) = (mat, wts);
                    }
                    c.floor_splat = Some(s);
                    c.floor_blend = None;
                }
                if (c.floor_mat, c.floor_blend, c.floor_splat) != before {
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }

    /// Give every cell of `patch` the water surface `water` (`Cell::water`), or take it away with
    /// `None`: one call floods a lake at one level, and the shoreline appears where the terrain
    /// rises through the surface. Returns the number of cells changed, and 0 (changing nothing)
    /// for a patch that reaches past the builder or a surface that fails
    /// [`crate::world::WaterSurface::check`]. Include the shore cells; cells whose floor is wholly
    /// above the surface simply show no water.
    pub fn set_water(&mut self, patch: &Patch, water: Option<crate::world::WaterSurface>) -> usize {
        if patch.base as usize + patch.w as usize * patch.h as usize > self.cells.len()
            || water.is_some_and(|w| w.check().is_err())
        {
            return 0;
        }
        let mut changed = 0;
        for y in 0..patch.h {
            for x in 0..patch.w {
                let c = &mut self.cells[patch.at(x, y) as usize];
                if c.water != water {
                    c.water = water;
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Fit a water surface to every cell of `patch` from corner heights, for a stream that runs
    /// downhill or a pond that follows a slope: `heights` is laid out and fitted exactly as in
    /// [`Self::set_floor_heights`] (`(patch.w + 1) * (patch.h + 1)` absolute heights in cells,
    /// row-major from the south-west corner; neighbours agree at edge midpoints). `look` gives
    /// the material, clarity and ripple; its own plane is ignored. Checks everything before
    /// changing any cell: error for a wrong length, a non-finite height, a patch that reaches
    /// past the builder, or a `look` that fails its check.
    pub fn set_water_heights(
        &mut self,
        patch: &Patch,
        heights: &[f32],
        look: crate::world::WaterSurface,
    ) -> Result<(), String> {
        let planes = self.corner_planes("set_water_heights", patch, heights)?;
        look.check().map_err(|e| format!("set_water_heights: {e}"))?;
        for (id, plane) in planes {
            let mut w = look;
            w.plane = plane;
            self.cells[id as usize].water = Some(w);
        }
        Ok(())
    }

    /// Lay `patch`'s cells in texture space with its corner cell `(0, 0)` at `origin`: cell `(x, y)`
    /// gets corner `(origin.x, origin.y) + M (x, y)` (modulo 256) and the same turn and mirror.
    /// `Err` for `origin.turn > 3` or a patch outside this builder; nothing changes then.
    pub fn set_uv_origin(&mut self, patch: &Patch, origin: UvOrigin) -> Result<(), String> {
        origin.check()?;
        let (w, h) = (patch.w as usize, patch.h as usize);
        if patch.base as usize + w * h > self.cells.len() {
            return Err(format!(
                "set_uv_origin: the {}x{} patch from cell {} reaches past the builder's {} cells",
                patch.w,
                patch.h,
                patch.base,
                self.cells.len()
            ));
        }
        let m = origin.matrix_i32();
        for y in 0..patch.h {
            for x in 0..patch.w {
                let cx = origin.x as i32 + m[0][0] * x as i32 + m[0][1] * y as i32;
                let cy = origin.y as i32 + m[1][0] * x as i32 + m[1][1] * y as i32;
                self.cells[patch.at(x, y) as usize].uv_origin = UvOrigin {
                    x: cx.rem_euclid(256) as u8,
                    y: cy.rem_euclid(256) as u8,
                    turn: origin.turn,
                    mirror: origin.mirror,
                };
            }
        }
        Ok(())
    }

    /// Make `patch` continue the texture space of cell `from` across its edge `edge`, whose
    /// neighbour must be a cell of `patch`: every cell of `patch` gets the origin, turn and mirror
    /// under which texture coordinates are continuous across that link (through its turn and
    /// mirror). `Err` when the edge is not linked or its neighbour is not in `patch`.
    pub fn match_uv_origin(&mut self, from: CellId, edge: u8, patch: &Patch) -> Result<(), String> {
        if edge >= 4 {
            return Err(format!("match_uv_origin: edge {edge} is outside 0..4"));
        }
        let Some(from_cell) = self.cells.get(from as usize) else {
            return Err(format!("match_uv_origin: cell {from} is out of range ({} cells)", self.cells.len()));
        };
        let e = from_cell.edges[edge as usize];
        if !e.linked() {
            return Err(format!("match_uv_origin: cell {from} edge {edge} is not linked"));
        }
        if !patch.contains(e.to) {
            return Err(format!(
                "match_uv_origin: neighbour {} of cell {from} edge {edge} is not in patch {} ({}x{})",
                e.to, patch.base, patch.w, patch.h
            ));
        }
        let x = xf_of(edge, &e);
        let y = x.inverse();
        let o_f = from_cell.uv_origin;
        let mf = o_f.matrix();
        let mn = [
            [
                mf[0][0] * y.m[0][0] + mf[0][1] * y.m[1][0],
                mf[0][0] * y.m[0][1] + mf[0][1] * y.m[1][1],
            ],
            [
                mf[1][0] * y.m[0][0] + mf[1][1] * y.m[1][0],
                mf[1][0] * y.m[0][1] + mf[1][1] * y.m[1][1],
            ],
        ];
        let cn = [
            o_f.x as f32 + mf[0][0] * y.t[0] + mf[0][1] * y.t[1],
            o_f.y as f32 + mf[1][0] * y.t[0] + mf[1][1] * y.t[1],
        ];
        let (tx, ty) = patch.xy(e.to);
        let c0 = [
            cn[0] - (mn[0][0] * tx as f32 + mn[0][1] * ty as f32),
            cn[1] - (mn[1][0] * tx as f32 + mn[1][1] * ty as f32),
        ];
        let corner = [c0[0].round() as i32, c0[1].round() as i32];
        let m_i = [
            [mn[0][0].round() as i32, mn[0][1].round() as i32],
            [mn[1][0].round() as i32, mn[1][1].round() as i32],
        ];
        let origin = UvOrigin::from_parts(corner, m_i)
            .ok_or_else(|| format!("match_uv_origin: non-orthogonal link matrix {m_i:?}"))?;
        self.set_uv_origin(patch, origin)
    }

    /// Stitch `len` boundary cells of `pa` (`side_a`) to `pb` (`side_b`).
    #[allow(clippy::too_many_arguments)]
    pub fn seam(
        &mut self,
        pa: &Patch,
        side_a: u8,
        start_a: u32,
        pb: &Patch,
        side_b: u8,
        start_b: u32,
        len: u32,
        kind: EdgeKind,
        flip: bool,
        dz: f32,
    ) {
        for i in 0..len {
            let a = pa.side_cell(side_a, start_a + i);
            let j = if flip { start_b + i } else { start_b + len - 1 - i };
            let b = pb.side_cell(side_b, j);
            self.link_ex(a, side_a, b, side_b, kind, flip, dz);
        }
    }

    pub fn finish(self, meta: LevelMeta) -> World {
        World { cells: self.cells, meta, runtime_portals: Vec::new() }
    }

    pub fn snapshot(&self) -> World {
        World { cells: self.cells.clone(), meta: LevelMeta::default(), runtime_portals: Vec::new() }
    }
}

/// Rectangular grid of cells created by [`WorldBuilder::grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patch {
    pub base: CellId,
    pub w: u32,
    pub h: u32,
}

impl Patch {
    pub fn at(&self, x: u32, y: u32) -> CellId {
        debug_assert!(x < self.w && y < self.h);
        self.base + y * self.w + x
    }

    pub fn contains(&self, cell: CellId) -> bool {
        cell >= self.base && cell < self.base + self.w * self.h
    }

    pub fn xy(&self, cell: CellId) -> (u32, u32) {
        let i = cell - self.base;
        (i % self.w, i / self.w)
    }

    pub fn cells(&self) -> impl Iterator<Item = CellId> + use<> {
        self.base..self.base + self.w * self.h
    }

    pub fn side_len(&self, side: u8) -> u32 {
        if side.is_multiple_of(2) { self.h } else { self.w }
    }

    pub fn side_cell(&self, side: u8, i: u32) -> CellId {
        match side {
            0 => self.at(self.w - 1, i),
            1 => self.at(self.w - 1 - i, self.h - 1),
            2 => self.at(0, self.h - 1 - i),
            _ => self.at(i, 0),
        }
    }

    pub fn boundary(&self) -> Vec<(CellId, u8)> {
        let mut out = Vec::new();
        for side in 0..4u8 {
            for i in 0..self.side_len(side) {
                out.push((self.side_cell(side, i), side));
            }
        }
        out
    }
}

/// Unlinked perimeter wall edge exposed by a modular procedural set piece for stitching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub cell: CellId,
    pub edge: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorKind {
    Spawn,
    Showcase,
    Lair,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Anchor {
    pub kind: AnchorKind,
    pub pose: Pose,
    pub note: String,
}

/// Modular spatial set piece returned by procedural generators (`manifold-procgen`).
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub name: String,
    pub first: CellId,
    pub count: u32,
    pub ports: Vec<Port>,
    pub anchors: Vec<Anchor>,
}

/// Configuration passed into modular procedural set-piece generators.
#[derive(Clone, Debug, PartialEq)]
pub struct PieceParams {
    pub size: u32,
    pub twist: f32,
    pub zone: u8,
    pub floor_mat: u8,
    pub wall_mat: u8,
    pub ceil_mat: u8,
    pub ceil: f32,
}

impl Default for PieceParams {
    fn default() -> Self {
        Self {
            size: 3,
            twist: 0.5,
            zone: 0,
            floor_mat: mat::CARPET,
            wall_mat: mat::WALLPAPER,
            ceil_mat: mat::CEIL_TILE,
            ceil: CEIL,
        }
    }
}

impl PieceParams {
    pub fn apply(&self, builder: &mut WorldBuilder) {
        builder.template.zone = self.zone;
        builder.template.floor_mat = self.floor_mat;
        builder.template.wall_mat = self.wall_mat;
        builder.template.ceil_mat = self.ceil_mat;
        builder.template.floor = Plane::flat(0.0);
        builder.template.ceil = Plane::flat(self.ceil);
    }
}

pub type PieceFn = fn(&mut WorldBuilder, &mut Rng, &PieceParams) -> Piece;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::{can_walk, validate};

    #[test]
    fn link_one_way_converts_existing_two_way_link() {
        let mut b = WorldBuilder::new();
        let p = b.grid(2, 1);
        let c0 = p.at(0, 0);
        let c1 = p.at(1, 0);

        b.link_one_way(c0, 0, c1, 2, EdgeKind::Door, false, 0.0);

        assert!(!b.edge(c0, 0).no_return);
        assert!(b.edge(c1, 2).no_return);
        assert_eq!(b.edge(c0, 0).kind, EdgeKind::Door);
        assert_eq!(b.edge(c1, 2).kind, EdgeKind::Door);

        let world = b.finish(LevelMeta::default());
        let report = validate(&world);
        assert!(report.ok(), "unexpected validation errors: {:?}", report.errors);
        assert!(can_walk(&world, c0, 0));
        assert!(!can_walk(&world, c1, 2));
    }
}
