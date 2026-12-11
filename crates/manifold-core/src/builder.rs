//! Ergonomic builders for both Euclidean rooms/arenas and Non-Euclidean portal manifolds.

use crate::consts::{CEIL, mat};
use crate::rng::Rng;
use crate::topo::vertex_ring;
use crate::world::{Cell, CellId, Edge, EdgeKind, LevelMeta, Light, NO_CELL, Plane, Pose, World};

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
    pub fn link_ex(
        &mut self,
        a: CellId,
        ea: u8,
        b: CellId,
        eb: u8,
        kind: EdgeKind,
        flip: bool,
        dz: f32,
    ) {
        assert!(
            !(a == b && ea == eb && dz != 0.0),
            "cannot glue an edge to itself with nonzero lift dz={dz}"
        );
        self.unlink(a, ea);
        self.unlink(b, eb);
        let (da, sa) = (self.edge(a, ea).decor, self.edge(a, ea).decor_seed);
        let va = self.edge(a, ea).visuals;
        let (db, sb) = (self.edge(b, eb).decor, self.edge(b, eb).decor_seed);
        let vb = self.edge(b, eb).visuals;
        self.cells[a as usize].edges[ea as usize] = Edge {
            to: b,
            to_edge: eb,
            flip,
            kind,
            dz,
            decor: da,
            decor_seed: sa,
            visuals: va,
            no_return: false,
        };
        self.cells[b as usize].edges[eb as usize] = Edge {
            to: a,
            to_edge: ea,
            flip,
            kind,
            dz: -dz,
            decor: db,
            decor_seed: sb,
            visuals: vb,
            no_return: false,
        };
        let rec = crate::consts::flag::OPEN_BOUNDARY_EDGE0;
        self.cells[a as usize].flags &= !(rec << ea);
        self.cells[b as usize].flags &= !(rec << eb);
    }

    /// Directed one-way portal: a body may walk from `a`'s edge `ea` into `b`'s edge `eb`, but not back.
    ///
    /// - If `b`'s edge is unlinked, it is linked back to `a` with [`Edge::no_return`] set, so rays,
    ///   light and sound still see through the doorway and the arrival is seamless, but walking
    ///   back is refused.
    /// - If `b`'s edge already leads somewhere else, it is left unchanged ("the door behind you
    ///   leads elsewhere"). Its kind must then match `kind`, or `validate` reports a mismatch.
    ///
    /// Like [`WorldBuilder::link_ex`], it clears the open-sky world-edge record of each edge it
    /// links.
    #[allow(clippy::too_many_arguments)]
    pub fn link_one_way(
        &mut self,
        a: CellId,
        ea: u8,
        b: CellId,
        eb: u8,
        kind: EdgeKind,
        flip: bool,
        dz: f32,
    ) {
        if !self.edge(b, eb).linked() && !(a == b && ea == eb) {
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
        self.cells[a as usize].edges[ea as usize] = Edge {
            to: b,
            to_edge: eb,
            flip,
            kind,
            dz,
            decor: da,
            decor_seed: sa,
            visuals: va,
            no_return: false,
        };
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
            let j = if flip {
                start_b + i
            } else {
                start_b + len - 1 - i
            };
            let b = pb.side_cell(side_b, j);
            self.link_ex(a, side_a, b, side_b, kind, flip, dz);
        }
    }

    pub fn finish(self, meta: LevelMeta) -> World {
        World {
            cells: self.cells,
            meta,
            runtime_portals: Vec::new(),
        }
    }

    pub fn snapshot(&self) -> World {
        World {
            cells: self.cells.clone(),
            meta: LevelMeta::default(),
            runtime_portals: Vec::new(),
        }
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
