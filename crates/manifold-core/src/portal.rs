//! Runtime portals: glue two cell edges together while the game runs, and remove the gluing later.
//!
//! ```text
//! let h = world.glue_runtime((room_a, 0), (room_b, 2), EdgeKind::Door)?;
//! refresh(h.changed_cells());          // repack GPU cells, rebake lights
//! ...
//! let changed = world.unglue(h)?;      // restores every replaced edge exactly
//! refresh(&changed);
//! ```
//!
//! Gluing `(a, ea)` to `(b, eb)` replaces up to four edges: the two glued edges, and the far face
//! of each one's old neighbour (which is turned into a plain wall, so the old neighbour no longer
//! leads into the portal cell). The originals are saved in [`World::runtime_portals`].
//! [`World::glue_runtime_one_way`] opens a one-way portal the same way (a body may walk from
//! `from` into `to` but not back) and is removed with the same [`World::unglue`].
//!
//! Open portals never share an edge: [`World::glue_runtime`] refuses any edge already replaced by
//! another open portal, so portals can be removed in any order and each removal restores exactly
//! the edges it replaced. Edits made by other code to a portal's edges while it is open (for
//! example changing a door kind) are overwritten when the portal is removed.

use crate::solid::edge_floor_z;
use crate::visuals::EdgeVisuals;
use crate::world::{CellId, Edge, EdgeKind, World};
use serde::{Deserialize, Serialize};

/// Saved state of one open runtime portal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimePortal {
    /// First glued edge `(cell, edge)` (`from` of a one-way portal).
    pub a: (CellId, u8),
    /// Second glued edge `(cell, edge)` (`to` of a one-way portal, which is not always replaced).
    pub b: (CellId, u8),
    /// Original value of every edge slot the portal replaced, in the order they were saved.
    pub saved: Vec<(CellId, u8, Edge)>,
}

impl RuntimePortal {
    fn touches(&self, slot: (CellId, u8)) -> bool {
        self.saved.iter().any(|&(c, e, _)| (c, e) == slot)
    }

    fn cells(&self) -> Vec<CellId> {
        let mut v: Vec<CellId> = self.saved.iter().map(|&(c, _, _)| c).collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Handle to an open runtime portal, returned by [`World::glue_runtime`] and
/// [`World::glue_runtime_one_way`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GlueHandle {
    a: (CellId, u8),
    b: (CellId, u8),
    changed: Vec<CellId>,
}

impl GlueHandle {
    /// First glued edge `(cell, edge)`.
    pub fn a(&self) -> (CellId, u8) {
        self.a
    }

    /// Second glued edge `(cell, edge)`.
    pub fn b(&self) -> (CellId, u8) {
        self.b
    }

    /// Cells whose edges the glue changed (sorted, unique): repack them for the GPU and rebake
    /// their lighting.
    pub fn changed_cells(&self) -> &[CellId] {
        &self.changed
    }
}

/// How a glue request rewrites its two edges `a` and `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum GlueMode {
    /// Both edges are linked to each other; `b` gets `no_return` for a one-way portal.
    Both { no_return: bool },
    /// One-way portal into an edge that already leads elsewhere: only `a` is linked, `b` stays.
    FromOnly,
    /// One-way portal over an existing link between the two edges: both keep their link, `a`
    /// gets the new kind and `b` gets `no_return`.
    KeepLink,
}

/// The rule `validate` applies to two linked edges: the same slab, opening and exit-ness.
fn openings_match(x: EdgeKind, y: EdgeKind) -> bool {
    x.has_slab() == y.has_slab()
        && x.opening() == y.opening()
        && (x == EdgeKind::Exit) == (y == EdgeKind::Exit)
}

impl World {
    /// Glue edge `a = (cell, edge)` to edge `b = (cell, edge)` with an opening of `kind`.
    ///
    /// The gluing is ordinary (not mirrored), and its lift `dz` is computed from the two floor
    /// heights at the edge midpoints so the crossing is seamless. The old neighbours behind both
    /// edges get a plain wall on their side. Returns `Err` for a cell or edge out of range, an
    /// edge glued to itself, a `Wall` or `Exit` kind, or an edge already replaced by another open
    /// runtime portal (or that an open one-way portal arrives at).
    ///
    /// The two glued faces keep their current [`EdgeVisuals`]; use
    /// [`World::glue_runtime_with`] to give each mouth its own material or frame tint.
    pub fn glue_runtime(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
    ) -> Result<GlueHandle, String> {
        self.glue_impl(a, b, kind, None, false)
    }

    /// Like [`World::glue_runtime`], but sets the visuals of face `a` to `visuals_a` and of face
    /// `b` to `visuals_b` (for example an orange and a blue portal frame). [`World::unglue`]
    /// restores the previous visuals.
    pub fn glue_runtime_with(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
        visuals_a: EdgeVisuals,
        visuals_b: EdgeVisuals,
    ) -> Result<GlueHandle, String> {
        visuals_a.check()?;
        visuals_b.check()?;
        self.glue_impl(a, b, kind, Some((visuals_a, visuals_b)), false)
    }

    /// One-way runtime portal with an opening of `kind`: a body moved with
    /// [`crate::motion::try_move`] may walk from edge `from = (cell, edge)` into edge `to`, but
    /// not back (see [`crate::builder::WorldBuilder::link_one_way`]). `from` always leads to `to`
    /// and never gets [`Edge::no_return`]. What happens to `to` depends on what it is now:
    ///
    /// 1. A plain unlinked wall: it is linked back to `from` with [`Edge::no_return`] set, so
    ///    rays, light and sound see through and the arrival is seamless. Both edges are written
    ///    as by [`World::glue_runtime`] (not mirrored, lift from the floor heights), and the old
    ///    neighbour face behind `from` becomes a plain wall.
    /// 2. Linked elsewhere (also when it leads back to `from` while `from` leads elsewhere): it is
    ///    left unchanged ("the door behind you leads elsewhere") and not saved. Only `from` is
    ///    linked, and the old neighbour face behind `from` becomes a plain wall.
    /// 3. Glued to `from` both ways (an existing two-way opening made one-way): both edges keep
    ///    their link, mirror `flip` and lift, so their transforms still match; `from` gets `kind`
    ///    and loses any `no_return`, `to` gets `no_return`. Nothing is walled.
    ///
    /// In cases 2 and 3, `kind` must pair with `to`'s kind the way
    /// [`crate::validate::validate`] pairs linked edges (the same slab, opening and exit-ness).
    /// Returns `Err`, changing nothing, for that mismatch and for everything
    /// [`World::glue_runtime`] refuses; a `to` replaced by another open portal is refused in
    /// every case. Several case-2 portals may arrive at the same `to`, but while one is open no
    /// other portal may replace or wall that `to`. Remove the portal with [`World::unglue`],
    /// which restores every edge it changed.
    ///
    /// The changed faces keep their current [`EdgeVisuals`]; use
    /// [`World::glue_runtime_one_way_with`] to give the mouths their own look.
    pub fn glue_runtime_one_way(
        &mut self,
        from: (CellId, u8),
        to: (CellId, u8),
        kind: EdgeKind,
    ) -> Result<GlueHandle, String> {
        self.glue_impl(from, to, kind, None, true)
    }

    /// Like [`World::glue_runtime_one_way`], but sets the visuals of face `from` to
    /// `visuals_from` and, in case 1 only (`to` was a plain wall), of face `to` to `visuals_to`.
    /// In cases 2 and 3 `visuals_to` is not used and `to` keeps its look; it is still checked.
    /// [`World::unglue`] restores the previous visuals.
    pub fn glue_runtime_one_way_with(
        &mut self,
        from: (CellId, u8),
        to: (CellId, u8),
        kind: EdgeKind,
        visuals_from: EdgeVisuals,
        visuals_to: EdgeVisuals,
    ) -> Result<GlueHandle, String> {
        visuals_from.check()?;
        visuals_to.check()?;
        self.glue_impl(from, to, kind, Some((visuals_from, visuals_to)), true)
    }

    /// Shared body of the glue functions: `one_way` applies the rules of
    /// [`World::glue_runtime_one_way`], otherwise those of [`World::glue_runtime`].
    fn glue_impl(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
        visuals: Option<(EdgeVisuals, EdgeVisuals)>,
        one_way: bool,
    ) -> Result<GlueHandle, String> {
        let (func, names) = if one_way {
            ("glue_runtime_one_way", ["from", "to"])
        } else {
            ("glue_runtime", ["a", "b"])
        };
        for (name, (c, e)) in names.into_iter().zip([a, b]) {
            if (c as usize) >= self.len() {
                return Err(format!("{func}: {name} cell {c} is out of range (cells={})", self.len()));
            }
            if e > 3 {
                return Err(format!("{func}: {name} edge {e} is not 0..=3"));
            }
        }
        if a == b {
            return Err(format!("{func}: cannot glue edge {} of cell {} to itself", a.1, a.0));
        }
        if matches!(kind, EdgeKind::Wall | EdgeKind::Exit) {
            return Err(format!("{func}: kind {kind:?} cannot be used for a portal"));
        }

        let (edge_a, edge_b) = (self.cell(a.0).edges[a.1 as usize], self.cell(b.0).edges[b.1 as usize]);
        let mode = if !one_way || !edge_b.linked() {
            GlueMode::Both { no_return: one_way }
        } else if (edge_a.to, edge_a.to_edge) == b && (edge_b.to, edge_b.to_edge) == a {
            GlueMode::KeepLink
        } else {
            GlueMode::FromOnly
        };
        // `b` keeps its link, so `kind` must pair with it the way `validate` pairs linked edges.
        if matches!(mode, GlueMode::FromOnly | GlueMode::KeepLink) && !openings_match(kind, edge_b.kind) {
            return Err(format!(
                "{func}: kind {kind:?} does not match the {:?} opening of edge {} of cell {}, which keeps its link",
                edge_b.kind, b.1, b.0
            ));
        }

        // Slots to replace: the edges written here and the far faces of the current neighbours
        // of the edges that are relinked.
        let (mut slots, relinked) = match mode {
            GlueMode::Both { .. } => (vec![a, b], vec![a, b]),
            GlueMode::FromOnly => (vec![a], vec![a]),
            GlueMode::KeepLink => (vec![a, b], Vec::new()),
        };
        for (c, e) in relinked {
            let edge = self.cell(c).edges[e as usize];
            if edge.linked() && (edge.to as usize) < self.len() && edge.to_edge <= 3 {
                let far = self.cell(edge.to).edges[edge.to_edge as usize];
                let far_slot = (edge.to, edge.to_edge);
                if far.to == c && far.to_edge == e && !slots.contains(&far_slot) {
                    slots.push(far_slot);
                }
            }
        }
        // Open portals never share an edge: no slot replaced here may be one another open portal
        // replaced or arrives at (the `b` of a `FromOnly` portal is not saved). A `b` left
        // unchanged here only has to be free of replaced slots, so several one-way portals may
        // arrive at the same edge.
        let kept_b = (mode == GlueMode::FromOnly).then_some(b);
        for p in &self.runtime_portals {
            let clash = slots
                .iter()
                .copied()
                .find(|&s| p.touches(s) || p.b == s)
                .or(kept_b.filter(|&s| p.touches(s)));
            if let Some((c, e)) = clash {
                return Err(format!(
                    "{func}: edge {e} of cell {c} is already used by the open portal {:?} <-> {:?}",
                    p.a, p.b
                ));
            }
        }

        let saved: Vec<(CellId, u8, Edge)> = slots
            .iter()
            .map(|&(c, e)| (c, e, self.cell(c).edges[e as usize]))
            .collect();

        let dz = edge_floor_z(self.cell(b.0), b.1) - edge_floor_z(self.cell(a.0), a.1);
        for &(c, e) in slots.iter().filter(|&&s| s != a && s != b) {
            let far = &mut self.cell_mut(c).edges[e as usize];
            *far = Edge {
                decor: far.decor,
                decor_seed: far.decor_seed,
                visuals: far.visuals,
                ..Edge::WALL
            };
        }
        let (da, sa, mut va) = {
            let ea = &self.cell(a.0).edges[a.1 as usize];
            (ea.decor, ea.decor_seed, ea.visuals)
        };
        let (db, sb, mut vb) = {
            let eb = &self.cell(b.0).edges[b.1 as usize];
            (eb.decor, eb.decor_seed, eb.visuals)
        };
        if let Some((new_a, new_b)) = visuals {
            (va, vb) = (new_a, new_b);
        }
        if mode == GlueMode::KeepLink {
            // Rewriting one side of an existing link could give the two sides different
            // transforms (the link may be mirrored or have its own lift), so both keep it.
            let ea = &mut self.cell_mut(a.0).edges[a.1 as usize];
            ea.kind = kind;
            ea.visuals = va;
            ea.no_return = false;
            self.cell_mut(b.0).edges[b.1 as usize].no_return = true;
        } else {
            self.cell_mut(a.0).edges[a.1 as usize] = Edge {
                to: b.0,
                to_edge: b.1,
                flip: false,
                kind,
                dz,
                decor: da,
                decor_seed: sa,
                visuals: va,
                no_return: false,
            };
        }
        if let GlueMode::Both { no_return } = mode {
            self.cell_mut(b.0).edges[b.1 as usize] = Edge {
                to: a.0,
                to_edge: a.1,
                flip: false,
                kind,
                dz: -dz,
                decor: db,
                decor_seed: sb,
                visuals: vb,
                no_return,
            };
        }

        let portal = RuntimePortal { a, b, saved };
        let changed = portal.cells();
        self.runtime_portals.push(portal);
        Ok(GlueHandle { a, b, changed })
    }

    /// Remove the runtime portal behind `handle`, restoring every edge it replaced exactly.
    /// Returns the cells whose edges changed. Returns `Err` if no such portal is open (for
    /// example a handle that was already used).
    pub fn unglue(&mut self, handle: GlueHandle) -> Result<Vec<CellId>, String> {
        let Some(idx) = self
            .runtime_portals
            .iter()
            .position(|p| p.a == handle.a && p.b == handle.b)
        else {
            return Err(format!(
                "unglue: no open runtime portal {:?} <-> {:?}",
                handle.a, handle.b
            ));
        };
        let portal = self.runtime_portals.remove(idx);
        for &(c, e, edge) in portal.saved.iter().rev() {
            self.cell_mut(c).edges[e as usize] = edge;
        }
        Ok(portal.cells())
    }

    /// True if `(cell, edge)` is currently replaced by an open runtime portal.
    pub fn is_runtime_portal_edge(&self, cell: CellId, edge: u8) -> bool {
        self.runtime_portals.iter().any(|p| p.touches((cell, edge)))
    }
}

