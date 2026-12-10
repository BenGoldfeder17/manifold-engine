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
    /// First glued edge `(cell, edge)`.
    pub a: (CellId, u8),
    /// Second glued edge `(cell, edge)`.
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

/// Handle to an open runtime portal, returned by [`World::glue_runtime`].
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

impl World {
    /// Glue edge `a = (cell, edge)` to edge `b = (cell, edge)` with an opening of `kind`.
    ///
    /// The gluing is ordinary (not mirrored), and its lift `dz` is computed from the two floor
    /// heights at the edge midpoints so the crossing is seamless. The old neighbours behind both
    /// edges get a plain wall on their side. Returns `Err` for a cell or edge out of range, an
    /// edge glued to itself, a `Wall` or `Exit` kind, or an edge already replaced by another open
    /// runtime portal.
    ///
    /// The two glued faces keep their current [`EdgeVisuals`]; use
    /// [`World::glue_runtime_with`] to give each mouth its own material or frame tint.
    pub fn glue_runtime(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
    ) -> Result<GlueHandle, String> {
        self.glue_impl(a, b, kind, None)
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
        self.glue_impl(a, b, kind, Some((visuals_a, visuals_b)))
    }

    fn glue_impl(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
        visuals: Option<(EdgeVisuals, EdgeVisuals)>,
    ) -> Result<GlueHandle, String> {
        for (name, (c, e)) in [("a", a), ("b", b)] {
            if (c as usize) >= self.len() {
                return Err(format!("glue_runtime: {name} cell {c} is out of range (cells={})", self.len()));
            }
            if e > 3 {
                return Err(format!("glue_runtime: {name} edge {e} is not 0..=3"));
            }
        }
        if a == b {
            return Err(format!("glue_runtime: cannot glue edge {} of cell {} to itself", a.1, a.0));
        }
        if matches!(kind, EdgeKind::Wall | EdgeKind::Exit) {
            return Err(format!("glue_runtime: kind {kind:?} cannot be used for a portal"));
        }

        // Slots to replace: the two glued edges and the far faces of their current neighbours.
        let mut slots = vec![a, b];
        for (c, e) in [a, b] {
            let edge = self.cell(c).edges[e as usize];
            if edge.linked() && (edge.to as usize) < self.len() && edge.to_edge <= 3 {
                let far = self.cell(edge.to).edges[edge.to_edge as usize];
                let far_slot = (edge.to, edge.to_edge);
                if far.to == c && far.to_edge == e && !slots.contains(&far_slot) {
                    slots.push(far_slot);
                }
            }
        }
        for p in &self.runtime_portals {
            if let Some(&(c, e)) = slots.iter().find(|&&s| p.touches(s)) {
                return Err(format!(
                    "glue_runtime: edge {e} of cell {c} is already used by the open portal {:?} <-> {:?}",
                    p.a, p.b
                ));
            }
        }

        let saved: Vec<(CellId, u8, Edge)> = slots
            .iter()
            .map(|&(c, e)| (c, e, self.cell(c).edges[e as usize]))
            .collect();

        let dz = edge_floor_z(self.cell(b.0), b.1) - edge_floor_z(self.cell(a.0), a.1);
        for &(c, e) in &slots[2..] {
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
        self.cell_mut(b.0).edges[b.1 as usize] = Edge {
            to: a.0,
            to_edge: a.1,
            flip: false,
            kind,
            dz: -dz,
            decor: db,
            decor_seed: sb,
            visuals: vb,
            no_return: false,
        };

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

