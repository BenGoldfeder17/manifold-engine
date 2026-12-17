//! NPCs against rigid bodies: bodies with [`RigidBody::blocks_npcs`] stop walking and hovering
//! NPCs, the way [`PhysicsWorld::separate_player_from_bodies`] stops the player.
//!
//! An NPC moves against cell geometry first (`manifold_core::motion::try_move`) and is then
//! pushed out of every blocking body it overlaps; the caller learns which body was in its way.

use crate::rigid::{
    BodyId, ColliderShape, PhysicsWorld, RigidBody, circle_box_contact_xy, player_body_reach, player_body_steps,
};
use manifold_core::motion::{Body as MotionBody, try_move};
use manifold_core::topo::{Xf, pass_link, pass_sight, unfold, unfold_within};
use manifold_core::world::{CellId, Pose, World};

/// The bodies that stop NPCs ([`RigidBody::blocks_npcs`]), gathered once
/// ([`PhysicsWorld::npc_blockers`]) for the NPC tests of one step, so that each NPC looks only
/// at the bodies in the cells around it instead of at every body of the level.
///
/// It describes the physics world it was made from as it was then: make a new one after bodies
/// were added, removed, moved to another cell or had their flag changed (a stale one never
/// reports a body that no longer blocks, but can miss one that newly does).
#[derive(Clone, Debug, Default)]
pub struct NpcBlockers {
    /// Cell, index in `PhysicsWorld::bodies` and id of each blocking body, sorted.
    entries: Vec<(CellId, u32, BodyId)>,
    /// The blocking body whose footprint reaches furthest: it sets how many portal steps around
    /// an NPC are looked at.
    widest: Option<ColliderShape>,
}

impl NpcBlockers {
    /// Whether no body stops NPCs (nothing is tested then).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many bodies stop NPCs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether a blocking body has its centre in `cell`.
    fn in_cell(&self, cell: CellId) -> bool {
        self.entries.binary_search_by_key(&cell, |e| e.0).is_ok()
    }
}

/// Longest sub-step of [`PhysicsWorld::sweep_npc_against_bodies`] for an NPC of `radius`: half
/// the radius, so the centre of an NPC that starts outside a body is still outside it when the
/// overlap is resolved (the push then points back to the side it came from), however thin the
/// body. At least 0.025 cells, half the smallest radius an NPC spawns with (0.05), so a radius
/// a game sets below that can still pass a body thinner than the difference. `None` for a
/// radius that is not finite.
fn sweep_sub_step(radius: f32) -> Option<f32> {
    radius.is_finite().then(|| (radius.abs() * 0.5).max(0.025))
}

/// Longest step (cells) [`PhysicsWorld::sweep_npc_against_bodies`] retraces; a longer one is a
/// teleport, not a walk.
const MAX_SWEEP: f32 = 1.5;

/// Most cells [`PhysicsWorld::sweep_npc_against_bodies`] unfolds round an NPC to find where its
/// step went and whether a blocking body stands near the way; when the flood is cut short the
/// step is retraced anyway.
const SWEEP_CELLS: usize = 128;

/// What [`PhysicsWorld::separate_npc_from_bodies`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpcSeparation {
    /// The pose after the push (the given pose when nothing was in the way).
    pub pose: Pose,
    /// The body the NPC overlapped most deeply, when it overlapped any.
    pub blocked_by: Option<BodyId>,
    /// The portal crossing of the push (`Xf::IDENTITY` when it stayed in its chart): map
    /// headings the caller keeps in the NPC's chart with `xf.yaw(..)`. `pose.yaw` and
    /// `pose.mirror` are already carried.
    pub xf: Xf,
}

impl PhysicsWorld {
    /// Set [`RigidBody::blocks_npcs`] of body `id`. Returns `false` when there is no such body.
    pub fn set_body_blocks_npcs(&mut self, id: BodyId, on: bool) -> bool {
        match self.body_mut(id) {
            Some(b) => {
                b.blocks_npcs = on;
                true
            }
            None => false,
        }
    }

    /// Whether any body stops NPCs ([`RigidBody::blocks_npcs`]; debris never does).
    pub fn any_body_blocks_npcs(&self) -> bool {
        self.bodies.iter().any(|b| b.blocks_npcs && !b.is_debris)
    }

    /// Whether `b` is a body an NPC whose own hitbox is `own_body` is stopped by.
    fn stops_npc(&self, b: &RigidBody, own_body: Option<BodyId>) -> bool {
        b.blocks_npcs && !b.is_debris && Some(b.id) != own_body && Some(b.id) != self.carried_body
    }

    /// Push an NPC's cylinder (`radius`, `height`, feet at absolute height `z` in `pose.cell`'s
    /// chart) out of every body with [`RigidBody::blocks_npcs`] it overlaps, sliding along walls
    /// and through portals with [`try_move`] as body `walk` (the body the NPC walks with).
    ///
    /// A box blocks its footprint turned with the body ([`circle_box_contact_xy`]); spheres and
    /// cylinders block a circle. A body is passed only by an NPC wholly above it (feet at or
    /// above its top) or wholly below it: unlike the player, an NPC does not step onto low
    /// bodies. Debris, the carried body and `own_body` (the NPC's own hitbox) never block.
    /// Bodies within two portal steps of the NPC's cell are looked at, and further when a
    /// blocking body's footprint reaches that far (up to eight steps), as for the player.
    ///
    /// This looks at the NPC's place only, so a step longer than the NPC's radius can carry it
    /// past a thin body unseen: for an NPC that moved, use
    /// [`PhysicsWorld::sweep_npc_against_bodies`]. It also gathers the blocking bodies on every
    /// call; with many NPCs gather them once ([`PhysicsWorld::npc_blockers`]) and call
    /// [`PhysicsWorld::separate_npc_from_blockers`].
    ///
    /// Only the push out of the bodies happens here: the part of the NPC's step along a body's
    /// face is kept, so an NPC walking at an angle slides along a wall, and one walking straight
    /// at it stays in front of it.
    #[allow(clippy::too_many_arguments)]
    pub fn separate_npc_from_bodies(
        &self,
        world: &World,
        pose: Pose,
        z: f32,
        radius: f32,
        height: f32,
        walk: MotionBody,
        own_body: Option<BodyId>,
    ) -> NpcSeparation {
        self.separate_npc_from_blockers(world, &self.npc_blockers(), pose, z, radius, height, walk, own_body)
    }

    /// The bodies that stop NPCs now, for [`PhysicsWorld::separate_npc_from_blockers`] and
    /// [`PhysicsWorld::sweep_npc_against_bodies`]. One pass over the bodies; without a blocking
    /// body nothing is allocated.
    pub fn npc_blockers(&self) -> NpcBlockers {
        let mut out = NpcBlockers::default();
        let mut widest_reach = f32::NEG_INFINITY;
        for (i, b) in self.bodies.iter().enumerate() {
            if !b.blocks_npcs || b.is_debris {
                continue;
            }
            out.entries.push((b.pose.cell, i as u32, b.id));
            let reach = player_body_reach(&b.shape, 0.0);
            if reach > widest_reach {
                widest_reach = reach;
                out.widest = Some(b.shape);
            }
        }
        out.entries.sort_unstable();
        out
    }

    /// [`PhysicsWorld::separate_npc_from_bodies`] with the blocking bodies gathered beforehand
    /// (`blockers`, from [`PhysicsWorld::npc_blockers`] of this physics world): the cost is the
    /// cells around the NPC and the blocking bodies standing in them, not every body.
    #[allow(clippy::too_many_arguments)]
    pub fn separate_npc_from_blockers(
        &self,
        world: &World,
        blockers: &NpcBlockers,
        pose: Pose,
        z: f32,
        radius: f32,
        height: f32,
        walk: MotionBody,
        own_body: Option<BodyId>,
    ) -> NpcSeparation {
        let unmoved = NpcSeparation { pose, blocked_by: None, xf: Xf::IDENTITY };
        if blockers.is_empty() || (pose.cell as usize) >= world.len() {
            return unmoved;
        }
        let depth = blockers.widest.map_or(2, |shape| player_body_steps(&shape, radius));
        let unfolded = if depth > 2 {
            let d = depth as usize;
            unfold(world, pose.cell, depth, 2 * d * (d + 1) + 1, pass_sight)
        } else {
            // 1 + 4 + 12: every distinct cell two portal steps can reach.
            unfold(world, pose.cell, 2, 17, pass_sight)
        };
        let mut push = [0.0f32; 2];
        // The deepest overlap; of equally deep ones the body added first.
        let mut deepest: Option<(BodyId, u32, f32)> = None;
        // `unfold` lists each cell once; the blockers of a cell are one run of the sorted list.
        let candidates = unfolded.iter().flat_map(|u| {
            let first = blockers.entries.partition_point(|e| e.0 < u.cell);
            blockers.entries[first..].iter().take_while(move |e| e.0 == u.cell).map(move |e| (u, e))
        });
        for (u, &(_, index, id)) in candidates {
            // A body that left its place since `blockers` was made is skipped.
            let Some(b) = self.bodies.get(index as usize).filter(|b| b.id == id && b.pose.cell == u.cell) else {
                continue;
            };
            if !self.stops_npc(b, own_body) || u.depth > player_body_steps(&b.shape, radius) {
                continue;
            }
            let b_xy = u.to_root.point([b.pose.x, b.pose.y]);
            let b_z = b.z + u.to_root.dz;
            // Flying over it or passing underneath it.
            if z >= b_z + b.shape.height() || z + height <= b_z {
                continue;
            }
            let (n, pen) = if let ColliderShape::Box { half_extents } = b.shape {
                let Some(contact) = circle_box_contact_xy(
                    [pose.x, pose.y],
                    radius,
                    b_xy,
                    u.to_root.yaw(b.pose.yaw),
                    [half_extents[0], half_extents[1]],
                ) else {
                    continue;
                };
                contact
            } else {
                let dx = pose.x - b_xy[0];
                let dy = pose.y - b_xy[1];
                let min_d = radius + b.shape.radius_xy();
                let d2 = dx * dx + dy * dy;
                if d2 >= min_d * min_d {
                    continue;
                }
                let dist = d2.sqrt();
                let n = if dist > 1e-4 { [dx / dist, dy / dist] } else { [-pose.yaw.cos(), -pose.yaw.sin()] };
                (n, min_d - dist)
            };
            if !pen.is_finite() || pen <= 1e-6 {
                continue;
            }
            push[0] += n[0] * pen;
            push[1] += n[1] * pen;
            if deepest.is_none_or(|(_, i, d)| pen > d || (pen == d && index < i)) {
                deepest = Some((b.id, index, pen));
            }
        }
        let Some((blocker, _, _)) = deepest else {
            return unmoved;
        };
        let mut out = NpcSeparation { pose, blocked_by: Some(blocker), xf: Xf::IDENTITY };
        if push[0].abs() < 1e-6 && push[1].abs() < 1e-6 {
            // Pinched between bodies whose pushes cancel: it stays where it is.
            return out;
        }
        let mv = try_move(world, pose.cell, [pose.x, pose.y], push, walk);
        out.pose.cell = mv.cell;
        out.pose.x = mv.p[0];
        out.pose.y = mv.p[1];
        out.pose.yaw = mv.xf.yaw(pose.yaw);
        out.pose.mirror ^= mv.xf.mirror;
        out.xf = mv.xf;
        out
    }

    /// [`PhysicsWorld::separate_npc_from_blockers`] for an NPC that moved this step from `from`
    /// to `to`: a step longer than half the NPC's radius (at least 0.025 cells) is retraced
    /// along a straight line in pieces of at most that length, each resolved against the bodies,
    /// so that a fast NPC or a long frame (the session steps up to 0.1 s at once) cannot carry
    /// it through a body, however thin. `z` is the feet height at `to`.
    ///
    /// The step is taken to be the shortest way from `from` to `to` through the portals around
    /// (a cell glued to itself included). A shorter step, a step that touches no body on the
    /// way, and a move that is not a walk (`to` more than 1.5 cells from `from`) are resolved at
    /// `to` alone, exactly like `separate_npc_from_blockers`. Otherwise the NPC ends where the
    /// retraced walk does (pushed out of the bodies, the part of each piece along a face kept)
    /// and `blocked_by` is the body it met last on the way. `xf` maps headings from `to`'s chart
    /// into the returned pose's chart.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_npc_against_bodies(
        &self,
        world: &World,
        blockers: &NpcBlockers,
        from: Pose,
        to: Pose,
        z: f32,
        radius: f32,
        height: f32,
        walk: MotionBody,
        own_body: Option<BodyId>,
    ) -> NpcSeparation {
        let at_end = |pw: &Self| pw.separate_npc_from_blockers(world, blockers, to, z, radius, height, walk, own_body);
        if blockers.is_empty() || (from.cell as usize) >= world.len() || (to.cell as usize) >= world.len() {
            return at_end(self);
        }
        let Some(sub) = sweep_sub_step(radius) else {
            return at_end(self);
        };
        let direct = [to.x - from.x, to.y - from.y];
        if from.cell == to.cell && direct[0].hypot(direct[1]) <= sub {
            // The common case, a short step inside one cell: nothing to retrace.
            return at_end(self);
        }
        // Every place within a walk of `from` where the centre of a blocking body that the walk
        // can touch may stand: the widest body's footprint plus the NPC's radius beyond it.
        let reach = blockers.widest.map_or(f32::INFINITY, |shape| player_body_reach(&shape, radius));
        let around = unfold_within(world, from.cell, [from.x, from.y], MAX_SWEEP + reach, SWEEP_CELLS, pass_link);
        let near = around.len() >= SWEEP_CELLS || around.iter().any(|u| blockers.in_cell(u.cell));
        if !near {
            // No body that stops NPCs stands near the way.
            return at_end(self);
        }
        // `to` in `from`'s chart: of the places `to`'s cell appears within reach of `from`
        // (through any portals, a cell glued to itself or a loop of cells included), the one
        // that makes the shortest step.
        let mut best: Option<(Xf, [f32; 2], f32)> = None;
        for u in around {
            if u.cell != to.cell {
                continue;
            }
            let p = u.to_root.point([to.x, to.y]);
            let step = [p[0] - from.x, p[1] - from.y];
            let len = step[0].hypot(step[1]);
            if len.is_finite() && best.is_none_or(|(_, _, l)| len < l) {
                best = Some((u.to_root, step, len));
            }
        }
        let Some((to_from, step, len)) = best else {
            return at_end(self);
        };
        if len <= sub || len > MAX_SWEEP {
            return at_end(self);
        }
        let pieces = (len / sub).ceil().max(1.0);
        let mut piece = [step[0] / pieces, step[1] / pieces];
        let mut at = from;
        // From `from`'s chart to the chart of `at`.
        let mut carried = Xf::IDENTITY;
        let mut met = None;
        for _ in 0..pieces as u32 {
            let mv = try_move(world, at.cell, [at.x, at.y], piece, walk);
            at.cell = mv.cell;
            at.x = mv.p[0];
            at.y = mv.p[1];
            piece = mv.xf.dir(piece);
            carried = carried.then(&mv.xf);
            let sep = self.separate_npc_from_blockers(world, blockers, at, z, radius, height, walk, own_body);
            if sep.blocked_by.is_some() {
                met = sep.blocked_by;
                at.cell = sep.pose.cell;
                at.x = sep.pose.x;
                at.y = sep.pose.y;
                piece = sep.xf.dir(piece);
                carried = carried.then(&sep.xf);
            }
        }
        if met.is_none() {
            // Nothing in the way: the step stands as it was taken.
            return at_end(self);
        }
        let xf = to_from.then(&carried);
        at.yaw = xf.yaw(to.yaw);
        at.mirror = to.mirror ^ xf.mirror;
        NpcSeparation { pose: at, blocked_by: met, xf }
    }
}
