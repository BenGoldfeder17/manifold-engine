//! Spatial queries over the rigid bodies of a [`PhysicsWorld`], for game code: which bodies does
//! a circle or a turned box overlap (zombies, building-placement checks, melee sweeps), how far
//! to push a circle out of them, and ray casts ([`PhysicsWorld::cast_ray_with`]: arrows, melee
//! rays) that look only at the bodies that reach into the cells the ray walks.
//!
//! A game registers its obstacles as bodies ([`RigidBody::static_hitbox`] costs nothing in the
//! solver; `tag` labels them, `blocks_player = false` lets the player through) and asks here,
//! instead of keeping its own grid in step with the physics world by hand.
//!
//! Everything is portal-aware in the way the player's own body tests are: the cells around the
//! query cell are unfolded through see-through edges into the query cell's chart, so a body one
//! cell over is met across a plain, turned, mirrored or lifted link alike. A cell that lands on
//! the square of a nearer one is left out (see [`OverlapQuery::max_steps`]), so a one-way link
//! that folds another room onto the query cell does not bring that room's bodies in.
//!
//! Limits: a body is found from at most [`MAX_PLAYER_BODY_STEPS`] portal steps of its centre's
//! cell; in the overlap queries spheres and cylinders are circles and boxes are their turned
//! footprint (heights are compared only through [`OverlapQuery::z_range`]). Rays test the
//! shapes in 3D, as [`PhysicsWorld::cast_ray`] does: a box is its turned footprint from `z` to its
//! top, a cylinder a circle over its height, a sphere a ball; colliders are never tilted.

use crate::broadphase::CellBuckets;
use crate::rigid::{
    BodyId, ColliderShape, MAX_PLAYER_BODY_STEPS, PhysicsRayHit, PhysicsWorld, RigidBody, circle_box_contact_xy,
    player_body_reach, reach_steps, unfold_steps,
};
use manifold_core::topo::{Unfolded, Xf};
use manifold_core::world::{CellId, World};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::ControlFlow;

/// The bodies of a body list grouped by cell: a snapshot taken by [`BodyIndex::build`] (or
/// [`PhysicsWorld::body_index`]) that makes each query cost only the bodies near it.
///
/// It goes stale when bodies are added, removed, reordered or change cell: rebuild it after
/// [`PhysicsWorld::step`] and after moving bodies yourself (building is one sort of the list).
/// A stale index never gives a wrong contact: a query skips a listed body that is no longer in
/// the cell it was listed under, so a body that changed cell since the build is missed until
/// the index is rebuilt. Moving a body inside its cell needs no rebuild.
#[derive(Clone, Debug, Default)]
pub struct BodyIndex {
    buckets: CellBuckets,
    /// Largest finite footprint reach of a listed body (half diagonal of a box, radius of a
    /// circle): decides how many portal steps a query unfolds.
    max_footprint: f32,
}

impl BodyIndex {
    /// Index `bodies` (usually `&physics.bodies`).
    pub fn build(bodies: &[RigidBody]) -> Self {
        let max_footprint = bodies.iter().map(|b| player_body_reach(&b.shape, 0.0)).fold(0.0f32, f32::max);
        Self { buckets: CellBuckets::build(bodies), max_footprint }
    }

    /// Indices into the indexed body list of the bodies whose centre was in `cell`, ascending.
    pub fn in_cell(&self, cell: CellId) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.buckets.in_cell(cell)
    }

    /// Number of bodies indexed.
    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.len() == 0
    }

    pub(crate) fn keys_in(&self, cell: CellId) -> &[u64] {
        self.buckets.keys_in(cell)
    }

    /// Largest footprint reach of an indexed body (see the field).
    pub(crate) fn max_footprint(&self) -> f32 {
        self.max_footprint
    }

    pub(crate) fn body_of(key: u64) -> usize {
        CellBuckets::index_of(key)
    }
}

/// One body a query shape overlaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyOverlap {
    pub body_id: BodyId,
    /// Index of the body in [`PhysicsWorld::bodies`].
    pub index: usize,
    /// Unit direction from the body to the query shape, in the query cell's chart.
    pub normal: [f32; 2],
    /// How far to move the query shape along `normal` to separate the two.
    pub depth: f32,
    /// Maps the body's own chart into the query cell's chart (identity for a body in the query
    /// cell): `to_query.point([body.pose.x, body.pose.y])` is where the body is for the query.
    pub to_query: Xf,
}

/// Options of the overlap queries. `OverlapQuery::default()` looks at every non-debris body at
/// any height; change it with the `with_*` methods.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct OverlapQuery {
    /// Only bodies whose vertical extent `[z, z + height]` overlaps `(low, high)`, both in the
    /// query cell's chart (lifted seams are accounted for). `None` = any height. Either bound
    /// may be infinite (`(z, f32::INFINITY)` = everything reaching above `z`); a NaN bound
    /// matches nothing.
    pub z_range: Option<(f32, f32)>,
    /// Also report shatter debris (`RigidBody::is_debris`). Off by default.
    pub include_debris: bool,
    /// Cap on the see-through portal steps from the query cell within which bodies are looked
    /// for. `None` = as many as the query shape and the largest indexed body need (two for
    /// shapes and bodies up to a cell across), never more than [`MAX_PLAYER_BODY_STEPS`]; `0`
    /// looks in the query cell only.
    ///
    /// A cell that lands on the square of a cell fewer steps out is not looked in: it is another
    /// place that a one-way or overwritten link (from two steps out) or a loop round a corner
    /// where more than four cells meet (from three) folds onto a nearer one, and its bodies are
    /// not where it lands. Such a cell is left out whole, so a body standing in it is missed
    /// also where it really pokes through a door into a cell next to the query cell: with A's
    /// east door leading one way into B's west side and B's west side leading on to D, a post
    /// in D close enough to that door to reach into B is not met by a shape in A that reaches
    /// over A's east edge into B, only by queries in B (rays are not affected: they look again
    /// from each cell they enter). Keep bodies behind the arrival side of a one-way door further
    /// from it than their own reach. What remains round a corner where more than four cells
    /// meet: two cells two or more steps out can land on one square beside it and both are
    /// looked in, and a cell that only touches the corner can be left out; positions across
    /// that corner are approximate. A cap of 1 rules both out.
    pub max_steps: Option<u32>,
}

impl OverlapQuery {
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`OverlapQuery::z_range`].
    pub fn with_z_range(mut self, low: f32, high: f32) -> Self {
        self.z_range = Some((low, high));
        self
    }

    /// See [`OverlapQuery::include_debris`].
    pub fn with_debris(mut self, include: bool) -> Self {
        self.include_debris = include;
        self
    }

    /// See [`OverlapQuery::max_steps`].
    pub fn with_max_steps(mut self, steps: u32) -> Self {
        self.max_steps = Some(steps);
        self
    }
}

/// Contact of two box footprints in one chart (centres `ca` / `cb`, half sizes `half_a` /
/// `half_b` along and across `yaw_a` / `yaw_b`): `Some((normal, depth))` when they overlap, with
/// `normal` the unit direction from box `a` to box `b` along the axis of least overlap and
/// `depth` the distance to move `b` along it to separate them. Boxes that only touch do not
/// overlap. Non-finite input gives `None`; negative half sizes are taken as their absolute
/// value.
pub fn box_box_contact_xy(
    ca: [f32; 2],
    yaw_a: f32,
    half_a: [f32; 2],
    cb: [f32; 2],
    yaw_b: f32,
    half_b: [f32; 2],
) -> Option<([f32; 2], f32)> {
    let inputs = [
        ca[0], ca[1], yaw_a, half_a[0], half_a[1], cb[0], cb[1], yaw_b, half_b[0], half_b[1],
    ];
    if inputs.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (sa, coa) = yaw_a.sin_cos();
    let (sb, cob) = yaw_b.sin_cos();
    let axes_a = [[coa, sa], [-sa, coa]];
    let axes_b = [[cob, sb], [-sb, cob]];
    let (ha, hb) = ([half_a[0].abs(), half_a[1].abs()], [half_b[0].abs(), half_b[1].abs()]);
    let d = [cb[0] - ca[0], cb[1] - ca[1]];
    let dot = |u: [f32; 2], v: [f32; 2]| u[0] * v[0] + u[1] * v[1];
    let mut best: Option<([f32; 2], f32)> = None;
    for axis in axes_a.into_iter().chain(axes_b) {
        let ra = ha[0] * dot(axis, axes_a[0]).abs() + ha[1] * dot(axis, axes_a[1]).abs();
        let rb = hb[0] * dot(axis, axes_b[0]).abs() + hb[1] * dot(axis, axes_b[1]).abs();
        let along = dot(d, axis);
        let overlap = ra + rb - along.abs();
        if overlap <= 0.0 {
            return None;
        }
        if best.is_none_or(|(_, least)| overlap < least) {
            let n = if along < 0.0 { [-axis[0], -axis[1]] } else { axis };
            best = Some((n, overlap));
        }
    }
    best
}

/// The shape of an overlap query, in the query cell's chart.
#[derive(Clone, Copy)]
enum Probe {
    Circle { center: [f32; 2], radius: f32 },
    Box { center: [f32; 2], yaw: f32, half: [f32; 2] },
}

impl Probe {
    fn is_valid(&self) -> bool {
        match *self {
            Probe::Circle { center, radius } => center[0].is_finite() && center[1].is_finite() && radius.is_finite(),
            Probe::Box { center, yaw, half } => {
                [center[0], center[1], yaw, half[0], half[1]].iter().all(|v| v.is_finite())
            }
        }
    }

    /// How far the shape reaches from its centre.
    fn reach(&self) -> f32 {
        match *self {
            Probe::Circle { radius, .. } => radius.abs(),
            Probe::Box { half, .. } => half[0].hypot(half[1]),
        }
    }

    /// Contact with a body footprint at `at` turned to `yaw` (both in the query chart): the
    /// direction from the body to this shape and the depth.
    fn contact(&self, shape: &ColliderShape, at: [f32; 2], yaw: f32) -> Option<([f32; 2], f32)> {
        let body_box = match *shape {
            ColliderShape::Box { half_extents } => Some([half_extents[0], half_extents[1]]),
            _ => None,
        };
        match (*self, body_box) {
            (Probe::Circle { center, radius }, Some(half)) => {
                circle_box_contact_xy(center, radius.abs(), at, yaw, half)
            }
            (Probe::Circle { center, radius }, None) => {
                let d = [center[0] - at[0], center[1] - at[1]];
                let body_r = shape.radius_xy();
                // Not the squared distances: a huge radius must not overflow into "no overlap".
                let dist = d[0].hypot(d[1]);
                // A NaN or infinite position or size never overlaps; a sum of two huge radii
                // stays the largest finite reach.
                if !dist.is_finite() || !body_r.is_finite() {
                    return None;
                }
                let min_d = (radius.abs() + body_r).min(f32::MAX);
                if dist >= min_d {
                    return None;
                }
                // Centres on one spot: any way out is as good, take +x.
                let n = if dist > 1e-6 { [d[0] / dist, d[1] / dist] } else { [1.0, 0.0] };
                Some((n, min_d - dist))
            }
            (Probe::Box { center, yaw: probe_yaw, half }, Some(body_half)) => {
                box_box_contact_xy(at, yaw, body_half, center, probe_yaw, half)
            }
            (Probe::Box { center, yaw: probe_yaw, half }, None) => {
                // Normal from the query box to the body's circle: turn it round.
                circle_box_contact_xy(at, shape.radius_xy(), center, probe_yaw, half)
                    .map(|(n, depth)| ([-n[0], -n[1]], depth))
            }
        }
    }
}

/// The cells around `cell` a query shape reaching `reach` from its centre can meet a body
/// from, unfolded into `cell`'s chart.
fn query_cells(index: &BodyIndex, world: &World, cell: CellId, reach: f32, query: &OverlapQuery) -> Vec<Unfolded> {
    let cap = query.max_steps.unwrap_or(MAX_PLAYER_BODY_STEPS).min(MAX_PLAYER_BODY_STEPS);
    let depth = reach_steps(index.max_footprint + reach).min(cap);
    let mut cells = unfold_steps(world, cell, depth);
    // `unfold_steps` floods at least two steps.
    cells.retain(|u| u.depth <= depth);
    cells
}

impl PhysicsWorld {
    /// A [`BodyIndex`] of the bodies as they are now.
    pub fn body_index(&self) -> BodyIndex {
        BodyIndex::build(&self.bodies)
    }

    /// Visit the bodies `probe` overlaps, cell by cell outward from `cell` (not in index order).
    #[allow(clippy::too_many_arguments, reason = "one walk shared by every overlap query")]
    fn visit_overlaps<B>(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        probe: Probe,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
        visit: impl FnMut(BodyOverlap) -> ControlFlow<B>,
    ) -> Option<B> {
        if (cell as usize) >= world.len() || index.is_empty() || !probe.is_valid() {
            return None;
        }
        let cells = query_cells(index, world, cell, probe.reach(), query);
        self.visit_overlaps_in(index, &cells, probe, query, filter, visit)
    }

    /// [`PhysicsWorld::visit_overlaps`] over cells unfolded earlier by [`query_cells`] for the
    /// same query cell, index, reach and step cap.
    fn visit_overlaps_in<B>(
        &self,
        index: &BodyIndex,
        cells: &[Unfolded],
        probe: Probe,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
        mut visit: impl FnMut(BodyOverlap) -> ControlFlow<B>,
    ) -> Option<B> {
        if !probe.is_valid() {
            return None;
        }
        // An infinite bound is an open band; only NaN has no meaning.
        if let Some((low, high)) = query.z_range
            && (low.is_nan() || high.is_nan())
        {
            return None;
        }
        let reach = probe.reach();
        for u in cells {
            for at in index.in_cell(u.cell) {
                let Some(b) = self.bodies.get(at) else {
                    continue;
                };
                // A stale index: the body left the cell it was listed under.
                if b.pose.cell != u.cell || (b.is_debris && !query.include_debris) {
                    continue;
                }
                // Each body is looked for only as far out as it can reach the shape from.
                if u.depth > reach_steps(player_body_reach(&b.shape, reach)) {
                    continue;
                }
                if let Some((low, high)) = query.z_range {
                    let bottom = b.z + u.to_root.dz;
                    if !(high > bottom && low < bottom + b.shape.height()) {
                        continue;
                    }
                }
                if !filter(b) {
                    continue;
                }
                let b_xy = u.to_root.point([b.pose.x, b.pose.y]);
                let Some((normal, depth)) = probe.contact(&b.shape, b_xy, u.to_root.yaw(b.pose.yaw)) else {
                    continue;
                };
                let hit = BodyOverlap { body_id: b.id, index: at, normal, depth, to_query: u.to_root };
                if let ControlFlow::Break(out) = visit(hit) {
                    return Some(out);
                }
            }
        }
        None
    }

    fn collect_overlaps(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        probe: Probe,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> Vec<BodyOverlap> {
        let mut out = Vec::new();
        self.visit_overlaps(index, world, cell, probe, query, filter, |hit| {
            out.push(hit);
            ControlFlow::<()>::Continue(())
        });
        out.sort_by_key(|hit| hit.index);
        out
    }

    /// The bodies a circle at `center` (in `cell`'s chart) of `radius` overlaps, in ascending
    /// body order. `filter` picks the bodies that count (`|_| true` for all; test `tag`,
    /// `actor_id`, `inv_mass()`, `blocks_player`). Spheres and cylinders are circles, boxes
    /// their turned footprint. Empty for a cell outside the world or a non-finite input.
    ///
    /// Builds a [`BodyIndex`] for the one call; for many queries a frame build it once and use
    /// [`PhysicsWorld::overlap_circle_with`].
    pub fn overlap_circle(
        &self,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> Vec<BodyOverlap> {
        self.overlap_circle_with(&self.body_index(), world, cell, center, radius, query, filter)
    }

    /// [`PhysicsWorld::overlap_circle`] with an index built earlier (see [`BodyIndex`] for when
    /// it goes stale).
    #[allow(clippy::too_many_arguments, reason = "the query's positional arguments plus the index")]
    pub fn overlap_circle_with(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> Vec<BodyOverlap> {
        self.collect_overlaps(index, world, cell, Probe::Circle { center, radius }, query, filter)
    }

    /// The bodies a box footprint overlaps: centre `center` in `cell`'s chart, half sizes
    /// `half_extents` along and across `yaw`. Otherwise as [`PhysicsWorld::overlap_circle`]
    /// (box against box by [`box_box_contact_xy`]).
    #[allow(clippy::too_many_arguments, reason = "a box needs its centre, yaw and half sizes")]
    pub fn overlap_box(
        &self,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        yaw: f32,
        half_extents: [f32; 2],
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> Vec<BodyOverlap> {
        self.overlap_box_with(&self.body_index(), world, cell, center, yaw, half_extents, query, filter)
    }

    /// [`PhysicsWorld::overlap_box`] with an index built earlier.
    #[allow(clippy::too_many_arguments, reason = "the query's positional arguments plus the index")]
    pub fn overlap_box_with(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        yaw: f32,
        half_extents: [f32; 2],
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> Vec<BodyOverlap> {
        self.collect_overlaps(index, world, cell, Probe::Box { center, yaw, half: half_extents }, query, filter)
    }

    /// Whether the circle overlaps any body that passes `filter`: [`PhysicsWorld::overlap_circle`]
    /// that stops at the first one (room checks before placing something, "is this spot free").
    pub fn any_overlap_circle(
        &self,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> bool {
        self.any_overlap_circle_with(&self.body_index(), world, cell, center, radius, query, filter)
    }

    /// [`PhysicsWorld::any_overlap_circle`] with an index built earlier.
    #[allow(clippy::too_many_arguments, reason = "the query's positional arguments plus the index")]
    pub fn any_overlap_circle_with(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> bool {
        let probe = Probe::Circle { center, radius };
        self.visit_overlaps(index, world, cell, probe, query, filter, |_| ControlFlow::Break(())).is_some()
    }

    /// The move that takes the circle out of the bodies it overlaps: the sum of `normal * depth`
    /// over [`PhysicsWorld::overlap_circle`], in `cell`'s chart (`[0.0, 0.0]` when it is clear).
    /// Apply it with `manifold_core::try_move` so the agent still stops at walls and crosses
    /// portals; where bodies push opposite ways the sum may not clear them in one go, so call it
    /// each frame.
    pub fn push_out_circle(
        &self,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> [f32; 2] {
        self.push_out_circle_with(&self.body_index(), world, cell, center, radius, query, filter)
    }

    /// [`PhysicsWorld::push_out_circle`] with an index built earlier.
    #[allow(clippy::too_many_arguments, reason = "the query's positional arguments plus the index")]
    pub fn push_out_circle_with(
        &self,
        index: &BodyIndex,
        world: &World,
        cell: CellId,
        center: [f32; 2],
        radius: f32,
        query: &OverlapQuery,
        filter: impl Fn(&RigidBody) -> bool,
    ) -> [f32; 2] {
        let hits = self.overlap_circle_with(index, world, cell, center, radius, query, filter);
        hits.iter().fold([0.0, 0.0], |p, h| [p[0] + h.normal[0] * h.depth, p[1] + h.normal[1] * h.depth])
    }

    /// An obstacle test for `manifold_core::nav::find_path`: the returned closure is true where
    /// a circle of `radius` at a point of a cell overlaps a body that passes `filter` (pass the
    /// agent's radius; filter out the agent's own body and its target's). `above_floor` keeps
    /// only bodies that overlap that height band above the floor under the point, for example
    /// `Some((STEP_MAX, agent.height))` so that bodies low enough to step on and bodies
    /// overhead do not block; `None` counts bodies at any height. Debris never blocks. For an
    /// agent moved against [`PhysicsWorld::npc_blockers`], which stop it at any height but
    /// wholly under its feet or over its head, test the `blocks_npcs` bodies with
    /// `Some((0.0, agent.height))` (`GameSession::find_path` does).
    ///
    /// The closure reads the bodies as they are when it is called, through `index` (see
    /// [`BodyIndex`] for when that goes stale), and remembers the cells around each cell it is
    /// asked about, so make one per path query rather than keeping it.
    pub fn nav_blocker<'a>(
        &'a self,
        world: &'a World,
        index: &'a BodyIndex,
        radius: f32,
        above_floor: Option<(f32, f32)>,
        filter: impl Fn(&RigidBody) -> bool + 'a,
    ) -> impl Fn(CellId, [f32; 2]) -> bool + 'a {
        // Cell -> its unfolded surroundings (lookups only).
        let seen: RefCell<HashMap<CellId, Vec<Unfolded>>> = RefCell::new(HashMap::new());
        move |cell, pos| {
            if (cell as usize) >= world.len() || index.is_empty() || !radius.is_finite() {
                return false;
            }
            let mut query = OverlapQuery::default();
            if let Some((low, high)) = above_floor {
                let floor = world.cell(cell).floor.at(pos[0], pos[1]);
                query.z_range = Some((floor + low, floor + high));
            }
            let mut seen = seen.borrow_mut();
            let cells = seen.entry(cell).or_insert_with(|| query_cells(index, world, cell, radius.abs(), &query));
            let probe = Probe::Circle { center: pos, radius };
            self.visit_overlaps_in(index, cells, probe, &query, &filter, |_| ControlFlow::Break(())).is_some()
        }
    }

    /// [`PhysicsWorld::cast_ray`] over an index built earlier (see [`BodyIndex`] for when it
    /// goes stale): the same hits for an index that is up to date. For arrows, melee rays and
    /// line-of-fire checks against the bodies a game registered: a box is hit as its turned
    /// footprint, a cylinder as a circle, a sphere as a ball, and a body is hit wherever it
    /// reaches, also over a cell edge or a portal into a cell the ray walks.
    #[allow(clippy::too_many_arguments, reason = "cast_ray's positional arguments plus the index")]
    pub fn cast_ray_with(
        &self,
        index: &BodyIndex,
        world: &World,
        start_cell: CellId,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        ignore_actor: Option<&str>,
    ) -> Option<PhysicsRayHit> {
        self.cast_ray_indexed(Some(index), world, start_cell, origin, dir, max_dist, ignore_actor)
    }

    /// [`PhysicsWorld::cast_ray_with`] that also gives `to_hit`, the map from the struck body's
    /// own chart into the chart of `hit.cell` ([`Xf::IDENTITY`] for a world hit and for a body
    /// centred in `hit.cell`). A body can be struck in a cell next to its own, over an edge or
    /// across a turned or mirrored link, and its pose and velocity are in its own chart, so push
    /// it along the ray with `to_hit.inverse().dir3(hit.dir)`
    /// ([`PhysicsWorld::apply_impulse`]), as projectiles do; `hit.dir` alone is in the hit cell's
    /// chart.
    #[allow(clippy::too_many_arguments, reason = "cast_ray's positional arguments plus the index")]
    pub fn cast_ray_with_body_chart(
        &self,
        index: &BodyIndex,
        world: &World,
        start_cell: CellId,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        ignore_actor: Option<&str>,
    ) -> Option<(PhysicsRayHit, Xf)> {
        self.cast_ray_walk(Some(index), world, start_cell, origin, dir, max_dist, ignore_actor)
    }
}
