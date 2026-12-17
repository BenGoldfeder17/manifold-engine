//! Cell buckets for the body-vs-body solver.
//!
//! Two bodies can only meet when they are in the same cell or when the second one's cell has a
//! see-through edge into the first one's cell ([`solve_body_pair`] tests exactly that). So the
//! solver does not need every pair of bodies: for each body it looks up the bodies of its own
//! cell and of the cells one edge away, and it skips a static body outright unless a dynamic
//! body is that near. The pairs that are solved, and their order, are the ones the plain
//! all-pairs loop solved, so results are bit-identical; with no dynamic body nothing is visited.

use crate::rigid::{PhysicsEvent, RigidBody, solve_body_pair};
use manifold_core::world::{CellId, World};

/// Body indices grouped by cell: one sorted key `(cell << 32) | index` per body, so the bodies
/// of a cell are a contiguous run in ascending index order, found by binary search. Sorted data
/// only (no hashing), so walking it is deterministic.
#[derive(Clone, Debug, Default)]
pub(crate) struct CellBuckets {
    keys: Vec<u64>,
}

fn key(cell: CellId, index: usize) -> u64 {
    (u64::from(cell) << 32) | index as u64
}

impl CellBuckets {
    pub(crate) fn build(bodies: &[RigidBody]) -> Self {
        let mut keys: Vec<u64> = bodies.iter().enumerate().map(|(i, b)| key(b.pose.cell, i)).collect();
        keys.sort_unstable();
        Self { keys }
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    /// The body index a key stands for.
    pub(crate) fn index_of(key: u64) -> usize {
        (key & 0xffff_ffff) as usize
    }

    /// The keys of the bodies in `cell`, in ascending body order.
    pub(crate) fn keys_in(&self, cell: CellId) -> &[u64] {
        self.run(cell, 0)
    }

    /// The keys of the bodies in `cell` whose index is at least `from`, ascending.
    fn run(&self, cell: CellId, from: usize) -> &[u64] {
        let lo = self.keys.partition_point(|&k| k < key(cell, from));
        let rest = &self.keys[lo..];
        let in_cell = |k: &u64| (k >> 32) as CellId == cell;
        // An empty run (most cells a ray walks past) is told by one look; a non-empty one's end
        // is found by binary search, so `in_cell(..).len()` stays cheap for a crowded cell.
        let len = if rest.first().is_some_and(in_cell) { rest.partition_point(in_cell) } else { 0 };
        &rest[..len]
    }

    /// Indices (into the body list the buckets were built from) of the bodies in `cell`,
    /// ascending.
    pub(crate) fn in_cell(&self, cell: CellId) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.run(cell, 0).iter().map(|&k| Self::index_of(k))
    }

    /// The distinct cells that hold a body, ascending.
    fn cells(&self) -> impl Iterator<Item = CellId> + '_ {
        let mut last = None;
        self.keys.iter().filter_map(move |&k| {
            let c = (k >> 32) as CellId;
            (last.replace(c) != Some(c)).then_some(c)
        })
    }

    fn remove(&mut self, cell: CellId, index: usize) {
        if let Ok(at) = self.keys.binary_search(&key(cell, index)) {
            self.keys.remove(at);
        }
    }

    fn insert(&mut self, cell: CellId, index: usize) {
        if let Err(at) = self.keys.binary_search(&key(cell, index)) {
            self.keys.insert(at, key(cell, index));
        }
    }
}

/// What the pair solver needs to find the partners of a body.
struct PairBroadphase {
    buckets: CellBuckets,
    /// Per cell: how many dynamic bodies are in it or in a cell with a see-through edge into it.
    /// A static body in a cell where this is zero has no partner.
    reach: Vec<u32>,
    /// `(target, source)`: `source` holds a body and has a see-through edge into `target`, and
    /// `target` has no edge back to `source` (one-way and overwritten links). Every other source
    /// is found from the target's own edges. Kept sorted, so the sources of a target are one
    /// run found by binary search.
    one_way_in: Vec<(CellId, CellId)>,
}

fn is_dynamic(b: &RigidBody) -> bool {
    b.inv_mass() > 0.0
}

/// The cells `cell`'s see-through edges lead into (inside the world), for [`PairBroadphase::reach`].
fn seen_from(world: &World, cell: CellId) -> impl Iterator<Item = CellId> + '_ {
    world
        .cell(cell)
        .edges
        .iter()
        .filter(|e| e.linked() && e.kind.see_through() && (e.to as usize) < world.len())
        .map(|e| e.to)
}

impl PairBroadphase {
    /// `None` when no body in the world is dynamic: no pair can interact then.
    fn build(world: &World, bodies: &[RigidBody]) -> Option<Self> {
        let in_world = |b: &&RigidBody| (b.pose.cell as usize) < world.len();
        if !bodies.iter().filter(in_world).any(is_dynamic) {
            return None;
        }
        let mut bp = Self { buckets: CellBuckets::build(bodies), reach: vec![0; world.len()], one_way_in: Vec::new() };
        for b in bodies.iter().filter(in_world).filter(|b| is_dynamic(b)) {
            bp.count_reach(world, b.pose.cell, true);
        }
        let occupied: Vec<CellId> = bp.buckets.cells().filter(|&c| (c as usize) < world.len()).collect();
        for c in occupied {
            bp.note_one_way(world, c);
        }
        Some(bp)
    }

    fn count_reach(&mut self, world: &World, cell: CellId, add: bool) {
        let mut bump = |c: CellId| {
            let r = &mut self.reach[c as usize];
            *r = if add { *r + 1 } else { r.saturating_sub(1) };
        };
        bump(cell);
        for t in seen_from(world, cell) {
            bump(t);
        }
    }

    /// Record the cells `source` sees into that do not lead back to it.
    fn note_one_way(&mut self, world: &World, source: CellId) {
        for t in seen_from(world, source) {
            let leads_back = world.cell(t).edges.iter().any(|e| e.linked() && e.to == source);
            if !leads_back && let Err(at) = self.one_way_in.binary_search(&(t, source)) {
                self.one_way_in.insert(at, (t, source));
            }
        }
    }

    /// Body `index` went from `old` to `new` during the solve.
    fn moved(&mut self, world: &World, index: usize, old: CellId, new: CellId, dynamic: bool) {
        self.buckets.remove(old, index);
        self.buckets.insert(new, index);
        let n = world.len();
        if dynamic && (old as usize) < n {
            self.count_reach(world, old, false);
        }
        if (new as usize) < n {
            if dynamic {
                self.count_reach(world, new, true);
            }
            self.note_one_way(world, new);
        }
    }

    /// Indices above `after` of the bodies that may interact with a body in `cell` as the second
    /// of a pair: those in `cell` and in every cell with a see-through edge into it, ascending.
    /// A few that cannot interact may be included ([`solve_body_pair`] rejects them).
    fn candidates(&self, world: &World, cell: CellId, after: usize, out: &mut Vec<u32>) {
        out.clear();
        let mut sources = [cell; 5];
        let mut count = 1;
        for e in &world.cell(cell).edges {
            if e.linked() && !sources[..count].contains(&e.to) {
                sources[count] = e.to;
                count += 1;
            }
        }
        let lo = self.one_way_in.partition_point(|&(t, _)| t < cell);
        let into_cell = &self.one_way_in[lo..];
        let into_cell = &into_cell[..into_cell.partition_point(|&(t, _)| t == cell)];
        let extra = into_cell.iter().map(|p| p.1).filter(|s| !sources[..count].contains(s));
        for s in sources[..count].iter().copied().chain(extra) {
            out.extend(self.buckets.run(s, after + 1).iter().map(|&k| (k & 0xffff_ffff) as u32));
        }
        out.sort_unstable();
        out.dedup();
    }
}

/// The 4-iteration stacking and cross-portal body-vs-body solver: [`solve_body_pair`] for every
/// pair `(i, j)`, `i < j`, that can interact, in ascending `(i, j)` order within each iteration.
pub(crate) fn solve_pairs(world: &World, bodies: &mut [RigidBody], events: &mut Vec<PhysicsEvent>) {
    #[cfg(test)]
    if probe::use_reference() {
        return solve_pairs_reference(world, bodies, events);
    }
    let Some(mut bp) = PairBroadphase::build(world, bodies) else {
        return;
    };
    let mut cand: Vec<u32> = Vec::new();
    for iter in 0..4 {
        for i in 0..bodies.len() {
            let cell = bodies[i].pose.cell;
            if (cell as usize) >= world.len() {
                continue;
            }
            let i_dynamic = is_dynamic(&bodies[i]);
            if !i_dynamic && bp.reach[cell as usize] == 0 {
                continue;
            }
            bp.candidates(world, cell, i, &mut cand);
            let mut k = 0;
            while k < cand.len() {
                let j = cand[k] as usize;
                k += 1;
                let (left, right) = bodies.split_at_mut(j);
                let (a, b) = (&mut left[i], &mut right[0]);
                let j_dynamic = is_dynamic(b);
                if !i_dynamic && !j_dynamic {
                    continue;
                }
                let (cell_a, cell_b) = (a.pose.cell, b.pose.cell);
                #[cfg(test)]
                probe::count_pair();
                solve_body_pair(world, a, b, iter, events);
                // A push-out can carry either body over a cell edge.
                let (now_a, now_b) = (a.pose.cell, b.pose.cell);
                if now_b != cell_b {
                    bp.moved(world, j, cell_b, now_b, j_dynamic);
                }
                if now_a != cell_a {
                    bp.moved(world, i, cell_a, now_a, i_dynamic);
                    if (now_a as usize) >= world.len() {
                        break;
                    }
                    // The rest of this body's row is met from its new cell.
                    bp.candidates(world, now_a, j, &mut cand);
                    k = 0;
                }
            }
        }
    }
}

/// The all-pairs loop the bucketed solver replaced, kept to test against.
#[cfg(test)]
fn solve_pairs_reference(world: &World, bodies: &mut [RigidBody], events: &mut Vec<PhysicsEvent>) {
    let n = bodies.len();
    for iter in 0..4 {
        for i in 0..n {
            for j in (i + 1)..n {
                let (left, right) = bodies.split_at_mut(j);
                solve_body_pair(world, &mut left[i], &mut right[0], iter, events);
            }
        }
    }
}

/// Test switches: run the reference loop instead, and count the pairs the bucketed loop solves.
#[cfg(test)]
mod probe {
    use std::cell::Cell;

    thread_local! {
        static REFERENCE: Cell<bool> = const { Cell::new(false) };
        static PAIRS: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn use_reference() -> bool {
        REFERENCE.with(Cell::get)
    }

    pub(super) fn set_reference(on: bool) {
        REFERENCE.with(|r| r.set(on));
    }

    pub(super) fn count_pair() {
        PAIRS.with(|p| p.set(p.get() + 1));
    }

    pub(super) fn take_pairs() -> u64 {
        PAIRS.with(|p| p.replace(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid::{ColliderShape, PhysicsWorld};
    use manifold_core::builder::{Patch, WorldBuilder};
    use manifold_core::consts::mat;
    use manifold_core::rng::Rng;
    use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose};

    const DT: f32 = 1.0 / 60.0;

    /// Rooms joined by a plain doorway, a mirror portal, a lifted seam, a rotated link and a
    /// one-way link whose arrival edge already leads elsewhere.
    fn portal_world() -> (World, Vec<Patch>) {
        let mut b = WorldBuilder::new();
        let room = |b: &mut WorldBuilder, w, h, floor: f32| {
            b.euclidean_room(w, h, floor, floor + 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        };
        let a = room(&mut b, 4, 4, 0.0);
        let m = room(&mut b, 3, 3, 0.0);
        let l = room(&mut b, 3, 2, 0.5);
        let r = room(&mut b, 2, 3, 0.0);
        let o = room(&mut b, 2, 2, 0.0);
        // Mirror portal east of A, lifted seam north of A, rotated link west of A (A's west edge
        // onto R's south edge).
        b.link_ex(a.at(3, 1), 0, m.at(0, 1), 2, EdgeKind::Open, true, 0.0);
        b.link_ex(a.at(1, 3), 1, l.at(1, 0), 3, EdgeKind::Open, false, 0.5);
        b.link(a.at(0, 2), 2, r.at(1, 0), 3, EdgeKind::Open);
        // O's west edge leads to M; then A's south edge leads one way into that same edge of O,
        // which keeps leading to M ("the door behind you leads elsewhere").
        b.link(o.at(0, 0), 2, m.at(2, 2), 0, EdgeKind::Open);
        b.link_one_way(a.at(2, 0), 3, o.at(0, 0), 2, EdgeKind::Open, false, 0.0);
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::NonEuclidean,
            spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        assert_eq!(world.cell(a.at(2, 0)).edges[3].to, o.at(0, 0));
        assert_ne!(world.cell(o.at(0, 0)).edges[2].to, a.at(2, 0), "the one-way link must be asymmetric");
        (world, vec![a, m, l, r, o])
    }

    fn random_shape(rng: &mut Rng) -> ColliderShape {
        match rng.below(3) {
            0 => ColliderShape::Sphere { radius: rng.range_f32(0.08, 0.22) },
            1 => ColliderShape::Cylinder { radius: rng.range_f32(0.08, 0.25), height: rng.range_f32(0.2, 0.9) },
            _ => ColliderShape::Box {
                half_extents: [rng.range_f32(0.08, 0.3), rng.range_f32(0.08, 0.3), rng.range_f32(0.08, 0.3)],
            },
        }
    }

    /// A crowded scene: resting and flying props, stacks, static posts, sleeping bodies, bodies
    /// placed on cell edges and a body outside the world.
    fn random_scene(world: &World, patches: &[Patch], seed: u64) -> PhysicsWorld {
        let mut rng = Rng::new(seed);
        let cells: Vec<CellId> = patches.iter().flat_map(|p| p.cells()).collect();
        let mut pw = PhysicsWorld::new();
        for k in 0..90 {
            let cell = cells[rng.below(cells.len())];
            let floor = world.cell(cell).floor.z;
            // Many bodies start within reach of a cell edge so that push-outs carry them over it.
            let near_edge =
                |rng: &mut Rng| if rng.below(3) == 0 { rng.range_f32(0.02, 0.98) } else { rng.range_f32(0.3, 0.7) };
            let pose = Pose::new(cell, near_edge(&mut rng), near_edge(&mut rng), rng.range_f32(0.0, 6.0));
            let shape = random_shape(&mut rng);
            let z = floor + if rng.below(4) == 0 { rng.range_f32(0.0, 1.2) } else { 0.0 };
            let mut body = if k % 5 == 0 {
                RigidBody::static_hitbox(0, Some(format!("post{k}")), pose, z, shape)
            } else {
                let mut b =
                    RigidBody::dynamic_prop(0, None, pose, z, shape, rng.range_f32(0.5, 12.0), rng.range_f32(0.0, 0.9));
                b.vel = [rng.range_f32(-3.0, 3.0), rng.range_f32(-3.0, 3.0), rng.range_f32(-1.0, 3.0)];
                b.sleeping = rng.below(6) == 0;
                b
            };
            if k == 33 {
                body.pose.cell = world.len() as CellId + 7;
            }
            pw.add_body(body);
        }
        pw.spawn_shatter_debris(cells[3], [0.5, 0.5, 0.4], 12, 2.5, seed ^ 0x5eed);
        pw
    }

    fn step(pw: &mut PhysicsWorld, world: &World, player: Pose, reference: bool) -> Vec<PhysicsEvent> {
        probe::set_reference(reference);
        let events = pw.step(world, player, world.cell(player.cell).floor.z, [0.6, 0.2, 0.0], 0.18, 0.92, DT);
        probe::set_reference(false);
        events
    }

    #[test]
    fn bucketed_solver_matches_the_all_pairs_solver_frame_by_frame() {
        let (world, patches) = portal_world();
        let mut cell_changes = 0u32;
        let mut pairs = 0u64;
        for seed in 1..=12u64 {
            let mut fast = random_scene(&world, &patches, seed);
            let mut slow = fast.clone();
            let mut rng = Rng::new(seed.wrapping_mul(977));
            let cells: Vec<CellId> = patches.iter().flat_map(|p| p.cells()).collect();
            probe::take_pairs();
            for frame in 0..300 {
                // Gameplay moves static hitboxes (NPCs, stalkers), throws bodies and adds debris.
                let pick = rng.below(fast.bodies.len());
                let cell = cells[rng.below(cells.len())];
                let (x, y) = (rng.range_f32(0.05, 0.95), rng.range_f32(0.05, 0.95));
                let kick = [rng.range_f32(-4.0, 4.0), rng.range_f32(-4.0, 4.0), rng.range_f32(0.0, 3.0)];
                let player = Pose::new(cells[(frame / 20 + seed as usize) % cells.len()], 0.5, 0.5, 0.0);
                for pw in [&mut fast, &mut slow] {
                    let b = &mut pw.bodies[pick];
                    if b.inv_mass() == 0.0 {
                        b.pose = Pose::new(cell, x, y, 0.0);
                        b.z = world.cell(cell).floor.z;
                    } else if frame % 3 == 0 {
                        let id = b.id;
                        pw.apply_impulse(id, kick);
                    }
                    if frame % 97 == 50 {
                        pw.spawn_shatter_debris(cell, [x, y, 0.5], 6, 2.0, seed + frame as u64);
                    }
                }
                let before: Vec<CellId> = fast.bodies.iter().map(|b| b.pose.cell).collect();
                let ev_fast = step(&mut fast, &world, player, false);
                let ev_slow = step(&mut slow, &world, player, true);
                assert_eq!(ev_fast, ev_slow, "events differ, seed {seed} frame {frame}");
                assert_eq!(fast.bodies, slow.bodies, "bodies differ, seed {seed} frame {frame}");
                if fast.bodies.len() == before.len() {
                    cell_changes += fast.bodies.iter().zip(&before).filter(|(b, c)| b.pose.cell != **c).count() as u32;
                }
            }
            pairs += probe::take_pairs();
        }
        // The scenes do exercise what the test is for.
        assert!(cell_changes > 200, "bodies changed cell only {cell_changes} times");
        assert!(pairs > 10_000, "only {pairs} pairs were solved");
    }

    /// The row of a body that is pushed over a cell edge mid-row goes on from its new cell, and
    /// a body pushed into another cell is found there by later rows.
    #[test]
    fn a_body_pushed_over_an_edge_mid_solve_keeps_its_partners() {
        let mut b = WorldBuilder::new();
        let p = b.euclidean_room(3, 1, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let ball = |cell, x: f32| {
            RigidBody::dynamic_prop(
                0,
                None,
                Pose::new(cell, x, 0.5, 0.0),
                0.0,
                ColliderShape::Sphere { radius: 0.2 },
                1.0,
                0.2,
            )
        };
        let post = |cell, x: f32| {
            RigidBody::static_hitbox(
                0,
                None,
                Pose::new(cell, x, 0.5, 0.0),
                0.0,
                ColliderShape::Cylinder { radius: 0.2, height: 1.0 },
            )
        };
        // A light ball squeezed against the east edge of the middle cell by a post, with another
        // ball waiting just over the edge; and the mirror image on the west side.
        for order in 0..6 {
            let mut bodies = vec![
                ball(p.at(1, 0), 0.97),
                post(p.at(1, 0), 0.70),
                ball(p.at(2, 0), 0.20),
                ball(p.at(1, 0), 0.03),
                post(p.at(1, 0), 0.30),
                ball(p.at(0, 0), 0.80),
            ];
            bodies.rotate_left(order);
            let mut fast = PhysicsWorld::new();
            for body in bodies {
                fast.add_body(body);
            }
            let mut slow = fast.clone();
            let far = Pose::new(p.at(0, 0), 0.5, 0.05, 0.0);
            let mut crossed = false;
            for frame in 0..40 {
                let before: Vec<CellId> = fast.bodies.iter().map(|b| b.pose.cell).collect();
                let ev_fast = step(&mut fast, &world, far, false);
                let ev_slow = step(&mut slow, &world, far, true);
                assert_eq!(ev_fast, ev_slow, "events differ, order {order} frame {frame}");
                assert_eq!(fast.bodies, slow.bodies, "bodies differ, order {order} frame {frame}");
                crossed |= fast.bodies.iter().zip(&before).any(|(b, c)| b.pose.cell != *c);
            }
            assert!(crossed, "no body crossed a cell edge, order {order}");
        }
    }

    /// A wide ball is pushed by a post into the next cell and there overlaps a second wide ball
    /// two cells from where it started: that pair exists only from its new cell, and it comes
    /// later in the same row.
    #[test]
    fn a_row_goes_on_from_the_cell_its_body_was_pushed_into() {
        let mut b = WorldBuilder::new();
        let p = b.euclidean_room(5, 3, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let wide = |cell, x: f32| {
            let shape = ColliderShape::Sphere { radius: 0.6 };
            RigidBody::dynamic_prop(0, None, Pose::new(cell, x, 0.5, 0.0), 0.0, shape, 1.0, 0.0)
        };
        let post_shape = ColliderShape::Cylinder { radius: 0.2, height: 1.0 };
        let mut fast = PhysicsWorld::new();
        let pushed = fast.add_body(wide(p.at(1, 1), 0.97));
        fast.add_body(RigidBody::static_hitbox(0, None, Pose::new(p.at(1, 1), 0.5, 0.5, 0.0), 0.0, post_shape));
        let waiting = fast.add_body(wide(p.at(3, 1), 0.05));
        let mut slow = fast.clone();
        let far = Pose::new(p.at(0, 0), 0.5, 0.5, 0.0);
        let ev_fast = step(&mut fast, &world, far, false);
        let ev_slow = step(&mut slow, &world, far, true);
        assert_eq!(fast.body(pushed).unwrap().pose.cell, p.at(2, 1), "the post pushed the ball into the next cell");
        assert!(fast.body(waiting).unwrap().pose.x > 0.06, "and the ball met the one waiting beyond");
        assert_eq!(ev_fast, ev_slow);
        assert_eq!(fast.bodies, slow.bodies);
    }

    fn forest(side: u32, dynamic: u32) -> (World, PhysicsWorld, Patch) {
        let mut b = WorldBuilder::new();
        let p = b.euclidean_room(side, side, 0.0, 6.0, mat::GRASS_TURF, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0),
            ..LevelMeta::default()
        });
        let mut pw = PhysicsWorld::new();
        for cell in p.cells() {
            let shape = ColliderShape::Cylinder { radius: 0.12, height: 1.6 };
            pw.add_body(RigidBody::static_hitbox(0, None, Pose::new(cell, 0.5, 0.5, 0.0), 0.0, shape));
        }
        for k in 0..dynamic {
            let shape = ColliderShape::Box { half_extents: [0.1, 0.1, 0.1] };
            let pose = Pose::new(p.at(5 + 8 * k, 7 + 3 * k), 0.2, 0.2, 0.0);
            pw.add_body(RigidBody::dynamic_prop(0, None, pose, 0.0, shape, 4.0, 0.3));
        }
        (world, pw, p)
    }

    #[test]
    fn static_bodies_alone_solve_no_pairs() {
        let (world, mut pw, p) = forest(50, 0);
        assert_eq!(pw.bodies.len(), 2500);
        probe::take_pairs();
        step(&mut pw, &world, Pose::new(p.at(0, 0), 0.5, 0.05, 0.0), false);
        assert_eq!(probe::take_pairs(), 0);
        assert!(PairBroadphase::build(&world, &pw.bodies).is_none(), "nothing is indexed without a dynamic body");
    }

    #[test]
    fn a_few_dynamic_bodies_among_thousands_of_static_ones_solve_few_pairs() {
        let (world, mut pw, p) = forest(50, 5);
        probe::take_pairs();
        step(&mut pw, &world, Pose::new(p.at(0, 0), 0.5, 0.05, 0.0), false);
        let pairs = probe::take_pairs();
        // Each crate meets at most the trunks of its own cell and the four around it, four
        // times a step; the all-pairs loop visited 4 * 2505 * 2504 / 2 = 12.5 million.
        assert!((1..=5 * 5 * 4).contains(&pairs), "{pairs} pairs solved");
    }

    #[test]
    fn buckets_list_each_cell_in_ascending_index_order() {
        let body = |cell| {
            RigidBody::static_hitbox(
                0,
                None,
                Pose::new(cell, 0.5, 0.5, 0.0),
                0.0,
                ColliderShape::Sphere { radius: 0.1 },
            )
        };
        let bodies: Vec<RigidBody> = [4, 1, 4, 9, 1, 4].into_iter().map(body).collect();
        let mut buckets = CellBuckets::build(&bodies);
        assert_eq!(buckets.len(), 6);
        assert_eq!(buckets.in_cell(4).collect::<Vec<_>>(), [0, 2, 5]);
        assert_eq!(buckets.in_cell(1).collect::<Vec<_>>(), [1, 4]);
        assert_eq!(buckets.in_cell(2).len(), 0);
        assert_eq!(buckets.cells().collect::<Vec<_>>(), [1, 4, 9]);
        buckets.remove(4, 2);
        buckets.insert(1, 2);
        assert_eq!(buckets.in_cell(4).collect::<Vec<_>>(), [0, 5]);
        assert_eq!(buckets.in_cell(1).collect::<Vec<_>>(), [1, 2, 4]);
    }
}
