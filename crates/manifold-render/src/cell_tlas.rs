//! Per-cell instance BVH ("TLAS"): a small bounding-volume tree over the mesh instances of each
//! cell that holds many of them, so a ray through such a cell tests the instances near its path
//! instead of the cell's whole list.
//!
//! The tree is built on the CPU over the instances' cell-chart AABBs
//! (`GpuMeshInst::cell_aabb_min` / `cell_aabb_max`) and kept per cell while those boxes stay the
//! same (its indices are relative to the cell's run, so it stays valid when other cells gain or
//! lose instances); every frame it reorders the instances of the cell into leaf order, and is
//! stored as extra rows of the cell-run table texture
//! (`cell_runs`, `t_cell_runs`): two `Rgba32Uint` texels per node with the meaning of
//! `GpuBvhNode` (`[min.xyz bits, leaf_info]`, `[max.xyz bits, miss_skip]`). The walks traverse
//! it stacklessly with skip pointers, like a mesh BVH (`cell_tlas_step` in `march.wgsl`).

use manifold_assets::{GpuMeshInst, INST_FLAG_VIEWMODEL};

/// Fewest non-view-model instances in a cell for it to get a tree; smaller runs are scanned
/// linearly as before (a tree would cost more node tests than it saves).
pub(crate) const TLAS_MIN_RUN: usize = 12;
/// Most instances in a leaf.
pub(crate) const TLAS_LEAF_SIZE: usize = 4;
/// Node boxes are grown by this much so a ray that overlaps an instance box always overlaps
/// every box above it, whatever the rounding.
const TLAS_BOX_PAD: f32 = 1.0e-4;
/// `miss_skip` of a node with nothing after it, before relocation (`0` in the texture).
pub(crate) const TLAS_NONE: u32 = u32::MAX;

/// One node as the texture stores it, with indices still relative to this frame's node list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TlasNode {
    pub(crate) aabb_min: [f32; 3],
    /// Leaf: `count << 24 | first instance index in the sorted list`; inner node: 0 (its first
    /// child is the next node).
    pub(crate) leaf_info: u32,
    pub(crate) aabb_max: [f32; 3],
    /// Index of the node to visit when the ray misses this one or is done with it, or
    /// [`TLAS_NONE`].
    pub(crate) miss_skip: u32,
}

#[derive(Clone, Copy)]
struct Item {
    centroid: [f32; 3],
    /// Offset of the instance in its run before reordering.
    src: u32,
}

/// One cell's tree in a [`TreeStore`].
#[derive(Clone, Copy)]
struct TreeSpan {
    cell: u32,
    /// The tree's instances are `perm[inst..inst + n]` and their boxes `keys[6 * inst..6 * (inst + n)]`.
    inst: usize,
    n: usize,
    /// The tree's nodes are `nodes[node..node + node_len]`.
    node: usize,
    node_len: usize,
}

/// Trees with indices relative to themselves, so they stay valid wherever their cell's run sits
/// in a later frame's list: a leaf's `leaf_info` counts from the run's first non-view-model
/// instance and `miss_skip` from the tree's root.
#[derive(Default)]
struct TreeStore {
    /// Sorted by cell.
    trees: Vec<TreeSpan>,
    /// Six AABB words per instance (min, then max), in the run's order before reordering.
    keys: Vec<u32>,
    /// For each instance: its offset in the run before reordering, in leaf order.
    perm: Vec<u32>,
    nodes: Vec<TlasNode>,
}

impl TreeStore {
    fn clear(&mut self) {
        self.trees.clear();
        self.keys.clear();
        self.perm.clear();
        self.nodes.clear();
    }
}

/// Builder state kept across frames. Each cell's tree is reused while the boxes of that cell's
/// instances have not changed (a static scene pays for the build once, and a moving instance
/// rebuilds only its own cell's tree); where the run sits in the frame's list does not matter.
#[derive(Default)]
pub(crate) struct CellTlas {
    disabled: bool,
    /// The trees of the last frame, and the ones being assembled for this frame.
    cache: TreeStore,
    next: TreeStore,
    /// This frame's trees with absolute indices (instances in the sorted list, nodes in `nodes`).
    nodes: Vec<TlasNode>,
    /// `(cell, root node index)` of each tree.
    roots: Vec<(u32, u32)>,
    items: Vec<Item>,
    build_scratch: Vec<TlasNode>,
    /// `(first, end)` of this frame's tree runs in the sorted list.
    runs: Vec<(usize, usize)>,
    inst_scratch: Vec<GpuMeshInst>,
    order_scratch: Vec<usize>,
    /// Frames in which some tree was rebuilt / frames whose trees were all reused (for tests and
    /// tuning).
    pub(crate) builds: u64,
    pub(crate) reuses: u64,
    /// Trees built / reused, counted per cell.
    pub(crate) trees_built: u64,
    pub(crate) trees_reused: u64,
}

/// Whether the boxes of `run` are the six words per instance of `key`.
fn same_boxes(run: &[GpuMeshInst], key: &[u32]) -> bool {
    key.len() == run.len() * 6
        && run.iter().zip(key.as_chunks::<6>().0).all(|(inst, k)| {
            inst.cell_aabb_min.iter().chain(&inst.cell_aabb_max).zip(k).all(|(v, &bits)| v.to_bits() == bits)
        })
}

impl CellTlas {
    pub(crate) fn set_enabled(&mut self, on: bool) {
        self.disabled = !on;
        self.cache.clear();
    }

    pub(crate) fn nodes(&self) -> &[TlasNode] {
        &self.nodes
    }

    pub(crate) fn roots(&self) -> &[(u32, u32)] {
        &self.roots
    }

    /// Build the trees for `sorted` (the frame's instances sorted by cell, view models first in
    /// each cell) and reorder the non-view-model instances of every cell that gets a tree into
    /// leaf order, with `order` (one entry per instance) permuted the same way. Cells with fewer
    /// than [`TLAS_MIN_RUN`] such instances, or with a non-finite box, are left alone.
    pub(crate) fn build(&mut self, sorted: &mut [GpuMeshInst], order: &mut [usize]) {
        debug_assert_eq!(sorted.len(), order.len());
        self.nodes.clear();
        self.roots.clear();
        if self.disabled {
            self.cache.clear();
            return;
        }
        // 1. The runs that get a tree.
        let mut runs = std::mem::take(&mut self.runs);
        runs.clear();
        let mut i = 0usize;
        while i < sorted.len() {
            let cell = sorted[i].cell;
            let mut end = i;
            while end < sorted.len() && sorted[end].cell == cell {
                end += 1;
            }
            let mut first = i;
            while first < end && sorted[first].meta[2] & INST_FLAG_VIEWMODEL != 0 {
                first += 1;
            }
            let run = &sorted[first..end];
            let finite = |inst: &GpuMeshInst| {
                inst.cell_aabb_min.iter().chain(&inst.cell_aabb_max).all(|v| v.is_finite())
                    && inst.meta[2] & INST_FLAG_VIEWMODEL == 0
            };
            if run.len() >= TLAS_MIN_RUN && run.iter().all(finite) {
                runs.push((first, end));
            }
            i = end;
        }

        // 2. Per cell: last frame's tree when that cell's boxes are the same, else a new one.
        //    Both lists are sorted by cell, so one pass pairs them.
        self.next.clear();
        let (mut built, mut reused) = (0u64, 0u64);
        let mut cursor = 0usize;
        for &(first, end) in &runs {
            let run = &sorted[first..end];
            let cell = run[0].cell;
            while cursor < self.cache.trees.len() && self.cache.trees[cursor].cell < cell {
                cursor += 1;
            }
            let cached = self.cache.trees.get(cursor).copied().filter(|t| {
                t.cell == cell && t.n == run.len() && same_boxes(run, &self.cache.keys[6 * t.inst..6 * (t.inst + t.n)])
            });
            let span =
                TreeSpan { cell, inst: self.next.perm.len(), n: run.len(), node: self.next.nodes.len(), node_len: 0 };
            let node_len = if let Some(t) = cached {
                reused += 1;
                self.next.keys.extend_from_slice(&self.cache.keys[6 * t.inst..6 * (t.inst + t.n)]);
                self.next.perm.extend_from_slice(&self.cache.perm[t.inst..t.inst + t.n]);
                self.next.nodes.extend_from_slice(&self.cache.nodes[t.node..t.node + t.node_len]);
                t.node_len
            } else {
                built += 1;
                for inst in run {
                    self.next.keys.extend(inst.cell_aabb_min.map(f32::to_bits));
                    self.next.keys.extend(inst.cell_aabb_max.map(f32::to_bits));
                }
                self.items.clear();
                self.items.extend(run.iter().enumerate().map(|(k, inst)| Item {
                    centroid: [0, 1, 2].map(|a| 0.5 * (inst.cell_aabb_min[a] + inst.cell_aabb_max[a])),
                    src: k as u32,
                }));
                self.next.perm.resize(span.inst + run.len(), 0);
                self.build_scratch.clear();
                let mut out = 0usize;
                build_node(&mut self.items, run, &mut out, &mut self.next.perm[span.inst..], &mut self.build_scratch);
                // Skip pointers past the tree's last node mean "done".
                let tree_end = self.build_scratch.len() as u32;
                for node in &mut self.build_scratch {
                    if node.miss_skip >= tree_end {
                        node.miss_skip = TLAS_NONE;
                    }
                }
                self.next.nodes.extend_from_slice(&self.build_scratch);
                self.build_scratch.len()
            };
            self.next.trees.push(TreeSpan { node_len, ..span });
        }
        std::mem::swap(&mut self.cache, &mut self.next);
        self.trees_built += built;
        self.trees_reused += reused;
        if built > 0 {
            self.builds += 1;
        } else if reused > 0 {
            self.reuses += 1;
        }

        // 3. This frame's absolute indices: leaves name instances where their run sits now.
        for (t, &(first, _)) in self.cache.trees.iter().zip(&runs) {
            let root = self.nodes.len() as u32;
            self.roots.push((t.cell, root));
            self.nodes.extend(self.cache.nodes[t.node..t.node + t.node_len].iter().map(|n| {
                let count = n.leaf_info >> 24;
                TlasNode {
                    leaf_info: if count == 0 {
                        0
                    } else {
                        (count << 24) | (first as u32 + (n.leaf_info & 0x00FF_FFFF))
                    },
                    miss_skip: if n.miss_skip == TLAS_NONE { TLAS_NONE } else { root + n.miss_skip },
                    ..*n
                }
            }));
        }

        // 4. Reorder the instances (and `order`) of every tree run into leaf order.
        for (t, &(first, end)) in self.cache.trees.iter().zip(&runs) {
            let perm = &self.cache.perm[t.inst..t.inst + t.n];
            self.inst_scratch.clear();
            self.inst_scratch.extend_from_slice(&sorted[first..end]);
            self.order_scratch.clear();
            self.order_scratch.extend_from_slice(&order[first..end]);
            for (k, &src) in perm.iter().enumerate() {
                sorted[first + k] = self.inst_scratch[src as usize];
                order[first + k] = self.order_scratch[src as usize];
            }
        }
        self.runs = runs;
    }
}

/// Emit the subtree over `items` in pre-order and return nothing: `nodes` gets the nodes (a
/// node's `miss_skip` is the index after its subtree), `perm[*out..]` the source offsets of the
/// instances in leaf order, and leaves name their instances by their position in leaf order
/// (relative to the run; [`CellTlas::build`] adds where the run sits).
fn build_node(items: &mut [Item], run: &[GpuMeshInst], out: &mut usize, perm: &mut [u32], nodes: &mut Vec<TlasNode>) {
    let index = nodes.len();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for it in items.iter() {
        let inst = &run[it.src as usize];
        for a in 0..3 {
            lo[a] = lo[a].min(inst.cell_aabb_min[a]);
            hi[a] = hi[a].max(inst.cell_aabb_max[a]);
        }
    }
    nodes.push(TlasNode {
        aabb_min: lo.map(|v| v - TLAS_BOX_PAD),
        leaf_info: 0,
        aabb_max: hi.map(|v| v + TLAS_BOX_PAD),
        miss_skip: 0,
    });
    if items.len() <= TLAS_LEAF_SIZE {
        // Leaf: keep the instances in their original order (stable, so equal hits resolve the
        // same way every frame).
        items.sort_unstable_by_key(|it| it.src);
        nodes[index].leaf_info = ((items.len() as u32) << 24) | *out as u32;
        for it in items.iter() {
            perm[*out] = it.src;
            *out += 1;
        }
    } else {
        // Median split along the axis on which the centroids spread most.
        let mut c_lo = [f32::INFINITY; 3];
        let mut c_hi = [f32::NEG_INFINITY; 3];
        for it in items.iter() {
            for a in 0..3 {
                c_lo[a] = c_lo[a].min(it.centroid[a]);
                c_hi[a] = c_hi[a].max(it.centroid[a]);
            }
        }
        let ext = [c_hi[0] - c_lo[0], c_hi[1] - c_lo[1], c_hi[2] - c_lo[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]).then(a.src.cmp(&b.src)));
        let (left, right) = items.split_at_mut(mid);
        build_node(left, run, out, perm, nodes);
        build_node(right, run, out, perm, nodes);
    }
    nodes[index].miss_skip = nodes.len() as u32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use manifold_core::Rng;

    fn inst(cell: u32, lo: [f32; 3], size: f32, tag: u32) -> GpuMeshInst {
        let mut i = GpuMeshInst::zeroed();
        i.cell = cell;
        i.cell_aabb_min = lo;
        i.cell_aabb_max = lo.map(|v| v + size);
        i.meta[3] = tag;
        i
    }

    /// `n` small boxes scattered in `cell`, tagged `tag0..`.
    fn scatter(rng: &mut Rng, cell: u32, n: usize, tag0: u32) -> Vec<GpuMeshInst> {
        (0..n)
            .map(|k| inst(cell, [rng.f32(), rng.f32(), rng.f32() * 0.3], 0.02 + rng.f32() * 0.05, tag0 + k as u32))
            .collect()
    }

    /// Instances a walk of the tree of `cell` reaches for a ray that overlaps `probe`'s box test.
    fn leaves_under(tlas: &CellTlas, cell: u32, overlaps: impl Fn(&TlasNode) -> bool) -> Vec<u32> {
        let Some(&(_, root)) = tlas.roots().iter().find(|r| r.0 == cell) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut node = root;
        let mut steps = 0;
        while node != TLAS_NONE {
            steps += 1;
            assert!(steps < 100_000, "skip pointers loop");
            let n = tlas.nodes()[node as usize];
            if !overlaps(&n) {
                node = n.miss_skip;
                continue;
            }
            let count = n.leaf_info >> 24;
            if count == 0 {
                node += 1;
                continue;
            }
            let first = n.leaf_info & 0x00FF_FFFF;
            out.extend(first..first + count);
            node = n.miss_skip;
        }
        out
    }

    #[test]
    fn leaves_partition_each_big_run_and_boxes_contain_them() {
        let mut rng = Rng::new(0x125_71A5);
        let mut frame = Vec::new();
        // Cell 0: below the threshold. Cell 2: view models at the head plus a big run. Cell 5: big.
        frame.extend(scatter(&mut rng, 0, TLAS_MIN_RUN - 1, 0));
        for k in 0..3 {
            let mut vm = inst(2, [0.4, 0.4, 0.4], 0.1, 900 + k);
            vm.meta[2] = INST_FLAG_VIEWMODEL;
            frame.push(vm);
        }
        frame.extend(scatter(&mut rng, 2, 200, 1000));
        frame.extend(scatter(&mut rng, 5, 37, 5000));
        let before = frame.clone();
        let mut order: Vec<usize> = (0..frame.len()).collect();

        let mut tlas = CellTlas::default();
        tlas.build(&mut frame, &mut order);
        assert_eq!(tlas.roots().iter().map(|r| r.0).collect::<Vec<_>>(), vec![2, 5], "only the big runs");

        // `order` follows the instances, cells stay sorted, view models stay at the head.
        for (k, i) in frame.iter().enumerate() {
            assert_eq!(*i, before[order[k]]);
        }
        assert!(frame.windows(2).all(|w| w[0].cell <= w[1].cell));
        assert_eq!(&frame[..TLAS_MIN_RUN - 1], &before[..TLAS_MIN_RUN - 1], "a small run is untouched");
        let vm_at = TLAS_MIN_RUN - 1;
        assert!(frame[vm_at..vm_at + 3].iter().all(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0));

        for (cell, first, n) in [(2u32, vm_at + 3, 200usize), (5, vm_at + 3 + 200, 37)] {
            // Visiting every node reaches every instance of the run exactly once.
            let mut all = leaves_under(&tlas, cell, |_| true);
            all.sort_unstable();
            assert_eq!(all, (first as u32..(first + n) as u32).collect::<Vec<_>>(), "cell {cell}");
            // Every instance lies inside every box on the way to it: for each instance, a walk
            // that only enters boxes containing its box still reaches it.
            for (k, target) in frame.iter().enumerate().skip(first).take(n) {
                let contains = |node: &TlasNode| {
                    (0..3).all(|a| {
                        node.aabb_min[a] <= target.cell_aabb_min[a] && node.aabb_max[a] >= target.cell_aabb_max[a]
                    })
                };
                assert!(leaves_under(&tlas, cell, contains).contains(&(k as u32)), "cell {cell} instance {k}");
            }
            // Leaves hold at most TLAS_LEAF_SIZE instances.
            let root = tlas.roots().iter().find(|r| r.0 == cell).unwrap().1 as usize;
            assert!(tlas.nodes()[root..].iter().all(|n| (n.leaf_info >> 24) as usize <= TLAS_LEAF_SIZE));
        }
        // A point query reaches few instances: the tree actually prunes.
        let p = [0.5f32, 0.5, 0.1];
        let near = leaves_under(&tlas, 2, |n| (0..3).all(|a| n.aabb_min[a] <= p[a] && n.aabb_max[a] >= p[a]));
        assert!(near.len() <= 40, "a point in a 200-instance cell reaches {} instances", near.len());
    }

    #[test]
    fn unchanged_boxes_reuse_the_trees_and_changed_ones_rebuild() {
        let mut rng = Rng::new(7);
        let frame0 = scatter(&mut rng, 3, 64, 0);
        let mut tlas = CellTlas::default();
        let run = |tlas: &mut CellTlas, src: &[GpuMeshInst]| {
            let mut f = src.to_vec();
            let mut order: Vec<usize> = (0..f.len()).collect();
            tlas.build(&mut f, &mut order);
            (f, order, tlas.nodes().to_vec())
        };
        let a = run(&mut tlas, &frame0);
        assert_eq!((tlas.builds, tlas.reuses), (1, 0));
        let b = run(&mut tlas, &frame0);
        assert_eq!((tlas.builds, tlas.reuses), (1, 1));
        assert!(a == b, "a reused frame is identical");
        // Data other than the boxes (flags, transforms) does not force a rebuild.
        let mut flagged = frame0.clone();
        flagged[5].meta[2] |= 1 << 9;
        let c = run(&mut tlas, &flagged);
        assert_eq!((tlas.builds, tlas.reuses), (1, 2));
        assert_eq!(c.1, a.1);
        // One box moves: rebuilt.
        let mut moved = frame0.clone();
        moved[9].cell_aabb_min[0] += 0.25;
        moved[9].cell_aabb_max[0] += 0.25;
        let _ = run(&mut tlas, &moved);
        assert_eq!((tlas.builds, tlas.reuses), (2, 2));

        // Disabled: no trees, nothing reordered.
        tlas.set_enabled(false);
        let d = run(&mut tlas, &frame0);
        assert!(tlas.roots().is_empty() && d.2.is_empty());
        assert_eq!(d.0, frame0);
    }

    /// The run table gets the nodes after its cell rows, as texel indices, and each tree's cell
    /// points at its root.
    #[test]
    fn nodes_are_appended_to_the_run_table() {
        use crate::cell_runs::{CELL_RUNS_WIDTH, append_cell_tlas, build_cell_runs};
        let mut rng = Rng::new(23);
        let mut frame = scatter(&mut rng, 1, 5, 0);
        frame.extend(scatter(&mut rng, 300, 50, 100));
        let mut order: Vec<usize> = (0..frame.len()).collect();
        let mut tlas = CellTlas::default();
        tlas.build(&mut frame, &mut order);
        let node_count = tlas.nodes().len();
        assert!(node_count >= 13, "50 instances in leaves of 4: {node_count} nodes");

        let mut table = Vec::new();
        build_cell_runs(&frame, 400, 16_384, &mut table);
        let cell_texels = table.len();
        assert_eq!(cell_texels, 2 * CELL_RUNS_WIDTH as usize);
        let plain = table.clone();
        assert!(append_cell_tlas(&mut table, &tlas, 400, 16_384));
        assert_eq!(table.len() % CELL_RUNS_WIDTH as usize, 0, "whole rows");
        assert!(table.len() >= cell_texels + 2 * node_count);

        // Only the tree cell's fourth word changed in the cell rows.
        for (c, (a, b)) in table[..cell_texels].iter().zip(&plain).enumerate() {
            if c == 300 {
                assert_eq!((a[0], a[1], a[2]), (b[0], b[1], b[2]));
                assert_eq!(a[3] as usize, cell_texels, "the root is the first node texel");
            } else {
                assert_eq!(a, b, "cell {c}");
            }
        }
        // Walk the texels as the shader does: every instance of cell 300 is reached once.
        let (first, count) = (table[300][0], table[300][1]);
        let mut reached = Vec::new();
        let mut node = table[300][3] as usize;
        while node != 0 {
            assert!(node >= cell_texels && node.is_multiple_of(2) && node + 1 < table.len());
            let (a, b) = (table[node], table[node + 1]);
            assert!((0..3).all(|k| f32::from_bits(a[k]) <= f32::from_bits(b[k])), "min <= max");
            let n = a[3] >> 24;
            if n == 0 {
                node += 2;
            } else {
                reached.extend((a[3] & 0x00FF_FFFF)..(a[3] & 0x00FF_FFFF) + n);
                node = b[3] as usize;
            }
        }
        reached.sort_unstable();
        assert_eq!(reached, (first..first + count).collect::<Vec<_>>());

        // No room for the nodes: the table is left as it was (every run scanned linearly).
        let mut small = plain.clone();
        assert!(!append_cell_tlas(&mut small, &tlas, 400, 2));
        assert_eq!(small, plain);
    }

    /// Every instance index the leaves of `cell`'s tree hand out, sorted.
    fn handed_out(tlas: &CellTlas, cell: u32) -> Vec<u32> {
        let mut all = leaves_under(tlas, cell, |_| true);
        all.sort_unstable();
        all
    }

    /// `(first, end)` of `cell`'s non-view-model instances in `frame`.
    fn run_of(frame: &[GpuMeshInst], cell: u32) -> (u32, u32) {
        let first = frame.iter().position(|i| i.cell == cell && i.meta[2] & INST_FLAG_VIEWMODEL == 0).unwrap();
        let end = frame.iter().rposition(|i| i.cell == cell).unwrap() + 1;
        (first as u32, end as u32)
    }

    /// A reused tree must hand out the instances where they sit this frame: an earlier cell that
    /// gains or loses instances (or view models joining the head of the tree's own cell) moves
    /// the tree's run without changing any of its boxes.
    #[test]
    fn reused_trees_follow_their_run_when_it_moves() {
        let mut rng = Rng::new(0x125_F1A7);
        let tufts = scatter(&mut rng, 1, 20, 100);
        let others = scatter(&mut rng, 4, 30, 500);
        let small = scatter(&mut rng, 0, 8, 0);
        let mut tlas = CellTlas::default();
        // (instances in cell 0, view models at the head of cell 1)
        for (step, &(n0, vms)) in [(5usize, 0u32), (4, 0), (6, 0), (6, 2), (0, 1), (5, 0)].iter().enumerate() {
            let mut frame: Vec<GpuMeshInst> = small[..n0].to_vec();
            for k in 0..vms {
                let mut vm = inst(1, [0.4, 0.4, 0.4], 0.1, 900 + k);
                vm.meta[2] = INST_FLAG_VIEWMODEL;
                frame.push(vm);
            }
            frame.extend_from_slice(&tufts);
            frame.extend_from_slice(&others);
            let before = frame.clone();
            let mut order: Vec<usize> = (0..frame.len()).collect();
            tlas.build(&mut frame, &mut order);
            for (k, i) in frame.iter().enumerate() {
                assert_eq!(*i, before[order[k]], "step {step}: order follows the instances");
            }
            for cell in [1u32, 4] {
                let (first, end) = run_of(&frame, cell);
                assert_eq!(
                    handed_out(&tlas, cell),
                    (first..end).collect::<Vec<_>>(),
                    "step {step}: cell {cell}'s leaves must hand out its current run [{first}, {end})"
                );
            }
        }
        // The boxes never changed: built once, then reused every frame.
        assert_eq!((tlas.builds, tlas.reuses), (1, 5));
    }

    /// Trees are kept per cell: a box moving in one crowded cell rebuilds that cell's tree only.
    #[test]
    fn a_change_in_one_cell_rebuilds_only_its_tree() {
        let mut rng = Rng::new(0x125_CE11);
        let a = scatter(&mut rng, 2, 40, 0);
        let b = scatter(&mut rng, 7, 40, 100);
        let c = scatter(&mut rng, 9, 40, 200);
        let mut tlas = CellTlas::default();
        let build = |tlas: &mut CellTlas, cells: &[&[GpuMeshInst]]| {
            let mut frame: Vec<GpuMeshInst> = cells.concat();
            let mut order: Vec<usize> = (0..frame.len()).collect();
            tlas.build(&mut frame, &mut order);
            frame
        };
        let f0 = build(&mut tlas, &[&a, &b, &c]);
        assert_eq!((tlas.trees_built, tlas.trees_reused), (3, 0));
        let mut b2 = b.clone();
        b2[3].cell_aabb_min[1] += 0.1;
        b2[3].cell_aabb_max[1] += 0.1;
        let f1 = build(&mut tlas, &[&a, &b2, &c]);
        assert_eq!((tlas.trees_built, tlas.trees_reused), (4, 2), "only cell 7's tree is rebuilt");
        assert_eq!((tlas.builds, tlas.reuses), (2, 0));
        assert_eq!(&f1[..40], &f0[..40], "cell 2 keeps its leaf order");
        assert_eq!(&f1[80..], &f0[80..], "cell 9 keeps its leaf order");
        for cell in [2u32, 7, 9] {
            let (first, end) = run_of(&f1, cell);
            assert_eq!(handed_out(&tlas, cell), (first..end).collect::<Vec<_>>(), "cell {cell}");
        }
        // A cell dropping below the threshold loses its tree; the others stay reused.
        let f2 = build(&mut tlas, &[&a, &b2[..5], &c]);
        assert_eq!(tlas.roots().iter().map(|r| r.0).collect::<Vec<_>>(), vec![2, 9]);
        assert_eq!((tlas.trees_built, tlas.trees_reused), (4, 4));
        assert_eq!(&f2[40..45], &b2[..5], "the small run is left alone");
        let (first, end) = run_of(&f2, 9);
        assert_eq!(handed_out(&tlas, 9), (first..end).collect::<Vec<_>>());
    }

    #[test]
    fn non_finite_boxes_keep_the_linear_scan() {
        let mut rng = Rng::new(11);
        let mut frame = scatter(&mut rng, 1, 30, 0);
        frame[4].cell_aabb_max[2] = f32::NAN;
        let before = frame.clone();
        let mut order: Vec<usize> = (0..frame.len()).collect();
        let mut tlas = CellTlas::default();
        tlas.build(&mut frame, &mut order);
        assert!(tlas.roots().is_empty());
        assert!(frame.iter().zip(&before).all(|(a, b)| a.meta == b.meta), "left in place");
    }
}
