//! Per-registry persistent frame builder state: shared static mesh pool, pool budget, static
//! placement instance cache, build counter, and counted build statistics (`FrameBuildStats`).

use crate::bvh::{BuiltBvh, GpuMeshInst, MeshPool};
use manifold_core::world::{Cell, CellId, World};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Builds without use after which a cached placement entry or an unused pool entry (when over
/// budget) is dropped.
pub const CACHE_KEEP_BUILDS: u64 = 8;

/// Default [`crate::AssetRegistry::mesh_pool_budget`] in triangles (`1,048,576`, 96 MiB of
/// triangles, fitting inside `wgpu::Limits::default()`'s 128 MiB storage binding).
pub const DEFAULT_MESH_POOL_BUDGET_TRIS: usize = 1 << 20;

/// Builds after which an animated mesh's cached BVH topology is rebuilt from the current pose.
pub const TOPOLOGY_MAX_AGE_BUILDS: u64 = 30;

/// Below this many triangles across the animated poses a build has to evaluate, posing stays on
/// the calling thread.
pub const POSE_PARALLEL_MIN_TRIS: usize = 16_384;

/// Maximum number of threads one frame build uses for posing animated meshes (the calling thread
/// and workers of the persistent posing pool, which has one fewer than this; see
/// [`crate::POSE_MIN_TRIS_PER_THREAD`] for automatic mode).
pub const MAX_POSE_THREADS: usize = 8;

/// An animated `(mesh, clip)`'s current BVH topology used for refits across frames.
pub(crate) struct PoseTopology {
    pub(crate) bvh: BuiltBvh,
    pub(crate) built_at: u64,
    pub(crate) last_used: u64,
}

/// Counted work done by the last [`crate::AssetRegistry::build_gpu_frame_with_clips`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameBuildStats {
    /// Total placement entries given to the build (including any expanded shadow-proxy placements).
    pub placements: usize,
    /// Distinct static meshes appended to the shared [`MeshPool`] by this build.
    pub pool_appends: usize,
    /// Number of pool compactions run by this build.
    pub pool_compactions: usize,
    /// Distinct posed BVHs appended to the frame's own dynamic tail.
    pub tail_bvhs: usize,
    /// Total triangles appended to the frame's own dynamic tail.
    pub tail_tris: usize,
    /// Static world placements whose instances were reused from the placement cache.
    pub instances_reused: usize,
    /// Static world placements whose instances were freshly unfolded and cached.
    pub instances_rebuilt: usize,
    /// Unused pool entries dropped during a budget compaction in this build.
    pub pool_evictions: usize,
    /// Distinct animated/tail poses in this frame: the ones this build evaluated and the ones it
    /// reused (`poses_reused`).
    pub poses: usize,
    /// Animated poses (skinned or node-animated) whose BVH was refit from a cached topology (or
    /// the rest BVH).
    pub poses_refit: usize,
    /// Animated poses rebuilt with the SAH (new topology, periodic refresh, or area doubling).
    pub poses_rebuilt: usize,
    /// Meshes without animation that the static pool refused, appended from their rest BVH.
    pub poses_rigid: usize,
    /// Number of threads used for posing in this build (`1` when run inline on the calling thread).
    pub pose_threads: usize,
    /// Distinct poses of this frame that an earlier build had already posed and that were taken
    /// from the pose cache (counted in `poses`, in none of `poses_refit` / `poses_rebuilt` /
    /// `poses_rigid`).
    pub poses_reused: usize,
}

/// Wall time of the last [`crate::AssetRegistry::build_gpu_frame_with_clips`] call, in
/// nanoseconds, measured on the calling thread. The three phases add up to at most `total_ns`
/// (the rest is expanding mesh groups and shadow proxies, and waiting for the frame lock). Read
/// it with [`crate::AssetRegistry::frame_build_timings`]; the counts are in [`FrameBuildStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameBuildTimings {
    /// The whole call.
    pub total_ns: u64,
    /// Static-mesh pool pass: appends, compactions and budget evictions.
    pub pool_ns: u64,
    /// Posing animated and skinned meshes (worker threads included, as wall time) and appending
    /// their BVHs to the frame's tail.
    pub pose_ns: u64,
    /// Placement pass: unfolding instances or reusing them from the cache, and emissive lights.
    pub instances_ns: u64,
}

impl FrameBuildTimings {
    /// `total_ns` in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1.0e6
    }
}

/// Every input of one `place_bvh_instance_in_world_tilted` call, stored as exact bit patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PlacementKey {
    pub(crate) mesh_id: u16,
    pub(crate) bvh_root: u32,
    pub(crate) node_count: u32,
    pub(crate) first_tri: u32,
    pub(crate) aabb: [u32; 6],
    pub(crate) cell: CellId,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) yaw: u32,
    pub(crate) mirror: bool,
    pub(crate) z_base: u32,
    pub(crate) floor_z: u32,
    pub(crate) scale: u32,
    pub(crate) pitch: u32,
    pub(crate) roll: u32,
    pub(crate) highlighted: bool,
}

/// Cached output and visited-cell topology signatures for one static world placement.
pub(crate) struct CachedPlacement {
    instances: Vec<GpuMeshInst>,
    cells: Vec<CellId>,
    sigs: Vec<u64>,
    last_used: u64,
}

#[derive(Default)]
struct SigMemo {
    sig: Vec<u64>,
    build: Vec<u64>,
}

impl SigMemo {
    fn begin(&mut self, world_len: usize) {
        self.sig.resize(world_len, 0);
        self.build.resize(world_len, 0);
    }

    #[inline]
    fn get(&mut self, world: &World, cell: CellId, build: u64) -> Option<u64> {
        let i = cell as usize;
        if i >= world.len() {
            return None;
        }
        if self.build[i] != build {
            self.sig[i] = cell_topology_sig(world.cell(cell));
            self.build[i] = build;
        }
        Some(self.sig[i])
    }
}

/// Per-registry cache of unfolded instances for static world placements.
#[derive(Default)]
pub(crate) struct InstanceCache {
    map: HashMap<PlacementKey, CachedPlacement>,
    memo: SigMemo,
}

impl InstanceCache {
    pub(crate) fn begin(&mut self, world_len: usize) {
        self.memo.begin(world_len);
    }

    /// Return cached instances when `key` is present and every visited cell's topology signature
    /// still matches `world`; on any mismatch, remove the stale entry and return `None`.
    pub(crate) fn lookup(&mut self, key: PlacementKey, world: &World, build: u64) -> Option<&[GpuMeshInst]> {
        if let Entry::Occupied(occ) = self.map.entry(key) {
            let valid = {
                let entry = occ.get();
                entry.cells.iter().zip(&entry.sigs).all(|(&c, &s)| self.memo.get(world, c, build) == Some(s))
            };
            if valid {
                let entry = occ.into_mut();
                entry.last_used = build;
                return Some(&entry.instances);
            }
            occ.remove();
        }
        None
    }

    /// Store the freshly computed `instances` and their visited cells' signatures.
    pub(crate) fn store(
        &mut self,
        key: PlacementKey,
        instances: &[GpuMeshInst],
        cells: &[CellId],
        world: &World,
        build: u64,
    ) {
        let mut sigs = Vec::with_capacity(cells.len());
        for &c in cells {
            let Some(s) = self.memo.get(world, c, build) else {
                return;
            };
            sigs.push(s);
        }
        self.map.insert(
            key,
            CachedPlacement { instances: instances.to_vec(), cells: cells.to_vec(), sigs, last_used: build },
        );
    }

    /// Drop entries not used in the last [`CACHE_KEEP_BUILDS`] builds.
    pub(crate) fn end(&mut self, build: u64) {
        self.map.retain(|_, e| build.saturating_sub(e.last_used) < CACHE_KEEP_BUILDS);
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 64-bit signature of everything `topo::unfold_all` (with `pass_sight`) reads from one cell:
/// each edge's `to`, `to_edge`, `flip`, `dz.to_bits()`, and `kind.see_through()`.
pub(crate) fn cell_topology_sig(cell: &Cell) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for e in &cell.edges {
        let packed = (e.to as u64)
            | ((e.to_edge as u64) << 32)
            | ((e.flip as u64) << 40)
            | ((e.kind.see_through() as u64) << 41);
        h = splitmix64(h ^ packed);
        h = splitmix64(h ^ (e.dz.to_bits() as u64));
    }
    h
}

/// Per-registry state of the frame builder, behind a [`Mutex`] because frames are built through
/// `&AssetRegistry`. Cloning a registry copies configuration fields (`pool_budget_tris`) and
/// starts caches fresh (with a new pool uid).
pub(crate) struct FrameState {
    pub(crate) pool: Arc<MeshPool>,
    /// Build number incremented at the start of every build (1 for the first).
    pub(crate) builds: u64,
    /// Build number in which each pool entry (by registry mesh index) was last used.
    pub(crate) pool_last_used: Vec<u64>,
    /// Layout flags of each pool entry's nodes (by registry mesh index; `INST_FLAG_ORDERED_BVH`
    /// and `INST_FLAG_CLIPPED_BVH`), stamped on its instances. Valid while the entry is live.
    pub(crate) pool_layout: Vec<u32>,
    pub(crate) stats: FrameBuildStats,
    pub(crate) timings: FrameBuildTimings,
    pub(crate) instance_cache: InstanceCache,
    pub(crate) pool_budget_tris: usize,
    pub(crate) warned_pool_budget: bool,
    /// Per `(mesh_idx, pose_clip_key)` cached SAH topology for refits of animated meshes.
    pub(crate) topologies: HashMap<(usize, u32), PoseTopology>,
    /// Posed BVHs of the last builds and spare posing buffers.
    pub(crate) pose_cache: crate::pose_pool::PoseCache,
    /// Emptied frames handed back by `AssetRegistry::recycle_gpu_frame`, whose allocations the
    /// next builds use.
    pub(crate) spare_frames: Vec<crate::bvh::MeshGpuFrame>,
    /// Configured worker thread count for posing (`0` = automatic, up to [`MAX_POSE_THREADS`]).
    pub(crate) pose_threads: usize,
    /// Material-table revision for which `emissive_cache` was populated.
    pub(crate) emissive_cache_rev: u64,
    /// Cached local-space emissive area-light fits for static meshes (indexed by registry mesh id).
    pub(crate) emissive_cache: HashMap<usize, crate::bvh::EmissiveFit>,
    /// Texture revisions `(std, large, huge)` for which `tex_mean_cache` was populated.
    pub(crate) tex_mean_cache_rev: (u64, u64, u64),
    /// Cached mean linear RGB per absolute mesh texture layer word.
    pub(crate) tex_mean_cache: HashMap<u32, [f32; 3]>,
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            pool: Arc::new(MeshPool::new()),
            builds: 0,
            pool_last_used: Vec::new(),
            pool_layout: Vec::new(),
            stats: FrameBuildStats::default(),
            timings: FrameBuildTimings::default(),
            instance_cache: InstanceCache::default(),
            pool_budget_tris: DEFAULT_MESH_POOL_BUDGET_TRIS,
            warned_pool_budget: false,
            topologies: HashMap::new(),
            pose_cache: crate::pose_pool::PoseCache::default(),
            spare_frames: Vec::new(),
            pose_threads: 0,
            emissive_cache_rev: u64::MAX,
            emissive_cache: HashMap::new(),
            tex_mean_cache_rev: (u64::MAX, u64::MAX, u64::MAX),
            tex_mean_cache: HashMap::new(),
        }
    }
}

/// Interior-mutable wrapper around [`FrameState`] that keeps `AssetRegistry: Clone + Debug`.
pub(crate) struct FrameStateCell(Mutex<FrameState>);

impl Default for FrameStateCell {
    fn default() -> Self {
        Self(Mutex::new(FrameState::default()))
    }
}

impl FrameStateCell {
    pub(crate) fn lock(&self) -> MutexGuard<'_, FrameState> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn get_mut(&mut self) -> &mut FrameState {
        self.0.get_mut().unwrap_or_else(|e| e.into_inner())
    }
}

impl Clone for FrameStateCell {
    fn clone(&self) -> Self {
        let st = self.lock();
        let budget = st.pool_budget_tris;
        let pose_threads = st.pose_threads;
        Self(Mutex::new(FrameState { pool_budget_tris: budget, pose_threads, ..FrameState::default() }))
    }
}

impl fmt::Debug for FrameStateCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.lock();
        write!(
            f,
            "FrameState {{ pool: {:?}, builds: {}, pool_budget_tris: {} }}",
            st.pool, st.builds, st.pool_budget_tris
        )
    }
}

#[cfg(test)]
mod tests {
    use super::cell_topology_sig;
    use manifold_core::visuals::{EdgeVisuals, FrameTint};
    use manifold_core::world::{Cell, Edge, EdgeKind, Light};

    #[test]
    fn cell_signature_reads_only_what_the_unfold_reads() {
        let mut base = Cell::default();
        base.edges[0] = Edge {
            to: 4,
            to_edge: 2,
            flip: false,
            kind: EdgeKind::Door,
            dz: 0.0,
            decor: 0,
            decor_seed: 0,
            visuals: EdgeVisuals::default(),
            no_return: false,
        };
        let sig0 = cell_topology_sig(&base);

        // Non-topological fields do not change the signature.
        let mut cosmetic = base.clone();
        cosmetic.edges[0].decor = 7;
        cosmetic.edges[0].decor_seed = 99;
        cosmetic.edges[0].visuals =
            EdgeVisuals { wall_mat: Some(5), frame_tint: Some(FrameTint { rgb: [1.0, 0.2, 0.1], strength: 0.5 }) };
        cosmetic.edges[0].no_return = true;
        cosmetic.wall_mat = 42;
        cosmetic.light = Light::On;
        assert_eq!(cell_topology_sig(&cosmetic), sig0, "cosmetic/visual edits must not alter signature");

        // Door -> Window (both see_through() == true) keeps the signature equal.
        let mut window = base.clone();
        window.edges[0].kind = EdgeKind::Window;
        assert!(EdgeKind::Door.see_through() && EdgeKind::Window.see_through());
        assert_eq!(cell_topology_sig(&window), sig0, "Door -> Window (both see-through) must stay equal");

        // Every topological field that unfold_all / pass_sight reads changes the signature.
        let mut diff_to = base.clone();
        diff_to.edges[0].to = 5;
        assert_ne!(cell_topology_sig(&diff_to), sig0, "to");

        let mut diff_to_edge = base.clone();
        diff_to_edge.edges[0].to_edge = 3;
        assert_ne!(cell_topology_sig(&diff_to_edge), sig0, "to_edge");

        let mut diff_flip = base.clone();
        diff_flip.edges[0].flip = true;
        assert_ne!(cell_topology_sig(&diff_flip), sig0, "flip");

        let mut diff_dz = base.clone();
        diff_dz.edges[0].dz = 0.25;
        assert_ne!(cell_topology_sig(&diff_dz), sig0, "dz");

        let mut diff_kind = base.clone();
        diff_kind.edges[0].kind = EdgeKind::Wall;
        assert!(!EdgeKind::Wall.see_through());
        assert_ne!(cell_topology_sig(&diff_kind), sig0, "see-through -> opaque kind");
    }
}
