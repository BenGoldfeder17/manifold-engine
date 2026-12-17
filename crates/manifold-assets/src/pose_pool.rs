//! What the frame builder keeps between builds to pose animated meshes: one persistent worker
//! pool for the process, the posed BVH of every pose of the last builds (an unchanged pose is not
//! posed again) and the allocations of the poses that went away (the next pose is written over
//! them).

use crate::bvh::{BuiltBvh, GpuBvhNode, GpuMeshTri, MeshGpuFrame, append_bvh_to_frame, write_rebased};
use crate::gltf_mesh::{MeshAsset, PoseKind};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// In automatic mode a frame build uses one posing thread per this many triangles to pose (and
/// never more than [`crate::MAX_POSE_THREADS`], the core count or the number of poses): below it,
/// waking another thread costs more than the posing it takes over.
pub const POSE_MIN_TRIS_PER_THREAD: usize = 16_384;

/// A posed BVH is kept for this many builds after the last one that used it (so two views built
/// in turn each find their own poses again); after that its buffers go to the next pose.
pub const POSE_KEEP_BUILDS: u64 = 2;

/// Copying posed BVHs into a frame is spread over threads only from this many triangles per
/// thread (about 6 MiB).
const APPEND_MIN_TRIS_PER_THREAD: usize = 16_384;

/// Posing threads of a build in automatic mode: `jobs` poses to evaluate with `total_tris`
/// triangles in all on a machine with `cores` cores.
pub(crate) fn auto_pose_threads(jobs: usize, total_tris: usize, cores: usize) -> usize {
    cores.min(crate::MAX_POSE_THREADS).min(jobs).min(total_tris / POSE_MIN_TRIS_PER_THREAD).max(1)
}

/// The process-wide posing workers (`manifold-pose-N`), started on first use and kept:
/// [`crate::MAX_POSE_THREADS`] `- 1` of them, because the thread building the frame works too (so
/// at most that many threads, and that many per-thread posing scratch buffers, exist whatever the
/// core count). `None` when the threads cannot be started (posing then runs on the calling
/// thread).
fn workers() -> Option<&'static rayon_core::ThreadPool> {
    static POOL: OnceLock<Option<rayon_core::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon_core::ThreadPoolBuilder::new()
            .num_threads(crate::MAX_POSE_THREADS.saturating_sub(1).max(1))
            .thread_name(|i| format!("manifold-pose-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Run `task(0)`, ..., `task(count - 1)`, each once, on up to `threads` threads (the caller and
/// pool workers; never more than [`crate::MAX_POSE_THREADS`]). Each thread claims the next index
/// when it is free, so one slow task holds up nothing else; start the costly ones at low indices.
/// A panic in a task is re-raised here. Returns the number of threads that ran tasks (`1` when
/// everything ran on the calling thread).
pub(crate) fn run_claimed(threads: usize, count: usize, task: &(dyn Fn(usize) + Sync)) -> usize {
    let threads = threads.min(count).min(crate::MAX_POSE_THREADS);
    let pool = if threads > 1 { workers() } else { None };
    let Some(pool) = pool else {
        (0..count).for_each(task);
        return 1;
    };
    let next = AtomicUsize::new(0);
    let claim = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            task(i);
        }
    };
    if rayon_core::current_thread_index().is_some() && pool.current_thread_index().is_none() {
        // The caller is a worker of another rayon pool: waiting for the posing pool, it would run
        // jobs of its own pool, and one that builds a frame on the same registry would wait for
        // the frame lock this caller holds. Threads of its own do not do that.
        std::thread::scope(|s| {
            let helpers: Vec<_> = (1..threads).map(|_| s.spawn(claim)).collect();
            claim();
            for helper in helpers {
                if let Err(payload) = helper.join() {
                    std::panic::resume_unwind(payload);
                }
            }
        });
        return threads;
    }
    pool.in_place_scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|_| claim());
        }
        claim();
    });
    threads
}

/// Everything of `asset` outside its geometry and animation that a posed triangle carries
/// (normalisation, texture bases, material ids and the per-part material bits), with the triangle
/// count: a cached pose is used only while this is what it was posed with.
pub(crate) fn pose_signature(asset: &MeshAsset) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    };
    mix(asset.rest_bvh.tris.len() as u64);
    mix(u64::from(asset.norm_scale.to_bits()));
    for v in asset.norm_offset {
        mix(u64::from(v.to_bits()));
    }
    mix(u64::from(asset.tex_base) | (u64::from(asset.large_tex_base) << 32));
    mix(u64::from(asset.huge_tex_base) | ((asset.coord_space as u64) << 32));
    for part in 0..asset.parts.len() {
        // What a posed triangle carries above its metallic and cut-out bytes: the material id,
        // the material's shadow / secondary ray bits, transmission, line and double-sided.
        mix(u64::from(crate::tri_material_bits::pack_material_bits(asset, part, 0)));
    }
    h
}

/// One pose kept from the build that made it.
pub(crate) struct PoseSlot {
    pub(crate) bvh: BuiltBvh,
    signature: u64,
    last_used: u64,
}

/// Spare buffers are kept for at most the largest frame tail of this many recent builds.
const SPARE_TAIL_BUILDS: usize = POSE_KEEP_BUILDS as usize + 2;

/// Posed BVHs by `(mesh, clip key, time bits)` (the frame builder's pose key) and spare buffers.
#[derive(Default)]
pub(crate) struct PoseCache {
    slots: HashMap<(usize, u32, u32), PoseSlot>,
    spare: Vec<BuiltBvh>,
    /// Posed triangles in the frame tails of the last [`SPARE_TAIL_BUILDS`] builds, oldest first.
    recent_tails: Vec<usize>,
}

impl PoseCache {
    /// Start build `build`: poses last used more than [`POSE_KEEP_BUILDS`] builds ago become spare
    /// buffers.
    pub(crate) fn begin(&mut self, build: u64) {
        self.spare_slots_older_than(build, POSE_KEEP_BUILDS);
    }

    /// Call once build `build` has taken every pose it reuses: a pose it did not use that is
    /// [`POSE_KEEP_BUILDS`] builds old would expire before the next build could use it, so its
    /// buffers become spare now, for the poses this build makes (with everything moving, the
    /// cache then holds two builds' poses, not three).
    pub(crate) fn retire_unreachable(&mut self, build: u64) {
        self.spare_slots_older_than(build, POSE_KEEP_BUILDS.saturating_sub(1));
    }

    fn spare_slots_older_than(&mut self, build: u64, age: u64) {
        let spare = &mut self.spare;
        self.slots.retain(|_, slot| {
            let keep = build.saturating_sub(slot.last_used) <= age;
            if !keep {
                spare.push(std::mem::replace(&mut slot.bvh, BuiltBvh::empty()));
            }
            keep
        });
    }

    /// `true` when the pose `key` is held and was made from a mesh with this `signature`; it then
    /// counts as used by build `build`. A pose made from anything else is dropped.
    pub(crate) fn reuse(&mut self, key: (usize, u32, u32), signature: u64, build: u64) -> bool {
        match self.slots.get_mut(&key) {
            Some(slot) if slot.signature == signature => {
                slot.last_used = build;
                true
            }
            Some(_) => {
                if let Some(slot) = self.slots.remove(&key) {
                    self.spare.push(slot.bvh);
                }
                false
            }
            None => false,
        }
    }

    /// A buffer to pose `tris` triangles into: the smallest spare one that holds them, else any
    /// spare one, else a new one.
    pub(crate) fn take_buffer(&mut self, tris: usize) -> BuiltBvh {
        let fit = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tris.capacity() >= tris)
            .min_by_key(|(_, b)| b.tris.capacity())
            .map(|(i, _)| i);
        match fit {
            Some(i) => self.spare.swap_remove(i),
            None => self.spare.pop().unwrap_or_else(BuiltBvh::empty),
        }
    }

    pub(crate) fn insert(&mut self, key: (usize, u32, u32), bvh: BuiltBvh, signature: u64, build: u64) {
        if let Some(old) = self.slots.insert(key, PoseSlot { bvh, signature, last_used: build }) {
            self.spare.push(old.bvh);
        }
    }

    pub(crate) fn get(&self, key: &(usize, u32, u32)) -> Option<&BuiltBvh> {
        self.slots.get(key).map(|slot| &slot.bvh)
    }

    /// Forget every pose of registry mesh `mesh` (its geometry changed).
    pub(crate) fn invalidate_mesh(&mut self, mesh: usize) {
        let spare = &mut self.spare;
        self.slots.retain(|&(m, _, _), slot| {
            if m == mesh {
                spare.push(std::mem::replace(&mut slot.bvh, BuiltBvh::empty()));
            }
            m != mesh
        });
    }

    /// End build `build`, whose frame tail holds `tail_tris` cached posed triangles. The next
    /// build poses into spare buffers and into the poses of the build before this one (they
    /// expire then unless that build reuses them), so spare buffers are kept only up to the
    /// largest tail of the last few builds less those poses: with everything moving none are
    /// kept, and they shrink with the scene. Then at most `budget_tris` triangles are held: spare
    /// buffers go first, then the poses this build did not use, then (a frame with more posed
    /// triangles than the budget) everything.
    pub(crate) fn end(&mut self, build: u64, budget_tris: usize, tail_tris: usize) {
        if self.recent_tails.len() >= SPARE_TAIL_BUILDS {
            self.recent_tails.remove(0);
        }
        self.recent_tails.push(tail_tris);
        let retiring: usize = self.slots.values().filter(|s| s.last_used < build).map(|s| s.bvh.tris.capacity()).sum();
        let spare_cap = self.recent_tails.iter().copied().max().unwrap_or(0).saturating_sub(retiring);
        let mut spare_tris: usize = self.spare.iter().map(|b| b.tris.capacity()).sum();
        while spare_tris > spare_cap {
            let Some(b) = self.spare.pop() else {
                break;
            };
            spare_tris -= b.tris.capacity();
        }

        let held = |slots: &HashMap<(usize, u32, u32), PoseSlot>| -> usize {
            slots.values().map(|s| s.bvh.tris.capacity()).sum()
        };
        let mut total = held(&self.slots) + spare_tris;
        while total > budget_tris {
            let Some(b) = self.spare.pop() else {
                break;
            };
            total -= b.tris.capacity();
        }
        if total > budget_tris {
            self.slots.retain(|_, slot| slot.last_used == build);
            if held(&self.slots) > budget_tris {
                self.slots.clear();
            }
        }
    }

    /// Triangles held in poses and in spare buffers (their capacity).
    pub(crate) fn held_tris(&self) -> usize {
        self.slots.values().map(|s| s.bvh.tris.capacity()).sum::<usize>()
            + self.spare.iter().map(|b| b.tris.capacity()).sum::<usize>()
    }
}

/// One pose a build has to evaluate and the buffer it is written to.
pub(crate) struct PoseOutput {
    pub(crate) bvh: BuiltBvh,
    pub(crate) kind: PoseKind,
}

/// Make `sources`, in order, the dynamic tail of `frame` (its `nodes` and `tris`, whose earlier
/// contents are discarded and whose allocations are reused), each as [`append_bvh_to_frame`]
/// writes it, on up to `threads` threads. Returns each one's `(bvh_root_idx, first_tri)` at
/// frame-global indices.
pub(crate) fn fill_frame_tail(frame: &mut MeshGpuFrame, sources: &[&BuiltBvh], threads: usize) -> Vec<(u32, u32)> {
    let total_tris: usize = sources.iter().map(|b| b.tris.len()).sum();
    let total_nodes: usize = sources.iter().map(|b| b.nodes.len()).sum();
    let threads = threads.min(sources.len()).min(total_tris / APPEND_MIN_TRIS_PER_THREAD).max(1);
    let mut spans = Vec::with_capacity(sources.len());
    if threads <= 1 {
        frame.nodes.clear();
        frame.tris.clear();
        frame.nodes.reserve(total_nodes);
        frame.tris.reserve(total_tris);
        for bvh in sources {
            let first_tri = frame.tri_count() as u32;
            let (root, _) = append_bvh_to_frame(frame, bvh);
            spans.push((root, first_tri));
        }
        return spans;
    }

    // Size the tail once (every element is overwritten below, so what a recycled frame still
    // holds is not cleared first), cut it into one disjoint piece per BVH and let the threads
    // fill the pieces.
    type Piece<'a> = (&'a mut [GpuBvhNode], &'a mut [GpuMeshTri], u32, u32, &'a BuiltBvh);
    let (mut node_base, mut tri_base) = frame.dynamic_base();
    sized_for_overwrite(&mut frame.nodes, total_nodes);
    sized_for_overwrite(&mut frame.tris, total_tris);
    let mut rest_nodes = frame.nodes.as_mut_slice();
    let mut rest_tris = frame.tris.as_mut_slice();
    let mut pieces: Vec<Mutex<Option<Piece<'_>>>> = Vec::with_capacity(sources.len());
    for bvh in sources {
        let (nodes, tail_nodes) = std::mem::take(&mut rest_nodes).split_at_mut(bvh.nodes.len());
        let (tris, tail_tris) = std::mem::take(&mut rest_tris).split_at_mut(bvh.tris.len());
        rest_nodes = tail_nodes;
        rest_tris = tail_tris;
        spans.push((node_base, tri_base));
        pieces.push(Mutex::new(Some((nodes, tris, node_base, tri_base, bvh))));
        node_base += bvh.nodes.len() as u32;
        tri_base += bvh.tris.len() as u32;
    }
    run_claimed(threads, pieces.len(), &|i| {
        let piece = pieces[i].lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((nodes, tris, node_base, tri_base, bvh)) = piece {
            write_rebased(nodes, tris, node_base, tri_base, bvh);
        }
    });
    spans
}

/// Make `v` `len` long for its elements to be overwritten. Within its capacity only the growth is
/// zeroed; past it, `v` is replaced by a zeroed allocation from the system, whose pages are zero
/// already and are first touched by the threads that write them (filling a fresh frame's
/// megabytes with zeros on one thread first would cost about as much as copying them).
fn sized_for_overwrite<T: bytemuck::Zeroable + Clone>(v: &mut Vec<T>, len: usize) {
    if v.capacity() >= len {
        v.resize(len, T::zeroed());
    } else {
        *v = bytemuck::allocation::zeroed_vec(len);
    }
}

/// Frames handed back with [`crate::AssetRegistry::recycle_gpu_frame`] that are kept for the next
/// builds (one per split-screen view).
pub(crate) const MAX_SPARE_FRAMES: usize = 4;

/// `frame` emptied for another build, keeping its allocations (its `nodes` and `tris` are left
/// for [`fill_frame_tail`] to overwrite).
pub(crate) fn emptied_for_reuse(mut frame: MeshGpuFrame) -> MeshGpuFrame {
    frame.pool = None;
    frame.instances.clear();
    frame.instance_motion_keys.clear();
    frame.deform_bvhs.clear();
    frame.emissive_lights.clear();
    frame
}

#[cfg(test)]
mod tests {
    use super::{POSE_KEEP_BUILDS, POSE_MIN_TRIS_PER_THREAD, PoseCache, auto_pose_threads, run_claimed};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// One build of `cache` showing `poses` (each `tris` triangles): reused poses are taken, the
    /// others posed into a buffer as the frame builder does. Returns how many were reused.
    fn cache_build(cache: &mut PoseCache, build: u64, poses: &[(usize, u32, u32)], tris: usize) -> usize {
        cache.begin(build);
        let fresh: Vec<_> = poses.iter().copied().filter(|&key| !cache.reuse(key, 7, build)).collect();
        cache.retire_unreachable(build);
        for &key in &fresh {
            let mut bvh = cache.take_buffer(tris);
            bvh.tris.clear();
            bvh.tris.reserve_exact(tris);
            cache.insert(key, bvh, 7, build);
        }
        cache.end(build, usize::MAX, poses.len() * tris);
        poses.len() - fresh.len()
    }

    #[test]
    fn with_everything_moving_two_builds_of_poses_are_held() {
        let mut cache = PoseCache::default();
        for build in 1..20u64 {
            let poses: Vec<_> = (0..4).map(|m| (m, 0, build as u32)).collect();
            assert_eq!(cache_build(&mut cache, build, &poses, 1_000), 0);
            assert_eq!(cache.held_tris(), 1_000 * 4 * (build as usize).min(2), "build {build}");
        }
    }

    #[test]
    fn alternating_views_keep_their_own_poses() {
        // Two views built in turn: four actors moving in both, and a pose only view 0 shows,
        // which stands still (a view model at a fixed time).
        let mut cache = PoseCache::default();
        let mut build = 0u64;
        for frame in 0..10u32 {
            for view in 0..2 {
                build += 1;
                let mut poses: Vec<_> = (0..4).map(|m| (m, 0, frame)).collect();
                if view == 0 {
                    poses.push((9, 0, 0));
                }
                let reused = cache_build(&mut cache, build, &poses, 1_000);
                let expect = match (frame, view) {
                    (0, 0) => 0,
                    (_, 0) => 1,
                    _ => 4,
                };
                assert_eq!(reused, expect, "frame {frame}, view {view}");
                assert!(cache.held_tris() <= 10_000, "frame {frame}, view {view}: {}", cache.held_tris());
            }
        }
    }

    #[test]
    fn spare_buffers_shrink_with_the_scene() {
        let mut cache = PoseCache::default();
        for build in 1..=6u64 {
            let poses: Vec<_> = (0..8).map(|m| (m, 0, build as u32)).collect();
            cache_build(&mut cache, build, &poses, 1_000);
        }
        assert_eq!(cache.held_tris(), 16_000);
        // One actor left: within a few builds the cache holds its last two poses only.
        for build in 7..=20u64 {
            cache_build(&mut cache, build, &[(0, 0, build as u32)], 1_000);
            if build >= 7 + super::SPARE_TAIL_BUILDS as u64 + POSE_KEEP_BUILDS {
                assert_eq!(cache.held_tris(), 2_000, "build {build}");
            }
        }
    }

    #[test]
    fn threads_used_are_reported_and_capped() {
        assert_eq!(run_claimed(1, 100, &|_| {}), 1);
        assert_eq!(run_claimed(4, 0, &|_| {}), 1);
        assert_eq!(run_claimed(3, 2, &|_| {}), 2, "never more than the tasks");
        // However many are asked for, at most MAX_POSE_THREADS threads run tasks.
        let seen = std::sync::Mutex::new(std::collections::HashSet::new());
        let used = run_claimed(64, 200, &|_| {
            seen.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_micros(200));
        });
        assert_eq!(used, crate::MAX_POSE_THREADS);
        let distinct = seen.lock().unwrap().len();
        assert!((1..=used).contains(&distinct), "{distinct} threads ran tasks");
    }

    #[test]
    fn a_worker_of_another_rayon_pool_does_not_run_its_jobs_while_waiting() {
        // Such a worker waiting for the posing pool would run the job queued behind it, here a
        // stand-in for one that locks the registry the waiting build holds.
        let other = rayon_core::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let queued_ran = AtomicBool::new(false);
        let ran_inside = AtomicBool::new(false);
        let helper_started = AtomicBool::new(false);
        let claimed = AtomicUsize::new(0);
        other.install(|| {
            let caller = std::thread::current().id();
            rayon_core::scope(|s| {
                s.spawn(|_| queued_ran.store(true, Ordering::SeqCst));
                // The caller runs out of tasks while a helper is still busy, so it has to wait.
                run_claimed(4, 16, &|_| {
                    if std::thread::current().id() == caller {
                        let t0 = std::time::Instant::now();
                        while !helper_started.load(Ordering::SeqCst) && t0.elapsed().as_secs() < 5 {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    } else {
                        helper_started.store(true, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(30));
                    }
                    claimed.fetch_add(1, Ordering::SeqCst);
                });
                ran_inside.store(queued_ran.load(Ordering::SeqCst), Ordering::SeqCst);
            });
        });
        assert_eq!(claimed.load(Ordering::SeqCst), 16);
        assert!(queued_ran.load(Ordering::SeqCst));
        assert!(!ran_inside.load(Ordering::SeqCst), "the queued job ran while the worker waited for posing");
    }

    #[test]
    fn automatic_thread_count_follows_the_work() {
        // The case from issue 96: 16 poses of 4,800 triangles must not be spread over 8 threads.
        let sixteen = auto_pose_threads(16, 16 * 4_800, 8);
        assert_eq!(sixteen, 16 * 4_800 / POSE_MIN_TRIS_PER_THREAD);
        assert_eq!(sixteen, 4);
        assert_eq!(auto_pose_threads(16, 16 * 4_800, 2), 2, "never more than the cores");
        assert_eq!(auto_pose_threads(3, 3 * 100_000, 24), 3, "never more than the poses");
        assert_eq!(auto_pose_threads(64, 64 * 30_000, 24), crate::MAX_POSE_THREADS);
        assert_eq!(auto_pose_threads(2, 1_000, 24), 1, "small work stays on the calling thread");
        assert_eq!(auto_pose_threads(0, 0, 0), 1);
    }

    #[test]
    fn every_index_is_claimed_exactly_once() {
        for threads in [1usize, 2, 3, 8, 64] {
            for count in [0usize, 1, 2, 7, 100] {
                let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
                run_claimed(threads, count, &|i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "threads={threads} count={count}");
            }
        }
    }

    #[test]
    fn a_panicking_task_panics_the_caller() {
        let r = std::panic::catch_unwind(|| {
            run_claimed(4, 16, &|i| assert_ne!(i, 11, "task 11 fails"));
        });
        assert!(r.is_err());
        // The pool is still usable afterwards.
        let n = AtomicUsize::new(0);
        run_claimed(4, 16, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 16);
    }
}
