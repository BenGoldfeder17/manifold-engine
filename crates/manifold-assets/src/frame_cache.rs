//! Per-registry persistent frame builder state: shared static mesh pool, build counter, and
//! counted build statistics (`FrameBuildStats`).

use crate::bvh::MeshPool;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Counted work done by the last [`crate::AssetRegistry::build_gpu_frame_with_clips`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameBuildStats {
    /// Total placement entries given to the build.
    pub placements: usize,
    /// Distinct static meshes appended to the shared [`MeshPool`] by this build.
    pub pool_appends: usize,
    /// Number of pool compactions run by this build.
    pub pool_compactions: usize,
    /// Distinct posed BVHs appended to the frame's own dynamic tail.
    pub tail_bvhs: usize,
    /// Total triangles appended to the frame's own dynamic tail.
    pub tail_tris: usize,
}

/// Per-registry state of the frame builder, behind a [`Mutex`] because frames are built through
/// `&AssetRegistry`. Cloning a registry gives the clone a fresh, empty state (with a new pool uid).
pub(crate) struct FrameState {
    pub(crate) pool: Arc<MeshPool>,
    /// Build number incremented at the start of every build (1 for the first).
    pub(crate) builds: u64,
    /// Build number in which each pool entry (by registry mesh index) was last used.
    pub(crate) pool_last_used: Vec<u64>,
    pub(crate) stats: FrameBuildStats,
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            pool: Arc::new(MeshPool::new()),
            builds: 0,
            pool_last_used: Vec::new(),
            stats: FrameBuildStats::default(),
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
}

impl Clone for FrameStateCell {
    fn clone(&self) -> Self {
        // Configuration fields added by later items are copied; caches start fresh with a new pool uid.
        Self::default()
    }
}

impl fmt::Debug for FrameStateCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.lock();
        write!(f, "FrameState {{ pool: {:?}, builds: {} }}", st.pool, st.builds)
    }
}
