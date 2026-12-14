//! Persistent static-mesh pool upload state and incremental storage-buffer helpers for `Renderer`.

use manifold_assets::{GpuBvhNode, GpuMeshTri, MeshGpuFrame, PoolKey};

/// Counted mesh-buffer uploads since the renderer was created (tests and `bench`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshUploadStats {
    /// Pool uploads that wrote from index 0 (new pool, compaction, buffer growth, or after a pool-less frame).
    pub pool_full_uploads: u64,
    /// Pool uploads that wrote only a newly appended suffix.
    pub pool_append_uploads: u64,
    /// Cumulative bytes written to the pool prefix of node and triangle buffers.
    pub pool_bytes: u64,
    /// Bytes written for the frame's own dynamic tail on the most recent uploaded frame.
    pub tail_bytes_last_frame: u64,
}

/// Tracks which [`PoolKey`] prefix is currently resident in the renderer's mesh node and triangle
/// storage buffers so unchanged static geometry is never re-uploaded.
#[derive(Default)]
pub(crate) struct MeshUploadState {
    key: Option<PoolKey>,
    pool_nodes_uploaded: usize,
    pool_tris_uploaded: usize,
    stats: MeshUploadStats,
}

impl MeshUploadState {
    pub(crate) fn stats(&self) -> MeshUploadStats {
        self.stats
    }

    /// Upload `mf`'s shared static pool prefix (incrementally when unchanged) and dynamic tail into
    /// `nodes_buf` / `tris_buf`, growing buffers by doubling up to `cap_n` / `cap_t`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_frame_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        nodes_buf: &mut wgpu::Buffer,
        nodes_cap: &mut usize,
        tris_buf: &mut wgpu::Buffer,
        tris_cap: &mut usize,
        mf: &MeshGpuFrame,
        cap_n: usize,
        cap_t: usize,
    ) {
        let node_size = std::mem::size_of::<GpuBvhNode>();
        let tri_size = std::mem::size_of::<GpuMeshTri>();

        let need_n = mf.node_count().min(cap_n);
        let need_t = mf.tri_count().min(cap_t);
        let grew_n = ensure_storage(device, "manifold-mesh-nodes", nodes_buf, nodes_cap, need_n, cap_n, node_size);
        let grew_t = ensure_storage(device, "manifold-mesh-tris", tris_buf, tris_cap, need_t, cap_t, tri_size);

        let pool_nodes = mf.pool_nodes();
        let pool_tris = mf.pool_tris();
        let pool_n = pool_nodes.len().min(cap_n);
        let pool_t = pool_tris.len().min(cap_t);

        if let Some(key) = mf.pool_key() {
            let same = self.key.is_some_and(|prev| prev.uid == key.uid && prev.generation == key.generation);
            let mut from_n = if same && !grew_n { self.pool_nodes_uploaded } else { 0 };
            if from_n > pool_n {
                from_n = 0;
            }
            let mut from_t = if same && !grew_t { self.pool_tris_uploaded } else { 0 };
            if from_t > pool_t {
                from_t = 0;
            }

            let mut wrote_full = false;
            let mut wrote_any = false;
            let mut pool_bytes = 0u64;

            if from_n < pool_n {
                let bytes = bytemuck::cast_slice(&pool_nodes[from_n..pool_n]);
                queue.write_buffer(nodes_buf, (from_n * node_size) as u64, bytes);
                pool_bytes += bytes.len() as u64;
                wrote_any = true;
                if from_n == 0 {
                    wrote_full = true;
                }
            }
            if from_t < pool_t {
                let bytes = bytemuck::cast_slice(&pool_tris[from_t..pool_t]);
                queue.write_buffer(tris_buf, (from_t * tri_size) as u64, bytes);
                pool_bytes += bytes.len() as u64;
                wrote_any = true;
                if from_t == 0 {
                    wrote_full = true;
                }
            }

            if wrote_full {
                self.stats.pool_full_uploads += 1;
            } else if wrote_any {
                self.stats.pool_append_uploads += 1;
            }
            self.stats.pool_bytes += pool_bytes;
            self.key = Some(key);
            self.pool_nodes_uploaded = pool_n;
            self.pool_tris_uploaded = pool_t;
        } else {
            // A pool-less frame overwrites the beginning of the storage buffers, so any later
            // pooled frame must upload its pool again from index 0.
            self.key = None;
            self.pool_nodes_uploaded = 0;
            self.pool_tris_uploaded = 0;
        }

        // Write the frame's own dynamic tail at the pool's byte offset.
        let mut tail_bytes = 0u64;
        let own_n_len = mf.nodes.len().min(cap_n.saturating_sub(pool_n));
        if own_n_len > 0 {
            let bytes = bytemuck::cast_slice(&mf.nodes[..own_n_len]);
            queue.write_buffer(nodes_buf, (pool_n * node_size) as u64, bytes);
            tail_bytes += bytes.len() as u64;
        }
        let own_t_len = mf.tris.len().min(cap_t.saturating_sub(pool_t));
        if own_t_len > 0 {
            let bytes = bytemuck::cast_slice(&mf.tris[..own_t_len]);
            queue.write_buffer(tris_buf, (pool_t * tri_size) as u64, bytes);
            tail_bytes += bytes.len() as u64;
        }
        self.stats.tail_bytes_last_frame = tail_bytes;
    }
}

/// BVH nodes and triangles one storage binding of `device` holds (bindings 4 and 5), capped at
/// [`manifold_assets::MAX_FRAME_TRIS`] triangles: what to pass to
/// [`manifold_assets::AssetRegistry::set_mesh_pool_budget`], minus the room a game wants for
/// posed meshes.
pub fn mesh_buffer_capacity(device: &wgpu::Device) -> (usize, usize) {
    let cap_n = crate::storage_max_elems::<GpuBvhNode>(device);
    let cap_t = crate::storage_max_elems::<GpuMeshTri>(device).min(manifold_assets::MAX_FRAME_TRIS);
    (cap_n, cap_t)
}

/// Grow `buf` (doubling from `cap`, at most `max_elems` elements, at least 16 bytes) so it holds
/// `needed` elements of `elem_size` bytes; returns `true` when a new (empty) buffer was created.
pub(crate) fn ensure_storage(
    device: &wgpu::Device,
    label: &str,
    buf: &mut wgpu::Buffer,
    cap: &mut usize,
    needed: usize,
    max_elems: usize,
    elem_size: usize,
) -> bool {
    let max_elems = max_elems.max(1);
    let target = needed.min(max_elems);
    if target == 0 || target <= *cap {
        return false;
    }
    let mut new_cap = (*cap).max(1);
    while new_cap < target {
        new_cap = new_cap.saturating_mul(2);
    }
    let new_cap = new_cap.min(max_elems);
    *buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (new_cap * elem_size).max(16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    *cap = new_cap;
    true
}
