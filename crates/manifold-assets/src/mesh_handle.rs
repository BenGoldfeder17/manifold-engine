//! Copyable handle to a mesh of one [`crate::AssetRegistry`].

/// A mesh of one [`crate::AssetRegistry`], from [`crate::AssetRegistry::mesh_handle`]: a `Copy`
/// stand-in for its id string, for lists a game rebuilds every frame (`ExtraMesh::mesh` in
/// `manifold-gameplay`). It stays valid for the registry it came from and that registry's clones,
/// also after more meshes are added or the mesh is replaced under the same id; any other registry
/// (a different session, a registry loaded again) does not accept it
/// ([`crate::AssetRegistry::mesh_by_handle`] returns `None`), so a stale handle is never drawn as
/// some other mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshHandle {
    pub(crate) registry: u64,
    pub(crate) index: u32,
}

impl MeshHandle {
    /// Index of the mesh in its registry's mesh list (`GpuMeshInst::meta[0]` of its instances).
    pub fn index(self) -> usize {
        self.index as usize
    }
}

static NEXT_REGISTRY_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A new registry identity (never 0).
pub(crate) fn next_registry_uid() -> u64 {
    NEXT_REGISTRY_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
