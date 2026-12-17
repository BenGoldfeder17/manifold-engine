//! Level-of-detail chains of meshes: which cheaper mesh stands in for a mesh from which distance.

use serde::{Deserialize, Serialize};

/// One level of a mesh's LOD chain ([`crate::AssetRegistry::set_mesh_lods`], `assets.toml` key
/// `lods`): from `distance` cells on, `mesh` is drawn instead.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshLod {
    /// Id of the mesh drawn at this level (a lower-detail model, or an impostor of a few alpha
    /// cards).
    pub mesh: String,
    /// Distance in cells from the view's camera at and beyond which this level is used (until
    /// the next level's distance).
    pub distance: f32,
}

impl MeshLod {
    pub fn new(mesh: impl Into<String>, distance: f32) -> Self {
        Self { mesh: mesh.into(), distance }
    }
}

/// Most levels a chain may have (besides the mesh itself).
pub const MAX_MESH_LODS: usize = 8;

/// Index of the level of an ascending `distances` list that applies at `distance`: `None` nearer
/// than the first level (the mesh itself), `Some(i)` from `distances[i]` on. A `None` distance
/// (farther than anything measured) is the last level.
pub fn lod_level(distances: impl ExactSizeIterator<Item = f32>, distance: Option<f32>) -> Option<usize> {
    let n = distances.len();
    match distance {
        None => n.checked_sub(1),
        Some(d) => distances.take_while(|&at| d >= at).count().checked_sub(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_switch_at_their_distances() {
        let d = [10.0f32, 25.0, 60.0];
        let level = |x| lod_level(d.iter().copied(), x);
        assert_eq!(level(Some(0.0)), None);
        assert_eq!(level(Some(9.99)), None);
        assert_eq!(level(Some(10.0)), Some(0));
        assert_eq!(level(Some(24.0)), Some(0));
        assert_eq!(level(Some(25.0)), Some(1));
        assert_eq!(level(Some(1.0e9)), Some(2));
        assert_eq!(level(None), Some(2));
        assert_eq!(lod_level(std::iter::empty(), None), None);
        assert_eq!(lod_level(std::iter::empty(), Some(5.0)), None);
        // NaN is nearer than every level (the full mesh).
        assert_eq!(level(Some(f32::NAN)), None);
    }
}
