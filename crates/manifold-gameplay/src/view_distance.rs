//! Distances from a view's camera to poses anywhere in the world, measured through portals: the
//! table behind `ExtraMesh::cull_distance` and the mesh LOD choice.

use manifold_core::topo::{Unfolded, pass_link, unfold_within};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, Pose, World};

/// Most cells one table floods (the cells most portal steps away are left out beyond it). A pose
/// in a cell left out is "beyond the range" to [`ViewDistances::distance_to`], so
/// `ExtraMesh::cull_distance` culls it and a mesh LOD chain draws its last level for it, whatever
/// its true distance. About `pi * range^2` cells lie within `range` in an open grid, so the cap
/// bites from a range of about 70 cells; a game with a larger world keeps its distances below that.
pub const VIEW_DISTANCE_MAX_CELLS: usize = 16_384;

/// Horizontal distances (cells) from one camera to poses within a range of it, through portals
/// and across non-Euclidean seams. Built once per view per frame (one flood over the cells in
/// range), then queried per pose. See [`crate::GameSession::view_distances`].
#[derive(Clone, Debug)]
pub struct ViewDistances {
    from: [f32; 2],
    range: f32,
    /// Images of cells in the camera's chart, nearest first per cell (`nearest[cell]` indexes it).
    images: Vec<Unfolded>,
    /// Index + 1 into `images` of the nearest image of each cell; 0 = not within range.
    nearest: Vec<u32>,
}

impl ViewDistances {
    /// Flood the cells within `range` cells of `camera` (through every linked edge, doors and
    /// windows included, so a mesh behind a closed door still has a distance). A non-finite or
    /// negative `range`, or a camera outside the world, gives an empty table (every query `None`).
    pub fn new(world: &World, camera: &Camera, range: f32) -> Self {
        let from = [camera.pos[0], camera.pos[1]];
        let range = if range.is_finite() { range.max(0.0) } else { -1.0 };
        let images = unfold_within(world, camera.cell, from, range, VIEW_DISTANCE_MAX_CELLS, pass_link);
        let mut nearest = vec![0u32; if images.is_empty() { 0 } else { world.len() }];
        let mut best = vec![f32::INFINITY; nearest.len()];
        for (i, u) in images.iter().enumerate() {
            let c = u.cell as usize;
            // Distance to the image's centre decides which image of a cell seen twice is used.
            let p = u.to_root.point([0.5, 0.5]);
            let d = (p[0] - from[0]).hypot(p[1] - from[1]);
            if c < nearest.len() && d < best[c] {
                best[c] = d;
                nearest[c] = i as u32 + 1;
            }
        }
        Self { from, range, images, nearest }
    }

    /// The range the table was built for.
    pub fn range(&self) -> f32 {
        self.range
    }

    /// Cells the flood reached (with repeats where a cell is seen through two portals).
    pub fn cells_reached(&self) -> usize {
        self.images.len()
    }

    /// Horizontal distance from the camera to `(x, y)` in `cell`, in cells, measured in the
    /// camera's unfolded chart through the nearest image of the cell. `None` when the cell was
    /// not reached within the range (farther than it, not connected, or left out past
    /// [`VIEW_DISTANCE_MAX_CELLS`]): treat it as "beyond the range". A returned distance may
    /// exceed the range by up to a cell's diagonal.
    pub fn distance_to(&self, cell: CellId, x: f32, y: f32) -> Option<f32> {
        let i = *self.nearest.get(cell as usize)?;
        let image = self.images.get(i.checked_sub(1)? as usize)?;
        let p = image.to_root.point([x, y]);
        let d = (p[0] - self.from[0]).hypot(p[1] - self.from[1]);
        d.is_finite().then_some(d)
    }

    /// [`ViewDistances::distance_to`] for a pose.
    pub fn distance(&self, pose: &Pose) -> Option<f32> {
        self.distance_to(pose.cell, pose.x, pose.y)
    }

    /// Whether a pose is farther than `limit` cells (or out of the table's range). `limit <= 0`
    /// or non-finite means "no limit": never beyond.
    pub fn beyond(&self, pose: &Pose, limit: f32) -> bool {
        if !(limit.is_finite() && limit > 0.0) {
            return false;
        }
        self.distance(pose).is_none_or(|d| d > limit)
    }
}

/// A [`ViewDistances`] table for one view, built on first use: a frame in which nothing asks for
/// a distance (no cull distance, no mesh with a LOD chain) runs no flood.
pub(crate) struct LazyViewDistances<'w> {
    world: &'w World,
    camera: Option<Camera>,
    range: f32,
    table: Option<Option<ViewDistances>>,
}

impl<'w> LazyViewDistances<'w> {
    /// `camera`: the view's camera (`None` when the view has none: every query is then `None`).
    pub(crate) fn new(world: &'w World, camera: Option<Camera>, range: f32) -> Self {
        Self { world, camera, range, table: None }
    }

    /// The table, or `None` when there is no camera, no range, or the flood reached nothing.
    pub(crate) fn get(&mut self) -> Option<&ViewDistances> {
        let (world, camera, range) = (self.world, &self.camera, self.range);
        self.table
            .get_or_insert_with(|| {
                let camera = camera.as_ref().filter(|_| range > 0.0)?;
                Some(ViewDistances::new(world, camera, range)).filter(|t| t.cells_reached() > 0)
            })
            .as_ref()
    }
}
