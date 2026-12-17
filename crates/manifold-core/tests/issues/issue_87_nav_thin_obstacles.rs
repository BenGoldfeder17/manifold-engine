//! Issue #87: `find_path` keeps the game's obstacle test (`blocked`) false along the legs it
//! returns between grid nodes, not only at the nodes. A thin wall that lies between two rows of
//! nodes, closer to neither than a small agent's radius, used to be crossed by a grid move; and
//! a path round such a wall is found however thin the wall and small the agent.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, mat};
use manifold_core::world::{CellId, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{Body, NavOptions, NavPath, NavPoint, find_path};

/// A wall `2 * half` cells thick centred on field `x`, from the field's south side up to `end`
/// (a gap above, up to the north side at 3).
#[derive(Clone, Copy, Debug)]
struct Wall {
    x: f32,
    half: f32,
    end: f32,
}

impl Wall {
    /// An agent of `radius` at field point `g` overlaps the wall.
    fn hits(&self, g: [f32; 2], radius: f32) -> bool {
        let dx = (g[0] - self.x).abs() - self.half;
        let dy = g[1] - self.end;
        dx.max(0.0).hypot(dy.max(0.0)) < radius
    }
}

fn field() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        spawn: Pose::new(p.base, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, p)
}

fn field_point(p: &Patch, pt: NavPoint) -> [f32; 2] {
    let (x, y) = p.xy(pt.cell);
    [x as f32 + pt.pos[0], y as f32 + pt.pos[1]]
}

fn assert_never_crosses(p: &Patch, path: &NavPath, wall: Wall, radius: f32) {
    for (k, leg) in path.legs.iter().enumerate() {
        let a = field_point(p, path.points[k]);
        for s in 0..=400 {
            let t = s as f32 / 400.0;
            let g = [a[0] + leg[0] * t, a[1] + leg[1] * t];
            assert!(!wall.hits(g, radius), "leg {k} from {a:?} by {leg:?} meets {wall:?} at {g:?}: {:?}", path.points);
        }
    }
}

/// Paths from the field's west column to its east column go round the wall's north end, and
/// no leg crosses it, smoothed or not.
fn assert_goes_round(wall: Wall, radius: f32) {
    let (world, p) = field();
    let agent = Body { radius, height: BODY_H };
    let blocked = |cell: CellId, pos: [f32; 2]| wall.hits(field_point(&p, NavPoint::new(cell, pos)), radius);
    // No grid node meets the wall: the obstacle is seen only between them.
    for ix in 0..15 {
        for iy in 0..15 {
            let g = [(ix as f32 + 0.5) / 5.0, (iy as f32 + 0.5) / 5.0];
            assert!(!wall.hits(g, radius), "node {g:?}");
        }
    }
    let start = NavPoint::new(p.at(0, 0), [0.5, 0.5]);
    let goal = NavPoint::new(p.at(2, 0), [0.5, 0.5]);
    for opts in [NavOptions::default(), NavOptions::default().with_smooth(false)] {
        let path = find_path(&world, start, goal, agent, &opts, blocked)
            .unwrap_or_else(|| panic!("radius {radius}, {wall:?}: no path, but there is a way round the wall's end"));
        assert!(!path.partial, "radius {radius}");
        assert_never_crosses(&p, &path, wall, radius);
        assert!(path.length > 3.5, "radius {radius}: round the end, above y = 2: {}", path.length);
    }
}

#[test]
fn legs_never_cross_a_thin_obstacle_between_grid_nodes() {
    // Between the node columns at 1.3 and 1.5, on the column of move midpoints.
    assert_goes_round(Wall { x: 1.4, half: 0.025, end: 2.0 }, 0.05);
}

#[test]
fn a_way_round_a_wall_missed_by_nodes_and_midpoints_is_found() {
    // 0.01 thick, halfway between the node column at 1.3 and the midpoint column at 1.4: every
    // move across it has free ends and a free midpoint, and only the walk between them meets it.
    for radius in [0.02, 0.04] {
        assert_goes_round(Wall { x: 1.35, half: 0.005, end: 2.0 }, radius);
    }
}
