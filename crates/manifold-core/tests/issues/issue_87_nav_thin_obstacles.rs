//! Issue #87: `find_path` keeps the game's obstacle test (`blocked`) false along the legs it
//! returns between grid nodes, not only at the nodes. A thin wall that lies between two rows of
//! nodes, closer to neither than a small agent's radius, used to be crossed by a grid move.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, mat};
use manifold_core::world::{CellId, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{Body, NavOptions, NavPath, NavPoint, find_path};

/// A small agent: nodes 0.2 apart leave it 0.1 on each side.
const AGENT: Body = Body { radius: 0.05, height: BODY_H };
/// The wall: 0.05 cells thick, centred on `x = WALL_X` of the field, from its south side up to
/// `WALL_END` (a gap above).
const WALL_X: f32 = 1.4;
const WALL_HALF: f32 = 0.025;
const WALL_END: f32 = 2.0;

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

/// The agent at field point `g` overlaps the wall.
fn hits_wall(g: [f32; 2]) -> bool {
    let dx = (g[0] - WALL_X).abs() - WALL_HALF;
    let dy = g[1] - WALL_END;
    let d = dx.max(0.0).hypot(dy.max(0.0));
    d < AGENT.radius
}

fn field_point(p: &Patch, pt: NavPoint) -> [f32; 2] {
    let (x, y) = p.xy(pt.cell);
    [x as f32 + pt.pos[0], y as f32 + pt.pos[1]]
}

fn assert_never_crosses(p: &Patch, path: &NavPath) {
    for (k, leg) in path.legs.iter().enumerate() {
        let a = field_point(p, path.points[k]);
        for s in 0..=200 {
            let t = s as f32 / 200.0;
            let g = [a[0] + leg[0] * t, a[1] + leg[1] * t];
            assert!(!hits_wall(g), "leg {k} from {a:?} by {leg:?} meets the wall at {g:?}: {:?}", path.points);
        }
    }
}

#[test]
fn legs_never_cross_a_thin_obstacle_between_grid_nodes() {
    let (world, p) = field();
    let blocked = |cell: CellId, pos: [f32; 2]| hits_wall(field_point(&p, NavPoint::new(cell, pos)));
    // No grid node meets the wall: the obstacle is seen only between them.
    for ix in 0..15 {
        for iy in 0..15 {
            let g = [(ix as f32 + 0.5) / 5.0, (iy as f32 + 0.5) / 5.0];
            assert!(!hits_wall(g), "node {g:?}");
        }
    }
    let start = NavPoint::new(p.at(0, 0), [0.5, 0.5]);
    let goal = NavPoint::new(p.at(2, 0), [0.5, 0.5]);
    for opts in [NavOptions::default(), NavOptions::default().with_smooth(false)] {
        let path = find_path(&world, start, goal, AGENT, &opts, blocked).expect("a way round the wall's end");
        assert!(!path.partial);
        assert_never_crosses(&p, &path);
        assert!(path.length > 3.5, "round the end, above y = 2: {}", path.length);
    }
}
