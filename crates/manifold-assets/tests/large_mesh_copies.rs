//! A mesh instance is copied into every cell its footprint overlaps, however many portal steps
//! that is from its pivot (it used to stop at 2 steps, cutting wall-sized meshes off), while
//! meshes that 2 steps hold are placed exactly as before.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_MIRRORED, INST_FLAG_PORTAL_DUP, MAX_INSTANCE_COPY_STEPS, MeshAsset,
    MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder, cpu_ray_mesh_in_cell, instance_unfold_limits,
    starter::MeshPlacement,
};
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose};

/// A flat bar `len` cells long (local x), 0.2 wide, 0.4 high, authored in cells.
fn registry_with_bar(len: f32) -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-len / 2.0, -0.1, 0.0], [len / 2.0, 0.1, 0.4], [0.9, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let bar = MeshAsset::finish_full_with_options(
        "bar",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::scale(1.0),
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(bar, false).unwrap();
    reg
}

fn placement(pose: Pose) -> MeshPlacement<'static> {
    MeshPlacement { mesh_id: "bar", pose, ..Default::default() }
}

/// Does a ray straight down at `(x, y)` of `cell` hit the bar?
fn bar_below(frame: &MeshGpuFrame, cell: CellId, x: f32, y: f32) -> bool {
    cpu_ray_mesh_in_cell(frame, cell, [x, y, 2.0], [0.0, 0.0, -1.0], 5.0).is_some()
}

#[test]
fn footprints_up_to_one_cell_keep_the_old_two_step_copy_limit() {
    for ix in 0..20 {
        for iy in 0..20 {
            let (x, y) = (0.025 + ix as f32 * 0.05, 0.025 + iy as f32 * 0.05);
            for r in [0.0, 0.1, 0.5, 0.9, 1.0] {
                assert_eq!(instance_unfold_limits(x, y, r), (2, 16), "x {x} y {y} r {r}");
            }
        }
    }
    // Larger footprints reach further: a 1.5-cell radius from the cell centre overlaps cells 2
    // east and 2 north, 4 steps away; a pivot in the corner reaches one cell less on two sides.
    assert_eq!(instance_unfold_limits(0.5, 0.5, 1.5), (4, 41));
    assert_eq!(instance_unfold_limits(0.5, 0.5, 6.5), (14, 421));
    // A 1.2-cell footprint at the centre still fits in 2 steps: nothing changes for it.
    assert_eq!(instance_unfold_limits(0.5, 0.5, 1.2), (2, 16));
    // Nonsense stays bounded.
    let d = MAX_INSTANCE_COPY_STEPS as usize;
    assert_eq!(instance_unfold_limits(0.5, 0.5, f32::INFINITY), (MAX_INSTANCE_COPY_STEPS, 2 * d * d + 2 * d + 1));
    assert_eq!(instance_unfold_limits(0.5, 0.5, f32::NAN), (2, 16));
}

#[test]
fn a_bar_twelve_cells_long_is_copied_into_every_cell_it_crosses() {
    let mut b = manifold_core::WorldBuilder::new();
    let room = b.euclidean_room(15, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let reg = registry_with_bar(12.6);
    // Pivot in the middle of cell (7, 1): the bar covers room x 1.2 .. 13.8 along row 1.
    let frame = reg.build_gpu_frame(&world, &[placement(Pose::new(room.at(7, 1), 0.5, 0.5, 0.0))]);
    for x in 0..15u32 {
        let cell = room.at(x, 1);
        let copies = frame.instances.iter().filter(|i| i.cell == cell).count();
        let crossed = (1..=13).contains(&x);
        assert_eq!(copies, crossed as usize, "cell ({x}, 1): {copies} copies");
        // The CPU tracer finds the bar in every cell it crosses, at the bar's own place.
        assert_eq!(bar_below(&frame, cell, 0.5, 0.5), crossed, "cell ({x}, 1)");
        assert!(!bar_below(&frame, cell, 0.5, 0.2) && !bar_below(&frame, cell, 0.5, 0.8));
    }
    // The ends: the bar stops 0.2 cells into cell 1 and 0.8 cells into cell 13.
    assert!(bar_below(&frame, room.at(1, 1), 0.3, 0.5) && !bar_below(&frame, room.at(1, 1), 0.1, 0.5));
    assert!(bar_below(&frame, room.at(13, 1), 0.7, 0.5) && !bar_below(&frame, room.at(13, 1), 0.9, 0.5));
    // Copies more than 2 steps away are only made where the bar's box reaches: none in rows 0, 2
    // beyond the old reach.
    for x in (0..5).chain(10..15) {
        for y in [0, 2] {
            assert!(frame.instances.iter().all(|i| i.cell != room.at(x, y)), "cell ({x}, {y})");
        }
    }
}

#[test]
fn a_diagonal_bar_is_copied_only_where_it_lies_beyond_two_steps() {
    let mut b = manifold_core::WorldBuilder::new();
    let room = b.euclidean_room(13, 13, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let reg = registry_with_bar(12.6);
    // Pivot in the middle of cell (6, 6), turned 45 degrees: the bar runs along the diagonal
    // through cells (2, 2) .. (10, 10). Its axis-aligned box covers the whole 9x9 block, the bar
    // itself only a band along the diagonal.
    let frame =
        reg.build_gpu_frame(&world, &[placement(Pose::new(room.at(6, 6), 0.5, 0.5, std::f32::consts::FRAC_PI_4))]);
    let samples =
        |cell| (0..400).filter(|k| bar_below(&frame, cell, (k % 20) as f32 / 19.0, (k / 20) as f32 / 19.0)).count();
    for k in 2..=10u32 {
        let cell = room.at(k, k);
        assert!(frame.instances.iter().any(|i| i.cell == cell), "no copy on the diagonal at ({k}, {k})");
        assert!(bar_below(&frame, cell, 0.5, 0.5), "bar missing at ({k}, {k})");
    }
    let mut far = 0;
    for x in 0..13u32 {
        for y in 0..13u32 {
            let steps = x.abs_diff(6) + y.abs_diff(6);
            let cell = room.at(x, y);
            if steps > 2 && frame.instances.iter().any(|i| i.cell == cell) {
                // A far copy is only made where the bar really is.
                assert!(samples(cell) > 0, "empty copy in cell ({x}, {y})");
                far += 1;
            }
        }
    }
    assert!(far >= 6, "only {far} copies more than 2 steps away");
    assert!(frame.instances.iter().all(|i| i.cell != room.at(9, 3) && i.cell != room.at(2, 8)));
}

#[test]
fn a_large_mesh_reaches_through_a_mirrored_portal_three_steps_away() {
    // A 3x3 room whose east side at row 1 opens, mirrored and 0.1 cells higher, onto the south
    // side of a one-cell room.
    let mut b = manifold_core::WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let other = b.euclidean_room(1, 1, 0.1, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.link_ex(room.at(2, 1), 0, other.at(0, 0), 3, EdgeKind::Open, true, 0.1);
    let world = b.finish(LevelMeta::default());
    let other = other.at(0, 0);
    let reg = registry_with_bar(6.0);
    // Pivot in cell (0, 1): the bar runs east from room x -2.5 to 3.5, so its last half cell
    // crosses the portal into the small room, three steps from the pivot.
    let frame = reg.build_gpu_frame(&world, &[placement(Pose::new(room.at(0, 1), 0.5, 0.5, 0.0))]);
    let copy = frame.instances.iter().find(|i| i.cell == other).expect("no copy in the room behind the portal");
    assert_ne!(copy.meta[2] & INST_FLAG_PORTAL_DUP, 0);
    assert_ne!(copy.meta[2] & INST_FLAG_MIRRORED, 0, "the portal is mirrored, so is the copy");
    // Seen in the small room's chart the bar enters through its south edge and ends halfway.
    for k in 0..10 {
        let y = 0.05 + k as f32 * 0.1;
        assert_eq!(bar_below(&frame, other, 0.5, y), y < 0.5, "y {y}");
        assert!(!bar_below(&frame, other, 0.2, y) && !bar_below(&frame, other, 0.8, y), "y {y}");
    }
    // Its top sits 0.4 above the floor of the room it stands in, which is 0.1 lower.
    let hit = cpu_ray_mesh_in_cell(&frame, other, [0.5, 0.25, 2.0], [0.0, 0.0, -1.0], 5.0).unwrap();
    assert!((2.0 - hit.t - 0.5).abs() < 1e-3, "top of the bar at z {}", 2.0 - hit.t);
}
