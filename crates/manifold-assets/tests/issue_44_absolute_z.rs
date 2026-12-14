//! Issue 44: `MeshPlacement::absolute_z` places a mesh at an absolute height in its cell's chart
//! instead of a height above the floor at the pose, exactly, also on a sloped floor.

use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshInst, INST_FLAG_PORTAL_DUP, MeshAsset, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Plane, Pose, World};

/// An open 3 x 3 room whose centre cell has a sloped floor, and that cell.
fn world() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let mid = room.at(1, 1);
    let mut world = b.finish(LevelMeta::default());
    world.cell_mut(mid).floor = Plane::sloped(0.2, 0.3, -0.1);
    (world, mid)
}

/// A small box made in the test.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let block = MeshAsset::finish_full_with_options(
        "test_block",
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
    reg.add_mesh(block, false).unwrap();
    reg
}

/// The chart point the instance maps to its local origin: solves `M p + t = 0` for the `c2l`
/// rows `[M | t]` (Cramer's rule).
fn origin(inst: &GpuMeshInst) -> [f32; 3] {
    let rows = [inst.c2l_row0, inst.c2l_row1, inst.c2l_row2].map(|r| r.map(f64::from));
    let m = rows.map(|r| [r[0], r[1], r[2]]);
    let b = rows.map(|r| -r[3]);
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(m);
    [0, 1, 2].map(|col| {
        let mut mc = m;
        for row in 0..3 {
            mc[row][col] = b[row];
        }
        (det(mc) / d) as f32
    })
}

/// The pivot (own-cell) instance of a frame with one placement.
fn pivot(reg: &AssetRegistry, world: &World, p: MeshPlacement<'_>) -> GpuMeshInst {
    let frame = reg.build_gpu_frame(world, &[p]);
    let first = *frame.instances.first().expect("an instance");
    assert_eq!(first.meta[2] & INST_FLAG_PORTAL_DUP, 0, "the first instance is the pivot");
    first
}

#[test]
fn absolute_z_lands_exactly() {
    let (world, mid) = world();
    let reg = registry();
    let (x, y) = (0.93, 0.3);
    let floor = world.cell(mid).floor.at(x, y);
    assert!((floor - 0.349).abs() < 1e-6, "sloped floor at the pose: {floor}");
    let placement = |absolute_z| MeshPlacement {
        mesh_id: "test_block",
        pose: Pose::new(mid, x, y, 0.7),
        z_offset: 1.0,
        absolute_z,
        ..Default::default()
    };

    let abs = origin(&pivot(&reg, &world, placement(true)));
    assert!((abs[0] - x).abs() < 1e-5 && (abs[1] - y).abs() < 1e-5, "{abs:?}");
    assert!((abs[2] - 1.0).abs() < 1e-5, "absolute height lands at z = 1.0, got {}", abs[2]);

    let rel = origin(&pivot(&reg, &world, placement(false)));
    assert!((rel[2] - (floor + 1.0)).abs() < 1e-5, "relative height lands at floor + 1.0, got {}", rel[2]);

    // Copies into the neighbours follow the pivot: same height difference as without absolute_z.
    let frame_abs = reg.build_gpu_frame(&world, &[placement(true)]);
    let frame_rel = reg.build_gpu_frame(&world, &[placement(false)]);
    assert_eq!(frame_abs.instances.len(), frame_rel.instances.len());
    assert!(frame_abs.instances.len() > 1, "the pose near the east edge is copied east");
    for (a, r) in frame_abs.instances.iter().zip(&frame_rel.instances) {
        assert_eq!(a.cell, r.cell);
        let dz = origin(r)[2] - origin(a)[2];
        assert!((dz - floor).abs() < 1e-5, "copy in cell {} is off by {dz}", a.cell);
    }

    // A placement whose cell does not exist is skipped, with either setting.
    for absolute_z in [true, false] {
        let gone = MeshPlacement { pose: Pose::new(world.len() as CellId + 5, 0.5, 0.5, 0.0), ..placement(absolute_z) };
        let frame = reg.build_gpu_frame(&world, &[gone]);
        assert!(frame.instances.is_empty(), "absolute_z = {absolute_z}");
    }
}

#[test]
fn a_placement_in_a_missing_cell_adds_nothing() {
    let (world, mid) = world();
    let reg = registry();
    let rest = &reg.mesh("test_block").unwrap().rest_bvh;
    let at = |cell: CellId, absolute_z| MeshPlacement {
        mesh_id: "test_block",
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        absolute_z,
        ..Default::default()
    };
    let missing = world.len() as CellId + 3;
    for absolute_z in [false, true] {
        let reg = registry();
        // Alone: no instance, and no triangles or nodes uploaded for it either.
        let frame = reg.build_gpu_frame(&world, &[at(missing, absolute_z)]);
        assert!(frame.instances.is_empty(), "absolute_z = {absolute_z}");
        assert_eq!(
            (frame.tri_count(), frame.node_count()),
            (0, 0),
            "absolute_z = {absolute_z}: BVH appended for nothing"
        );
        // Before a real placement: the frame is exactly the real placement's.
        let frame = reg.build_gpu_frame(&world, &[at(missing, absolute_z), at(mid, absolute_z)]);
        assert_eq!(frame, reg.build_gpu_frame(&world, &[at(mid, absolute_z)]), "absolute_z = {absolute_z}");
        assert_eq!(frame.to_flat().tris, rest.tris);
    }
}
