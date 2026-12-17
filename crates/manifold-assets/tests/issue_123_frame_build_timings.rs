//! Issue 123: `AssetRegistry::frame_build_timings` reports the wall time of the last mesh-frame
//! build, split by phase, next to the counts in `frame_build_stats`.

use manifold_assets::{
    AssetRegistry, CoordSpace, FrameBuildTimings, MeshAsset, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};

fn static_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 1.0], [0.4, 0.65, 0.85, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.5)
}

#[test]
fn a_build_records_its_phase_times() {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(40, 40, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let world = b.finish(LevelMeta::default());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("box"), false).unwrap();
    assert_eq!(reg.frame_build_timings(), FrameBuildTimings::default(), "nothing built yet");

    let placements: Vec<MeshPlacement<'_>> = (0..40u32)
        .flat_map(|y| (0..40u32).map(move |x| (x, y)))
        .map(|(x, y)| MeshPlacement {
            mesh_id: "box",
            pose: Pose::new(room.at(x, y), 0.5, 0.5, 0.3),
            ..Default::default()
        })
        .collect();
    let frame = reg.build_gpu_frame(&world, &placements);
    assert_eq!(frame.instances.len(), reg.frame_build_stats().instances_rebuilt);
    assert_eq!(reg.frame_build_stats().placements, 1600);

    let t = reg.frame_build_timings();
    assert!(t.total_ns > 0, "{t:?}");
    assert!(t.instances_ns > 0, "1,600 placements were unfolded: {t:?}");
    let phases = t.pool_ns + t.pose_ns + t.instances_ns;
    assert!(phases <= t.total_ns, "the phases are parts of the total: {t:?}");
    assert!((t.total_ms() - t.total_ns as f64 / 1.0e6).abs() < 1e-12);

    // Each build replaces the timings, as it replaces the counts.
    let mut reg2 = reg.clone();
    assert_eq!(reg2.frame_build_timings(), FrameBuildTimings::default(), "a clone starts fresh");
    reg2.add_mesh(static_box("other"), false).unwrap();
    let _ = reg.build_gpu_frame(&world, &[]);
    let empty = reg.frame_build_timings();
    assert!(empty.total_ns > 0 && empty.pool_ns + empty.pose_ns + empty.instances_ns <= empty.total_ns, "{empty:?}");
}
