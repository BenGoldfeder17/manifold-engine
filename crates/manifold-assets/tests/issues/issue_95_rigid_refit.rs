//! Issue 95: a node-animated (rigid) mesh was rebuilt with the SAH for every pose of every frame.
//! The frame builder now refits it against a per-clip topology, as it does for skinned meshes.

use std::time::Instant;

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, GpuMeshTri, MeshAsset, MeshGpuFrame,
    MeshNode, PartBuilder, TOPOLOGY_MAX_AGE_BUILDS, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::world::{LevelMeta, Pose, World};

fn one_cell_world() -> World {
    let mut wb = WorldBuilder::new();
    wb.add_cell();
    wb.finish(LevelMeta::default())
}

/// A figure of `limbs` boxes of `segments^2 * 12` triangles each, every one on its own node that
/// swings about the body (clip `walk`, 2 s) or flies outwards (clip `burst`, 2 s).
fn rigid_figure(id: &str, limbs: usize, segments: usize) -> MeshAsset {
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let mut nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], q_id, [1.0; 3])];
    let mut parts = Vec::new();
    let mut walk = Vec::new();
    let mut burst = Vec::new();
    for l in 0..limbs {
        let a = l as f32 / limbs as f32 * std::f32::consts::TAU;
        let home = [0.3 * a.cos(), 0.3 * a.sin(), 0.2 + 0.1 * l as f32];
        nodes.push(MeshNode::from_trs(format!("limb{l}"), Some(0), home, q_id, [1.0; 3]));
        let mut pb = PartBuilder::new(l + 1);
        let step = 0.2 / segments as f32;
        for i in 0..segments {
            for j in 0..segments {
                let lo = [-0.1 + i as f32 * step, -0.1 + j as f32 * step, 0.0];
                pb.add_box(lo, [lo[0] + step, lo[1] + step, 0.3], [0.8, 0.6, 0.5, 1.0], 0.6, 0.0);
            }
        }
        parts.push(pb.finish());
        let swing = manifold_assets::math::quat_from_axis_angle([0.0, 1.0, 0.0], if l % 2 == 0 { 0.6 } else { -0.6 });
        walk.push(AnimChannel::linear(l + 1, vec![0.0, 1.0, 2.0], ChannelValues::Rotation(vec![q_id, swing, q_id])));
        let far = [home[0] * 12.0, home[1] * 12.0, home[2]];
        burst.push(AnimChannel::linear(l + 1, vec![0.0, 1.0, 2.0], ChannelValues::Translation(vec![home, far, home])));
    }
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        vec![
            AnimationClip::named("walk", 2.0, walk),
            AnimationClip::named("burst", 2.0, burst),
        ],
        vec![],
        1.0,
    )
}

fn place(mesh_id: &str, anim_time: f32) -> MeshPlacement<'_> {
    MeshPlacement { mesh_id, pose: Pose::new(0, 0.5, 0.5, 0.0), scale: 0.5, anim_time, ..MeshPlacement::default() }
}

fn bits(t: &GpuMeshTri) -> Vec<u8> {
    bytemuck::bytes_of(t).to_vec()
}

/// The frame's one posed BVH holds exactly `want` (in some order), every leaf box contains its
/// triangles and every inner box its two children.
fn assert_valid_pose(frame: &MeshGpuFrame, want: &[GpuMeshTri], what: &str) {
    let mut got: Vec<Vec<u8>> = frame.tris.iter().map(bits).collect();
    let mut expect: Vec<Vec<u8>> = want.iter().map(bits).collect();
    got.sort();
    expect.sort();
    assert!(got == expect, "{what}: the frame does not hold the posed triangles");

    let (node_base, tri_base) = frame.dynamic_base();
    let contains =
        |lo: [f32; 3], hi: [f32; 3], ilo: [f32; 3], ihi: [f32; 3]| (0..3).all(|k| lo[k] <= ilo[k] && ihi[k] <= hi[k]);
    let mut leaf_tris = 0;
    for (i, n) in frame.nodes.iter().enumerate() {
        let count = (n.leaf_info >> 24) as usize;
        if count > 0 {
            let first = (n.leaf_info & 0x00FF_FFFF) as usize - tri_base as usize;
            for t in &frame.tris[first..first + count] {
                let (lo, hi) = t.aabb();
                assert!(contains(n.aabb_min, n.aabb_max, lo, hi), "{what}: leaf {i} does not contain a triangle");
            }
            leaf_tris += count;
        } else {
            let left = &frame.nodes[i + 1];
            let right = &frame.nodes[(left.miss_skip - node_base) as usize];
            for child in [left, right] {
                assert!(
                    contains(n.aabb_min, n.aabb_max, child.aabb_min, child.aabb_max),
                    "{what}: node {i} does not contain a child"
                );
            }
        }
    }
    assert_eq!(leaf_tris, want.len(), "{what}: every triangle is in one leaf");
}

#[test]
fn node_animated_meshes_are_refit_between_topology_refreshes() {
    let world = one_cell_world();
    let figure = rigid_figure("figure", 4, 2);
    assert!(figure.is_animated() && !figure.is_skinned());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(figure.clone(), false).unwrap();

    for build in 1..=(TOPOLOGY_MAX_AGE_BUILDS + 3) {
        let t = build as f32 * 0.031;
        let frame = reg.build_gpu_frame_with_clips(&world, &[place("figure", t)], &[0]);
        let stats = reg.frame_build_stats();
        assert_eq!((stats.poses, stats.poses_rigid, stats.poses_reused), (1, 0, 0), "build {build}");
        let refreshed = build == 1 || build == TOPOLOGY_MAX_AGE_BUILDS + 1;
        assert_eq!((stats.poses_rebuilt, stats.poses_refit), if refreshed { (1, 0) } else { (0, 1) }, "build {build}");
        assert_valid_pose(&frame, &figure.posed_triangles(0, t), &format!("walk, build {build}"));
        if refreshed {
            // A refreshed topology is the SAH build of that pose.
            assert_eq!(frame.tris, manifold_assets::build_bvh(&figure.posed_triangles(0, t)).tris);
        }
    }
}

#[test]
fn a_pose_that_outgrows_its_topology_is_rebuilt() {
    let world = one_cell_world();
    let figure = rigid_figure("figure", 4, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(figure.clone(), false).unwrap();
    let mut rebuilt_after_first = 0;
    for build in 0..12usize {
        // The limbs fly out to twelve times their distance: the root box grows far past double.
        let t = build as f32 * 0.09;
        let frame = reg.build_gpu_frame_with_clips(&world, &[place("figure", t)], &[1]);
        let stats = reg.frame_build_stats();
        assert_eq!(stats.poses_rebuilt + stats.poses_refit, 1);
        if build > 0 {
            rebuilt_after_first += stats.poses_rebuilt;
        }
        assert_valid_pose(&frame, &figure.posed_triangles(1, t), &format!("burst, build {build}"));
    }
    assert!((1..12).contains(&rebuilt_after_first), "{rebuilt_after_first} rebuilds");
}

/// `cargo test -p manifold-assets --release --test issues -- --ignored --nocapture issue_95_rigid_refit::`
///
/// The rigid case from the issue: 16 node-animated figures of about 600 triangles, each at its
/// own time, on one thread.
#[test]
#[ignore]
fn sixteen_rigid_figures_build_time() {
    let world = one_cell_world();
    let figures: Vec<MeshAsset> = (0..16).map(|i| rigid_figure(&format!("fig_{i}"), 6, 3)).collect();
    assert_eq!(figures[0].rest_bvh.tris.len(), 648);
    let mut reg = AssetRegistry::empty();
    for f in &figures {
        reg.add_mesh(f.clone(), false).unwrap();
    }
    reg.set_pose_threads(1);
    let mut times_ms = Vec::new();
    for b in 0..400usize {
        let placements: Vec<MeshPlacement<'_>> =
            figures.iter().enumerate().map(|(i, f)| place(&f.id, b as f32 / 60.0 + i as f32 * 0.07)).collect();
        let t0 = Instant::now();
        let frame = reg.build_gpu_frame(&world, &placements);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(frame.instances.len());
        if b >= 40 {
            times_ms.push(ms);
        }
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    println!(
        "issue 95 bench, 16 rigid figures x 648 triangles, 1 thread: best {:.3} ms, median {:.3} ms per build \
         ({:.3} ms per figure)",
        times_ms[0],
        times_ms[times_ms.len() / 2],
        times_ms[times_ms.len() / 2] / 16.0
    );
}
