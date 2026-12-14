//! Issue 68: placements of one mesh in one pose share a single posed BVH in the frame (static
//! meshes always; animated ones at the same clip and wrapped animation time), so 1,000
//! identical props cost one BVH and one triangle copy plus 1,000 instances.
//!
//! `build_time_2300_props` is an ignored timing run:
//! `cargo test -p manifold-assets --test issue_68_shared_bvh -- --ignored --nocapture`.

use std::collections::BTreeSet;
use std::time::Instant;

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, MeshAsset, MeshGpuFrame, MeshNode,
    PartBuilder, cpu_ray_mesh_in_cell, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Pose, World};

/// An open `w` x `h` room and its cells, row by row.
fn grid(w: u32, h: u32) -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(w, h, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let cells = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| room.at(x, y)).collect();
    (b.finish(LevelMeta::default()), cells)
}

/// A static UV sphere of `2 * rings * sectors` triangles, 0.6 cells tall.
fn ball(id: &str, rings: usize, sectors: usize) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, [0.8, 0.4, 0.2, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.6)
}

/// A static flat-topped block `height` cells tall.
fn block(id: &str, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.3, -0.3, 0.0], [0.3, 0.3, 1.0], [0.3, 0.6, 0.9, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

/// A box on a child node; clip "lift" holds it 0.5 up, clip "slide" holds it 0.5 along +X
/// (both 1 second long).
fn two_clip_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    MeshAsset::finish_full(
        "two_clip",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![hold("lift", [0.0, 0.0, 0.5]), hold("slide", [0.5, 0.0, 0.0])],
        vec![],
        1.0,
    )
}

fn at(mesh_id: &str, cell: CellId, anim_time: f32) -> MeshPlacement<'_> {
    MeshPlacement { mesh_id, pose: Pose::new(cell, 0.5, 0.5, 0.0), anim_time, ..Default::default() }
}

/// The distinct BVHs the frame's instances point at.
fn roots(frame: &MeshGpuFrame) -> BTreeSet<u32> {
    frame.instances.iter().map(|i| i.bvh_root).collect()
}

/// Highest point of the mesh's rest pose, in its local space.
fn mesh_top(m: &MeshAsset) -> f32 {
    m.rest_bvh.tris.iter().flat_map(|t| [t.v0[2], t.v0[2] + t.e1[2], t.v0[2] + t.e2[2]]).fold(f32::MIN, f32::max)
}

#[test]
fn identical_static_props_share_one_bvh() {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(ball("test_crate", 10, 10), false).unwrap();
    let (world, cells) = grid(40, 40);
    let placements: Vec<_> = (0..1000)
        .map(|k| MeshPlacement {
            pose: Pose::new(cells[k], 0.5, 0.5, 0.37 * k as f32),
            ..at("test_crate", cells[k], 0.0)
        })
        .collect();
    let frame = reg.build_gpu_frame(&world, &placements);
    let rest = &reg.mesh("test_crate").unwrap().rest_bvh;
    assert_eq!(rest.tris.len(), 200);
    assert!(frame.instances.len() >= 1000, "{} instances", frame.instances.len());
    assert_eq!(frame.tri_count(), rest.tris.len(), "one copy of the triangles");
    assert_eq!(frame.node_count(), rest.nodes.len(), "one copy of the BVH");
    assert_eq!(frame.tri_slice(0, rest.tris.len() as u32), Some(&rest.tris[..]));
    let first = frame.instances[0];
    assert_eq!(roots(&frame).len(), 1);
    for inst in &frame.instances {
        assert_eq!((inst.bvh_root, inst.meta[1], inst.meta[3]), (first.bvh_root, rest.nodes.len() as u32, 0));
    }
    assert!(frame.limit_warnings().is_empty());
}

#[test]
fn different_meshes_and_times_do_not_share() {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(two_clip_mesh(), false).unwrap();
    reg.add_mesh(ball("ball_a", 6, 8), false).unwrap();
    reg.add_mesh(ball("ball_b", 6, 8), false).unwrap();
    let (world, cells) = grid(4, 1);
    let mesh = reg.mesh("two_clip").unwrap();
    assert!(mesh.is_animated() && mesh.clip_count() == 2);
    let n = mesh.pose_bvh_clip(0, 0.1).tris.len();
    let two = |c: usize, t: f32| at("two_clip", cells[c], t);
    let build = |p: &[MeshPlacement], clips: &[usize]| reg.build_gpu_frame_with_clips(&world, p, clips);

    // Same clip, same time: one posed copy.
    let f = build(&[two(0, 0.1), two(2, 0.1)], &[]);
    assert_eq!(roots(&f).len(), 1, "clip 0 at 0.1 twice");
    assert_eq!(f.tris.len(), n);
    // Times that wrap to the same point of the 1-second clip are the same pose.
    let f = build(&[two(0, 0.25), two(2, 1.25), two(3, -0.75)], &[]);
    assert_eq!(roots(&f).len(), 1, "0.25, 1.25 and -0.75 wrap to 0.25");
    // Same clip, different times: one copy each.
    let f = build(&[two(0, 0.1), two(2, 0.2)], &[]);
    assert_eq!(roots(&f).len(), 2, "clip 0 at 0.1 and 0.2");
    assert_eq!(f.tris.len(), 2 * n);
    // Different clips at the same time.
    let f = build(&[two(0, 0.1), two(2, 0.1)], &[0, 1]);
    assert_eq!(roots(&f).len(), 2, "clip 0 and clip 1 at 0.1");
    // Different static meshes, one repeated.
    let f = build(
        &[
            at("ball_a", cells[0], 0.0),
            at("ball_b", cells[2], 0.0),
            at("ball_a", cells[3], 0.0),
        ],
        &[],
    );
    assert_eq!(roots(&f).len(), 2, "two distinct static meshes");
    // An unknown clip is the rest pose at any time: one copy, and it is the rest pose's BVH.
    let f = build(&[two(0, 0.1), two(2, 0.7)], &[7, 7]);
    assert_eq!(roots(&f).len(), 1, "unknown clip 7 at 0.1 and 0.7");
    let rest = mesh.pose_bvh_clip(7, 0.0);
    let first = f.instances[0].meta[3];
    assert_eq!(f.tris.len(), rest.tris.len());
    assert_eq!(f.tri_slice(first, rest.tris.len() as u32), Some(&rest.tris[..]));
    // The rest pose is not clip 0's pose (clip 0 lifts the box), so it is a pose of its own.
    let f = build(&[two(0, 0.1), two(2, 0.1)], &[0, 7]);
    assert_eq!(roots(&f).len(), 2, "clip 0 and the rest pose");
}

#[test]
fn instances_still_hit_their_geometry() {
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block("short_block", 0.3), false).unwrap();
    reg.add_mesh(block("tall_block", 0.5), false).unwrap();
    let (world, cells) = grid(5, 4);
    let ids = ["short_block", "tall_block"];
    let placements: Vec<_> = (0..20)
        .map(|k| MeshPlacement {
            mesh_id: ids[k % 2],
            pose: Pose::new(cells[k], 0.3 + 0.02 * k as f32, 0.6 - 0.01 * k as f32, 0.31 * k as f32),
            z_offset: 0.01 * (k % 5) as f32,
            scale: 0.6 + 0.05 * k as f32,
            ..Default::default()
        })
        .collect();
    let frame = reg.build_gpu_frame(&world, &placements);
    for (k, p) in placements.iter().enumerate() {
        let mesh = reg.mesh(p.mesh_id).unwrap();
        let floor = world.cell(p.pose.cell).floor.at(p.pose.x, p.pose.y);
        let top = floor + p.z_offset + p.scale * mesh_top(mesh);
        let o = [p.pose.x + 0.013, p.pose.y - 0.007, top + 0.25];
        let hit = cpu_ray_mesh_in_cell(&frame, p.pose.cell, o, [0.0, 0.0, -1.0], 1.0)
            .unwrap_or_else(|| panic!("prop {k} ({}) not hit", p.mesh_id));
        let z = o[2] - hit.t;
        assert!((z - top).abs() < 1.0e-3, "prop {k} ({}): hit at z {z}, top at {top}", p.mesh_id);
        let inst = frame.instances[hit.inst_idx as usize];
        assert_eq!(inst.meta[0], reg.mesh_index(p.mesh_id).unwrap() as u32, "prop {k} hit another mesh");
    }
}

#[test]
#[ignore = "timing; run with --ignored --nocapture"]
fn build_time_2300_props() {
    let mut reg = AssetRegistry::builtin_starter();
    // Three static meshes of 200 triangles each, like kerbs, tyre walls and trees.
    let ids = ["test_kerb", "test_tyre_wall", "test_tree"];
    for id in ids {
        reg.add_mesh(ball(id, 10, 10), false).unwrap();
    }
    let (world, cells) = grid(48, 48);
    let placements: Vec<_> = (0..2300)
        .map(|k| MeshPlacement {
            mesh_id: ids[k % 3],
            pose: Pose::new(cells[k], 0.5, 0.5, 0.37 * k as f32),
            ..Default::default()
        })
        .collect();
    let mut frame = MeshGpuFrame::new();
    for _ in 0..3 {
        frame = reg.build_gpu_frame_with_clips(&world, &placements, &[]);
    }
    let mut ms = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let f = reg.build_gpu_frame_with_clips(&world, &placements, &[]);
        ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(&f);
    }
    ms.sort_by(f64::total_cmp);
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    eprintln!(
        "build_gpu_frame_with_clips, 2,300 static props of 3 meshes: {} triangles, {} nodes, {} instances; \
         ms per frame over {} runs: min {:.2}, median {:.2}, mean {:.2}, max {:.2}",
        frame.tri_count(),
        frame.node_count(),
        frame.instances.len(),
        ms.len(),
        ms[0],
        ms[ms.len() / 2],
        mean,
        ms[ms.len() - 1]
    );
    assert!(frame.instances.len() >= 2300);
}
