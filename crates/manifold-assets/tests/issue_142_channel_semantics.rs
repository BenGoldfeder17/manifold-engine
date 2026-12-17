//! Issue 142: the two documented rules of meshes built in code. An animation channel replaces
//! the node's own value (it is not an offset), and a part's vertices are in its node's space.

use manifold_assets::math::{QUAT_IDENTITY, quat_from_axis_angle, quat_mul};
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, GpuMeshTri, MeshAsset, MeshImportOptions, MeshNode,
    MeshRecipe, PartBuilder,
};

const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// A box `0.1..0.3` along X (0.1 thick) on a node resting at `rest`, turned by `rest_rot`.
fn mesh(rest: [f32; 3], rest_rot: [f32; 4], channels: Vec<AnimChannel>) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("joint", Some(0), rest, rest_rot, [1.0; 3]),
    ];
    let mut pb = PartBuilder::new(1);
    pb.add_box([0.1, -0.05, -0.05], [0.3, 0.05, 0.05], [1.0; 4], 0.5, 0.0);
    let clips = if channels.is_empty() { Vec::new() } else { vec![AnimationClip::named("clip", 1.0, channels)] };
    MeshAsset::finish_full_with_options(
        "semantics",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

fn bounds(tris: &[GpuMeshTri]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in tris {
        for p in [
            t.v0,
            [t.v0[0] + t.e1[0], t.v0[1] + t.e1[1], t.v0[2] + t.e1[2]],
            [t.v0[0] + t.e2[0], t.v0[1] + t.e2[1], t.v0[2] + t.e2[2]],
        ] {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    (lo, hi)
}

fn assert_bounds(tris: &[GpuMeshTri], lo: [f32; 3], hi: [f32; 3]) {
    let (l, h) = bounds(tris);
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() <= 1e-5);
    assert!(near(l, lo) && near(h, hi), "bounds {l:?}..{h:?}, expected {lo:?}..{hi:?}");
}

#[test]
fn part_vertices_are_in_their_nodes_space() {
    // A vertex at local x = 0.1 on a node at x = 1 is at x = 1.1.
    let m = mesh([1.0, 0.0, 0.0], QUAT_IDENTITY, Vec::new());
    assert_bounds(&m.rest_triangles(), [1.1, -0.05, -0.05], [1.3, 0.05, 0.05]);
    // The node's rotation turns the part about the node's origin, not about the part.
    let turned = mesh([1.0, 0.0, 0.0], quat_from_axis_angle(Z, std::f32::consts::FRAC_PI_2), Vec::new());
    assert_bounds(&turned.rest_triangles(), [0.95, 0.1, -0.05], [1.05, 0.3, 0.05]);

    // The same in a recipe: `pos` is relative to the part's node.
    let recipe: MeshRecipe = toml::from_str(
        "id = \"local\"\nscale = 1.0\nkeep_origin = true\n\
         [[nodes]]\nname = \"core\"\nposition = [0.0, 0.0, 0.45]\n\
         [[parts]]\nshape = \"box\"\nnode = \"core\"\npos = [0.0, 0.0, 0.0]\nsize = [0.2, 0.2, 0.1]\n",
    )
    .unwrap();
    assert_bounds(&recipe.compile().unwrap().rest_triangles(), [-0.1, -0.1, 0.45], [0.1, 0.1, 0.55]);
}

#[test]
fn a_channel_replaces_the_nodes_value() {
    // The node rests at z = 1. A translation key of z = 0.25 puts it at 0.25, not at 1.25.
    let held = |v: [f32; 3]| AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![v; 2]));
    let m = mesh([0.0, 0.0, 1.0], QUAT_IDENTITY, vec![held([0.0, 0.0, 0.25])]);
    assert_bounds(&m.posed_triangles(0, 0.5), [0.1, -0.05, 0.2], [0.3, 0.05, 0.3]);
    // To move the node 0.25 above its rest position, the key holds rest + offset.
    let m = mesh([0.0, 0.0, 1.0], QUAT_IDENTITY, vec![held([0.0, 0.0, 1.25])]);
    assert_bounds(&m.posed_triangles(0, 0.5), [0.1, -0.05, 1.2], [0.3, 0.05, 1.3]);
    // The rest pose is untouched by the clip.
    assert_bounds(&m.rest_triangles(), [0.1, -0.05, 0.95], [0.3, 0.05, 1.05]);
}

#[test]
fn a_component_without_a_channel_keeps_the_nodes_value() {
    let quarter = quat_from_axis_angle(Z, std::f32::consts::FRAC_PI_2);
    // A rotation channel alone: the node stays at its rest translation and turns there.
    let turn = AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Rotation(vec![quarter; 2]));
    let m = mesh([0.0, 0.0, 1.0], QUAT_IDENTITY, vec![turn.clone()]);
    assert_bounds(&m.posed_triangles(0, 0.5), [-0.05, 0.1, 0.95], [0.05, 0.3, 1.05]);
    // A rotation key replaces the rest rotation too: on a node resting a quarter turn round, the
    // same key leaves it where it rests, and `quat_mul(rest, delta)` turns it a quarter further.
    let rested = mesh([0.0, 0.0, 1.0], quarter, vec![turn]);
    assert_bounds(&rested.posed_triangles(0, 0.5), [-0.05, 0.1, 0.95], [0.05, 0.3, 1.05]);
    let further = AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Rotation(vec![quat_mul(quarter, quarter); 2]));
    let rested = mesh([0.0, 0.0, 1.0], quarter, vec![further]);
    assert_bounds(&rested.posed_triangles(0, 0.5), [-0.3, -0.05, 0.95], [-0.1, 0.05, 1.05]);
    // A translation channel alone keeps the rest rotation.
    let lift = AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![[0.0, 0.0, 2.0]; 2]));
    let m = mesh([0.0, 0.0, 1.0], quarter, vec![lift]);
    assert_bounds(&m.posed_triangles(0, 0.5), [-0.05, 0.1, 1.95], [0.05, 0.3, 2.05]);
}
