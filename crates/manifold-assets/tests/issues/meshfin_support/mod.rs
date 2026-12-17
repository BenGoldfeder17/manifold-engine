//! Meshes shared by the mesh-finishing tests (issues 99, 139, 140, 145, 146, 155).
#![allow(dead_code)]

use manifold_assets::math::{MAT4_IDENTITY, Mat4, QUAT_IDENTITY, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, MeshAsset, MeshNode, MeshPart, MeshSkin, PartBuilder, PartSkin, Skin,
};

/// Root, a lower bone at the origin and an upper bone 0.5 above it.
pub fn bone_nodes() -> Vec<MeshNode> {
    vec![
        MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("lower", Some(0), [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("upper", Some(1), [0.0, 0.0, 0.5], QUAT_IDENTITY, [1.0; 3]),
    ]
}

/// A strip of two quads in the XZ plane, 0.4 wide and 1.0 tall, facing -Y, with UVs over the
/// whole strip and the given texture layer word.
pub fn strip_part(tex_layer: u32) -> MeshPart {
    let mut b = PartBuilder::new(0);
    b.set_texture(tex_layer);
    for i in 0..2 {
        let (z0, z1) = (0.5 * i as f32, 0.5 * (i + 1) as f32);
        b.add_quad_uv(
            [[-0.2, 0.0, z0], [0.2, 0.0, z0], [0.2, 0.0, z1], [-0.2, 0.0, z1]],
            [[0.0, 1.0 - z0], [1.0, 1.0 - z0], [1.0, 1.0 - z1], [0.0, 1.0 - z1]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.6,
            0.0,
        );
    }
    b.finish()
}

fn translation(t: [f32; 3]) -> Mat4 {
    let mut m = MAT4_IDENTITY;
    m[3] = [t[0], t[1], t[2], 1.0];
    m
}

/// Skin of [`strip_part`] to the two bones of [`bone_nodes`]: the bottom follows the lower bone,
/// the top the upper one, the middle both. `extra_rigid_parts` rigid parts follow.
pub fn strip_skin(part: &MeshPart, extra_rigid_parts: usize) -> MeshSkin {
    let weights: Vec<[f32; 4]> = part.vertices.iter().map(|v| [1.0 - v.pos[2], v.pos[2], 0.0, 0.0]).collect();
    let mut parts = vec![Some(PartSkin {
        skin: 0,
        joints: vec![[0, 1, 0, 0]; part.vertices.len()],
        weights,
    })];
    parts.extend((0..extra_rigid_parts).map(|_| None));
    MeshSkin {
        skins: vec![Skin {
            name: "strip".into(),
            joints: vec![1, 2],
            inverse_bind: vec![MAT4_IDENTITY, translation([0.0, 0.0, -0.5])],
        }],
        parts,
        notes: Vec::new(),
    }
}

/// A clip that bends node `node` about X by `angle` radians at its middle key and back.
pub fn bend_clip(name: &str, node: usize, angle: f32, secs: f32) -> AnimationClip {
    AnimationClip::named(
        name,
        secs,
        vec![AnimChannel::linear(
            node,
            vec![0.0, secs * 0.5, secs],
            ChannelValues::Rotation(vec![QUAT_IDENTITY, quat_from_axis_angle([1.0, 0.0, 0.0], angle), QUAT_IDENTITY]),
        )],
    )
}

/// A clip that lifts node `node` by `dz` at its middle key and back.
pub fn lift_clip(name: &str, node: usize, dz: f32, secs: f32) -> AnimationClip {
    AnimationClip::named(
        name,
        secs,
        vec![AnimChannel::linear(
            node,
            vec![0.0, secs * 0.5, secs],
            ChannelValues::Translation(vec![[0.0; 3], [0.0, 0.0, dz], [0.0; 3]]),
        )],
    )
}

/// A unit box on node 0.
pub fn box_part() -> MeshPart {
    let mut b = PartBuilder::new(0);
    b.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [0.8, 0.4, 0.2, 1.0], 0.5, 0.0);
    b.finish()
}

/// The fields a finish computes, as bits and bytes, for exact comparison.
pub fn finish_fingerprint(m: &MeshAsset) -> ([u32; 3], u32, u32, Vec<u8>, Vec<u8>) {
    (
        m.norm_offset.map(f32::to_bits),
        m.norm_scale.to_bits(),
        m.target_height.to_bits(),
        bytemuck::cast_slice(&m.rest_bvh.tris).to_vec(),
        bytemuck::cast_slice(&m.rest_bvh.nodes).to_vec(),
    )
}
