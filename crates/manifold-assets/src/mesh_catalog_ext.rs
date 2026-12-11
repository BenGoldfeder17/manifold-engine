//! 60 Extended Multi-Genre 3D `.glb` Models for Manifold Engine (bringing total Starter Content to 100 `.glb` models).
//!
//! Includes:
//! - 12 Articulated & Animated NPC Character Models (`npcs` category)
//! - 10 Sci-Fi & Cyberpunk Props (`scifi`)
//! - 8 Architectural & Urban Props (`architectural`)
//! - 8 Industrial & Heavy Machinery Props (`industrial`)
//! - 8 Interior, Office & Leisure Props (`office`)
//! - 8 Fantasy, Dungeon & Medieval Props (`fantasy`)
//! - 6 Nature, Foliage & Outdoor Props (`nature`)

use crate::gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, Interpolation, MeshAsset, MeshNode, PartBuilder,
};
use crate::math::{QUAT_IDENTITY, quat_from_axis_angle};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

fn spin_z_anim(node_idx: usize, duration: f32) -> AnimationClip {
    AnimationClip {
        name: String::new(),
        duration,
        channels: vec![AnimChannel {
            interpolation: Interpolation::Linear,
            node_idx,
            times: vec![0.0, duration * 0.25, duration * 0.5, duration * 0.75, duration],
            values: ChannelValues::Rotation(vec![
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                quat_from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2),
                quat_from_axis_angle([0.0, 0.0, 1.0], PI),
                quat_from_axis_angle([0.0, 0.0, 1.0], 3.0 * FRAC_PI_2),
                quat_from_axis_angle([0.0, 0.0, 1.0], TAU),
            ]),
        }],
    }
}

fn head_look_anim(node_idx: usize, duration: f32, angle: f32) -> AnimationClip {
    AnimationClip {
        name: String::new(),
        duration,
        channels: vec![AnimChannel {
            interpolation: Interpolation::Linear,
            node_idx,
            times: vec![0.0, duration * 0.3, duration * 0.65, duration],
            values: ChannelValues::Rotation(vec![
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                quat_from_axis_angle([0.0, 0.0, 1.0], angle),
                quat_from_axis_angle([0.0, 0.0, 1.0], -angle),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
            ]),
        }],
    }
}

fn bob_z_anim(node_idx: usize, base_z: f32, amp: f32, duration: f32) -> AnimationClip {
    AnimationClip {
        name: String::new(),
        duration,
        channels: vec![AnimChannel {
            interpolation: Interpolation::Linear,
            node_idx,
            times: vec![0.0, duration * 0.5, duration],
            values: ChannelValues::Translation(vec![[0.0, 0.0, base_z], [0.0, 0.0, base_z + amp], [0.0, 0.0, base_z]]),
        }],
    }
}

fn single_part(id: &str, category: &str, desc: &str, height: f32, build: impl FnOnce(&mut PartBuilder)) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
    let mut pb = PartBuilder::new(0);
    build(&mut pb);
    MeshAsset::finish_with_meta(id, category, desc, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

#[allow(clippy::too_many_arguments)]
fn humanoid_npc(
    id: &str,
    desc: &str,
    height: f32,
    legs_col: [f32; 4],
    torso_col: [f32; 4],
    accent_col: [f32; 4],
    head_col: [f32; 4],
    visor_col: [f32; 4],
    visor_emit: f32,
    extra_body: impl FnOnce(&mut PartBuilder),
    extra_head: impl FnOnce(&mut PartBuilder),
) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("body", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("head", Some(0), [0.0, 0.0, 0.74], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut body = PartBuilder::new(0);
    // Boots & legs
    body.add_box([-0.06, -0.11, 0.0], [0.08, -0.03, 0.08], [0.14, 0.15, 0.18, 1.0], 0.55, 0.0);
    body.add_box([-0.06, 0.03, 0.0], [0.08, 0.11, 0.08], [0.14, 0.15, 0.18, 1.0], 0.55, 0.0);
    body.add_frustum_z([0.0, -0.07], 0.08, 0.44, 0.045, 0.056, 8, legs_col, 0.55, 0.0);
    body.add_frustum_z([0.0, 0.07], 0.08, 0.44, 0.045, 0.056, 8, legs_col, 0.55, 0.0);
    // Torso + accent chest/sash
    body.add_box([-0.085, -0.14, 0.43], [0.085, 0.14, 0.74], torso_col, 0.48, 0.0);
    body.add_box([0.07, -0.11, 0.54], [0.095, 0.11, 0.68], accent_col, 0.30, 0.35);
    // Shoulders & arms
    body.add_uv_sphere([0.0, -0.17, 0.70], 0.052, 6, 8, accent_col, 0.38, 0.0);
    body.add_uv_sphere([0.0, 0.17, 0.70], 0.052, 6, 8, accent_col, 0.38, 0.0);
    body.add_frustum_z([0.0, -0.18], 0.40, 0.69, 0.036, 0.044, 8, torso_col, 0.50, 0.0);
    body.add_frustum_z([0.0, 0.18], 0.40, 0.69, 0.036, 0.044, 8, torso_col, 0.50, 0.0);
    extra_body(&mut body);

    let mut head = PartBuilder::new(1);
    head.add_uv_sphere([0.0, 0.0, 0.09], 0.088, 8, 12, head_col, 0.38, 0.0);
    head.add_box([0.06, -0.055, 0.08], [0.095, 0.055, 0.125], visor_col, 0.12, visor_emit);
    extra_head(&mut head);

    MeshAsset::finish_with_meta(
        id,
        "npcs",
        desc,
        CoordSpace::ManifoldZUp,
        nodes,
        vec![body.finish(), head.finish()],
        Some(head_look_anim(1, 3.8, 0.38)),
        height,
    )
}

// ============================================================================
// 1..12: ARTICULATED & ANIMATED NPC CHARACTER MODELS
// ============================================================================

pub fn builtin_npc_scientist() -> MeshAsset {
    humanoid_npc(
        "npc_scientist",
        "Animated research scientist NPC in white lab coat holding glowing cyan data tablet",
        0.92,
        [0.24, 0.28, 0.36, 1.0],
        [0.92, 0.94, 0.96, 1.0],
        [0.18, 0.76, 0.96, 1.0],
        [0.86, 0.74, 0.64, 1.0],
        [0.20, 0.85, 1.0, 1.0],
        1.4,
        |pb| {
            // Lab coat skirt & glowing data pad
            pb.add_box([-0.09, -0.145, 0.26], [0.07, 0.145, 0.44], [0.90, 0.92, 0.95, 1.0], 0.55, 0.0);
            pb.add_box([0.09, 0.08, 0.48], [0.16, 0.22, 0.56], [0.14, 0.86, 1.0, 1.0], 0.12, 1.8);
        },
        |head| {
            head.add_uv_sphere([0.0, 0.0, 0.15], 0.082, 6, 10, [0.28, 0.22, 0.18, 1.0], 0.70, 0.0);
        },
    )
}

pub fn builtin_npc_guard() -> MeshAsset {
    humanoid_npc(
        "npc_guard",
        "Animated tactical facility security guard NPC with armor pauldrons & amber visor",
        0.96,
        [0.16, 0.20, 0.28, 1.0],
        [0.20, 0.28, 0.42, 1.0],
        [0.88, 0.68, 0.18, 1.0],
        [0.22, 0.26, 0.32, 1.0],
        [1.0, 0.74, 0.18, 1.0],
        2.0,
        |pb| {
            // Chest armor plate & baton/carbine sidearm
            pb.add_box([-0.10, -0.15, 0.50], [0.105, 0.15, 0.72], [0.24, 0.30, 0.40, 1.0], 0.32, 0.0);
            pb.add_cylinder_x(0.06, 0.30, -0.16, 0.50, 0.022, 8, [0.15, 0.17, 0.20, 1.0], 0.35, 0.0);
        },
        |head| {
            head.add_frustum_z([0.0, 0.0], 0.13, 0.19, 0.095, 0.075, 10, [0.18, 0.22, 0.30, 1.0], 0.30, 0.0);
        },
    )
}

pub fn builtin_npc_merchant() -> MeshAsset {
    humanoid_npc(
        "npc_merchant",
        "Animated cloaked trade merchant NPC with supply pack & glowing amber lantern",
        0.92,
        [0.30, 0.22, 0.16, 1.0],
        [0.54, 0.20, 0.26, 1.0],
        [0.92, 0.72, 0.24, 1.0],
        [0.82, 0.68, 0.56, 1.0],
        [0.95, 0.78, 0.28, 1.0],
        0.8,
        |pb| {
            // Heavy merchant supply backpack & glowing lantern on side
            pb.add_box([-0.22, -0.14, 0.42], [-0.08, 0.14, 0.76], [0.42, 0.28, 0.16, 1.0], 0.68, 0.0);
            pb.add_uv_sphere([-0.15, 0.18, 0.68], 0.055, 6, 8, [1.0, 0.80, 0.24, 1.0], 0.15, 2.6);
        },
        |head| {
            head.add_frustum_z([0.0, 0.0], 0.14, 0.22, 0.12, 0.05, 10, [0.46, 0.16, 0.22, 1.0], 0.65, 0.0);
        },
    )
}

pub fn builtin_npc_engineer() -> MeshAsset {
    humanoid_npc(
        "npc_engineer",
        "Animated high-visibility industrial technician NPC with hard hat & hydraulic wrench",
        0.93,
        [0.22, 0.24, 0.28, 1.0],
        [0.92, 0.56, 0.12, 1.0],
        [0.95, 0.84, 0.22, 1.0],
        [0.84, 0.70, 0.58, 1.0],
        [0.24, 0.88, 0.96, 1.0],
        1.1,
        |pb| {
            pb.add_box([-0.16, -0.10, 0.48], [-0.08, 0.10, 0.70], [0.32, 0.36, 0.42, 1.0], 0.40, 0.0);
            pb.add_box([0.04, 0.16, 0.34], [0.10, 0.22, 0.60], [0.68, 0.72, 0.78, 1.0], 0.25, 0.0);
        },
        |head| {
            head.add_frustum_z([0.0, 0.0], 0.14, 0.20, 0.105, 0.072, 10, [0.96, 0.76, 0.12, 1.0], 0.30, 0.0);
        },
    )
}

pub fn builtin_npc_medic() -> MeshAsset {
    humanoid_npc(
        "npc_medic",
        "Animated field trauma medic NPC with crimson emblem armor & glowing bio-heal pack",
        0.92,
        [0.78, 0.82, 0.86, 1.0],
        [0.92, 0.94, 0.96, 1.0],
        [0.90, 0.18, 0.20, 1.0],
        [0.88, 0.90, 0.94, 1.0],
        [0.25, 0.95, 0.65, 1.0],
        2.0,
        |pb| {
            pb.add_box([-0.18, -0.11, 0.48], [-0.08, 0.11, 0.72], [0.90, 0.92, 0.94, 1.0], 0.30, 0.0);
            pb.add_box([-0.19, -0.05, 0.56], [-0.17, 0.05, 0.64], [0.22, 0.95, 0.55, 1.0], 0.15, 2.2);
        },
        |_| {},
    )
}

pub fn builtin_npc_archivist() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("robed_body", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("floating_tome", Some(0), [0.22, 0.14, 0.62], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut body = PartBuilder::new(0);
    body.add_frustum_z([0.0, 0.0], 0.0, 0.74, 0.20, 0.12, 12, [0.24, 0.14, 0.42, 1.0], 0.72, 0.0);
    body.add_box([0.06, -0.06, 0.12], [0.13, 0.06, 0.70], [0.92, 0.74, 0.22, 1.0], 0.28, 0.4);
    body.add_uv_sphere([0.0, 0.0, 0.83], 0.088, 8, 10, [0.30, 0.18, 0.50, 1.0], 0.65, 0.0);
    body.add_box([0.06, -0.045, 0.81], [0.095, 0.045, 0.85], [0.46, 0.88, 1.0, 1.0], 0.10, 2.6);

    let mut tome = PartBuilder::new(1);
    tome.add_box([-0.06, -0.09, -0.02], [0.06, 0.09, 0.02], [0.58, 0.24, 0.95, 1.0], 0.22, 1.8);
    tome.add_torus_z([0.0, 0.0, 0.0], 0.11, 0.012, 12, 5, [0.95, 0.80, 0.28, 1.0], 0.18, 1.4);

    MeshAsset::finish_with_meta(
        "npc_archivist",
        "npcs",
        "Animated arcane sanctum archivist NPC with orbiting glowing runic grimoire",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![body.finish(), tome.finish()],
        Some(spin_z_anim(1, 3.4)),
        0.96,
    )
}

pub fn builtin_npc_knight() -> MeshAsset {
    humanoid_npc(
        "npc_knight",
        "Animated armored paladin knight NPC with steel kite shield & crimson helm plume",
        0.98,
        [0.52, 0.56, 0.62, 1.0],
        [0.64, 0.68, 0.74, 1.0],
        [0.88, 0.72, 0.24, 1.0],
        [0.68, 0.72, 0.78, 1.0],
        [0.10, 0.12, 0.16, 1.0],
        0.0,
        |pb| {
            // Kite shield on left side
            pb.add_box([0.02, -0.25, 0.34], [0.08, -0.20, 0.72], [0.70, 0.74, 0.80, 1.0], 0.22, 0.0);
            pb.add_box([0.06, -0.24, 0.48], [0.09, -0.21, 0.58], [0.92, 0.74, 0.22, 1.0], 0.18, 0.5);
        },
        |head| {
            head.add_box([-0.04, -0.02, 0.17], [0.08, 0.02, 0.26], [0.85, 0.16, 0.18, 1.0], 0.65, 0.0);
        },
    )
}

pub fn builtin_npc_android_guide() -> MeshAsset {
    humanoid_npc(
        "npc_android_guide",
        "Animated porcelain-and-cyan holographic concierge android NPC",
        0.92,
        [0.88, 0.91, 0.96, 1.0],
        [0.94, 0.96, 0.99, 1.0],
        [0.16, 0.88, 1.0, 1.0],
        [0.95, 0.97, 1.0, 1.0],
        [0.18, 0.92, 1.0, 1.0],
        2.8,
        |pb| {
            pb.add_torus_z([0.0, 0.0, 0.62], 0.15, 0.014, 14, 5, [0.16, 0.90, 1.0, 1.0], 0.10, 2.2);
        },
        |head| {
            head.add_torus_z([0.0, 0.0, 0.20], 0.08, 0.010, 12, 4, [0.20, 0.92, 1.0, 1.0], 0.10, 2.5);
        },
    )
}

pub fn builtin_npc_hazmat_scout() -> MeshAsset {
    humanoid_npc(
        "npc_hazmat_scout",
        "Animated yellow Backrooms hazmat explorer NPC with twin oxygen tanks & headlamp",
        0.94,
        [0.90, 0.74, 0.14, 1.0],
        [0.94, 0.78, 0.16, 1.0],
        [0.20, 0.22, 0.26, 1.0],
        [0.92, 0.76, 0.16, 1.0],
        [0.14, 0.20, 0.28, 1.0],
        0.3,
        |pb| {
            pb.add_frustum_z([-0.14, -0.05], 0.44, 0.74, 0.042, 0.042, 8, [0.76, 0.80, 0.84, 1.0], 0.30, 0.0);
            pb.add_frustum_z([-0.14, 0.05], 0.44, 0.74, 0.042, 0.042, 8, [0.76, 0.80, 0.84, 1.0], 0.30, 0.0);
        },
        |head| {
            head.add_uv_sphere([0.075, 0.0, 0.16], 0.025, 6, 8, [1.0, 0.96, 0.80, 1.0], 0.10, 3.0);
        },
    )
}

pub fn builtin_npc_wanderer() -> MeshAsset {
    humanoid_npc(
        "npc_wanderer",
        "Animated hooded non-Euclidean nomad NPC carrying a glowing compass staff",
        0.94,
        [0.26, 0.24, 0.22, 1.0],
        [0.34, 0.42, 0.38, 1.0],
        [0.62, 0.48, 0.28, 1.0],
        [0.30, 0.38, 0.34, 1.0],
        [0.42, 0.95, 0.80, 1.0],
        2.0,
        |pb| {
            // Compass staff held at right side
            pb.add_frustum_z([0.08, -0.22], 0.0, 0.96, 0.018, 0.018, 8, [0.46, 0.32, 0.18, 1.0], 0.65, 0.0);
            pb.add_uv_sphere([0.08, -0.22, 1.00], 0.055, 6, 10, [0.24, 0.96, 0.82, 1.0], 0.08, 2.8);
        },
        |_| {},
    )
}

pub fn builtin_npc_cyber_hacker() -> MeshAsset {
    humanoid_npc(
        "npc_cyber_hacker",
        "Animated cyberpunk netrunner NPC with neon magenta AR visor & glowing wrist deck",
        0.91,
        [0.14, 0.14, 0.20, 1.0],
        [0.16, 0.14, 0.24, 1.0],
        [0.96, 0.20, 0.72, 1.0],
        [0.78, 0.66, 0.58, 1.0],
        [0.98, 0.22, 0.78, 1.0],
        2.8,
        |pb| {
            pb.add_box([0.06, -0.22, 0.44], [0.14, -0.14, 0.50], [0.16, 0.92, 1.0, 1.0], 0.12, 2.4);
        },
        |head| {
            head.add_box([-0.06, -0.08, 0.15], [0.04, 0.08, 0.19], [0.18, 0.90, 1.0, 1.0], 0.20, 1.4);
        },
    )
}

pub fn builtin_npc_companion_drone() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("core", None, [0.0, 0.0, 0.55], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("halo", Some(0), [0.0, 0.0, 0.0], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut core = PartBuilder::new(0);
    core.add_uv_sphere([0.0, 0.0, 0.0], 0.14, 10, 14, [0.92, 0.95, 0.98, 1.0], 0.18, 0.0);
    core.add_uv_sphere([0.11, 0.0, 0.02], 0.055, 8, 10, [0.22, 0.96, 0.72, 1.0], 0.06, 2.8);

    let mut halo = PartBuilder::new(1);
    halo.add_torus_z([0.0, 0.0, 0.0], 0.22, 0.018, 16, 6, [0.20, 0.88, 1.0, 1.0], 0.12, 2.0);
    halo.add_uv_sphere([0.22, 0.0, 0.0], 0.032, 6, 8, [1.0, 0.82, 0.26, 1.0], 0.10, 2.4);

    let anim = AnimationClip {
        name: String::new(),
        duration: 2.6,
        channels: vec![
            bob_z_anim(0, 0.52, 0.10, 2.6).channels.remove(0),
            spin_z_anim(1, 2.6).channels.remove(0),
        ],
    };
    MeshAsset::finish_with_meta(
        "npc_companion_drone",
        "npcs",
        "Animated friendly AI companion sphere with orbiting emerald-cyan halo ring",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![core.finish(), halo.finish()],
        Some(anim),
        0.74,
    )
}

// ============================================================================
// 13..22: SCI-FI & CYBERPUNK PROPS (10)
// ============================================================================

pub fn builtin_plasma_conduit() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("frame", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("ring", Some(0), [0.0, 0.0, 0.60], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut f = PartBuilder::new(0);
    f.add_frustum_z([0.0, 0.0], 0.0, 0.12, 0.22, 0.18, 10, [0.24, 0.27, 0.32, 1.0], 0.35, 0.0);
    f.add_frustum_z([0.0, 0.0], 0.12, 1.12, 0.09, 0.09, 10, [0.16, 0.88, 1.0, 1.0], 0.08, 2.8);
    f.add_frustum_z([0.0, 0.0], 1.12, 1.24, 0.18, 0.22, 10, [0.24, 0.27, 0.32, 1.0], 0.35, 0.0);
    let mut r = PartBuilder::new(1);
    r.add_torus_z([0.0, 0.0, 0.0], 0.18, 0.02, 14, 6, [0.85, 0.88, 0.92, 1.0], 0.20, 0.4);
    MeshAsset::finish_with_meta(
        "plasma_conduit",
        "scifi",
        "Animated vertical plasma energy conduit tower",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![f.finish(), r.finish()],
        Some(bob_z_anim(1, 0.35, 0.50, 2.4)),
        1.24,
    )
}

pub fn builtin_teleporter_pad() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("pad", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("ring", Some(0), [0.0, 0.0, 0.14], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut p = PartBuilder::new(0);
    p.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.42, 0.38, 12, [0.22, 0.26, 0.32, 1.0], 0.35, 0.0);
    p.add_frustum_z([0.0, 0.0], 0.08, 0.10, 0.32, 0.32, 12, [0.18, 0.86, 1.0, 1.0], 0.10, 2.6);
    let mut r = PartBuilder::new(1);
    r.add_torus_z([0.0, 0.0, 0.0], 0.30, 0.018, 16, 5, [0.64, 0.32, 1.0, 1.0], 0.10, 2.5);
    MeshAsset::finish_with_meta(
        "teleporter_pad",
        "scifi",
        "Animated quantum teleportation disc pad",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![p.finish(), r.finish()],
        Some(bob_z_anim(1, 0.12, 0.32, 2.2)),
        0.48,
    )
}

pub fn builtin_server_tower() -> MeshAsset {
    single_part("server_tower", "scifi", "Tall mainframe server blade cabinet with cyan status LEDs", 1.12, |pb| {
        pb.add_box([-0.18, -0.22, 0.0], [0.18, 0.22, 1.12], [0.16, 0.18, 0.22, 1.0], 0.38, 0.0);
        for i in 0..5 {
            let z = 0.12 + i as f32 * 0.19;
            pb.add_box([0.18, -0.17, z], [0.195, 0.17, z + 0.12], [0.24, 0.27, 0.32, 1.0], 0.32, 0.0);
            pb.add_box([0.195, -0.14, z + 0.04], [0.205, 0.06, z + 0.07], [0.18, 0.90, 1.0, 1.0], 0.10, 2.2);
        }
    })
}

pub fn builtin_radar_dish() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("mast", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("dish", Some(0), [0.0, 0.0, 0.82], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut m = PartBuilder::new(0);
    m.add_frustum_z([0.0, 0.0], 0.0, 0.18, 0.24, 0.16, 8, [0.28, 0.32, 0.38, 1.0], 0.45, 0.0);
    m.add_frustum_z([0.0, 0.0], 0.18, 0.82, 0.06, 0.05, 8, [0.58, 0.62, 0.68, 1.0], 0.32, 0.0);
    let mut d = PartBuilder::new(1);
    d.add_frustum_z([0.0, 0.0], 0.0, 0.18, 0.06, 0.34, 14, [0.84, 0.88, 0.92, 1.0], 0.26, 0.0);
    d.add_uv_sphere([0.0, 0.0, 0.22], 0.045, 6, 8, [1.0, 0.30, 0.14, 1.0], 0.12, 2.5);
    MeshAsset::finish_with_meta(
        "radar_dish",
        "scifi",
        "Rotating parabolic deep-space telemetry radar dish",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![m.finish(), d.finish()],
        Some(spin_z_anim(1, 5.0)),
        1.18,
    )
}

pub fn builtin_airlock_console() -> MeshAsset {
    single_part("airlock_console", "scifi", "Angled bulkhead airlock override terminal with dual screens", 0.72, |pb| {
        pb.add_box([-0.14, -0.22, 0.0], [0.14, 0.22, 0.46], [0.26, 0.30, 0.36, 1.0], 0.40, 0.0);
        pb.add_box([-0.16, -0.24, 0.46], [0.16, 0.24, 0.70], [0.20, 0.24, 0.30, 1.0], 0.35, 0.0);
        pb.add_box([0.16, -0.18, 0.50], [0.175, 0.18, 0.66], [0.16, 0.84, 1.0, 1.0], 0.10, 2.0);
    })
}

pub fn builtin_vending_machine() -> MeshAsset {
    single_part(
        "vending_machine",
        "scifi",
        "Illuminated cyber-plaza beverage & synth-snack vending kiosk",
        1.04,
        |pb| {
            pb.add_box([-0.20, -0.24, 0.0], [0.20, 0.24, 1.04], [0.18, 0.22, 0.32, 1.0], 0.36, 0.0);
            pb.add_box([0.20, -0.19, 0.36], [0.215, 0.12, 0.94], [0.95, 0.34, 0.72, 1.0], 0.12, 1.8);
            pb.add_box([0.20, 0.14, 0.50], [0.215, 0.20, 0.80], [0.18, 0.88, 1.0, 1.0], 0.12, 1.6);
            pb.add_box([0.20, -0.16, 0.10], [0.215, 0.16, 0.26], [0.08, 0.10, 0.14, 1.0], 0.50, 0.0);
        },
    )
}

pub fn builtin_neon_billboard() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("stand", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("halo_bar", Some(0), [0.0, 0.0, 0.92], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut s = PartBuilder::new(0);
    s.add_box([-0.08, -0.34, 0.0], [0.08, 0.34, 0.12], [0.18, 0.20, 0.24, 1.0], 0.45, 0.0);
    s.add_box([-0.04, -0.32, 0.12], [0.04, 0.32, 1.08], [0.12, 0.14, 0.20, 1.0], 0.35, 0.0);
    s.add_box([0.04, -0.28, 0.24], [0.055, 0.28, 0.98], [0.96, 0.20, 0.72, 1.0], 0.10, 2.4);
    let mut b = PartBuilder::new(1);
    b.add_box([0.055, -0.26, -0.02], [0.07, 0.26, 0.02], [0.18, 0.92, 1.0, 1.0], 0.08, 3.0);
    MeshAsset::finish_with_meta(
        "neon_billboard",
        "scifi",
        "Animated cyberpunk freestanding neon holo-billboard",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![s.finish(), b.finish()],
        Some(bob_z_anim(1, 0.32, 0.56, 2.0)),
        1.10,
    )
}

pub fn builtin_hover_bike() -> MeshAsset {
    single_part("hover_bike", "scifi", "Sleek parked anti-grav courier hoverbike with cyan thrusters", 0.58, |pb| {
        pb.add_box([-0.42, -0.14, 0.18], [0.38, 0.14, 0.38], [0.84, 0.22, 0.20, 1.0], 0.24, 0.0);
        pb.add_box([0.16, -0.12, 0.38], [0.32, 0.12, 0.52], [0.16, 0.20, 0.26, 1.0], 0.20, 0.0);
        pb.add_box([0.22, -0.24, 0.48], [0.28, 0.24, 0.54], [0.26, 0.28, 0.32, 1.0], 0.30, 0.0);
        pb.add_torus_z([-0.34, 0.0, 0.12], 0.12, 0.025, 12, 5, [0.18, 0.90, 1.0, 1.0], 0.10, 2.6);
        pb.add_torus_z([0.32, 0.0, 0.12], 0.12, 0.025, 12, 5, [0.18, 0.90, 1.0, 1.0], 0.10, 2.6);
    })
}

pub fn builtin_data_core() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("base", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("cube", Some(0), [0.0, 0.0, 0.44], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut b = PartBuilder::new(0);
    b.add_frustum_z([0.0, 0.0], 0.0, 0.22, 0.20, 0.14, 8, [0.22, 0.25, 0.30, 1.0], 0.32, 0.0);
    let mut c = PartBuilder::new(1);
    c.add_box([-0.11, -0.11, -0.11], [0.11, 0.11, 0.11], [0.16, 0.92, 0.86, 1.0], 0.10, 2.4);
    c.add_torus_z([0.0, 0.0, 0.0], 0.18, 0.015, 12, 5, [0.95, 0.78, 0.24, 1.0], 0.16, 0.8);
    MeshAsset::finish_with_meta(
        "data_core",
        "scifi",
        "Levitating rotating quantum data cube on plinth",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![b.finish(), c.finish()],
        Some(spin_z_anim(1, 3.0)),
        0.68,
    )
}

pub fn builtin_stasis_tube() -> MeshAsset {
    single_part(
        "stasis_tube",
        "scifi",
        "Vertical glass specimen stasis cylinder with glowing bioluminescent core",
        1.15,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.16, 0.24, 0.22, 12, [0.22, 0.25, 0.30, 1.0], 0.36, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.16, 0.98, 0.18, 0.18, 12, [0.24, 0.90, 0.56, 1.0], 0.08, 1.6);
            pb.add_frustum_z([0.0, 0.0], 0.98, 1.15, 0.22, 0.24, 12, [0.22, 0.25, 0.30, 1.0], 0.36, 0.0);
        },
    )
}

// ============================================================================
// 23..30: ARCHITECTURAL & URBAN PROPS (8)
// ============================================================================

pub fn builtin_gothic_pillar() -> MeshAsset {
    single_part(
        "gothic_pillar",
        "architectural",
        "Clustered gothic cathedral stone pier with carved capital",
        1.40,
        |pb| {
            pb.add_box([-0.24, -0.24, 0.0], [0.24, 0.24, 0.16], [0.48, 0.47, 0.45, 1.0], 0.70, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.16, 1.24, 0.17, 0.15, 8, [0.56, 0.55, 0.52, 1.0], 0.65, 0.0);
            for &(ox, oy) in &[(0.14, 0.0), (-0.14, 0.0), (0.0, 0.14), (0.0, -0.14)] {
                pb.add_frustum_z([ox, oy], 0.16, 1.24, 0.045, 0.045, 6, [0.62, 0.60, 0.57, 1.0], 0.60, 0.0);
            }
            pb.add_box([-0.25, -0.25, 1.24], [0.25, 0.25, 1.40], [0.50, 0.49, 0.46, 1.0], 0.68, 0.0);
        },
    )
}

pub fn builtin_iron_railing() -> MeshAsset {
    single_part("iron_railing", "architectural", "Wrought-iron architectural balustrade railing section", 0.56, |pb| {
        pb.add_box([-0.04, -0.44, 0.50], [0.04, 0.44, 0.56], [0.18, 0.19, 0.22, 1.0], 0.42, 0.0);
        pb.add_box([-0.04, -0.44, 0.0], [0.04, 0.44, 0.06], [0.18, 0.19, 0.22, 1.0], 0.45, 0.0);
        for i in 0..5 {
            let y = -0.38 + i as f32 * 0.19;
            pb.add_box([-0.025, y - 0.02, 0.06], [0.025, y + 0.02, 0.50], [0.22, 0.23, 0.26, 1.0], 0.45, 0.0);
        }
    })
}

pub fn builtin_stone_stair_block() -> MeshAsset {
    single_part(
        "stone_stair_block",
        "architectural",
        "Three-tier carved limestone architectural stair block",
        0.48,
        |pb| {
            pb.add_box([-0.36, -0.36, 0.0], [0.36, 0.36, 0.16], [0.76, 0.73, 0.68, 1.0], 0.72, 0.0);
            pb.add_box([-0.12, -0.36, 0.16], [0.36, 0.36, 0.32], [0.79, 0.76, 0.71, 1.0], 0.70, 0.0);
            pb.add_box([0.12, -0.36, 0.32], [0.36, 0.36, 0.48], [0.82, 0.79, 0.74, 1.0], 0.68, 0.0);
        },
    )
}

pub fn builtin_park_bench() -> MeshAsset {
    single_part("park_bench", "architectural", "Slatted oak & cast-iron courtyard plaza bench", 0.48, |pb| {
        pb.add_box([-0.16, -0.38, 0.22], [0.16, 0.38, 0.27], [0.52, 0.34, 0.18, 1.0], 0.55, 0.0);
        pb.add_box([-0.16, -0.38, 0.27], [-0.11, 0.38, 0.48], [0.50, 0.32, 0.17, 1.0], 0.55, 0.0);
        pb.add_box([-0.15, -0.34, 0.0], [0.15, -0.28, 0.22], [0.18, 0.19, 0.22, 1.0], 0.45, 0.0);
        pb.add_box([-0.15, 0.28, 0.0], [0.15, 0.34, 0.22], [0.18, 0.19, 0.22, 1.0], 0.45, 0.0);
    })
}

pub fn builtin_clock_tower_dial() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("frame", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("hand", Some(0), [0.06, 0.0, 0.32], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut f = PartBuilder::new(0);
    f.add_cylinder_x(-0.04, 0.04, 0.0, 0.32, 0.30, 16, [0.82, 0.68, 0.28, 1.0], 0.25, 0.0);
    f.add_cylinder_x(0.04, 0.055, 0.0, 0.32, 0.26, 16, [0.94, 0.92, 0.86, 1.0], 0.35, 0.4);
    let mut h = PartBuilder::new(1);
    h.add_box([0.0, -0.015, 0.0], [0.018, 0.015, 0.20], [0.14, 0.16, 0.20, 1.0], 0.30, 0.0);
    MeshAsset::finish_with_meta(
        "clock_tower_dial",
        "architectural",
        "Animated brass courtyard clock dial with rotating hand",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![f.finish(), h.finish()],
        Some(spin_z_anim(1, 6.0)),
        0.64,
    )
}

pub fn builtin_gazebo_pavilion() -> MeshAsset {
    single_part("gazebo_pavilion", "architectural", "Octagonal classical stone courtyard gazebo canopy", 1.48, |pb| {
        pb.add_frustum_z([0.0, 0.0], 0.0, 0.10, 0.56, 0.54, 8, [0.76, 0.74, 0.70, 1.0], 0.60, 0.0);
        for i in 0..4 {
            let a = (i as f32 / 4.0) * TAU + 0.4;
            pb.add_frustum_z(
                [a.cos() * 0.44, a.sin() * 0.44],
                0.10,
                1.12,
                0.045,
                0.04,
                8,
                [0.86, 0.85, 0.82, 1.0],
                0.40,
                0.0,
            );
        }
        pb.add_frustum_z([0.0, 0.0], 1.12, 1.48, 0.60, 0.02, 8, [0.28, 0.56, 0.48, 1.0], 0.42, 0.0);
    })
}

pub fn builtin_stone_statue() -> MeshAsset {
    single_part(
        "stone_statue",
        "architectural",
        "Classical white marble museum sculpture bust on tiered plinth",
        1.16,
        |pb| {
            pb.add_box([-0.20, -0.20, 0.0], [0.20, 0.20, 0.46], [0.84, 0.85, 0.88, 1.0], 0.24, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.46, 0.92, 0.14, 0.11, 12, [0.90, 0.91, 0.94, 1.0], 0.20, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 1.04], 0.10, 8, 12, [0.92, 0.93, 0.96, 1.0], 0.18, 0.0);
        },
    )
}

pub fn builtin_bridge_span() -> MeshAsset {
    single_part("bridge_span", "architectural", "Arched timber and iron decorative courtyard footbridge", 0.42, |pb| {
        pb.add_box([-0.46, -0.26, 0.0], [0.46, 0.26, 0.12], [0.48, 0.32, 0.18, 1.0], 0.65, 0.0);
        pb.add_box([-0.46, -0.26, 0.12], [0.46, -0.22, 0.42], [0.22, 0.24, 0.26, 1.0], 0.45, 0.0);
        pb.add_box([-0.46, 0.22, 0.12], [0.46, 0.26, 0.42], [0.22, 0.24, 0.26, 1.0], 0.45, 0.0);
    })
}

// ============================================================================
// 31..38: INDUSTRIAL & MACHINERY PROPS (8)
// ============================================================================

pub fn builtin_shipping_container() -> MeshAsset {
    single_part("shipping_container", "industrial", "Corrugated teal steel intermodal freight container", 0.98, |pb| {
        pb.add_box([-0.46, -0.26, 0.0], [0.46, 0.26, 0.98], [0.16, 0.46, 0.56, 1.0], 0.48, 0.0);
        pb.add_box([-0.47, -0.27, 0.0], [0.47, 0.27, 0.06], [0.14, 0.16, 0.18, 1.0], 0.55, 0.0);
        pb.add_box([-0.47, -0.27, 0.92], [0.47, 0.27, 0.98], [0.14, 0.16, 0.18, 1.0], 0.55, 0.0);
    })
}

pub fn builtin_generator_unit() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("body", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("fan", Some(0), [0.30, 0.0, 0.30], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut b = PartBuilder::new(0);
    b.add_box([-0.30, -0.20, 0.0], [0.30, 0.20, 0.54], [0.86, 0.62, 0.14, 1.0], 0.42, 0.0);
    b.add_frustum_z([-0.20, 0.0], 0.54, 0.78, 0.04, 0.04, 8, [0.26, 0.28, 0.32, 1.0], 0.40, 0.0);
    let mut f = PartBuilder::new(1);
    f.add_box([0.0, -0.12, -0.02], [0.02, 0.12, 0.02], [0.18, 0.20, 0.24, 1.0], 0.35, 0.0);
    f.add_box([0.0, -0.02, -0.12], [0.02, 0.02, 0.12], [0.18, 0.20, 0.24, 1.0], 0.35, 0.0);
    MeshAsset::finish_with_meta(
        "generator_unit",
        "industrial",
        "Animated yellow diesel power generator with exhaust stack",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![b.finish(), f.finish()],
        Some(spin_z_anim(1, 1.2)),
        0.78,
    )
}

pub fn builtin_conveyor_roller() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("frame", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("belt", Some(0), [0.0, 0.0, 0.34], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut f = PartBuilder::new(0);
    f.add_box([-0.42, -0.22, 0.26], [0.42, 0.22, 0.34], [0.28, 0.32, 0.36, 1.0], 0.45, 0.0);
    for &(lx, ly) in &[(-0.36, -0.18), (-0.36, 0.18), (0.36, -0.18), (0.36, 0.18)] {
        f.add_box([lx - 0.03, ly - 0.03, 0.0], [lx + 0.03, ly + 0.03, 0.26], [0.22, 0.24, 0.28, 1.0], 0.45, 0.0);
    }
    let mut b = PartBuilder::new(1);
    b.add_box([-0.38, -0.18, 0.0], [0.38, 0.18, 0.03], [0.14, 0.15, 0.18, 1.0], 0.72, 0.0);
    MeshAsset::finish_with_meta(
        "conveyor_roller",
        "industrial",
        "Factory roller conveyor belt section",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![f.finish(), b.finish()],
        Some(bob_z_anim(1, 0.34, 0.015, 1.0)),
        0.38,
    )
}

pub fn builtin_welding_tank() -> MeshAsset {
    single_part(
        "welding_tank",
        "industrial",
        "Pressurized twin oxygen-acetylene welding gas cylinder cart",
        0.78,
        |pb| {
            pb.add_box([-0.14, -0.18, 0.0], [0.14, 0.18, 0.05], [0.24, 0.26, 0.30, 1.0], 0.50, 0.0);
            pb.add_frustum_z([0.0, -0.09], 0.05, 0.68, 0.075, 0.075, 10, [0.16, 0.56, 0.32, 1.0], 0.32, 0.0);
            pb.add_frustum_z([0.0, 0.09], 0.05, 0.60, 0.08, 0.08, 10, [0.76, 0.18, 0.16, 1.0], 0.32, 0.0);
            pb.add_uv_sphere([0.0, -0.09, 0.71], 0.05, 6, 8, [0.85, 0.72, 0.22, 1.0], 0.22, 0.0);
        },
    )
}

pub fn builtin_toolbox_chest() -> MeshAsset {
    single_part("toolbox_chest", "industrial", "Crimson rolling mechanics multi-drawer tool chest", 0.66, |pb| {
        pb.add_box([-0.18, -0.28, 0.06], [0.18, 0.28, 0.66], [0.78, 0.14, 0.14, 1.0], 0.32, 0.0);
        for i in 0..4 {
            let z = 0.10 + i as f32 * 0.13;
            pb.add_box([0.18, -0.24, z], [0.195, 0.24, z + 0.09], [0.86, 0.88, 0.90, 1.0], 0.22, 0.0);
        }
    })
}

pub fn builtin_warning_beacon() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("stand", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("lamp", Some(0), [0.0, 0.0, 0.66], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut s = PartBuilder::new(0);
    s.add_frustum_z([0.0, 0.0], 0.0, 0.10, 0.16, 0.12, 8, [0.16, 0.16, 0.18, 1.0], 0.55, 0.0);
    s.add_frustum_z([0.0, 0.0], 0.10, 0.62, 0.04, 0.04, 8, [0.92, 0.72, 0.12, 1.0], 0.42, 0.0);
    let mut l = PartBuilder::new(1);
    l.add_uv_sphere([0.0, 0.0, 0.04], 0.08, 8, 10, [1.0, 0.42, 0.08, 1.0], 0.10, 3.2);
    MeshAsset::finish_with_meta(
        "warning_beacon",
        "industrial",
        "Rotating amber industrial hazard strobe beacon",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![s.finish(), l.finish()],
        Some(spin_z_anim(1, 1.0)),
        0.76,
    )
}

pub fn builtin_crane_hoist() -> MeshAsset {
    single_part("crane_hoist", "industrial", "Overhead yellow gantry crane beam and steel hook", 1.24, |pb| {
        pb.add_box([-0.38, -0.08, 1.06], [0.38, 0.08, 1.24], [0.92, 0.68, 0.10, 1.0], 0.40, 0.0);
        pb.add_frustum_z([0.0, 0.0], 0.42, 1.06, 0.018, 0.018, 6, [0.36, 0.38, 0.42, 1.0], 0.35, 0.0);
        pb.add_box([-0.08, -0.06, 0.26], [0.08, 0.06, 0.42], [0.22, 0.24, 0.28, 1.0], 0.40, 0.0);
        pb.add_torus_z([0.0, 0.0, 0.18], 0.07, 0.018, 10, 5, [0.68, 0.70, 0.74, 1.0], 0.25, 0.0);
    })
}

pub fn builtin_fuel_silo() -> MeshAsset {
    single_part(
        "fuel_silo",
        "industrial",
        "Cylindrical pressurized chemical storage silo with support struts",
        1.28,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.20, 1.12, 0.28, 0.28, 14, [0.76, 0.79, 0.82, 1.0], 0.34, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 1.12], 0.28, 8, 14, [0.76, 0.79, 0.82, 1.0], 0.34, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.58, 0.72, 0.285, 0.285, 14, [0.92, 0.52, 0.10, 1.0], 0.40, 0.0);
            for i in 0..4 {
                let a = (i as f32 / 4.0) * TAU;
                pb.add_frustum_z(
                    [a.cos() * 0.22, a.sin() * 0.22],
                    0.0,
                    0.26,
                    0.035,
                    0.035,
                    6,
                    [0.26, 0.28, 0.32, 1.0],
                    0.45,
                    0.0,
                );
            }
        },
    )
}

// ============================================================================
// 39..46: INTERIOR, OFFICE & LEISURE PROPS (8)
// ============================================================================

pub fn builtin_sofa_couch() -> MeshAsset {
    single_part("sofa_couch", "office", "Plush modern lounge three-seat sofa with walnut feet", 0.52, |pb| {
        pb.add_box([-0.22, -0.44, 0.08], [0.22, 0.44, 0.26], [0.24, 0.36, 0.48, 1.0], 0.82, 0.0);
        pb.add_box([-0.22, -0.44, 0.26], [-0.12, 0.44, 0.52], [0.22, 0.33, 0.44, 1.0], 0.84, 0.0);
        pb.add_box([-0.22, -0.46, 0.08], [0.22, -0.38, 0.38], [0.20, 0.30, 0.40, 1.0], 0.84, 0.0);
        pb.add_box([-0.22, 0.38, 0.08], [0.22, 0.46, 0.38], [0.20, 0.30, 0.40, 1.0], 0.84, 0.0);
    })
}

pub fn builtin_bookshelf_tall() -> MeshAsset {
    single_part(
        "bookshelf_tall",
        "office",
        "Tall mahogany library bookcase stocked with colorful volumes",
        1.18,
        |pb| {
            pb.add_box([-0.14, -0.34, 0.0], [0.14, 0.34, 1.18], [0.36, 0.18, 0.11, 1.0], 0.42, 0.0);
            let cols = [
                [0.72, 0.18, 0.18, 1.0],
                [0.18, 0.42, 0.68, 1.0],
                [0.22, 0.54, 0.34, 1.0],
                [0.84, 0.66, 0.24, 1.0],
            ];
            for row in 0..4 {
                let z = 0.12 + row as f32 * 0.26;
                pb.add_box([0.02, -0.28, z], [0.145, 0.28, z + 0.18], cols[row % 4], 0.65, 0.0);
            }
        },
    )
}

pub fn builtin_conference_table() -> MeshAsset {
    single_part("conference_table", "office", "Glass-and-walnut executive briefing conference table", 0.46, |pb| {
        pb.add_box([-0.32, -0.48, 0.40], [0.32, 0.48, 0.46], [0.32, 0.20, 0.12, 1.0], 0.24, 0.0);
        pb.add_box([-0.18, -0.34, 0.46], [0.18, 0.34, 0.47], [0.46, 0.74, 0.84, 1.0], 0.08, 0.2);
        pb.add_frustum_z([0.0, -0.28], 0.0, 0.40, 0.08, 0.06, 8, [0.58, 0.62, 0.68, 1.0], 0.25, 0.0);
        pb.add_frustum_z([0.0, 0.28], 0.0, 0.40, 0.08, 0.06, 8, [0.58, 0.62, 0.68, 1.0], 0.25, 0.0);
    })
}

pub fn builtin_water_cooler() -> MeshAsset {
    single_part("water_cooler", "office", "Office breakroom water dispenser with translucent blue jug", 0.78, |pb| {
        pb.add_box([-0.14, -0.14, 0.0], [0.14, 0.14, 0.48], [0.88, 0.90, 0.92, 1.0], 0.38, 0.0);
        pb.add_frustum_z([0.0, 0.0], 0.48, 0.78, 0.12, 0.10, 12, [0.32, 0.72, 0.94, 1.0], 0.10, 0.3);
    })
}

pub fn builtin_elevator_panel() -> MeshAsset {
    single_part(
        "elevator_panel",
        "office",
        "Brushed steel elevator call column with illuminated floor display",
        0.82,
        |pb| {
            pb.add_box([-0.06, -0.10, 0.0], [0.06, 0.10, 0.82], [0.68, 0.71, 0.75, 1.0], 0.25, 0.0);
            pb.add_box([0.06, -0.06, 0.56], [0.075, 0.06, 0.74], [0.95, 0.30, 0.14, 1.0], 0.12, 2.2);
            pb.add_uv_sphere([0.065, 0.0, 0.44], 0.025, 6, 8, [0.22, 0.92, 0.52, 1.0], 0.12, 2.0);
        },
    )
}

pub fn builtin_arcade_cabinet() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("cabinet", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("marquee", Some(0), [0.16, 0.0, 0.96], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut c = PartBuilder::new(0);
    c.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 1.02], [0.16, 0.12, 0.28, 1.0], 0.38, 0.0);
    c.add_box([0.22, -0.18, 0.52], [0.235, 0.18, 0.84], [0.18, 0.86, 1.0, 1.0], 0.10, 2.2);
    c.add_box([0.22, -0.20, 0.40], [0.32, 0.20, 0.50], [0.24, 0.20, 0.36, 1.0], 0.42, 0.0);
    let mut m = PartBuilder::new(1);
    m.add_box([0.05, -0.20, -0.05], [0.08, 0.20, 0.05], [1.0, 0.26, 0.76, 1.0], 0.10, 2.8);
    MeshAsset::finish_with_meta(
        "arcade_cabinet",
        "office",
        "Retro synthwave arcade cabinet with glowing marquee",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![c.finish(), m.finish()],
        Some(bob_z_anim(1, 0.94, 0.015, 1.4)),
        1.04,
    )
}

pub fn builtin_grand_piano() -> MeshAsset {
    single_part("grand_piano", "office", "Glossy ebony concert grand piano with ivory keyboard", 0.68, |pb| {
        pb.add_box([-0.38, -0.34, 0.36], [0.38, 0.34, 0.52], [0.08, 0.08, 0.10, 1.0], 0.10, 0.0);
        pb.add_box([0.36, -0.30, 0.34], [0.46, 0.30, 0.40], [0.95, 0.94, 0.90, 1.0], 0.22, 0.0);
        for &(lx, ly) in &[(-0.30, -0.26), (-0.30, 0.26), (0.30, -0.26), (0.30, 0.26)] {
            pb.add_frustum_z([lx, ly], 0.0, 0.36, 0.03, 0.025, 8, [0.10, 0.10, 0.12, 1.0], 0.14, 0.0);
        }
    })
}

pub fn builtin_bed_frame() -> MeshAsset {
    single_part("bed_frame", "office", "Quarters timber bed frame with folded linens and pillow", 0.46, |pb| {
        pb.add_box([-0.42, -0.28, 0.08], [0.42, 0.28, 0.28], [0.44, 0.28, 0.16, 1.0], 0.55, 0.0);
        pb.add_box([-0.38, -0.26, 0.28], [0.38, 0.26, 0.36], [0.22, 0.40, 0.62, 1.0], 0.85, 0.0);
        pb.add_box([-0.36, -0.22, 0.36], [-0.20, 0.22, 0.44], [0.92, 0.93, 0.96, 1.0], 0.88, 0.0);
        pb.add_box([-0.44, -0.28, 0.0], [-0.40, 0.28, 0.46], [0.38, 0.24, 0.14, 1.0], 0.52, 0.0);
    })
}

// ============================================================================
// 47..54: FANTASY, DUNGEON & MEDIEVAL PROPS (8)
// ============================================================================

pub fn builtin_iron_chandelier() -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("ring", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
    let mut pb = PartBuilder::new(0);
    pb.add_torus_z([0.0, 0.0, 0.16], 0.34, 0.024, 16, 6, [0.18, 0.19, 0.22, 1.0], 0.50, 0.0);
    for i in 0..6 {
        let a = (i as f32 / 6.0) * TAU;
        let x = a.cos() * 0.34;
        let y = a.sin() * 0.34;
        pb.add_frustum_z([x, y], 0.18, 0.30, 0.022, 0.022, 6, [0.94, 0.90, 0.80, 1.0], 0.60, 0.0);
        pb.add_uv_sphere([x, y, 0.33], 0.032, 6, 8, [1.0, 0.72, 0.18, 1.0], 0.10, 3.2);
    }
    MeshAsset::finish_with_meta(
        "iron_chandelier",
        "fantasy",
        "Rotating wrought-iron cathedral candle chandelier",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Some(spin_z_anim(0, 8.0)),
        0.44,
    )
}

pub fn builtin_cauldron_brew() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("pot", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("bubbles", Some(0), [0.0, 0.0, 0.40], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut p = PartBuilder::new(0);
    p.add_uv_sphere([0.0, 0.0, 0.24], 0.24, 10, 14, [0.16, 0.17, 0.20, 1.0], 0.55, 0.0);
    p.add_torus_z([0.0, 0.0, 0.40], 0.20, 0.026, 14, 6, [0.20, 0.21, 0.24, 1.0], 0.48, 0.0);
    p.add_frustum_z([0.0, 0.0], 0.36, 0.39, 0.18, 0.18, 12, [0.26, 0.96, 0.44, 1.0], 0.10, 2.6);
    let mut b = PartBuilder::new(1);
    b.add_uv_sphere([0.06, 0.04, 0.05], 0.04, 6, 8, [0.36, 1.0, 0.56, 1.0], 0.10, 2.4);
    b.add_uv_sphere([-0.05, -0.04, 0.11], 0.028, 6, 8, [0.36, 1.0, 0.56, 1.0], 0.10, 2.4);
    MeshAsset::finish_with_meta(
        "cauldron_brew",
        "fantasy",
        "Bubbling emerald alchemist iron cauldron",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![p.finish(), b.finish()],
        Some(bob_z_anim(1, 0.39, 0.08, 1.6)),
        0.54,
    )
}

pub fn builtin_bookshelf_arcane() -> MeshAsset {
    single_part(
        "bookshelf_arcane",
        "fantasy",
        "Carved dark oak arcane library shelves with glowing runes",
        1.20,
        |pb| {
            pb.add_box([-0.16, -0.36, 0.0], [0.16, 0.36, 1.20], [0.24, 0.14, 0.10, 1.0], 0.55, 0.0);
            pb.add_box([0.16, -0.28, 0.24], [0.175, 0.28, 0.42], [0.56, 0.22, 0.92, 1.0], 0.25, 1.4);
            pb.add_box([0.16, -0.28, 0.58], [0.175, 0.28, 0.76], [0.22, 0.74, 0.95, 1.0], 0.25, 1.4);
            pb.add_box([0.16, -0.28, 0.90], [0.175, 0.28, 1.06], [0.92, 0.70, 0.22, 1.0], 0.25, 1.2);
        },
    )
}

pub fn builtin_weapon_rack() -> MeshAsset {
    single_part("weapon_rack", "fantasy", "Timber armory rack holding three forged steel broadswords", 0.88, |pb| {
        pb.add_box([-0.10, -0.34, 0.0], [0.10, 0.34, 0.12], [0.42, 0.26, 0.14, 1.0], 0.65, 0.0);
        pb.add_box([-0.04, -0.32, 0.12], [0.04, -0.26, 0.82], [0.42, 0.26, 0.14, 1.0], 0.65, 0.0);
        pb.add_box([-0.04, 0.26, 0.12], [0.04, 0.32, 0.82], [0.42, 0.26, 0.14, 1.0], 0.65, 0.0);
        pb.add_box([-0.05, -0.32, 0.64], [0.05, 0.32, 0.70], [0.42, 0.26, 0.14, 1.0], 0.65, 0.0);
        for y in [-0.16f32, 0.0, 0.16] {
            pb.add_box([0.04, y - 0.02, 0.16], [0.07, y + 0.02, 0.86], [0.80, 0.84, 0.90, 1.0], 0.18, 0.0);
            pb.add_box([0.03, y - 0.07, 0.72], [0.08, y + 0.07, 0.76], [0.90, 0.74, 0.22, 1.0], 0.20, 0.2);
        }
    })
}

pub fn builtin_throne_chair() -> MeshAsset {
    single_part("throne_chair", "fantasy", "High-backed gilded obsidian & crimson velvet royal throne", 1.12, |pb| {
        pb.add_box([-0.24, -0.28, 0.0], [0.24, 0.28, 0.34], [0.18, 0.18, 0.22, 1.0], 0.36, 0.0);
        pb.add_box([-0.20, -0.22, 0.34], [0.22, 0.22, 0.40], [0.62, 0.10, 0.16, 1.0], 0.80, 0.0);
        pb.add_box([-0.24, -0.28, 0.34], [-0.16, 0.28, 1.12], [0.16, 0.16, 0.20, 1.0], 0.34, 0.0);
        pb.add_box([-0.16, -0.20, 0.44], [-0.14, 0.20, 1.02], [0.64, 0.10, 0.16, 1.0], 0.82, 0.0);
        pb.add_box([-0.25, -0.30, 1.06], [-0.15, 0.30, 1.14], [0.94, 0.76, 0.24, 1.0], 0.18, 0.3);
    })
}

pub fn builtin_gargoyle_perch() -> MeshAsset {
    single_part("gargoyle_perch", "fantasy", "Winged dark granite sentinel gargoyle on carved plinth", 0.96, |pb| {
        pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 0.38], [0.34, 0.35, 0.38, 1.0], 0.76, 0.0);
        pb.add_uv_sphere([0.0, 0.0, 0.60], 0.18, 8, 10, [0.28, 0.29, 0.32, 1.0], 0.78, 0.0);
        pb.add_uv_sphere([0.06, 0.0, 0.82], 0.10, 6, 8, [0.30, 0.31, 0.34, 1.0], 0.74, 0.0);
        pb.add_box([-0.14, -0.36, 0.56], [-0.04, -0.10, 0.92], [0.26, 0.27, 0.30, 1.0], 0.78, 0.0);
        pb.add_box([-0.14, 0.10, 0.56], [-0.04, 0.36, 0.92], [0.26, 0.27, 0.30, 1.0], 0.78, 0.0);
    })
}

pub fn builtin_portal_mirror() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("frame", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("vortex", Some(0), [0.04, 0.0, 0.64], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut f = PartBuilder::new(0);
    f.add_box([-0.06, -0.34, 0.0], [0.06, 0.34, 0.12], [0.84, 0.68, 0.24, 1.0], 0.24, 0.0);
    f.add_box([-0.05, -0.32, 0.12], [0.05, -0.24, 1.18], [0.84, 0.68, 0.24, 1.0], 0.24, 0.0);
    f.add_box([-0.05, 0.24, 0.12], [0.05, 0.32, 1.18], [0.84, 0.68, 0.24, 1.0], 0.24, 0.0);
    f.add_box([-0.06, -0.34, 1.14], [0.06, 0.34, 1.24], [0.84, 0.68, 0.24, 1.0], 0.24, 0.0);
    let mut v = PartBuilder::new(1);
    v.add_box([-0.01, -0.22, -0.46], [0.01, 0.22, 0.46], [0.38, 0.84, 1.0, 1.0], 0.05, 2.2);
    MeshAsset::finish_with_meta(
        "portal_mirror",
        "fantasy",
        "Gilded full-length non-Euclidean portal mirror frame",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![f.finish(), v.finish()],
        Some(bob_z_anim(1, 0.63, 0.02, 2.0)),
        1.24,
    )
}

pub fn builtin_anvil_forge() -> MeshAsset {
    single_part("anvil_forge", "fantasy", "Heavy forged iron blacksmith anvil on oak stump", 0.56, |pb| {
        pb.add_frustum_z([0.0, 0.0], 0.0, 0.32, 0.19, 0.18, 10, [0.44, 0.28, 0.16, 1.0], 0.78, 0.0);
        pb.add_box([-0.14, -0.10, 0.32], [0.14, 0.10, 0.44], [0.22, 0.24, 0.28, 1.0], 0.48, 0.0);
        pb.add_box([-0.26, -0.12, 0.44], [0.28, 0.12, 0.56], [0.28, 0.30, 0.34, 1.0], 0.38, 0.0);
    })
}

// ============================================================================
// 55..60: NATURE, FOLIAGE & OUTDOOR PROPS (6)
// ============================================================================

pub fn builtin_oak_tree() -> MeshAsset {
    single_part("oak_tree", "nature", "Broad-canopy deciduous courtyard oak tree", 1.56, |pb| {
        pb.add_frustum_z([0.0, 0.0], 0.0, 0.72, 0.12, 0.08, 10, [0.40, 0.26, 0.14, 1.0], 0.88, 0.0);
        pb.add_uv_sphere([0.0, 0.0, 1.10], 0.44, 8, 12, [0.18, 0.48, 0.18, 1.0], 0.84, 0.0);
        pb.add_uv_sphere([0.24, 0.14, 0.98], 0.28, 6, 10, [0.22, 0.54, 0.20, 1.0], 0.84, 0.0);
        pb.add_uv_sphere([-0.22, -0.12, 1.02], 0.26, 6, 10, [0.16, 0.44, 0.16, 1.0], 0.84, 0.0);
    })
}

pub fn builtin_palm_tree() -> MeshAsset {
    single_part("palm_tree", "nature", "Slender tropical oasis courtyard palm tree with frond crown", 1.54, |pb| {
        pb.add_frustum_z([0.0, 0.0], 0.0, 1.24, 0.09, 0.055, 8, [0.54, 0.40, 0.24, 1.0], 0.86, 0.0);
        for i in 0..6 {
            let a = (i as f32 / 6.0) * TAU;
            pb.add_box(
                [a.cos() * 0.22 - 0.18, a.sin() * 0.22 - 0.08, 1.22],
                [a.cos() * 0.22 + 0.18, a.sin() * 0.22 + 0.08, 1.32],
                [0.20, 0.56, 0.22, 1.0],
                0.78,
                0.0,
            );
        }
    })
}

pub fn builtin_crystal_tree() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("trunk", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("crown", Some(0), [0.0, 0.0, 0.92], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut t = PartBuilder::new(0);
    t.add_frustum_z([0.0, 0.0], 0.0, 0.86, 0.11, 0.06, 6, [0.24, 0.26, 0.34, 1.0], 0.35, 0.0);
    let mut c = PartBuilder::new(1);
    c.add_frustum_z([0.0, 0.0], 0.0, 0.42, 0.24, 0.01, 6, [0.28, 0.86, 1.0, 1.0], 0.08, 2.2);
    c.add_torus_z([0.0, 0.0, 0.04], 0.28, 0.018, 12, 5, [0.76, 0.34, 1.0, 1.0], 0.10, 2.4);
    MeshAsset::finish_with_meta(
        "crystal_tree",
        "nature",
        "Animated glowing bioluminescent crystalline sanctuary tree",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![t.finish(), c.finish()],
        Some(spin_z_anim(1, 5.0)),
        1.36,
    )
}

pub fn builtin_mushroom_cluster() -> MeshAsset {
    single_part("mushroom_cluster", "nature", "Glowing cavern bioluminescent azure mushroom cluster", 0.46, |pb| {
        for &(x, y, h, r) in &[
            (0.0f32, 0.0f32, 0.42f32, 0.16f32),
            (0.14, 0.09, 0.28, 0.11),
            (-0.12, 0.10, 0.24, 0.09),
        ] {
            pb.add_frustum_z([x, y], 0.0, h * 0.72, r * 0.26, r * 0.20, 8, [0.84, 0.82, 0.76, 1.0], 0.75, 0.0);
            pb.add_frustum_z([x, y], h * 0.68, h, r, 0.02, 10, [0.22, 0.82, 1.0, 1.0], 0.18, 2.2);
        }
    })
}

pub fn builtin_campfire_pit() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("stones", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("flames", Some(0), [0.0, 0.0, 0.12], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut s = PartBuilder::new(0);
    for i in 0..8 {
        let a = (i as f32 / 8.0) * TAU;
        s.add_uv_sphere([a.cos() * 0.24, a.sin() * 0.24, 0.06], 0.075, 5, 6, [0.42, 0.43, 0.45, 1.0], 0.88, 0.0);
    }
    s.add_cylinder_x(-0.18, 0.18, 0.0, 0.06, 0.035, 6, [0.34, 0.20, 0.12, 1.0], 0.85, 0.0);
    let mut fl = PartBuilder::new(1);
    fl.add_frustum_z([0.0, 0.0], 0.0, 0.30, 0.12, 0.01, 8, [1.0, 0.50, 0.08, 1.0], 0.10, 3.4);
    fl.add_frustum_z([0.04, -0.03], 0.0, 0.22, 0.08, 0.01, 6, [1.0, 0.82, 0.20, 1.0], 0.10, 3.6);
    MeshAsset::finish_with_meta(
        "campfire_pit",
        "nature",
        "Animated stone-ringed outdoor campfire with flickering embers",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![s.finish(), fl.finish()],
        Some(spin_z_anim(1, 1.4)),
        0.44,
    )
}

pub fn builtin_lily_pad_rock() -> MeshAsset {
    single_part("lily_pad_rock", "nature", "Mossy zen garden stone surrounded by floating lotus pads", 0.36, |pb| {
        pb.add_uv_sphere([0.0, 0.0, 0.16], 0.18, 6, 8, [0.46, 0.48, 0.50, 1.0], 0.82, 0.0);
        pb.add_frustum_z([0.24, 0.12], 0.0, 0.02, 0.12, 0.12, 10, [0.18, 0.54, 0.22, 1.0], 0.55, 0.0);
        pb.add_frustum_z([-0.22, -0.14], 0.0, 0.02, 0.10, 0.10, 10, [0.20, 0.58, 0.24, 1.0], 0.55, 0.0);
        pb.add_uv_sphere([0.24, 0.12, 0.045], 0.04, 6, 8, [0.98, 0.62, 0.78, 1.0], 0.35, 0.4);
    })
}

/// All 60 extended Starter Content 3D `.glb` models appended to the base 40 models (100 total!).
pub fn extended_mesh_catalog() -> Vec<MeshAsset> {
    vec![
        // 12 Articulated NPC Characters
        builtin_npc_scientist(),
        builtin_npc_guard(),
        builtin_npc_merchant(),
        builtin_npc_engineer(),
        builtin_npc_medic(),
        builtin_npc_archivist(),
        builtin_npc_knight(),
        builtin_npc_android_guide(),
        builtin_npc_hazmat_scout(),
        builtin_npc_wanderer(),
        builtin_npc_cyber_hacker(),
        builtin_npc_companion_drone(),
        // 10 Sci-Fi & Cyberpunk Props
        builtin_plasma_conduit(),
        builtin_teleporter_pad(),
        builtin_server_tower(),
        builtin_radar_dish(),
        builtin_airlock_console(),
        builtin_vending_machine(),
        builtin_neon_billboard(),
        builtin_hover_bike(),
        builtin_data_core(),
        builtin_stasis_tube(),
        // 8 Architectural & Urban Props
        builtin_gothic_pillar(),
        builtin_iron_railing(),
        builtin_stone_stair_block(),
        builtin_park_bench(),
        builtin_clock_tower_dial(),
        builtin_gazebo_pavilion(),
        builtin_stone_statue(),
        builtin_bridge_span(),
        // 8 Industrial & Machinery Props
        builtin_shipping_container(),
        builtin_generator_unit(),
        builtin_conveyor_roller(),
        builtin_welding_tank(),
        builtin_toolbox_chest(),
        builtin_warning_beacon(),
        builtin_crane_hoist(),
        builtin_fuel_silo(),
        // 8 Interior, Office & Leisure Props
        builtin_sofa_couch(),
        builtin_bookshelf_tall(),
        builtin_conference_table(),
        builtin_water_cooler(),
        builtin_elevator_panel(),
        builtin_arcade_cabinet(),
        builtin_grand_piano(),
        builtin_bed_frame(),
        // 8 Fantasy, Dungeon & Medieval Props
        builtin_iron_chandelier(),
        builtin_cauldron_brew(),
        builtin_bookshelf_arcane(),
        builtin_weapon_rack(),
        builtin_throne_chair(),
        builtin_gargoyle_perch(),
        builtin_portal_mirror(),
        builtin_anvil_forge(),
        // 6 Nature, Foliage & Outdoor Props
        builtin_oak_tree(),
        builtin_palm_tree(),
        builtin_crystal_tree(),
        builtin_mushroom_cluster(),
        builtin_campfire_pit(),
        builtin_lily_pad_rock(),
    ]
}
