//! 100 Mega-Pack Multi-Genre 3D `.glb` Models for Manifold Engine (bringing total Starter Content to 200 `.glb` models!).
//!
//! Includes:
//! - 12 Articulated Animated NPCs & Creatures (`npcs` — 24 total NPC/creature rigs!)
//! - 16 Vehicles, Craft & Mechs (`vehicles`)
//! - 16 Weapons, Gear & Pickups (`weapons`)
//! - 16 Architectural & Urban Structures (`architectural`)
//! - 16 Interior, Tavern, Lab & Medical Props (`office`)
//! - 12 Industrial, Mining & Energy Machinery (`industrial`)
//! - 12 Nature, Biome & Marine Flora (`nature`)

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

#[allow(
    clippy::too_many_arguments,
    reason = "positional catalog helper, called like single_part with the spin parts added"
)]
fn animated_spin(
    id: &str,
    category: &str,
    desc: &str,
    height: f32,
    pivot: [f32; 3],
    dur: f32,
    base_fn: impl FnOnce(&mut PartBuilder),
    spin_fn: impl FnOnce(&mut PartBuilder),
) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("base", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("rotor", Some(0), pivot, QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut base = PartBuilder::new(0);
    base_fn(&mut base);
    let mut spin = PartBuilder::new(1);
    spin_fn(&mut spin);
    MeshAsset::finish_with_meta(
        id,
        category,
        desc,
        CoordSpace::ManifoldZUp,
        nodes,
        vec![base.finish(), spin.finish()],
        Some(spin_z_anim(1, dur)),
        height,
    )
}

#[allow(clippy::too_many_arguments)]
fn humanoid_npc(
    id: &str,
    desc: &str,
    height: f32,
    legs: [f32; 4],
    torso: [f32; 4],
    accent: [f32; 4],
    head_c: [f32; 4],
    visor: [f32; 4],
    visor_emit: f32,
    extra_body: impl FnOnce(&mut PartBuilder),
    extra_head: impl FnOnce(&mut PartBuilder),
) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("body", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("head", Some(0), [0.0, 0.0, 0.74], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut body = PartBuilder::new(0);
    body.add_box([-0.06, -0.11, 0.0], [0.08, -0.03, 0.08], [0.14, 0.14, 0.16, 1.0], 0.55, 0.0);
    body.add_box([-0.06, 0.03, 0.0], [0.08, 0.11, 0.08], [0.14, 0.14, 0.16, 1.0], 0.55, 0.0);
    body.add_frustum_z([0.0, -0.07], 0.08, 0.44, 0.045, 0.056, 8, legs, 0.55, 0.0);
    body.add_frustum_z([0.0, 0.07], 0.08, 0.44, 0.045, 0.056, 8, legs, 0.55, 0.0);
    body.add_box([-0.085, -0.14, 0.43], [0.085, 0.14, 0.74], torso, 0.48, 0.0);
    body.add_box([0.07, -0.11, 0.54], [0.095, 0.11, 0.68], accent, 0.30, 0.28);
    body.add_uv_sphere([0.0, -0.17, 0.70], 0.052, 6, 8, accent, 0.38, 0.0);
    body.add_uv_sphere([0.0, 0.17, 0.70], 0.052, 6, 8, accent, 0.38, 0.0);
    body.add_frustum_z([0.0, -0.18], 0.40, 0.69, 0.036, 0.044, 8, torso, 0.50, 0.0);
    body.add_frustum_z([0.0, 0.18], 0.40, 0.69, 0.036, 0.044, 8, torso, 0.50, 0.0);
    extra_body(&mut body);

    let mut head = PartBuilder::new(1);
    head.add_uv_sphere([0.0, 0.0, 0.09], 0.088, 8, 12, head_c, 0.38, 0.0);
    head.add_box([0.06, -0.055, 0.08], [0.095, 0.055, 0.125], visor, 0.14, visor_emit);
    extra_head(&mut head);

    MeshAsset::finish_with_meta(
        id,
        "npcs",
        desc,
        CoordSpace::ManifoldZUp,
        nodes,
        vec![body.finish(), head.finish()],
        Some(head_look_anim(1, 3.6, 0.40)),
        height,
    )
}

// =========================================================================
// 1..12: ARTICULATED ANIMATED NPCS & CREATURES (12)
// =========================================================================

fn npcs_mega() -> Vec<MeshAsset> {
    vec![
        humanoid_npc(
            "npc_pilot",
            "Articulated starfighter pilot NPC in orange flight suit & gold helmet visor",
            0.90,
            [0.82, 0.38, 0.10, 1.0],
            [0.88, 0.44, 0.12, 1.0],
            [0.24, 0.26, 0.30, 1.0],
            [0.92, 0.94, 0.96, 1.0],
            [0.95, 0.76, 0.22, 1.0],
            0.9,
            |b| {
                b.add_box([-0.14, -0.09, 0.48], [-0.08, 0.09, 0.70], [0.30, 0.34, 0.40, 1.0], 0.4, 0.0);
            },
            |h| {
                h.add_torus_z([0.0, 0.0, 0.02], 0.09, 0.018, 10, 5, [0.32, 0.35, 0.40, 1.0], 0.3, 0.0);
            },
        ),
        humanoid_npc(
            "npc_blacksmith",
            "Articulated master blacksmith NPC with heavy leather apron & forged hammer",
            0.92,
            [0.24, 0.19, 0.15, 1.0],
            [0.36, 0.22, 0.14, 1.0],
            [0.88, 0.44, 0.12, 1.0],
            [0.84, 0.68, 0.56, 1.0],
            [0.22, 0.18, 0.14, 1.0],
            0.0,
            |b| {
                b.add_box([0.08, -0.10, 0.22], [0.11, 0.10, 0.66], [0.28, 0.16, 0.10, 1.0], 0.75, 0.0);
                b.add_box([0.08, 0.16, 0.32], [0.12, 0.20, 0.58], [0.46, 0.30, 0.16, 1.0], 0.7, 0.0);
                b.add_box([0.04, 0.14, 0.54], [0.16, 0.22, 0.62], [0.56, 0.59, 0.64, 1.0], 0.28, 0.0);
            },
            |h| {
                h.add_box([-0.04, -0.06, -0.02], [0.09, 0.06, 0.07], [0.26, 0.18, 0.12, 1.0], 0.85, 0.0);
            },
        ),
        humanoid_npc(
            "npc_alchemist",
            "Articulated arcane alchemist NPC with emerald cloak & glowing potion vials",
            0.89,
            [0.14, 0.28, 0.24, 1.0],
            [0.16, 0.36, 0.28, 1.0],
            [0.24, 0.94, 0.66, 1.0],
            [0.88, 0.78, 0.68, 1.0],
            [0.22, 0.96, 0.74, 1.0],
            1.8,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.10, 0.48, 0.16, 0.12, 10, [0.14, 0.32, 0.24, 1.0], 0.78, 0.0);
                b.add_uv_sphere([0.11, -0.12, 0.44], 0.04, 6, 8, [0.20, 0.98, 0.62, 1.0], 0.1, 2.4);
                b.add_uv_sphere([0.11, 0.12, 0.44], 0.04, 6, 8, [0.76, 0.32, 1.0, 1.0], 0.1, 2.4);
            },
            |h| {
                h.add_frustum_z([0.0, 0.0], 0.15, 0.34, 0.12, 0.01, 10, [0.14, 0.34, 0.26, 1.0], 0.75, 0.0);
            },
        ),
        humanoid_npc(
            "npc_chef",
            "Articulated culinary chef NPC in crisp white coat, red neckerchief & toque hat",
            0.88,
            [0.16, 0.18, 0.22, 1.0],
            [0.94, 0.94, 0.92, 1.0],
            [0.84, 0.18, 0.20, 1.0],
            [0.88, 0.74, 0.62, 1.0],
            [0.18, 0.20, 0.24, 1.0],
            0.0,
            |b| {
                b.add_box([0.08, -0.10, 0.18], [0.10, 0.10, 0.50], [0.96, 0.96, 0.95, 1.0], 0.8, 0.0);
            },
            |h| {
                h.add_frustum_z([0.0, 0.0], 0.16, 0.30, 0.085, 0.10, 10, [0.96, 0.96, 0.96, 1.0], 0.85, 0.0);
                h.add_uv_sphere([0.0, 0.0, 0.30], 0.095, 6, 10, [0.96, 0.96, 0.96, 1.0], 0.85, 0.0);
            },
        ),
        humanoid_npc(
            "npc_officer",
            "Articulated fleet command officer NPC in navy dress uniform & peaked cap",
            0.91,
            [0.10, 0.16, 0.28, 1.0],
            [0.12, 0.20, 0.36, 1.0],
            [0.94, 0.78, 0.24, 1.0],
            [0.86, 0.72, 0.60, 1.0],
            [0.16, 0.22, 0.30, 1.0],
            0.0,
            |b| {
                b.add_box([-0.03, -0.20, 0.73], [0.05, -0.12, 0.76], [0.94, 0.78, 0.24, 1.0], 0.25, 0.0);
                b.add_box([-0.03, 0.12, 0.73], [0.05, 0.20, 0.76], [0.94, 0.78, 0.24, 1.0], 0.25, 0.0);
            },
            |h| {
                h.add_frustum_z([0.0, 0.0], 0.16, 0.23, 0.09, 0.11, 10, [0.12, 0.20, 0.36, 1.0], 0.55, 0.0);
                h.add_box([0.05, -0.07, 0.15], [0.13, 0.07, 0.17], [0.08, 0.09, 0.12, 1.0], 0.25, 0.0);
            },
        ),
        humanoid_npc(
            "npc_monk",
            "Articulated Zen sanctuary monk NPC in saffron-amber robe & wooden prayer beads",
            0.89,
            [0.74, 0.34, 0.10, 1.0],
            [0.88, 0.46, 0.14, 1.0],
            [0.96, 0.78, 0.26, 1.0],
            [0.88, 0.74, 0.60, 1.0],
            [0.24, 0.20, 0.18, 1.0],
            0.0,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.06, 0.46, 0.16, 0.13, 10, [0.80, 0.38, 0.12, 1.0], 0.85, 0.0);
                b.add_torus_z([0.02, 0.0, 0.72], 0.095, 0.016, 12, 5, [0.46, 0.26, 0.12, 1.0], 0.5, 0.0);
            },
            |h| {
                h.add_frustum_z([0.0, 0.0], 0.16, 0.25, 0.18, 0.02, 12, [0.76, 0.62, 0.36, 1.0], 0.82, 0.0);
            },
        ),
        humanoid_npc(
            "npc_diver",
            "Articulated deep-sea atmospheric diver NPC with brass dome helmet & oxygen tanks",
            0.92,
            [0.18, 0.28, 0.36, 1.0],
            [0.24, 0.36, 0.46, 1.0],
            [0.86, 0.66, 0.24, 1.0],
            [0.84, 0.62, 0.24, 1.0],
            [0.22, 0.90, 1.0, 1.0],
            1.6,
            |b| {
                b.add_frustum_z([-0.14, -0.05], 0.42, 0.72, 0.045, 0.045, 8, [0.92, 0.76, 0.18, 1.0], 0.30, 0.0);
                b.add_frustum_z([-0.14, 0.05], 0.42, 0.72, 0.045, 0.045, 8, [0.92, 0.76, 0.18, 1.0], 0.30, 0.0);
            },
            |h| {
                h.add_torus_z([0.0, 0.0, 0.02], 0.10, 0.022, 10, 5, [0.76, 0.56, 0.20, 1.0], 0.28, 0.0);
            },
        ),
        humanoid_npc(
            "npc_astronaut",
            "Articulated orbital EVA astronaut NPC in white pressurized suit & gold reflective visor",
            0.93,
            [0.92, 0.94, 0.96, 1.0],
            [0.94, 0.95, 0.97, 1.0],
            [0.14, 0.48, 0.92, 1.0],
            [0.94, 0.95, 0.98, 1.0],
            [0.98, 0.76, 0.18, 1.0],
            1.4,
            |b| {
                b.add_box([-0.18, -0.12, 0.44], [-0.08, 0.12, 0.78], [0.86, 0.88, 0.92, 1.0], 0.32, 0.0);
                b.add_box([-0.16, 0.08, 0.78], [-0.14, 0.10, 0.94], [0.55, 0.58, 0.64, 1.0], 0.30, 0.0);
            },
            |h| {
                h.add_uv_sphere([0.0, 0.0, 0.10], 0.105, 8, 12, [0.94, 0.96, 0.98, 1.0], 0.24, 0.0);
            },
        ),
        humanoid_npc(
            "npc_rogue",
            "Articulated hooded stealth rogue NPC in obsidian cloak with twin cyan daggers",
            0.88,
            [0.12, 0.12, 0.16, 1.0],
            [0.16, 0.14, 0.20, 1.0],
            [0.64, 0.24, 0.96, 1.0],
            [0.14, 0.12, 0.18, 1.0],
            [0.68, 0.32, 1.0, 1.0],
            2.2,
            |b| {
                b.add_box([-0.13, -0.12, 0.20], [-0.08, 0.12, 0.72], [0.12, 0.10, 0.16, 1.0], 0.82, 0.0);
            },
            |h| {
                h.add_frustum_z([-0.02, 0.0], 0.10, 0.22, 0.11, 0.06, 8, [0.14, 0.12, 0.18, 1.0], 0.80, 0.0);
            },
        ),
        humanoid_npc(
            "npc_bartender",
            "Articulated tavern barkeep NPC in burgundy waistcoat, crisp shirt & brass apron clasp",
            0.90,
            [0.18, 0.16, 0.16, 1.0],
            [0.54, 0.12, 0.16, 1.0],
            [0.92, 0.88, 0.80, 1.0],
            [0.88, 0.74, 0.62, 1.0],
            [0.24, 0.20, 0.18, 1.0],
            0.0,
            |b| {
                b.add_box([0.08, -0.10, 0.18], [0.10, 0.10, 0.46], [0.22, 0.18, 0.16, 1.0], 0.8, 0.0);
            },
            |h| {
                h.add_box([-0.06, -0.08, 0.15], [0.06, 0.08, 0.20], [0.26, 0.18, 0.12, 1.0], 0.85, 0.0);
            },
        ),
        // Creature 11: Animated Runic Stone Golem
        {
            let nodes = vec![
                MeshNode::from_trs("torso", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
                MeshNode::from_trs("core", Some(0), [0.0, 0.0, 0.62], QUAT_IDENTITY, [1.0; 3]),
            ];
            let mut body = PartBuilder::new(0);
            body.add_box([-0.14, -0.22, 0.0], [0.14, -0.05, 0.42], [0.34, 0.36, 0.40, 1.0], 0.86, 0.0);
            body.add_box([-0.14, 0.05, 0.0], [0.14, 0.22, 0.42], [0.34, 0.36, 0.40, 1.0], 0.86, 0.0);
            body.add_box([-0.18, -0.26, 0.40], [0.18, 0.26, 0.84], [0.40, 0.42, 0.46, 1.0], 0.84, 0.0);
            body.add_box([-0.12, -0.40, 0.36], [0.12, -0.26, 0.82], [0.36, 0.38, 0.42, 1.0], 0.84, 0.0);
            body.add_box([-0.12, 0.26, 0.36], [0.12, 0.40, 0.82], [0.36, 0.38, 0.42, 1.0], 0.84, 0.0);
            body.add_box([-0.11, -0.11, 0.84], [0.11, 0.11, 1.02], [0.38, 0.40, 0.44, 1.0], 0.82, 0.0);
            body.add_box([0.10, -0.07, 0.90], [0.13, 0.07, 0.96], [0.22, 0.88, 1.0, 1.0], 0.10, 3.0);
            let mut core = PartBuilder::new(1);
            core.add_frustum_z([0.19, 0.0], 0.0, 0.13, 0.09, 0.005, 4, [0.24, 0.92, 1.0, 1.0], 0.08, 3.2);
            core.add_frustum_z([0.19, 0.0], -0.13, 0.0, 0.005, 0.09, 4, [0.24, 0.92, 1.0, 1.0], 0.08, 3.2);
            MeshAsset::finish_with_meta(
                "creature_golem",
                "npcs",
                "Animated runic stone guardian golem with rotating arcane core crystal",
                CoordSpace::ManifoldZUp,
                nodes,
                vec![body.finish(), core.finish()],
                Some(spin_z_anim(1, 3.2)),
                1.18,
            )
        },
        // Creature 12: Articulated Cyber-Hound Companion
        {
            let nodes = vec![
                MeshNode::from_trs("body", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
                MeshNode::from_trs("head", Some(0), [0.22, 0.0, 0.38], QUAT_IDENTITY, [1.0; 3]),
            ];
            let mut body = PartBuilder::new(0);
            body.add_box([-0.22, -0.10, 0.24], [0.22, 0.10, 0.40], [0.24, 0.28, 0.34, 1.0], 0.36, 0.0);
            for &(lx, ly) in &[(-0.16, -0.09), (-0.16, 0.09), (0.16, -0.09), (0.16, 0.09)] {
                body.add_frustum_z([lx, ly], 0.0, 0.26, 0.032, 0.038, 6, [0.18, 0.20, 0.24, 1.0], 0.42, 0.0);
            }
            body.add_box([-0.30, -0.02, 0.36], [-0.20, 0.02, 0.48], [0.95, 0.60, 0.14, 1.0], 0.30, 0.8);
            let mut head = PartBuilder::new(1);
            head.add_box([-0.04, -0.07, -0.05], [0.14, 0.07, 0.07], [0.28, 0.32, 0.38, 1.0], 0.32, 0.0);
            head.add_box([0.10, -0.05, 0.0], [0.16, 0.05, 0.045], [0.18, 0.94, 1.0, 1.0], 0.10, 2.8);
            MeshAsset::finish_with_meta(
                "creature_hound",
                "npcs",
                "Articulated robotic cyber-hound patrol companion with cyan optical visor",
                CoordSpace::ManifoldZUp,
                nodes,
                vec![body.finish(), head.finish()],
                Some(head_look_anim(1, 2.8, 0.45)),
                0.56,
            )
        },
    ]
}

// =========================================================================
// 13..28: VEHICLES, CRAFT & MECHS (16)
// =========================================================================

fn vehicles_mega() -> Vec<MeshAsset> {
    vec![
        animated_spin(
            "mech_walker",
            "vehicles",
            "Bipedal heavy armored mech walker with swiveling twin-cannon turret cockpit",
            1.42,
            [0.0, 0.0, 0.72],
            5.0,
            |b| {
                for &sy in &[-0.22f32, 0.22] {
                    b.add_box([-0.16, sy - 0.10, 0.0], [0.20, sy + 0.10, 0.12], [0.24, 0.26, 0.30, 1.0], 0.48, 0.0);
                    b.add_frustum_z([0.0, sy], 0.12, 0.68, 0.07, 0.085, 8, [0.36, 0.40, 0.46, 1.0], 0.36, 0.0);
                }
                b.add_box([-0.18, -0.26, 0.64], [0.18, 0.26, 0.74], [0.28, 0.32, 0.38, 1.0], 0.40, 0.0);
            },
            |s| {
                s.add_box([-0.24, -0.24, 0.0], [0.26, 0.24, 0.44], [0.34, 0.44, 0.56, 1.0], 0.32, 0.0);
                s.add_box([0.22, -0.14, 0.18], [0.29, 0.14, 0.34], [0.16, 0.88, 1.0, 1.0], 0.08, 2.2);
                s.add_cylinder_x(0.18, 0.56, -0.26, 0.22, 0.045, 8, [0.20, 0.22, 0.26, 1.0], 0.30, 0.0);
                s.add_cylinder_x(0.18, 0.56, 0.26, 0.22, 0.045, 8, [0.20, 0.22, 0.26, 1.0], 0.30, 0.0);
            },
        ),
        single_part(
            "cargo_truck",
            "vehicles",
            "Heavy 6-wheel utility cargo transport truck with cab & container bed",
            1.08,
            |pb| {
                pb.add_box([-0.55, -0.28, 0.18], [0.55, 0.28, 0.32], [0.20, 0.22, 0.25, 1.0], 0.55, 0.0);
                pb.add_box([0.18, -0.26, 0.32], [0.54, 0.26, 0.74], [0.84, 0.48, 0.14, 1.0], 0.32, 0.0);
                pb.add_box([0.46, -0.22, 0.48], [0.56, 0.22, 0.68], [0.22, 0.40, 0.54, 1.0], 0.10, 0.0);
                pb.add_box([-0.54, -0.27, 0.32], [0.14, 0.27, 0.86], [0.76, 0.78, 0.80, 1.0], 0.44, 0.0);
                for &wx in &[-0.38f32, -0.12, 0.36] {
                    for &wy in &[-0.29f32, 0.29] {
                        pb.add_uv_sphere([wx, wy, 0.14], 0.13, 6, 8, [0.12, 0.12, 0.14, 1.0], 0.85, 0.0);
                    }
                }
            },
        ),
        single_part(
            "cyber_car",
            "vehicles",
            "Sleek low-slung cyberpunk sports coupe with neon taillight strip",
            0.66,
            |pb| {
                pb.add_box([-0.52, -0.26, 0.12], [0.52, 0.26, 0.34], [0.16, 0.18, 0.26, 1.0], 0.18, 0.0);
                pb.add_box([-0.24, -0.22, 0.34], [0.20, 0.22, 0.52], [0.12, 0.20, 0.32, 1.0], 0.08, 0.0);
                pb.add_box([0.50, -0.22, 0.22], [0.54, 0.22, 0.27], [0.24, 0.92, 1.0, 1.0], 0.10, 2.8);
                pb.add_box([-0.54, -0.22, 0.24], [-0.50, 0.22, 0.29], [1.0, 0.18, 0.48, 1.0], 0.10, 2.8);
                for &wx in &[-0.32f32, 0.32] {
                    for &wy in &[-0.27f32, 0.27] {
                        pb.add_uv_sphere([wx, wy, 0.12], 0.11, 6, 8, [0.10, 0.10, 0.12, 1.0], 0.78, 0.0);
                    }
                }
            },
        ),
        {
            let nodes = vec![MeshNode::from_trs("hull", None, [0.0, 0.0, 0.14], QUAT_IDENTITY, [1.0; 3])];
            let mut pb = PartBuilder::new(0);
            pb.add_box([-0.50, -0.26, 0.08], [0.46, 0.26, 0.44], [0.88, 0.90, 0.94, 1.0], 0.24, 0.0);
            pb.add_frustum_z([0.46, 0.0], 0.12, 0.38, 0.22, 0.08, 8, [0.18, 0.24, 0.36, 1.0], 0.12, 0.0);
            pb.add_box([-0.34, -0.58, 0.16], [0.06, 0.58, 0.22], [0.22, 0.46, 0.82, 1.0], 0.28, 0.0);
            pb.add_uv_sphere([-0.52, -0.14, 0.22], 0.09, 6, 8, [0.22, 0.92, 1.0, 1.0], 0.08, 3.2);
            pb.add_uv_sphere([-0.52, 0.14, 0.22], 0.09, 6, 8, [0.22, 0.92, 1.0, 1.0], 0.08, 3.2);
            MeshAsset::finish_with_meta(
                "shuttle_craft",
                "vehicles",
                "Hovering orbital personnel shuttle craft with twin cyan ion thrusters",
                CoordSpace::ManifoldZUp,
                nodes,
                vec![pb.finish()],
                Some(bob_z_anim(0, 0.14, 0.09, 3.0)),
                0.88,
            )
        },
        single_part(
            "mine_cart",
            "vehicles",
            "Riveted iron ore mine cart filled with glowing amber mineral chunks",
            0.58,
            |pb| {
                pb.add_box([-0.32, -0.22, 0.14], [0.32, 0.22, 0.44], [0.34, 0.36, 0.40, 1.0], 0.54, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 0.44], 0.14, 6, 8, [0.96, 0.68, 0.18, 1.0], 0.22, 1.6);
                pb.add_uv_sphere([-0.14, 0.06, 0.42], 0.10, 6, 8, [0.88, 0.56, 0.14, 1.0], 0.24, 1.4);
                for &wx in &[-0.20f32, 0.20] {
                    for &wy in &[-0.23f32, 0.23] {
                        pb.add_uv_sphere([wx, wy, 0.09], 0.085, 6, 8, [0.22, 0.23, 0.25, 1.0], 0.42, 0.0);
                    }
                }
            },
        ),
        single_part(
            "sail_boat",
            "vehicles",
            "Classic varnished wooden hull sailboat with billowing cream canvas mast",
            1.18,
            |pb| {
                pb.add_box([-0.46, -0.22, 0.0], [0.46, 0.22, 0.20], [0.48, 0.28, 0.14, 1.0], 0.42, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.20, 1.08, 0.025, 0.018, 8, [0.36, 0.22, 0.12, 1.0], 0.52, 0.0);
                pb.add_box([-0.02, -0.02, 0.30], [0.36, 0.02, 1.00], [0.95, 0.92, 0.84, 1.0], 0.86, 0.0);
            },
        ),
        single_part(
            "forklift_heavy",
            "vehicles",
            "Industrial yellow warehouse forklift with hydraulic mast & steel forks",
            0.96,
            |pb| {
                pb.add_box([-0.34, -0.22, 0.12], [0.22, 0.22, 0.42], [0.92, 0.68, 0.12, 1.0], 0.38, 0.0);
                pb.add_box([-0.26, -0.20, 0.42], [0.12, 0.20, 0.84], [0.18, 0.20, 0.24, 1.0], 0.45, 0.0);
                pb.add_box([0.22, -0.18, 0.10], [0.28, 0.18, 0.92], [0.24, 0.26, 0.30, 1.0], 0.36, 0.0);
                pb.add_box([0.28, -0.14, 0.08], [0.62, -0.08, 0.12], [0.58, 0.60, 0.64, 1.0], 0.28, 0.0);
                pb.add_box([0.28, 0.08, 0.08], [0.62, 0.14, 0.12], [0.58, 0.60, 0.64, 1.0], 0.28, 0.0);
            },
        ),
        single_part(
            "tram_car",
            "vehicles",
            "Retro-modern urban electric streetcar tram with illuminated cabin windows",
            1.12,
            |pb| {
                pb.add_box([-0.58, -0.28, 0.12], [0.58, 0.28, 0.88], [0.78, 0.20, 0.22, 1.0], 0.32, 0.0);
                pb.add_box([-0.59, -0.26, 0.46], [0.59, 0.26, 0.72], [0.96, 0.92, 0.76, 1.0], 0.16, 1.1);
                pb.add_box([-0.52, -0.26, 0.88], [0.52, 0.26, 0.96], [0.90, 0.88, 0.82, 1.0], 0.42, 0.0);
                pb.add_box([-0.14, -0.08, 0.96], [0.14, 0.08, 1.10], [0.34, 0.36, 0.40, 1.0], 0.4, 0.0);
            },
        ),
        single_part(
            "rover_buggy",
            "vehicles",
            "6-wheel planetary exploration rover with solar mast & stereo camera mast",
            0.84,
            |pb| {
                pb.add_box([-0.38, -0.24, 0.18], [0.38, 0.24, 0.42], [0.88, 0.86, 0.80, 1.0], 0.34, 0.0);
                pb.add_box([-0.34, -0.32, 0.42], [0.22, 0.32, 0.46], [0.10, 0.22, 0.56, 1.0], 0.14, 0.0);
                pb.add_frustum_z([0.24, 0.0], 0.42, 0.74, 0.025, 0.025, 6, [0.70, 0.72, 0.76, 1.0], 0.30, 0.0);
                pb.add_box([0.20, -0.10, 0.72], [0.30, 0.10, 0.80], [0.20, 0.22, 0.26, 1.0], 0.3, 0.0);
                pb.add_uv_sphere([0.30, -0.05, 0.76], 0.026, 5, 6, [0.24, 0.92, 1.0, 1.0], 0.1, 2.2);
                for &wx in &[-0.30f32, 0.0, 0.30] {
                    for &wy in &[-0.28f32, 0.28] {
                        pb.add_uv_sphere([wx, wy, 0.12], 0.11, 6, 8, [0.18, 0.18, 0.20, 1.0], 0.82, 0.0);
                    }
                }
            },
        ),
        single_part(
            "jet_ski",
            "vehicles",
            "Sporty teal-and-white watercraft jet ski personal hydro-craft",
            0.56,
            |pb| {
                pb.add_box([-0.42, -0.18, 0.04], [0.42, 0.18, 0.26], [0.94, 0.95, 0.97, 1.0], 0.20, 0.0);
                pb.add_box([-0.26, -0.14, 0.26], [0.24, 0.14, 0.38], [0.12, 0.72, 0.82, 1.0], 0.22, 0.0);
                pb.add_box([0.12, -0.16, 0.38], [0.22, 0.16, 0.46], [0.16, 0.18, 0.22, 1.0], 0.40, 0.0);
            },
        ),
        {
            let nodes = vec![MeshNode::from_trs("pod", None, [0.0, 0.0, 0.16], QUAT_IDENTITY, [1.0; 3])];
            let mut pb = PartBuilder::new(0);
            pb.add_box([-0.46, -0.18, 0.0], [0.46, 0.18, 0.26], [0.84, 0.22, 0.18, 1.0], 0.22, 0.0);
            pb.add_uv_sphere([0.08, 0.0, 0.26], 0.16, 6, 10, [0.14, 0.24, 0.36, 1.0], 0.08, 0.0);
            pb.add_uv_sphere([-0.48, 0.0, 0.12], 0.10, 6, 8, [1.0, 0.58, 0.14, 1.0], 0.1, 3.0);
            MeshAsset::finish_with_meta(
                "speeder_pod",
                "vehicles",
                "Animated repulsor-lift crimson desert speeder pod",
                CoordSpace::ManifoldZUp,
                nodes,
                vec![pb.finish()],
                Some(bob_z_anim(0, 0.16, 0.07, 2.2)),
                0.68,
            )
        },
        single_part(
            "submersible",
            "vehicles",
            "Yellow deep-ocean exploration submersible with domed viewport & rear propeller",
            0.84,
            |pb| {
                pb.add_uv_sphere([0.0, 0.0, 0.36], 0.30, 8, 12, [0.94, 0.74, 0.14, 1.0], 0.26, 0.0);
                pb.add_uv_sphere([0.24, 0.0, 0.36], 0.16, 6, 10, [0.20, 0.86, 0.98, 1.0], 0.08, 1.4);
                pb.add_box([-0.34, -0.22, 0.04], [0.30, 0.22, 0.10], [0.24, 0.26, 0.30, 1.0], 0.45, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.62, 0.78, 0.10, 0.08, 8, [0.92, 0.70, 0.12, 1.0], 0.3, 0.0);
            },
        ),
        animated_spin(
            "helicopter_rotor",
            "vehicles",
            "Rescue helicopter airframe with continuously spinning 4-blade main rotor",
            1.16,
            [0.0, 0.0, 0.82],
            0.9,
            |b| {
                b.add_box([-0.44, -0.22, 0.14], [0.36, 0.22, 0.64], [0.84, 0.18, 0.20, 1.0], 0.28, 0.0);
                b.add_box([0.22, -0.20, 0.32], [0.40, 0.20, 0.56], [0.16, 0.34, 0.48, 1.0], 0.08, 0.0);
                b.add_box([-0.76, -0.06, 0.42], [-0.40, 0.06, 0.54], [0.92, 0.92, 0.94, 1.0], 0.32, 0.0);
                b.add_box([-0.32, -0.24, 0.02], [0.32, -0.20, 0.06], [0.22, 0.24, 0.28, 1.0], 0.4, 0.0);
                b.add_box([-0.32, 0.20, 0.02], [0.32, 0.24, 0.06], [0.22, 0.24, 0.28, 1.0], 0.4, 0.0);
            },
            |s| {
                s.add_frustum_z([0.0, 0.0], -0.18, 0.06, 0.04, 0.04, 8, [0.24, 0.26, 0.30, 1.0], 0.3, 0.0);
                s.add_box([-0.68, -0.04, 0.02], [0.68, 0.04, 0.05], [0.16, 0.18, 0.22, 1.0], 0.32, 0.0);
                s.add_box([-0.04, -0.68, 0.02], [0.04, 0.68, 0.05], [0.16, 0.18, 0.22, 1.0], 0.32, 0.0);
            },
        ),
        single_part(
            "train_locomotive",
            "vehicles",
            "Vintage brass-trimmed iron steam train locomotive engine",
            1.14,
            |pb| {
                pb.add_box([-0.56, -0.24, 0.14], [0.56, 0.24, 0.28], [0.16, 0.16, 0.18, 1.0], 0.5, 0.0);
                pb.add_cylinder_x(-0.18, 0.48, 0.0, 0.52, 0.20, 10, [0.14, 0.15, 0.18, 1.0], 0.38, 0.0);
                pb.add_box([-0.54, -0.24, 0.28], [-0.16, 0.24, 0.88], [0.62, 0.14, 0.14, 1.0], 0.42, 0.0);
                pb.add_frustum_z([0.36, 0.0], 0.70, 1.02, 0.07, 0.10, 8, [0.18, 0.18, 0.20, 1.0], 0.42, 0.0);
                pb.add_uv_sphere([0.50, 0.0, 0.54], 0.07, 6, 8, [1.0, 0.86, 0.42, 1.0], 0.1, 2.8);
            },
        ),
        animated_spin(
            "cargo_drone_xl",
            "vehicles",
            "Heavy quad-rotor industrial logistics cargo drone carrying supply container",
            0.92,
            [0.0, 0.0, 0.66],
            1.2,
            |b| {
                b.add_box([-0.26, -0.20, 0.08], [0.26, 0.20, 0.44], [0.88, 0.52, 0.14, 1.0], 0.42, 0.0);
                b.add_box([-0.34, -0.06, 0.46], [0.34, 0.06, 0.58], [0.24, 0.26, 0.30, 1.0], 0.34, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, 0.0], 0.38, 0.025, 14, 6, [0.22, 0.88, 1.0, 1.0], 0.14, 1.8);
                s.add_box([-0.36, -0.03, -0.01], [0.36, 0.03, 0.01], [0.82, 0.84, 0.88, 1.0], 0.3, 0.0);
            },
        ),
        single_part(
            "monorail_pod",
            "vehicles",
            "Aerodynamic white-and-cyan futuristic maglev monorail passenger pod",
            0.96,
            |pb| {
                pb.add_box([-0.56, -0.26, 0.12], [0.56, 0.26, 0.78], [0.92, 0.94, 0.97, 1.0], 0.18, 0.0);
                pb.add_box([-0.58, -0.27, 0.44], [0.58, 0.27, 0.64], [0.12, 0.22, 0.36, 1.0], 0.08, 0.0);
                pb.add_box([-0.57, -0.27, 0.36], [0.57, 0.27, 0.41], [0.16, 0.88, 1.0, 1.0], 0.12, 2.2);
            },
        ),
    ]
}

// =========================================================================
// 29..44: WEAPONS, GEAR & PICKUPS (16)
// =========================================================================

fn weapons_mega() -> Vec<MeshAsset> {
    vec![
        single_part(
            "plasma_rifle",
            "weapons",
            "Sci-fi pulse plasma rifle mounted on angled armory display stand",
            0.48,
            |pb| {
                pb.add_box([-0.38, -0.05, 0.18], [0.40, 0.05, 0.32], [0.22, 0.25, 0.30, 1.0], 0.34, 0.0);
                pb.add_box([-0.14, -0.06, 0.26], [0.34, 0.06, 0.30], [0.18, 0.92, 1.0, 1.0], 0.10, 2.8);
                pb.add_box([-0.24, -0.04, 0.0], [0.24, 0.04, 0.18], [0.16, 0.18, 0.20, 1.0], 0.55, 0.0);
            },
        ),
        animated_spin(
            "energy_sword",
            "weapons",
            "Hovering twin-edged photonic energy blade spinning above dark plinth",
            0.78,
            [0.0, 0.0, 0.44],
            2.6,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 0.12, 0.20, 0.16, 10, [0.18, 0.20, 0.24, 1.0], 0.36, 0.0);
            },
            |s| {
                s.add_frustum_z([0.0, 0.0], -0.26, -0.08, 0.03, 0.03, 8, [0.70, 0.74, 0.80, 1.0], 0.24, 0.0);
                s.add_box([-0.08, -0.02, -0.10], [0.08, 0.02, -0.05], [0.92, 0.74, 0.22, 1.0], 0.22, 0.0);
                s.add_box([-0.035, -0.012, -0.05], [0.035, 0.012, 0.36], [0.24, 0.94, 1.0, 1.0], 0.06, 3.6);
            },
        ),
        single_part(
            "medieval_shield",
            "weapons",
            "Heraldic steel heater shield with crimson & gold embossed lion crest",
            0.72,
            |pb| {
                pb.add_box([-0.04, -0.24, 0.08], [0.04, 0.24, 0.66], [0.64, 0.67, 0.72, 1.0], 0.26, 0.0);
                pb.add_box([0.03, -0.18, 0.16], [0.06, 0.18, 0.58], [0.68, 0.14, 0.16, 1.0], 0.42, 0.0);
                pb.add_uv_sphere([0.06, 0.0, 0.38], 0.08, 6, 8, [0.94, 0.76, 0.22, 1.0], 0.18, 0.0);
            },
        ),
        single_part("battle_axe", "weapons", "Double-bitted forged iron dwarven battle axe on oak stand", 0.82, |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.78, 0.028, 0.028, 8, [0.42, 0.26, 0.14, 1.0], 0.64, 0.0);
            pb.add_box([-0.03, -0.22, 0.52], [0.03, 0.22, 0.74], [0.68, 0.72, 0.78, 1.0], 0.22, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.16, 0.14, 8, [0.30, 0.20, 0.12, 1.0], 0.70, 0.0);
        }),
        single_part(
            "longbow_stand",
            "weapons",
            "Carved yew wood archer longbow & feathered quiver on wooden rack",
            0.92,
            |pb| {
                pb.add_box([-0.14, -0.14, 0.0], [0.14, 0.14, 0.06], [0.36, 0.22, 0.12, 1.0], 0.70, 0.0);
                pb.add_frustum_z([0.0, -0.06], 0.06, 0.88, 0.02, 0.02, 8, [0.56, 0.34, 0.16, 1.0], 0.52, 0.0);
                pb.add_frustum_z([0.0, 0.08], 0.06, 0.44, 0.06, 0.07, 8, [0.38, 0.20, 0.10, 1.0], 0.76, 0.0);
            },
        ),
        single_part(
            "rocket_launcher",
            "weapons",
            "Heavy olive-drab shoulder-mounted tactical ordnance launcher",
            0.52,
            |pb| {
                pb.add_cylinder_x(-0.46, 0.46, 0.0, 0.28, 0.09, 10, [0.24, 0.34, 0.20, 1.0], 0.48, 0.0);
                pb.add_box([-0.18, -0.06, 0.08], [0.18, 0.06, 0.22], [0.18, 0.20, 0.22, 1.0], 0.52, 0.0);
                pb.add_box([0.12, 0.08, 0.30], [0.26, 0.14, 0.40], [0.92, 0.48, 0.12, 1.0], 0.32, 0.4);
            },
        ),
        single_part(
            "grapple_hook",
            "weapons",
            "Kinetic magnetic grapple launcher & coiled steel tether reel",
            0.46,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.24, 0.14, 0.14, 10, [0.24, 0.28, 0.34, 1.0], 0.36, 0.0);
                pb.add_torus_z([0.0, 0.0, 0.12], 0.14, 0.028, 12, 6, [0.18, 0.90, 0.72, 1.0], 0.20, 1.8);
                pb.add_frustum_z([0.0, 0.0], 0.24, 0.44, 0.04, 0.01, 6, [0.76, 0.80, 0.86, 1.0], 0.22, 0.0);
            },
        ),
        single_part(
            "ammo_crate",
            "weapons",
            "Military olive-drab steel ammunition case with yellow stencil stripes",
            0.38,
            |pb| {
                pb.add_box([-0.24, -0.15, 0.0], [0.24, 0.15, 0.26], [0.24, 0.34, 0.20, 1.0], 0.54, 0.0);
                pb.add_box([-0.25, -0.16, 0.24], [0.25, 0.16, 0.30], [0.18, 0.26, 0.15, 1.0], 0.50, 0.0);
                pb.add_box([-0.14, -0.16, 0.10], [0.14, 0.16, 0.16], [0.94, 0.76, 0.16, 1.0], 0.42, 0.0);
            },
        ),
        single_part(
            "armor_vest",
            "weapons",
            "Tactical ceramic-plate ballistic armor vest on display torso mount",
            0.68,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.28, 0.10, 0.04, 8, [0.22, 0.24, 0.28, 1.0], 0.45, 0.0);
                pb.add_box([-0.12, -0.18, 0.26], [0.12, 0.18, 0.62], [0.18, 0.26, 0.36, 1.0], 0.48, 0.0);
                pb.add_box([0.11, -0.12, 0.36], [0.14, 0.12, 0.54], [0.22, 0.74, 0.96, 1.0], 0.24, 0.9);
            },
        ),
        animated_spin(
            "shield_cell",
            "weapons",
            "Glowing cyan hexagonal plasma shield recharge pickup cell",
            0.44,
            [0.0, 0.0, 0.22],
            2.4,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.14, 0.12, 6, [0.20, 0.24, 0.30, 1.0], 0.36, 0.0);
            },
            |s| {
                s.add_frustum_z([0.0, 0.0], -0.12, 0.14, 0.09, 0.09, 6, [0.16, 0.88, 1.0, 1.0], 0.10, 3.0);
            },
        ),
        single_part(
            "relic_chalice",
            "weapons",
            "Jeweled ceremonial golden goblet chalice with ruby cabochon inlay",
            0.42,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.06, 0.12, 0.05, 10, [0.94, 0.76, 0.22, 1.0], 0.16, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.06, 0.22, 0.035, 0.035, 10, [0.94, 0.76, 0.22, 1.0], 0.16, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.22, 0.40, 0.05, 0.14, 12, [0.96, 0.80, 0.26, 1.0], 0.14, 0.0);
                pb.add_uv_sphere([0.11, 0.0, 0.31], 0.03, 6, 8, [0.96, 0.14, 0.22, 1.0], 0.08, 1.4);
            },
        ),
        animated_spin(
            "golden_crown",
            "weapons",
            "Rotating royal gold sovereign crown studded with sapphire & emerald gems",
            0.38,
            [0.0, 0.0, 0.18],
            3.2,
            |b| {
                b.add_box([-0.16, -0.16, 0.0], [0.16, 0.16, 0.08], [0.48, 0.10, 0.14, 1.0], 0.86, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, 0.0], 0.12, 0.032, 12, 6, [0.96, 0.78, 0.22, 1.0], 0.14, 0.2);
                for i in 0..6 {
                    let a = (i as f32 / 6.0) * TAU;
                    s.add_frustum_z(
                        [a.cos() * 0.12, a.sin() * 0.12],
                        0.02,
                        0.12,
                        0.025,
                        0.005,
                        6,
                        [0.98, 0.82, 0.26, 1.0],
                        0.14,
                        0.3,
                    );
                }
            },
        ),
        animated_spin(
            "compass_artifact",
            "weapons",
            "Brass Non-Euclidean astrolabe manifold compass with spinning cyan needle",
            0.46,
            [0.0, 0.0, 0.24],
            2.0,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 0.12, 0.18, 0.16, 12, [0.84, 0.64, 0.24, 1.0], 0.24, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, 0.0], 0.16, 0.018, 14, 6, [0.92, 0.74, 0.26, 1.0], 0.20, 0.0);
                s.add_box([-0.14, -0.02, -0.01], [0.14, 0.02, 0.01], [0.22, 0.94, 1.0, 1.0], 0.08, 3.0);
            },
        ),
        single_part("health_vial", "weapons", "Luminous emerald restorative nanite health vial pickup", 0.38, |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.06, 0.09, 0.09, 10, [0.76, 0.80, 0.84, 1.0], 0.24, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.06, 0.30, 0.08, 0.08, 10, [0.18, 0.94, 0.46, 1.0], 0.08, 2.8);
            pb.add_frustum_z([0.0, 0.0], 0.30, 0.36, 0.09, 0.09, 10, [0.76, 0.80, 0.84, 1.0], 0.24, 0.0);
        }),
        animated_spin(
            "key_skeleton",
            "weapons",
            "Ornate floating antique brass skeleton vault key pickup",
            0.40,
            [0.0, 0.0, 0.22],
            2.8,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 0.04, 0.12, 0.12, 10, [0.20, 0.18, 0.16, 1.0], 0.60, 0.0);
            },
            |s| {
                s.add_torus_z([-0.12, 0.0, 0.0], 0.07, 0.018, 10, 5, [0.94, 0.76, 0.24, 1.0], 0.18, 0.4);
                s.add_box([-0.05, -0.015, -0.015], [0.18, 0.015, 0.015], [0.94, 0.76, 0.24, 1.0], 0.18, 0.4);
                s.add_box([0.10, -0.015, -0.07], [0.16, 0.015, -0.015], [0.94, 0.76, 0.24, 1.0], 0.18, 0.4);
            },
        ),
        single_part("emp_grenade", "weapons", "Ribbed blue-glowing electromagnetic pulse sphere charge", 0.30, |pb| {
            pb.add_uv_sphere([0.0, 0.0, 0.14], 0.12, 8, 10, [0.22, 0.26, 0.32, 1.0], 0.32, 0.0);
            pb.add_torus_z([0.0, 0.0, 0.14], 0.125, 0.018, 12, 5, [0.24, 0.86, 1.0, 1.0], 0.10, 2.8);
            pb.add_frustum_z([0.0, 0.0], 0.24, 0.29, 0.04, 0.04, 8, [0.64, 0.68, 0.74, 1.0], 0.26, 0.0);
        }),
    ]
}

// =========================================================================
// 45..60: ARCHITECTURAL & URBAN STRUCTURES (16)
// =========================================================================

fn architectural_mega() -> Vec<MeshAsset> {
    vec![
        single_part(
            "roman_aqueduct_arch",
            "architectural",
            "Classical travertine stone Roman aqueduct arch bay with keystone",
            1.35,
            |pb| {
                pb.add_box([-0.46, -0.18, 0.0], [-0.26, 0.18, 1.02], [0.82, 0.76, 0.64, 1.0], 0.72, 0.0);
                pb.add_box([0.26, -0.18, 0.0], [0.46, 0.18, 1.02], [0.82, 0.76, 0.64, 1.0], 0.72, 0.0);
                pb.add_box([-0.48, -0.20, 1.00], [0.48, 0.20, 1.30], [0.78, 0.72, 0.60, 1.0], 0.70, 0.0);
                pb.add_box([-0.10, -0.22, 0.96], [0.10, 0.22, 1.24], [0.88, 0.82, 0.70, 1.0], 0.65, 0.0);
            },
        ),
        single_part(
            "pagoda_lantern",
            "architectural",
            "Carved granite Japanese Toro zen garden stone lantern with warm glow",
            1.06,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.16, 0.22, 0.16, 6, [0.56, 0.57, 0.55, 1.0], 0.82, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.16, 0.56, 0.09, 0.08, 6, [0.58, 0.59, 0.57, 1.0], 0.82, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.56, 0.64, 0.18, 0.20, 6, [0.54, 0.55, 0.54, 1.0], 0.82, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.64, 0.84, 0.12, 0.12, 6, [1.0, 0.82, 0.42, 1.0], 0.16, 2.8);
                pb.add_frustum_z([0.0, 0.0], 0.84, 1.02, 0.28, 0.04, 6, [0.48, 0.50, 0.48, 1.0], 0.80, 0.0);
            },
        ),
        single_part(
            "victorian_lamp",
            "architectural",
            "Fluted cast-iron Victorian gas street lamp with warm amber glass globe",
            1.32,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.22, 0.14, 0.08, 8, [0.14, 0.16, 0.18, 1.0], 0.42, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.22, 1.04, 0.045, 0.032, 8, [0.16, 0.18, 0.20, 1.0], 0.40, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 1.14], 0.11, 8, 10, [1.0, 0.86, 0.52, 1.0], 0.10, 3.0);
                pb.add_frustum_z([0.0, 0.0], 1.24, 1.32, 0.13, 0.01, 8, [0.14, 0.16, 0.18, 1.0], 0.40, 0.0);
            },
        ),
        single_part(
            "fire_hydrant",
            "architectural",
            "Classic crimson cast-iron city street fire hydrant with brass caps",
            0.56,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.44, 0.12, 0.10, 10, [0.80, 0.14, 0.14, 1.0], 0.36, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 0.46], 0.11, 6, 8, [0.82, 0.16, 0.16, 1.0], 0.34, 0.0);
                pb.add_cylinder_x(-0.16, 0.16, 0.0, 0.30, 0.045, 8, [0.88, 0.72, 0.24, 1.0], 0.26, 0.0);
            },
        ),
        single_part(
            "mailbox_post",
            "architectural",
            "Cobalt blue urban steel postal drop mailbox with curved hood",
            0.76,
            |pb| {
                pb.add_box([-0.16, -0.16, 0.0], [0.16, 0.16, 0.64], [0.14, 0.32, 0.68, 1.0], 0.38, 0.0);
                pb.add_cylinder_x(-0.16, 0.16, 0.0, 0.64, 0.16, 10, [0.14, 0.32, 0.68, 1.0], 0.36, 0.0);
                pb.add_box([0.15, -0.10, 0.48], [0.18, 0.10, 0.56], [0.86, 0.88, 0.92, 1.0], 0.30, 0.0);
            },
        ),
        single_part(
            "bus_shelter",
            "architectural",
            "Modern glass-and-steel transit bus shelter with bench & illuminated map",
            1.24,
            |pb| {
                pb.add_box([-0.46, -0.24, 0.0], [-0.40, -0.18, 1.16], [0.24, 0.26, 0.30, 1.0], 0.35, 0.0);
                pb.add_box([0.40, -0.24, 0.0], [0.46, -0.18, 1.16], [0.24, 0.26, 0.30, 1.0], 0.35, 0.0);
                pb.add_box([-0.48, -0.26, 1.14], [0.48, 0.24, 1.22], [0.30, 0.34, 0.40, 1.0], 0.32, 0.0);
                pb.add_box([-0.40, -0.23, 0.14], [0.40, -0.19, 1.10], [0.56, 0.78, 0.88, 1.0], 0.08, 0.3);
                pb.add_box([-0.34, -0.14, 0.24], [0.34, 0.06, 0.30], [0.54, 0.34, 0.18, 1.0], 0.52, 0.0);
            },
        ),
        single_part(
            "traffic_light",
            "architectural",
            "Urban 3-aspect traffic signal pole with red, amber & glowing green lenses",
            1.36,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 1.30, 0.055, 0.045, 8, [0.22, 0.24, 0.28, 1.0], 0.38, 0.0);
                pb.add_box([0.04, -0.09, 0.78], [0.18, 0.09, 1.28], [0.16, 0.17, 0.20, 1.0], 0.44, 0.0);
                pb.add_uv_sphere([0.19, 0.0, 1.18], 0.05, 6, 8, [0.96, 0.18, 0.16, 1.0], 0.12, 1.0);
                pb.add_uv_sphere([0.19, 0.0, 1.03], 0.05, 6, 8, [0.96, 0.72, 0.14, 1.0], 0.12, 0.8);
                pb.add_uv_sphere([0.19, 0.0, 0.88], 0.05, 6, 8, [0.16, 0.96, 0.42, 1.0], 0.10, 3.0);
            },
        ),
        single_part(
            "phone_booth",
            "architectural",
            "Iconic crimson London telephone kiosk box with multi-pane glass panels",
            1.26,
            |pb| {
                pb.add_box([-0.26, -0.26, 0.0], [0.26, 0.26, 1.16], [0.78, 0.12, 0.14, 1.0], 0.32, 0.0);
                pb.add_box([-0.20, -0.27, 0.24], [0.20, 0.27, 1.00], [0.76, 0.88, 0.94, 1.0], 0.10, 0.35);
                pb.add_uv_sphere([0.0, 0.0, 1.16], 0.24, 6, 10, [0.76, 0.12, 0.14, 1.0], 0.32, 0.0);
            },
        ),
        single_part(
            "subway_turnstile",
            "architectural",
            "Brushed stainless steel metro transit turnstile with green LED indicator",
            0.72,
            |pb| {
                pb.add_box([-0.34, -0.12, 0.0], [0.34, 0.12, 0.66], [0.68, 0.72, 0.78, 1.0], 0.24, 0.0);
                pb.add_box([0.32, -0.08, 0.50], [0.36, 0.08, 0.60], [0.16, 0.96, 0.48, 1.0], 0.10, 2.4);
                pb.add_box([-0.04, 0.12, 0.44], [0.04, 0.42, 0.50], [0.78, 0.82, 0.86, 1.0], 0.22, 0.0);
            },
        ),
        single_part(
            "ticket_kiosk",
            "architectural",
            "Self-service touchscreen transit & museum ticket kiosk terminal",
            1.04,
            |pb| {
                pb.add_box([-0.22, -0.20, 0.0], [0.22, 0.20, 0.98], [0.24, 0.32, 0.44, 1.0], 0.34, 0.0);
                pb.add_box([0.20, -0.15, 0.52], [0.24, 0.15, 0.86], [0.18, 0.82, 0.98, 1.0], 0.08, 2.2);
            },
        ),
        single_part(
            "marble_fountain_grand",
            "architectural",
            "Two-tier classical Carrara marble plaza fountain with shimmering turquoise water",
            1.24,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.26, 0.56, 0.60, 14, [0.90, 0.91, 0.93, 1.0], 0.18, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.20, 0.24, 0.50, 0.50, 14, [0.16, 0.66, 0.84, 1.0], 0.04, 0.5);
                pb.add_frustum_z([0.0, 0.0], 0.24, 0.72, 0.14, 0.10, 10, [0.88, 0.89, 0.91, 1.0], 0.18, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.70, 0.84, 0.16, 0.34, 12, [0.90, 0.91, 0.93, 1.0], 0.18, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.84, 1.18, 0.06, 0.02, 8, [0.46, 0.86, 0.98, 1.0], 0.06, 1.2);
            },
        ),
        single_part(
            "bell_tower",
            "architectural",
            "Timber-and-stone sanctuary belfry frame housing a cast bronze temple bell",
            1.38,
            |pb| {
                for &(px, py) in &[(-0.28, -0.28), (0.28, -0.28), (-0.28, 0.28), (0.28, 0.28)] {
                    pb.add_box(
                        [px - 0.05, py - 0.05, 0.0],
                        [px + 0.05, py + 0.05, 1.04],
                        [0.42, 0.26, 0.14, 1.0],
                        0.62,
                        0.0,
                    );
                }
                pb.add_frustum_z([0.0, 0.0], 1.04, 1.36, 0.46, 0.06, 4, [0.46, 0.20, 0.18, 1.0], 0.68, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.44, 0.86, 0.18, 0.09, 10, [0.68, 0.52, 0.24, 1.0], 0.28, 0.0);
            },
        ),
        animated_spin(
            "windmill_blade",
            "architectural",
            "Animated timber stone mill tower with rotating 4-sail canvas wind vanes",
            1.40,
            [0.0, 0.0, 1.04],
            4.2,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 1.06, 0.32, 0.18, 10, [0.76, 0.72, 0.64, 1.0], 0.78, 0.0);
            },
            |s| {
                s.add_uv_sphere([0.0, 0.0, 0.0], 0.12, 6, 8, [0.46, 0.28, 0.14, 1.0], 0.55, 0.0);
                s.add_box([-0.54, -0.05, -0.02], [0.54, 0.05, 0.02], [0.92, 0.88, 0.78, 1.0], 0.82, 0.0);
                s.add_box([-0.05, -0.54, -0.02], [0.05, 0.54, 0.02], [0.92, 0.88, 0.78, 1.0], 0.82, 0.0);
            },
        ),
        single_part(
            "drawbridge_gate",
            "architectural",
            "Heavy iron-bound oak fortress portcullis & gate frame",
            1.30,
            |pb| {
                pb.add_box([-0.46, -0.14, 0.0], [-0.34, 0.14, 1.24], [0.44, 0.45, 0.47, 1.0], 0.80, 0.0);
                pb.add_box([0.34, -0.14, 0.0], [0.46, 0.14, 1.24], [0.44, 0.45, 0.47, 1.0], 0.80, 0.0);
                pb.add_box([-0.46, -0.14, 1.08], [0.46, 0.14, 1.28], [0.42, 0.43, 0.45, 1.0], 0.80, 0.0);
                for gx in -2..=2 {
                    let x = gx as f32 * 0.12;
                    pb.add_box([x - 0.02, -0.03, 0.52], [x + 0.02, 0.03, 1.08], [0.22, 0.23, 0.26, 1.0], 0.44, 0.0);
                }
            },
        ),
        single_part(
            "obelisk_tall",
            "architectural",
            "Tall carved Egyptian sandstone obelisk crowned with gilded pyramidion",
            1.44,
            |pb| {
                pb.add_box([-0.24, -0.24, 0.0], [0.24, 0.24, 0.20], [0.76, 0.62, 0.40, 1.0], 0.78, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.20, 1.22, 0.16, 0.09, 4, [0.82, 0.66, 0.42, 1.0], 0.74, 0.0);
                pb.add_frustum_z([0.0, 0.0], 1.22, 1.42, 0.09, 0.005, 4, [0.96, 0.78, 0.22, 1.0], 0.16, 0.3);
            },
        ),
        single_part(
            "triumphal_arch",
            "architectural",
            "Grand ceremonial limestone monument arch with carved frieze cornice",
            1.42,
            |pb| {
                pb.add_box([-0.54, -0.22, 0.0], [-0.26, 0.22, 1.04], [0.88, 0.84, 0.76, 1.0], 0.68, 0.0);
                pb.add_box([0.26, -0.22, 0.0], [0.54, 0.22, 1.04], [0.88, 0.84, 0.76, 1.0], 0.68, 0.0);
                pb.add_box([-0.58, -0.24, 1.02], [0.58, 0.24, 1.40], [0.84, 0.80, 0.72, 1.0], 0.66, 0.0);
                pb.add_box([-0.52, -0.26, 1.14], [0.52, 0.26, 1.22], [0.94, 0.76, 0.26, 1.0], 0.24, 0.0);
            },
        ),
    ]
}

// =========================================================================
// 61..76: INTERIOR, TAVERN, LAB & MEDICAL PROPS (16)
// =========================================================================

fn interiors_mega() -> Vec<MeshAsset> {
    vec![
        single_part(
            "bar_counter",
            "office",
            "Mahogany tavern & lounge bar counter with brass footrail & glasses",
            0.72,
            |pb| {
                pb.add_box([-0.48, -0.22, 0.0], [0.48, 0.22, 0.62], [0.36, 0.18, 0.12, 1.0], 0.42, 0.0);
                pb.add_box([-0.52, -0.26, 0.62], [0.52, 0.26, 0.68], [0.24, 0.12, 0.08, 1.0], 0.24, 0.0);
                pb.add_cylinder_x(-0.46, 0.46, 0.28, 0.10, 0.02, 8, [0.90, 0.72, 0.24, 1.0], 0.22, 0.0);
            },
        ),
        single_part(
            "bar_stool",
            "office",
            "Chrome-stem swivel bar stool with crimson tufted leather cushion",
            0.62,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.04, 0.16, 0.14, 10, [0.74, 0.78, 0.82, 1.0], 0.20, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.04, 0.52, 0.03, 0.03, 8, [0.78, 0.82, 0.86, 1.0], 0.18, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.52, 0.60, 0.16, 0.15, 10, [0.64, 0.12, 0.16, 1.0], 0.46, 0.0);
            },
        ),
        single_part(
            "dining_table",
            "office",
            "Polished oak banquet dining table with centerpiece candle",
            0.64,
            |pb| {
                pb.add_box([-0.46, -0.28, 0.52], [0.46, 0.28, 0.58], [0.48, 0.30, 0.16, 1.0], 0.34, 0.0);
                for &(lx, ly) in &[(-0.40, -0.22), (0.40, -0.22), (-0.40, 0.22), (0.40, 0.22)] {
                    pb.add_box(
                        [lx - 0.03, ly - 0.03, 0.0],
                        [lx + 0.03, ly + 0.03, 0.52],
                        [0.38, 0.22, 0.12, 1.0],
                        0.44,
                        0.0,
                    );
                }
                pb.add_frustum_z([0.0, 0.0], 0.58, 0.66, 0.02, 0.02, 6, [1.0, 0.88, 0.46, 1.0], 0.2, 2.2);
            },
        ),
        animated_spin(
            "chandelier_crystal",
            "office",
            "Ornate tiered crystal & gold grand ballroom chandelier",
            0.86,
            [0.0, 0.0, 0.56],
            9.0,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.56, 0.84, 0.025, 0.04, 8, [0.92, 0.74, 0.24, 1.0], 0.20, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, -0.14], 0.32, 0.025, 14, 6, [0.94, 0.76, 0.24, 1.0], 0.18, 0.0);
                for i in 0..8 {
                    let a = (i as f32 / 8.0) * TAU;
                    s.add_uv_sphere(
                        [a.cos() * 0.32, a.sin() * 0.32, -0.06],
                        0.045,
                        6,
                        8,
                        [1.0, 0.94, 0.74, 1.0],
                        0.08,
                        3.0,
                    );
                }
            },
        ),
        single_part(
            "fireplace_hearth",
            "office",
            "Carved limestone hearth fireplace with glowing ember logs & chimney mantel",
            1.12,
            |pb| {
                pb.add_box([-0.44, -0.22, 0.0], [0.44, 0.22, 0.12], [0.56, 0.55, 0.53, 1.0], 0.80, 0.0);
                pb.add_box([-0.42, -0.20, 0.12], [-0.22, 0.20, 0.86], [0.68, 0.66, 0.62, 1.0], 0.76, 0.0);
                pb.add_box([0.22, -0.20, 0.12], [0.42, 0.20, 0.86], [0.68, 0.66, 0.62, 1.0], 0.76, 0.0);
                pb.add_box([-0.46, -0.24, 0.84], [0.46, 0.24, 1.08], [0.44, 0.28, 0.16, 1.0], 0.45, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 0.26], 0.14, 6, 8, [1.0, 0.46, 0.08, 1.0], 0.10, 3.4);
            },
        ),
        single_part("jukebox_retro", "office", "Classic 1950s neon-arched Wurlitzer retro music jukebox", 1.04, |pb| {
            pb.add_box([-0.24, -0.20, 0.0], [0.24, 0.20, 0.84], [0.46, 0.22, 0.12, 1.0], 0.32, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 0.82], 0.23, 8, 10, [0.98, 0.32, 0.64, 1.0], 0.14, 2.0);
            pb.add_box([0.22, -0.14, 0.20], [0.26, 0.14, 0.74], [0.22, 0.88, 1.0, 1.0], 0.10, 2.2);
        }),
        single_part(
            "pool_table",
            "office",
            "Emerald felt billiard pool table framed in walnut with racked balls",
            0.64,
            |pb| {
                pb.add_box([-0.48, -0.28, 0.42], [0.48, 0.28, 0.56], [0.36, 0.20, 0.12, 1.0], 0.36, 0.0);
                pb.add_box([-0.42, -0.22, 0.55], [0.42, 0.22, 0.58], [0.10, 0.52, 0.24, 1.0], 0.86, 0.0);
                for &(lx, ly) in &[(-0.40, -0.22), (0.40, -0.22), (-0.40, 0.22), (0.40, 0.22)] {
                    pb.add_box(
                        [lx - 0.04, ly - 0.04, 0.0],
                        [lx + 0.04, ly + 0.04, 0.42],
                        [0.30, 0.16, 0.10, 1.0],
                        0.44,
                        0.0,
                    );
                }
                pb.add_uv_sphere([0.16, 0.0, 0.60], 0.025, 5, 6, [0.96, 0.96, 0.96, 1.0], 0.10, 0.0);
            },
        ),
        animated_spin(
            "lab_centrifuge",
            "office",
            "High-speed clinical research laboratory rotor centrifuge with glowing vials",
            0.54,
            [0.0, 0.0, 0.34],
            0.8,
            |b| {
                b.add_box([-0.22, -0.20, 0.0], [0.22, 0.20, 0.32], [0.88, 0.90, 0.94, 1.0], 0.26, 0.0);
            },
            |s| {
                s.add_frustum_z([0.0, 0.0], 0.0, 0.12, 0.14, 0.14, 10, [0.20, 0.86, 0.98, 1.0], 0.12, 1.6);
            },
        ),
        single_part(
            "microscope_bench",
            "office",
            "Optical twin-eyepiece laboratory microscope on cleanroom bench",
            0.72,
            |pb| {
                pb.add_box([-0.34, -0.22, 0.0], [0.34, 0.22, 0.44], [0.84, 0.87, 0.90, 1.0], 0.34, 0.0);
                pb.add_box([-0.08, -0.08, 0.44], [0.08, 0.08, 0.50], [0.22, 0.24, 0.28, 1.0], 0.32, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.50, 0.70, 0.03, 0.025, 8, [0.92, 0.94, 0.96, 1.0], 0.24, 0.0);
            },
        ),
        single_part(
            "surgical_lamp",
            "office",
            "Articulated operating theater LED surgical light head on rolling stand",
            1.24,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.20, 0.08, 8, [0.76, 0.80, 0.84, 1.0], 0.28, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.08, 1.06, 0.03, 0.025, 8, [0.80, 0.84, 0.88, 1.0], 0.22, 0.0);
                pb.add_frustum_z([0.12, 0.0], 1.06, 1.18, 0.22, 0.14, 12, [0.96, 0.98, 1.0, 1.0], 0.12, 2.8);
            },
        ),
        single_part(
            "mri_scanner",
            "office",
            "High-tech hospital diagnostic MRI toroidal ring gantry & patient bed",
            1.18,
            |pb| {
                pb.add_box([-0.38, -0.36, 0.0], [0.16, 0.36, 1.08], [0.92, 0.94, 0.96, 1.0], 0.22, 0.0);
                pb.add_torus_z([-0.10, 0.0, 0.56], 0.24, 0.04, 12, 6, [0.22, 0.84, 1.0, 1.0], 0.10, 2.2);
                pb.add_box([0.14, -0.18, 0.34], [0.64, 0.18, 0.44], [0.80, 0.84, 0.88, 1.0], 0.36, 0.0);
                pb.add_box([0.24, -0.14, 0.0], [0.54, 0.14, 0.34], [0.70, 0.74, 0.78, 1.0], 0.38, 0.0);
            },
        ),
        single_part(
            "kitchen_stove",
            "office",
            "Stainless steel commercial 4-burner chef range stove & oven door",
            0.76,
            |pb| {
                pb.add_box([-0.28, -0.24, 0.0], [0.28, 0.24, 0.64], [0.76, 0.79, 0.84, 1.0], 0.26, 0.0);
                pb.add_box([0.26, -0.18, 0.14], [0.30, 0.18, 0.48], [0.14, 0.16, 0.18, 1.0], 0.14, 0.0);
                for &(bx, by) in &[(-0.12, -0.10), (0.12, -0.10), (-0.12, 0.10), (0.12, 0.10)] {
                    pb.add_torus_z([bx, by, 0.66], 0.06, 0.015, 8, 5, [0.16, 0.16, 0.18, 1.0], 0.45, 0.0);
                }
            },
        ),
        single_part(
            "fridge_unit",
            "office",
            "Brushed stainless double-door commercial refrigeration unit",
            1.18,
            |pb| {
                pb.add_box([-0.26, -0.28, 0.0], [0.26, 0.28, 1.16], [0.80, 0.83, 0.88, 1.0], 0.24, 0.0);
                pb.add_box([0.26, -0.04, 0.46], [0.30, -0.01, 0.92], [0.52, 0.56, 0.60, 1.0], 0.22, 0.0);
                pb.add_box([0.26, 0.01, 0.46], [0.30, 0.04, 0.92], [0.52, 0.56, 0.60, 1.0], 0.22, 0.0);
            },
        ),
        single_part(
            "wardrobe_closet",
            "office",
            "Carved dark walnut double-door armoire wardrobe closet",
            1.16,
            |pb| {
                pb.add_box([-0.24, -0.34, 0.0], [0.24, 0.34, 1.12], [0.32, 0.18, 0.11, 1.0], 0.42, 0.0);
                pb.add_box([-0.27, -0.37, 1.10], [0.27, 0.37, 1.16], [0.26, 0.14, 0.08, 1.0], 0.38, 0.0);
                pb.add_uv_sphere([0.26, -0.04, 0.58], 0.022, 5, 6, [0.92, 0.76, 0.26, 1.0], 0.20, 0.0);
                pb.add_uv_sphere([0.26, 0.04, 0.58], 0.022, 5, 6, [0.92, 0.76, 0.26, 1.0], 0.20, 0.0);
            },
        ),
        animated_spin(
            "grandfather_clock",
            "office",
            "Antique cherry-wood tallcase grandfather clock with rotating brass pendulum",
            1.28,
            [0.0, 0.0, 0.46],
            2.0,
            |b| {
                b.add_box([-0.18, -0.22, 0.0], [0.18, 0.22, 1.24], [0.42, 0.20, 0.12, 1.0], 0.36, 0.0);
                b.add_uv_sphere([0.18, 0.0, 1.02], 0.12, 6, 8, [0.96, 0.94, 0.86, 1.0], 0.24, 0.2);
            },
            |s| {
                s.add_frustum_z([0.19, 0.0], -0.18, 0.18, 0.015, 0.015, 6, [0.94, 0.76, 0.24, 1.0], 0.18, 0.0);
                s.add_uv_sphere([0.19, 0.0, -0.18], 0.055, 6, 8, [0.94, 0.76, 0.24, 1.0], 0.18, 0.2);
            },
        ),
        animated_spin(
            "globe_stand",
            "office",
            "Antique mahogany library stand with spinning blue terrestrial world globe",
            0.78,
            [0.0, 0.0, 0.56],
            6.0,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 0.36, 0.18, 0.05, 8, [0.38, 0.20, 0.12, 1.0], 0.40, 0.0);
            },
            |s| {
                s.add_uv_sphere([0.0, 0.0, 0.0], 0.18, 8, 12, [0.16, 0.44, 0.74, 1.0], 0.26, 0.0);
                s.add_torus_z([0.0, 0.0, 0.0], 0.21, 0.014, 12, 5, [0.92, 0.74, 0.24, 1.0], 0.20, 0.0);
            },
        ),
    ]
}

// =========================================================================
// 77..88: INDUSTRIAL, MINING & ENERGY MACHINERY (12)
// =========================================================================

fn industrial_mega() -> Vec<MeshAsset> {
    vec![
        animated_spin(
            "wind_turbine",
            "industrial",
            "Clean white aerodynamic wind power turbine tower with rotating 3-blade hub",
            1.48,
            [0.0, 0.0, 1.18],
            3.0,
            |b| {
                b.add_frustum_z([0.0, 0.0], 0.0, 1.18, 0.12, 0.05, 10, [0.92, 0.94, 0.96, 1.0], 0.30, 0.0);
            },
            |s| {
                s.add_uv_sphere([0.0, 0.0, 0.0], 0.09, 6, 8, [0.94, 0.95, 0.97, 1.0], 0.26, 0.0);
                for i in 0..3 {
                    let a = (i as f32 / 3.0) * TAU;
                    let ex = a.cos() * 0.46;
                    let ey = a.sin() * 0.46;
                    s.add_box(
                        [ex.min(0.0) - 0.025, ey.min(0.0) - 0.025, -0.02],
                        [ex.max(0.0) + 0.025, ey.max(0.0) + 0.025, 0.02],
                        [0.94, 0.96, 0.98, 1.0],
                        0.26,
                        0.0,
                    );
                }
            },
        ),
        single_part(
            "solar_array",
            "industrial",
            "Dual-axis monocrystalline blue photovoltaic solar tracker panel array",
            0.96,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.56, 0.10, 0.06, 8, [0.58, 0.62, 0.68, 1.0], 0.34, 0.0);
                pb.add_box([-0.46, -0.34, 0.56], [0.46, 0.34, 0.62], [0.08, 0.20, 0.52, 1.0], 0.12, 0.0);
                pb.add_box([-0.48, -0.36, 0.54], [0.48, 0.36, 0.58], [0.76, 0.80, 0.86, 1.0], 0.28, 0.0);
            },
        ),
        single_part(
            "oil_pumpjack",
            "industrial",
            "Steel industrial nodding-donkey oil field pumpjack beam frame",
            1.18,
            |pb| {
                pb.add_box([-0.42, -0.20, 0.0], [0.42, 0.20, 0.10], [0.22, 0.24, 0.28, 1.0], 0.55, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.10, 0.86, 0.16, 0.06, 6, [0.84, 0.52, 0.12, 1.0], 0.44, 0.0);
                pb.add_box([-0.48, -0.07, 0.82], [0.48, 0.07, 0.94], [0.26, 0.28, 0.32, 1.0], 0.40, 0.0);
                pb.add_box([0.40, -0.10, 0.66], [0.54, 0.10, 1.04], [0.86, 0.54, 0.14, 1.0], 0.42, 0.0);
            },
        ),
        animated_spin(
            "mining_drill",
            "industrial",
            "Heavy automated rotary subterranean bore mining drill rig",
            1.14,
            [0.0, 0.0, 0.40],
            0.7,
            |b| {
                b.add_box([-0.28, -0.28, 0.56], [0.28, 0.28, 1.10], [0.88, 0.64, 0.14, 1.0], 0.40, 0.0);
            },
            |s| {
                s.add_frustum_z([0.0, 0.0], -0.40, 0.16, 0.02, 0.22, 8, [0.58, 0.62, 0.68, 1.0], 0.28, 0.0);
            },
        ),
        single_part(
            "furnace_smelter",
            "industrial",
            "Cast-iron foundry ore blast smelter with glowing molten iron crucible",
            1.18,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 1.08, 0.36, 0.26, 10, [0.20, 0.20, 0.22, 1.0], 0.62, 0.0);
                pb.add_box([0.22, -0.14, 0.20], [0.36, 0.14, 0.46], [1.0, 0.42, 0.08, 1.0], 0.10, 3.4);
            },
        ),
        animated_spin(
            "transformer_coil",
            "industrial",
            "High-voltage Tesla plasma transformer tower with glowing arc toroid",
            1.26,
            [0.0, 0.0, 1.02],
            1.6,
            |b| {
                b.add_box([-0.26, -0.26, 0.0], [0.26, 0.26, 0.24], [0.24, 0.26, 0.30, 1.0], 0.45, 0.0);
                b.add_frustum_z([0.0, 0.0], 0.24, 0.98, 0.12, 0.10, 12, [0.76, 0.44, 0.22, 1.0], 0.24, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, 0.0], 0.24, 0.055, 14, 6, [0.38, 0.88, 1.0, 1.0], 0.10, 3.2);
            },
        ),
        single_part(
            "cooling_tower",
            "industrial",
            "Hyperboloid reinforced concrete industrial thermal cooling tower model",
            1.36,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.72, 0.44, 0.26, 12, [0.64, 0.66, 0.68, 1.0], 0.80, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.72, 1.30, 0.26, 0.32, 12, [0.66, 0.68, 0.70, 1.0], 0.80, 0.0);
            },
        ),
        single_part(
            "cable_spool",
            "industrial",
            "Oversized wooden industrial spool wound with bright copper power cable",
            0.74,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.34, 0.34, 12, [0.56, 0.38, 0.20, 1.0], 0.66, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.08, 0.62, 0.24, 0.24, 12, [0.80, 0.44, 0.22, 1.0], 0.28, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.62, 0.70, 0.34, 0.34, 12, [0.56, 0.38, 0.20, 1.0], 0.66, 0.0);
            },
        ),
        single_part(
            "scaffolding_frame",
            "industrial",
            "Modular steel construction scaffolding bay with timber plank deck",
            1.24,
            |pb| {
                for &(px, py) in &[(-0.42, -0.24), (0.42, -0.24), (-0.42, 0.24), (0.42, 0.24)] {
                    pb.add_frustum_z([px, py], 0.0, 1.20, 0.024, 0.024, 6, [0.84, 0.64, 0.16, 1.0], 0.40, 0.0);
                }
                pb.add_box([-0.44, -0.24, 0.66], [0.44, 0.24, 0.72], [0.54, 0.36, 0.20, 1.0], 0.70, 0.0);
            },
        ),
        single_part(
            "pallet_stack",
            "industrial",
            "Shrink-wrapped triple stack of logistics supply boxes on timber pallet",
            0.82,
            |pb| {
                pb.add_box([-0.36, -0.32, 0.0], [0.36, 0.32, 0.08], [0.56, 0.38, 0.20, 1.0], 0.76, 0.0);
                pb.add_box([-0.32, -0.28, 0.08], [0.02, 0.28, 0.44], [0.68, 0.52, 0.32, 1.0], 0.72, 0.0);
                pb.add_box([0.04, -0.28, 0.08], [0.32, 0.28, 0.44], [0.64, 0.48, 0.28, 1.0], 0.72, 0.0);
                pb.add_box([-0.24, -0.22, 0.44], [0.24, 0.22, 0.78], [0.72, 0.56, 0.36, 1.0], 0.72, 0.0);
            },
        ),
        single_part(
            "pressure_boiler",
            "industrial",
            "Riveted brass-and-iron high-pressure steam boiler tank with dial gauge",
            1.12,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.12, 0.96, 0.28, 0.28, 12, [0.30, 0.34, 0.38, 1.0], 0.42, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 0.96], 0.28, 6, 12, [0.30, 0.34, 0.38, 1.0], 0.42, 0.0);
                pb.add_uv_sphere([0.28, 0.0, 0.66], 0.07, 6, 8, [0.96, 0.94, 0.86, 1.0], 0.22, 0.3);
            },
        ),
        animated_spin(
            "steam_turbine",
            "industrial",
            "Heavy power-plant generator housing with spinning brass flywheel rotor",
            0.94,
            [0.0, 0.0, 0.52],
            1.4,
            |b| {
                b.add_box([-0.42, -0.26, 0.0], [0.42, 0.26, 0.48], [0.22, 0.38, 0.44, 1.0], 0.44, 0.0);
            },
            |s| {
                s.add_torus_z([0.0, 0.0, 0.0], 0.26, 0.05, 12, 6, [0.88, 0.68, 0.24, 1.0], 0.24, 0.0);
                s.add_box([-0.24, -0.04, -0.02], [0.24, 0.04, 0.02], [0.68, 0.72, 0.78, 1.0], 0.28, 0.0);
            },
        ),
    ]
}

// =========================================================================
// 89..100: NATURE, BIOME & MARINE FLORA (12)
// =========================================================================

fn nature_mega() -> Vec<MeshAsset> {
    vec![
        single_part(
            "redwood_tree",
            "nature",
            "Towering California giant redwood conifer with rich cinnamon bark",
            1.56,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.92, 0.18, 0.09, 10, [0.44, 0.20, 0.12, 1.0], 0.86, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.64, 1.12, 0.44, 0.14, 10, [0.12, 0.36, 0.16, 1.0], 0.88, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.96, 1.54, 0.34, 0.02, 10, [0.14, 0.42, 0.18, 1.0], 0.88, 0.0);
            },
        ),
        single_part(
            "birch_tree",
            "nature",
            "Slender silver-white paper birch tree with golden-lime summer canopy",
            1.38,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.82, 0.08, 0.05, 8, [0.90, 0.89, 0.86, 1.0], 0.72, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 1.06], 0.34, 8, 10, [0.44, 0.68, 0.22, 1.0], 0.86, 0.0);
                pb.add_uv_sphere([0.16, 0.12, 0.92], 0.24, 6, 8, [0.56, 0.74, 0.24, 1.0], 0.86, 0.0);
            },
        ),
        single_part(
            "willow_tree",
            "nature",
            "Graceful weeping willow tree with cascading emerald frond canopy",
            1.40,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.74, 0.14, 0.09, 8, [0.36, 0.28, 0.20, 1.0], 0.86, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.46, 1.34, 0.50, 0.18, 12, [0.22, 0.54, 0.24, 1.0], 0.86, 0.0);
            },
        ),
        single_part(
            "cactus_saguaro",
            "nature",
            "Ribbed Sonora desert giant saguaro cactus with twin upward arms",
            1.18,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 1.14, 0.11, 0.09, 10, [0.22, 0.48, 0.22, 1.0], 0.76, 0.0);
                pb.add_box([-0.26, -0.05, 0.44], [-0.08, 0.05, 0.54], [0.22, 0.48, 0.22, 1.0], 0.76, 0.0);
                pb.add_frustum_z([-0.24, 0.0], 0.46, 0.88, 0.065, 0.06, 8, [0.22, 0.50, 0.22, 1.0], 0.76, 0.0);
                pb.add_box([0.08, -0.05, 0.58], [0.24, 0.05, 0.68], [0.22, 0.48, 0.22, 1.0], 0.76, 0.0);
                pb.add_frustum_z([0.22, 0.0], 0.60, 0.96, 0.065, 0.06, 8, [0.22, 0.50, 0.22, 1.0], 0.76, 0.0);
            },
        ),
        single_part(
            "coral_reef",
            "nature",
            "Vibrant branching tropical marine coral reef cluster in pink & turquoise",
            0.62,
            |pb| {
                pb.add_uv_sphere([0.0, 0.0, 0.16], 0.22, 6, 8, [0.92, 0.42, 0.48, 1.0], 0.80, 0.0);
                pb.add_frustum_z([-0.14, 0.08], 0.14, 0.54, 0.06, 0.03, 8, [0.96, 0.50, 0.54, 1.0], 0.78, 0.0);
                pb.add_frustum_z([0.14, -0.06], 0.14, 0.48, 0.06, 0.025, 8, [0.24, 0.84, 0.80, 1.0], 0.76, 0.3);
            },
        ),
        single_part(
            "giant_fern",
            "nature",
            "Lush prehistoric woodland giant fern rosette with arching emerald fronds",
            0.56,
            |pb| {
                for i in 0..6 {
                    let a = (i as f32 / 6.0) * TAU;
                    pb.add_frustum_z(
                        [a.cos() * 0.16, a.sin() * 0.16],
                        0.04,
                        0.46,
                        0.10,
                        0.02,
                        6,
                        [0.16, 0.52, 0.18, 1.0],
                        0.82,
                        0.0,
                    );
                }
            },
        ),
        single_part(
            "bamboo_grove",
            "nature",
            "Cluster of tall segmented Zen sanctuary jade bamboo stalks with leaf tufts",
            1.44,
            |pb| {
                for &(bx, by, h) in &[
                    (-0.14, -0.10, 1.38f32),
                    (0.12, -0.06, 1.24),
                    (0.0, 0.14, 1.44),
                    (-0.06, 0.04, 1.12),
                ] {
                    pb.add_frustum_z([bx, by], 0.0, h, 0.036, 0.028, 8, [0.34, 0.62, 0.24, 1.0], 0.42, 0.0);
                    pb.add_uv_sphere([bx, by, h - 0.06], 0.12, 6, 8, [0.22, 0.56, 0.22, 1.0], 0.78, 0.0);
                }
            },
        ),
        single_part(
            "ice_spire",
            "nature",
            "Jagged translucent cerulean arctic glacial ice crystal spire formation",
            1.22,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 1.20, 0.22, 0.01, 6, [0.56, 0.88, 1.0, 1.0], 0.08, 0.5);
                pb.add_frustum_z([0.18, 0.08], 0.0, 0.74, 0.12, 0.01, 6, [0.70, 0.92, 1.0, 1.0], 0.08, 0.4);
                pb.add_frustum_z([-0.16, -0.10], 0.0, 0.62, 0.10, 0.01, 6, [0.46, 0.82, 0.98, 1.0], 0.08, 0.4);
            },
        ),
        single_part(
            "lava_vent",
            "nature",
            "Volcanic basalt fissure chimney radiating molten orange magma glow",
            0.78,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.66, 0.36, 0.18, 8, [0.14, 0.14, 0.16, 1.0], 0.88, 0.0);
                pb.add_uv_sphere([0.0, 0.0, 0.62], 0.15, 6, 8, [1.0, 0.38, 0.06, 1.0], 0.10, 3.6);
            },
        ),
        single_part(
            "stalagmite_cluster",
            "nature",
            "Limestone cavern dripstone stalagmite cluster with damp mineral sheen",
            0.96,
            |pb| {
                pb.add_frustum_z([0.0, 0.0], 0.0, 0.94, 0.18, 0.02, 8, [0.52, 0.50, 0.46, 1.0], 0.62, 0.0);
                pb.add_frustum_z([0.18, -0.10], 0.0, 0.56, 0.12, 0.02, 8, [0.48, 0.46, 0.42, 1.0], 0.66, 0.0);
                pb.add_frustum_z([-0.15, 0.12], 0.0, 0.44, 0.10, 0.02, 8, [0.56, 0.54, 0.50, 1.0], 0.64, 0.0);
            },
        ),
        single_part(
            "flower_bed",
            "nature",
            "Trimmed stone planter border bursting with magenta, gold & violet blooms",
            0.44,
            |pb| {
                pb.add_box([-0.40, -0.26, 0.0], [0.40, 0.26, 0.18], [0.68, 0.66, 0.62, 1.0], 0.78, 0.0);
                pb.add_box([-0.34, -0.20, 0.16], [0.34, 0.20, 0.24], [0.16, 0.44, 0.16, 1.0], 0.88, 0.0);
                for &(fx, fy, col) in &[
                    (-0.20, -0.06, [0.96, 0.28, 0.56, 1.0]),
                    (0.0, 0.04, [0.98, 0.80, 0.18, 1.0]),
                    (0.20, -0.04, [0.68, 0.34, 0.96, 1.0]),
                    (-0.08, 0.10, [1.0, 0.56, 0.74, 1.0]),
                    (0.14, 0.10, [0.98, 0.42, 0.26, 1.0]),
                ] {
                    pb.add_uv_sphere([fx, fy, 0.32], 0.075, 6, 8, col, 0.55, 0.2);
                }
            },
        ),
        single_part(
            "bonsai_tree",
            "nature",
            "Sculpted Japanese sakura bonsai miniature tree in glazed ceramic pot",
            0.64,
            |pb| {
                pb.add_box([-0.20, -0.14, 0.0], [0.20, 0.14, 0.14], [0.14, 0.32, 0.48, 1.0], 0.20, 0.0);
                pb.add_frustum_z([0.0, 0.0], 0.14, 0.42, 0.045, 0.025, 8, [0.38, 0.22, 0.14, 1.0], 0.74, 0.0);
                pb.add_uv_sphere([-0.06, 0.0, 0.46], 0.14, 6, 8, [0.98, 0.68, 0.80, 1.0], 0.65, 0.2);
                pb.add_uv_sphere([0.10, 0.04, 0.40], 0.11, 6, 8, [0.96, 0.58, 0.74, 1.0], 0.65, 0.2);
            },
        ),
    ]
}

/// All 100 Mega-Pack 3D `.glb` models appended to the base 40 + extended 60 models (**200 total!**).
pub fn mega_mesh_catalog() -> Vec<MeshAsset> {
    let mut all = Vec::with_capacity(100);
    all.extend(npcs_mega());
    all.extend(vehicles_mega());
    all.extend(weapons_mega());
    all.extend(architectural_mega());
    all.extend(interiors_mega());
    all.extend(industrial_mega());
    all.extend(nature_mega());
    all
}
