//! Built-In Multi-Genre Starter Content 3D `.glb` Models for Manifold Engine (the first 40 of the 200; see also `mesh_catalog_ext` and `mesh_catalog_mega`).
//!
//! Spans 6 game genres: Sci-Fi & Robotics, Architectural & Structural, Industrial & Warehouse,
//! Office & Liminal/Backrooms, Fantasy & Dungeon, and Nature & Characters (including an Unreal-style
//! 1.80m articulated scale-reference `mannequin_pawn`).

use crate::gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, Interpolation, MeshAsset, MeshNode,
    PartBuilder,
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
            times: vec![
                0.0,
                duration * 0.25,
                duration * 0.5,
                duration * 0.75,
                duration,
            ],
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

fn single_part_mesh(
    id: &str,
    category: &str,
    desc: &str,
    height: f32,
    build: impl FnOnce(&mut PartBuilder),
) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
    let mut pb = PartBuilder::new(0);
    build(&mut pb);
    MeshAsset::finish_with_meta(
        id,
        category,
        desc,
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        None,
        height,
    )
}

// --- 1..8: SCI-FI & ROBOTICS ---

pub fn builtin_survey_drone() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("chassis", None, [0.0, 0.0, 0.44], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("rotor_ring", Some(0), [0.0, 0.0, 0.12], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut body = PartBuilder::new(0);
    body.add_frustum_z([0.0, 0.0], -0.44, -0.41, 0.10, 0.08, 10, [0.18, 0.20, 0.24, 1.0], 0.5, 0.0);
    body.add_uv_sphere([0.0, 0.0, 0.0], 0.16, 8, 12, [0.84, 0.87, 0.92, 1.0], 0.22, 0.0);
    body.add_uv_sphere([0.14, 0.0, 0.0], 0.06, 6, 10, [0.12, 0.90, 1.0, 1.0], 0.08, 2.6);

    let mut rotor = PartBuilder::new(1);
    rotor.add_torus_z([0.0, 0.0, 0.0], 0.25, 0.022, 14, 6, [0.22, 0.25, 0.30, 1.0], 0.30, 0.0);
    rotor.add_box([-0.24, -0.02, -0.01], [0.24, 0.02, 0.01], [0.95, 0.58, 0.12, 1.0], 0.35, 0.2);
    rotor.add_box([-0.02, -0.24, -0.01], [0.02, 0.24, 0.01], [0.95, 0.58, 0.12, 1.0], 0.35, 0.2);

    let anim = AnimationClip {
        name: String::new(),
        duration: 2.0,
        channels: vec![
            AnimChannel {
        interpolation: Interpolation::Linear,
                node_idx: 0,
                times: vec![0.0, 1.0, 2.0],
                values: ChannelValues::Translation(vec![
                    [0.0, 0.0, 0.43],
                    [0.0, 0.0, 0.53],
                    [0.0, 0.0, 0.43],
                ]),
            },
            spin_z_anim(1, 2.0).channels.remove(0),
        ],
    };
    MeshAsset::finish_with_meta(
        "survey_drone",
        "scifi",
        "Animated hovering quad-ring survey drone with cyan optical sensor",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![body.finish(), rotor.finish()],
        Some(anim),
        0.78,
    )
}

pub fn builtin_defense_turret() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("tripod", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("gun_head", Some(0), [0.0, 0.0, 0.46], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut base = PartBuilder::new(0);
    base.add_frustum_z([0.0, 0.0], 0.0, 0.12, 0.26, 0.18, 8, [0.24, 0.26, 0.30, 1.0], 0.45, 0.0);
    base.add_frustum_z([0.0, 0.0], 0.12, 0.46, 0.09, 0.07, 8, [0.38, 0.41, 0.46, 1.0], 0.35, 0.0);

    let mut head = PartBuilder::new(1);
    head.add_box([-0.15, -0.14, -0.06], [0.15, 0.14, 0.12], [0.72, 0.75, 0.80, 1.0], 0.28, 0.0);
    head.add_cylinder_x(0.14, 0.42, -0.06, 0.02, 0.026, 8, [0.20, 0.22, 0.26, 1.0], 0.30, 0.0);
    head.add_cylinder_x(0.14, 0.42, 0.06, 0.02, 0.026, 8, [0.20, 0.22, 0.26, 1.0], 0.30, 0.0);
    head.add_uv_sphere([0.16, 0.0, 0.07], 0.035, 6, 8, [1.0, 0.22, 0.12, 1.0], 0.1, 2.5);

    let anim = AnimationClip {
        name: String::new(),
        duration: 3.6,
        channels: vec![AnimChannel {
        interpolation: Interpolation::Linear,
            node_idx: 1,
            times: vec![0.0, 0.9, 1.8, 2.7, 3.6],
            values: ChannelValues::Rotation(vec![
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.65),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                quat_from_axis_angle([0.0, 0.0, 1.0], -0.65),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
            ]),
        }],
    };
    MeshAsset::finish_with_meta(
        "defense_turret",
        "scifi",
        "Animated dual-barrel automated sentry turret",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![base.finish(), head.finish()],
        Some(anim),
        0.72,
    )
}

pub fn builtin_energy_reactor() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("frame", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("gyro", Some(0), [0.0, 0.0, 0.62], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut frame = PartBuilder::new(0);
    frame.add_frustum_z([0.0, 0.0], 0.0, 0.16, 0.38, 0.32, 12, [0.22, 0.24, 0.28, 1.0], 0.4, 0.0);
    frame.add_frustum_z([0.0, 0.0], 1.08, 1.24, 0.32, 0.38, 12, [0.22, 0.24, 0.28, 1.0], 0.4, 0.0);
    for a in 0..4 {
        let ang = (a as f32 / 4.0) * TAU;
        frame.add_frustum_z(
            [ang.cos() * 0.30, ang.sin() * 0.30],
            0.16,
            1.08,
            0.035,
            0.035,
            6,
            [0.52, 0.56, 0.62, 1.0],
            0.25,
            0.0,
        );
    }
    frame.add_uv_sphere([0.0, 0.0, 0.62], 0.16, 10, 14, [0.18, 0.88, 1.0, 1.0], 0.05, 3.2);

    let mut gyro = PartBuilder::new(1);
    gyro.add_torus_z([0.0, 0.0, 0.0], 0.24, 0.024, 16, 6, [0.92, 0.72, 0.20, 1.0], 0.20, 0.6);

    MeshAsset::finish_with_meta(
        "energy_reactor",
        "scifi",
        "Spinning plasma fusion core reactor column",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![frame.finish(), gyro.finish()],
        Some(spin_z_anim(1, 2.5)),
        1.24,
    )
}

pub fn builtin_cryo_pod() -> MeshAsset {
    single_part_mesh(
        "cryo_pod",
        "scifi",
        "Cylindrical medical stasis cryo-chamber with glowing bio-glass",
        1.18,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.14, 0.28, 0.26, 12, [0.26, 0.29, 0.34, 1.0], 0.35, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.14, 0.98, 0.23, 0.23, 12, [0.35, 0.78, 0.92, 1.0], 0.10, 1.2);
            pb.add_frustum_z([0.0, 0.0], 0.98, 1.14, 0.26, 0.20, 12, [0.26, 0.29, 0.34, 1.0], 0.35, 0.0);
        },
    )
}

pub fn builtin_holo_terminal() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("desk", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("holo_globe", Some(0), [0.0, 0.0, 0.74], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut desk = PartBuilder::new(0);
    desk.add_box([-0.18, -0.26, 0.0], [0.18, 0.26, 0.48], [0.24, 0.27, 0.32, 1.0], 0.40, 0.0);
    desk.add_box([-0.22, -0.30, 0.48], [0.22, 0.30, 0.54], [0.14, 0.75, 0.95, 1.0], 0.15, 1.4);

    let mut globe = PartBuilder::new(1);
    globe.add_torus_z([0.0, 0.0, 0.0], 0.14, 0.015, 12, 5, [0.20, 0.92, 1.0, 1.0], 0.1, 2.4);
    globe.add_uv_sphere([0.0, 0.0, 0.0], 0.09, 8, 10, [0.15, 0.80, 1.0, 1.0], 0.1, 2.0);

    MeshAsset::finish_with_meta(
        "holo_terminal",
        "scifi",
        "Command console projecting a rotating holographic planet",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![desk.finish(), globe.finish()],
        Some(spin_z_anim(1, 3.0)),
        0.92,
    )
}

pub fn builtin_power_battery() -> MeshAsset {
    single_part_mesh(
        "power_battery",
        "scifi",
        "Hexagonal fusion battery cell pickup with glowing charge bars",
        0.38,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.34, 0.11, 0.11, 6, [0.22, 0.25, 0.30, 1.0], 0.35, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.08, 0.26, 0.115, 0.115, 6, [0.20, 0.95, 0.55, 1.0], 0.15, 2.2);
            pb.add_frustum_z([0.0, 0.0], 0.34, 0.38, 0.05, 0.05, 6, [0.75, 0.78, 0.82, 1.0], 0.20, 0.0);
        },
    )
}

pub fn builtin_medkit_case() -> MeshAsset {
    single_part_mesh(
        "medkit_case",
        "scifi",
        "Emergency first-aid medical supply case with red cross emblem",
        0.26,
        |pb| {
            pb.add_box([-0.18, -0.14, 0.0], [0.18, 0.14, 0.12], [0.90, 0.92, 0.94, 1.0], 0.30, 0.0);
            pb.add_box([-0.08, -0.025, 0.12], [0.08, 0.025, 0.135], [0.88, 0.16, 0.16, 1.0], 0.35, 0.3);
            pb.add_box([-0.025, -0.08, 0.12], [0.025, 0.08, 0.135], [0.88, 0.16, 0.16, 1.0], 0.35, 0.3);
        },
    )
}

pub fn builtin_keycard_badge() -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("card", None, [0.0, 0.0, 0.25], QUAT_IDENTITY, [1.0; 3])];
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.01, -0.08, -0.12], [0.01, 0.08, 0.12], [0.12, 0.58, 0.95, 1.0], 0.20, 1.1);
    pb.add_box([-0.012, -0.06, 0.04], [0.012, 0.06, 0.09], [0.95, 0.80, 0.20, 1.0], 0.18, 1.6);
    MeshAsset::finish_with_meta(
        "keycard_badge",
        "scifi",
        "Spinning security clearance keycard pickup",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Some(spin_z_anim(0, 2.2)),
        0.34,
    )
}

// --- 9..15: ARCHITECTURAL & STRUCTURAL ---

pub fn builtin_column_pillar() -> MeshAsset {
    single_part_mesh(
        "column_pillar",
        "architectural",
        "Fluted classical cylindrical Doric column with plinth and capital",
        1.38,
        |pb| {
            pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 0.10], [0.74, 0.73, 0.70, 1.0], 0.45, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.10, 1.26, 0.16, 0.14, 14, [0.84, 0.83, 0.80, 1.0], 0.35, 0.0);
            pb.add_box([-0.22, -0.22, 1.26], [0.22, 0.22, 1.38], [0.74, 0.73, 0.70, 1.0], 0.45, 0.0);
        },
    )
}

pub fn builtin_stone_archway() -> MeshAsset {
    single_part_mesh(
        "stone_archway",
        "architectural",
        "Masonry portal archway frame with keystone lintel",
        1.28,
        |pb| {
            pb.add_box([-0.12, -0.44, 0.0], [0.12, -0.28, 1.05], [0.55, 0.54, 0.52, 1.0], 0.75, 0.0);
            pb.add_box([-0.12, 0.28, 0.0], [0.12, 0.44, 1.05], [0.55, 0.54, 0.52, 1.0], 0.75, 0.0);
            pb.add_box([-0.14, -0.48, 1.05], [0.14, 0.48, 1.24], [0.60, 0.58, 0.55, 1.0], 0.72, 0.0);
            pb.add_box([-0.16, -0.10, 1.02], [0.16, 0.10, 1.28], [0.68, 0.65, 0.60, 1.0], 0.68, 0.0);
        },
    )
}

pub fn builtin_spiral_pedestal() -> MeshAsset {
    single_part_mesh(
        "spiral_pedestal",
        "architectural",
        "Stepped octagonal marble display pedestal",
        0.58,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.08, 0.24, 0.22, 8, [0.82, 0.83, 0.86, 1.0], 0.20, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.08, 0.50, 0.15, 0.15, 8, [0.88, 0.89, 0.92, 1.0], 0.16, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.50, 0.58, 0.20, 0.20, 8, [0.85, 0.72, 0.28, 1.0], 0.22, 0.0);
        },
    )
}

pub fn builtin_security_door() -> MeshAsset {
    single_part_mesh(
        "security_door",
        "architectural",
        "Armored steel bulkhead blast door with view window",
        1.12,
        |pb| {
            pb.add_box([-0.05, -0.32, 0.0], [0.05, 0.32, 1.12], [0.36, 0.39, 0.44, 1.0], 0.38, 0.0);
            pb.add_box([-0.06, -0.14, 0.68], [0.06, 0.14, 0.88], [0.40, 0.78, 0.88, 1.0], 0.08, 0.4);
            pb.add_box([-0.065, 0.18, 0.48], [0.065, 0.26, 0.58], [0.92, 0.68, 0.12, 1.0], 0.40, 0.0);
        },
    )
}

pub fn builtin_wall_sconce() -> MeshAsset {
    single_part_mesh(
        "wall_sconce",
        "architectural",
        "Architectural brass & frosted-glass wall light fixture",
        0.34,
        |pb| {
            pb.add_box([-0.06, -0.08, 0.0], [0.0, 0.08, 0.24], [0.78, 0.62, 0.24, 1.0], 0.25, 0.0);
            pb.add_frustum_z([0.06, 0.0], 0.06, 0.32, 0.05, 0.10, 10, [1.0, 0.94, 0.78, 1.0], 0.20, 2.8);
        },
    )
}

pub fn builtin_street_lamp() -> MeshAsset {
    single_part_mesh(
        "street_lamp",
        "architectural",
        "Cast-iron courtyard lamp post with warm glowing lantern",
        1.32,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.14, 0.14, 0.09, 10, [0.16, 0.17, 0.19, 1.0], 0.55, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.14, 1.06, 0.04, 0.035, 10, [0.18, 0.19, 0.22, 1.0], 0.50, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 1.16], 0.11, 8, 12, [1.0, 0.92, 0.70, 1.0], 0.15, 3.0);
            pb.add_frustum_z([0.0, 0.0], 1.24, 1.32, 0.13, 0.01, 10, [0.16, 0.17, 0.19, 1.0], 0.50, 0.0);
        },
    )
}

pub fn builtin_fountain_basin() -> MeshAsset {
    single_part_mesh(
        "fountain_basin",
        "architectural",
        "Octagonal stone courtyard water fountain with tiered basin",
        0.84,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.26, 0.46, 0.48, 8, [0.68, 0.69, 0.71, 1.0], 0.55, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.22, 0.25, 0.42, 0.42, 8, [0.24, 0.65, 0.85, 1.0], 0.04, 0.3);
            pb.add_frustum_z([0.0, 0.0], 0.25, 0.62, 0.10, 0.08, 8, [0.72, 0.73, 0.75, 1.0], 0.50, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.62, 0.72, 0.22, 0.25, 8, [0.74, 0.75, 0.77, 1.0], 0.50, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 0.78], 0.06, 6, 8, [0.55, 0.88, 1.0, 1.0], 0.05, 1.2);
        },
    )
}

// --- 16..22: INDUSTRIAL & WAREHOUSE ---

pub fn builtin_cargo_crate() -> MeshAsset {
    single_part_mesh(
        "cargo_crate",
        "industrial",
        "Industrial reinforced cargo crate with hazard trim",
        0.50,
        |pb| {
            pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 0.44], [0.36, 0.40, 0.44, 1.0], 0.55, 0.0);
            pb.add_box([-0.24, -0.24, 0.0], [0.24, 0.24, 0.05], [0.18, 0.20, 0.23, 1.0], 0.40, 0.0);
            pb.add_box([-0.24, -0.24, 0.39], [0.24, 0.24, 0.44], [0.88, 0.62, 0.12, 1.0], 0.45, 0.0);
        },
    )
}

pub fn builtin_wooden_pallet() -> MeshAsset {
    single_part_mesh(
        "wooden_pallet",
        "industrial",
        "Standard slatted warehouse timber shipping pallet",
        0.10,
        |pb| {
            for y in [-0.26f32, 0.0, 0.26] {
                pb.add_box([-0.32, y - 0.03, 0.0], [0.32, y + 0.03, 0.06], [0.52, 0.36, 0.20, 1.0], 0.78, 0.0);
            }
            for x in [-0.26f32, -0.13, 0.0, 0.13, 0.26] {
                pb.add_box([x - 0.045, -0.30, 0.06], [x + 0.045, 0.30, 0.085], [0.58, 0.41, 0.23, 1.0], 0.75, 0.0);
            }
        },
    )
}

pub fn builtin_oil_drum() -> MeshAsset {
    single_part_mesh(
        "oil_drum",
        "industrial",
        "Ribbed 55-gallon blue steel industrial drum",
        0.52,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.52, 0.16, 0.16, 14, [0.16, 0.38, 0.66, 1.0], 0.38, 0.0);
            pb.add_torus_z([0.0, 0.0, 0.17], 0.16, 0.012, 14, 5, [0.22, 0.46, 0.76, 1.0], 0.32, 0.0);
            pb.add_torus_z([0.0, 0.0, 0.35], 0.16, 0.012, 14, 5, [0.22, 0.46, 0.76, 1.0], 0.32, 0.0);
        },
    )
}

pub fn builtin_explosive_barrel() -> MeshAsset {
    single_part_mesh(
        "explosive_barrel",
        "industrial",
        "Red volatile fuel drum with yellow hazard stripe",
        0.52,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.52, 0.16, 0.16, 14, [0.78, 0.14, 0.12, 1.0], 0.40, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.20, 0.32, 0.164, 0.164, 14, [0.92, 0.72, 0.12, 1.0], 0.42, 0.0);
        },
    )
}

pub fn builtin_traffic_cone() -> MeshAsset {
    single_part_mesh(
        "traffic_cone",
        "industrial",
        "High-visibility orange safety traffic cone with reflective collar",
        0.38,
        |pb| {
            pb.add_box([-0.14, -0.14, 0.0], [0.14, 0.14, 0.03], [0.16, 0.16, 0.18, 1.0], 0.80, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.03, 0.38, 0.11, 0.025, 12, [0.96, 0.38, 0.06, 1.0], 0.48, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.18, 0.26, 0.075, 0.056, 12, [0.95, 0.96, 0.98, 1.0], 0.25, 0.2);
        },
    )
}

pub fn builtin_forklift_cart() -> MeshAsset {
    single_part_mesh(
        "forklift_cart",
        "industrial",
        "Wheeled yellow warehouse pallet jack & utility forklift cart",
        0.74,
        |pb| {
            pb.add_box([-0.24, -0.20, 0.08], [0.10, 0.20, 0.44], [0.90, 0.66, 0.10, 1.0], 0.38, 0.0);
            pb.add_box([0.10, -0.16, 0.04], [0.44, -0.08, 0.08], [0.22, 0.24, 0.27, 1.0], 0.45, 0.0);
            pb.add_box([0.10, 0.08, 0.04], [0.44, 0.16, 0.08], [0.22, 0.24, 0.27, 1.0], 0.45, 0.0);
            pb.add_box([0.06, -0.18, 0.08], [0.10, 0.18, 0.74], [0.18, 0.20, 0.22, 1.0], 0.40, 0.0);
            for &(wx, wy) in &[(-0.18f32, -0.22f32), (-0.18, 0.20), (0.04, -0.22), (0.04, 0.20)] {
                pb.add_box([wx - 0.06, wy, 0.0], [wx + 0.06, wy + 0.03, 0.12], [0.12, 0.12, 0.14, 1.0], 0.85, 0.0);
            }
        },
    )
}

pub fn builtin_pipe_valve_assembly() -> MeshAsset {
    single_part_mesh(
        "pipe_valve_assembly",
        "industrial",
        "Flanged pressure pipe standpipe with red wheel valve",
        0.82,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.82, 0.07, 0.07, 12, [0.48, 0.52, 0.56, 1.0], 0.34, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.38, 0.44, 0.11, 0.11, 12, [0.34, 0.37, 0.40, 1.0], 0.40, 0.0);
            pb.add_cylinder_x(0.0, 0.18, 0.0, 0.52, 0.025, 8, [0.35, 0.38, 0.42, 1.0], 0.35, 0.0);
            pb.add_box([0.17, -0.12, 0.40], [0.20, 0.12, 0.64], [0.82, 0.14, 0.12, 1.0], 0.35, 0.0);
        },
    )
}

// --- 23..28: OFFICE, MODERN & LIMINAL / BACKROOMS ---

pub fn builtin_office_chair() -> MeshAsset {
    single_part_mesh(
        "office_chair",
        "office",
        "Ergonomic swivel office task chair on 5-caster star base",
        0.56,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.06, 0.20, 0.04, 5, [0.16, 0.17, 0.19, 1.0], 0.45, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.06, 0.26, 0.025, 0.025, 8, [0.65, 0.68, 0.72, 1.0], 0.22, 0.0);
            pb.add_box([-0.14, -0.15, 0.26], [0.14, 0.15, 0.31], [0.18, 0.22, 0.28, 1.0], 0.78, 0.0);
            pb.add_box([-0.15, -0.14, 0.31], [-0.11, 0.14, 0.56], [0.18, 0.22, 0.28, 1.0], 0.78, 0.0);
        },
    )
}

pub fn builtin_wood_desk() -> MeshAsset {
    single_part_mesh(
        "wood_desk",
        "office",
        "Executive walnut desk with side drawers and widescreen monitor",
        0.64,
        |pb| {
            pb.add_box([-0.24, -0.44, 0.36], [0.24, 0.44, 0.40], [0.42, 0.26, 0.14, 1.0], 0.35, 0.0);
            pb.add_box([-0.22, -0.42, 0.0], [0.22, -0.22, 0.36], [0.34, 0.20, 0.10, 1.0], 0.42, 0.0);
            pb.add_box([-0.22, 0.38, 0.0], [0.22, 0.42, 0.36], [0.20, 0.22, 0.24, 1.0], 0.40, 0.0);
            pb.add_box([-0.06, -0.18, 0.44], [-0.03, 0.18, 0.64], [0.12, 0.14, 0.16, 1.0], 0.30, 0.0);
            pb.add_box([-0.028, -0.16, 0.46], [-0.022, 0.16, 0.62], [0.22, 0.72, 0.95, 1.0], 0.12, 1.4);
        },
    )
}

pub fn builtin_filing_cabinet() -> MeshAsset {
    single_part_mesh(
        "filing_cabinet",
        "office",
        "Four-drawer beige steel office filing cabinet",
        0.82,
        |pb| {
            pb.add_box([-0.18, -0.15, 0.0], [0.18, 0.15, 0.82], [0.66, 0.65, 0.58, 1.0], 0.48, 0.0);
            for i in 0..4 {
                let z0 = 0.04 + i as f32 * 0.195;
                pb.add_box([0.18, -0.12, z0], [0.195, 0.12, z0 + 0.16], [0.58, 0.57, 0.50, 1.0], 0.45, 0.0);
                pb.add_box([0.195, -0.04, z0 + 0.08], [0.21, 0.04, z0 + 0.11], [0.78, 0.80, 0.82, 1.0], 0.20, 0.0);
            }
        },
    )
}

pub fn builtin_vhs_camcorder() -> MeshAsset {
    single_part_mesh(
        "vhs_camcorder",
        "liminal",
        "Found-footage VHS tape camcorder with glass telephoto lens and red REC LED",
        0.24,
        |pb| {
            pb.add_box([-0.16, -0.06, 0.0], [0.12, 0.06, 0.16], [0.15, 0.16, 0.18, 1.0], 0.50, 0.0);
            pb.add_cylinder_x(0.12, 0.24, 0.0, 0.09, 0.048, 12, [0.10, 0.11, 0.13, 1.0], 0.30, 0.0);
            pb.add_uv_sphere([0.235, 0.0, 0.09], 0.038, 6, 10, [0.25, 0.55, 0.75, 1.0], 0.05, 0.3);
            pb.add_uv_sphere([0.12, 0.045, 0.14], 0.012, 5, 6, [1.0, 0.12, 0.08, 1.0], 0.1, 3.0);
        },
    )
}

pub fn builtin_crt_television() -> MeshAsset {
    single_part_mesh(
        "crt_television",
        "liminal",
        "Vintage 4:3 CRT television emitting eerie static phosphor glow",
        0.44,
        |pb| {
            pb.add_box([-0.18, -0.22, 0.0], [0.16, 0.22, 0.38], [0.22, 0.21, 0.19, 1.0], 0.60, 0.0);
            pb.add_box([0.16, -0.17, 0.05], [0.175, 0.17, 0.33], [0.58, 0.74, 0.82, 1.0], 0.12, 1.8);
        },
    )
}

pub fn builtin_wet_floor_sign() -> MeshAsset {
    single_part_mesh(
        "wet_floor_sign",
        "liminal",
        "Yellow folding A-frame janitor caution sign",
        0.42,
        |pb| {
            pb.add_box([-0.10, -0.11, 0.0], [-0.04, 0.11, 0.42], [0.95, 0.78, 0.10, 1.0], 0.42, 0.0);
            pb.add_box([0.04, -0.11, 0.0], [0.10, 0.11, 0.42], [0.95, 0.78, 0.10, 1.0], 0.42, 0.0);
            pb.add_box([-0.10, -0.11, 0.38], [0.10, 0.11, 0.42], [0.95, 0.78, 0.10, 1.0], 0.42, 0.0);
        },
    )
}

// --- 29..34: FANTASY, DUNGEON & ADVENTURE ---

pub fn builtin_obelisk_core() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("plinth", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("crystal", Some(0), [0.0, 0.0, 0.58], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut plinth = PartBuilder::new(0);
    plinth.add_frustum_z([0.0, 0.0], 0.0, 0.14, 0.24, 0.20, 8, [0.18, 0.19, 0.22, 1.0], 0.35, 0.0);
    plinth.add_frustum_z([0.0, 0.0], 0.14, 0.26, 0.17, 0.14, 8, [0.28, 0.30, 0.35, 1.0], 0.25, 0.0);

    let mut crystal = PartBuilder::new(1);
    crystal.add_frustum_z([0.0, 0.0], -0.22, 0.0, 0.01, 0.13, 6, [1.0, 0.78, 0.22, 1.0], 0.10, 2.6);
    crystal.add_frustum_z([0.0, 0.0], 0.0, 0.26, 0.13, 0.01, 6, [1.0, 0.78, 0.22, 1.0], 0.10, 2.6);
    crystal.add_torus_z([0.0, 0.0, 0.0], 0.20, 0.016, 12, 5, [0.85, 0.90, 0.96, 1.0], 0.15, 0.4);

    MeshAsset::finish_with_meta(
        "obelisk_core",
        "fantasy",
        "Rotating floating golden energy crystal obelisk",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![plinth.finish(), crystal.finish()],
        Some(spin_z_anim(1, 4.0)),
        0.98,
    )
}

pub fn builtin_treasure_chest() -> MeshAsset {
    single_part_mesh(
        "treasure_chest",
        "fantasy",
        "Iron-banded oak treasure chest with gilded clasp",
        0.44,
        |pb| {
            pb.add_box([-0.18, -0.28, 0.0], [0.18, 0.28, 0.26], [0.44, 0.26, 0.12, 1.0], 0.55, 0.0);
            pb.add_cylinder_x(-0.28, 0.28, 0.0, 0.26, 0.17, 10, [0.48, 0.29, 0.14, 1.0], 0.50, 0.0);
            pb.add_box([-0.19, -0.22, 0.0], [0.19, -0.17, 0.36], [0.22, 0.23, 0.26, 1.0], 0.40, 0.0);
            pb.add_box([-0.19, 0.17, 0.0], [0.19, 0.22, 0.36], [0.22, 0.23, 0.26, 1.0], 0.40, 0.0);
            pb.add_box([0.18, -0.04, 0.20], [0.21, 0.04, 0.30], [0.92, 0.76, 0.22, 1.0], 0.18, 0.2);
        },
    )
}

pub fn builtin_wall_torch() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("bracket", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("flame", Some(0), [0.0, 0.0, 0.34], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut br = PartBuilder::new(0);
    br.add_frustum_z([0.0, 0.0], 0.0, 0.32, 0.025, 0.045, 8, [0.36, 0.22, 0.12, 1.0], 0.70, 0.0);
    br.add_frustum_z([0.0, 0.0], 0.28, 0.34, 0.055, 0.065, 8, [0.20, 0.20, 0.22, 1.0], 0.50, 0.0);

    let mut fl = PartBuilder::new(1);
    fl.add_frustum_z([0.0, 0.0], 0.0, 0.16, 0.055, 0.005, 8, [1.0, 0.55, 0.08, 1.0], 0.1, 3.4);

    let anim = AnimationClip {
        name: String::new(),
        duration: 0.8,
        channels: vec![AnimChannel {
        interpolation: Interpolation::Linear,
            node_idx: 1,
            times: vec![0.0, 0.25, 0.55, 0.8],
            values: ChannelValues::Scale(vec![
                [1.0, 1.0, 1.0],
                [1.12, 0.92, 1.18],
                [0.90, 1.10, 0.88],
                [1.0, 1.0, 1.0],
            ]),
        }],
    };
    MeshAsset::finish_with_meta(
        "wall_torch",
        "fantasy",
        "Flickering medieval iron torch sconce",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![br.finish(), fl.finish()],
        Some(anim),
        0.50,
    )
}

pub fn builtin_crystal_cluster() -> MeshAsset {
    single_part_mesh(
        "crystal_cluster",
        "fantasy",
        "Luminescent amethyst & cyan cavern crystal spires",
        0.66,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.66, 0.10, 0.01, 6, [0.68, 0.24, 1.0, 1.0], 0.08, 2.4);
            pb.add_frustum_z([0.11, 0.06], 0.0, 0.46, 0.07, 0.01, 6, [0.24, 0.85, 1.0, 1.0], 0.08, 2.2);
            pb.add_frustum_z([-0.10, 0.08], 0.0, 0.40, 0.065, 0.01, 6, [0.76, 0.32, 1.0, 1.0], 0.08, 2.2);
            pb.add_frustum_z([0.04, -0.11], 0.0, 0.36, 0.06, 0.01, 6, [0.35, 0.75, 1.0, 1.0], 0.08, 2.0);
        },
    )
}

pub fn builtin_ancient_altar() -> MeshAsset {
    single_part_mesh(
        "ancient_altar",
        "fantasy",
        "Carved sandstone sanctuary altar with golden chalice",
        0.64,
        |pb| {
            pb.add_box([-0.24, -0.40, 0.0], [0.24, 0.40, 0.10], [0.62, 0.54, 0.40, 1.0], 0.78, 0.0);
            pb.add_box([-0.18, -0.32, 0.10], [0.18, 0.32, 0.44], [0.68, 0.59, 0.44, 1.0], 0.75, 0.0);
            pb.add_box([-0.26, -0.42, 0.44], [0.26, 0.42, 0.50], [0.72, 0.63, 0.47, 1.0], 0.70, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.50, 0.64, 0.04, 0.07, 10, [0.95, 0.78, 0.22, 1.0], 0.16, 0.5);
        },
    )
}

pub fn builtin_sword_in_stone() -> MeshAsset {
    single_part_mesh(
        "sword_in_stone",
        "fantasy",
        "Gilded broadsword embedded in an ancient mossy boulder",
        0.86,
        |pb| {
            pb.add_uv_sphere([0.0, 0.0, 0.18], 0.24, 7, 9, [0.44, 0.46, 0.45, 1.0], 0.85, 0.0);
            pb.add_box([-0.015, -0.04, 0.24], [0.015, 0.04, 0.66], [0.85, 0.88, 0.94, 1.0], 0.16, 0.2);
            pb.add_box([-0.025, -0.14, 0.66], [0.025, 0.14, 0.70], [0.92, 0.74, 0.22, 1.0], 0.20, 0.3);
            pb.add_frustum_z([0.0, 0.0], 0.70, 0.84, 0.022, 0.022, 8, [0.38, 0.20, 0.12, 1.0], 0.55, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 0.86], 0.035, 6, 8, [0.92, 0.74, 0.22, 1.0], 0.18, 0.4);
        },
    )
}

// --- 35..40: NATURE, COURTYARD & CHARACTERS / PAWNS ---

pub fn builtin_pine_tree() -> MeshAsset {
    single_part_mesh(
        "pine_tree",
        "nature",
        "Layered evergreen courtyard pine tree",
        1.45,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.36, 0.08, 0.06, 8, [0.38, 0.24, 0.14, 1.0], 0.88, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.28, 0.78, 0.36, 0.08, 10, [0.14, 0.38, 0.16, 1.0], 0.85, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.62, 1.12, 0.28, 0.06, 10, [0.16, 0.44, 0.18, 1.0], 0.85, 0.0);
            pb.add_frustum_z([0.0, 0.0], 0.96, 1.45, 0.20, 0.01, 10, [0.20, 0.50, 0.20, 1.0], 0.85, 0.0);
        },
    )
}

pub fn builtin_potted_plant() -> MeshAsset {
    single_part_mesh(
        "potted_plant",
        "nature",
        "Terracotta planter pot with lush botanical shrub",
        0.62,
        |pb| {
            pb.add_frustum_z([0.0, 0.0], 0.0, 0.26, 0.12, 0.17, 10, [0.68, 0.34, 0.20, 1.0], 0.65, 0.0);
            pb.add_uv_sphere([0.0, 0.0, 0.42], 0.18, 8, 10, [0.20, 0.52, 0.20, 1.0], 0.82, 0.0);
            pb.add_uv_sphere([0.08, 0.06, 0.52], 0.11, 6, 8, [0.24, 0.58, 0.22, 1.0], 0.80, 0.0);
        },
    )
}

pub fn builtin_boulder_rock() -> MeshAsset {
    single_part_mesh(
        "boulder_rock",
        "nature",
        "Faceted granite courtyard boulder",
        0.48,
        |pb| {
            pb.add_uv_sphere([0.0, 0.0, 0.22], 0.24, 5, 7, [0.46, 0.47, 0.49, 1.0], 0.88, 0.0);
            pb.add_uv_sphere([0.14, 0.08, 0.14], 0.15, 5, 6, [0.40, 0.42, 0.43, 1.0], 0.90, 0.0);
        },
    )
}

pub fn builtin_sentinel_construct() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("torso", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("head", Some(0), [0.0, 0.0, 0.88], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut torso = PartBuilder::new(0);
    torso.add_box([-0.09, -0.14, 0.0], [0.09, -0.04, 0.50], [0.12, 0.12, 0.15, 1.0], 0.65, 0.0);
    torso.add_box([-0.09, 0.04, 0.0], [0.09, 0.14, 0.50], [0.12, 0.12, 0.15, 1.0], 0.65, 0.0);
    torso.add_box([-0.12, -0.18, 0.48], [0.12, 0.18, 0.88], [0.16, 0.15, 0.18, 1.0], 0.58, 0.0);

    let mut head = PartBuilder::new(1);
    head.add_uv_sphere([0.0, 0.0, 0.09], 0.10, 8, 10, [0.18, 0.18, 0.22, 1.0], 0.45, 0.0);
    head.add_box([0.07, -0.07, 0.06], [0.12, 0.07, 0.11], [1.0, 0.18, 0.08, 1.0], 0.10, 2.9);

    let anim = AnimationClip {
        name: String::new(),
        duration: 2.4,
        channels: vec![AnimChannel {
        interpolation: Interpolation::Linear,
            node_idx: 1,
            times: vec![0.0, 0.8, 1.6, 2.4],
            values: ChannelValues::Rotation(vec![
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.35),
                quat_from_axis_angle([0.0, 0.0, 1.0], -0.35),
                quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
            ]),
        }],
    };
    MeshAsset::finish_with_meta(
        "sentinel_construct",
        "characters",
        "Animated stalking sentinel entity with crimson optic visor",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![torso.finish(), head.finish()],
        Some(anim),
        1.05,
    )
}

pub fn builtin_security_bot() -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("wheel_base", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("dome_head", Some(0), [0.0, 0.0, 0.46], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut base = PartBuilder::new(0);
    base.add_uv_sphere([0.0, 0.0, 0.18], 0.18, 8, 12, [0.28, 0.32, 0.38, 1.0], 0.40, 0.0);
    base.add_frustum_z([0.0, 0.0], 0.26, 0.46, 0.19, 0.16, 12, [0.85, 0.88, 0.92, 1.0], 0.25, 0.0);

    let mut dome = PartBuilder::new(1);
    dome.add_uv_sphere([0.0, 0.0, 0.04], 0.15, 8, 12, [0.90, 0.92, 0.96, 1.0], 0.22, 0.0);
    dome.add_uv_sphere([0.13, 0.0, 0.06], 0.045, 6, 8, [0.18, 0.85, 1.0, 1.0], 0.08, 2.4);

    MeshAsset::finish_with_meta(
        "security_bot",
        "characters",
        "Animated patrolling astromech-style spherical security robot",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![base.finish(), dome.finish()],
        Some(spin_z_anim(1, 3.2)),
        0.66,
    )
}

pub fn builtin_mannequin_pawn() -> MeshAsset {
    single_part_mesh(
        "mannequin_pawn",
        "characters",
        "Unreal-style 1.80m (0.90 cell) articulated scale-reference humanoid mannequin",
        0.90,
        |pb| {
            // Legs
            pb.add_frustum_z([0.0, -0.07], 0.0, 0.44, 0.045, 0.055, 8, [0.76, 0.79, 0.84, 1.0], 0.30, 0.0);
            pb.add_frustum_z([0.0, 0.07], 0.0, 0.44, 0.045, 0.055, 8, [0.76, 0.79, 0.84, 1.0], 0.30, 0.0);
            // Pelvis & Torso with orange accent chest stripe
            pb.add_box([-0.07, -0.13, 0.44], [0.07, 0.13, 0.72], [0.82, 0.85, 0.90, 1.0], 0.26, 0.0);
            pb.add_box([0.05, -0.10, 0.58], [0.08, 0.10, 0.66], [0.95, 0.52, 0.12, 1.0], 0.25, 0.4);
            // Arms
            pb.add_frustum_z([0.0, -0.18], 0.40, 0.70, 0.035, 0.042, 8, [0.74, 0.77, 0.82, 1.0], 0.30, 0.0);
            pb.add_frustum_z([0.0, 0.18], 0.40, 0.70, 0.035, 0.042, 8, [0.74, 0.77, 0.82, 1.0], 0.30, 0.0);
            // Head
            pb.add_uv_sphere([0.0, 0.0, 0.81], 0.085, 8, 12, [0.88, 0.90, 0.94, 1.0], 0.22, 0.0);
            pb.add_box([0.06, -0.05, 0.80], [0.09, 0.05, 0.84], [0.15, 0.82, 1.0, 1.0], 0.10, 1.8);
        },
    )
}

/// Complete catalog of all 200 built-in Starter Content 3D `.glb` models (this base list plus the extended and mega catalogs, including 24 articulated NPCs & creatures).
pub fn builtin_mesh_catalog() -> Vec<MeshAsset> {
    let mut list = vec![
        // Sci-Fi & Robotics (8)
        builtin_survey_drone(),
        builtin_defense_turret(),
        builtin_energy_reactor(),
        builtin_cryo_pod(),
        builtin_holo_terminal(),
        builtin_power_battery(),
        builtin_medkit_case(),
        builtin_keycard_badge(),
        // Architectural & Structural (7)
        builtin_column_pillar(),
        builtin_stone_archway(),
        builtin_spiral_pedestal(),
        builtin_security_door(),
        builtin_wall_sconce(),
        builtin_street_lamp(),
        builtin_fountain_basin(),
        // Industrial & Warehouse (7)
        builtin_cargo_crate(),
        builtin_wooden_pallet(),
        builtin_oil_drum(),
        builtin_explosive_barrel(),
        builtin_traffic_cone(),
        builtin_forklift_cart(),
        builtin_pipe_valve_assembly(),
        // Office & Liminal / Backrooms (6)
        builtin_office_chair(),
        builtin_wood_desk(),
        builtin_filing_cabinet(),
        builtin_vhs_camcorder(),
        builtin_crt_television(),
        builtin_wet_floor_sign(),
        // Fantasy, Dungeon & Adventure (6)
        builtin_obelisk_core(),
        builtin_treasure_chest(),
        builtin_wall_torch(),
        builtin_crystal_cluster(),
        builtin_ancient_altar(),
        builtin_sword_in_stone(),
        // Nature & Characters / Pawns (6)
        builtin_pine_tree(),
        builtin_potted_plant(),
        builtin_boulder_rock(),
        builtin_sentinel_construct(),
        builtin_security_bot(),
        builtin_mannequin_pawn(),
    ];
    list.extend(crate::mesh_catalog_ext::extended_mesh_catalog());
    list.extend(crate::mesh_catalog_mega::mega_mesh_catalog());
    list
}
