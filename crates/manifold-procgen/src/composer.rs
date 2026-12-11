//! Procedural level recipe stitcher composing Euclidean and/or Non-Euclidean set pieces.

use crate::{euclidean, non_euclidean};
use manifold_core::builder::{AnchorKind, Piece, PieceFn, PieceParams, WorldBuilder};
use manifold_core::consts::{CEIL, decal, decor, flag, mat};
use manifold_core::rng::Rng;
use manifold_core::validate::{Report, validate, walk_distances};
use manifold_core::world::{
    ActorSpawnDef, EdgeKind, GeometryMode, LevelMeta, Light, Pose, SkySettings, World,
};
use serde::{Deserialize, Serialize};

/// Pre-configured procedural level archetype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelArchetype {
    /// Pure 3D Euclidean research facility with open-sky courtyard, halls, and offices.
    EuclideanFacility,
    /// Non-Euclidean Backrooms maze with cone pillars, Möbius loops, pocket rooms, and hyperbolic halls.
    LiminalBackrooms,
    /// Grand hybrid showcase combining an open-sky courtyard with impossible non-Euclidean chambers.
    HybridShowcase,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComposeConfig {
    pub archetype: LevelArchetype,
    pub depth_tier: u32,
    pub seed: u64,
}

impl Default for ComposeConfig {
    fn default() -> Self {
        Self {
            archetype: LevelArchetype::HybridShowcase,
            depth_tier: 1,
            seed: 2026,
        }
    }
}

/// A composed level that failed validation on every attempt.
#[derive(Clone, Debug)]
pub struct ComposeError {
    /// The world generated from `cfg.seed` (the first attempt).
    pub world: World,
    /// Validation report of that world.
    pub report: Report,
}

impl std::fmt::Display for ComposeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "procedural level failed validation after {COMPOSE_ATTEMPTS} attempts: {:?}",
            self.report.errors
        )
    }
}

impl std::error::Error for ComposeError {}

const COMPOSE_ATTEMPTS: u64 = 8;

/// Generate a complete procedural [`World`] from `cfg`, retrying with derived seeds until it
/// passes [`validate`]. Returns `Err` (with the first attempt and its report) if none does.
#[allow(clippy::result_large_err, reason = "public API; the error holds the failed World by value, built once per call")]
pub fn try_compose_level(cfg: &ComposeConfig) -> Result<World, ComposeError> {
    let mut first = None;
    for attempt in 0..COMPOSE_ATTEMPTS {
        let world = try_compose(cfg, cfg.seed.wrapping_add(attempt.wrapping_mul(7919)));
        let rep = validate(&world);
        if rep.ok() {
            return Ok(world);
        }
        if first.is_none() {
            first = Some((world, rep));
        }
    }
    let (world, report) = first.expect("at least one attempt");
    Err(ComposeError { world, report })
}

/// Generate a complete procedural [`World`] from `cfg`.
///
/// Best effort: if no attempt validates, the first (invalid) attempt is returned. Use
/// [`try_compose_level`] to detect that case.
pub fn compose_level(cfg: &ComposeConfig) -> World {
    try_compose_level(cfg).unwrap_or_else(|e| e.world)
}

fn try_compose(cfg: &ComposeConfig, seed: u64) -> World {
    let mut rng = Rng::new(seed);
    let mut b = WorldBuilder::new();
    let tier = cfg.depth_tier.clamp(1, 6);

    let (mode, name, floor_mat, wall_mat, ceil_mat, sky, fog_color, fog_density, light_color) =
        match cfg.archetype {
            LevelArchetype::EuclideanFacility => (
                // Note: port-to-port topological stitching across rooms of varying sizes can fold
                // corridors in abstract graph space unless laid out on a strict 2D grid, so for
                // `EuclideanFacility` we lay out a true 2D Euclidean floorplan below!
                GeometryMode::Euclidean,
                format!("Aether Euclidean Facility - Sector {tier}"),
                mat::WHITE_TILE,
                mat::PLASTER,
                mat::CEIL_TILE,
                SkySettings {
                    enabled: true,
                    ..SkySettings::default()
                },
                [0.06, 0.08, 0.11],
                0.022,
                [1.0, 0.98, 0.95],
            ),
            LevelArchetype::LiminalBackrooms => (
                GeometryMode::NonEuclidean,
                format!("Liminal Manifold - Tape {tier:02}"),
                mat::CARPET,
                mat::WALLPAPER,
                mat::CEIL_TILE,
                SkySettings {
                    enabled: false,
                    ..SkySettings::default()
                },
                [0.05, 0.045, 0.028],
                0.065,
                [1.0, 0.94, 0.78],
            ),
            LevelArchetype::HybridShowcase => (
                GeometryMode::Hybrid,
                format!("Manifold Showcase - Tier {tier}"),
                mat::CONCRETE,
                mat::BRICK,
                mat::CEIL_TILE,
                SkySettings {
                    enabled: true,
                    ..SkySettings::default()
                },
                [0.04, 0.05, 0.07],
                0.032,
                [1.0, 0.96, 0.90],
            ),
        };

    if cfg.archetype == LevelArchetype::EuclideanFacility {
        return build_strict_euclidean_facility(
            b,
            &mut rng,
            seed,
            tier,
            name,
            sky,
            fog_color,
            fog_density,
            light_color,
        );
    }

    let recipe: Vec<PieceFn> = match cfg.archetype {
        LevelArchetype::LiminalBackrooms => {
            let mut list: Vec<PieceFn> = vec![
                euclidean::open_office,
                non_euclidean::cone_room,
                non_euclidean::mobius_corridor,
                non_euclidean::pocket_kiosk,
            ];
            if tier >= 2 {
                list.push(non_euclidean::hyperbolic_hall);
                list.push(non_euclidean::asymmetric_bypass);
            }
            if tier >= 3 {
                list.push(non_euclidean::endless_ramp);
                list.push(non_euclidean::loop_corridor);
            }
            list
        }
        LevelArchetype::HybridShowcase | LevelArchetype::EuclideanFacility => vec![
            euclidean::courtyard_arena,
            non_euclidean::cone_room,
            non_euclidean::pocket_kiosk,
            non_euclidean::mobius_corridor,
            non_euclidean::hyperbolic_hall,
        ],
    };

    let mut pieces: Vec<Piece> = Vec::with_capacity(recipe.len());
    for (zone_idx, gen_fn) in recipe.iter().enumerate() {
        let params = PieceParams {
            size: (tier + 1).clamp(2, 4),
            twist: (0.35 + 0.15 * tier as f32).clamp(0.0, 1.0),
            zone: zone_idx as u8,
            floor_mat,
            wall_mat,
            ceil_mat,
            ceil: CEIL,
        };
        pieces.push(gen_fn(&mut b, &mut rng, &params));
    }

    // Stitch pieces together into a connected manifold via a spanning tree over their ports,
    // plus extra non-Euclidean cross-links.
    let mut used_ports: Vec<Vec<bool>> = pieces
        .iter()
        .map(|p| vec![false; p.ports.len()])
        .collect();

    for i in 1..pieces.len() {
        let mut prev = rng.below(i);
        if first_free_port(&used_ports[prev]).is_none() {
            // The chosen parent is out of ports: pick among earlier pieces that still have one
            // (at least one always does, since every piece exposes two or more ports).
            let open: Vec<usize> = (0..i)
                .filter(|&p| first_free_port(&used_ports[p]).is_some())
                .collect();
            if !open.is_empty() {
                prev = open[rng.below(open.len())];
            }
        }
        if let (Some(pa_idx), Some(pb_idx)) = (
            first_free_port(&used_ports[prev]),
            first_free_port(&used_ports[i]),
        ) {
            used_ports[prev][pa_idx] = true;
            used_ports[i][pb_idx] = true;
            let pa = pieces[prev].ports[pa_idx];
            let pb = pieces[i].ports[pb_idx];
            b.link(pa.cell, pa.edge, pb.cell, pb.edge, EdgeKind::Door);
        }
    }

    // Extra twist shortcuts between unused ports.
    let mut remaining = Vec::new();
    for (pi, p) in pieces.iter().enumerate() {
        for (qi, &port) in p.ports.iter().enumerate() {
            if !used_ports[pi][qi] {
                remaining.push(port);
            }
        }
    }
    rng.shuffle(&mut remaining);
    while remaining.len() >= 3 {
        let a = remaining.pop().unwrap();
        let b_port = remaining.pop().unwrap();
        let flip = rng.chance(0.25);
        b.link_ex(a.cell, a.edge, b_port.cell, b_port.edge, EdgeKind::Door, flip, 0.0);
    }

    let spawn = pieces
        .first()
        .and_then(|p| {
            p.anchors
                .iter()
                .find(|a| a.kind == AnchorKind::Spawn)
                .map(|a| a.pose)
        })
        .unwrap_or_else(|| Pose::new(0, 0.5, 0.5, 0.0));

    // Pick exit on the farthest reachable unused port from spawn.
    let snap = b.snapshot();
    let dists = walk_distances(&snap, &[spawn.cell]);
    let exit_port = remaining
        .into_iter()
        .chain(
            pieces
                .last()
                .map(|p| p.ports.clone())
                .unwrap_or_default()
                .into_iter()
                .filter(|pt| !b.edge(pt.cell, pt.edge).linked()),
        )
        .filter(|pt| dists.get(pt.cell as usize).copied().unwrap_or(u32::MAX) != u32::MAX)
        .max_by_key(|pt| dists[pt.cell as usize]);

    let mut exits = Vec::new();
    if let Some(ep) = exit_port {
        b.set_kind(ep.cell, ep.edge, EdgeKind::Exit);
        b.set_decor(ep.cell, ep.edge, decor::EXIT_SIGN, 0);
        exits.push((ep.cell, ep.edge));
    }

    // Dress lights (flicker/dead in deep Backrooms tiers) and floor decals.
    let flicker_rate = if cfg.archetype == LevelArchetype::LiminalBackrooms {
        (0.10 + 0.05 * tier as f32).min(0.35)
    } else {
        0.04
    };
    for cid in 0..b.len() {
        if cid != spawn.cell && b.cell(cid).light == Light::On && rng.chance(flicker_rate) {
            b.cell_mut(cid).light = if rng.chance(0.65) {
                Light::Flicker
            } else {
                Light::Dead
            };
        }
        if rng.chance(0.08) && b.cell(cid).decal == decal::NONE {
            b.cell_mut(cid).decal = if rng.chance(0.5) {
                decal::PUDDLE
            } else {
                decal::STAIN
            };
            b.cell_mut(cid).decal_seed = rng.next_u32() as u8;
        }
    }
    b.cell_mut(spawn.cell).flags |= flag::NO_SPAWN;

    let mut showcases = Vec::new();
    for p in &pieces {
        for a in &p.anchors {
            if a.kind == AnchorKind::Showcase {
                showcases.push((format!("{}: {}", p.name, a.note), a.pose));
            }
        }
    }

    // Spawn starter 3D mesh & AI actors appropriate for the archetype.
    let mut actors = Vec::new();
    if pieces.len() >= 2 {
        let p1 = pieces[1].first;
        actors.push(ActorSpawnDef {
            id: "mascot_companion".into(),
            archetype: "animated_prop".into(),
            pose: Pose::new(p1, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            mesh_asset: Some("survey_drone".into()),
            audio_asset: None,
            tag: Some("interactable".into()),
            physics: Default::default(),
            pitch: 0.0,
            roll: 0.0,
            ..ActorSpawnDef::default()
        });
    }
    if cfg.archetype == LevelArchetype::LiminalBackrooms
        && let Some(last) = pieces.last()
    {
        actors.push(ActorSpawnDef {
            id: "stalker_01".into(),
            archetype: "stalker_ai".into(),
            pose: Pose::new(last.first, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            mesh_asset: Some("sentinel_construct".into()),
            audio_asset: None,
            tag: Some("hostile".into()),
            physics: Default::default(),
            pitch: 0.0,
            roll: 0.0,
            ..ActorSpawnDef::default()
        });
    }

    let meta = LevelMeta {
        name,
        seed,
        geometry_mode: mode,
        unit_meters: 2.0,
        theme: 0,
        spawn,
        exits,
        showcases,
        sky,
        fog_color,
        fog_density,
        light_color,
        actors,
        ..LevelMeta::default()
    };
    b.finish(meta)
}

#[allow(clippy::too_many_arguments)]
fn build_strict_euclidean_facility(
    mut b: WorldBuilder,
    rng: &mut Rng,
    seed: u64,
    tier: u32,
    name: String,
    sky: SkySettings,
    fog_color: [f32; 3],
    fog_density: f32,
    light_color: [f32; 3],
) -> World {
    // True global R^3 Euclidean multi-wing layout:
    // West Lobby (3x5) -> Central Open-Sky Courtyard (5x5) -> East Research Hall (5x5) + North Lab (5x3)
    let lobby = b.euclidean_room(
        3,
        5,
        0.0,
        CEIL,
        mat::WHITE_TILE,
        mat::PLASTER,
        mat::CEIL_TILE,
        false,
        2,
    );
    let court = b.euclidean_room(
        5,
        5,
        0.0,
        2.0,
        mat::COBBLESTONE,
        mat::CONCRETE,
        mat::SKY,
        true,
        0,
    );
    let hall = b.euclidean_room(
        5,
        5,
        0.0,
        CEIL + 0.25,
        mat::WHITE_TILE,
        mat::BRUSHED_STEEL,
        mat::CEIL_TILE,
        false,
        2,
    );
    let north_lab = b.euclidean_room(
        5,
        3,
        0.0,
        CEIL,
        mat::CONCRETE,
        mat::PLASTER,
        mat::CEIL_TILE,
        false,
        2,
    );

    // Connect strictly along geometrically aligned Euclidean seams:
    // Lobby East (x=3, y=0..5) <-> Courtyard West (x=0, y=0..5) at y=2 (door) and y=1,3 (windows)!
    b.link(lobby.at(2, 2), 0, court.at(0, 2), 2, EdgeKind::Arch);
    b.link(lobby.at(2, 1), 0, court.at(0, 1), 2, EdgeKind::Window);
    b.link(lobby.at(2, 3), 0, court.at(0, 3), 2, EdgeKind::Window);

    // Courtyard East <-> Research Hall West at y=1,2,3
    b.link(court.at(4, 2), 0, hall.at(0, 2), 2, EdgeKind::Wide);
    b.link(court.at(4, 1), 0, hall.at(0, 1), 2, EdgeKind::Window);
    b.link(court.at(4, 3), 0, hall.at(0, 3), 2, EdgeKind::Window);

    // Courtyard North <-> North Lab South at x=2
    b.link(court.at(2, 4), 1, north_lab.at(2, 0), 3, EdgeKind::Door);

    // Pillars & props
    for &(cx, cy) in &[(1u32, 1u32), (3, 1), (1, 3), (3, 3)] {
        b.pillar(court.at(cx, cy), 1);
        b.pillar(hall.at(cx, cy), 1);
    }
    b.cell_mut(north_lab.at(0, 2)).prop = manifold_core::consts::prop::TERMINAL;
    b.cell_mut(hall.at(2, 0)).prop = manifold_core::consts::prop::CRATES;
    if rng.chance(0.8) {
        b.cell_mut(court.at(2, 2)).decal = decal::PUDDLE;
    }

    // Mirror accent panel on north wall of lobby so players immediately see ray-traced reflections!
    b.cell_mut(lobby.at(1, 4)).wall_mat = mat::MIRROR;

    // Exit at East end of Research Hall
    let exit_cell = hall.at(4, 2);
    b.set_kind(exit_cell, 0, EdgeKind::Exit);
    b.set_decor(exit_cell, 0, decor::EXIT_SIGN, 0);

    let spawn = Pose::new(lobby.at(0, 2), 0.5, 0.5, 0.0);
    let showcases = vec![
        (
            "courtyard_vista".into(),
            Pose::new(court.at(0, 2), 0.4, 0.5, 0.05),
        ),
        (
            "research_hall".into(),
            Pose::new(hall.at(0, 2), 0.4, 0.5, 0.0),
        ),
        (
            "lobby_mirror".into(),
            Pose::new(lobby.at(1, 2), 0.5, 0.5, std::f32::consts::FRAC_PI_2),
        ),
    ];

    let actors = vec![
        ActorSpawnDef {
            id: "courtyard_drone".into(),
            archetype: "animated_prop".into(),
            pose: Pose::new(court.at(2, 2), 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            mesh_asset: Some("survey_drone".into()),
            audio_asset: None,
            tag: Some("interactable".into()),
            physics: Default::default(),
            pitch: 0.0,
            roll: 0.0,
            ..ActorSpawnDef::default()
        },
        ActorSpawnDef {
            id: "hall_artifact".into(),
            archetype: "animated_prop".into(),
            pose: Pose::new(hall.at(2, 2), 0.5, 0.5, 0.5),
            z_offset: 0.0,
            scale: 1.0,
            mesh_asset: Some("obelisk_core".into()),
            audio_asset: None,
            tag: Some("objective_beacon".into()),
            physics: Default::default(),
            pitch: 0.0,
            roll: 0.0,
            ..ActorSpawnDef::default()
        },
        ActorSpawnDef {
            id: format!("lab_crate_t{tier}"),
            archetype: "static_prop".into(),
            pose: Pose::new(north_lab.at(4, 1), 0.5, 0.5, 0.3),
            z_offset: 0.0,
            scale: 0.9,
            mesh_asset: Some("cargo_crate".into()),
            audio_asset: None,
            tag: None,
            physics: Default::default(),
            pitch: 0.0,
            roll: 0.0,
            ..ActorSpawnDef::default()
        },
    ];

    let meta = LevelMeta {
        name,
        seed,
        geometry_mode: GeometryMode::Euclidean,
        unit_meters: 2.0,
        theme: 0,
        spawn,
        exits: vec![(exit_cell, 0)],
        showcases,
        sky,
        fog_color,
        fog_density,
        light_color,
        actors,
        ..LevelMeta::default()
    };
    b.finish(meta)
}

fn first_free_port(used: &[bool]) -> Option<usize> {
    used.iter().position(|&u| !u)
}
