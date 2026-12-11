//! Non-Euclidean impossible-space set pieces: cone singularities, Möbius mirror loops,
//! cylindrical corridors, pocket kiosks (bigger on the inside), asymmetric bypasses,
//! endless ramps, and order-5 hyperbolic halls.

use manifold_core::builder::{
    Anchor, AnchorKind, Patch, Piece, PieceFn, PieceParams, Port, WorldBuilder,
};
use manifold_core::consts::decor;
use manifold_core::rng::Rng;
use manifold_core::world::{EdgeKind, Light, Plane, Pose};

pub fn pieces() -> Vec<(&'static str, PieceFn)> {
    vec![
        ("cone_room", cone_room),
        ("mobius_corridor", mobius_corridor),
        ("loop_corridor", loop_corridor),
        ("pocket_kiosk", pocket_kiosk),
        ("asymmetric_bypass", asymmetric_bypass),
        ("endless_ramp", endless_ramp),
        ("hyperbolic_hall", hyperbolic_hall),
    ]
}

/// Five (or, at high `twist`, six) quadrants meeting around a single central structural pillar
/// ("Five Right Turns"). Use [`cone_room_sheets`] to choose any count from 3 to 8.
pub fn cone_room(b: &mut WorldBuilder, rng: &mut Rng, params: &PieceParams) -> Piece {
    let sheets: usize = if params.twist > 0.75 && rng.chance(0.4) {
        6
    } else {
        5
    };
    cone_room_sheets(b, params, sheets)
}

/// `sheets` quadrants (clamped to `3..=8`) glued cyclically around one central pillar: 3 gives a
/// 270-degree cone (three right turns bring you back), 4 is ordinary flat space, 5 and more
/// give an excess angle.
pub fn cone_room_sheets(b: &mut WorldBuilder, params: &PieceParams, sheets: usize) -> Piece {
    params.apply(b);
    let sheets = sheets.clamp(3, 8);
    let arm = params.size.clamp(1, 3) + 1; // 2..=4 cells per quadrant side
    let first = b.len();

    // Build `sheets` quadrants of size `arm x arm`, glued cyclically around their SW corner (0, 0).
    let quadrants: Vec<Patch> = (0..sheets).map(|_| b.grid(arm, arm)).collect();
    for i in 0..sheets {
        let cur = &quadrants[i];
        let next = &quadrants[(i + 1) % sheets];
        // South edge (side 3) of `cur` meets West edge (side 2) of `next` around (0, 0)!
        // Along side 3 (W->E: i = 0..arm), cell (k, 0) edge 3 glues to cell (0, k) edge 2 of `next`.
        // Let's verify corner alignment:
        // In `cur` cell (k, 0), edge 3 runs from SW (k, 0) to SE (k+1, 0) (`f` goes 0 -> 1 away from origin).
        // In `next` cell (0, k), edge 2 runs from NW (0, k+1) to SW (0, k) (`f` goes 0 -> 1 TOWARD origin).
        // Under non-flipped gluing (`flip = false`), `f` maps to `1 - f`, so `f=0` (at radius k) maps to `1-0 = 1` (also at radius k)!
        // Therefore `link(cur.at(k, 0), 3, next.at(0, k), 2, Open)` aligns radial distance `k..k+1` EXACTLY!
        for k in 0..arm {
            b.link(cur.at(k, 0), 3, next.at(0, k), 2, EdgeKind::Open);
        }
    }

    // Place the central impossible pillar on the cone apex (`(0, 0)` corner 3 SW).
    b.pillar(quadrants[0].at(0, 0), 3);

    for q in &quadrants {
        for y in 0..arm {
            for x in 0..arm {
                if (x + y) % 2 == 1 {
                    b.cell_mut(q.at(x, y)).light = Light::On;
                }
            }
        }
    }

    let mut ports = Vec::new();
    for q in quadrants.iter().take(4.min(sheets)) {
        ports.push(Port {
            cell: q.at(arm - 1, arm - 1),
            edge: 0,
        });
    }

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(quadrants[0].at(arm - 1, 1.min(arm - 1)), 0.5, 0.5, std::f32::consts::PI),
            note: format!("{sheets}-sheeted cone room around central pillar"),
        },
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(quadrants[0].at(1.min(arm - 1), 1.min(arm - 1)), 0.45, 0.45, -2.35),
            note: format!("{sheets} right turns around central pillar required to return"),
        },
    ];

    Piece {
        name: "cone_room".into(),
        first,
        count: (sheets as u32) * arm * arm,
        ports,
        anchors,
    }
}

/// Orientation-reversing Möbius loop: walk down the hall and return to the start room mirror-flipped!
pub fn mobius_corridor(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let hall_len = (params.size.clamp(1, 6) + 3).max(4);
    let first = b.len();

    let hub = b.grid(3, 3);
    let hall = b.grid(hall_len, 1);

    // Hub east side middle `(2, 1)` -> hall west `(0, 0)` normal doorway.
    b.link(hub.at(2, 1), 0, hall.at(0, 0), 2, EdgeKind::Wide);
    // Hall east `(hall_len - 1, 0)` -> hub north `(1, 2)` WITH `flip = true` (mirror reversal!).
    b.link_ex(hall.at(hall_len - 1, 0), 0, hub.at(1, 2), 1, EdgeKind::Wide, true, 0.0);

    // Add asymmetric wall sign in the hub so the player sees it mirror-reversed after looping!
    b.set_decor(hub.at(0, 2), 1, decor::ROOM_PLAQUE, 4);
    b.set_decor(hub.at(0, 1), 2, decor::ARROW_RIGHT, 0);

    for cid in hub.cells().chain(hall.cells()) {
        if (cid - first).is_multiple_of(2) {
            b.cell_mut(cid).light = Light::On;
        }
    }

    let ports = vec![
        Port {
            cell: hub.at(0, 1),
            edge: 2,
        },
        Port {
            cell: hub.at(1, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(hub.at(1, 1), 0.5, 0.5, 0.0),
            note: "Hub feeding orientation-reversing Möbius corridor".into(),
        },
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(hub.at(1, 1), 0.3, 0.5, 0.0),
            note: "Looking down Möbius loop that flips left and right".into(),
        },
    ];

    Piece {
        name: "mobius_corridor".into(),
        first,
        count: 9 + hall_len,
        ports,
        anchors,
    }
}

/// Self-wrapping cylindrical corridor: look straight ahead to see your own back down an infinite hall.
pub fn loop_corridor(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let len = (params.size.clamp(1, 6) + 3).max(4);
    let first = b.len();
    let hall = b.grid(len, 1);

    // East end wraps straight back into West end!
    b.link(hall.at(len - 1, 0), 0, hall.at(0, 0), 2, EdgeKind::Open);

    for x in 0..len {
        if x % 2 == 0 {
            b.cell_mut(hall.at(x, 0)).light = Light::On;
        }
    }

    let ports = vec![
        Port {
            cell: hall.at(0, 0),
            edge: 3,
        },
        Port {
            cell: hall.at(len / 2, 0),
            edge: 1,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(hall.at(0, 0), 0.5, 0.5, 0.0),
            note: "Cylindrical loop corridor repeating to infinity".into(),
        },
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(hall.at(0, 0), 0.5, 0.5, 0.0),
            note: "Start inside cylindrical loop corridor".into(),
        },
    ];

    Piece {
        name: "loop_corridor".into(),
        first,
        count: len,
        ports,
        anchors,
    }
}

/// TARDIS-style 1-cell kiosk standing inside a 5x5 room whose door opens into a 5x3 pocket chamber.
pub fn pocket_kiosk(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let first = b.len();
    let outer = b.grid(5, 5);
    let inner = b.grid(5, 3);

    // Carve out the center cell `(2, 2)` of `outer` as a solid walled 1x1 exterior kiosk box!
    let center = outer.at(2, 2);
    b.unlink(center, 0);
    b.unlink(center, 1);
    b.unlink(center, 2);
    b.unlink(center, 3);
    // Keep `center` connected via a maintenance vent on its north wall so `validate` sees 0 disconnected cells,
    // while the south front of the kiosk (`outer.at(2, 1)` looking north at edge 1) opens directly into the huge `inner` 5x3 hall!
    b.link(outer.at(2, 3), 3, center, 1, EdgeKind::Vent);
    b.link(outer.at(2, 1), 1, inner.at(2, 0), 3, EdgeKind::Door);

    for y in 0..5 {
        for x in 0..5 {
            if (x + y) % 2 == 0 {
                b.cell_mut(outer.at(x, y)).light = Light::On;
            }
        }
    }
    for y in 0..3 {
        for x in 0..5 {
            if (x + y) % 2 == 0 {
                b.cell_mut(inner.at(x, y)).light = Light::On;
            }
        }
    }

    let ports = vec![
        Port {
            cell: outer.at(0, 2),
            edge: 2,
        },
        Port {
            cell: outer.at(4, 2),
            edge: 0,
        },
        Port {
            cell: outer.at(2, 4),
            edge: 1,
        },
        Port {
            cell: outer.at(2, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(outer.at(2, 0), 0.5, 0.5, std::f32::consts::FRAC_PI_2),
            note: "1x1 kiosk in center of room containing a 5x3 hall inside".into(),
        },
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(outer.at(0, 2), 0.5, 0.5, 0.0),
            note: "Entrance to pocket kiosk room".into(),
        },
    ];

    Piece {
        name: "pocket_kiosk".into(),
        first,
        count: 25 + 15,
        ports,
        anchors,
    }
}

/// Two parallel hallways between the same two foyers: 2 cells along one side, 8+ cells along the other!
pub fn asymmetric_bypass(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let long_len = (params.size.clamp(1, 6) * 2 + 5).max(7);
    let first = b.len();

    let west_foyer = b.grid(2, 3);
    let east_foyer = b.grid(2, 3);
    let short_hall = b.grid(2, 1);
    let long_hall = b.grid(long_len, 1);

    // South connection (`y = 0`): only 2 cells long!
    b.link(west_foyer.at(1, 0), 0, short_hall.at(0, 0), 2, EdgeKind::Open);
    b.link(short_hall.at(1, 0), 0, east_foyer.at(0, 0), 2, EdgeKind::Open);

    // North connection (`y = 2`): `long_len` cells long between the exact same foyers!
    b.link(west_foyer.at(1, 2), 0, long_hall.at(0, 0), 2, EdgeKind::Open);
    b.link(
        long_hall.at(long_len - 1, 0),
        0,
        east_foyer.at(0, 2),
        2,
        EdgeKind::Open,
    );

    for cid in first..b.len() {
        if (cid - first).is_multiple_of(2) {
            b.cell_mut(cid).light = Light::On;
        }
    }

    let ports = vec![
        Port {
            cell: west_foyer.at(0, 1),
            edge: 2,
        },
        Port {
            cell: east_foyer.at(1, 1),
            edge: 0,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(west_foyer.at(0, 1), 0.4, 0.5, 0.0),
            note: "Parallel corridors of mismatched metric length (2 vs 9+ cells)".into(),
        },
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(west_foyer.at(0, 1), 0.5, 0.5, 0.0),
            note: "West foyer of asymmetric bypass".into(),
        },
    ];

    Piece {
        name: "asymmetric_bypass".into(),
        first,
        count: 6 + 6 + 2 + long_len,
        ports,
        anchors,
    }
}

/// Penrose-style endless descending ramp that continuously slopes downward yet arrives back at its top.
pub fn endless_ramp(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let first = b.len();
    let landings: Vec<Patch> = (0..4).map(|_| b.grid(2, 2)).collect();
    let runs: Vec<Patch> = (0..4).map(|_| b.grid(3, 1)).collect();
    let drop_per_cell = -0.14f32; // -0.42 per 3-cell run

    for i in 0..4 {
        let run = &runs[i];
        for k in 0..3 {
            let z_mid = (k as f32 + 0.5) * drop_per_cell;
            let c = b.cell_mut(run.at(k, 0));
            c.floor = Plane::sloped(z_mid, drop_per_cell, 0.0);
            c.ceil = Plane::sloped(params.ceil + z_mid, drop_per_cell, 0.0);
            if k == 1 {
                c.light = Light::On;
            }
        }
        b.cell_mut(landings[i].at(0, 0)).light = Light::On;
        // Landing `i` exits east into `run[i]` west (at height 0).
        b.link(landings[i].at(1, 0), 0, run.at(0, 0), 2, EdgeKind::Open);
        // `run[i]` east (at floor height `3 * drop_per_cell = -0.42`) enters `landings[(i+1)%4]` north (floor height 0)
        // using portal lift `dz = +0.42` so the floor meets flush with zero step!
        let next_landing = &landings[(i + 1) % 4];
        b.link_ex(
            run.at(2, 0),
            0,
            next_landing.at(1, 1),
            1,
            EdgeKind::Open,
            false,
            -3.0 * drop_per_cell,
        );
    }

    let ports = vec![
        Port {
            cell: landings[0].at(0, 1),
            edge: 2,
        },
        Port {
            cell: landings[2].at(0, 1),
            edge: 2,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(landings[0].at(1, 0), 0.3, 0.5, 0.0),
            note: "Penrose endless ramp: slopes down forever yet returns to origin".into(),
        },
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(landings[0].at(0, 0), 0.5, 0.5, 0.0),
            note: "Top landing of endless ramp".into(),
        },
    ];

    Piece {
        name: "endless_ramp".into(),
        first,
        count: 4 * 4 + 4 * 3,
        ports,
        anchors,
    }
}

/// Order-5 hyperbolic hall patch (`{4, 5}` square tiling: 5 rooms meet around every interior vertex!).
pub fn hyperbolic_hall(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let first = b.len();

    // Central cell surrounded by 4 cardinal neighbors, plus 4 extra diagonal wedge cells so every
    // one of the central cell's 4 corners has degree 5 instead of 4!
    let center = b.add_cell();
    b.cell_mut(center).light = Light::On;

    let cardinals: [ _; 4 ] = std::array::from_fn(|e| {
        let c = b.add_cell();
        b.link(center, e as u8, c, ((e + 2) % 4) as u8, EdgeKind::Open);
        c
    });

    // Around corner `k` of `center` (between edge `k` and edge `(k+3)%4`),
    // in Euclidean space 1 diagonal cell closes the corner to degree 4.
    // In `{4, 5}` hyperbolic space, 2 wedge cells bridge `cardinals[(k+3)%4]` and `cardinals[k]`,
    // making all 4 corners of `center` degree-5 hyperbolic vertices!
    let mut outer_ports = Vec::new();
    for k in 0..4usize {
        let prev_card = cardinals[(k + 3) % 4];
        let next_card = cardinals[k];
        let w_a = b.add_cell();
        let w_b = b.add_cell();
        b.cell_mut(w_a).light = Light::On;

        // `prev_card` leaves `center` along direction `(k+3)%4`; its CCW side towards corner `k` is edge `k`.
        b.link(prev_card, k as u8, w_a, ((k + 2) % 4) as u8, EdgeKind::Open);
        // `w_a` turns around corner `k` via edge `(k+1)%4` into `w_b` edge `(k+2)%4`.
        b.link(
            w_a,
            ((k + 1) % 4) as u8,
            w_b,
            ((k + 2) % 4) as u8,
            EdgeKind::Open,
        );
        // `w_b` closes the 5-cell ring around corner `k` into `next_card` edge `(k+3)%4`!
        b.link(
            w_b,
            ((k + 1) % 4) as u8,
            next_card,
            ((k + 3) % 4) as u8,
            EdgeKind::Open,
        );

        b.pillar(center, k as u8);
        outer_ports.push(Port {
            cell: next_card,
            edge: k as u8,
        });
    }

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(center, 0.5, 0.5, 0.4),
            note: "Order-5 {4,5} hyperbolic hall: 5 rooms meet at all four corners".into(),
        },
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(center, 0.5, 0.5, 0.0),
            note: "Center of order-5 hyperbolic hall".into(),
        },
    ];

    Piece {
        name: "hyperbolic_hall".into(),
        first,
        count: 1 + 4 + 8,
        ports: outer_ports,
        anchors,
    }
}
