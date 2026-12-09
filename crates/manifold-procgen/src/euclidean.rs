//! Euclidean architectural set pieces: courtyards, research halls, offices, and mazes.

use manifold_core::builder::{Anchor, AnchorKind, Piece, PieceFn, PieceParams, Port, WorldBuilder};
use manifold_core::consts::{mat, prop};
use manifold_core::rng::Rng;
use manifold_core::world::{EdgeKind, Light, Pose};

pub fn pieces() -> Vec<(&'static str, PieceFn)> {
    vec![
        ("courtyard_arena", courtyard_arena),
        ("facility_hall", facility_hall),
        ("open_office", open_office),
        ("corridor_maze", corridor_maze),
    ]
}

/// Open-sky Euclidean courtyard surrounded by a covered perimeter colonnade.
pub fn courtyard_arena(b: &mut WorldBuilder, _rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let side = (params.size.clamp(1, 6) + 3).max(4);
    let first = b.len();
    let patch = b.grid(side, side);

    for y in 0..side {
        for x in 0..side {
            let cid = patch.at(x, y);
            let interior = x > 0 && x + 1 < side && y > 0 && y + 1 < side;
            if interior {
                let c = b.cell_mut(cid);
                c.ceil_mat = mat::SKY;
                c.floor_mat = mat::COBBLESTONE;
                c.light = Light::None;
            } else {
                let c = b.cell_mut(cid);
                c.light = if (x + y) % 2 == 0 {
                    Light::On
                } else {
                    Light::None
                };
            }
        }
    }

    // Colonnade corner pillars framing the open-sky atrium.
    for y in 1..side - 1 {
        for x in 1..side - 1 {
            if (x == 1 || x == side - 2) && (y == 1 || y == side - 2) {
                b.pillar(patch.at(x, y), 3);
                b.pillar(patch.at(x, y), 1);
            }
        }
    }

    let mid = side / 2;
    let ports = vec![
        Port {
            cell: patch.at(side - 1, mid),
            edge: 0,
        },
        Port {
            cell: patch.at(mid, side - 1),
            edge: 1,
        },
        Port {
            cell: patch.at(0, mid),
            edge: 2,
        },
        Port {
            cell: patch.at(mid, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(patch.at(0, mid), 0.5, 0.5, 0.0),
            note: "Colonnade entrance looking across open-sky Euclidean courtyard".into(),
        },
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(patch.at(1, 1), 0.35, 0.35, 0.78),
            note: "Open-sky courtyard framed by ray-traced colonnade shadows".into(),
        },
    ];

    Piece {
        name: "courtyard_arena".into(),
        first,
        count: side * side,
        ports,
        anchors,
    }
}

/// Clean Euclidean facility hall with structural columns and side bays.
pub fn facility_hall(b: &mut WorldBuilder, rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let w = (params.size.clamp(1, 6) + 3).max(4);
    let h = (params.size.clamp(1, 6) + 1).max(3);
    let first = b.len();
    let patch = b.grid(w, h);

    for y in 0..h {
        for x in 0..w {
            if (x + y) % 2 == 0 {
                b.cell_mut(patch.at(x, y)).light = Light::On;
            }
            if x > 0 && x + 1 < w && y > 0 && x % 2 == 1 && y % 2 == 1 {
                b.pillar(patch.at(x, y), 3);
            }
        }
    }

    if w >= 5 && h >= 3 && rng.chance(0.75) {
        let px = w / 2;
        b.cell_mut(patch.at(px, 0)).prop = prop::TERMINAL;
        b.cell_mut(patch.at(px, 0)).prop_seed = 1;
    }

    let mid_y = h / 2;
    let mid_x = w / 2;
    let ports = vec![
        Port {
            cell: patch.at(0, mid_y),
            edge: 2,
        },
        Port {
            cell: patch.at(w - 1, mid_y),
            edge: 0,
        },
        Port {
            cell: patch.at(mid_x, h - 1),
            edge: 1,
        },
        Port {
            cell: patch.at(1, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(patch.at(0, mid_y), 0.45, 0.5, 0.0),
            note: "West entrance of Euclidean facility hall".into(),
        },
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(patch.at(0, mid_y), 0.35, 0.5, 0.08),
            note: "Perspective down columned Euclidean hall".into(),
        },
    ];

    Piece {
        name: "facility_hall".into(),
        first,
        count: w * h,
        ports,
        anchors,
    }
}

/// Classic segmented open office with random partition walls and pillars.
pub fn open_office(b: &mut WorldBuilder, rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let side = (params.size.clamp(1, 6) + 2).max(3);
    let first = b.len();
    let patch = b.grid(side, side);

    for y in 0..side {
        for x in 0..side {
            if x % 2 == 0 && y % 2 == 0 {
                b.cell_mut(patch.at(x, y)).light = Light::On;
            }
            // Add partial interior partition walls while keeping the perimeter ring open & walkable.
            if x > 0 && x + 1 < side && y > 0 && y + 1 < side {
                if rng.chance(0.28) {
                    let kind = if rng.chance(0.35) {
                        EdgeKind::Window
                    } else {
                        EdgeKind::Wall
                    };
                    b.set_kind(patch.at(x, y), 0, kind);
                }
                if rng.chance(0.28) {
                    b.set_kind(patch.at(x, y), 1, EdgeKind::Wall);
                }
                if rng.chance(0.25) {
                    b.pillar(patch.at(x, y), 0);
                }
            }
        }
    }

    let mid = side / 2;
    let ports = vec![
        Port {
            cell: patch.at(0, mid),
            edge: 2,
        },
        Port {
            cell: patch.at(side - 1, mid),
            edge: 0,
        },
        Port {
            cell: patch.at(mid, side - 1),
            edge: 1,
        },
        Port {
            cell: patch.at(mid, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(patch.at(0, 0), 0.5, 0.5, 0.78),
            note: "Corner of segmented open office".into(),
        },
        Anchor {
            kind: AnchorKind::Showcase,
            pose: Pose::new(patch.at(0, mid), 0.35, 0.5, 0.1),
            note: "Segmented office partitions and fluorescent panels".into(),
        },
    ];

    Piece {
        name: "open_office".into(),
        first,
        count: side * side,
        ports,
        anchors,
    }
}

/// Depth-first carved Euclidean corridor maze.
pub fn corridor_maze(b: &mut WorldBuilder, rng: &mut Rng, params: &PieceParams) -> Piece {
    params.apply(b);
    let side = (params.size.clamp(1, 6) + 2).max(3);
    let first = b.len();
    for _ in 0..(side * side) {
        b.add_cell();
    }
    let at = |x: u32, y: u32| first + y * side + x;

    let mut visited = vec![false; (side * side) as usize];
    let mut stack = vec![(0u32, 0u32)];
    visited[0] = true;

    while let Some(&(cx, cy)) = stack.last() {
        let mut dirs = [0u8, 1, 2, 3];
        rng.shuffle(&mut dirs);
        let mut stepped = false;
        for &d in &dirs {
            let (nx, ny, opp) = match d {
                0 if cx + 1 < side => (cx + 1, cy, 2u8),
                1 if cy + 1 < side => (cx, cy + 1, 3u8),
                2 if cx > 0 => (cx - 1, cy, 0u8),
                3 if cy > 0 => (cx, cy - 1, 1u8),
                _ => continue,
            };
            let idx = (ny * side + nx) as usize;
            if !visited[idx] {
                visited[idx] = true;
                let kind = if rng.chance(0.2) {
                    EdgeKind::Arch
                } else {
                    EdgeKind::Open
                };
                b.link(at(cx, cy), d, at(nx, ny), opp, kind);
                stack.push((nx, ny));
                stepped = true;
                break;
            }
        }
        if !stepped {
            stack.pop();
        }
    }

    // Add a couple extra Euclidean loops for tactical flanking.
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            if rng.chance(0.18 * params.twist.clamp(0.1, 1.0)) && !b.edge(at(x, y), 0).linked() {
                b.link(at(x, y), 0, at(x + 1, y), 2, EdgeKind::Door);
            }
        }
    }

    for y in 0..side {
        for x in 0..side {
            if (x + y) % 2 == 0 {
                b.cell_mut(at(x, y)).light = Light::On;
            }
        }
    }

    let ports = vec![
        Port {
            cell: at(0, 0),
            edge: 2,
        },
        Port {
            cell: at(side - 1, side - 1),
            edge: 0,
        },
        Port {
            cell: at(0, side - 1),
            edge: 1,
        },
        Port {
            cell: at(side - 1, 0),
            edge: 3,
        },
    ];

    let anchors = vec![
        Anchor {
            kind: AnchorKind::Spawn,
            pose: Pose::new(at(0, 0), 0.5, 0.5, 0.0),
            note: "Maze entry".into(),
        },
        Anchor {
            kind: AnchorKind::Lair,
            pose: Pose::new(at(side / 2, side / 2), 0.5, 0.5, 0.0),
            note: "Center of Euclidean maze".into(),
        },
    ];

    Piece {
        name: "corridor_maze".into(),
        first,
        count: side * side,
        ports,
        anchors,
    }
}
