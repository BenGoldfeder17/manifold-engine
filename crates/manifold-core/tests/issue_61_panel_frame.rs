//! The frame band of an exit panel is a ring just inside the opening: lit along the two sides and
//! the top, dark in the panel's interior, and absent on edges without an opening.

use manifold_core::topo::edge_point;
use manifold_core::visuals::panel_frame_weight;
use manifold_core::world::{Cell, EdgeKind, Plane};

/// A point on the face of an exit panel of edge `e` (depth 0.03, the panel's thickness), at
/// fraction `f` along the edge and height `zr` above the edge's floor.
fn panel_point(cell: &Cell, e: u8, f: f32, zr: f32) -> [f32; 3] {
    let p = edge_point(e, 0.03, f);
    let fz = manifold_core::solid::edge_floor_z(cell, e);
    [p[0], p[1], fz + zr]
}

#[test]
fn panel_band_is_a_ring() {
    let o = EdgeKind::Exit.opening().expect("an exit has an opening");
    for floor in [0.0, 0.3] {
        for e in 0..4u8 {
            let mut cell = Cell {
                floor: Plane::flat(floor),
                ..Cell::default()
            };
            cell.edges[e as usize].kind = EdgeKind::Exit;
            let mid_z = (o.z0 + o.z1) * 0.5;
            let w = |f: f32, zr: f32| panel_frame_weight(&cell, e, panel_point(&cell, e, f, zr));

            // 0.02 inside each side and the top of the opening: in the band.
            assert_eq!(w(o.f0 + 0.02, mid_z), 1.0, "edge {e} floor {floor}: first side");
            assert_eq!(w(o.f1 - 0.02, mid_z), 1.0, "edge {e} floor {floor}: second side");
            assert_eq!(w(0.5, o.z1 - 0.02), 1.0, "edge {e} floor {floor}: top");
            // The centre and 0.1 inside the sides: the untinted interior.
            assert_eq!(w(0.5, mid_z), 0.0, "edge {e} floor {floor}: centre");
            assert_eq!(w(o.f0 + 0.1, mid_z), 0.0, "edge {e} floor {floor}: 0.1 inside first side");
            assert_eq!(w(o.f1 - 0.1, mid_z), 0.0, "edge {e} floor {floor}: 0.1 inside second side");
            // The opening starts at the floor: no band along the bottom.
            assert_eq!(w(0.5, 0.02), 0.0, "edge {e} floor {floor}: bottom");

            // A plain wall has no opening and so no band.
            let wall = Cell {
                floor: Plane::flat(floor),
                ..Cell::default()
            };
            assert_eq!(
                panel_frame_weight(&wall, e, panel_point(&wall, e, o.f0 + 0.02, mid_z)),
                0.0,
                "edge {e} floor {floor}: plain wall"
            );
        }
    }
}
