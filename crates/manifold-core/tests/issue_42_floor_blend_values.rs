//! `validate::non_finite_values` (and so `validate`) reports a cell floor blend that fails
//! `FloorBlend::check`, which the GPU would otherwise draw as no blend without a word.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::validate::{non_finite_values, validate};
use manifold_core::world::{FloorBlend, LevelMeta, Pose, World};

fn room() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn blend(angle: f32, offset: f32, width: f32) -> FloorBlend {
    FloorBlend { mat: mat::BRICK, angle, offset, width }
}

#[test]
fn nan_floor_blend_is_reported() {
    let mut w = room();
    w.cells[1].floor_blend = Some(blend(0.3, 0.0, 0.1));
    assert!(non_finite_values(&w).is_empty(), "a good blend is fine: {:?}", non_finite_values(&w));
    assert!(validate(&w).errors.is_empty(), "{:?}", validate(&w).errors);

    w.cells[2].floor_blend = Some(blend(f32::NAN, 0.0, 0.1));
    let msgs = non_finite_values(&w);
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    assert!(msgs[0].starts_with("cell 2: floor blend") && msgs[0].contains("NaN"), "{}", msgs[0]);
    assert!(validate(&w).errors.contains(&msgs[0]), "validate reports it as an error");

    w.cells[2].floor_blend = Some(blend(0.0, f32::INFINITY, 0.1));
    assert_eq!(non_finite_values(&w).len(), 1, "an infinite offset too");
    w.cells[2].floor_blend = Some(blend(0.0, 0.0, f32::NAN));
    assert_eq!(non_finite_values(&w).len(), 1, "a NaN width too");
}

#[test]
fn floor_blend_wider_than_half_a_cell_is_reported() {
    let mut w = room();
    w.cells[0].floor_blend = Some(blend(0.0, 0.0, 0.7));
    let msgs = non_finite_values(&w);
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    assert!(msgs[0].starts_with("cell 0: floor blend: width 0.7"), "{}", msgs[0]);
}
