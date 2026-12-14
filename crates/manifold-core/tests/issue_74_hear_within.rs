//! Positional sounds heard by straight-line distance, not by a count of cell crossings (#74).

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::topo::{pass_sight, unfold_within};
use manifold_core::view::{SoundAt, SoundKind, hear, hear_within};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};

const N: u32 = 80;

fn open_grid() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.grid(N, N);
    (b.finish(LevelMeta::default()), p)
}

fn sound(cell: u32, pos: [f32; 2]) -> SoundAt {
    SoundAt { kind: SoundKind::ImpactKnock, cell, pos, gain: 1.0 }
}

#[test]
fn open_grid_distances_not_steps() {
    let (w, p) = open_grid();
    let mid = N / 2;
    let listener = Pose::new(p.at(mid, mid), 0.5, 0.5, 0.0);
    for k in [4u32, 8, 10, 11, 20] {
        let at = sound(p.at(mid + k, mid), [0.5, 0.5]);
        let cue =
            hear_within(&w, &listener, &at, 27.0).unwrap_or_else(|| panic!("sound {k} cells straight ahead not heard"));
        assert!((cue.distance - k as f32).abs() < 1.0e-3, "straight {k}: distance {}", cue.distance);
    }
    for k in [3u32, 6, 10, 15] {
        let at = sound(p.at(mid + k, mid + k), [0.5, 0.5]);
        let want = k as f32 * std::f32::consts::SQRT_2;
        let cue = hear_within(&w, &listener, &at, 27.0)
            .unwrap_or_else(|| panic!("sound at diagonal ({k}, {k}) ({want} cells) not heard"));
        assert!((cue.distance - want).abs() < 1.0e-3, "diagonal {k}: distance {} want {want}", cue.distance);
    }
    let far = sound(p.at(mid + 30, mid), [0.5, 0.5]);
    assert!(hear_within(&w, &listener, &far, 27.0).is_none(), "sound 30 cells away heard with max_dist 27");
}

#[test]
fn walls_still_block() {
    let mut b = WorldBuilder::new();
    let a = b.grid(5, 5);
    let c = b.grid(5, 5);
    // The rooms touch along a wall: linked, but nothing passes sight.
    b.link(a.at(4, 2), 0, c.at(0, 2), 2, EdgeKind::Wall);
    let w = b.finish(LevelMeta::default());
    let listener = Pose::new(a.at(4, 2), 0.5, 0.5, 0.0);
    let at = sound(c.at(0, 2), [0.5, 0.5]);
    assert!(hear_within(&w, &listener, &at, 27.0).is_none(), "heard through a wall");
}

#[test]
fn same_cell_respects_max_dist() {
    let (w, p) = open_grid();
    let listener = Pose::new(p.at(10, 10), 0.1, 0.5, 0.0);
    let at = sound(p.at(10, 10), [0.9, 0.5]);
    assert!(hear_within(&w, &listener, &at, 0.5).is_none(), "same-cell sound 0.8 away heard with max_dist 0.5");
    let cue = hear_within(&w, &listener, &at, 1.0).expect("same-cell sound 0.8 away within max_dist 1");
    assert!((cue.distance - 0.8).abs() < 1.0e-4);
    // Bad ranges are never heard.
    for bad in [f32::NAN, f32::INFINITY, -1.0] {
        assert!(hear_within(&w, &listener, &at, bad).is_none(), "max_dist {bad} heard");
    }
}

#[test]
fn flood_cost_is_bounded() {
    let (w, p) = open_grid();
    let mid = N / 2;
    let cells = unfold_within(&w, p.at(mid, mid), [0.5, 0.5], 27.0, 16384, pass_sight);
    let bound = (std::f32::consts::PI * 28.0 * 28.0).ceil() as usize + 200;
    assert!(cells.len() <= bound, "{} cells unfolded, bound {bound}", cells.len());
    // Not truncated: every cell whose centre is within 26 cells is there.
    let floor = (std::f32::consts::PI * 26.0 * 26.0) as usize;
    assert!(cells.len() >= floor, "{} cells unfolded, expected at least {floor}", cells.len());
    assert!(cells.len() < (N * N) as usize);
}

#[test]
fn a_sound_reached_around_a_wall_is_heard() {
    // Two 5 x 5 rooms side by side, joined only by their top row: a sound one cell east of the
    // listener through the wall is reached by going up four cells and back down.
    let mut b = WorldBuilder::new();
    let a = b.grid(5, 5);
    let c = b.grid(5, 5);
    b.link(a.at(4, 4), 0, c.at(0, 4), 2, EdgeKind::Open);
    let w = b.finish(LevelMeta::default());
    let listener = Pose::new(a.at(4, 0), 0.5, 0.5, 0.0);
    let at = sound(c.at(0, 0), [0.5, 0.5]);
    let old = hear(&w, &listener, &at, 10).expect("hear finds the sound around the wall");
    let new = hear_within(&w, &listener, &at, 27.0).expect("hear_within finds the sound around the wall");
    assert!((new.distance - old.distance).abs() < 1.0e-4, "distance {} vs hear {}", new.distance, old.distance);
    assert!((new.pan - old.pan).abs() < 1.0e-4, "pan {} vs hear {}", new.pan, old.pan);
}

/// Per-call cost against the old `hear(.., 10)`; run with `--ignored --nocapture`.
#[test]
#[ignore]
fn timing_against_hear() {
    use std::time::Instant;
    let mut b = WorldBuilder::new();
    let p = b.grid(160, 160);
    let w = b.finish(LevelMeta::default());
    let listener = Pose::new(p.at(80, 80), 0.5, 0.5, 0.0);
    let at = sound(p.at(85, 83), [0.5, 0.5]);
    let n = 50;
    let t = Instant::now();
    for _ in 0..n {
        assert!(hear(&w, &listener, &at, 10).is_some());
    }
    eprintln!("hear(.., 10): {:.3} ms per call", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    for d in [26.67f32, 53.43, 64.0] {
        let t = Instant::now();
        for _ in 0..n {
            assert!(hear_within(&w, &listener, &at, d).is_some());
        }
        eprintln!("hear_within {d} cells: {:.3} ms per call", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
    }
    let unheard = sound(p.at(150, 80), [0.5, 0.5]);
    let t = Instant::now();
    for _ in 0..n {
        assert!(hear_within(&w, &listener, &unheard, 64.0).is_none());
    }
    eprintln!("hear_within 64 cells, sound 70 away: {:.3} ms per call", t.elapsed().as_secs_f64() * 1000.0 / n as f64);
}

#[test]
fn portals_and_mirrors() {
    let mut b = WorldBuilder::new();
    let a = b.grid(3, 3);
    let c = b.grid(3, 3);
    // East side of `a` glued to the west side of `c` through a mirrored seam.
    b.seam(&a, 0, 0, &c, 2, 0, 3, EdgeKind::Open, true, 0.0);
    let w = b.finish(LevelMeta::default());
    let listener = Pose::new(a.at(1, 1), 0.5, 0.5, 1.2);
    let at = sound(c.at(1, 0), [0.4, 0.7]);
    let old = hear(&w, &listener, &at, 10).expect("hear finds the sound through the seam");
    let new = hear_within(&w, &listener, &at, 27.0).expect("hear_within finds the sound through the seam");
    assert!(old.pan.abs() > 0.05, "test sound should be off-centre (pan {})", old.pan);
    assert!((new.pan - old.pan).abs() < 1.0e-4, "pan {} vs hear {}", new.pan, old.pan);
    assert!((new.distance - old.distance).abs() < 1.0e-4, "distance {} vs hear {}", new.distance, old.distance);
    // A mirrored listener on the far side hears it with the same rule as `hear`.
    let mut ml = Pose::new(c.at(1, 1), 0.5, 0.5, 1.1);
    ml.mirror = true;
    let at2 = sound(a.at(2, 2), [0.2, 0.3]);
    let old = hear(&w, &ml, &at2, 10).expect("hear from the mirrored side");
    let new = hear_within(&w, &ml, &at2, 27.0).expect("hear_within from the mirrored side");
    assert!(old.pan.abs() > 0.05, "mirrored test sound should be off-centre (pan {})", old.pan);
    assert!((new.pan - old.pan).abs() < 1.0e-4, "mirrored pan {} vs hear {}", new.pan, old.pan);
    assert!(
        (new.distance - old.distance).abs() < 1.0e-4,
        "mirrored distance {} vs hear {}",
        new.distance,
        old.distance
    );
}

#[test]
fn where_a_cell_appears_twice_the_appearance_found_first_is_used() {
    // Two 5 x 5 rooms joined by their top row, plus a portal from the south side of a(3, 0) to
    // the south side of c(0, 0). In the unfolded chart of a listener in a(4, 0), facing east,
    // c(0, 0) appears twice: 1 cell straight ahead (room c laid out east of room a, reached
    // round through the top row) and sqrt(2) cells behind-right (through the portal).
    let mut b = WorldBuilder::new();
    let a = b.grid(5, 5);
    let c = b.grid(5, 5);
    b.link(a.at(4, 4), 0, c.at(0, 4), 2, EdgeKind::Open);
    b.link(a.at(3, 0), 3, c.at(0, 0), 3, EdgeKind::Open);
    let w = b.finish(LevelMeta::default());
    let listener = Pose::new(a.at(4, 0), 0.5, 0.5, 0.0);
    let at = sound(c.at(0, 0), [0.5, 0.5]);
    let h = hear(&w, &listener, &at, 10).expect("hear finds the sound");
    assert!((h.distance - 1.0).abs() < 1.0e-3 && h.pan.abs() < 1.0e-3, "hear: {} pan {}", h.distance, h.pan);
    // The nearest-square-first search stops at the first image it reaches: the portal one,
    // sqrt(2) cells away to the right, not the nearer appearance `hear` picks. Pinned so a
    // change to the search is seen.
    let cue = hear_within(&w, &listener, &at, 27.0).expect("hear_within finds the sound");
    assert!((cue.distance - 2f32.sqrt()).abs() < 1.0e-3, "hear_within distance {}", cue.distance);
    assert!((cue.pan - 0.707).abs() < 1.0e-2, "hear_within pan {}", cue.pan);
}
