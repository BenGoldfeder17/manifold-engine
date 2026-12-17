//! Issue #93: the stylised primary-ray twin (`march_primary`) classifies a rising ray that runs
//! out of range under open sky as sky, as `march_physical` does; `march` (sight lines, ray casts)
//! is unchanged.

use manifold_core::Patch;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::march::{Surf, clear_line, march, march_physical, march_primary};
use manifold_core::world::{LevelMeta, World};

const RANGE: f32 = 60.0;
const STEPS: u32 = 192;

/// A 100 x 3 strip with a flat lid at 18 cells: open sky or roofed.
fn strip(open_sky: bool) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(100, 3, 0.0, 18.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, open_sky, 0);
    (b.finish(LevelMeta::default()), p)
}

fn along(dz: f32) -> [f32; 3] {
    let l = (1.0 + dz * dz).sqrt();
    [1.0 / l, 0.0, dz / l]
}

#[test]
fn rising_run_out_under_open_sky_is_sky() {
    let (world, p) = strip(true);
    let (cell, o) = (p.at(0, 1), [0.5, 0.5, 0.82]);
    for dz in [0.0, 0.05, 0.2] {
        let d = along(dz);
        // The lid is 17.18 above the eye: out of range for these slopes.
        let hit = march_primary(&world, cell, o, d, RANGE, STEPS);
        assert_eq!(hit.surf, Surf::Sky, "dz {dz}: {hit:?}");
        assert!(hit.t > RANGE - 1.5 && hit.t <= RANGE, "dz {dz}: sky at the distance walked, got {}", hit.t);
        assert_eq!(hit.cell, p.at((0.5 + d[0] * hit.t).round() as u32, 1), "dz {dz}: the cell the ray ran out in");
        assert_eq!(hit.n, [0.0, 0.0, -1.0]);
        // The same answer as the physical twin at the same range.
        let phys = march_physical(&world, cell, o, d, RANGE, STEPS);
        assert_eq!((hit.surf, hit.cell, hit.t), (phys.surf, phys.cell, phys.t), "dz {dz}");
        // `march` still reports a miss, so sight lines and ray casts are unchanged.
        assert_eq!(march(&world, cell, o, d, RANGE, STEPS).surf, Surf::Miss, "dz {dz}");
    }
    assert!(clear_line(&world, cell, o, [50.5, 0.5, 3.0]));
}

#[test]
fn other_run_outs_are_march_misses() {
    let (world, p) = strip(true);
    let (cell, o) = (p.at(0, 1), [0.5, 0.5, 4.0]);
    // Falling (the floor is 80 cells out), under open sky: a miss, exactly as `march` gives it.
    let d = along(-0.05);
    assert_eq!(march_primary(&world, cell, o, d, RANGE, STEPS), march(&world, cell, o, d, RANGE, STEPS));
    assert_eq!(march_primary(&world, cell, o, d, RANGE, STEPS).surf, Surf::Miss);
    // Rising under a roof: a miss too.
    let (roofed, rp) = strip(false);
    let d = along(0.05);
    let hit = march_primary(&roofed, rp.at(0, 1), [0.5, 0.5, 0.82], d, RANGE, STEPS);
    assert_eq!(hit, march(&roofed, rp.at(0, 1), [0.5, 0.5, 0.82], d, RANGE, STEPS));
    assert_eq!(hit.surf, Surf::Miss);
    // Out of portal steps instead of range: the same rule.
    let hit = march_primary(&world, p.at(0, 1), [0.5, 0.5, 0.82], along(0.05), 1000.0, 10);
    assert_eq!((hit.surf, hit.cell), (Surf::Sky, p.at(10, 1)), "{hit:?}");
}

#[test]
fn hits_within_range_are_marchs_hits() {
    let (world, p) = strip(true);
    let cell = p.at(0, 1);
    for d in [along(-0.3), along(1.0), [0.0, 1.0, 0.0], along(0.6)] {
        let o = [0.5, 0.5, 0.82];
        assert_eq!(march_primary(&world, cell, o, d, RANGE, STEPS), march(&world, cell, o, d, RANGE, STEPS), "{d:?}");
    }
}

/// A shortened `view_range` turns every rising ray that would still have hit the far wall of an
/// open-sky level into sky (stylised shading paints sky without fog), while a roofed level keeps
/// a miss (the fog colour). This is why the docs only advise shortening the range where nothing
/// tall stands beyond it.
#[test]
fn a_shortened_range_replaces_distant_walls_by_sky_under_open_sky_only() {
    let room = |open_sky: bool| {
        let mut b = WorldBuilder::new();
        let p = b.euclidean_room(30, 3, 0.0, 18.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, open_sky, 0);
        (b.finish(LevelMeta::default()), p)
    };
    let (world, p) = room(true);
    let (cell, o, d) = (p.at(0, 1), [0.5, 0.5, 0.82], along(0.05));
    // Full range: the ray reaches the wall at the far end of the strip.
    let full = march_primary(&world, cell, o, d, RANGE, STEPS);
    assert_eq!(full.surf, Surf::Wall, "{full:?}");
    // Range 8: the same ray is sky, though a wall stands behind the point where it stopped.
    let short = march_primary(&world, cell, o, d, 8.0, STEPS);
    assert_eq!(short.surf, Surf::Sky, "{short:?}");
    // Under a roof the short range gives a miss (painted in the fog colour).
    let (roofed, rp) = room(false);
    let short = march_primary(&roofed, rp.at(0, 1), o, d, 8.0, STEPS);
    assert_eq!(short.surf, Surf::Miss, "{short:?}");
}
