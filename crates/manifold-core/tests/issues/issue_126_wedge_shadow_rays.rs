//! Issue #126 follow-up: a twist wedge drawn as floor must not shadow itself. A wedge hit lies on
//! the entry edge up to `TWIST_RISER_MAX` below its cell's floor plane; a sun ray started there and
//! heading into the cell can leave it still under the floor and stop on the next wedge or riser.
//! `secondary_ray_base` lifts such hits onto the floor plane, so under a low sun in front of the
//! camera a wedge hit is shadowed no more often than plain floor at the same place.

use manifold_core::Patch;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, TWIST_RISER_MAX, mat};
use manifold_core::march::{Hit, Surf, march, secondary_ray_base};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Plane, Pose, World};

const N: u32 = 16;

/// The terrain of `manifold-render/tests/issues_gpu/issue_126_twist_risers.rs`: corner heights in
/// `0..0.24` cells from a hash, so every quad is twisted and no wedge passes `TWIST_RISER_MAX`.
fn height(i: u32, j: u32) -> f32 {
    let mut h = i.wrapping_mul(0x9E37_79B1) ^ j.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0 * 0.24
}

fn terrain() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(N, N, 0.0, 6.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let heights: Vec<f32> = (0..=N).flat_map(|j| (0..=N).map(move |i| height(i, j))).collect();
    b.set_floor_heights(&p, &heights).unwrap();
    assert_eq!(b.open_boundary(&p), (N * N) as usize);
    let spawn = Pose::new(p.at(1, 1), 0.5, 0.5, 0.8);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), p)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Whether a stylised sun ray (24 cells) from `base` off the hit is blocked. Every chart of the
/// patch is aligned, so the sun has the same direction in every cell.
fn shadowed(world: &World, hit: &Hit, base: [f32; 3], sun: [f32; 3]) -> bool {
    let o = [
        base[0] + hit.n[0] * 0.005,
        base[1] + hit.n[1] * 0.005,
        base[2] + hit.n[2] * 0.005,
    ];
    let s = march(world, hit.cell, o, sun, 24.0, 64);
    !matches!(s.surf, Surf::Sky | Surf::Miss)
}

/// Sun-ray statistics of the floor hits in view, by distance from the nearest cell corner
/// (bands of 0.1 cells): wedge hits and how many of them are shadowed from the hit itself and from
/// the lifted base, and plain floor hits and how many of them are shadowed.
#[derive(Default)]
struct Band {
    wedges: usize,
    wedge_from_hit: usize,
    wedge_lifted: usize,
    floors: usize,
    floor_shadowed: usize,
}

/// A grazing view across the patch's diagonal with the sun `elev_deg` up, straight ahead.
fn shadow_bands(world: &World, p: &Patch, elev_deg: f32) -> [Band; 6] {
    let cell = p.at(1, 1);
    let cam = Camera {
        cell,
        pos: [0.4, 0.45, world.cell(cell).floor.at(0.4, 0.45) + EYE],
        yaw: 0.8,
        pitch: -0.12,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let (w, h) = (320u32, 180u32);
    let fwd = cam.ray(0.0, 0.0, w as f32 / h as f32);
    let e = elev_deg.to_radians();
    let horiz = (fwd[0] * fwd[0] + fwd[1] * fwd[1]).sqrt();
    let sun = [fwd[0] / horiz * e.cos(), fwd[1] / horiz * e.cos(), e.sin()];

    let mut bands: [Band; 6] = Default::default();
    for py in 0..h {
        for px in 0..w {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            let hit = march(world, cam.cell, cam.pos, cam.ray(nx, ny, w as f32 / h as f32), 60.0, 192);
            if hit.surf != Surf::Floor || !p.contains(hit.cell) || dot(hit.n, sun) <= 0.0 {
                continue;
            }
            let c = world.cell(hit.cell);
            let below = c.floor.at(hit.pos[0], hit.pos[1]) - hit.pos[2];
            let base = secondary_ray_base(c, hit.surf, hit.pos);
            let (cx, cy) = (hit.pos[0].min(1.0 - hit.pos[0]), hit.pos[1].min(1.0 - hit.pos[1]));
            let band = &mut bands[(((cx * cx + cy * cy).sqrt() / 0.1) as usize).min(5)];
            if below > 2.0e-3 {
                assert!(below <= TWIST_RISER_MAX + 1.0e-3, "{hit:?}");
                assert!((base[2] - c.floor.at(hit.pos[0], hit.pos[1])).abs() < 1.0e-6, "lifted onto the plane");
                assert_eq!((base[0], base[1]), (hit.pos[0], hit.pos[1]), "only the height changes");
                let (from_hit, lifted) = (shadowed(world, &hit, hit.pos, sun), shadowed(world, &hit, base, sun));
                assert!(from_hit || !lifted, "the lift shadowed a wedge hit that was lit: {hit:?}");
                band.wedges += 1;
                band.wedge_from_hit += from_hit as usize;
                band.wedge_lifted += lifted as usize;
            } else {
                band.floors += 1;
                band.floor_shadowed += shadowed(world, &hit, base, sun) as usize;
            }
        }
    }
    bands
}

#[test]
fn wedge_hits_are_lit_like_the_floor_under_a_low_sun_ahead() {
    let (world, p) = terrain();
    let frac = |n: usize, d: usize| n as f64 / d.max(1) as f64;
    for elev in [10.0, 20.0] {
        let bands = shadow_bands(&world, &p, elev);
        let (mut wedges, mut from_hit, mut lifted) = (0, 0, 0);
        for (i, b) in bands.iter().enumerate() {
            eprintln!(
                "sun {elev} deg, {:.1}{} cells from a corner: {} wedge hits shadowed {:.1} % from the hit, {:.1} % from the lifted base; {} floor hits shadowed {:.1} %",
                i as f32 * 0.1,
                if i == 5 { "+".to_string() } else { format!("-{:.1}", (i + 1) as f32 * 0.1) },
                b.wedges,
                100.0 * frac(b.wedge_from_hit, b.wedges),
                100.0 * frac(b.wedge_lifted, b.wedges),
                b.floors,
                100.0 * frac(b.floor_shadowed, b.floors),
            );
            // Wedges lie on cell edges, mostly near the corners, where the floor itself is often
            // shadowed by the neighbouring cells' planes. Lifted, a wedge hit is shadowed no more
            // often than the floor at the same distance from a corner.
            if b.wedges >= 50 {
                assert!(
                    frac(b.wedge_lifted, b.wedges) <= frac(b.floor_shadowed, b.floors) + 0.01,
                    "sun {elev}, band {i}: wedges still shadow themselves"
                );
            }
            wedges += b.wedges;
            from_hit += b.wedge_from_hit;
            lifted += b.wedge_lifted;
        }
        assert!(wedges > 400, "the view shows too few wedges to test: {wedges}");
        // Traced from the hit itself, clearly more wedges are shadowed (the defect this guards).
        assert!(frac(from_hit, wedges) >= frac(lifted, wedges) + 0.02, "sun {elev}: {from_hit} against {lifted}");
    }
}

#[test]
fn only_floor_hits_below_the_plane_move() {
    let (world, p) = terrain();
    let c = world.cell(p.at(3, 4));
    let on = [0.3, 0.6, c.floor.at(0.3, 0.6)];
    assert_eq!(secondary_ray_base(c, Surf::Floor, on), on);
    let above = [0.3, 0.6, on[2] + 0.2];
    assert_eq!(secondary_ray_base(c, Surf::Floor, above), above);
    let below = [0.0, 0.9, c.floor.at(0.0, 0.9) - 0.1];
    assert_eq!(secondary_ray_base(c, Surf::Floor, below), [0.0, 0.9, c.floor.at(0.0, 0.9)]);
    for surf in [Surf::Riser, Surf::Wall, Surf::Ceil, Surf::Prop, Surf::Sky, Surf::Miss] {
        assert_eq!(secondary_ray_base(c, surf, below), below, "{surf:?}");
    }
    // A flat floor is a plain lift to its height.
    let mut flat = c.clone();
    flat.floor = Plane::flat(0.5);
    assert_eq!(secondary_ray_base(&flat, Surf::Floor, [1.0, 0.2, 0.3]), [1.0, 0.2, 0.5]);
}
