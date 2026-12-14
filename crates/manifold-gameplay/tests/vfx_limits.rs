//! Issue #31: particle and sprite caps, per-particle tint, and placed decals on the session.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::view::{MAX_SPRITES, PostProfile, sprite_kind};
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// A closed 3x3 room with a ceiling; the player stands in the south-west cell facing east.
fn world() -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    let cells = (0..3).flat_map(|y| (0..3).map(move |x| (x, y))).map(|(x, y)| r.at(x, y)).collect();
    let w = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (w, cells)
}

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn sparks(s: &mut GameSession, cell: CellId, count: usize) {
    s.spawn_particle_burst(cell, [0.5, 0.5, 0.6], sprite_kind::VFX_SPARK, count, 0.2, 5.0, 0.0, 0.05, 1.0);
}

#[test]
fn the_default_particle_budget_fits_the_sprite_cap_and_particles_are_listed_last() {
    let (w, cells) = world();
    let mut s = session(w);
    assert!(
        s.particle_budget >= 512 && s.particle_budget < MAX_SPRITES,
        "default particle budget {} should use most of the {MAX_SPRITES} sprites",
        s.particle_budget
    );
    let budget = s.particle_budget;
    sparks(&mut s, cells[4], budget + 40);
    assert_eq!(s.particles.len(), budget, "the oldest particles are dropped beyond the budget");

    // More particles than the renderer can draw: everything else must come before them.
    s.particle_budget = 2 * MAX_SPRITES;
    s.step(&PlayerInput { fire: true, ..PlayerInput::default() }, DT);
    sparks(&mut s, cells[4], 2 * MAX_SPRITES);
    assert!(!s.physics.projectiles.is_empty(), "firing must leave a projectile in flight");
    let (_, sprites) = s.build_visual_entities();
    assert!(sprites.len() > MAX_SPRITES);
    let n = s.particles.len();
    let others = sprites.len() - n;
    for (sp, p) in sprites[others..].iter().zip(&s.particles) {
        assert_eq!(
            (sp.cell, sp.pos[0], sp.pos[1]),
            (p.pose.cell, p.pose.x, p.pose.y),
            "particles must be the tail of the list"
        );
    }
    assert!(others < MAX_SPRITES, "player and projectile sprites must fit before the cap");
    assert!(sprites[..others].iter().any(|sp| sp.owner == 0), "the player sprite is listed before the particles");
}

#[test]
fn tinted_bursts_draw_the_same_random_numbers_and_carry_their_tint_to_the_sprites() {
    let (w, cells) = world();
    let mut plain = session(w.clone());
    let mut red = session(w);
    plain.spawn_particle_burst(cells[4], [0.5, 0.5, 0.6], sprite_kind::VFX_SPARK, 12, 1.5, 0.8, 0.5, 0.08, 1.6);
    red.spawn_particle_burst_tinted(
        cells[4],
        [0.5, 0.5, 0.6],
        sprite_kind::VFX_SPARK,
        12,
        1.5,
        0.8,
        0.5,
        0.08,
        1.6,
        [0.9, 0.05, 0.05],
    );
    assert_eq!(plain.particles.len(), 12);
    for (a, b) in plain.particles.iter().zip(&red.particles) {
        assert_eq!((a.pose, a.z, a.vel, a.lifetime), (b.pose, b.z, b.vel, b.lifetime));
        assert_eq!(a.tint, [1.0; 3]);
        assert_eq!(b.tint, [0.9, 0.05, 0.05]);
    }
    assert_eq!(plain.rng.next_u32(), red.rng.next_u32(), "same random numbers drawn");

    let tail = |s: &GameSession| {
        let (_, sprites) = s.build_visual_entities();
        sprites[sprites.len() - s.particles.len()..].to_vec()
    };
    assert!(tail(&plain).iter().all(|sp| sp.tint == [1.0; 3]));
    assert!(tail(&red).iter().all(|sp| sp.tint == [0.9, 0.05, 0.05]));
}

// ---------------------------------------------------------------------------------------------
// Placed decals
// ---------------------------------------------------------------------------------------------

use manifold_core::consts::{WALL_T, decal};
use manifold_core::view::{DecalSurface, MAX_DECALS_PER_CELL, PlacedDecal};
use manifold_gameplay::DecalStamp;

/// The only place this file builds a `PlacedDecal`.
fn placed(cell: CellId, surface: DecalSurface, pos: [f32; 2]) -> PlacedDecal {
    PlacedDecal { cell, surface, pos, size: [0.2, 0.2], decal: decal::SCORCH_MARK, ..PlacedDecal::default() }
}

#[test]
fn placed_decals_are_added_removed_cleared_and_bump_the_revision() {
    let (w, cells) = world();
    let mut s = session(w);
    let r0 = s.decals_revision();
    let a = s.place_decal(placed(cells[0], DecalSurface::Floor, [0.3, 0.3]), None);
    let b = s.place_decal(placed(cells[0], DecalSurface::Wall(3), [0.5, 0.6]), None);
    let _c = s.place_decal(placed(cells[4], DecalSurface::Ceiling, [0.5, 0.5]), None);
    assert_eq!(s.placed_decals().len(), 3);
    assert!(s.decals_revision() > r0);
    let r1 = s.decals_revision();
    assert!(s.remove_decal(b));
    assert!(!s.remove_decal(b), "already removed");
    assert!(s.decals_revision() > r1);
    assert_eq!(
        s.placed_decals().iter().map(|d| d.surface).collect::<Vec<_>>(),
        [DecalSurface::Floor, DecalSurface::Ceiling]
    );
    // Nothing moves on a step, so the revision stays and the renderer does not re-upload.
    let r2 = s.decals_revision();
    s.step(&PlayerInput::default(), DT);
    assert_eq!(s.decals_revision(), r2);
    s.clear_decals();
    assert!(s.placed_decals().is_empty());
    assert!(!s.remove_decal(a));
}

#[test]
fn a_full_cell_drops_its_oldest_decal() {
    let (w, cells) = world();
    let mut s = session(w);
    for k in 0..MAX_DECALS_PER_CELL + 3 {
        s.place_decal(placed(cells[1], DecalSurface::Floor, [0.01 * k as f32 + 0.1, 0.5]), None);
    }
    s.place_decal(placed(cells[2], DecalSurface::Floor, [0.5, 0.5]), None);
    let in_cell: Vec<f32> = s.placed_decals().iter().filter(|d| d.cell == cells[1]).map(|d| d.pos[0]).collect();
    assert_eq!(in_cell.len(), MAX_DECALS_PER_CELL);
    assert!((in_cell[0] - 0.13).abs() < 1e-6, "the three oldest are gone: {in_cell:?}");
    assert_eq!(s.placed_decals().len(), MAX_DECALS_PER_CELL + 1);
}

#[test]
fn a_decal_with_a_lifetime_fades_out_and_disappears() {
    let (w, cells) = world();
    let mut s = session(w);
    s.place_decal(placed(cells[0], DecalSurface::Floor, [0.5, 0.5]), Some(1.0));
    s.place_decal(placed(cells[0], DecalSurface::Floor, [0.2, 0.2]), None);
    let opacity = |s: &GameSession| s.placed_decals().iter().find(|d| d.pos == [0.5, 0.5]).map(|d| d.tint[3]);
    assert_eq!(opacity(&s), Some(1.0));
    let mut last = 1.0;
    let mut faded = false;
    for _ in 0..50 {
        let rev = s.decals_revision();
        s.step(&PlayerInput::default(), DT);
        if let Some(o) = opacity(&s) {
            assert!(o <= last + 1e-6, "opacity must not rise");
            if o < last {
                assert!(s.decals_revision() > rev, "a fading decal must bump the revision");
                faded = true;
            }
            last = o;
        }
    }
    assert!(faded && last < 1.0, "it fades before it goes (opacity {last})");
    for _ in 0..20 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(opacity(&s), None, "gone after its lifetime");
    assert_eq!(s.placed_decals().len(), 1, "the permanent decal stays");
}

#[test]
fn decals_are_saved_and_restored_with_the_session_state() {
    let (w, cells) = world();
    let mut s = session(w);
    s.place_decal(placed(cells[0], DecalSurface::Floor, [0.5, 0.5]), None);
    let saved = s.capture_state();
    s.place_decal(placed(cells[1], DecalSurface::Floor, [0.5, 0.5]), None);
    s.clear_decals();
    let rev = s.decals_revision();
    s.restore_state(&saved);
    assert_eq!(s.placed_decals().len(), 1);
    assert_eq!(s.placed_decals()[0].cell, cells[0]);
    assert!(s.decals_revision() > rev, "a restore must re-upload the decals");
}

#[test]
fn stamping_at_a_ray_hit_picks_the_floor_ceiling_or_the_right_wall_and_its_coordinates() {
    let (w, _) = world();
    let mut s = session(w);
    let start = s.player.pose.cell;
    let stamp = DecalStamp { decal: decal::SCORCH_MARK, size: 0.2, ..DecalStamp::default() };
    // Rays from the player's eye (cell (0, 0), facing east) at the floor, the ceiling, and the
    // south and west walls of the start cell, and the east wall at the end of the room.
    let eye = [0.5, 0.5, 0.82];
    let cases: [([f32; 3], DecalSurface); 5] = [
        ([0.1, 0.05, -1.0], DecalSurface::Floor),
        ([0.1, 0.05, 1.0], DecalSurface::Ceiling),
        ([0.0, -1.0, -0.1], DecalSurface::Wall(3)),
        ([-1.0, 0.0, 0.1], DecalSurface::Wall(2)),
        ([1.0, 0.1, 0.0], DecalSurface::Wall(0)),
    ];
    for (dir, want) in cases {
        let hit = s.physics.cast_ray(&s.world, start, eye, dir, 10.0, None).expect("the ray hits the room");
        let h = s.stamp_decal_at_hit(&hit, &stamp);
        assert!(h.is_some(), "no decal for {want:?}");
        let d = *s.placed_decals().last().unwrap();
        assert_eq!((d.cell, d.surface), (hit.cell, want));
        // The coordinates are the ones `surface_uv_and_mat` uses in light.wgsl.
        let p = hit.pos;
        let expect = match want {
            DecalSurface::Floor | DecalSurface::Ceiling => [p[0], p[1]],
            DecalSurface::Wall(e) => {
                let (depth, along) = manifold_core::topo::edge_coords(e, [p[0], p[1]]);
                assert!(depth <= WALL_T + 1e-3);
                [along, p[2] - s.world.cell(hit.cell).floor.at(p[0], p[1])]
            }
        };
        assert!(
            (d.pos[0] - expect[0]).abs() < 1e-4 && (d.pos[1] - expect[1]).abs() < 1e-4,
            "{want:?}: {:?} vs {expect:?}",
            d.pos
        );
    }
    // The same through the projectile event's position and normal.
    assert!(s.stamp_decal(start, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], &stamp).is_some());
    assert!(s.stamp_decal(start, [0.5, 0.5, 0.5], [0.0, 0.0, 1.0], &stamp).is_none(), "mid-air is not a floor");
}
