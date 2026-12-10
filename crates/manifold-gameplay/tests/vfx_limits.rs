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
    let w = b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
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
        assert_eq!((sp.cell, sp.pos[0], sp.pos[1]), (p.pose.cell, p.pose.x, p.pose.y), "particles must be the tail of the list");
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
    red.spawn_particle_burst_tinted(cells[4], [0.5, 0.5, 0.6], sprite_kind::VFX_SPARK, 12, 1.5, 0.8, 0.5, 0.08, 1.6, [0.9, 0.05, 0.05]);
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
