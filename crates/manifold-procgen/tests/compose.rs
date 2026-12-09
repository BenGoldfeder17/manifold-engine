//! Regression tests for the procedural level composer.

use manifold_core::topo::{distances, pass_link};
use manifold_procgen::{ComposeConfig, LevelArchetype, compose_level};

#[test]
fn every_composed_piece_is_connected_to_spawn() {
    for archetype in [LevelArchetype::LiminalBackrooms, LevelArchetype::HybridShowcase] {
        for tier in 1..=4 {
            for seed in 0..48u64 {
                let world = compose_level(&ComposeConfig {
                    archetype,
                    depth_tier: tier,
                    seed,
                });
                let d = distances(&world, world.meta.spawn.cell, pass_link);
                let cut = d.iter().filter(|&&x| x == u32::MAX).count();
                assert_eq!(
                    cut, 0,
                    "{archetype:?} tier {tier} seed {seed}: {cut} cells disconnected from spawn"
                );
            }
        }
    }
}
