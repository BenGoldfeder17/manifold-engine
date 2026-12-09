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

#[test]
fn try_compose_level_reports_success_with_a_valid_world() {
    for archetype in [
        LevelArchetype::EuclideanFacility,
        LevelArchetype::LiminalBackrooms,
        LevelArchetype::HybridShowcase,
    ] {
        for seed in [1u64, 2026, 99] {
            let world = manifold_procgen::try_compose_level(&ComposeConfig {
                archetype,
                depth_tier: 3,
                seed,
            })
            .unwrap_or_else(|e| panic!("{archetype:?} seed {seed}: {e}"));
            assert!(manifold_core::validate(&world).ok());
        }
    }
}

#[test]
fn cone_room_supports_three_to_seven_sheets() {
    use manifold_core::builder::{AnchorKind, PieceParams, WorldBuilder};
    use manifold_core::world::{LevelMeta, Pose};
    use manifold_procgen::non_euclidean::cone_room_sheets;
    for sheets in [3usize, 5, 6, 7] {
        let mut b = WorldBuilder::new();
        let piece = cone_room_sheets(&mut b, &PieceParams::default(), sheets);
        let spawn = piece
            .anchors
            .iter()
            .find(|a| a.kind == AnchorKind::Spawn)
            .map(|a| a.pose)
            .unwrap_or(Pose::new(0, 0.5, 0.5, 0.0));
        let world = b.finish(LevelMeta {
            spawn,
            ..LevelMeta::default()
        });
        let (ring, closed) = manifold_core::vertex_ring(&world, piece.first, 3);
        assert!(closed);
        assert_eq!(ring.len(), sheets, "{sheets} sheets meet at the apex");
        let rep = manifold_core::validate(&world);
        assert!(rep.ok(), "{sheets} sheets: {:?}", rep.errors);
        let bucket = if sheets < 4 { 0 } else if sheets == 5 { 1 } else { 2 };
        assert_eq!(rep.stats.odd_corners[bucket], 1, "{sheets} sheets: {:?}", rep.stats);
        assert!(world.cells.iter().filter(|c| c.pillars != 0).count() == sheets);
    }
}
