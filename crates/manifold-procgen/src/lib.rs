//! # Manifold ProcGen (`manifold-procgen`)
//!
//! Modular procedural geometry generators and level recipe stitcher supporting both strict 3D
//! Euclidean spaces and impossible Non-Euclidean manifolds.

#![forbid(unsafe_code)]

pub mod composer;
pub mod euclidean;
pub mod non_euclidean;

pub use composer::{ComposeConfig, ComposeError, LevelArchetype, compose_level, try_compose_level};

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::validate::validate;

    #[test]
    fn euclidean_facility_is_strictly_euclidean_and_valid() {
        let world = compose_level(&ComposeConfig {
            archetype: LevelArchetype::EuclideanFacility,
            depth_tier: 1,
            seed: 42,
        });
        let rep = validate(&world);
        assert!(rep.ok(), "errors: {:?}", rep.errors);
        assert!(rep.stats.is_strictly_euclidean);
        assert!(rep.stats.sky_cells > 0);
    }

    #[test]
    fn liminal_backrooms_and_hybrid_showcase_validate_across_seeds() {
        for archetype in [
            LevelArchetype::LiminalBackrooms,
            LevelArchetype::HybridShowcase,
        ] {
            for seed in [1u64, 7, 99] {
                let world = compose_level(&ComposeConfig {
                    archetype,
                    depth_tier: 2,
                    seed,
                });
                let rep = validate(&world);
                assert!(
                    rep.ok(),
                    "{archetype:?} seed {seed} failed validation: {:?}",
                    rep.errors
                );
                assert!(!rep.stats.is_strictly_euclidean);
            }
        }
    }
}
