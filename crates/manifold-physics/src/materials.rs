//! Material-driven surface physics lookup across all 128 Manifold PBR materials.

use manifold_core::consts::mat;
use serde::{Deserialize, Serialize};

/// Physical surface properties derived from a cell's floor/wall PBR material ID.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsMaterial {
    /// Coulomb surface friction multiplier (`0.09` = ice, `0.72` = concrete, `1.28` = rubber).
    pub friction: f32,
    /// Surface bounciness (`0.04` = mud/sand, `0.30` = stone, `0.94` = trampoline).
    pub restitution: f32,
    /// Additional linear drag experienced when moving along or through this surface.
    pub drag: f32,
    /// True for low-friction ice surfaces where players and crates glide smoothly.
    pub is_ice: bool,
    /// True for springy bounce-pad surfaces that propel bodies upward automatically.
    pub is_bouncy: bool,
    /// True for liquid surfaces providing swimming & buoyancy damping.
    pub is_liquid: bool,
    /// Extra upward launch speed (in cell units/sec) imparted by bouncy pads.
    pub bounce_boost: f32,
}

impl Default for PhysicsMaterial {
    fn default() -> Self {
        Self {
            friction: 0.72,
            restitution: 0.22,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        }
    }
}

/// Look up physically plausible friction, restitution, drag, ice/bounce/liquid flags for any of the 128 material IDs.
pub fn surface_physics(mat_id: u8) -> PhysicsMaterial {
    match mat_id {
        // Ice & ultra-slick frozen surfaces
        mat::GLACIER_ICE | mat::FROZEN_POND => PhysicsMaterial {
            friction: 0.09,
            restitution: 0.24,
            drag: 0.02,
            is_ice: true,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Wet / glossy slick surfaces
        mat::CONCRETE_WET
        | mat::CHROME_MIRROR_HEX
        | mat::GLASS_PANEL
        | mat::MIRROR
        | mat::HOLO_GLASS
        | mat::OBSIDIAN_GLASS => PhysicsMaterial {
            friction: 0.28,
            restitution: 0.34,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // High-energy trampoline bounce pads
        mat::TRAMPOLINE_PAD => PhysicsMaterial {
            friction: 0.90,
            restitution: 0.94,
            drag: 0.0,
            is_ice: false,
            is_bouncy: true,
            is_liquid: false,
            bounce_boost: 3.6,
        },
        // Springy energy forcefield pad
        mat::FORCEFIELD_AMBER => PhysicsMaterial {
            friction: 0.45,
            restitution: 0.84,
            drag: 0.0,
            is_ice: false,
            is_bouncy: true,
            is_liquid: false,
            bounce_boost: 2.2,
        },
        // High-grip rubber flooring
        mat::RUBBER_MAT => PhysicsMaterial {
            friction: 1.28,
            restitution: 0.66,
            drag: 0.05,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Liquid water surfaces
        mat::WATER_RIPPLE | mat::DEEP_WATER => PhysicsMaterial {
            friction: 0.35,
            restitution: 0.05,
            drag: 3.4,
            is_ice: false,
            is_bouncy: false,
            is_liquid: true,
            bounce_boost: 0.0,
        },
        // Soft, muddy, sandy, snowy, mossy, carpeted high-damping terrain
        mat::MUD_WET => PhysicsMaterial {
            friction: 1.15,
            restitution: 0.04,
            drag: 1.85,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        mat::SNOW_PACK
        | mat::DESERT_SAND
        | mat::VOLCANIC_ASH
        | mat::DIRT_GRAVEL
        | mat::AUTUMN_LEAVES
        | mat::PINE_NEEDLES => PhysicsMaterial {
            friction: 0.92,
            restitution: 0.06,
            drag: 0.65,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        mat::CARPET
        | mat::CARPET_PLUSH_RED
        | mat::CARPET_CYBER_GRID
        | mat::VELVET_CRIMSON
        | mat::TATAMI_MAT
        | mat::LEATHER_TUFTED
        | mat::LINEN_CREAM
        | mat::SILK_ROYAL_BLUE
        | mat::DENIM_INDIGO
        | mat::TARTAN_PLAID
        | mat::ACOUSTIC_FOAM
        | mat::GRASS_TURF
        | mat::MOSS_VELVET => PhysicsMaterial {
            friction: 0.95,
            restitution: 0.09,
            drag: 0.18,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Polished marble, jade, ceramic, porcelain, gemstones, terrazzo
        mat::MARBLE_WHITE
        | mat::MARBLE_BLACK
        | mat::TERRAZZO
        | mat::WHITE_TILE
        | mat::CHECKER_TILE
        | mat::SUBWAY_TILE
        | mat::MOSAIC_TILE
        | mat::CERAMIC_EMERALD
        | mat::CERAMIC_COBALT
        | mat::PORCELAIN_IVORY
        | mat::JADE_POLISHED
        | mat::MALACHITE_VEIN
        | mat::LAPIS_LAZULI
        | mat::AMETHYST_GEODE
        | mat::ONYX_BANDED
        | mat::ALABASTER_GLOW
        | mat::TEMPLE_MOSAIC => PhysicsMaterial {
            friction: 0.50,
            restitution: 0.32,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Metals & sci-fi plating
        mat::BRUSHED_STEEL
        | mat::RUSTED_IRON
        | mat::DIAMOND_PLATE
        | mat::COPPER_PATINA
        | mat::GOLD_LEAF
        | mat::CARBON_FIBER
        | mat::SCIFI_HULL
        | mat::CORRUGATED_METAL
        | mat::BRASS_TRIM
        | mat::CHROME_RIBBED
        | mat::ANODIZED_TITANIUM
        | mat::CAST_IRON
        | mat::CHAINLINK_GRATE
        | mat::CIRCUIT_BOARD
        | mat::GALVANIZED_STEEL
        | mat::COPPER_BRUSHED
        | mat::BRONZE_AGED
        | mat::TITANIUM_HEX
        | mat::CARBON_KEVLAR
        | mat::STEEL_RIVETED
        | mat::HAZARD_STRIPE
        | mat::HAZARD_BIO_GREEN
        | mat::SOLAR_CELL_BLUE
        | mat::VENT_LOUVER
        | mat::PIPE_INSULATED
        | mat::GOLD_FILIGREE => PhysicsMaterial {
            friction: 0.60,
            restitution: 0.36,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Wood, bamboo, cork, wicker
        mat::WOOD_PLANKS
        | mat::PARQUET_WOOD
        | mat::DARK_WALNUT
        | mat::BAMBOO_SLATS
        | mat::MAHOGANY
        | mat::WEATHERED_TIMBER
        | mat::CHERRY_WOOD
        | mat::BIRCH_PLYWOOD
        | mat::EBONY_LACQUER
        | mat::CORK_PANEL
        | mat::WICKER_WEAVE => PhysicsMaterial {
            friction: 0.68,
            restitution: 0.25,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        // Rough masonry, road asphalt, cobblestone, coral
        mat::ASPHALT
        | mat::ASPHALT_CRACKED
        | mat::COBBLESTONE
        | mat::CORAL_PINK
        | mat::SLATE_ROOF
        | mat::RED_SLATE
        | mat::BASALT_ROUGH => PhysicsMaterial {
            friction: 0.88,
            restitution: 0.18,
            drag: 0.0,
            is_ice: false,
            is_bouncy: false,
            is_liquid: false,
            bounce_boost: 0.0,
        },
        _ => PhysicsMaterial::default(),
    }
}
