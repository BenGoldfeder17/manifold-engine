//! Engine-wide geometric constants, 128 built-in PBR material IDs, 32 prop shapes, 32 wall decors, and 28 decals.

/// Physical scale of one unit cell in meters (1.0 cell = 2.0 meters by default).
pub const CELL_METERS: f32 = 2.0;

/// Half-thickness of a wall slab inside each sharing cell (0.06 cell = 12 cm per side, 24 cm total wall).
///
/// The visible wall surface is therefore `WALL_T` inside the cell edge, not on it: anything placed
/// closer than 0.06 to an edge (an actor, a sign, a lamp) is inside the wall and invisible. Mount
/// things on a wall with [`crate::topo::wall_mount_pose`] / [`crate::world::World::wall_mount_pose`].
pub const WALL_T: f32 = 0.06;

/// Half-width of a corner pillar inside each cell (0.09 cell = 18 cm per quadrant).
pub const PILLAR_R: f32 = 0.09;

/// Half-thickness of an interactive exit door leaf inside its frame.
pub const EXIT_PANEL_T: f32 = 0.03;

/// Default indoor ceiling height in cell units (1.40 cells = 2.80 meters).
pub const CEIL: f32 = 1.40;

/// Standing eye height above the floor in cell units (0.82 cells = 1.64 meters).
pub const EYE: f32 = 0.82;

/// Crouched eye height above the floor in cell units (0.42 cells = 0.84 meters).
pub const EYE_CROUCH: f32 = 0.42;

/// Default character collision cylinder radius (0.18 cells = 0.36 meters).
pub const BODY_R: f32 = 0.18;

/// Default standing character collision height (0.92 cells = 1.84 meters).
pub const BODY_H: f32 = 0.92;

/// Default crouched character collision height (0.44 cells = 0.88 meters).
pub const BODY_H_CROUCH: f32 = 0.44;

/// Maximum step-up height when walking across uneven floors or risers.
pub const STEP_MAX: f32 = 0.22;

/// Maximum step-down drop permitted during grounded walking.
pub const DROP_MAX: f32 = 0.55;

/// Geometric epsilon for boundary snapping and surface offset rays.
pub const EPS: f32 = 1.0e-4;

/// Largest floor-height mismatch at a shared edge's midpoint (cells) at which the floor still
/// counts as continuing across the edge (see [`crate::solid::entry_floor_continues`]).
pub const FLOOR_CONTINUES_MAX_STEP: f32 = 0.02;

/// Tallest twist wedge (cells) drawn as floor instead of a riser: where the floor continues across
/// an edge (the two planes agree at its midpoint) but the planes are twisted against each other,
/// a ray entering the far cell up to this far below its floor plane hits that cell's floor on the
/// entry edge ([`crate::march::Surf::Floor`], not `Riser`). `WorldBuilder::set_floor_heights`
/// leaves such wedges on every non-planar terrain quad. `TWIST_RISER_MAX` in `march.wgsl`.
pub const TWIST_RISER_MAX: f32 = 0.25;

/// Largest emission strength of a per-edge frame tint ([`crate::visuals::FrameTint`]).
pub const EDGE_TINT_MAX_STRENGTH: f32 = 4.0;

/// 128 Built-in PBR Procedural & Starter Content Material IDs (`0..128`, plus `SKY = 255`).
pub mod mat {
    pub const CONCRETE: u8 = 0;
    pub const CARPET: u8 = 1;
    pub const WALLPAPER: u8 = 2;
    pub const CEIL_TILE: u8 = 3;
    pub const WHITE_TILE: u8 = 4;
    pub const BRUSHED_STEEL: u8 = 5;
    pub const WOOD_PLANKS: u8 = 6;
    pub const BRICK: u8 = 7;
    pub const PLASTER: u8 = 8;
    pub const ASPHALT: u8 = 9;
    pub const COBBLESTONE: u8 = 10;
    pub const RUSTED_IRON: u8 = 11;
    pub const GLASS_PANEL: u8 = 12;
    pub const MIRROR: u8 = 13;
    pub const NEON_TRIM: u8 = 14;
    pub const HAZARD_STRIPE: u8 = 15;
    pub const MARBLE_WHITE: u8 = 16;
    pub const MARBLE_BLACK: u8 = 17;
    pub const GRANITE: u8 = 18;
    pub const SANDSTONE: u8 = 19;
    pub const TERRACOTTA: u8 = 20;
    pub const CHECKER_TILE: u8 = 21;
    pub const PARQUET_WOOD: u8 = 22;
    pub const DARK_WALNUT: u8 = 23;
    pub const DIAMOND_PLATE: u8 = 24;
    pub const COPPER_PATINA: u8 = 25;
    pub const GOLD_LEAF: u8 = 26;
    pub const CARBON_FIBER: u8 = 27;
    pub const SCIFI_HULL: u8 = 28;
    pub const GRASS_TURF: u8 = 29;
    pub const DIRT_GRAVEL: u8 = 30;
    pub const LAVA_EMBER: u8 = 31;
    // Expanded Architectural & Luxury (32..39)
    pub const SLATE_ROOF: u8 = 32;
    pub const TRAVERTINE: u8 = 33;
    pub const BASALT_HEX: u8 = 34;
    pub const MOSAIC_TILE: u8 = 35;
    pub const STUCCO_CREAM: u8 = 36;
    pub const ACOUSTIC_FOAM: u8 = 37;
    pub const SUBWAY_TILE: u8 = 38;
    pub const TERRAZZO: u8 = 39;
    // Expanded Wood & Interior Textiles (40..45)
    pub const BAMBOO_SLATS: u8 = 40;
    pub const MAHOGANY: u8 = 41;
    pub const WEATHERED_TIMBER: u8 = 42;
    pub const VELVET_CRIMSON: u8 = 43;
    pub const TATAMI_MAT: u8 = 44;
    pub const LEATHER_TUFTED: u8 = 45;
    // Expanded Metals & Industrial (46..51)
    pub const CORRUGATED_METAL: u8 = 46;
    pub const BRASS_TRIM: u8 = 47;
    pub const CHROME_RIBBED: u8 = 48;
    pub const ANODIZED_TITANIUM: u8 = 49;
    pub const CAST_IRON: u8 = 50;
    pub const CHAINLINK_GRATE: u8 = 51;
    // Expanded Sci-Fi, Cyberpunk & Arcane FX (52..57)
    pub const HEX_ENERGY_GRID: u8 = 52;
    pub const CIRCUIT_BOARD: u8 = 53;
    pub const HOLO_GLASS: u8 = 54;
    pub const NEON_MAGENTA: u8 = 55;
    pub const RUNE_STONE: u8 = 56;
    pub const BIO_CHITIN: u8 = 57;
    // Expanded Nature, Biomes & Terrain (58..63)
    pub const SNOW_PACK: u8 = 58;
    pub const GLACIER_ICE: u8 = 59;
    pub const DESERT_SAND: u8 = 60;
    pub const MOSSY_STONE: u8 = 61;
    pub const WATER_RIPPLE: u8 = 62;
    pub const OBSIDIAN_GLASS: u8 = 63;
    // 64..75: Architectural & Urban Surfaces (12)
    pub const LIMESTONE_ASHLAR: u8 = 64;
    pub const RED_SLATE: u8 = 65;
    pub const HERRINGBONE_BRICK: u8 = 66;
    pub const STUCCO_TERRACOTTA: u8 = 67;
    pub const CONCRETE_RIBBED: u8 = 68;
    pub const CONCRETE_WET: u8 = 69;
    pub const ASPHALT_CRACKED: u8 = 70;
    pub const SIDEWALK_PAVER: u8 = 71;
    pub const CERAMIC_EMERALD: u8 = 72;
    pub const CERAMIC_COBALT: u8 = 73;
    pub const PORCELAIN_IVORY: u8 = 74;
    pub const PLASTER_VENETIAN: u8 = 75;
    // 76..85: Gemstones, Minerals & Ancient Masonry (10)
    pub const JADE_POLISHED: u8 = 76;
    pub const MALACHITE_VEIN: u8 = 77;
    pub const LAPIS_LAZULI: u8 = 78;
    pub const AMETHYST_GEODE: u8 = 79;
    pub const ONYX_BANDED: u8 = 80;
    pub const ALABASTER_GLOW: u8 = 81;
    pub const BASALT_ROUGH: u8 = 82;
    pub const LIMESTONE_CARVED: u8 = 83;
    pub const EGYPTIAN_SANDSTONE: u8 = 84;
    pub const TEMPLE_MOSAIC: u8 = 85;
    // 86..97: Woods, Fabrics, Carpets & Interiors (12)
    pub const CHERRY_WOOD: u8 = 86;
    pub const BIRCH_PLYWOOD: u8 = 87;
    pub const EBONY_LACQUER: u8 = 88;
    pub const CORK_PANEL: u8 = 89;
    pub const WICKER_WEAVE: u8 = 90;
    pub const LINEN_CREAM: u8 = 91;
    pub const SILK_ROYAL_BLUE: u8 = 92;
    pub const DENIM_INDIGO: u8 = 93;
    pub const TARTAN_PLAID: u8 = 94;
    pub const CARPET_PLUSH_RED: u8 = 95;
    pub const CARPET_CYBER_GRID: u8 = 96;
    pub const RUBBER_MAT: u8 = 97;
    // 98..109: Metals, Tech & Heavy Industrial (12)
    pub const GALVANIZED_STEEL: u8 = 98;
    pub const COPPER_BRUSHED: u8 = 99;
    pub const BRONZE_AGED: u8 = 100;
    pub const TITANIUM_HEX: u8 = 101;
    pub const CARBON_KEVLAR: u8 = 102;
    pub const STEEL_RIVETED: u8 = 103;
    pub const HAZARD_BIO_GREEN: u8 = 104;
    pub const SOLAR_CELL_BLUE: u8 = 105;
    pub const VENT_LOUVER: u8 = 106;
    pub const PIPE_INSULATED: u8 = 107;
    pub const GOLD_FILIGREE: u8 = 108;
    pub const CHROME_MIRROR_HEX: u8 = 109;
    // 110..119: Sci-Fi, Holographic, Neon & Physics Pads (10)
    pub const NEON_EMERALD: u8 = 110;
    pub const NEON_AMBER: u8 = 111;
    pub const NEON_VIOLET: u8 = 112;
    pub const PLASMA_CONDUIT: u8 = 113;
    pub const QUANTUM_LATTICE: u8 = 114;
    pub const VOID_STARFIELD: u8 = 115;
    pub const FORCEFIELD_AMBER: u8 = 116;
    pub const HOLO_SCANLINE: u8 = 117;
    pub const REACTOR_CORE_WALL: u8 = 118;
    pub const TRAMPOLINE_PAD: u8 = 119;
    // 120..127: Biomes, Liquids, Ice & Organic Terrain (8)
    pub const DEEP_WATER: u8 = 120;
    pub const FROZEN_POND: u8 = 121;
    pub const MUD_WET: u8 = 122;
    pub const AUTUMN_LEAVES: u8 = 123;
    pub const PINE_NEEDLES: u8 = 124;
    pub const CORAL_PINK: u8 = 125;
    pub const VOLCANIC_ASH: u8 = 126;
    pub const MOSS_VELVET: u8 = 127;
    /// Special ceiling material indicating open outdoor sky (rays enter atmospheric sky + sun).
    pub const SKY: u8 = 255;

    pub const COUNT: u8 = 128;

    pub const ALL_NAMES: [(&str, u8); 128] = [
        ("concrete", CONCRETE),
        ("carpet", CARPET),
        ("wallpaper", WALLPAPER),
        ("ceil_tile", CEIL_TILE),
        ("white_tile", WHITE_TILE),
        ("brushed_steel", BRUSHED_STEEL),
        ("wood_planks", WOOD_PLANKS),
        ("brick", BRICK),
        ("plaster", PLASTER),
        ("asphalt", ASPHALT),
        ("cobblestone", COBBLESTONE),
        ("rusted_iron", RUSTED_IRON),
        ("glass_panel", GLASS_PANEL),
        ("mirror", MIRROR),
        ("neon_trim", NEON_TRIM),
        ("hazard_stripe", HAZARD_STRIPE),
        ("marble_white", MARBLE_WHITE),
        ("marble_black", MARBLE_BLACK),
        ("granite", GRANITE),
        ("sandstone", SANDSTONE),
        ("terracotta", TERRACOTTA),
        ("checker_tile", CHECKER_TILE),
        ("parquet_wood", PARQUET_WOOD),
        ("dark_walnut", DARK_WALNUT),
        ("diamond_plate", DIAMOND_PLATE),
        ("copper_patina", COPPER_PATINA),
        ("gold_leaf", GOLD_LEAF),
        ("carbon_fiber", CARBON_FIBER),
        ("scifi_hull", SCIFI_HULL),
        ("grass_turf", GRASS_TURF),
        ("dirt_gravel", DIRT_GRAVEL),
        ("lava_ember", LAVA_EMBER),
        ("slate_roof", SLATE_ROOF),
        ("travertine", TRAVERTINE),
        ("basalt_hex", BASALT_HEX),
        ("mosaic_tile", MOSAIC_TILE),
        ("stucco_cream", STUCCO_CREAM),
        ("acoustic_foam", ACOUSTIC_FOAM),
        ("subway_tile", SUBWAY_TILE),
        ("terrazzo", TERRAZZO),
        ("bamboo_slats", BAMBOO_SLATS),
        ("mahogany", MAHOGANY),
        ("weathered_timber", WEATHERED_TIMBER),
        ("velvet_crimson", VELVET_CRIMSON),
        ("tatami_mat", TATAMI_MAT),
        ("leather_tufted", LEATHER_TUFTED),
        ("corrugated_metal", CORRUGATED_METAL),
        ("brass_trim", BRASS_TRIM),
        ("chrome_ribbed", CHROME_RIBBED),
        ("anodized_titanium", ANODIZED_TITANIUM),
        ("cast_iron", CAST_IRON),
        ("chainlink_grate", CHAINLINK_GRATE),
        ("hex_energy_grid", HEX_ENERGY_GRID),
        ("circuit_board", CIRCUIT_BOARD),
        ("holo_glass", HOLO_GLASS),
        ("neon_magenta", NEON_MAGENTA),
        ("rune_stone", RUNE_STONE),
        ("bio_chitin", BIO_CHITIN),
        ("snow_pack", SNOW_PACK),
        ("glacier_ice", GLACIER_ICE),
        ("desert_sand", DESERT_SAND),
        ("mossy_stone", MOSSY_STONE),
        ("water_ripple", WATER_RIPPLE),
        ("obsidian_glass", OBSIDIAN_GLASS),
        ("limestone_ashlar", LIMESTONE_ASHLAR),
        ("red_slate", RED_SLATE),
        ("herringbone_brick", HERRINGBONE_BRICK),
        ("stucco_terracotta", STUCCO_TERRACOTTA),
        ("concrete_ribbed", CONCRETE_RIBBED),
        ("concrete_wet", CONCRETE_WET),
        ("asphalt_cracked", ASPHALT_CRACKED),
        ("sidewalk_paver", SIDEWALK_PAVER),
        ("ceramic_emerald", CERAMIC_EMERALD),
        ("ceramic_cobalt", CERAMIC_COBALT),
        ("porcelain_ivory", PORCELAIN_IVORY),
        ("plaster_venetian", PLASTER_VENETIAN),
        ("jade_polished", JADE_POLISHED),
        ("malachite_vein", MALACHITE_VEIN),
        ("lapis_lazuli", LAPIS_LAZULI),
        ("amethyst_geode", AMETHYST_GEODE),
        ("onyx_banded", ONYX_BANDED),
        ("alabaster_glow", ALABASTER_GLOW),
        ("basalt_rough", BASALT_ROUGH),
        ("limestone_carved", LIMESTONE_CARVED),
        ("egyptian_sandstone", EGYPTIAN_SANDSTONE),
        ("temple_mosaic", TEMPLE_MOSAIC),
        ("cherry_wood", CHERRY_WOOD),
        ("birch_plywood", BIRCH_PLYWOOD),
        ("ebony_lacquer", EBONY_LACQUER),
        ("cork_panel", CORK_PANEL),
        ("wicker_weave", WICKER_WEAVE),
        ("linen_cream", LINEN_CREAM),
        ("silk_royal_blue", SILK_ROYAL_BLUE),
        ("denim_indigo", DENIM_INDIGO),
        ("tartan_plaid", TARTAN_PLAID),
        ("carpet_plush_red", CARPET_PLUSH_RED),
        ("carpet_cyber_grid", CARPET_CYBER_GRID),
        ("rubber_mat", RUBBER_MAT),
        ("galvanized_steel", GALVANIZED_STEEL),
        ("copper_brushed", COPPER_BRUSHED),
        ("bronze_aged", BRONZE_AGED),
        ("titanium_hex", TITANIUM_HEX),
        ("carbon_kevlar", CARBON_KEVLAR),
        ("steel_riveted", STEEL_RIVETED),
        ("hazard_bio_green", HAZARD_BIO_GREEN),
        ("solar_cell_blue", SOLAR_CELL_BLUE),
        ("vent_louver", VENT_LOUVER),
        ("pipe_insulated", PIPE_INSULATED),
        ("gold_filigree", GOLD_FILIGREE),
        ("chrome_mirror_hex", CHROME_MIRROR_HEX),
        ("neon_emerald", NEON_EMERALD),
        ("neon_amber", NEON_AMBER),
        ("neon_violet", NEON_VIOLET),
        ("plasma_conduit", PLASMA_CONDUIT),
        ("quantum_lattice", QUANTUM_LATTICE),
        ("void_starfield", VOID_STARFIELD),
        ("forcefield_amber", FORCEFIELD_AMBER),
        ("holo_scanline", HOLO_SCANLINE),
        ("reactor_core_wall", REACTOR_CORE_WALL),
        ("trampoline_pad", TRAMPOLINE_PAD),
        ("deep_water", DEEP_WATER),
        ("frozen_pond", FROZEN_POND),
        ("mud_wet", MUD_WET),
        ("autumn_leaves", AUTUMN_LEAVES),
        ("pine_needles", PINE_NEEDLES),
        ("coral_pink", CORAL_PINK),
        ("volcanic_ash", VOLCANIC_ASH),
        ("moss_velvet", MOSS_VELVET),
    ];

    pub fn from_name(name: &str) -> Option<u8> {
        let lower = name.trim().to_ascii_lowercase();
        for (slug, id) in ALL_NAMES {
            if lower == slug {
                return Some(id);
            }
        }
        match lower.as_str() {
            "ceiling" | "acoustic_tile" => Some(CEIL_TILE),
            "tile" | "ceramic_tile" => Some(WHITE_TILE),
            "steel" | "metal" => Some(BRUSHED_STEEL),
            "wood" => Some(WOOD_PLANKS),
            "drywall" => Some(PLASTER),
            "stone" => Some(COBBLESTONE),
            "rust" => Some(RUSTED_IRON),
            "glass" => Some(GLASS_PANEL),
            "chrome" => Some(MIRROR),
            "neon" | "emissive" => Some(NEON_TRIM),
            "hazard" => Some(HAZARD_STRIPE),
            "marble" => Some(MARBLE_WHITE),
            "checker" => Some(CHECKER_TILE),
            "parquet" => Some(PARQUET_WOOD),
            "walnut" => Some(DARK_WALNUT),
            "copper" => Some(COPPER_PATINA),
            "gold" | "brass" => Some(GOLD_LEAF),
            "carbon" => Some(CARBON_FIBER),
            "hull" | "scifi" => Some(SCIFI_HULL),
            "grass" | "lawn" | "moss" => Some(GRASS_TURF),
            "dirt" | "gravel" | "earth" => Some(DIRT_GRAVEL),
            "lava" | "magma" => Some(LAVA_EMBER),
            "slate" => Some(SLATE_ROOF),
            "basalt" => Some(BASALT_HEX),
            "mosaic" => Some(MOSAIC_TILE),
            "stucco" => Some(STUCCO_CREAM),
            "foam" => Some(ACOUSTIC_FOAM),
            "subway" => Some(SUBWAY_TILE),
            "bamboo" => Some(BAMBOO_SLATS),
            "velvet" => Some(VELVET_CRIMSON),
            "tatami" => Some(TATAMI_MAT),
            "leather" => Some(LEATHER_TUFTED),
            "corrugated" => Some(CORRUGATED_METAL),
            "titanium" => Some(ANODIZED_TITANIUM),
            "iron" => Some(CAST_IRON),
            "grate" => Some(CHAINLINK_GRATE),
            "hex_grid" | "energy_grid" => Some(HEX_ENERGY_GRID),
            "pcb" | "circuit" => Some(CIRCUIT_BOARD),
            "holo" => Some(HOLO_GLASS),
            "magenta_neon" => Some(NEON_MAGENTA),
            "runes" => Some(RUNE_STONE),
            "chitin" => Some(BIO_CHITIN),
            "snow" => Some(SNOW_PACK),
            "ice" => Some(GLACIER_ICE),
            "sand" => Some(DESERT_SAND),
            "water" => Some(WATER_RIPPLE),
            "obsidian" => Some(OBSIDIAN_GLASS),
            "limestone" => Some(LIMESTONE_ASHLAR),
            "jade" => Some(JADE_POLISHED),
            "malachite" => Some(MALACHITE_VEIN),
            "lapis" => Some(LAPIS_LAZULI),
            "amethyst" => Some(AMETHYST_GEODE),
            "onyx" => Some(ONYX_BANDED),
            "alabaster" => Some(ALABASTER_GLOW),
            "cherry" => Some(CHERRY_WOOD),
            "birch" => Some(BIRCH_PLYWOOD),
            "ebony" => Some(EBONY_LACQUER),
            "cork" => Some(CORK_PANEL),
            "wicker" => Some(WICKER_WEAVE),
            "linen" => Some(LINEN_CREAM),
            "silk" => Some(SILK_ROYAL_BLUE),
            "denim" => Some(DENIM_INDIGO),
            "tartan" => Some(TARTAN_PLAID),
            "rubber" => Some(RUBBER_MAT),
            "bronze" => Some(BRONZE_AGED),
            "kevlar" => Some(CARBON_KEVLAR),
            "solar" => Some(SOLAR_CELL_BLUE),
            "trampoline" | "bounce_pad" => Some(TRAMPOLINE_PAD),
            "mud" => Some(MUD_WET),
            "coral" => Some(CORAL_PINK),
            "ash" => Some(VOLCANIC_ASH),
            "sky" | "open_sky" => Some(SKY),
            _ => None,
        }
    }

    pub fn name(id: u8) -> &'static str {
        if id == SKY {
            return "sky";
        }
        ALL_NAMES.get(id as usize).map(|&(n, _)| n).unwrap_or("concrete")
    }
}

/// 32 Built-in solid AABB architectural prop presets stored inline per cell.
pub mod prop {
    pub const NONE: u8 = 0;
    pub const CABINET: u8 = 1;
    pub const CRATES: u8 = 2;
    pub const DESK: u8 = 3;
    pub const COLUMN: u8 = 4;
    pub const SHELF: u8 = 5;
    pub const TERMINAL: u8 = 6;
    pub const PEDESTAL: u8 = 7;
    pub const BARREL_CLUSTER: u8 = 8;
    pub const BENCH: u8 = 9;
    pub const WORKBENCH: u8 = 10;
    pub const SERVER_RACK: u8 = 11;
    pub const ALTAR_BLOCK: u8 = 12;
    pub const PLANTER_BOX: u8 = 13;
    pub const BARRICADE: u8 = 14;
    pub const LOCKER_BANK: u8 = 15;
    pub const COUNTER: u8 = 16;
    pub const DISPLAY_CASE: u8 = 17;
    pub const CONVEYOR: u8 = 18;
    pub const STORAGE_TANK: u8 = 19;
    pub const BOOKCASE: u8 = 20;
    pub const PILLAR_BASE: u8 = 21;
    pub const STAIR_STEP: u8 = 22;
    pub const KIOSK_BOOTH: u8 = 23;
    pub const FOUNTAIN_BLOCK: u8 = 24;
    pub const WELL_HEAD: u8 = 25;
    pub const BRIDGE_ARCH: u8 = 26;
    pub const CONTROL_DESK: u8 = 27;
    pub const BOILER_UNIT: u8 = 28;
    pub const CAULDRON_STAND: u8 = 29;
    pub const ANVIL_BLOCK: u8 = 30;
    pub const TELEPORT_DAIS: u8 = 31;
    pub const COUNT: u8 = 32;

    pub fn from_name(name: &str) -> Option<u8> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Some(NONE),
            "cabinet" => Some(CABINET),
            "crates" | "crate" => Some(CRATES),
            "desk" | "table" => Some(DESK),
            "column" | "pillar" => Some(COLUMN),
            "shelf" | "rack" => Some(SHELF),
            "terminal" | "console" => Some(TERMINAL),
            "pedestal" => Some(PEDESTAL),
            "barrel_cluster" | "barrels" | "barrel" => Some(BARREL_CLUSTER),
            "bench" => Some(BENCH),
            "workbench" => Some(WORKBENCH),
            "server_rack" | "server" => Some(SERVER_RACK),
            "altar_block" | "altar" => Some(ALTAR_BLOCK),
            "planter_box" | "planter" => Some(PLANTER_BOX),
            "barricade" | "barrier" => Some(BARRICADE),
            "locker_bank" | "lockers" => Some(LOCKER_BANK),
            "counter" | "reception" => Some(COUNTER),
            "display_case" | "vitrine" => Some(DISPLAY_CASE),
            "conveyor" => Some(CONVEYOR),
            "storage_tank" | "tank" => Some(STORAGE_TANK),
            "bookcase" | "bookshelf" => Some(BOOKCASE),
            "pillar_base" | "plinth" => Some(PILLAR_BASE),
            "stair_step" | "steps" => Some(STAIR_STEP),
            "kiosk_booth" | "kiosk" => Some(KIOSK_BOOTH),
            "fountain_block" | "fountain" => Some(FOUNTAIN_BLOCK),
            "well_head" | "well" => Some(WELL_HEAD),
            "bridge_arch" | "bridge" => Some(BRIDGE_ARCH),
            "control_desk" => Some(CONTROL_DESK),
            "boiler_unit" | "boiler" => Some(BOILER_UNIT),
            "cauldron_stand" | "cauldron" => Some(CAULDRON_STAND),
            "anvil_block" | "anvil" => Some(ANVIL_BLOCK),
            "teleport_dais" | "dais" => Some(TELEPORT_DAIS),
            _ => None,
        }
    }
}

/// 32 Built-in wall signage and surface decoration atlas IDs (`4x8` atlas).
pub mod decor {
    pub const NONE: u8 = 0;
    pub const ARROW_LEFT: u8 = 1;
    pub const ARROW_RIGHT: u8 = 2;
    pub const EXIT_SIGN: u8 = 3;
    pub const ROOM_PLAQUE: u8 = 4;
    pub const HAZARD_PLACARD: u8 = 5;
    pub const SCRAWL: u8 = 6;
    pub const OUTLET: u8 = 7;
    pub const NOTICE: u8 = 8;
    pub const VENT_GRILLE: u8 = 9;
    pub const MIRROR_FRAME: u8 = 10;
    pub const FIRE_ALARM: u8 = 11;
    pub const SECURITY_POSTER: u8 = 12;
    pub const BIOHAZARD_SIGN: u8 = 13;
    pub const CONTROL_PANEL: u8 = 14;
    pub const PIPE_CONDUIT: u8 = 15;
    pub const NPC_BULLETIN: u8 = 16;
    pub const SECTOR_MAP: u8 = 17;
    pub const NEON_SIGN: u8 = 18;
    pub const WANTED_POSTER: u8 = 19;
    pub const MEDBAY_CROSS: u8 = 20;
    pub const CLOCK_FACE: u8 = 21;
    pub const ARCANE_BANNER: u8 = 22;
    pub const CAMERA_MOUNT: u8 = 23;
    pub const RADIATION_SIGN: u8 = 24;
    pub const LAB_CHART: u8 = 25;
    pub const GRAFFITI_TAG: u8 = 26;
    pub const ELEVATOR_SIGN: u8 = 27;
    pub const TAPESTRY_RED: u8 = 28;
    pub const STAINED_ROSE: u8 = 29;
    pub const CIRCUIT_PANEL: u8 = 30;
    pub const AIRLOCK_STATUS: u8 = 31;
    pub const COUNT: u8 = 32;

    pub fn from_name(name: &str) -> Option<u8> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Some(NONE),
            "arrow_left" => Some(ARROW_LEFT),
            "arrow_right" => Some(ARROW_RIGHT),
            "exit_sign" | "exit" => Some(EXIT_SIGN),
            "room_plaque" | "number" => Some(ROOM_PLAQUE),
            "hazard_placard" | "hazard" => Some(HAZARD_PLACARD),
            "scrawl" => Some(SCRAWL),
            "outlet" => Some(OUTLET),
            "notice" => Some(NOTICE),
            "vent_grille" | "vent" => Some(VENT_GRILLE),
            "mirror_frame" | "mirror" => Some(MIRROR_FRAME),
            "fire_alarm" | "alarm" => Some(FIRE_ALARM),
            "security_poster" | "poster" => Some(SECURITY_POSTER),
            "biohazard_sign" | "biohazard" => Some(BIOHAZARD_SIGN),
            "control_panel" | "breaker" => Some(CONTROL_PANEL),
            "pipe_conduit" | "pipes" => Some(PIPE_CONDUIT),
            "npc_bulletin" | "bulletin" => Some(NPC_BULLETIN),
            "sector_map" | "map" => Some(SECTOR_MAP),
            "neon_sign" | "neon" => Some(NEON_SIGN),
            "wanted_poster" | "bounty" => Some(WANTED_POSTER),
            "medbay_cross" | "medical" => Some(MEDBAY_CROSS),
            "clock_face" | "clock" => Some(CLOCK_FACE),
            "arcane_banner" | "banner" => Some(ARCANE_BANNER),
            "camera_mount" | "cctv" => Some(CAMERA_MOUNT),
            "radiation_sign" | "radiation" => Some(RADIATION_SIGN),
            "lab_chart" | "chart" => Some(LAB_CHART),
            "graffiti_tag" | "graffiti" => Some(GRAFFITI_TAG),
            "elevator_sign" | "elevator" => Some(ELEVATOR_SIGN),
            "tapestry_red" | "tapestry" => Some(TAPESTRY_RED),
            "stained_rose" | "rose_window" => Some(STAINED_ROSE),
            "circuit_panel" => Some(CIRCUIT_PANEL),
            "airlock_status" | "airlock" => Some(AIRLOCK_STATUS),
            _ => None,
        }
    }
}

/// 28 Built-in floor decal IDs (`4x7` atlas: markers, puddles, runes, ice, acid, jump pads, magic arrays).
pub mod decal {
    pub const NONE: u8 = 0;
    pub const MARKER: u8 = 1;
    pub const STAIN: u8 = 2;
    pub const PUDDLE: u8 = 3;
    pub const HAZARD_BOX: u8 = 4;
    pub const FLOOR_ARROW: u8 = 5;
    pub const MANHOLE_COVER: u8 = 6;
    pub const OIL_SLICK: u8 = 7;
    pub const RUNE_CIRCLE: u8 = 8;
    pub const CROSSWALK_STRIPE: u8 = 9;
    pub const SCORCH_MARK: u8 = 10;
    pub const MOSS_PATCH: u8 = 11;
    pub const FOOTPRINTS: u8 = 12;
    pub const GRATE_COVER: u8 = 13;
    pub const CABLE_BUNDLE: u8 = 14;
    pub const SUMMON_SIGIL: u8 = 15;
    pub const HELIPAD_H: u8 = 16;
    pub const CRACKED_TILE: u8 = 17;
    pub const PETAL_SCATTER: u8 = 18;
    pub const ENERGY_SCORCH: u8 = 19;
    pub const ICE_PATCH: u8 = 20;
    pub const ACID_POOL: u8 = 21;
    pub const WATER_DRAIN: u8 = 22;
    pub const TIRE_TRACKS: u8 = 23;
    pub const SNOW_DRIFT: u8 = 24;
    pub const ASH_SCATTER: u8 = 25;
    pub const JUMP_CHEVRON: u8 = 26;
    pub const MAGIC_ARRAY: u8 = 27;
    /// Built-in decals (with `NONE`); decals added from data (`assets/decals/*.png` or
    /// `AssetRegistry::add_decal`) take the ids from `COUNT` up.
    pub const COUNT: u8 = 28;
    /// Most decal ids, built-in and added (ids are `u8`, `NONE` included).
    pub const MAX_KINDS: usize = 256;

    pub fn from_name(name: &str) -> Option<u8> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Some(NONE),
            "marker" | "chalk" => Some(MARKER),
            "stain" => Some(STAIN),
            "puddle" | "water" => Some(PUDDLE),
            "hazard_box" | "hazard" => Some(HAZARD_BOX),
            "floor_arrow" | "arrow" => Some(FLOOR_ARROW),
            "manhole_cover" | "manhole" => Some(MANHOLE_COVER),
            "oil_slick" | "oil" => Some(OIL_SLICK),
            "rune_circle" | "rune" | "sigil" => Some(RUNE_CIRCLE),
            "crosswalk_stripe" | "crosswalk" => Some(CROSSWALK_STRIPE),
            "scorch_mark" | "scorch" => Some(SCORCH_MARK),
            "moss_patch" | "moss" => Some(MOSS_PATCH),
            "footprints" | "tracks" => Some(FOOTPRINTS),
            "grate_cover" | "grate" => Some(GRATE_COVER),
            "cable_bundle" | "cables" => Some(CABLE_BUNDLE),
            "summon_sigil" | "summon" => Some(SUMMON_SIGIL),
            "helipad_h" | "helipad" => Some(HELIPAD_H),
            "cracked_tile" | "crack" => Some(CRACKED_TILE),
            "petal_scatter" | "petals" => Some(PETAL_SCATTER),
            "energy_scorch" | "plasma_mark" => Some(ENERGY_SCORCH),
            "ice_patch" => Some(ICE_PATCH),
            "acid_pool" | "acid" => Some(ACID_POOL),
            "water_drain" | "drain" => Some(WATER_DRAIN),
            "tire_tracks" | "tracks_tire" => Some(TIRE_TRACKS),
            "snow_drift" => Some(SNOW_DRIFT),
            "ash_scatter" => Some(ASH_SCATTER),
            "jump_chevron" | "boost_pad" => Some(JUMP_CHEVRON),
            "magic_array" => Some(MAGIC_ARRAY),
            _ => None,
        }
    }
}

/// Per-cell semantic bitflags.
pub mod flag {
    pub const NO_SPAWN: u16 = 1 << 0;
    pub const ONE_WAY: u16 = 1 << 1;
    pub const SHOWCASE: u16 = 1 << 2;
    pub const MAIN_PATH: u16 = 1 << 3;
    pub const TRIGGER_ZONE: u16 = 1 << 4;
    /// Void cell: falling to its floor is fatal (player dies, NPCs, actors and loose bodies are
    /// removed) and it counts as unreachable ground. Set from the blueprint `[void] rooms`.
    /// CPU-only meaning: the bit reaches the GPU cell record but no shader reads it.
    pub const VOID: u16 = 1 << 5;
    /// Open-sky area (set by `WorldBuilder::open_boundary`). For rays only: an unlinked edge marked as
    /// the world's edge ([`OPEN_BOUNDARY_EDGE0`]) has no slab if its kind is `Wall`, and a ray leaving
    /// through it ends in sky; a sun shadow ray that runs out of range in this cell is lit. Bodies are
    /// still stopped at the edge; physics ray casts hit the edge plane as `Surf::Sky`.
    pub const OPEN_BOUNDARY: u16 = 1 << 6;
    /// Edge 0 of an [`OPEN_BOUNDARY`] cell is the world's edge; edge `e` is `OPEN_BOUNDARY_EDGE0 << e`
    /// (bits 7-10). Recorded by `WorldBuilder::open_boundary` for the patch's outer-ring edges that
    /// are unlinked when it runs, and cleared by the builder's links, so the walls that portals and
    /// links leave behind later stay walls. [`OPEN_BOUNDARY`] set by hand without these bits opens
    /// no edge.
    pub const OPEN_BOUNDARY_EDGE0: u16 = 1 << 7;
}
