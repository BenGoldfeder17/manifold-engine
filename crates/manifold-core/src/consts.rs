//! Engine-wide geometric constants, 32 built-in PBR material IDs, 16 prop shapes, 16 wall decors, and 12 decals.

/// Physical scale of one unit cell in meters (1.0 cell = 2.0 meters by default).
pub const CELL_METERS: f32 = 2.0;

/// Half-thickness of a wall slab inside each sharing cell (0.06 cell = 12 cm per side, 24 cm total wall).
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

/// 32 Built-in PBR Procedural & Starter Content Material IDs (`0..32`, plus `SKY = 255`).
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
    /// Special ceiling material indicating open outdoor sky (rays enter atmospheric sky + sun).
    pub const SKY: u8 = 255;

    pub const COUNT: u8 = 32;

    pub const ALL_NAMES: [(&str, u8); 32] = [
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
            "sky" | "open_sky" => Some(SKY),
            _ => None,
        }
    }

    pub fn name(id: u8) -> &'static str {
        if id == SKY {
            return "sky";
        }
        ALL_NAMES
            .get(id as usize)
            .map(|&(n, _)| n)
            .unwrap_or("concrete")
    }
}

/// 16 Built-in solid AABB architectural prop presets stored inline per cell.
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
    pub const COUNT: u8 = 16;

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
            _ => None,
        }
    }
}

/// 16 Built-in wall signage and surface decoration atlas IDs (`4x4` atlas).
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
    pub const COUNT: u8 = 16;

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
            _ => None,
        }
    }
}

/// 12 Built-in floor decal IDs (`4x3` atlas: markers, stains, puddles, oil slicks, arcane runes, crosswalks).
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
    pub const COUNT: u8 = 12;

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
}
