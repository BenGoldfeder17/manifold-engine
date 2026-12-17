//! Extended 64 PBR Materials (`64..127`, bringing Manifold Engine to 128 built-in PBR surfaces / 384 seamless texture maps)
//! plus compact parameterized band-limited WGSL shading helpers so GPU shader compile times remain ultra-fast (<30ms).

use crate::materials::MaterialAssetDef;
use manifold_core::consts::mat;

/// Build material definitions for IDs `64..127` (Architectural/Urban, Gemstones/Ancient, Woods/Fabrics, Metals/Industrial, Sci-Fi/Physics Pads, Biomes/Liquids).
#[rustfmt::skip]
pub fn extended_64_material_defs() -> Vec<MaterialAssetDef> {
    let mk = |id: u8,
              slug: &str,
              cat: &str,
              name: &str,
              c0: [f32; 3],
              c1: [f32; 3],
              rough: f32,
              metal: f32,
              n_str: f32,
              emit: [f32; 3]| MaterialAssetDef {
        id,
        slug: slug.into(),
        category: cat.into(),
        display_name: name.into(),
        base_color: c0,
        secondary_color: c1,
        roughness: rough,
        metallic: metal,
        normal_strength: n_str,
        emissive: emit,
        albedo_map: format!("textures/{slug}_albedo.png"),
        normal_map: format!("textures/{slug}_normal.png"),
        orm_map: format!("textures/{slug}_orm.png"),
    };

    vec![
        // 64..75: Architectural & Urban Surfaces (12)
        mk(mat::LIMESTONE_ASHLAR, "limestone_ashlar", "masonry", "Cut Limestone Ashlar Blocks", [0.80, 0.76, 0.67], [0.58, 0.54, 0.46], 0.78, 0.0, 1.9, [0.0; 3]),
        mk(mat::RED_SLATE, "red_slate", "architectural", "Burgundy Cleft Red Slate", [0.46, 0.22, 0.20], [0.28, 0.14, 0.13], 0.66, 0.04, 2.0, [0.0; 3]),
        mk(mat::HERRINGBONE_BRICK, "herringbone_brick", "masonry", "Herringbone Promenade Paver Brick", [0.60, 0.30, 0.22], [0.44, 0.41, 0.37], 0.84, 0.0, 2.2, [0.0; 3]),
        mk(mat::STUCCO_TERRACOTTA, "stucco_terracotta", "architectural", "Warm Tuscan Terracotta Stucco", [0.78, 0.44, 0.30], [0.64, 0.34, 0.22], 0.86, 0.0, 1.3, [0.0; 3]),
        mk(mat::CONCRETE_RIBBED, "concrete_ribbed", "architectural", "Brutalist Fluted Ribbed Concrete", [0.50, 0.52, 0.54], [0.30, 0.32, 0.35], 0.80, 0.0, 2.4, [0.0; 3]),
        mk(mat::CONCRETE_WET, "concrete_wet", "exterior", "Rain-Slicked Glossy Wet Concrete", [0.28, 0.30, 0.33], [0.16, 0.18, 0.20], 0.14, 0.08, 1.2, [0.0; 3]),
        mk(mat::ASPHALT_CRACKED, "asphalt_cracked", "exterior", "Weathered Cracked Street Asphalt", [0.18, 0.19, 0.21], [0.08, 0.09, 0.10], 0.88, 0.0, 2.3, [0.0; 3]),
        mk(mat::SIDEWALK_PAVER, "sidewalk_paver", "exterior", "Urban Sidewalk Concrete Slabs", [0.62, 0.63, 0.64], [0.36, 0.37, 0.39], 0.79, 0.0, 1.6, [0.0; 3]),
        mk(mat::CERAMIC_EMERALD, "ceramic_emerald", "luxury_stone", "Glazed Emerald Architectural Ceramic", [0.10, 0.48, 0.36], [0.06, 0.26, 0.20], 0.14, 0.08, 1.4, [0.0; 3]),
        mk(mat::CERAMIC_COBALT, "ceramic_cobalt", "luxury_stone", "Royal Cobalt Glazed Pool Tile", [0.10, 0.26, 0.64], [0.68, 0.74, 0.82], 0.13, 0.08, 1.4, [0.0; 3]),
        mk(mat::PORCELAIN_IVORY, "porcelain_ivory", "luxury_stone", "Satin Ivory Museum Porcelain", [0.92, 0.90, 0.84], [0.76, 0.73, 0.68], 0.15, 0.04, 0.9, [0.0; 3]),
        mk(mat::PLASTER_VENETIAN, "plaster_venetian", "architectural", "Burnished Venetian Lime Plaster", [0.85, 0.81, 0.74], [0.72, 0.67, 0.59], 0.38, 0.02, 0.8, [0.0; 3]),
        // 76..85: Gemstones, Minerals & Ancient Masonry (10)
        mk(mat::JADE_POLISHED, "jade_polished", "luxury_stone", "Imperial Polished Nephrite Jade", [0.16, 0.58, 0.42], [0.46, 0.80, 0.64], 0.10, 0.08, 0.8, [0.0; 3]),
        mk(mat::MALACHITE_VEIN, "malachite_vein", "luxury_stone", "Banded Emerald Malachite Mineral", [0.07, 0.44, 0.26], [0.24, 0.74, 0.46], 0.14, 0.10, 1.1, [0.0; 3]),
        mk(mat::LAPIS_LAZULI, "lapis_lazuli", "luxury_stone", "Royal Lapis Lazuli with Pyrite Gold", [0.10, 0.22, 0.62], [0.86, 0.72, 0.28], 0.16, 0.18, 1.0, [0.0; 3]),
        mk(mat::AMETHYST_GEODE, "amethyst_geode", "luxury_stone", "Crystalline Violet Amethyst Geode", [0.44, 0.18, 0.66], [0.78, 0.52, 0.96], 0.12, 0.15, 1.8, [0.18, 0.05, 0.30]),
        mk(mat::ONYX_BANDED, "onyx_banded", "luxury_stone", "Polished Banded Obsidian & Cream Onyx", [0.11, 0.10, 0.12], [0.74, 0.66, 0.54], 0.11, 0.10, 0.9, [0.0; 3]),
        mk(mat::ALABASTER_GLOW, "alabaster_glow", "luxury_stone", "Translucent Warm Honey Alabaster", [0.94, 0.86, 0.70], [0.78, 0.64, 0.44], 0.22, 0.02, 0.7, [0.32, 0.24, 0.12]),
        mk(mat::BASALT_ROUGH, "basalt_rough", "masonry", "Fractured Volcanic Black Basalt", [0.17, 0.18, 0.20], [0.09, 0.10, 0.12], 0.86, 0.04, 2.5, [0.0; 3]),
        mk(mat::LIMESTONE_CARVED, "limestone_carved", "masonry", "Carved Temple Relief Limestone", [0.78, 0.72, 0.60], [0.50, 0.44, 0.34], 0.74, 0.0, 2.3, [0.0; 3]),
        mk(mat::EGYPTIAN_SANDSTONE, "egyptian_sandstone", "masonry", "Gilded Desert Hieroglyph Sandstone", [0.82, 0.66, 0.40], [0.58, 0.42, 0.22], 0.80, 0.05, 2.1, [0.0; 3]),
        mk(mat::TEMPLE_MOSAIC, "temple_mosaic", "luxury_stone", "Sanctuary Gold & Crimson Mosaic", [0.72, 0.20, 0.20], [0.92, 0.76, 0.28], 0.24, 0.28, 1.8, [0.0; 3]),
        // 86..97: Woods, Fabrics, Carpets & Interiors (12)
        mk(mat::CHERRY_WOOD, "cherry_wood", "wood", "Satin Japanese Cherry Blossom Wood", [0.56, 0.26, 0.17], [0.34, 0.14, 0.09], 0.30, 0.0, 1.3, [0.0; 3]),
        mk(mat::BIRCH_PLYWOOD, "birch_plywood", "wood", "Scandinavian Blonde Birch Plywood", [0.80, 0.69, 0.52], [0.64, 0.52, 0.36], 0.48, 0.0, 1.2, [0.0; 3]),
        mk(mat::EBONY_LACQUER, "ebony_lacquer", "wood", "Mirror-Gloss Black Ebony Lacquer", [0.09, 0.08, 0.09], [0.22, 0.16, 0.14], 0.10, 0.08, 0.7, [0.0; 3]),
        mk(mat::CORK_PANEL, "cork_panel", "interior", "Acoustic Natural Cork Wallboard", [0.66, 0.48, 0.30], [0.46, 0.32, 0.18], 0.90, 0.0, 2.1, [0.0; 3]),
        mk(mat::WICKER_WEAVE, "wicker_weave", "interior", "Handwoven Rattan Wicker Lattice", [0.68, 0.50, 0.28], [0.40, 0.26, 0.13], 0.76, 0.0, 2.2, [0.0; 3]),
        mk(mat::LINEN_CREAM, "linen_cream", "interior", "Natural Woven Cream Belgian Linen", [0.88, 0.85, 0.78], [0.74, 0.70, 0.62], 0.92, 0.0, 1.5, [0.0; 3]),
        mk(mat::SILK_ROYAL_BLUE, "silk_royal_blue", "interior", "Lustrous Royal Blue Damask Silk", [0.12, 0.24, 0.58], [0.28, 0.44, 0.78], 0.34, 0.14, 1.1, [0.0; 3]),
        mk(mat::DENIM_INDIGO, "denim_indigo", "interior", "Heavy Twill Indigo Selvedge Denim", [0.18, 0.28, 0.46], [0.30, 0.40, 0.56], 0.88, 0.0, 1.8, [0.0; 3]),
        mk(mat::TARTAN_PLAID, "tartan_plaid", "interior", "Heritage Crimson & Forest Tartan", [0.58, 0.12, 0.14], [0.12, 0.32, 0.18], 0.90, 0.0, 1.6, [0.0; 3]),
        mk(mat::CARPET_PLUSH_RED, "carpet_plush_red", "interior", "Grand Theater Plush Crimson Carpet", [0.54, 0.09, 0.12], [0.34, 0.05, 0.07], 0.96, 0.0, 2.0, [0.0; 3]),
        mk(mat::CARPET_CYBER_GRID, "carpet_cyber_grid", "interior", "Arcade Neon-Grid Geometric Carpet", [0.10, 0.12, 0.22], [0.16, 0.82, 0.94], 0.84, 0.05, 1.6, [0.08, 0.45, 0.65]),
        mk(mat::RUBBER_MAT, "rubber_mat", "industrial", "High-Grip Studded Gym Rubber Mat", [0.15, 0.16, 0.18], [0.25, 0.26, 0.29], 0.68, 0.02, 2.0, [0.0; 3]),
        // 98..109: Metals, Tech & Heavy Industrial (12)
        mk(mat::GALVANIZED_STEEL, "galvanized_steel", "metals", "Spangled Zinc Galvanized Steel Sheet", [0.64, 0.67, 0.71], [0.46, 0.49, 0.54], 0.34, 0.88, 1.3, [0.0; 3]),
        mk(mat::COPPER_BRUSHED, "copper_brushed", "metals", "Anisotropic Brushed Rose Copper", [0.84, 0.50, 0.34], [0.58, 0.32, 0.20], 0.22, 0.95, 1.2, [0.0; 3]),
        mk(mat::BRONZE_AGED, "bronze_aged", "metals", "Burnished Antique Cast Bronze", [0.54, 0.40, 0.22], [0.28, 0.22, 0.14], 0.36, 0.86, 1.5, [0.0; 3]),
        mk(mat::TITANIUM_HEX, "titanium_hex", "metals", "Aerospace Machined Titanium Hex", [0.42, 0.46, 0.52], [0.20, 0.24, 0.29], 0.24, 0.90, 2.1, [0.0; 3]),
        mk(mat::CARBON_KEVLAR, "carbon_kevlar", "scifi", "Ballistic Yellow-Black Carbon Kevlar", [0.14, 0.14, 0.16], [0.78, 0.62, 0.16], 0.28, 0.30, 1.8, [0.0; 3]),
        mk(mat::STEEL_RIVETED, "steel_riveted", "industrial", "Heavy Riveted Naval Bulkhead Steel", [0.40, 0.44, 0.49], [0.22, 0.25, 0.29], 0.44, 0.86, 2.3, [0.0; 3]),
        mk(mat::HAZARD_BIO_GREEN, "hazard_bio_green", "industrial", "Containment Bio-Green Hazard Chevron", [0.24, 0.86, 0.26], [0.10, 0.12, 0.11], 0.44, 0.16, 1.2, [0.12, 0.65, 0.14]),
        mk(mat::SOLAR_CELL_BLUE, "solar_cell_blue", "scifi", "Photovoltaic Monocrystalline Solar Array", [0.08, 0.18, 0.44], [0.72, 0.80, 0.90], 0.12, 0.45, 1.5, [0.0; 3]),
        mk(mat::VENT_LOUVER, "vent_louver", "industrial", "Industrial Slatted HVAC Vent Louver", [0.46, 0.50, 0.55], [0.12, 0.14, 0.16], 0.42, 0.78, 2.6, [0.0; 3]),
        mk(mat::PIPE_INSULATED, "pipe_insulated", "industrial", "Foil-Wrapped Thermal Conduit Jacket", [0.76, 0.78, 0.80], [0.44, 0.46, 0.49], 0.32, 0.72, 1.7, [0.0; 3]),
        mk(mat::GOLD_FILIGREE, "gold_filigree", "metals", "Ornate Baroque Relief Gold Filigree", [0.94, 0.76, 0.26], [0.48, 0.34, 0.10], 0.18, 0.96, 2.2, [0.0; 3]),
        mk(mat::CHROME_MIRROR_HEX, "chrome_mirror_hex", "metals", "Polished Specular Mirror Chrome Hex", [0.90, 0.93, 0.96], [0.42, 0.46, 0.52], 0.04, 0.99, 1.5, [0.0; 3]),
        // 110..119: Sci-Fi, Holographic, Neon & Physics Pads (10)
        mk(mat::NEON_EMERALD, "neon_emerald", "scifi", "Emissive Emerald Reactor Trim", [0.14, 0.94, 0.54], [0.12, 0.15, 0.16], 0.22, 0.35, 1.0, [0.18, 2.20, 1.15]),
        mk(mat::NEON_AMBER, "neon_amber", "scifi", "Emissive Solar Amber Corridor Strip", [1.0, 0.66, 0.12], [0.16, 0.14, 0.12], 0.22, 0.35, 1.0, [2.40, 1.35, 0.18]),
        mk(mat::NEON_VIOLET, "neon_violet", "scifi", "Emissive Ultraviolet Portal Trim", [0.64, 0.24, 1.0], [0.14, 0.12, 0.20], 0.22, 0.35, 1.0, [1.45, 0.42, 2.50]),
        mk(mat::PLASMA_CONDUIT, "plasma_conduit", "scifi", "High-Energy Pulsing Plasma Conduit", [0.14, 0.20, 0.28], [0.22, 0.90, 1.0], 0.18, 0.55, 1.8, [0.35, 1.85, 2.60]),
        mk(mat::QUANTUM_LATTICE, "quantum_lattice", "scifi", "Non-Euclidean Quantum Phase Lattice", [0.10, 0.12, 0.22], [0.76, 0.44, 1.0], 0.14, 0.42, 1.9, [0.85, 0.45, 1.90]),
        mk(mat::VOID_STARFIELD, "void_starfield", "scifi", "Deep Cosmic Void & Starfield Panel", [0.03, 0.04, 0.08], [0.86, 0.92, 1.0], 0.12, 0.15, 0.6, [0.40, 0.55, 0.95]),
        mk(mat::FORCEFIELD_AMBER, "forcefield_amber", "scifi", "Kinetic Amber Repulsor Forcefield", [0.96, 0.64, 0.14], [0.30, 0.18, 0.04], 0.10, 0.25, 1.4, [2.10, 1.18, 0.20]),
        mk(mat::HOLO_SCANLINE, "holo_scanline", "scifi", "Animated Cyan Holographic Scanline", [0.10, 0.72, 0.92], [0.04, 0.22, 0.32], 0.12, 0.20, 1.0, [0.22, 1.40, 1.95]),
        mk(mat::REACTOR_CORE_WALL, "reactor_core_wall", "scifi", "Fusion Containment Reactor Core Wall", [0.18, 0.20, 0.24], [1.0, 0.46, 0.10], 0.28, 0.70, 2.2, [2.30, 0.95, 0.16]),
        mk(mat::TRAMPOLINE_PAD, "trampoline_pad", "scifi", "Kinetic Elastic Trampoline Launch Pad", [0.12, 0.88, 0.66], [0.14, 0.18, 0.24], 0.36, 0.20, 1.9, [0.16, 1.65, 1.10]),
        // 120..127: Biomes, Liquids, Ice & Organic Terrain (8)
        mk(mat::DEEP_WATER, "deep_water", "nature", "Deep Abyssal Ocean Caustic Water", [0.04, 0.22, 0.40], [0.18, 0.56, 0.74], 0.03, 0.14, 1.4, [0.0; 3]),
        mk(mat::FROZEN_POND, "frozen_pond", "nature", "Skating-Rink Clear Frozen Pond Ice", [0.68, 0.88, 0.98], [0.90, 0.97, 1.0], 0.05, 0.10, 1.0, [0.0; 3]),
        mk(mat::MUD_WET, "mud_wet", "nature", "Glossy Rain-Soaked Marshland Mud", [0.24, 0.17, 0.11], [0.14, 0.10, 0.07], 0.26, 0.04, 2.2, [0.0; 3]),
        mk(mat::AUTUMN_LEAVES, "autumn_leaves", "nature", "Fallen Crimson & Amber Autumn Leaves", [0.30, 0.20, 0.11], [0.50, 0.30, 0.12], 0.88, 0.0, 2.3, [0.0; 3]),
        mk(mat::PINE_NEEDLES, "pine_needles", "nature", "Conifer Woodland Pine Needle Floor", [0.34, 0.24, 0.14], [0.22, 0.30, 0.14], 0.92, 0.0, 2.2, [0.0; 3]),
        mk(mat::CORAL_PINK, "coral_pink", "nature", "Porous Tropical Pink Reef Coral", [0.90, 0.44, 0.48], [0.66, 0.24, 0.32], 0.82, 0.0, 2.6, [0.0; 3]),
        mk(mat::VOLCANIC_ASH, "volcanic_ash", "nature", "Charcoal Caldera Volcanic Ash Drift", [0.18, 0.18, 0.20], [0.30, 0.29, 0.31], 0.94, 0.0, 2.0, [0.0; 3]),
        mk(mat::MOSS_VELVET, "moss_velvet", "nature", "Zen Garden Plush Emerald Velvet Moss", [0.14, 0.44, 0.18], [0.28, 0.62, 0.24], 0.94, 0.0, 2.2, [0.0; 3]),
    ]
}

/// CPU PBR texture baker for extended materials `64..127` -> `(albedo, height, ao, roughness, metallic)`.
pub fn sample_pbr_point_ext(
    def: &MaterialAssetDef,
    u: f32,
    v: f32,
    n8: f32,
    n24: f32,
) -> ([f32; 3], f32, f32, f32, f32) {
    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        let t = t.clamp(0.0, 1.0);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    };
    let mut col;
    let height;
    let mut ao = 0.92 + (n8 - 0.5) * 0.12;
    let mut rough = def.roughness;
    let mut metal = def.metallic;

    match def.id {
        // Ashlar / carved stone / sidewalk / slate / ceramic tiles
        mat::LIMESTONE_ASHLAR
        | mat::RED_SLATE
        | mat::SIDEWALK_PAVER
        | mat::CERAMIC_EMERALD
        | mat::CERAMIC_COBALT
        | mat::PORCELAIN_IVORY
        | mat::LIMESTONE_CARVED
        | mat::EGYPTIAN_SANDSTONE => {
            let rows = match def.id {
                mat::RED_SLATE => 6.0,
                mat::CERAMIC_EMERALD | mat::CERAMIC_COBALT => 4.0,
                mat::SIDEWALK_PAVER | mat::PORCELAIN_IVORY => 2.0,
                _ => 4.0,
            };
            let cols = if def.id == mat::SIDEWALK_PAVER || def.id == mat::PORCELAIN_IVORY { 2.0 } else { 3.0 };
            let row = (v * rows).floor();
            let offset =
                if def.id == mat::LIMESTONE_ASHLAR || def.id == mat::RED_SLATE || def.id == mat::EGYPTIAN_SANDSTONE {
                    0.5 * (row % 2.0)
                } else {
                    0.0
                };
            let fu = (u * cols + offset).fract();
            let fv = (v * rows).fract();
            if fu < 0.045 || fv < 0.055 {
                col = def.secondary_color;
                height = 0.18;
                ao = 0.52;
                rough = (def.roughness + 0.35).clamp(0.2, 0.95);
            } else {
                let relief = if def.id == mat::LIMESTONE_CARVED || def.id == mat::EGYPTIAN_SANDSTONE {
                    ((u * 12.0 * std::f32::consts::TAU).sin() * (v * 8.0 * std::f32::consts::TAU).cos() * 0.5 + 0.5)
                        * 0.25
                } else {
                    (n8 - 0.5) * 0.22
                };
                col = mix3(def.base_color, def.secondary_color, relief.abs());
                height = 0.78 + (n24 - 0.5) * 0.16;
            }
        }
        mat::HERRINGBONE_BRICK => {
            let gx = (u * 6.0).floor() as i32;
            let gy = (v * 6.0).floor() as i32;
            let flip = ((gx + gy) & 1) == 1;
            let (su, sv) =
                if flip { ((v * 6.0).fract(), (u * 6.0).fract()) } else { ((u * 6.0).fract(), (v * 6.0).fract()) };
            let mortar = su < 0.07 || (sv * 2.0).fract() < 0.09;
            if mortar {
                col = def.secondary_color;
                height = 0.18;
                ao = 0.54;
                rough = 0.92;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n24 - 0.5) * 0.24);
                height = 0.82 + (n8 - 0.5) * 0.12;
            }
        }
        mat::CONCRETE_RIBBED | mat::VENT_LOUVER | mat::PIPE_INSULATED => {
            let freq = if def.id == mat::VENT_LOUVER { 14.0 } else { 10.0 };
            let coord = if def.id == mat::VENT_LOUVER { v } else { u };
            let rib = (coord * freq * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            col = mix3(def.secondary_color, def.base_color, rib);
            height = 0.20 + rib * 0.72;
            ao = 0.55 + rib * 0.45;
        }
        mat::CONCRETE_WET | mat::ASPHALT_CRACKED => {
            let crack = (1.0 - (n8 - 0.5).abs() * 10.0).clamp(0.0, 1.0);
            if def.id == mat::CONCRETE_WET {
                let puddle = ((n8 - 0.45) * 3.5).clamp(0.0, 1.0);
                col = mix3(def.base_color, def.secondary_color, puddle * 0.65);
                rough = 0.55 - puddle * 0.48;
                height = 0.70 - puddle * 0.25;
            } else {
                col = mix3(def.base_color, def.secondary_color, crack * 0.85);
                height = 0.78 - crack * 0.58;
                ao = 0.92 - crack * 0.45;
            }
        }
        // Polished gemstones & veined minerals
        mat::JADE_POLISHED
        | mat::MALACHITE_VEIN
        | mat::LAPIS_LAZULI
        | mat::AMETHYST_GEODE
        | mat::ONYX_BANDED
        | mat::ALABASTER_GLOW => {
            let turb = n8 * 2.8 + n24 * 0.8;
            let freq = if def.id == mat::MALACHITE_VEIN || def.id == mat::ONYX_BANDED {
                2.0 * std::f32::consts::TAU
            } else {
                std::f32::consts::TAU
            };
            let vein = ((u * freq + v * std::f32::consts::TAU + turb).sin() * 0.5 + 0.5).powf(0.65);
            col = mix3(def.base_color, def.secondary_color, vein * 0.82);
            rough = (def.roughness + (1.0 - vein) * 0.08).clamp(0.04, 0.95);
            if def.id == mat::LAPIS_LAZULI && n24 > 0.84 {
                col = def.secondary_color;
                metal = 0.92;
                rough = 0.14;
            }
            height = 0.75 + vein * 0.20;
        }
        mat::TEMPLE_MOSAIC => {
            let fx = (u * 8.0).fract();
            let fy = (v * 8.0).fract();
            let ix = (u * 8.0).floor() as i32;
            let iy = (v * 8.0).floor() as i32;
            let gold = ((ix + iy) & 1) == 0 || (ix % 4 == 0 && iy % 4 == 0);
            if fx < 0.08 || fy < 0.08 {
                col = [0.22, 0.18, 0.14];
                height = 0.22;
                ao = 0.55;
                rough = 0.85;
            } else {
                col = if gold { def.secondary_color } else { def.base_color };
                metal = if gold { 0.85 } else { 0.10 };
                height = 0.84;
            }
        }
        // Woods, bamboo, wicker, fabrics, plaid, rubber
        mat::CHERRY_WOOD | mat::BIRCH_PLYWOOD | mat::EBONY_LACQUER => {
            let px = (u * 6.0).fract();
            let grain = ((v * 4.0 * std::f32::consts::TAU + n8 * 4.5).sin() * 0.5 + 0.5) * 0.30;
            col = mix3(def.base_color, def.secondary_color, grain);
            if px < 0.035 {
                col = def.secondary_color;
                height = 0.28;
                ao = 0.62;
            } else {
                height = 0.78 + grain * 0.14;
            }
        }
        mat::WICKER_WEAVE | mat::TARTAN_PLAID | mat::DENIM_INDIGO | mat::LINEN_CREAM => {
            let freq = if def.id == mat::WICKER_WEAVE { 12.0 } else { 18.0 };
            let sx = (u * freq * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            let sy = (v * freq * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            let weave = if def.id == mat::TARTAN_PLAID {
                let bx = (u * 4.0).fract() < 0.32;
                let by = (v * 4.0).fract() < 0.32;
                if bx && by {
                    1.0
                } else if bx || by {
                    0.55
                } else {
                    0.10
                }
            } else {
                (sx * 0.5 + sy * 0.5).clamp(0.0, 1.0)
            };
            col = mix3(def.base_color, def.secondary_color, weave);
            height = 0.40 + weave * 0.50;
            ao = 0.70 + weave * 0.30;
        }
        mat::CARPET_CYBER_GRID => {
            let fu = (u * 4.0).fract();
            let fv = (v * 4.0).fract();
            let line = fu < 0.05 || fv < 0.05;
            col = if line { def.secondary_color } else { def.base_color };
            height = if line { 0.80 } else { 0.55 + (n24 - 0.5) * 0.15 };
        }
        mat::RUBBER_MAT => {
            let dx = (u * 10.0).fract() - 0.5;
            let dy = (v * 10.0).fract() - 0.5;
            let stud = ((0.30 - (dx * dx + dy * dy).sqrt()) * 8.0).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, stud);
            height = 0.45 + stud * 0.48;
            rough = 0.72 - stud * 0.22;
        }
        // Hex metals, solar cells, riveted steel, carbon kevlar, filigree
        mat::TITANIUM_HEX | mat::CHROME_MIRROR_HEX => {
            let sx = u * 6.0;
            let sy = v * 6.0;
            let fx = (sx + 0.5 * (sy.floor() % 2.0)).fract() - 0.5;
            let fy = sy.fract() - 0.5;
            let d = (fx.abs() * 1.15 + fy.abs() * 0.65).max(fy.abs() * 1.15);
            let bevel = (d > 0.43) as i32 as f32;
            col = mix3(def.base_color, def.secondary_color, bevel * 0.85);
            height = 0.85 - bevel * 0.60;
            ao = 0.95 - bevel * 0.45;
        }
        mat::CARBON_KEVLAR => {
            let ix = (u * 28.0).floor() as i32;
            let iy = (v * 28.0).floor() as i32;
            let kev = ((ix + iy).rem_euclid(4) == 0) as i32 as f32;
            col = mix3(def.base_color, def.secondary_color, kev * 0.85);
            height = 0.55 + kev * 0.30;
        }
        mat::STEEL_RIVETED | mat::SOLAR_CELL_BLUE => {
            let freq = if def.id == mat::SOLAR_CELL_BLUE { 6.0 } else { 2.0 };
            let fu = (u * freq).fract();
            let fv = (v * freq).fract();
            let seam = fu < 0.04 || fu > 0.96 || fv < 0.04 || fv > 0.96;
            let rivet = def.id == mat::STEEL_RIVETED
                && ((fu - 0.12).hypot(fv - 0.12) < 0.045
                    || (fu - 0.88).hypot(fv - 0.12) < 0.045
                    || (fu - 0.12).hypot(fv - 0.88) < 0.045
                    || (fu - 0.88).hypot(fv - 0.88) < 0.045);
            if seam {
                col = def.secondary_color;
                height = 0.20;
                ao = 0.48;
            } else if rivet {
                col = [0.68, 0.72, 0.76];
                height = 0.96;
                rough = 0.24;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n8 - 0.5) * 0.15);
                height = 0.78;
            }
        }
        mat::HAZARD_BIO_GREEN => {
            let stripe = ((u + v) * 6.0).fract() >= 0.5;
            col = if stripe { def.base_color } else { def.secondary_color };
            height = if stripe { 0.74 } else { 0.62 };
        }
        mat::GOLD_FILIGREE => {
            let scroll = ((u * 8.0 * std::f32::consts::TAU).sin() * (v * 8.0 * std::f32::consts::TAU).cos() * 0.5
                + 0.5)
                .powf(0.8);
            col = mix3(def.secondary_color, def.base_color, scroll);
            height = 0.35 + scroll * 0.60;
            rough = 0.34 - scroll * 0.20;
        }
        // Sci-Fi Neon, Plasma, Quantum, Starfield, Trampoline Pad
        mat::NEON_EMERALD | mat::NEON_AMBER | mat::NEON_VIOLET | mat::PLASMA_CONDUIT => {
            let band = (v * 2.0).fract() > 0.38 && (v * 2.0).fract() < 0.62;
            col = if band { def.base_color } else { def.secondary_color };
            height = if band { 0.88 } else { 0.46 };
            rough = if band { 0.16 } else { 0.45 };
        }
        mat::QUANTUM_LATTICE | mat::FORCEFIELD_AMBER | mat::HOLO_SCANLINE | mat::REACTOR_CORE_WALL => {
            let fu = (u * 5.0).fract() - 0.5;
            let fv = (v * 5.0).fract() - 0.5;
            let grid = (fu.abs() < 0.08 || fv.abs() < 0.08) as i32 as f32;
            let scan = ((v * 18.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.35;
            col = mix3(def.base_color, def.secondary_color, (grid + scan).min(1.0));
            height = 0.50 + grid * 0.42;
        }
        mat::VOID_STARFIELD => {
            let star = if n24 > 0.90 { 1.0 } else { 0.0 };
            col = mix3(def.base_color, def.secondary_color, star);
            height = 0.50 + star * 0.35;
        }
        mat::TRAMPOLINE_PAD => {
            let (u, v) = (u.rem_euclid(1.0), v.rem_euclid(1.0));
            let d = (u - 0.5).hypot(v - 0.5);
            let ring = (d > 0.22 && d < 0.30) || (d > 0.38 && d < 0.44);
            let chev = ((u - 0.5).abs() + (v - 0.5).abs()) < 0.18;
            col = if ring || chev { def.base_color } else { def.secondary_color };
            height = if ring || chev { 0.90 } else { 0.45 };
        }
        // Biomes: deep water, frozen pond, wet mud, autumn leaves, pine needles, coral, volcanic ash, velvet moss
        mat::DEEP_WATER | mat::FROZEN_POND => {
            let rip =
                ((u * 8.0 * std::f32::consts::TAU).sin() * (v * 8.0 * std::f32::consts::TAU).cos() * 0.5 + 0.5) * 0.65;
            col = mix3(def.base_color, def.secondary_color, rip);
            height = 0.55 + rip * 0.25;
            rough = def.roughness;
        }
        mat::AUTUMN_LEAVES => {
            // Brown leaf litter (base) with sparse amber-to-rust leaves (secondary), as WGSL case 123.
            let tile = crate::materials::tile_noise;
            let n1 = tile(u, v, 6, 4570) - 0.5;
            let n2 = tile(u, v, 22, 5294) - 0.5;
            let lf = ((tile(u, v, 26, 5300) - 0.62) / 0.12).clamp(0.0, 1.0);
            let fleck = lf * lf * (3.0 - 2.0 * lf);
            let rust = [
                def.secondary_color[0] * 0.88,
                def.secondary_color[1] * 0.67,
                def.secondary_color[2] * 0.83,
            ];
            let leaf = mix3(def.secondary_color, rust, tile(u, v, 13, 5311));
            let shade = 1.0 + n1 * 0.5 + n2 * 0.4;
            let litter = [def.base_color[0] * shade, def.base_color[1] * shade, def.base_color[2] * shade];
            col = mix3(litter, leaf, fleck);
            height = 0.40 + n2 * 0.5 + fleck * 0.25;
            ao = 0.80 + n1 * 0.2 + fleck * 0.12;
        }
        _ => {
            let patch = (n8 * 0.65 + n24 * 0.35).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, patch);
            height = 0.35 + patch * 0.55;
            ao = 0.72 + patch * 0.28;
        }
    }

    (
        [col[0].clamp(0.0, 1.0), col[1].clamp(0.0, 1.0), col[2].clamp(0.0, 1.0)],
        height.clamp(0.0, 1.0),
        ao.clamp(0.0, 1.0),
        rough.clamp(0.01, 1.0),
        metal.clamp(0.0, 1.0),
    )
}

/// Compact parameterized WGSL procedural shading library for extended materials `64..127`!
/// Uses 6 shared parametric helpers so WGSL compilation stays ultra-fast (<30ms) across all 128 materials.
pub fn materials_wgsl_ext() -> &'static str {
    r#"
fn ext_block(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, grid: vec2<f32>, gw: f32, r0: f32, g0: f32, stagger: bool) -> Surface {
  var s: Surface;
  let row = floor(m.uv.y * grid.y);
  let off = select(0.0, 0.5 * (row % 2.0), stagger);
  let uv2 = vec2<f32>(m.uv.x + off / max(grid.x, 1.0), m.uv.y);
  let seam = mat_grid_line(uv2, grid, gw, fp);
  let n = (mat_periodic_noise(m.uv, 12u, m.mat * 29u + 7u) - 0.5) * 0.10 * mat_band(12.0, fp);
  s.albedo = mix(c0 + vec3<f32>(n), c1, seam);
  s.rough = mix(r0, min(r0 + 0.35, 0.95), seam);
  s.gloss = mix(g0, 0.04, seam);
  s.emissive = vec3<f32>(0.0);
  s.bump = normalize(vec3<f32>(n * 1.8, -n * 1.8, 1.0));
  return s;
}

fn ext_vein(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, freq: f32, r0: f32, g0: f32, emit: vec3<f32>) -> Surface {
  var s: Surface;
  let turb = mat_periodic_noise(m.uv, 6u, m.mat * 31u + 13u) * 2.4;
  let v = clamp(1.0 - pow(abs(sin((m.uv.x * freq + m.uv.y * 2.5) * PI + turb)), 0.38), 0.0, 1.0) * mat_band(freq, fp);
  s.albedo = mix(c0, c1, v * 0.85);
  s.rough = mix(r0, min(r0 + 0.14, 0.9), v);
  s.gloss = g0;
  s.emissive = emit * (0.4 + 0.6 * v);
  s.bump = normalize(vec3<f32>(v * 0.4, -v * 0.4, 1.0));
  return s;
}

fn ext_weave(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, freq: f32, r0: f32, g0: f32, plank: bool) -> Surface {
  var s: Surface;
  var t = 0.0;
  if (plank) {
    let px = fract(m.uv.x * freq);
    let seam = select(0.0, 1.0, px < 0.04 || px > 0.96) * mat_band(freq, fp);
    let gr = sin((m.uv.y * 16.0 + floor(m.uv.x * freq) * 1.9) * TAU) * 0.04 * mat_band(16.0, fp);
    s.albedo = mix(c0 + vec3<f32>(gr), c1, seam);
    s.rough = mix(r0, 0.82, seam);
    s.gloss = mix(g0, 0.04, seam);
  } else {
    let wx = sin(m.uv.x * freq * TAU) * 0.5 + 0.5;
    let wy = sin(m.uv.y * freq * TAU) * 0.5 + 0.5;
    t = clamp((wx + wy) * 0.5, 0.0, 1.0) * mat_band(freq, fp);
    s.albedo = mix(c0, c1, t * 0.65);
    s.rough = r0;
    s.gloss = g0;
  }
  s.emissive = vec3<f32>(0.0);
  s.bump = normalize(vec3<f32>((t - 0.5) * 0.8, (0.5 - t) * 0.8, 1.0));
  return s;
}

fn ext_metal(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, hex: bool, r0: f32, g0: f32) -> Surface {
  var s: Surface;
  var mask = 0.0;
  if (hex) {
    let sx = m.uv.x * 6.0;
    let sy = m.uv.y * 6.0;
    let fx = fract(sx + 0.5 * (floor(sy) % 2.0)) - 0.5;
    let fy = fract(sy) - 0.5;
    let d = max(abs(fx) * 1.15 + abs(fy) * 0.65, abs(fy) * 1.15);
    mask = smoothstep(0.41, 0.47, d) * mat_band(6.0, fp);
  } else {
    mask = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.022, fp);
  }
  let br = sin(m.uv.x * 36.0 * TAU) * 0.02 * mat_band(36.0, fp);
  s.albedo = mix(c0 + vec3<f32>(br), c1, mask);
  s.rough = mix(r0, min(r0 + 0.35, 0.9), mask);
  s.gloss = mix(g0, 0.14, mask);
  s.emissive = vec3<f32>(0.0);
  s.bump = normalize(vec3<f32>(br * 2.0, mask * 0.5, 1.0));
  return s;
}

fn ext_neon(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, emit: vec3<f32>, mode: u32) -> Surface {
  var s: Surface;
  var b = 0.0;
  if (mode == 0u) {
    b = select(0.0, 1.0, fract(m.uv.y * 2.0) > 0.38 && fract(m.uv.y * 2.0) < 0.62);
  } else if (mode == 1u) {
    let g = mat_grid_line(m.uv, vec2<f32>(5.0, 5.0), 0.045, fp);
    let p = 0.65 + 0.35 * sin(m.time * 2.6 + (m.uv.x + m.uv.y) * TAU);
    b = clamp(g * p, 0.0, 1.0);
  } else {
    let d = length(m.uv - vec2<f32>(0.5));
    let ring = select(0.0, 1.0, (d > 0.22 && d < 0.30) || (d > 0.38 && d < 0.44) || (abs(m.uv.x - 0.5) + abs(m.uv.y - 0.5) < 0.18));
    b = ring * (0.75 + 0.25 * sin(m.time * 4.0 - d * 12.0));
  }
  s.albedo = mix(c1, c0, b);
  s.rough = mix(0.36, 0.14, b);
  s.gloss = mix(0.24, 0.68, b);
  s.emissive = emit * b;
  s.bump = vec3<f32>(0.0, 0.0, 1.0);
  return s;
}

fn ext_organic(m: MatIn, fp: f32, c0: vec3<f32>, c1: vec3<f32>, r0: f32, g0: f32, water: bool) -> Surface {
  var s: Surface;
  if (water) {
    let w = sin((m.uv.x * 7.0 + m.time * 0.45) * TAU) * cos((m.uv.y * 7.0 - m.time * 0.35) * TAU);
    let c = clamp(w * 0.5 + 0.5, 0.0, 1.0) * mat_band(8.0, fp);
    s.albedo = mix(c0, c1, c * 0.65);
    s.rough = r0;
    s.gloss = g0;
    s.bump = normalize(vec3<f32>(w * 0.16, -w * 0.16, 1.0));
  } else {
    let n1 = mat_periodic_noise(m.uv, 10u, m.mat * 37u + 19u) * mat_band(10.0, fp);
    let n2 = (mat_periodic_noise(m.uv, 26u, m.mat * 43u + 5u) - 0.5) * 0.14 * mat_band(26.0, fp);
    s.albedo = mix(c0, c1, n1) + vec3<f32>(n2);
    s.rough = r0;
    s.gloss = g0;
    s.bump = normalize(vec3<f32>(n2 * 2.2, -n2 * 2.2, 1.0));
  }
  s.emissive = vec3<f32>(0.0);
  return s;
}

fn eval_material_ext(m: MatIn, fp: f32, cell_var: f32) -> Surface {
  var s: Surface;
  switch m.mat {
    case 64u { s = ext_block(m, fp, vec3<f32>(0.80, 0.76, 0.67), vec3<f32>(0.55, 0.51, 0.43), vec2<f32>(3.0, 4.0), 0.032, 0.78, 0.05, true); }
    case 65u { s = ext_block(m, fp, vec3<f32>(0.46, 0.22, 0.20), vec3<f32>(0.26, 0.13, 0.12), vec2<f32>(3.0, 6.0), 0.035, 0.66, 0.14, true); }
    case 66u { s = ext_block(m, fp, vec3<f32>(0.60, 0.30, 0.22), vec3<f32>(0.44, 0.41, 0.37), vec2<f32>(6.0, 6.0), 0.045, 0.84, 0.04, true); }
    case 67u { s = ext_organic(m, fp, vec3<f32>(0.78, 0.44, 0.30), vec3<f32>(0.64, 0.34, 0.22), 0.86, 0.04, false); }
    case 68u { s = ext_weave(m, fp, vec3<f32>(0.50, 0.52, 0.54), vec3<f32>(0.28, 0.30, 0.33), 10.0, 0.80, 0.08, false); }
    case 69u { s = ext_organic(m, fp, vec3<f32>(0.26, 0.28, 0.31), vec3<f32>(0.14, 0.16, 0.19), 0.14, 0.76, false); }
    case 70u { s = ext_vein(m, fp, vec3<f32>(0.18, 0.19, 0.21), vec3<f32>(0.07, 0.08, 0.09), 5.0, 0.88, 0.05, vec3<f32>(0.0)); }
    case 71u { s = ext_block(m, fp, vec3<f32>(0.62, 0.63, 0.64), vec3<f32>(0.36, 0.37, 0.39), vec2<f32>(2.0, 2.0), 0.024, 0.79, 0.06, false); }
    case 72u { s = ext_block(m, fp, vec3<f32>(0.10, 0.48, 0.36), vec3<f32>(0.06, 0.26, 0.20), vec2<f32>(4.0, 4.0), 0.028, 0.14, 0.62, false); }
    case 73u { s = ext_block(m, fp, vec3<f32>(0.10, 0.26, 0.64), vec3<f32>(0.68, 0.74, 0.82), vec2<f32>(4.0, 4.0), 0.028, 0.13, 0.64, false); }
    case 74u { s = ext_block(m, fp, vec3<f32>(0.92, 0.90, 0.84), vec3<f32>(0.76, 0.73, 0.68), vec2<f32>(2.0, 2.0), 0.018, 0.15, 0.58, false); }
    case 75u { s = ext_vein(m, fp, vec3<f32>(0.85, 0.81, 0.74), vec3<f32>(0.72, 0.67, 0.59), 3.0, 0.38, 0.28, vec3<f32>(0.0)); }
    case 76u { s = ext_vein(m, fp, vec3<f32>(0.16, 0.58, 0.42), vec3<f32>(0.48, 0.82, 0.66), 4.0, 0.10, 0.76, vec3<f32>(0.0)); }
    case 77u { s = ext_vein(m, fp, vec3<f32>(0.07, 0.44, 0.26), vec3<f32>(0.24, 0.76, 0.46), 8.0, 0.14, 0.68, vec3<f32>(0.0)); }
    case 78u { s = ext_vein(m, fp, vec3<f32>(0.10, 0.22, 0.62), vec3<f32>(0.86, 0.72, 0.28), 5.0, 0.16, 0.64, vec3<f32>(0.0)); }
    case 79u { s = ext_vein(m, fp, vec3<f32>(0.42, 0.16, 0.64), vec3<f32>(0.80, 0.54, 0.96), 6.0, 0.12, 0.74, vec3<f32>(0.24, 0.08, 0.42)); }
    case 80u { s = ext_vein(m, fp, vec3<f32>(0.10, 0.10, 0.12), vec3<f32>(0.74, 0.66, 0.54), 7.0, 0.11, 0.72, vec3<f32>(0.0)); }
    case 81u { s = ext_vein(m, fp, vec3<f32>(0.94, 0.86, 0.70), vec3<f32>(0.78, 0.64, 0.44), 3.5, 0.22, 0.44, vec3<f32>(0.34, 0.24, 0.10)); }
    case 82u { s = ext_organic(m, fp, vec3<f32>(0.17, 0.18, 0.20), vec3<f32>(0.09, 0.10, 0.12), 0.86, 0.06, false); }
    case 83u { s = ext_block(m, fp, vec3<f32>(0.78, 0.72, 0.60), vec3<f32>(0.50, 0.44, 0.34), vec2<f32>(4.0, 4.0), 0.036, 0.74, 0.06, false); }
    case 84u { s = ext_block(m, fp, vec3<f32>(0.82, 0.66, 0.40), vec3<f32>(0.58, 0.42, 0.22), vec2<f32>(3.0, 5.0), 0.034, 0.80, 0.05, true); }
    case 85u { s = ext_block(m, fp, vec3<f32>(0.72, 0.20, 0.20), vec3<f32>(0.92, 0.76, 0.28), vec2<f32>(8.0, 8.0), 0.065, 0.24, 0.56, false); }
    case 86u { s = ext_weave(m, fp, vec3<f32>(0.56, 0.26, 0.17), vec3<f32>(0.34, 0.14, 0.09), 6.0, 0.30, 0.34, true); }
    case 87u { s = ext_weave(m, fp, vec3<f32>(0.80, 0.69, 0.52), vec3<f32>(0.64, 0.52, 0.36), 4.0, 0.48, 0.18, true); }
    case 88u { s = ext_weave(m, fp, vec3<f32>(0.09, 0.08, 0.09), vec3<f32>(0.22, 0.16, 0.14), 4.0, 0.10, 0.78, true); }
    case 89u { s = ext_organic(m, fp, vec3<f32>(0.66, 0.48, 0.30), vec3<f32>(0.46, 0.32, 0.18), 0.90, 0.02, false); }
    case 90u { s = ext_weave(m, fp, vec3<f32>(0.68, 0.50, 0.28), vec3<f32>(0.40, 0.26, 0.13), 12.0, 0.76, 0.06, false); }
    case 91u { s = ext_weave(m, fp, vec3<f32>(0.88, 0.85, 0.78), vec3<f32>(0.74, 0.70, 0.62), 20.0, 0.92, 0.02, false); }
    case 92u { s = ext_vein(m, fp, vec3<f32>(0.12, 0.24, 0.58), vec3<f32>(0.28, 0.44, 0.78), 6.0, 0.34, 0.38, vec3<f32>(0.0)); }
    case 93u { s = ext_weave(m, fp, vec3<f32>(0.18, 0.28, 0.46), vec3<f32>(0.30, 0.40, 0.56), 22.0, 0.88, 0.04, false); }
    case 94u { s = ext_block(m, fp, vec3<f32>(0.58, 0.12, 0.14), vec3<f32>(0.12, 0.32, 0.18), vec2<f32>(4.0, 4.0), 0.12, 0.90, 0.02, false); }
    case 95u { s = ext_organic(m, fp, vec3<f32>(0.54, 0.09, 0.12), vec3<f32>(0.34, 0.05, 0.07), 0.96, 0.01, false); }
    case 96u { s = ext_neon(m, fp, vec3<f32>(0.16, 0.82, 0.94), vec3<f32>(0.10, 0.12, 0.22), vec3<f32>(0.14, 0.78, 1.05), 1u); }
    case 97u { s = ext_block(m, fp, vec3<f32>(0.15, 0.16, 0.18), vec3<f32>(0.26, 0.27, 0.30), vec2<f32>(10.0, 10.0), 0.12, 0.66, 0.14, false); }
    case 98u { s = ext_metal(m, fp, vec3<f32>(0.64, 0.67, 0.71), vec3<f32>(0.42, 0.45, 0.50), false, 0.34, 0.68); }
    case 99u { s = ext_metal(m, fp, vec3<f32>(0.84, 0.50, 0.34), vec3<f32>(0.56, 0.30, 0.18), false, 0.22, 0.82); }
    case 100u { s = ext_metal(m, fp, vec3<f32>(0.54, 0.40, 0.22), vec3<f32>(0.26, 0.20, 0.12), false, 0.36, 0.66); }
    case 101u { s = ext_metal(m, fp, vec3<f32>(0.42, 0.46, 0.52), vec3<f32>(0.18, 0.22, 0.28), true, 0.24, 0.76); }
    case 102u { s = ext_weave(m, fp, vec3<f32>(0.14, 0.14, 0.16), vec3<f32>(0.78, 0.62, 0.16), 20.0, 0.28, 0.46, false); }
    case 103u { s = ext_metal(m, fp, vec3<f32>(0.40, 0.44, 0.49), vec3<f32>(0.20, 0.23, 0.27), false, 0.44, 0.62); }
    case 104u {
      let st = select(0.0, 1.0, fract((m.uv.x + m.uv.y) * 5.0) >= 0.5);
      s.albedo = mix(vec3<f32>(0.10, 0.12, 0.11), vec3<f32>(0.24, 0.88, 0.26), st);
      s.rough = 0.44; s.gloss = 0.20; s.emissive = vec3<f32>(0.10, 0.65, 0.14) * st; s.bump = vec3<f32>(0.0, 0.0, 1.0);
    }
    case 105u { s = ext_block(m, fp, vec3<f32>(0.08, 0.18, 0.44), vec3<f32>(0.72, 0.80, 0.90), vec2<f32>(6.0, 6.0), 0.032, 0.12, 0.78, false); }
    case 106u { s = ext_weave(m, fp, vec3<f32>(0.46, 0.50, 0.55), vec3<f32>(0.12, 0.14, 0.16), 14.0, 0.42, 0.55, false); }
    case 107u { s = ext_metal(m, fp, vec3<f32>(0.76, 0.78, 0.80), vec3<f32>(0.44, 0.46, 0.49), false, 0.32, 0.68); }
    case 108u { s = ext_vein(m, fp, vec3<f32>(0.94, 0.76, 0.26), vec3<f32>(0.52, 0.36, 0.10), 8.0, 0.18, 0.86, vec3<f32>(0.0)); }
    case 109u { s = ext_metal(m, fp, vec3<f32>(0.90, 0.93, 0.96), vec3<f32>(0.42, 0.46, 0.52), true, 0.04, 0.94); }
    case 110u { s = ext_neon(m, fp, vec3<f32>(0.14, 0.94, 0.54), vec3<f32>(0.12, 0.15, 0.16), vec3<f32>(0.18, 2.20, 1.15), 0u); }
    case 111u { s = ext_neon(m, fp, vec3<f32>(1.0, 0.66, 0.12), vec3<f32>(0.16, 0.14, 0.12), vec3<f32>(2.40, 1.35, 0.18), 0u); }
    case 112u { s = ext_neon(m, fp, vec3<f32>(0.64, 0.24, 1.0), vec3<f32>(0.14, 0.12, 0.20), vec3<f32>(1.45, 0.42, 2.50), 0u); }
    case 113u { s = ext_neon(m, fp, vec3<f32>(0.22, 0.90, 1.0), vec3<f32>(0.14, 0.20, 0.28), vec3<f32>(0.35, 1.85, 2.60), 0u); }
    case 114u { s = ext_neon(m, fp, vec3<f32>(0.76, 0.44, 1.0), vec3<f32>(0.10, 0.12, 0.22), vec3<f32>(0.85, 0.45, 1.90), 1u); }
    case 115u {
      let st = select(0.0, 1.0, mat_periodic_noise(m.uv, 32u, 521u) > 0.92) * mat_band(32.0, fp);
      s.albedo = mix(vec3<f32>(0.03, 0.04, 0.08), vec3<f32>(0.90, 0.94, 1.0), st);
      s.rough = 0.12; s.gloss = 0.65; s.emissive = vec3<f32>(0.6, 0.8, 1.4) * st; s.bump = vec3<f32>(0.0, 0.0, 1.0);
    }
    case 116u { s = ext_neon(m, fp, vec3<f32>(0.96, 0.64, 0.14), vec3<f32>(0.26, 0.16, 0.04), vec3<f32>(2.10, 1.18, 0.20), 1u); }
    case 117u { s = ext_neon(m, fp, vec3<f32>(0.10, 0.72, 0.92), vec3<f32>(0.04, 0.22, 0.32), vec3<f32>(0.22, 1.40, 1.95), 1u); }
    case 118u { s = ext_neon(m, fp, vec3<f32>(1.0, 0.46, 0.10), vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(2.30, 0.95, 0.16), 1u); }
    case 119u { s = ext_neon(m, fp, vec3<f32>(0.12, 0.92, 0.68), vec3<f32>(0.12, 0.16, 0.22), vec3<f32>(0.22, 1.95, 1.30), 2u); }
    case 120u { s = ext_organic(m, fp, vec3<f32>(0.04, 0.22, 0.40), vec3<f32>(0.18, 0.56, 0.74), 0.03, 0.90, true); }
    case 121u { s = ext_vein(m, fp, vec3<f32>(0.68, 0.88, 0.98), vec3<f32>(0.92, 0.98, 1.0), 6.0, 0.05, 0.88, vec3<f32>(0.0)); }
    case 122u { s = ext_organic(m, fp, vec3<f32>(0.24, 0.17, 0.11), vec3<f32>(0.14, 0.10, 0.07), 0.26, 0.46, false); }
    case 123u {
      // AUTUMN_LEAVES: brown leaf litter with sparse amber-to-rust leaves (thresholded flecks, about a
      // fifth of the surface) instead of a continuous orange blend.
      let n1 = (mat_periodic_noise(m.uv, 6u, 4570u) - 0.5) * mat_band(6.0, fp);
      let n2 = (mat_periodic_noise(m.uv, 22u, 5294u) - 0.5) * mat_band(22.0, fp);
      let fleck = mix(0.21, smoothstep(0.62, 0.74, mat_periodic_noise(m.uv, 26u, 5300u)), mat_band(26.0, fp));
      let tone = mix(0.5, mat_periodic_noise(m.uv, 13u, 5311u), mat_band(13.0, fp));
      let leaf = mix(vec3<f32>(0.50, 0.30, 0.12), vec3<f32>(0.44, 0.20, 0.10), tone);
      s.albedo = mix(vec3<f32>(0.30, 0.20, 0.11) * (1.0 + n1 * 0.5 + n2 * 0.4), leaf, fleck);
      s.rough = 0.88; s.gloss = 0.04; s.emissive = vec3<f32>(0.0);
      s.bump = normalize(vec3<f32>(n2 * 0.9, -n2 * 0.9, 1.0));
    }
    case 124u { s = ext_organic(m, fp, vec3<f32>(0.34, 0.24, 0.14), vec3<f32>(0.22, 0.30, 0.14), 0.92, 0.02, false); }
    case 125u { s = ext_organic(m, fp, vec3<f32>(0.90, 0.44, 0.48), vec3<f32>(0.66, 0.24, 0.32), 0.82, 0.05, false); }
    case 126u { s = ext_organic(m, fp, vec3<f32>(0.18, 0.18, 0.20), vec3<f32>(0.30, 0.29, 0.31), 0.94, 0.02, false); }
    default { s = ext_organic(m, fp, vec3<f32>(0.14, 0.44, 0.18), vec3<f32>(0.28, 0.62, 0.24), 0.94, 0.03, false); }
  }
  s.albedo = clamp(s.albedo + vec3<f32>(cell_var * 0.4), vec3<f32>(0.01), vec3<f32>(0.98));
  return s;
}
"#
}
