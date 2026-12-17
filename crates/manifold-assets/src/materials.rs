//! 128-Material Band-Limited Procedural PBR WGSL Library + Multi-Channel PBR Texture Baker
//! (`_albedo.png`, tangent-space `_normal.png`, and `_orm.png` [Ambient Occlusion / Roughness / Metallic]).

use crate::materials_ext::{extended_64_material_defs, materials_wgsl_ext, sample_pbr_point_ext};
use manifold_core::consts::mat;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Declarative PBR material asset stored in `assets/materials/<slug>.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialAssetDef {
    pub id: u8,
    pub slug: String,
    pub category: String,
    pub display_name: String,
    pub base_color: [f32; 3],
    pub secondary_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub normal_strength: f32,
    pub emissive: [f32; 3],
    pub albedo_map: String,
    pub normal_map: String,
    pub orm_map: String,
}

/// Complete tileable RGBA8 PBR texture set for a single material.
#[derive(Clone, Debug)]
pub struct PbrTextureMaps {
    pub size: u32,
    pub albedo_rgba: Vec<u8>,
    pub normal_rgba: Vec<u8>,
    /// Packed `R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`, `A = 255`.
    pub orm_rgba: Vec<u8>,
}

pub fn builtin_material_defs() -> Vec<MaterialAssetDef> {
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

    #[rustfmt::skip]
    let base = vec![
        mk(mat::CONCRETE, "concrete", "architectural", "Architectural Cast Concrete", [0.46, 0.47, 0.48], [0.34, 0.35, 0.37], 0.82, 0.0, 1.4, [0.0; 3]),
        mk(mat::CARPET, "carpet", "interior", "Commercial Loop-Pile Carpet", [0.50, 0.44, 0.25], [0.38, 0.33, 0.18], 0.95, 0.0, 1.8, [0.0; 3]),
        mk(mat::WALLPAPER, "wallpaper", "liminal", "Mono-Yellow Damask Wallpaper", [0.68, 0.61, 0.34], [0.56, 0.49, 0.25], 0.78, 0.0, 1.1, [0.0; 3]),
        mk(mat::CEIL_TILE, "ceil_tile", "interior", "Acoustic Drop-Ceiling & Luminaire", [0.74, 0.73, 0.70], [0.52, 0.53, 0.55], 0.88, 0.0, 1.2, [1.0, 0.96, 0.86]),
        mk(mat::WHITE_TILE, "white_tile", "architectural", "Polished Laboratory Ceramic Tile", [0.81, 0.84, 0.87], [0.44, 0.46, 0.49], 0.20, 0.05, 1.5, [0.0; 3]),
        mk(mat::BRUSHED_STEEL, "brushed_steel", "metals", "Anisotropic Brushed Stainless Steel", [0.62, 0.65, 0.70], [0.28, 0.30, 0.34], 0.25, 0.92, 1.3, [0.0; 3]),
        mk(mat::WOOD_PLANKS, "wood_planks", "wood", "Varnished Oak Plank Flooring", [0.47, 0.31, 0.17], [0.24, 0.15, 0.08], 0.38, 0.0, 1.4, [0.0; 3]),
        mk(mat::BRICK, "brick", "masonry", "Running-Bond Red Clay Brick", [0.54, 0.24, 0.18], [0.58, 0.56, 0.53], 0.86, 0.0, 2.2, [0.0; 3]),
        mk(mat::PLASTER, "plaster", "architectural", "Smooth Architectural Gypsum Plaster", [0.78, 0.79, 0.81], [0.66, 0.68, 0.70], 0.70, 0.0, 0.7, [0.0; 3]),
        mk(mat::ASPHALT, "asphalt", "exterior", "Aggregate Exterior Roadway Asphalt", [0.16, 0.17, 0.19], [0.25, 0.26, 0.28], 0.90, 0.0, 2.0, [0.0; 3]),
        mk(mat::COBBLESTONE, "cobblestone", "masonry", "Courtyard Cut-Stone Pavers", [0.43, 0.44, 0.46], [0.21, 0.22, 0.24], 0.75, 0.0, 2.5, [0.0; 3]),
        mk(mat::RUSTED_IRON, "rusted_iron", "metals", "Weathered Oxidized Iron Plate", [0.44, 0.23, 0.13], [0.30, 0.31, 0.33], 0.78, 0.55, 1.9, [0.0; 3]),
        mk(mat::GLASS_PANEL, "glass_panel", "architectural", "Frosted Dielectric Architectural Glass", [0.55, 0.73, 0.80], [0.22, 0.25, 0.28], 0.07, 0.10, 0.8, [0.0; 3]),
        mk(mat::MIRROR, "mirror", "architectural", "First-Surface Silvered Mirror", [0.94, 0.96, 0.98], [0.25, 0.26, 0.29], 0.01, 1.0, 0.3, [0.0; 3]),
        mk(mat::NEON_TRIM, "neon_trim", "scifi", "Emissive Cyan Sci-Fi Light Strip", [0.16, 0.88, 1.0], [0.16, 0.18, 0.22], 0.22, 0.40, 1.0, [0.25, 1.80, 2.40]),
        mk(mat::HAZARD_STRIPE, "hazard_stripe", "industrial", "Industrial Safety Chevron Trim", [0.92, 0.68, 0.10], [0.12, 0.12, 0.14], 0.46, 0.15, 1.2, [0.0; 3]),
        mk(mat::MARBLE_WHITE, "marble_white", "luxury_stone", "Polished Carrara White Veined Marble", [0.88, 0.89, 0.91], [0.52, 0.55, 0.60], 0.12, 0.05, 0.6, [0.0; 3]),
        mk(mat::MARBLE_BLACK, "marble_black", "luxury_stone", "Nero Marquina Black & Gold Marble", [0.09, 0.10, 0.12], [0.78, 0.64, 0.28], 0.11, 0.12, 0.6, [0.0; 3]),
        mk(mat::GRANITE, "granite", "luxury_stone", "Polished Rose-Grey Speckled Granite", [0.48, 0.44, 0.45], [0.22, 0.20, 0.22], 0.24, 0.04, 1.0, [0.0; 3]),
        mk(mat::SANDSTONE, "sandstone", "masonry", "Layered Desert Temple Sandstone", [0.76, 0.63, 0.42], [0.58, 0.45, 0.28], 0.84, 0.0, 1.9, [0.0; 3]),
        mk(mat::TERRACOTTA, "terracotta", "masonry", "Mediterranean Baked Terracotta Tile", [0.68, 0.34, 0.20], [0.42, 0.24, 0.16], 0.58, 0.0, 1.7, [0.0; 3]),
        mk(mat::CHECKER_TILE, "checker_tile", "luxury_stone", "Grand Foyer Black & White Checkerboard", [0.88, 0.89, 0.90], [0.10, 0.11, 0.13], 0.16, 0.05, 1.1, [0.0; 3]),
        mk(mat::PARQUET_WOOD, "parquet_wood", "wood", "Herringbone Gallery Parquet Hardwood", [0.55, 0.37, 0.20], [0.36, 0.22, 0.11], 0.30, 0.0, 1.3, [0.0; 3]),
        mk(mat::DARK_WALNUT, "dark_walnut", "wood", "Executive Dark Walnut Paneling", [0.24, 0.14, 0.09], [0.13, 0.07, 0.04], 0.32, 0.0, 1.2, [0.0; 3]),
        mk(mat::DIAMOND_PLATE, "diamond_plate", "metals", "Raised Industrial Tread Diamond Plate", [0.56, 0.59, 0.63], [0.32, 0.35, 0.38], 0.32, 0.90, 2.4, [0.0; 3]),
        mk(mat::COPPER_PATINA, "copper_patina", "metals", "Hammered Copper with Verdigris Patina", [0.72, 0.42, 0.26], [0.26, 0.58, 0.50], 0.44, 0.78, 1.6, [0.0; 3]),
        mk(mat::GOLD_LEAF, "gold_leaf", "metals", "Burnished Gilded Brass & Gold Leaf", [0.92, 0.74, 0.24], [0.62, 0.45, 0.12], 0.18, 0.96, 1.1, [0.0; 3]),
        mk(mat::CARBON_FIBER, "carbon_fiber", "scifi", "Aerospace Twill-Weave Carbon Fiber", [0.14, 0.15, 0.17], [0.26, 0.28, 0.32], 0.24, 0.35, 1.7, [0.0; 3]),
        mk(mat::SCIFI_HULL, "scifi_hull", "scifi", "Starship Modular Bulkhead Hull Plating", [0.70, 0.73, 0.78], [0.24, 0.27, 0.32], 0.30, 0.65, 1.8, [0.10, 0.60, 0.95]),
        mk(mat::GRASS_TURF, "grass_turf", "nature", "Lush Courtyard Botanical Lawn Turf", [0.23, 0.30, 0.14], [0.36, 0.33, 0.19], 0.92, 0.0, 2.1, [0.0; 3]),
        mk(mat::DIRT_GRAVEL, "dirt_gravel", "nature", "Compacted Earth & Pebbled Gravel", [0.36, 0.28, 0.20], [0.48, 0.44, 0.39], 0.93, 0.0, 2.3, [0.0; 3]),
        mk(mat::LAVA_EMBER, "lava_ember", "nature", "Cracked Basalt Crust & Molten Magma", [0.12, 0.11, 0.13], [1.0, 0.36, 0.04], 0.85, 0.0, 2.6, [2.8, 0.85, 0.10]),
        // 32..39: Expanded Architectural & Luxury Stone
        mk(mat::SLATE_ROOF, "slate_roof", "architectural", "Layered Blue-Grey Architectural Slate", [0.24, 0.27, 0.32], [0.15, 0.17, 0.21], 0.72, 0.04, 2.1, [0.0; 3]),
        mk(mat::TRAVERTINE, "travertine", "luxury_stone", "Warm Roman Porous Travertine Limestone", [0.83, 0.77, 0.65], [0.68, 0.60, 0.48], 0.56, 0.0, 1.5, [0.0; 3]),
        mk(mat::BASALT_HEX, "basalt_hex", "masonry", "Volcanic Hexagonal Columnar Basalt", [0.20, 0.21, 0.24], [0.10, 0.11, 0.13], 0.68, 0.06, 2.3, [0.0; 3]),
        mk(mat::MOSAIC_TILE, "mosaic_tile", "luxury_stone", "Byzantine Azure & Gold Mosaic Tilework", [0.14, 0.46, 0.74], [0.90, 0.74, 0.26], 0.22, 0.25, 1.8, [0.0; 3]),
        mk(mat::STUCCO_CREAM, "stucco_cream", "architectural", "Mediterranean Sun-Baked Cream Stucco", [0.88, 0.82, 0.72], [0.76, 0.69, 0.58], 0.86, 0.0, 1.3, [0.0; 3]),
        mk(mat::ACOUSTIC_FOAM, "acoustic_foam", "interior", "Studio Charcoal Pyramid Acoustic Foam", [0.14, 0.15, 0.17], [0.07, 0.08, 0.09], 0.96, 0.0, 2.7, [0.0; 3]),
        mk(mat::SUBWAY_TILE, "subway_tile", "architectural", "Glossy Beveled Ceramic Subway Tile", [0.91, 0.92, 0.93], [0.46, 0.48, 0.52], 0.16, 0.02, 1.7, [0.0; 3]),
        mk(mat::TERRAZZO, "terrazzo", "luxury_stone", "Polished Venetian Speckled Terrazzo", [0.84, 0.82, 0.78], [0.36, 0.48, 0.56], 0.19, 0.04, 0.8, [0.0; 3]),
        // 40..45: Expanded Wood & Interior Textiles
        mk(mat::BAMBOO_SLATS, "bamboo_slats", "wood", "Vertical Zen Spa Bamboo Slats", [0.74, 0.60, 0.34], [0.48, 0.36, 0.18], 0.42, 0.0, 1.9, [0.0; 3]),
        mk(mat::MAHOGANY, "mahogany", "wood", "Polished Deep-Burgundy Victorian Mahogany", [0.34, 0.11, 0.09], [0.18, 0.05, 0.04], 0.24, 0.02, 1.2, [0.0; 3]),
        mk(mat::WEATHERED_TIMBER, "weathered_timber", "wood", "Salt-Bleached Tavern Weathered Timber", [0.44, 0.39, 0.33], [0.24, 0.21, 0.18], 0.82, 0.0, 2.2, [0.0; 3]),
        mk(mat::VELVET_CRIMSON, "velvet_crimson", "interior", "Plush Royal Crimson Theater Velvet", [0.54, 0.08, 0.14], [0.30, 0.04, 0.08], 0.90, 0.0, 1.4, [0.0; 3]),
        mk(mat::TATAMI_MAT, "tatami_mat", "interior", "Woven Reed Tatami Matting with Trim", [0.76, 0.70, 0.45], [0.16, 0.20, 0.18], 0.86, 0.0, 1.6, [0.0; 3]),
        mk(mat::LEATHER_TUFTED, "leather_tufted", "interior", "Quilted Espresso Chesterfield Leather", [0.28, 0.16, 0.10], [0.14, 0.07, 0.04], 0.44, 0.02, 2.3, [0.0; 3]),
        // 46..51: Expanded Metals & Industrial
        mk(mat::CORRUGATED_METAL, "corrugated_metal", "metals", "Ribbed Galvanized Corrugated Warehouse Sheet", [0.56, 0.60, 0.64], [0.34, 0.38, 0.42], 0.36, 0.86, 2.5, [0.0; 3]),
        mk(mat::BRASS_TRIM, "brass_trim", "metals", "Art-Deco Machined Satin Brass Paneling", [0.82, 0.66, 0.30], [0.54, 0.40, 0.16], 0.22, 0.92, 1.3, [0.0; 3]),
        mk(mat::CHROME_RIBBED, "chrome_ribbed", "metals", "Mirror-Finish Fluted Architectural Chrome", [0.88, 0.91, 0.95], [0.54, 0.58, 0.64], 0.06, 0.98, 2.0, [0.0; 3]),
        mk(mat::ANODIZED_TITANIUM, "anodized_titanium", "metals", "Stealth Gunmetal Aerospace Titanium", [0.26, 0.30, 0.36], [0.16, 0.19, 0.24], 0.28, 0.88, 1.4, [0.0; 3]),
        mk(mat::CAST_IRON, "cast_iron", "metals", "Pitted Forged Victorian Cast Iron", [0.19, 0.20, 0.22], [0.11, 0.12, 0.14], 0.64, 0.82, 2.1, [0.0; 3]),
        mk(mat::CHAINLINK_GRATE, "chainlink_grate", "industrial", "Perforated Industrial Catwalk Metal Grating", [0.46, 0.50, 0.54], [0.10, 0.12, 0.14], 0.38, 0.85, 2.6, [0.0; 3]),
        // 52..57: Expanded Sci-Fi, Cyberpunk & Arcane FX
        mk(mat::HEX_ENERGY_GRID, "hex_energy_grid", "scifi", "Emissive Hexagonal Energy Shield Grid", [0.10, 0.18, 0.28], [0.16, 0.86, 1.0], 0.20, 0.45, 1.5, [0.22, 1.60, 2.20]),
        mk(mat::CIRCUIT_BOARD, "circuit_board", "scifi", "Gold-Trace Emerald Cybernetic PCB", [0.06, 0.28, 0.18], [0.88, 0.72, 0.24], 0.28, 0.65, 1.6, [0.08, 0.55, 0.35]),
        mk(mat::HOLO_GLASS, "holo_glass", "scifi", "Iridescent Holographic Forcefield Glass", [0.24, 0.80, 0.96], [0.76, 0.32, 0.94], 0.08, 0.20, 0.9, [0.35, 1.15, 1.65]),
        mk(mat::NEON_MAGENTA, "neon_magenta", "scifi", "Emissive Cyberpunk Magenta Neon Trim", [0.96, 0.18, 0.68], [0.14, 0.14, 0.18], 0.22, 0.35, 1.0, [2.40, 0.28, 1.45]),
        mk(mat::RUNE_STONE, "rune_stone", "fantasy", "Carved Obsidian Masonry with Arcane Runes", [0.18, 0.19, 0.24], [0.48, 0.76, 1.0], 0.66, 0.10, 2.2, [0.55, 1.15, 2.30]),
        mk(mat::BIO_CHITIN, "bio_chitin", "scifi", "Biomechanical Iridescent Ribbed Carapace", [0.22, 0.30, 0.28], [0.42, 0.24, 0.48], 0.30, 0.28, 2.2, [0.0; 3]),
        // 58..63: Expanded Nature, Biomes & Terrain
        mk(mat::SNOW_PACK, "snow_pack", "nature", "Wind-Sculpted Alpine Powder Snowpack", [0.91, 0.95, 0.99], [0.76, 0.85, 0.96], 0.78, 0.0, 1.2, [0.0; 3]),
        mk(mat::GLACIER_ICE, "glacier_ice", "nature", "Fractured Translucent Cerulean Glacier Ice", [0.54, 0.82, 0.96], [0.86, 0.96, 1.0], 0.10, 0.08, 1.4, [0.0; 3]),
        mk(mat::DESERT_SAND, "desert_sand", "nature", "Wind-Rippled Golden Sahara Dune Sand", [0.84, 0.69, 0.44], [0.72, 0.55, 0.32], 0.88, 0.0, 1.7, [0.0; 3]),
        mk(mat::MOSSY_STONE, "mossy_stone", "nature", "Overgrown Mossy Ancient Dungeon Flagstone", [0.38, 0.40, 0.40], [0.20, 0.46, 0.18], 0.84, 0.0, 2.3, [0.0; 3]),
        mk(mat::WATER_RIPPLE, "water_ripple", "nature", "Reflective Courtyard Caustic Water Surface", [0.14, 0.44, 0.58], [0.46, 0.80, 0.92], 0.04, 0.12, 1.3, [0.0; 3]),
        mk(mat::OBSIDIAN_GLASS, "obsidian_glass", "nature", "Razor-Glossy Volcanic Black Obsidian", [0.07, 0.07, 0.10], [0.24, 0.18, 0.32], 0.08, 0.25, 1.2, [0.0; 3]),
    ];
    let mut all = base;
    all.extend(extended_64_material_defs());
    all
}

pub(crate) fn tile_noise(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let su = u.rem_euclid(1.0) * period as f32;
    let sv = v.rem_euclid(1.0) * period as f32;
    let x0 = (su.floor() as i32).rem_euclid(period as i32) as u32;
    let y0 = (sv.floor() as i32).rem_euclid(period as i32) as u32;
    let x1 = (x0 + 1) % period;
    let y1 = (y0 + 1) % period;
    let fu = su.fract();
    let fv = sv.fract();
    let uu = fu * fu * (3.0 - 2.0 * fu);
    let vv = fv * fv * (3.0 - 2.0 * fv);
    let h = |x: u32, y: u32| -> f32 { (manifold_core::rng::hash3(x, y, seed) >> 8) as f32 / 16_777_216.0 };
    let a = h(x0, y0);
    let b = h(x1, y0);
    let c = h(x0, y1);
    let d = h(x1, y1);
    let ab = a + (b - a) * uu;
    let cd = c + (d - c) * uu;
    ab + (cd - ab) * vv
}

fn sample_pbr_point(def: &MaterialAssetDef, u: f32, v: f32) -> ([f32; 3], f32, f32, f32, f32) {
    // Returns (albedo, height [0..1], ao [0..1], roughness [0..1], metallic [0..1])
    let n8 = tile_noise(u, v, 8, def.id as u32 * 37 + 11);
    let n24 = tile_noise(u, v, 24, def.id as u32 * 53 + 29);
    if def.id >= 64 {
        return sample_pbr_point_ext(def, u, v, n8, n24);
    }
    let mut col;
    let mut height = 0.5 + (n8 - 0.5) * 0.25 + (n24 - 0.5) * 0.15;
    let mut ao = 0.92 + (n8 - 0.5) * 0.12;
    let mut rough = def.roughness;
    let mut metal = def.metallic;

    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        let t = t.clamp(0.0, 1.0);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    };

    match def.id {
        mat::WHITE_TILE | mat::COBBLESTONE | mat::TERRACOTTA => {
            let freq = if def.id == mat::COBBLESTONE { 5.0 } else { 4.0 };
            let fu = (u * freq).fract();
            let fv = (v * freq).fract();
            let gw = if def.id == mat::COBBLESTONE { 0.07 } else { 0.045 };
            let grout = fu < gw || fu > 1.0 - gw || fv < gw || fv > 1.0 - gw;
            if grout {
                col = def.secondary_color;
                height = 0.15;
                ao = 0.52;
                rough = 0.90;
                metal = 0.0;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n8 - 0.5) * 0.18);
                height = 0.78 + (n24 - 0.5) * 0.10;
            }
        }
        mat::BRICK | mat::SANDSTONE => {
            let rows = if def.id == mat::BRICK { 8.0 } else { 6.0 };
            let cols = if def.id == mat::BRICK { 4.0 } else { 3.0 };
            let row = (v * rows).floor();
            let bu = (u * cols + 0.5 * (row % 2.0)).fract();
            let bv = (v * rows).fract();
            if bu < 0.06 || bv < 0.10 {
                col = def.secondary_color;
                height = 0.18;
                ao = 0.55;
                rough = 0.92;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n24 - 0.5) * 0.22);
                height = 0.80 + (n24 - 0.5) * 0.18;
            }
        }
        mat::CHECKER_TILE => {
            let cx = (u * 4.0).floor() as i32;
            let cy = (v * 4.0).floor() as i32;
            let dark = (cx + cy).rem_euclid(2) == 1;
            let fu = (u * 4.0).fract();
            let fv = (v * 4.0).fract();
            let vein = ((u * 2.0 * std::f32::consts::TAU + n8 * 3.0).sin() * 0.5 + 0.5).powf(4.0) * 0.18;
            col = if dark {
                mix3(def.secondary_color, def.base_color, vein)
            } else {
                mix3(def.base_color, def.secondary_color, vein * 0.5)
            };
            if fu < 0.03 || fv < 0.03 {
                height = 0.30;
                ao = 0.65;
            } else {
                height = 0.85;
            }
        }
        mat::MARBLE_WHITE | mat::MARBLE_BLACK => {
            let turb = n8 * 2.2 + n24 * 0.7;
            let vein = ((u * std::f32::consts::TAU + v * std::f32::consts::PI + turb).sin().abs()).powf(0.35);
            let vein_mask = (1.0 - vein).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, vein_mask * 0.85);
            height = 0.82 - vein_mask * 0.08;
            rough = (def.roughness + vein_mask * 0.12).clamp(0.04, 1.0);
        }
        mat::PARQUET_WOOD | mat::WOOD_PLANKS | mat::DARK_WALNUT => {
            let planks = if def.id == mat::PARQUET_WOOD { 8.0 } else { 6.0 };
            let px = (u * planks).fract();
            let grain = ((v * 4.0 * std::f32::consts::TAU + n8 * 4.0).sin() * 0.5 + 0.5) * 0.25;
            col = mix3(def.base_color, def.secondary_color, grain);
            if px < 0.04 || px > 0.96 {
                col = def.secondary_color;
                height = 0.25;
                ao = 0.58;
                rough = 0.80;
            } else {
                height = 0.76 + grain * 0.12;
            }
        }
        mat::DIAMOND_PLATE => {
            let gu = (u * 10.0).fract() - 0.5;
            let gv = (v * 10.0).fract() - 0.5;
            let lug1 = (1.0 - ((gu.abs() * 3.2) + (gv.abs() * 7.5))).clamp(0.0, 1.0);
            let gu2 = ((u * 10.0 + 0.5).fract()) - 0.5;
            let gv2 = ((v * 10.0 + 0.5).fract()) - 0.5;
            let lug2 = (1.0 - ((gu2.abs() * 7.5) + (gv2.abs() * 3.2))).clamp(0.0, 1.0);
            let lug = lug1.max(lug2);
            col = mix3(def.secondary_color, def.base_color, 0.5 + 0.5 * lug);
            height = 0.45 + lug * 0.50;
            rough = (def.roughness - lug * 0.12).clamp(0.08, 1.0);
        }
        mat::COPPER_PATINA => {
            let patina = ((n8 * 0.7 + n24 * 0.3 - 0.46) * 4.5).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, patina);
            metal = (def.metallic * (1.0 - patina * 0.75)).clamp(0.05, 1.0);
            rough = (0.28 + patina * 0.55).clamp(0.1, 1.0);
            height = 0.65 + patina * 0.20;
        }
        mat::CARBON_FIBER => {
            let ix = (u * 32.0).floor() as i32;
            let iy = (v * 32.0).floor() as i32;
            let twill = ((ix + iy).rem_euclid(4) < 2) as i32 as f32;
            col = mix3(def.base_color, def.secondary_color, twill * 0.75);
            height = 0.60 + twill * 0.25;
            rough = 0.18 + (1.0 - twill) * 0.14;
        }
        mat::SCIFI_HULL => {
            let fu = (u * 2.0).fract();
            let fv = (v * 2.0).fract();
            let panel_seam = fu < 0.035 || fu > 0.965 || fv < 0.035 || fv > 0.965;
            if panel_seam {
                col = def.secondary_color;
                height = 0.18;
                ao = 0.45;
                rough = 0.68;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n8 - 0.5) * 0.12);
                height = 0.82;
            }
        }
        mat::HAZARD_STRIPE => {
            let stripe = ((u + v) * 6.0).fract() >= 0.5;
            col = if stripe { def.base_color } else { def.secondary_color };
            height = if stripe { 0.72 } else { 0.66 };
        }
        mat::LAVA_EMBER => {
            let crack = (1.0 - ((n8 - 0.5).abs() * 7.5)).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, crack);
            height = 0.85 - crack * 0.65;
            ao = 0.55 + crack * 0.45;
            rough = 0.88 - crack * 0.50;
        }
        mat::WALLPAPER => {
            let stripe = ((u * 12.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.35;
            col = mix3(def.base_color, def.secondary_color, stripe);
            height = 0.60 + stripe * 0.18;
        }
        mat::SLATE_ROOF | mat::SUBWAY_TILE => {
            let rows = if def.id == mat::SUBWAY_TILE { 8.0 } else { 6.0 };
            let cols = if def.id == mat::SUBWAY_TILE { 4.0 } else { 3.0 };
            let row = (v * rows).floor();
            let bu = (u * cols + 0.5 * (row % 2.0)).fract();
            let bv = (v * rows).fract();
            if bu < 0.04 || bv < 0.07 {
                col = def.secondary_color;
                height = 0.22;
                ao = 0.58;
                rough = 0.88;
            } else {
                col = mix3(def.base_color, def.secondary_color, (n8 - 0.5) * 0.16);
                height = 0.82 - bv * 0.12;
            }
        }
        mat::BASALT_HEX | mat::HEX_ENERGY_GRID => {
            let sx = u * 6.0;
            let sy = v * 6.0;
            let row = sy.floor();
            let fx = (sx + 0.5 * (row % 2.0)).fract() - 0.5;
            let fy = sy.fract() - 0.5;
            let d = (fx.abs() * 1.15 + fy.abs() * 0.65).max(fy.abs() * 1.15);
            let edge = d > 0.44;
            if edge {
                col = def.secondary_color;
                height = if def.id == mat::HEX_ENERGY_GRID { 0.88 } else { 0.16 };
                ao = if def.id == mat::HEX_ENERGY_GRID { 1.0 } else { 0.50 };
            } else {
                col = mix3(def.base_color, def.secondary_color, (n8 - 0.5) * 0.15);
                height = 0.78 + (n24 - 0.5) * 0.10;
            }
        }
        mat::MOSAIC_TILE => {
            let gx = (u * 10.0).floor() as i32;
            let gy = (v * 10.0).floor() as i32;
            let fu = (u * 10.0).fract();
            let fv = (v * 10.0).fract();
            let accent = ((gx * 3 + gy * 5).rem_euclid(5)) == 0;
            if fu < 0.08 || fv < 0.08 {
                col = [0.22, 0.24, 0.28];
                height = 0.22;
                ao = 0.55;
                rough = 0.85;
            } else {
                col = if accent { def.secondary_color } else { mix3(def.base_color, [0.08, 0.28, 0.52], n8 * 0.45) };
                metal = if accent { 0.85 } else { 0.08 };
                height = 0.84;
            }
        }
        mat::ACOUSTIC_FOAM => {
            let fu = ((u * 8.0).fract() - 0.5).abs() * 2.0;
            let fv = ((v * 8.0).fract() - 0.5).abs() * 2.0;
            let pyr = (1.0 - fu.max(fv)).clamp(0.0, 1.0);
            col = mix3(def.secondary_color, def.base_color, pyr);
            height = 0.12 + pyr * 0.86;
            ao = 0.42 + pyr * 0.58;
        }
        mat::TERRAZZO => {
            let chip = (n24 > 0.76) as i32 as f32;
            let chip2 = (n8 > 0.80) as i32 as f32;
            col = mix3(def.base_color, def.secondary_color, chip * 0.75);
            col = mix3(col, [0.78, 0.54, 0.34], chip2 * 0.55);
            height = 0.80 + chip * 0.06;
        }
        mat::BAMBOO_SLATS | mat::CORRUGATED_METAL | mat::CHROME_RIBBED => {
            let freq = if def.id == mat::BAMBOO_SLATS { 12.0 } else { 14.0 };
            let wave = (u * freq * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            col = mix3(def.secondary_color, def.base_color, 0.25 + 0.75 * wave);
            height = 0.22 + wave * 0.72;
            ao = 0.62 + wave * 0.38;
        }
        mat::MAHOGANY | mat::WEATHERED_TIMBER => {
            let px = (u * 5.0).fract();
            let grain = ((v * 3.0 * std::f32::consts::TAU + n8 * 4.5).sin() * 0.5 + 0.5) * 0.32;
            col = mix3(def.base_color, def.secondary_color, grain);
            if px < 0.04 || px > 0.96 {
                col = def.secondary_color;
                height = 0.24;
                ao = 0.55;
            } else {
                height = 0.75 + grain * 0.15;
            }
        }
        mat::TATAMI_MAT => {
            let (u, v) = (u.rem_euclid(1.0), v.rem_euclid(1.0));
            let border = u < 0.07 || u > 0.93 || v < 0.05 || v > 0.95;
            let weave = ((u * 8.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5) * 0.15;
            if border {
                col = def.secondary_color;
                height = 0.70;
            } else {
                col = mix3(def.base_color, [0.60, 0.55, 0.34], weave + (n8 - 0.5) * 0.14);
                height = 0.64 + weave * 0.30;
            }
        }
        mat::LEATHER_TUFTED => {
            let du = ((u + v) * 6.0).fract() - 0.5;
            let dv = ((u - v) * 6.0).rem_euclid(1.0) - 0.5;
            let seam = (du.abs().min(dv.abs()) < 0.06) as i32 as f32;
            let puff = (1.0 - (du * du + dv * dv).sqrt() * 1.4).clamp(0.0, 1.0);
            col = mix3(def.secondary_color, def.base_color, puff * (1.0 - seam * 0.8));
            height = 0.25 + puff * 0.70 * (1.0 - seam * 0.75);
            ao = 0.52 + puff * 0.48;
        }
        mat::CHAINLINK_GRATE => {
            let gx = ((u + v) * 14.0).fract() - 0.5;
            let gy = ((u - v) * 14.0).rem_euclid(1.0) - 0.5;
            let bar = gx.abs() < 0.14 || gy.abs() < 0.14;
            if bar {
                col = def.base_color;
                height = 0.86;
                ao = 0.95;
            } else {
                col = def.secondary_color;
                height = 0.12;
                ao = 0.25;
                metal = 0.10;
                rough = 0.90;
            }
        }
        mat::CIRCUIT_BOARD => {
            let fx = (u * 8.0).fract();
            let fy = (v * 8.0).fract();
            let trace = (fx - 0.5).abs() < 0.05 || (fy - 0.5).abs() < 0.05;
            let pad = ((fx - 0.5).hypot(fy - 0.5)) < 0.14;
            if pad || (trace && n8 > 0.38) {
                col = def.secondary_color;
                metal = 0.92;
                rough = 0.18;
                height = 0.86;
            } else {
                col = def.base_color;
                metal = 0.12;
                height = 0.56;
            }
        }
        mat::RUNE_STONE => {
            let block = (u * 3.0).fract() < 0.05 || (v * 4.0).fract() < 0.06;
            let (u, v) = (u.rem_euclid(1.0), v.rem_euclid(1.0));
            let ring = (((u - 0.5).hypot(v - 0.5) - 0.28).abs() < 0.032)
                || ((u - 0.5).abs() < 0.025 && (v - 0.5).abs() < 0.26);
            if ring {
                col = def.secondary_color;
                height = 0.30;
                rough = 0.20;
            } else if block {
                col = [0.09, 0.10, 0.13];
                height = 0.18;
                ao = 0.50;
            } else {
                col = mix3(def.base_color, [0.10, 0.11, 0.15], n8 * 0.5);
                height = 0.78;
            }
        }
        mat::DESERT_SAND | mat::WATER_RIPPLE => {
            let ripple = ((u * 8.0 + (v * std::f32::consts::TAU + n8 * 1.4).sin() * 0.6) * std::f32::consts::TAU).sin()
                * 0.5
                + 0.5;
            col = mix3(def.secondary_color, def.base_color, 0.30 + 0.70 * ripple);
            height = 0.35 + ripple * 0.45;
        }
        mat::MOSSY_STONE => {
            let grout = (u * 4.0).fract() < 0.06 || (v * 4.0).fract() < 0.06;
            let moss = ((n8 * 0.75 + n24 * 0.25 - 0.48) * 4.5).clamp(0.0, 1.0);
            col = if grout { [0.18, 0.24, 0.16] } else { mix3(def.base_color, def.secondary_color, moss) };
            height = if grout { 0.20 } else { 0.76 + moss * 0.12 };
        }
        mat::GLACIER_ICE | mat::OBSIDIAN_GLASS => {
            let crack = (1.0 - ((n8 - 0.5).abs() * 9.0)).clamp(0.0, 1.0);
            col = mix3(def.base_color, def.secondary_color, crack * 0.75);
            height = 0.84 - crack * 0.26;
            rough = (def.roughness + crack * 0.22).clamp(0.04, 1.0);
        }
        mat::GRASS_TURF => {
            // Muted olive turf (base) with dry yellow-brown patches (secondary), as WGSL case 29.
            let blade = (tile_noise(u, v, 28, 307) - 0.5) * 0.14;
            let tuft = (tile_noise(u, v, 6, 311) - 0.5) * 0.10;
            let dry = ((tile_noise(u, v, 3, 313) - 0.35) * 1.6).clamp(0.0, 1.0) * 0.55;
            let (g, d) = (def.base_color, def.secondary_color);
            let green = [g[0] + tuft * 0.5, g[1] + blade * 0.5 + tuft, g[2] + blade * 0.15];
            let straw = [d[0] + blade * 0.4, d[1] + blade * 0.4, d[2] + blade * 0.4];
            col = mix3(green, straw, dry);
            height = 0.5 + blade * 2.2 + tuft;
        }
        mat::NEON_MAGENTA => {
            let band = (v * 2.0).fract() > 0.40 && (v * 2.0).fract() < 0.60;
            col = if band { def.base_color } else { def.secondary_color };
            height = if band { 0.85 } else { 0.62 };
        }
        _ => {
            col = mix3(def.base_color, def.secondary_color, (n8 * 0.6 + n24 * 0.4) * 0.45);
        }
    }
    (
        [col[0].clamp(0.01, 0.99), col[1].clamp(0.01, 0.99), col[2].clamp(0.01, 0.99)],
        height.clamp(0.0, 1.0),
        ao.clamp(0.0, 1.0),
        rough.clamp(0.01, 1.0),
        metal.clamp(0.0, 1.0),
    )
}

/// Synthesize seamless tileable `size x size` Albedo, Tangent-Space Normal, and ORM (`R=AO, G=Roughness, B=Metallic`) maps!
pub fn bake_pbr_texture_maps(def: &MaterialAssetDef, size: u32) -> PbrTextureMaps {
    let n = (size * size) as usize;
    let mut albedo_rgba = vec![255u8; n * 4];
    let mut normal_rgba = vec![255u8; n * 4];
    let mut orm_rgba = vec![255u8; n * 4];
    let mut heights = vec![0.5f32; n];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let (col, h, ao, rough, metal) = sample_pbr_point(def, u, v);
            let idx = (y * size + x) as usize;
            heights[idx] = h;
            let k = idx * 4;
            albedo_rgba[k] = (col[0] * 255.0).round() as u8;
            albedo_rgba[k + 1] = (col[1] * 255.0).round() as u8;
            albedo_rgba[k + 2] = (col[2] * 255.0).round() as u8;
            albedo_rgba[k + 3] = 255;

            orm_rgba[k] = (ao * 255.0).round() as u8;
            orm_rgba[k + 1] = (rough * 255.0).round() as u8;
            orm_rgba[k + 2] = (metal * 255.0).round() as u8;
            orm_rgba[k + 3] = 255;
        }
    }

    // Compute wrap-around central-difference tangent-space normal map from `heights`
    let strength = def.normal_strength * 3.0;
    for y in 0..size {
        let ym = (y + size - 1) % size;
        let yp = (y + 1) % size;
        for x in 0..size {
            let xm = (x + size - 1) % size;
            let xp = (x + 1) % size;
            let hl = heights[(y * size + xm) as usize];
            let hr = heights[(y * size + xp) as usize];
            let hd = heights[(ym * size + x) as usize];
            let hu = heights[(yp * size + x) as usize];
            let dx = (hl - hr) * strength;
            let dy = (hd - hu) * strength;
            let dz = 1.0f32;
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            let nx = (dx / len) * 0.5 + 0.5;
            let ny = (dy / len) * 0.5 + 0.5;
            let nz = (dz / len) * 0.5 + 0.5;
            let k = ((y * size + x) * 4) as usize;
            normal_rgba[k] = (nx.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal_rgba[k + 1] = (ny.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal_rgba[k + 2] = (nz.clamp(0.0, 1.0) * 255.0).round() as u8;
            normal_rgba[k + 3] = 255;
        }
    }

    PbrTextureMaps { size, albedo_rgba, normal_rgba, orm_rgba }
}

pub fn bake_material_swatch_rgba(def: &MaterialAssetDef, size: u32) -> Vec<u8> {
    bake_pbr_texture_maps(def, size).albedo_rgba
}

/// WGSL procedural PBR surface library (`fn evaluate_material(m: MatIn) -> Surface`) covering all 128 materials!
pub fn materials_wgsl() -> &'static str {
    static COMBINED: OnceLock<String> = OnceLock::new();
    COMBINED.get_or_init(|| format!("{}{}", materials_wgsl_base_header(), materials_wgsl_ext_and_eval())).as_str()
}

fn materials_wgsl_ext_and_eval() -> String {
    format!("{}{}", materials_wgsl_ext(), materials_wgsl_base_eval())
}

fn materials_wgsl_base_header() -> &'static str {
    r#"
struct MatIn {
  mat: u32,
  surf: u32,
  uv: vec2<f32>,
  cell_hash: u32,
  zone: u32,
  footprint: f32,
  light_level: f32,
  light_kind: u32,
  time: f32,
}

struct Surface {
  albedo: vec3<f32>,
  rough: f32,
  gloss: f32,
  emissive: vec3<f32>,
  bump: vec3<f32>,
}

fn mat_band(freq: f32, footprint: f32) -> f32 {
  return clamp(1.0 - footprint * freq * 1.6, 0.0, 1.0);
}

fn mat_periodic_noise(p: vec2<f32>, period: u32, seed: u32) -> f32 {
  let sp = p * f32(period);
  let i0 = vec2<i32>(floor(sp));
  let f = fract(sp);
  let u = f * f * (3.0 - 2.0 * f);
  let per = i32(period);
  let x0 = u32(((i0.x % per) + per) % per);
  let y0 = u32(((i0.y % per) + per) % per);
  let x1 = (x0 + 1u) % period;
  let y1 = (y0 + 1u) % period;
  let a = hash_f32(x0 + y0 * 131u, seed);
  let b = hash_f32(x1 + y0 * 131u, seed);
  let c = hash_f32(x0 + y1 * 131u, seed);
  let d = hash_f32(x1 + y1 * 131u, seed);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn mat_grid_line(uv: vec2<f32>, count: vec2<f32>, half_w: f32, footprint: f32) -> f32 {
  let f = fract(uv * count);
  let d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
  let aa = max(footprint * max(count.x, count.y), 0.004);
  return 1.0 - smoothstep(half_w - aa, half_w + aa, d);
}
"#
}

fn materials_wgsl_base_eval() -> &'static str {
    r#"
fn evaluate_material(m: MatIn) -> Surface {
  var s: Surface;
  s.albedo = vec3<f32>(0.5, 0.5, 0.5);
  s.rough = 0.8;
  s.gloss = 0.05;
  s.emissive = vec3<f32>(0.0);
  s.bump = vec3<f32>(0.0, 0.0, 1.0);

  let fp = max(m.footprint, 0.001);
  let border = sin(clamp(m.uv.x, 0.0, 1.0) * PI) * sin(clamp(fract(m.uv.y), 0.0, 1.0) * PI);
  let cell_var = (hash_f32(m.cell_hash, 17u) - 0.5) * 0.08 * border;

  if (m.surf == 6u) {
    s.albedo = vec3<f32>(0.16, 0.34, 0.24);
    s.rough = 0.42;
    s.gloss = 0.22;
    if (m.uv.x > 0.68 && m.uv.x < 0.76 && m.uv.y > 0.44 && m.uv.y < 0.54) {
      s.albedo = vec3<f32>(0.85, 0.78, 0.52);
      s.rough = 0.2;
      s.gloss = 0.65;
    }
    return s;
  }

  if (m.surf == 5u) {
    let g = mat_periodic_noise(m.uv, 8u, 91u) * mat_band(8.0, fp);
    s.albedo = vec3<f32>(0.34, 0.36, 0.40) + vec3<f32>(g * 0.06);
    s.rough = 0.45;
    s.gloss = 0.22;
    return s;
  }

  if (m.mat >= 64u) {
    return eval_material_ext(m, fp, cell_var);
  }

  switch m.mat {
    case 0u { // CONCRETE
      let n1 = (mat_periodic_noise(m.uv, 8u, 11u) - 0.5) * 0.10 * mat_band(8.0, fp);
      let n2 = (mat_periodic_noise(m.uv, 24u, 23u) - 0.5) * 0.06 * mat_band(24.0, fp);
      let seam = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.014, fp) * mat_band(2.0, fp);
      s.albedo = vec3<f32>(0.45, 0.46, 0.48) + vec3<f32>(n1 + n2 + cell_var) - vec3<f32>(seam * 0.12);
      s.rough = clamp(0.82 - seam * 0.08, 0.1, 1.0);
      s.gloss = 0.06;
      s.bump = normalize(vec3<f32>(n2 * 1.4, n1 * 1.4, 1.0));
    }
    case 1u { // CARPET
      let tuft = (mat_periodic_noise(m.uv, 32u, 37u) - 0.5) * 0.10 * mat_band(32.0, fp);
      let damp = (mat_periodic_noise(m.uv, 4u, 53u) - 0.5) * 0.12 * mat_band(4.0, fp);
      s.albedo = vec3<f32>(0.48, 0.42, 0.24) + vec3<f32>(tuft + damp * 0.6 + cell_var);
      s.rough = 0.95;
      s.gloss = 0.0;
      s.bump = normalize(vec3<f32>(tuft * 2.2, -tuft * 2.0, 1.0));
    }
    case 2u { // WALLPAPER
      let stripe_b = mat_band(12.0, fp);
      let stripe = sin(m.uv.x * 12.0 * TAU) * 0.045 * stripe_b;
      let damask = sin(m.uv.y * 10.0 * TAU) * cos(m.uv.x * 12.0 * TAU) * 0.03 * stripe_b;
      s.albedo = vec3<f32>(0.68, 0.61, 0.34) + vec3<f32>(stripe + damask + cell_var);
      s.rough = 0.78;
      s.gloss = 0.04;
      if (m.surf == 2u && m.uv.y < 0.09) {
        s.albedo = vec3<f32>(0.30, 0.24, 0.15);
        s.rough = 0.48;
        s.gloss = 0.16;
      }
      s.bump = normalize(vec3<f32>(stripe * 1.8, damask * 1.8, 1.0));
    }
    case 3u { // CEIL_TILE
      let grid = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.025, fp);
      let speck = (mat_periodic_noise(m.uv, 24u, 71u) - 0.5) * 0.07 * mat_band(24.0, fp);
      s.albedo = mix(vec3<f32>(0.73, 0.72, 0.69) + vec3<f32>(speck), vec3<f32>(0.52, 0.53, 0.55), grid);
      s.rough = mix(0.90, 0.45, grid);
      s.gloss = mix(0.02, 0.22, grid);
      if (m.surf == 1u && m.light_kind > 0u) {
        let in_panel = m.uv.x > 0.24 && m.uv.x < 0.76 && m.uv.y > 0.34 && m.uv.y < 0.66;
        let in_bezel = m.uv.x > 0.21 && m.uv.x < 0.79 && m.uv.y > 0.31 && m.uv.y < 0.69;
        if (in_panel) {
          s.albedo = vec3<f32>(0.88, 0.90, 0.92);
          s.rough = 0.25;
          s.gloss = 0.18;
          s.emissive = vec3<f32>(1.0, 0.96, 0.86) * (m.light_level * 3.8);
        } else if (in_bezel) {
          s.albedo = vec3<f32>(0.40, 0.42, 0.45);
          s.rough = 0.35;
          s.gloss = 0.35;
        }
      }
    }
    case 4u { // WHITE_TILE
      let grout = mat_grid_line(m.uv, vec2<f32>(4.0, 4.0), 0.028, fp);
      let n = (mat_periodic_noise(m.uv, 8u, 101u) - 0.5) * 0.03 * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.81, 0.84, 0.87) + vec3<f32>(n + cell_var * 0.5), vec3<f32>(0.44, 0.46, 0.49), grout);
      s.rough = mix(0.18, 0.85, grout);
      s.gloss = mix(0.46, 0.02, grout);
    }
    case 5u { // BRUSHED_STEEL
      let brush = sin(m.uv.x * 48.0 * TAU) * 0.025 * mat_band(48.0, fp);
      let seam = mat_grid_line(m.uv, vec2<f32>(2.0, 1.0), 0.018, fp);
      s.albedo = mix(vec3<f32>(0.60, 0.63, 0.68) + vec3<f32>(brush), vec3<f32>(0.24, 0.26, 0.29), seam);
      s.rough = mix(0.24, 0.65, seam);
      s.gloss = mix(0.70, 0.15, seam);
      s.bump = normalize(vec3<f32>(0.0, brush * 2.5, 1.0));
    }
    case 6u { // WOOD_PLANKS
      let plank_x = fract(m.uv.x * 6.0);
      let plank_id = floor(m.uv.x * 6.0);
      let seam_x = select(0.0, 1.0, plank_x < 0.04 || plank_x > 0.96) * mat_band(6.0, fp);
      let grain = sin((m.uv.y * 14.0 + plank_id * 1.7) * TAU) * 0.045 * mat_band(14.0, fp);
      s.albedo = mix(vec3<f32>(0.46, 0.30, 0.17) + vec3<f32>(grain, grain * 0.6, grain * 0.3), vec3<f32>(0.18, 0.11, 0.06), seam_x);
      s.rough = mix(0.36, 0.85, seam_x);
      s.gloss = mix(0.26, 0.02, seam_x);
    }
    case 7u { // BRICK
      let row = floor(m.uv.y * 8.0);
      let bx = fract(m.uv.x * 4.0 + 0.5 * (row % 2.0));
      let by = fract(m.uv.y * 8.0);
      let mortar = select(0.0, 1.0, bx < 0.055 || by < 0.09) * mat_band(8.0, fp);
      let bvar = (hash_f32(u32(abs(row)) + u32(floor(m.uv.x * 4.0)) * 17u, 61u) - 0.5) * 0.09;
      s.albedo = mix(vec3<f32>(0.53 + bvar, 0.23 + bvar * 0.4, 0.17 + bvar * 0.3), vec3<f32>(0.58, 0.56, 0.53), mortar);
      s.rough = 0.87;
      s.gloss = 0.02;
    }
    case 8u { // PLASTER
      let st = (mat_periodic_noise(m.uv, 16u, 113u) - 0.5) * 0.035 * mat_band(16.0, fp);
      s.albedo = vec3<f32>(0.77, 0.79, 0.81) + vec3<f32>(st + cell_var * 0.4);
      s.rough = 0.68;
      s.gloss = 0.08;
      if (m.surf == 2u && m.uv.y < 0.08) {
        s.albedo = vec3<f32>(0.36, 0.39, 0.43);
        s.rough = 0.35;
        s.gloss = 0.30;
      }
    }
    case 9u { // ASPHALT
      let sp = (mat_periodic_noise(m.uv, 32u, 131u) - 0.5) * 0.08 * mat_band(32.0, fp);
      s.albedo = vec3<f32>(0.16, 0.17, 0.19) + vec3<f32>(sp);
      s.rough = 0.90;
      s.gloss = 0.05;
    }
    case 10u { // COBBLESTONE
      let grout = mat_grid_line(m.uv, vec2<f32>(5.0, 5.0), 0.045, fp);
      let n = (mat_periodic_noise(m.uv, 10u, 149u) - 0.5) * 0.09 * mat_band(10.0, fp);
      s.albedo = mix(vec3<f32>(0.44, 0.45, 0.47) + vec3<f32>(n + cell_var), vec3<f32>(0.22, 0.23, 0.24), grout);
      s.rough = mix(0.72, 0.94, grout);
      s.gloss = mix(0.10, 0.01, grout);
      s.bump = normalize(vec3<f32>(n * 2.0, -n * 2.0, 1.0));
    }
    case 11u { // RUSTED_IRON
      let rust = mat_periodic_noise(m.uv, 8u, 167u) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.32, 0.33, 0.35), vec3<f32>(0.46, 0.22, 0.12), rust);
      s.rough = mix(0.42, 0.88, rust);
      s.gloss = mix(0.45, 0.05, rust);
    }
    case 12u { // GLASS_PANEL
      let mullion = mat_grid_line(m.uv, vec2<f32>(2.0, 1.0), 0.03, fp);
      s.albedo = mix(vec3<f32>(0.52, 0.70, 0.78), vec3<f32>(0.22, 0.24, 0.27), mullion);
      s.rough = mix(0.06, 0.40, mullion);
      s.gloss = mix(0.82, 0.25, mullion);
    }
    case 13u { // MIRROR
      let frame = select(0.0, 1.0, m.uv.x < 0.03 || m.uv.x > 0.97 || (m.surf == 2u && (m.uv.y < 0.05 || m.uv.y > 1.32)));
      s.albedo = mix(vec3<f32>(0.94, 0.96, 0.98), vec3<f32>(0.24, 0.25, 0.28), frame);
      s.rough = mix(0.01, 0.45, frame);
      s.gloss = mix(0.97, 0.25, frame);
    }
    case 14u { // NEON_TRIM
      let band = select(0.0, 1.0, fract(m.uv.y * 2.0) > 0.40 && fract(m.uv.y * 2.0) < 0.60);
      s.albedo = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.20, 0.90, 1.0), band);
      s.rough = 0.25;
      s.gloss = 0.30;
      s.emissive = vec3<f32>(0.20, 1.65, 2.30) * band;
    }
    case 15u { // HAZARD_STRIPE
      let stripe = fract((m.uv.x + m.uv.y) * 5.0);
      let yellow = select(0.0, 1.0, stripe >= 0.5);
      s.albedo = mix(vec3<f32>(0.12, 0.12, 0.13), vec3<f32>(0.92, 0.68, 0.10), yellow);
      s.rough = 0.45;
      s.gloss = 0.18;
    }
    case 16u { // MARBLE_WHITE (fine Italian Carrara veins + micro crystalline grain)
      let turb = mat_periodic_noise(m.uv, 6u, 211u) * 2.6 + mat_periodic_noise(m.uv, 14u, 213u) * 0.65;
      let v1 = pow(clamp(1.0 - abs(sin((m.uv.x * 2.5 + m.uv.y * 1.8) * PI + turb)), 0.0, 1.0), 7.5);
      let v2 = pow(clamp(1.0 - abs(sin((m.uv.x * 5.0 - m.uv.y * 3.5) * PI + turb * 1.4)), 0.0, 1.0), 11.0);
      let vein = clamp(v1 * 0.7 + v2 * 0.5, 0.0, 1.0) * mat_band(6.0, fp);
      let gr = (mat_periodic_noise(m.uv, 28u, 217u) - 0.5) * 0.025 * mat_band(28.0, fp);
      s.albedo = mix(vec3<f32>(0.84, 0.85, 0.87) + vec3<f32>(gr), vec3<f32>(0.42, 0.45, 0.50), vein * 0.72);
      s.rough = mix(0.09, 0.24, vein);
      s.gloss = mix(0.70, 0.38, vein);
    }
    case 17u { // MARBLE_BLACK (authentic Nero Marquina obsidian with delicate hairline gold/ivory veins)
      let turb = mat_periodic_noise(m.uv, 6u, 223u) * 2.8 + mat_periodic_noise(m.uv, 16u, 227u) * 0.75;
      let v1 = pow(clamp(1.0 - abs(sin((m.uv.x * 2.2 - m.uv.y * 1.7) * PI + turb)), 0.0, 1.0), 11.0);
      let v2 = pow(clamp(1.0 - abs(sin((m.uv.x * 4.5 + m.uv.y * 3.0) * PI + turb * 1.3)), 0.0, 1.0), 14.0);
      let vein = clamp(v1 * 0.85 + v2 * 0.55, 0.0, 1.0) * mat_band(6.0, fp);
      let fine = (mat_periodic_noise(m.uv, 24u, 229u) - 0.5) * 0.02 * mat_band(24.0, fp);
      s.albedo = mix(vec3<f32>(0.07, 0.08, 0.10) + vec3<f32>(fine), vec3<f32>(0.76, 0.62, 0.32), vein * 0.80);
      s.rough = mix(0.08, 0.22, vein);
      s.gloss = mix(0.76, 0.48, vein);
    }
    case 18u { // GRANITE
      let sp1 = (mat_periodic_noise(m.uv, 24u, 239u) - 0.5) * 0.22 * mat_band(24.0, fp);
      let grout = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.015, fp);
      s.albedo = mix(vec3<f32>(0.48, 0.44, 0.45) + vec3<f32>(sp1), vec3<f32>(0.22, 0.20, 0.22), grout);
      s.rough = 0.24;
      s.gloss = 0.48;
    }
    case 19u { // SANDSTONE
      let strata = sin(m.uv.y * 9.0 * TAU + mat_periodic_noise(m.uv, 6u, 251u) * 2.0) * 0.07 * mat_band(9.0, fp);
      let block = mat_grid_line(m.uv, vec2<f32>(2.0, 4.0), 0.025, fp);
      s.albedo = mix(vec3<f32>(0.76, 0.63, 0.42) + vec3<f32>(strata + cell_var), vec3<f32>(0.52, 0.40, 0.24), block);
      s.rough = 0.85;
      s.gloss = 0.03;
    }
    case 20u { // TERRACOTTA
      let grout = mat_grid_line(m.uv, vec2<f32>(4.0, 4.0), 0.035, fp);
      let n = (mat_periodic_noise(m.uv, 8u, 263u) - 0.5) * 0.08 * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.68, 0.34, 0.20) + vec3<f32>(n), vec3<f32>(0.40, 0.24, 0.16), grout);
      s.rough = mix(0.54, 0.90, grout);
      s.gloss = mix(0.16, 0.02, grout);
    }
    case 21u { // CHECKER_TILE
      let cx = i32(floor(fract(m.uv.x) * 4.0));
      let cy = i32(floor(fract(m.uv.y) * 4.0));
      let dark = select(0.0, 1.0, ((cx + cy) & 1) == 1);
      let grout = mat_grid_line(m.uv, vec2<f32>(4.0, 4.0), 0.02, fp);
      let tile_c = mix(vec3<f32>(0.88, 0.89, 0.90), vec3<f32>(0.10, 0.11, 0.13), dark * mat_band(4.0, fp));
      s.albedo = mix(tile_c, vec3<f32>(0.35, 0.36, 0.38), grout);
      s.rough = mix(0.15, 0.75, grout);
      s.gloss = mix(0.58, 0.05, grout);
    }
    case 22u { // PARQUET_WOOD
      let cell_p = floor(m.uv * 4.0);
      let flip_dir = ((i32(cell_p.x) + i32(cell_p.y)) & 1) == 1;
      let sub_uv = select(fract(m.uv * 4.0), fract(m.uv.yx * 4.0), flip_dir);
      let seam = select(0.0, 1.0, fract(sub_uv.x * 3.0) < 0.06) * mat_band(12.0, fp);
      let grain = sin(sub_uv.y * 12.0 * TAU) * 0.04 * mat_band(12.0, fp);
      s.albedo = mix(vec3<f32>(0.55, 0.37, 0.20) + vec3<f32>(grain), vec3<f32>(0.26, 0.16, 0.08), seam);
      s.rough = 0.28;
      s.gloss = 0.34;
    }
    case 23u { // DARK_WALNUT
      let grain = sin((m.uv.y * 16.0 + mat_periodic_noise(m.uv, 6u, 277u)) * TAU) * 0.03 * mat_band(16.0, fp);
      let panel = mat_grid_line(m.uv, vec2<f32>(2.0, 1.0), 0.025, fp);
      s.albedo = mix(vec3<f32>(0.24, 0.14, 0.09) + vec3<f32>(grain), vec3<f32>(0.12, 0.07, 0.04), panel);
      s.rough = 0.30;
      s.gloss = 0.32;
    }
    case 24u { // DIAMOND_PLATE
      let gu = fract(m.uv.x * 10.0) - 0.5;
      let gv = fract(m.uv.y * 10.0) - 0.5;
      let lug = clamp(1.0 - (abs(gu) * 3.5 + abs(gv) * 7.5), 0.0, 1.0) * mat_band(10.0, fp);
      s.albedo = mix(vec3<f32>(0.42, 0.45, 0.49), vec3<f32>(0.68, 0.71, 0.76), lug);
      s.rough = mix(0.38, 0.20, lug);
      s.gloss = mix(0.52, 0.74, lug);
      s.bump = normalize(vec3<f32>(gu * lug * 2.5, gv * lug * 2.5, 1.0));
    }
    case 25u { // COPPER_PATINA
      let pat = clamp((mat_periodic_noise(m.uv, 8u, 293u) - 0.44) * 3.5, 0.0, 1.0) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.74, 0.43, 0.26), vec3<f32>(0.26, 0.58, 0.50), pat);
      s.rough = mix(0.24, 0.78, pat);
      s.gloss = mix(0.68, 0.08, pat);
    }
    case 26u { // GOLD_LEAF
      let brush = sin(m.uv.x * 32.0 * TAU) * 0.02 * mat_band(32.0, fp);
      s.albedo = vec3<f32>(0.92, 0.74, 0.24) + vec3<f32>(brush);
      s.rough = 0.16;
      s.gloss = 0.84;
    }
    case 27u { // CARBON_FIBER
      let ix = i32(floor(fract(m.uv.x) * 24.0));
      let iy = i32(floor(fract(m.uv.y) * 24.0));
      let tw = select(0.0, 1.0, ((ix + iy) & 3) < 2) * mat_band(24.0, fp);
      s.albedo = mix(vec3<f32>(0.12, 0.13, 0.15), vec3<f32>(0.24, 0.26, 0.30), tw);
      s.rough = 0.24;
      s.gloss = 0.46;
    }
    case 28u { // SCIFI_HULL (brushed satin aerospace composite hull plates with recessed seam & subtle status LED)
      let seam = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.024, fp);
      let brush = (mat_periodic_noise(vec2<f32>(m.uv.x * 4.0, m.uv.y * 0.5), 16u, 301u) - 0.5) * 0.05 * mat_band(24.0, fp);
      let led = select(0.0, 1.0, abs(fract(m.uv.x * 2.0) - 0.5) < 0.05 && abs(fract(m.uv.y * 2.0) - 0.10) < 0.016);
      s.albedo = mix(vec3<f32>(0.44, 0.48, 0.54) + vec3<f32>(brush + cell_var * 0.4), vec3<f32>(0.14, 0.16, 0.20), seam);
      s.rough = mix(0.28, 0.72, seam);
      s.gloss = mix(0.58, 0.12, seam);
      s.bump = normalize(vec3<f32>(brush * 1.8, -seam * 0.5, 1.0));
      s.emissive = vec3<f32>(0.12, 0.82, 1.25) * led;
    }
    case 29u { // GRASS_TURF: muted olive turf with dry yellow-brown patches (a hue shift, not only brightness)
      let blade = (mat_periodic_noise(m.uv, 28u, 307u) - 0.5) * 0.14 * mat_band(28.0, fp);
      let turf_var = (mat_periodic_noise(m.uv, 6u, 311u) - 0.5) * 0.10 * mat_band(6.0, fp);
      // Patch coverage keeps its mean (0.19) where the patches are too small to resolve.
      let dry_n = clamp((mat_periodic_noise(m.uv, 3u, 313u) - 0.35) * 1.6, 0.0, 1.0) * 0.55;
      let dry = mix(0.19, dry_n, mat_band(3.0, fp));
      let green = vec3<f32>(0.23, 0.30, 0.14) + vec3<f32>(turf_var * 0.5, blade * 0.5 + turf_var, blade * 0.15);
      s.albedo = mix(green, vec3<f32>(0.36, 0.33, 0.19) + vec3<f32>(blade * 0.4), dry);
      s.rough = 0.92;
      s.gloss = 0.02;
      s.bump = normalize(vec3<f32>(blade * 2.5, -blade * 2.5, 1.0));
    }
    case 30u { // DIRT_GRAVEL
      let peb = (mat_periodic_noise(m.uv, 24u, 317u) - 0.5) * 0.16 * mat_band(24.0, fp);
      s.albedo = vec3<f32>(0.37, 0.29, 0.21) + vec3<f32>(peb);
      s.rough = 0.94;
      s.gloss = 0.01;
      s.bump = normalize(vec3<f32>(peb * 2.6, peb * 2.2, 1.0));
    }
    case 31u { // LAVA_EMBER
      let n = mat_periodic_noise(m.uv, 8u, 331u);
      let crack = clamp(1.0 - abs(n - 0.5) * 8.0, 0.0, 1.0) * mat_band(8.0, fp);
      let pulse = 0.85 + 0.15 * sin(m.time * 2.5 + m.uv.x * TAU);
      s.albedo = mix(vec3<f32>(0.11, 0.10, 0.12), vec3<f32>(1.0, 0.35, 0.05), crack);
      s.rough = mix(0.88, 0.35, crack);
      s.gloss = 0.06;
      s.emissive = vec3<f32>(3.2, 0.95, 0.12) * (crack * pulse);
    }
    case 32u { // SLATE_ROOF
      let row = floor(m.uv.y * 6.0);
      let bx = fract(m.uv.x * 3.0 + 0.5 * (row % 2.0));
      let by = fract(m.uv.y * 6.0);
      let seam = select(0.0, 1.0, bx < 0.04 || by < 0.07) * mat_band(6.0, fp);
      let n = (mat_periodic_noise(m.uv, 10u, 347u) - 0.5) * 0.08 * mat_band(10.0, fp);
      s.albedo = mix(vec3<f32>(0.24, 0.27, 0.32) + vec3<f32>(n), vec3<f32>(0.13, 0.15, 0.18), seam);
      s.rough = mix(0.68, 0.92, seam);
      s.gloss = mix(0.14, 0.02, seam);
    }
    case 33u { // TRAVERTINE
      let band = sin(m.uv.y * 10.0 * TAU + mat_periodic_noise(m.uv, 6u, 353u) * 2.2) * 0.06 * mat_band(10.0, fp);
      let pore = (mat_periodic_noise(m.uv, 24u, 359u) - 0.5) * 0.08 * mat_band(24.0, fp);
      s.albedo = vec3<f32>(0.83, 0.77, 0.65) + vec3<f32>(band + pore + cell_var * 0.5);
      s.rough = 0.54;
      s.gloss = 0.18;
    }
    case 34u { // BASALT_HEX
      let sx = m.uv.x * 6.0;
      let sy = m.uv.y * 6.0;
      let fx = fract(sx + 0.5 * (floor(sy) % 2.0)) - 0.5;
      let fy = fract(sy) - 0.5;
      let d = max(abs(fx) * 1.15 + abs(fy) * 0.65, abs(fy) * 1.15);
      let seam = select(0.0, 1.0, d > 0.44) * mat_band(6.0, fp);
      let n = (mat_periodic_noise(m.uv, 12u, 367u) - 0.5) * 0.07 * mat_band(12.0, fp);
      s.albedo = mix(vec3<f32>(0.20, 0.21, 0.24) + vec3<f32>(n), vec3<f32>(0.09, 0.10, 0.12), seam);
      s.rough = mix(0.64, 0.92, seam);
      s.gloss = mix(0.16, 0.02, seam);
    }
    case 35u { // MOSAIC_TILE
      let gx = i32(floor(fract(m.uv.x) * 10.0));
      let gy = i32(floor(fract(m.uv.y) * 10.0));
      let grout = mat_grid_line(m.uv, vec2<f32>(10.0, 10.0), 0.07, fp);
      let gold = select(0.0, 1.0, ((gx * 3 + gy * 5) % 5) == 0) * mat_band(10.0, fp);
      let tile_c = mix(vec3<f32>(0.14, 0.46, 0.74), vec3<f32>(0.90, 0.74, 0.26), gold);
      s.albedo = mix(tile_c, vec3<f32>(0.20, 0.22, 0.26), grout);
      s.rough = mix(0.20, 0.85, grout);
      s.gloss = mix(mix(0.45, 0.82, gold), 0.04, grout);
    }
    case 36u { // STUCCO_CREAM
      let n = (mat_periodic_noise(m.uv, 20u, 373u) - 0.5) * 0.08 * mat_band(20.0, fp);
      s.albedo = vec3<f32>(0.88, 0.82, 0.72) + vec3<f32>(n + cell_var * 0.5);
      s.rough = 0.86;
      s.gloss = 0.04;
      s.bump = normalize(vec3<f32>(n * 1.8, -n * 1.6, 1.0));
    }
    case 37u { // ACOUSTIC_FOAM
      let fu = abs(fract(m.uv.x * 8.0) - 0.5) * 2.0;
      let fv = abs(fract(m.uv.y * 8.0) - 0.5) * 2.0;
      let pyr = clamp(1.0 - max(fu, fv), 0.0, 1.0) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.07, 0.08, 0.09), vec3<f32>(0.15, 0.16, 0.18), pyr);
      s.rough = 0.96;
      s.gloss = 0.0;
      s.bump = normalize(vec3<f32>((fu - 0.5) * 1.4, (fv - 0.5) * 1.4, 1.0));
    }
    case 38u { // SUBWAY_TILE
      let row = floor(m.uv.y * 8.0);
      let bx = fract(m.uv.x * 4.0 + 0.5 * (row % 2.0));
      let by = fract(m.uv.y * 8.0);
      let grout = select(0.0, 1.0, bx < 0.035 || by < 0.065) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.91, 0.92, 0.94), vec3<f32>(0.45, 0.47, 0.50), grout);
      s.rough = mix(0.14, 0.85, grout);
      s.gloss = mix(0.56, 0.03, grout);
    }
    case 39u { // TERRAZZO
      let c1 = select(0.0, 1.0, mat_periodic_noise(m.uv, 24u, 379u) > 0.74) * mat_band(24.0, fp);
      let c2 = select(0.0, 1.0, mat_periodic_noise(m.uv, 12u, 383u) > 0.78) * mat_band(12.0, fp);
      let base = mix(vec3<f32>(0.84, 0.82, 0.78), vec3<f32>(0.36, 0.48, 0.56), c1 * 0.75);
      s.albedo = mix(base, vec3<f32>(0.78, 0.54, 0.34), c2 * 0.55);
      s.rough = 0.18;
      s.gloss = 0.52;
    }
    case 40u { // BAMBOO_SLATS
      let wave = (sin(m.uv.x * 12.0 * TAU) * 0.5 + 0.5) * mat_band(12.0, fp);
      s.albedo = mix(vec3<f32>(0.48, 0.36, 0.18), vec3<f32>(0.76, 0.62, 0.35), 0.25 + 0.75 * wave);
      s.rough = 0.40;
      s.gloss = 0.24;
      s.bump = normalize(vec3<f32>(cos(m.uv.x * 12.0 * TAU) * 0.5, 0.0, 1.0));
    }
    case 41u { // MAHOGANY
      let grain = sin((m.uv.y * 18.0 + mat_periodic_noise(m.uv, 6u, 389u) * 2.0) * TAU) * 0.04 * mat_band(18.0, fp);
      let panel = mat_grid_line(m.uv, vec2<f32>(2.0, 1.0), 0.02, fp);
      s.albedo = mix(vec3<f32>(0.34, 0.11, 0.09) + vec3<f32>(grain), vec3<f32>(0.16, 0.05, 0.04), panel);
      s.rough = 0.24;
      s.gloss = 0.42;
    }
    case 42u { // WEATHERED_TIMBER
      let seam = select(0.0, 1.0, fract(m.uv.x * 5.0) < 0.045) * mat_band(5.0, fp);
      let g = (mat_periodic_noise(m.uv, 16u, 397u) - 0.5) * 0.12 * mat_band(16.0, fp);
      s.albedo = mix(vec3<f32>(0.44, 0.39, 0.33) + vec3<f32>(g), vec3<f32>(0.22, 0.19, 0.16), seam);
      s.rough = 0.84;
      s.gloss = 0.04;
    }
    case 43u { // VELVET_CRIMSON
      let fold = sin(m.uv.x * 6.0 * TAU) * 0.08 * mat_band(6.0, fp);
      s.albedo = vec3<f32>(0.54, 0.08, 0.14) + vec3<f32>(fold, fold * 0.2, fold * 0.3);
      s.rough = 0.90;
      s.gloss = 0.06;
    }
    case 44u { // TATAMI_MAT
      let border = select(0.0, 1.0, m.uv.x < 0.07 || m.uv.x > 0.93 || m.uv.y < 0.05 || m.uv.y > 0.95);
      let weave = sin(m.uv.x * 40.0 * TAU) * 0.03 * mat_band(40.0, fp);
      s.albedo = mix(vec3<f32>(0.76, 0.70, 0.45) + vec3<f32>(weave), vec3<f32>(0.15, 0.20, 0.18), border);
      s.rough = 0.86;
      s.gloss = 0.03;
    }
    case 45u { // LEATHER_TUFTED
      let du = fract((m.uv.x + m.uv.y) * 5.0) - 0.5;
      let dv = fract((m.uv.x - m.uv.y) * 5.0) - 0.5;
      let seam = select(0.0, 1.0, min(abs(du), abs(dv)) < 0.05) * mat_band(10.0, fp);
      s.albedo = mix(vec3<f32>(0.28, 0.16, 0.10), vec3<f32>(0.12, 0.06, 0.03), seam);
      s.rough = mix(0.42, 0.80, seam);
      s.gloss = mix(0.26, 0.04, seam);
    }
    case 46u { // CORRUGATED_METAL
      let rib = (sin(m.uv.x * 14.0 * TAU) * 0.5 + 0.5) * mat_band(14.0, fp);
      s.albedo = mix(vec3<f32>(0.34, 0.38, 0.42), vec3<f32>(0.62, 0.66, 0.70), rib);
      s.rough = 0.36;
      s.gloss = 0.62;
      s.bump = normalize(vec3<f32>(cos(m.uv.x * 14.0 * TAU) * 0.7, 0.0, 1.0));
    }
    case 47u { // BRASS_TRIM
      let seam = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.02, fp);
      let brush = sin(m.uv.x * 36.0 * TAU) * 0.02 * mat_band(36.0, fp);
      s.albedo = mix(vec3<f32>(0.82, 0.66, 0.30) + vec3<f32>(brush), vec3<f32>(0.42, 0.32, 0.12), seam);
      s.rough = mix(0.22, 0.58, seam);
      s.gloss = mix(0.78, 0.20, seam);
    }
    case 48u { // CHROME_RIBBED
      let flute = (sin(m.uv.x * 16.0 * TAU) * 0.5 + 0.5) * mat_band(16.0, fp);
      s.albedo = mix(vec3<f32>(0.64, 0.68, 0.74), vec3<f32>(0.94, 0.96, 0.98), flute);
      s.rough = 0.06;
      s.gloss = 0.92;
      s.bump = normalize(vec3<f32>(cos(m.uv.x * 16.0 * TAU) * 0.6, 0.0, 1.0));
    }
    case 49u { // ANODIZED_TITANIUM
      let seam = mat_grid_line(m.uv, vec2<f32>(2.0, 2.0), 0.018, fp);
      let n = (mat_periodic_noise(m.uv, 16u, 401u) - 0.5) * 0.04 * mat_band(16.0, fp);
      s.albedo = mix(vec3<f32>(0.26, 0.30, 0.36) + vec3<f32>(n), vec3<f32>(0.12, 0.15, 0.19), seam);
      s.rough = 0.28;
      s.gloss = 0.66;
    }
    case 50u { // CAST_IRON
      let pit = (mat_periodic_noise(m.uv, 24u, 409u) - 0.5) * 0.08 * mat_band(24.0, fp);
      s.albedo = vec3<f32>(0.19, 0.20, 0.22) + vec3<f32>(pit);
      s.rough = 0.64;
      s.gloss = 0.38;
    }
    case 51u { // CHAINLINK_GRATE
      let gx = fract((m.uv.x + m.uv.y) * 12.0) - 0.5;
      let gy = fract((m.uv.x - m.uv.y) * 12.0) - 0.5;
      let bar = select(0.0, 1.0, abs(gx) < 0.14 || abs(gy) < 0.14) * mat_band(12.0, fp);
      s.albedo = mix(vec3<f32>(0.10, 0.12, 0.14), vec3<f32>(0.52, 0.56, 0.60), bar);
      s.rough = mix(0.88, 0.32, bar);
      s.gloss = mix(0.04, 0.62, bar);
    }
    case 52u { // HEX_ENERGY_GRID
      let sx = m.uv.x * 6.0;
      let sy = m.uv.y * 6.0;
      let fx = fract(sx + 0.5 * (floor(sy) % 2.0)) - 0.5;
      let fy = fract(sy) - 0.5;
      let d = max(abs(fx) * 1.15 + abs(fy) * 0.65, abs(fy) * 1.15);
      let line = smoothstep(0.41, 0.47, d) * mat_band(6.0, fp);
      let pulse = 0.75 + 0.25 * sin(m.time * 2.8 + m.uv.y * TAU);
      s.albedo = mix(vec3<f32>(0.09, 0.16, 0.26), vec3<f32>(0.20, 0.90, 1.0), line);
      s.rough = 0.20;
      s.gloss = 0.52;
      s.emissive = vec3<f32>(0.22, 1.65, 2.35) * (line * pulse);
    }
    case 53u { // CIRCUIT_BOARD
      let fx = fract(m.uv.x * 8.0) - 0.5;
      let fy = fract(m.uv.y * 8.0) - 0.5;
      let trace = select(0.0, 1.0, abs(fx) < 0.05 || abs(fy) < 0.05) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.06, 0.28, 0.18), vec3<f32>(0.88, 0.72, 0.24), trace);
      s.rough = mix(0.32, 0.18, trace);
      s.gloss = mix(0.24, 0.78, trace);
      s.emissive = vec3<f32>(0.06, 0.45, 0.28) * trace;
    }
    case 54u { // HOLO_GLASS
      let wave = sin((m.uv.x + m.uv.y) * 5.0 * TAU + m.time * 1.6) * 0.5 + 0.5;
      let col = mix(vec3<f32>(0.22, 0.82, 0.98), vec3<f32>(0.78, 0.34, 0.96), wave);
      s.albedo = col;
      s.rough = 0.08;
      s.gloss = 0.80;
      s.emissive = col * 0.55;
    }
    case 55u { // NEON_MAGENTA
      let band = select(0.0, 1.0, fract(m.uv.y * 2.0) > 0.40 && fract(m.uv.y * 2.0) < 0.60);
      s.albedo = mix(vec3<f32>(0.14, 0.14, 0.18), vec3<f32>(0.96, 0.20, 0.70), band);
      s.rough = 0.22;
      s.gloss = 0.34;
      s.emissive = vec3<f32>(2.40, 0.30, 1.50) * band;
    }
    case 56u { // RUNE_STONE
      let ring = select(0.0, 1.0, abs(length(m.uv - vec2<f32>(0.5)) - 0.28) < 0.032) * mat_band(8.0, fp);
      let pulse = 0.72 + 0.28 * sin(m.time * 2.2);
      s.albedo = mix(vec3<f32>(0.17, 0.18, 0.23), vec3<f32>(0.48, 0.78, 1.0), ring);
      s.rough = mix(0.68, 0.20, ring);
      s.gloss = mix(0.14, 0.55, ring);
      s.emissive = vec3<f32>(0.45, 1.10, 2.30) * (ring * pulse);
    }
    case 57u { // BIO_CHITIN
      let rib = (sin(m.uv.y * 12.0 * TAU + sin(m.uv.x * 4.0 * TAU)) * 0.5 + 0.5) * mat_band(12.0, fp);
      s.albedo = mix(vec3<f32>(0.22, 0.30, 0.28), vec3<f32>(0.42, 0.24, 0.48), rib);
      s.rough = 0.28;
      s.gloss = 0.44;
    }
    case 58u { // SNOW_PACK
      let drift = (mat_periodic_noise(m.uv, 6u, 419u) - 0.5) * 0.08 * mat_band(6.0, fp);
      let spark = select(0.0, 0.12, mat_periodic_noise(m.uv, 32u, 421u) > 0.90) * mat_band(32.0, fp);
      s.albedo = vec3<f32>(0.90, 0.94, 0.98) + vec3<f32>(drift + spark);
      s.rough = 0.76 - spark * 2.0;
      s.gloss = 0.12 + spark;
    }
    case 59u { // GLACIER_ICE
      let n = mat_periodic_noise(m.uv, 8u, 431u);
      let crack = clamp(1.0 - abs(n - 0.5) * 9.0, 0.0, 1.0) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.50, 0.80, 0.95), vec3<f32>(0.88, 0.96, 1.0), crack * 0.8);
      s.rough = mix(0.08, 0.34, crack);
      s.gloss = mix(0.84, 0.40, crack);
    }
    case 60u { // DESERT_SAND
      let rip = sin((m.uv.x * 8.0 + sin(m.uv.y * 3.0 * TAU) * 0.3) * TAU) * 0.06 * mat_band(8.0, fp);
      s.albedo = vec3<f32>(0.84, 0.69, 0.44) + vec3<f32>(rip + cell_var * 0.5);
      s.rough = 0.88;
      s.gloss = 0.04;
      s.bump = normalize(vec3<f32>(rip * 2.2, 0.0, 1.0));
    }
    case 61u { // MOSSY_STONE
      let grout = mat_grid_line(m.uv, vec2<f32>(4.0, 4.0), 0.04, fp);
      let moss = clamp((mat_periodic_noise(m.uv, 6u, 439u) - 0.48) * 4.0, 0.0, 1.0) * mat_band(6.0, fp);
      s.albedo = mix(mix(vec3<f32>(0.38, 0.40, 0.41), vec3<f32>(0.18, 0.46, 0.16), moss), vec3<f32>(0.16, 0.22, 0.14), grout);
      s.rough = 0.86;
      s.gloss = 0.04;
    }
    case 62u { // WATER_RIPPLE
      let r1 = sin((m.uv.x * 6.0 + m.time * 0.4) * TAU) * cos((m.uv.y * 6.0 - m.time * 0.3) * TAU);
      let caust = clamp(r1 * 0.5 + 0.5, 0.0, 1.0) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.12, 0.42, 0.56), vec3<f32>(0.38, 0.76, 0.88), caust * 0.6);
      s.rough = 0.04;
      s.gloss = 0.88;
      s.bump = normalize(vec3<f32>(r1 * 0.18, -r1 * 0.18, 1.0));
    }
    default { // OBSIDIAN_GLASS (63u)
      let n = mat_periodic_noise(m.uv, 8u, 443u);
      let sheen = clamp(1.0 - abs(n - 0.5) * 6.0, 0.0, 1.0) * mat_band(8.0, fp);
      s.albedo = mix(vec3<f32>(0.06, 0.06, 0.09), vec3<f32>(0.24, 0.16, 0.34), sheen * 0.6);
      s.rough = 0.08;
      s.gloss = 0.82;
    }
  }
  s.albedo = clamp(s.albedo, vec3<f32>(0.01), vec3<f32>(0.98));
  return s;
}
"#
}

/// WGSL `fn cell_proc_metallic(m: u32, m_surf: u32) -> f32`: the authored metallic of procedural
/// cell material `m`; 0 for game ids `128..=254` and the sky whatever any built-in material's
/// metallic is (only their un-overridden look follows material 127, see `evaluate_material`), and
/// 0 for inline props (`m_surf == 5`) and the default exit panel (`m_surf == 6`). Generated from
/// [`builtin_material_defs`]; the renderer's physical module carries a committed copy between the
/// markers `// BEGIN generated: cell_proc_metallic` and `// END generated: cell_proc_metallic`, which a
/// test keeps equal to this text.
pub fn cell_proc_metallic_wgsl() -> String {
    let defs = builtin_material_defs();
    let mut seen = [false; 128];
    let mut groups: Vec<(f32, Vec<u8>)> = Vec::new();
    for def in &defs {
        assert!(def.id < 128, "builtin material '{}' has id {} outside 0..128", def.slug, def.id);
        let idx = def.id as usize;
        assert!(!seen[idx], "duplicate builtin material id {} ('{}')", def.id, def.slug);
        seen[idx] = true;
        if def.metallic != 0.0 {
            if let Some((_, ids)) = groups.iter_mut().find(|(v, _)| v.to_bits() == def.metallic.to_bits()) {
                ids.push(def.id);
            } else {
                groups.push((def.metallic, vec![def.id]));
            }
        }
    }
    for (id, &ok) in seen.iter().enumerate() {
        assert!(ok, "missing builtin material id {id} in 0..128");
    }
    groups.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = String::new();
    out.push_str("// BEGIN generated: cell_proc_metallic\n");
    out.push_str("fn cell_proc_metallic(m: u32, m_surf: u32) -> f32 {\n");
    out.push_str("  if (m_surf == 5u || m_surf == 6u) { return 0.0; }\n");
    out.push_str("  if (m >= 128u) { return 0.0; }\n");
    out.push_str("  switch m {\n");
    for (val, mut ids) in groups {
        ids.sort_unstable();
        let cases: Vec<String> = ids.into_iter().map(|id| format!("{id}u")).collect();
        out.push_str(&format!("    case {} {{ return {val:?}; }}\n", cases.join(", ")));
    }
    out.push_str("    default { return 0.0; }\n");
    out.push_str("  }\n");
    out.push_str("}\n");
    out.push_str("// END generated: cell_proc_metallic");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_metallic_table_covers_every_material() {
        let block = cell_proc_metallic_wgsl();
        assert!(block.starts_with("// BEGIN generated: cell_proc_metallic\n"));
        assert!(block.ends_with("\n// END generated: cell_proc_metallic"));

        let module_src = format!(
            "{block}\n@compute @workgroup_size(1)\nfn main() {{\n  let v = cell_proc_metallic(12u, 0u);\n  if (v < 0.0) {{}}\n}}\n"
        );
        let module = naga::front::wgsl::parse_str(&module_src).expect("generated cell_proc_metallic must parse");
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).expect("generated cell_proc_metallic must validate");

        // Parse each `case ... { return <val>; }` line and verify every material def matches.
        let mut found: std::collections::BTreeMap<u8, f32> = std::collections::BTreeMap::new();
        for line in block.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("case ") {
                let (ids_part, ret_part) = rest.split_once(" { return ").expect("case format");
                let val_str = ret_part.strip_suffix("; }").expect("return format");
                let val: f32 = val_str.parse().expect("f32 literal");
                for tok in ids_part.split(", ") {
                    let id: u8 = tok.strip_suffix('u').expect("u suffix").parse().expect("u8 id");
                    assert!(found.insert(id, val).is_none(), "material id {id} appeared twice in switch");
                }
            }
        }
        // Game ids (128..=254) never read a built-in material's value (#134).
        assert!(block.contains("  if (m >= 128u) { return 0.0; }\n  switch m {\n"), "game-id guard missing");
        assert!(!block.contains("min(m, 127u)"), "game ids must not be clamped onto material 127");
        assert!(found.keys().all(|&id| id < 128), "a case names a game id");
        for def in builtin_material_defs() {
            if def.metallic == 0.0 {
                assert!(
                    !found.contains_key(&def.id),
                    "zero-metallic material {} ({}) appeared in case",
                    def.id,
                    def.slug
                );
            } else {
                let got = found.get(&def.id).copied();
                assert_eq!(got, Some(def.metallic), "material {} ({}) metallic mismatch", def.id, def.slug);
            }
        }
    }

    /// Seamless means sample(u, v) == sample(u + 1, v) == sample(u, v + 1) for every material.
    #[test]
    fn every_baked_material_map_is_periodic() {
        let mut failures = Vec::new();
        for def in builtin_material_defs() {
            let mut bad = 0;
            for i in 0..400u32 {
                let u = ((i * 7919) % 997) as f32 / 997.0;
                let v = ((i * 104_729) % 991) as f32 / 991.0;
                let a = sample_pbr_point(&def, u, v);
                for b in [sample_pbr_point(&def, u + 1.0, v), sample_pbr_point(&def, u, v + 1.0)] {
                    let d = (0..3)
                        .map(|k| (a.0[k] - b.0[k]).abs())
                        .chain([(a.1 - b.1).abs(), (a.2 - b.2).abs(), (a.3 - b.3).abs(), (a.4 - b.4).abs()])
                        .fold(0.0f32, f32::max);
                    if d > 1e-2 {
                        bad += 1;
                    }
                }
            }
            if bad > 4 {
                failures.push(format!("{} ({bad}/800)", def.slug));
            }
        }
        assert!(failures.is_empty(), "non-periodic baked maps: {}", failures.join(", "));
    }
}
