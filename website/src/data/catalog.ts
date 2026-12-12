/** Data the site shows. Everything here is read from the engine's starter content (`assets/`) or from the
 *  release run's logs; the copies under `public/starter/` are byte-identical to `assets/`. */

export type GeometryMode = 'Euclidean' | 'Hybrid' | 'Non-Euclidean';

export interface LevelInfo {
  id: string;
  title: string;
  /** `geometry_mode` in `assets/levels/level_playlist.toml`. */
  mode: GeometryMode;
  /** Cell count reported by `manifold levels validate --strict` in the release run. */
  cells: number;
}

/** The 10 starter levels in playlist order (`assets/levels/level_playlist.toml`). */
export const LEVELS: LevelInfo[] = [
  { id: 'euclidean_facility', title: 'Aether Euclidean Research Facility', mode: 'Euclidean', cells: 65 },
  { id: 'scifi_reactor_station', title: 'Helios Sci-Fi Orbital Reactor Station', mode: 'Euclidean', cells: 55 },
  { id: 'medieval_arcane_sanctum', title: 'Eldritch Non-Euclidean Arcane Sanctum', mode: 'Hybrid', cells: 55 },
  { id: 'classical_marble_museum', title: 'Pantheon Classical Marble Museum', mode: 'Euclidean', cells: 65 },
  { id: 'industrial_warehouse_yard', title: 'Foundry Industrial Warehouse & Freight Yard', mode: 'Euclidean', cells: 50 },
  { id: 'non_euclidean_backrooms', title: 'Liminal Non-Euclidean Threshold', mode: 'Non-Euclidean', cells: 29 },
  { id: 'nexus_citadel_hub', title: 'Nexus Citadel: Civic Hub & Cyber Bazaar', mode: 'Hybrid', cells: 70 },
  { id: 'arctic_anomaly_observatory', title: 'Borealis Arctic Anomaly Observatory', mode: 'Hybrid', cells: 50 },
  { id: 'physics_proving_grounds', title: 'Kinetic Physics Proving Grounds', mode: 'Hybrid', cells: 97 },
  { id: 'zen_garden_sanctuary', title: 'Sakura Zen Garden Sanctuary', mode: 'Hybrid', cells: 87 },
];

export const levelImage = (id: string, small = false) => `/renders/release/${id}${small ? '-480' : ''}.jpg`;
/** srcset for a level's frame (480 and 1280 wide) and for its picker thumbnail (160 and 480 wide). */
export const levelSrcSet = (id: string) => `/renders/release/${id}-480.jpg 480w, /renders/release/${id}.jpg 1280w`;
export const thumbSrcSet = (id: string) => `/renders/release/${id}-160.jpg 160w, /renders/release/${id}-480.jpg 480w`;
export const levelBlueprint = (id: string) => `/starter/levels/${id}.toml`;

/** The 128 built-in PBR material slots, in slot order (`assets/materials/*.toml`). */
export const MATERIALS: string[] = [
  'concrete', 'carpet', 'wallpaper', 'ceil_tile', 'white_tile', 'brushed_steel', 'wood_planks', 'brick',
  'plaster', 'asphalt', 'cobblestone', 'rusted_iron', 'glass_panel', 'mirror', 'neon_trim', 'hazard_stripe',
  'marble_white', 'marble_black', 'granite', 'sandstone', 'terracotta', 'checker_tile', 'parquet_wood',
  'dark_walnut', 'diamond_plate', 'copper_patina', 'gold_leaf', 'carbon_fiber', 'scifi_hull', 'grass_turf',
  'dirt_gravel', 'lava_ember', 'slate_roof', 'travertine', 'basalt_hex', 'mosaic_tile', 'stucco_cream',
  'acoustic_foam', 'subway_tile', 'terrazzo', 'bamboo_slats', 'mahogany', 'weathered_timber', 'velvet_crimson',
  'tatami_mat', 'leather_tufted', 'corrugated_metal', 'brass_trim', 'chrome_ribbed', 'anodized_titanium',
  'cast_iron', 'chainlink_grate', 'hex_energy_grid', 'circuit_board', 'holo_glass', 'neon_magenta', 'rune_stone',
  'bio_chitin', 'snow_pack', 'glacier_ice', 'desert_sand', 'mossy_stone', 'water_ripple', 'obsidian_glass',
  'limestone_ashlar', 'red_slate', 'herringbone_brick', 'stucco_terracotta', 'concrete_ribbed', 'concrete_wet',
  'asphalt_cracked', 'sidewalk_paver', 'ceramic_emerald', 'ceramic_cobalt', 'porcelain_ivory', 'plaster_venetian',
  'jade_polished', 'malachite_vein', 'lapis_lazuli', 'amethyst_geode', 'onyx_banded', 'alabaster_glow',
  'basalt_rough', 'limestone_carved', 'egyptian_sandstone', 'temple_mosaic', 'cherry_wood', 'birch_plywood',
  'ebony_lacquer', 'cork_panel', 'wicker_weave', 'linen_cream', 'silk_royal_blue', 'denim_indigo', 'tartan_plaid',
  'carpet_plush_red', 'carpet_cyber_grid', 'rubber_mat', 'galvanized_steel', 'copper_brushed', 'bronze_aged',
  'titanium_hex', 'carbon_kevlar', 'steel_riveted', 'hazard_bio_green', 'solar_cell_blue', 'vent_louver',
  'pipe_insulated', 'gold_filigree', 'chrome_mirror_hex', 'neon_emerald', 'neon_amber', 'neon_violet',
  'plasma_conduit', 'quantum_lattice', 'void_starfield', 'forcefield_amber', 'holo_scanline', 'reactor_core_wall',
  'trampoline_pad', 'deep_water', 'frozen_pond', 'mud_wet', 'autumn_leaves', 'pine_needles', 'coral_pink',
  'volcanic_ash', 'moss_velvet',
];

/** The 16 stock music tracks (`assets/music/*.wav`). */
export const MUSIC_TRACKS: string[] = [
  'track_aether_ambient_synth', 'track_arcane_cathedral_choir', 'track_boss_anomaly_overdrive',
  'track_chase_tension_percussion', 'track_citadel_hub_plaza', 'track_deep_ocean_abyss', 'track_desert_oasis_oud',
  'track_frozen_observatory', 'track_helios_cyber_pulse', 'track_industrial_foundry_beat',
  'track_liminal_tape_drone', 'track_marble_classical_arp', 'track_neon_cyber_market',
  'track_proving_grounds_pulse', 'track_victory_horizon_theme', 'track_zen_bamboo_flute',
];
