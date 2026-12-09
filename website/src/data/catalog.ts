export interface LevelInfo {
  id: string;
  title: string;
  shortTitle: string;
  geometryMode: 'Euclidean' | 'Hybrid' | 'Non-Euclidean';
  postProfile: 'CleanModern' | 'HighContrastSciFi' | 'CinematicFilmic' | 'RetroCamcorder';
  cells: number;
  reachable: number;
  exitSteps: number;
  musicTrack: string;
  ambienceTrack: string;
  renderImage: string;
  normalImage?: string;
  giImage?: string;
  hudImage?: string;
  mapImage?: string;
  blueprintPath: string;
  description: string;
  accentHex: string;
  objective: string;
  dialogueSpeaker: string;
  dialogueBody: string;
  lightsSummary: string;
  rulesSummary: string;
}

export interface MeshAssetInfo {
  id: string;
  category: 'Sci-Fi' | 'Architectural' | 'Industrial' | 'Office & Liminal' | 'Fantasy & Dungeon' | 'Nature & Pawns';
  heightMeters: number;
  animated: boolean;
  description: string;
}

export interface MaterialAssetInfo {
  id: number;
  slug: string;
  category: 'Architectural' | 'Metal' | 'Natural' | 'Sci-Fi & FX' | 'Stone & Marble';
  roughness: number;
  metallic: number;
  emissive: boolean;
}

export interface AudioEntryInfo {
  id: string;
  bus: 'Music' | 'Ambience' | 'Sfx' | 'Ui';
  category: string;
  durationSecs: number;
  looping: boolean;
  url: string;
  description: string;
}

export interface CrateInfo {
  name: string;
  layer: 'Core' | 'Simulation' | 'Rendering' | 'Media & UI' | 'Apps';
  role: string;
  highlights: string[];
  unsafeCode: 'Forbid' | 'Isolated NGX FFI';
}

export const LEVELS: LevelInfo[] = [
  {
    id: 'scifi_reactor_station',
    title: 'Helios Sci-Fi Orbital Reactor Station',
    shortTitle: 'Helios Reactor',
    geometryMode: 'Euclidean',
    postProfile: 'HighContrastSciFi',
    cells: 55,
    reachable: 54,
    exitSteps: 12,
    musicTrack: 'track_helios_cyber_pulse',
    ambienceTrack: 'ambient_reactor_drone',
    renderImage: '/renders/scifi_reactor_station.png',
    normalImage: '/renders/scifi_reactor_normal.png',
    giImage: '/renders/scifi_reactor_gi.png',
    hudImage: '/renders/scifi_reactor_hud.png',
    blueprintPath: '/starter/levels/scifi_reactor_station.toml',
    description:
      'Orbital fusion reactor hall featuring portal-unfolded cyan core lighting, automated dual sentry turrets, destructible physics props, and a keycard-locked Cryo-Medbay bulkhead unlocked via declarative rules.',
    accentHex: '#22d3ee',
    objective: 'COLLECT CLEARANCE CARD TO UNLOCK CRYO-MEDBAY BULKHEAD',
    dialogueSpeaker: 'HELIOS STATION AI',
    dialogueBody:
      'FUSION CORE OUTPUT STABLE AT 98.4%. LOCATE THE SECURITY CLEARANCE CARD IN AIRLOCK BAY TO UNLOCK THE CRYO-MEDBAY BULKHEAD.',
    lightsSummary: 'Cyan Fusion Core (4.0) · Red Sentry Spots (1.8) · Cryo Teal (2.4)',
    rulesSummary: 'OnActorInteracted(clearance_card) -> GiveItem + UnlockDoor + OpenDoor + GI Rebake',
  },
  {
    id: 'medieval_arcane_sanctum',
    title: 'Eldritch Non-Euclidean Arcane Sanctum',
    shortTitle: 'Arcane Sanctum',
    geometryMode: 'Hybrid',
    postProfile: 'CinematicFilmic',
    cells: 55,
    reachable: 55,
    exitSteps: 6,
    musicTrack: 'track_arcane_cathedral_choir',
    ambienceTrack: 'ambient_dungeon_rumble',
    renderImage: '/renders/medieval_arcane_sanctum.png',
    blueprintPath: '/starter/levels/medieval_arcane_sanctum.toml',
    description:
      'Hybrid Euclidean sandstone nave seamlessly linked into a Non-Euclidean TARDIS reliquary vault with flickering warm wall-torch point lights, glowing violet arcane crystal pools, and ray-traced pillar shadows.',
    accentHex: '#f59e0b',
    objective: 'ENTER THE IMPOSSIBLE RELIQUARY AND CLAIM THE ARCANE SWORD',
    dialogueSpeaker: 'SANCTUM INSCRIPTION',
    dialogueBody:
      'THE VAULT BEYOND THIS ARCHWAY FOLDS FIVE CHAMBERS INTO ONE. WATCH YOUR BEARINGS AS PORTAL CHIRALITY SHIFTS.',
    lightsSummary: 'Flickering Warm Wall Torches (2.6) · Arcane Crystal Violet (3.2)',
    rulesSummary: 'OnTrigger(entered_reliquary) -> ShowDialogue + PlaySfx(portal_transition)',
  },
  {
    id: 'euclidean_facility',
    title: 'Aether Euclidean Research Facility',
    shortTitle: 'Aether Facility',
    geometryMode: 'Euclidean',
    postProfile: 'CleanModern',
    cells: 65,
    reachable: 62,
    exitSteps: 12,
    musicTrack: 'track_aether_ambient_synth',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/euclidean_facility.png',
    blueprintPath: '/starter/levels/euclidean_facility.toml',
    description:
      'Strict 3D Euclidean open-sky sunlit courtyard and multi-room laboratory proving mathematically valid R3 meter embedding, ray-traced directional sun shadows, atmospheric sky scattering, and dynamic crates.',
    accentHex: '#38bdf8',
    objective: 'TEST 3D JUMP PHYSICS, INTERACT WITH SURVEY DRONE, REACH NORTH EXIT',
    dialogueSpeaker: 'AETHER RESEARCH TERMINAL',
    dialogueBody:
      'EUCLIDEAN EMBEDDING VERIFIED: 65/65 CELLS MAP BIJECTIVELY TO GLOBAL METERS. TRY THROWING RIGID-BODY ORBS WITH RIGHT CLICK.',
    lightsSummary: 'Directional Noon Sun (2.7) · Courtyard Sky Dome · Cyan Hologram Beacon',
    rulesSummary: 'OnTrigger(courtyard_entry) -> ShowDialogue + Dynamic Physics Crates',
  },
  {
    id: 'classical_marble_museum',
    title: 'Pantheon Classical Marble Museum',
    shortTitle: 'Marble Museum',
    geometryMode: 'Euclidean',
    postProfile: 'CinematicFilmic',
    cells: 65,
    reachable: 64,
    exitSteps: 12,
    musicTrack: 'track_marble_classical_arp',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/classical_marble_museum.png',
    blueprintPath: '/starter/levels/classical_marble_museum.toml',
    description:
      'Carrara & Nero Marquina polished marble rotunda with multi-bounce glossy floor reflections, golden-hour low-angle directional sun shafts, stone archways, and an open-air sculpture courtyard.',
    accentHex: '#e2e8f0',
    objective: 'EXPLORE THE POLISHED MARBLE GALLERY & SCULPTURE ROTUNDA',
    dialogueSpeaker: 'CURATOR AUDIO GUIDE',
    dialogueBody:
      'ALL FLOOR REFLECTIONS ARE COMPUTED VIA LIVE MULTI-BOUNCE WGSL RAY TRACING WITH PER-PIXEL ROUGHNESS AND NORMAL PERTURBATION.',
    lightsSummary: 'Golden Hour Sunset Sun (3.1) · Warm Gallery Uplights',
    rulesSummary: 'Gallery Plaque Triggers + Glossy Mirror/Marble Reflection Showcase',
  },
  {
    id: 'industrial_warehouse_yard',
    title: 'Foundry Industrial Warehouse & Freight Yard',
    shortTitle: 'Foundry Yard',
    geometryMode: 'Euclidean',
    postProfile: 'CinematicFilmic',
    cells: 50,
    reachable: 48,
    exitSteps: 9,
    musicTrack: 'track_industrial_foundry_beat',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/industrial_warehouse_yard.png',
    blueprintPath: '/starter/levels/industrial_warehouse_yard.toml',
    description:
      'Brick loading dock and open-sky asphalt freight yard stocked with pushable cargo crates, forklift carts, and chain-reacting explosive red barrels that blast scorch decals and radial shockwaves.',
    accentHex: '#fb923c',
    objective: 'SHOOT EXPLOSIVE BARRELS TO TEST RADIAL SHOCKWAVE CHAIN REACTIONS',
    dialogueSpeaker: 'FOREMAN DISPATCH',
    dialogueBody:
      'HAZARD WARNING: PRESSURIZED FUEL DRUMS IN BAY 2. PLASMA BOLTS DETONATE BARRELS AND LAUNCH NEARBY CRATES VIA RADIAL IMPULSE.',
    lightsSummary: 'Overcast Industrial Sky (1.75) · Amber Foundry Warning Lights',
    rulesSummary: 'OnActorDestroyed(explosive_barrel) -> Radial Shockwave + Scorch Decal + Sparks',
  },
  {
    id: 'non_euclidean_backrooms',
    title: 'Liminal Non-Euclidean Threshold',
    shortTitle: 'Liminal Backrooms',
    geometryMode: 'Non-Euclidean',
    postProfile: 'RetroCamcorder',
    cells: 29,
    reachable: 29,
    exitSteps: 4,
    musicTrack: 'track_liminal_tape_drone',
    ambienceTrack: 'ambient_fluorescent_hum',
    renderImage: '/renders/non_euclidean_backrooms.png',
    mapImage: '/renders/non_euclidean_map.png',
    blueprintPath: '/starter/levels/non_euclidean_backrooms.toml',
    description:
      'Found-footage VHS Non-Euclidean labyrinth featuring orientation-reversing Möbius mirror loops (flipping player & rigid-body chirality), a TARDIS pocket chamber, flickering fluorescent hum, and a portal-aware Stalker AI.',
    accentHex: '#eab308',
    objective: 'NAVIGATE THE MÖBIUS MIRROR LOOP AND EVADE THE SENTINEL CONSTRUCT',
    dialogueSpeaker: 'CAMCORDER TAPE LOG #04',
    dialogueBody:
      'WE WALKED THROUGH THE EAST ARCHWAY AND EVERY WALL SIGN REVERSED LEFT-TO-RIGHT. COMPASS DRIFT CONFIRMED.',
    lightsSummary: 'Flickering Overhead Fluorescents · Dynamic Director Outages',
    rulesSummary: 'Möbius Flip Portals + Adaptive AI Threat Music Crossfade + VHS Glitch',
  },
];

export const MESH_CATALOG: MeshAssetInfo[] = [
  // Sci-Fi & Robotics (8)
  { id: 'survey_drone', category: 'Sci-Fi', heightMeters: 0.75, animated: true, description: 'Hovering autonomous orbital scanner drone with pulsing optic ring' },
  { id: 'defense_turret', category: 'Sci-Fi', heightMeters: 1.25, animated: true, description: 'Twin-barrel automated security turret with sweeping radar head' },
  { id: 'energy_reactor', category: 'Sci-Fi', heightMeters: 2.20, animated: true, description: 'Containment column with spinning luminous fusion plasma core' },
  { id: 'cryo_pod', category: 'Sci-Fi', heightMeters: 2.15, animated: false, description: 'Pressurized stasis chamber with tinted cylindrical canopy' },
  { id: 'holo_terminal', category: 'Sci-Fi', heightMeters: 1.45, animated: true, description: 'Angled control console projecting an animated cyan hologram' },
  { id: 'power_battery', category: 'Sci-Fi', heightMeters: 0.55, animated: false, description: 'Portable glowing energy cell pickup with armored endcaps' },
  { id: 'medkit_case', category: 'Sci-Fi', heightMeters: 0.35, animated: false, description: 'Field trauma kit with red medical cross emblem (+50 HP)' },
  { id: 'keycard_badge', category: 'Sci-Fi', heightMeters: 0.42, animated: true, description: 'Floating security clearance badge for rule-locked bulkheads' },
  // Architectural (7)
  { id: 'column_pillar', category: 'Architectural', heightMeters: 2.75, animated: false, description: 'Fluted classical stone column with plinth and capital' },
  { id: 'stone_archway', category: 'Architectural', heightMeters: 2.65, animated: false, description: 'Load-bearing dressed-stone portal frame and keystone' },
  { id: 'spiral_pedestal', category: 'Architectural', heightMeters: 1.15, animated: false, description: 'Stepped museum exhibition plinth for relics and sculptures' },
  { id: 'security_door', category: 'Architectural', heightMeters: 2.40, animated: false, description: 'Reinforced pneumatic blast bulkhead frame' },
  { id: 'wall_sconce', category: 'Architectural', heightMeters: 0.65, animated: false, description: 'Bracketed architectural corridor luminaire housing' },
  { id: 'street_lamp', category: 'Architectural', heightMeters: 3.10, animated: false, description: 'Outdoor courtyard iron lamp post with lantern dome' },
  { id: 'fountain_basin', category: 'Architectural', heightMeters: 1.20, animated: false, description: 'Tiered stone plaza fountain with reflective basin' },
  // Industrial (7)
  { id: 'cargo_crate', category: 'Industrial', heightMeters: 0.95, animated: false, description: 'Dynamic pushable heavy reinforced shipping crate' },
  { id: 'wooden_pallet', category: 'Industrial', heightMeters: 0.22, animated: false, description: 'Low-profile slatted timber warehouse loading pallet' },
  { id: 'oil_drum', category: 'Industrial', heightMeters: 1.05, animated: false, description: 'Ribbed steel 55-gallon industrial barrel' },
  { id: 'explosive_barrel', category: 'Industrial', heightMeters: 1.05, animated: false, description: 'Hazard-red pressurized fuel barrel with radial shockwave detonation' },
  { id: 'traffic_cone', category: 'Industrial', heightMeters: 0.68, animated: false, description: 'High-visibility reflective safety cone' },
  { id: 'forklift_cart', category: 'Industrial', heightMeters: 1.85, animated: false, description: 'Compact warehouse freight lift with dual steel tines' },
  { id: 'pipe_valve_assembly', category: 'Industrial', heightMeters: 1.40, animated: false, description: 'Industrial manifold pipe junction with crimson handwheel' },
  // Office & Liminal (6)
  { id: 'office_chair', category: 'Office & Liminal', heightMeters: 1.02, animated: false, description: 'Five-caster ergonomic swivel office chair' },
  { id: 'wood_desk', category: 'Office & Liminal', heightMeters: 0.80, animated: false, description: 'Liminal corporate cubicle writing desk' },
  { id: 'filing_cabinet', category: 'Office & Liminal', heightMeters: 1.35, animated: false, description: 'Four-drawer brushed steel archive cabinet' },
  { id: 'vhs_camcorder', category: 'Office & Liminal', heightMeters: 0.34, animated: false, description: '1990s shoulder-mount analog VHS tape recorder prop' },
  { id: 'crt_television', category: 'Office & Liminal', heightMeters: 0.62, animated: false, description: 'Curved-glass broadcast CRT monitor with phosphor glow' },
  { id: 'wet_floor_sign', category: 'Office & Liminal', heightMeters: 0.65, animated: false, description: 'Yellow A-frame janitorial hazard placard' },
  // Fantasy & Dungeon (6)
  { id: 'obelisk_core', category: 'Fantasy & Dungeon', heightMeters: 2.30, animated: true, description: 'Levitating runic obsidian monolith with rotating arcane ring' },
  { id: 'treasure_chest', category: 'Fantasy & Dungeon', heightMeters: 0.78, animated: false, description: 'Iron-banded oak reliquary chest with gold trim' },
  { id: 'wall_torch', category: 'Fantasy & Dungeon', heightMeters: 0.90, animated: true, description: 'Forged iron sconce with animated flickering flame' },
  { id: 'crystal_cluster', category: 'Fantasy & Dungeon', heightMeters: 1.15, animated: false, description: 'Faceted luminescent amethyst crystal formation' },
  { id: 'ancient_altar', category: 'Fantasy & Dungeon', heightMeters: 1.10, animated: false, description: 'Carved monolithic temple dais' },
  { id: 'sword_in_stone', category: 'Fantasy & Dungeon', heightMeters: 1.35, animated: false, description: 'Heroic broadsword embedded in a weathered ritual stone' },
  // Nature & Characters (6)
  { id: 'pine_tree', category: 'Nature & Pawns', heightMeters: 3.40, animated: false, description: 'Layered conifer tree for outdoor Euclidean courtyards' },
  { id: 'potted_plant', category: 'Nature & Pawns', heightMeters: 1.10, animated: false, description: 'Ceramic atrium planter with broad foliage' },
  { id: 'boulder_rock', category: 'Nature & Pawns', heightMeters: 0.92, animated: false, description: 'Faceted granite courtyard boulder' },
  { id: 'sentinel_construct', category: 'Nature & Pawns', heightMeters: 2.05, animated: true, description: 'Tall portal-aware Stalker AI construct with emissive visor' },
  { id: 'security_bot', category: 'Nature & Pawns', heightMeters: 1.65, animated: true, description: 'Articulated bipedal facility patrol droid' },
  { id: 'mannequin_pawn', category: 'Nature & Pawns', heightMeters: 1.80, animated: false, description: 'Unreal-style 1.80m humanoid scale & proportion reference pawn' },
];

export const MATERIAL_CATALOG: MaterialAssetInfo[] = [
  { id: 0, slug: 'concrete', category: 'Architectural', roughness: 0.86, metallic: 0.0, emissive: false },
  { id: 1, slug: 'carpet', category: 'Architectural', roughness: 0.94, metallic: 0.0, emissive: false },
  { id: 2, slug: 'wallpaper', category: 'Architectural', roughness: 0.82, metallic: 0.0, emissive: false },
  { id: 3, slug: 'ceil_tile', category: 'Architectural', roughness: 0.88, metallic: 0.0, emissive: false },
  { id: 4, slug: 'white_tile', category: 'Architectural', roughness: 0.34, metallic: 0.0, emissive: false },
  { id: 5, slug: 'brushed_steel', category: 'Metal', roughness: 0.28, metallic: 0.88, emissive: false },
  { id: 6, slug: 'wood_planks', category: 'Natural', roughness: 0.72, metallic: 0.0, emissive: false },
  { id: 7, slug: 'brick', category: 'Architectural', roughness: 0.88, metallic: 0.0, emissive: false },
  { id: 8, slug: 'plaster', category: 'Architectural', roughness: 0.84, metallic: 0.0, emissive: false },
  { id: 9, slug: 'asphalt', category: 'Architectural', roughness: 0.90, metallic: 0.0, emissive: false },
  { id: 10, slug: 'cobblestone', category: 'Stone & Marble', roughness: 0.84, metallic: 0.0, emissive: false },
  { id: 11, slug: 'rusted_iron', category: 'Metal', roughness: 0.74, metallic: 0.65, emissive: false },
  { id: 12, slug: 'glass_panel', category: 'Sci-Fi & FX', roughness: 0.08, metallic: 0.10, emissive: false },
  { id: 13, slug: 'mirror', category: 'Sci-Fi & FX', roughness: 0.03, metallic: 0.96, emissive: false },
  { id: 14, slug: 'neon_trim', category: 'Sci-Fi & FX', roughness: 0.25, metallic: 0.20, emissive: true },
  { id: 15, slug: 'hazard_stripe', category: 'Sci-Fi & FX', roughness: 0.52, metallic: 0.15, emissive: false },
  { id: 16, slug: 'marble_white', category: 'Stone & Marble', roughness: 0.18, metallic: 0.02, emissive: false },
  { id: 17, slug: 'marble_black', category: 'Stone & Marble', roughness: 0.15, metallic: 0.04, emissive: false },
  { id: 18, slug: 'granite', category: 'Stone & Marble', roughness: 0.68, metallic: 0.0, emissive: false },
  { id: 19, slug: 'sandstone', category: 'Stone & Marble', roughness: 0.85, metallic: 0.0, emissive: false },
  { id: 20, slug: 'terracotta', category: 'Stone & Marble', roughness: 0.76, metallic: 0.0, emissive: false },
  { id: 21, slug: 'checker_tile', category: 'Architectural', roughness: 0.30, metallic: 0.0, emissive: false },
  { id: 22, slug: 'parquet_wood', category: 'Natural', roughness: 0.48, metallic: 0.0, emissive: false },
  { id: 23, slug: 'dark_walnut', category: 'Natural', roughness: 0.56, metallic: 0.0, emissive: false },
  { id: 24, slug: 'diamond_plate', category: 'Metal', roughness: 0.36, metallic: 0.86, emissive: false },
  { id: 25, slug: 'copper_patina', category: 'Metal', roughness: 0.50, metallic: 0.72, emissive: false },
  { id: 26, slug: 'gold_leaf', category: 'Metal', roughness: 0.22, metallic: 0.95, emissive: false },
  { id: 27, slug: 'carbon_fiber', category: 'Sci-Fi & FX', roughness: 0.32, metallic: 0.35, emissive: false },
  { id: 28, slug: 'scifi_hull', category: 'Sci-Fi & FX', roughness: 0.38, metallic: 0.68, emissive: false },
  { id: 29, slug: 'grass_turf', category: 'Natural', roughness: 0.92, metallic: 0.0, emissive: false },
  { id: 30, slug: 'dirt_gravel', category: 'Natural', roughness: 0.95, metallic: 0.0, emissive: false },
  { id: 31, slug: 'lava_ember', category: 'Sci-Fi & FX', roughness: 0.62, metallic: 0.0, emissive: true },
];

export const AUDIO_CATALOG: AudioEntryInfo[] = [
  // 8 Stereo Music Tracks
  { id: 'track_helios_cyber_pulse', bus: 'Music', category: 'Sci-Fi Synthwave', durationSecs: 6.0, looping: true, url: '/starter/music/track_helios_cyber_pulse.wav', description: 'Driving 120 BPM orbital fusion station pulse & arpeggio' },
  { id: 'track_arcane_cathedral_choir', bus: 'Music', category: 'Dark Fantasy', durationSecs: 6.0, looping: true, url: '/starter/music/track_arcane_cathedral_choir.wav', description: 'Haunting minor-key cathedral organ & harmonic choir pad' },
  { id: 'track_aether_ambient_synth', bus: 'Music', category: 'Ambient Sci-Fi', durationSecs: 6.0, looping: true, url: '/starter/music/track_aether_ambient_synth.wav', description: 'Clean atmospheric research facility synth chords' },
  { id: 'track_liminal_tape_drone', bus: 'Music', category: 'Liminal Horror', durationSecs: 6.0, looping: true, url: '/starter/music/track_liminal_tape_drone.wav', description: 'Wow-and-flutter detuned analog VHS tape drone' },
  { id: 'track_marble_classical_arp', bus: 'Music', category: 'Classical Gallery', durationSecs: 6.0, looping: true, url: '/starter/music/track_marble_classical_arp.wav', description: 'Elegant harpsichord-inspired classical museum arpeggio' },
  { id: 'track_industrial_foundry_beat', bus: 'Music', category: 'Industrial', durationSecs: 6.0, looping: true, url: '/starter/music/track_industrial_foundry_beat.wav', description: 'Heavy syncopated pneumatic anvil & bass groove' },
  { id: 'track_chase_tension_percussion', bus: 'Music', category: 'Adaptive Combat', durationSecs: 6.0, looping: true, url: '/starter/music/track_chase_tension_percussion.wav', description: 'High-adrenaline AI pursuit percussion (auto-crossfaded on threat > 0.48)' },
  { id: 'track_victory_horizon_theme', bus: 'Music', category: 'Triumph', durationSecs: 6.0, looping: true, url: '/starter/music/track_victory_horizon_theme.wav', description: 'Uplifting major-key campaign completion brass & shimmer' },
  // 4 Ambience Loops
  { id: 'ambient_reactor_drone', bus: 'Ambience', category: 'Environment', durationSecs: 2.2, looping: true, url: '/starter/audio/ambient_reactor_drone.wav', description: 'Deep magnetic fusion core resonance bed' },
  { id: 'ambient_fluorescent_hum', bus: 'Ambience', category: 'Environment', durationSecs: 2.0, looping: true, url: '/starter/audio/ambient_fluorescent_hum.wav', description: '60/120/240Hz Backrooms ballast hum' },
  { id: 'ambient_wind_courtyard', bus: 'Ambience', category: 'Environment', durationSecs: 2.5, looping: true, url: '/starter/audio/ambient_wind_courtyard.wav', description: 'Open-sky courtyard breeze & air movement' },
  { id: 'ambient_dungeon_rumble', bus: 'Ambience', category: 'Environment', durationSecs: 2.4, looping: true, url: '/starter/audio/ambient_dungeon_rumble.wav', description: 'Subterranean stone sanctum sub-bass rumble' },
  // Spatial SFX & UI Stingers
  { id: 'laser_turret_pulse', bus: 'Sfx', category: 'Combat', durationSecs: 0.36, looping: false, url: '/starter/audio/laser_turret_pulse.wav', description: 'High-energy plasma bolt discharge' },
  { id: 'explosion_thud', bus: 'Sfx', category: 'Combat', durationSecs: 1.10, looping: false, url: '/starter/audio/explosion_thud.wav', description: 'Sub-bass radial barrel detonation & shockwave tail' },
  { id: 'portal_transition', bus: 'Sfx', category: 'Portal', durationSecs: 0.85, looping: false, url: '/starter/audio/portal_transition.wav', description: 'Riemannian chart crossing spatial shimmer' },
  { id: 'mirror_chirality_flip', bus: 'Sfx', category: 'Portal', durationSecs: 0.95, looping: false, url: '/starter/audio/mirror_chirality_flip.wav', description: 'Orientation-reversing Möbius mirror phase sweep' },
  { id: 'door_hydraulic_open', bus: 'Sfx', category: 'Interact', durationSecs: 0.72, looping: false, url: '/starter/audio/door_hydraulic_open.wav', description: 'Heavy pneumatic security bulkhead release' },
  { id: 'sentinel_alert_horn', bus: 'Sfx', category: 'AI', durationSecs: 0.95, looping: false, url: '/starter/audio/sentinel_alert_horn.wav', description: 'Dissonant Stalker AI line-of-sight detection horn' },
  { id: 'vhs_tape_glitch', bus: 'Sfx', category: 'Horror', durationSecs: 0.50, looping: false, url: '/starter/audio/vhs_tape_glitch.wav', description: 'Analog camcorder tracking tear & static burst' },
  { id: 'footstep_metal', bus: 'Sfx', category: 'Footstep', durationSecs: 0.24, looping: false, url: '/starter/audio/footstep_metal.wav', description: 'Metallic grating & diamond-plate boot impact' },
  { id: 'terminal_chime', bus: 'Ui', category: 'UI', durationSecs: 0.45, looping: false, url: '/starter/audio/terminal_chime.wav', description: 'Crisp sci-fi terminal acknowledgement chime' },
  { id: 'keycard_pickup', bus: 'Ui', category: 'UI', durationSecs: 0.35, looping: false, url: '/starter/audio/keycard_pickup.wav', description: 'Security clearance card acquisition chirp' },
  { id: 'powerup_collect', bus: 'Ui', category: 'UI', durationSecs: 0.55, looping: false, url: '/starter/audio/powerup_collect.wav', description: 'Four-note ascending medkit & battery arpeggio' },
];

export const WORKSPACE_CRATES: CrateInfo[] = [
  { name: 'manifold-core', layer: 'Core', role: 'Unified Euclidean & Non-Euclidean World, Portals, CPU Ray Tracer, Blueprints & Declarative Rules', highlights: ['192B GpuCell', 'EuclideanEmbedding', 'TOML/RON/JSON Blueprints', 'Exact CPU/GPU parity'], unsafeCode: 'Forbid' },
  { name: 'manifold-physics', layer: 'Simulation', role: 'Portal-Aware 3D Physics Engine (Character, Rigid Bodies, Projectiles, Shockwaves & Triggers)', highlights: ['Gravity & Coyote Time', 'Möbius Chirality Flips', 'Swept Portal Projectiles', 'Radial Explosions'], unsafeCode: 'Forbid' },
  { name: 'manifold-procgen', layer: 'Core', role: 'Deterministic Euclidean & Non-Euclidean Procedural Level Set Pieces', highlights: ['Cone-5 Singularities', 'Möbius Loops', 'TARDIS Pocket Rooms', 'Hyperbolic {4,5} Halls'], unsafeCode: 'Forbid' },
  { name: 'manifold-light', layer: 'Simulation', role: 'Portal-Aware Radiosity, Area Light & Skylight Baker with Incremental Rebaking', highlights: ['1-Bounce Diffuse GI', 'Portal-Crossing Light', 'Real-Time Door Rebake'], unsafeCode: 'Forbid' },
  { name: 'manifold-assets', layer: 'Media & UI', role: 'glTF 2.0 / .glb Importer & Exporter, Stackless SAH BVH, 32 PBR Materials & 218-File Baker', highlights: ['40 Built-in .glb Meshes', '96 256px PBR Maps', 'Custom Texture Overrides', '32B BVH Nodes'], unsafeCode: 'Forbid' },
  { name: 'manifold-upscale', layer: 'Rendering', role: 'Multi-Vendor Temporal Upscaling & Sharpening Abstraction', highlights: ['Native NVIDIA DLSS NGX', 'WGSL FSR/TSR + RCAS', 'Apple Metal TSR', 'Halton Subpixel Jitter'], unsafeCode: 'Isolated NGX FFI' },
  { name: 'manifold-render', layer: 'Rendering', role: 'Cross-Vendor Single-State-Machine WGSL Ray Tracer, Denoiser & Post Pipeline', highlights: ['DX12 / Vulkan / Metal', '256 Portal-Unfolded Lights', 'À-Trous Spatial Denoiser', '10 G-Buffer Debug Views'], unsafeCode: 'Forbid' },
  { name: 'manifold-audio', layer: 'Media & UI', role: 'Centralized Audio Center: 5-Bus Submix, Dual-Deck Crossfade & Portal Spatializer', highlights: ['Master/Music/Amb/SFX/UI', 'Sidechain Ducking', 'Adaptive AI Threat Mix', 'WAV & OGG Decoder'], unsafeCode: 'Forbid' },
  { name: 'manifold-ui', layer: 'Media & UI', role: 'Zero-Bloat Pure-Rust RGBA8 HUD, Interactive Pause/Level/Settings Menus & Dialogue', highlights: ['Live Audio Bus Sliders', 'RT & Upscaler Toggles', 'Health/Ammo/Inventory HUD', 'NPC Dialogue Overlay'], unsafeCode: 'Forbid' },
  { name: 'manifold-input', layer: 'Media & UI', role: 'Remappable Semantic Controls (controls.toml) & Live Cross-Platform Gamepad Support', highlights: ['19 Remappable Actions', 'gilrs Xbox/DualSense/Deck', 'Radial Deadzones'], unsafeCode: 'Forbid' },
  { name: 'manifold-gameplay', layer: 'Simulation', role: 'Unreal-Style GameSession, LevelManager, AI, Doors, VFX Particles & Rule Engine', highlights: ['Multi-Level Playlists', 'F5/F9 Checkpoints', 'F8 Blueprint Hot-Reload', 'Explosive Chain Reactions'], unsafeCode: 'Forbid' },
  { name: 'manifold-app', layer: 'Apps', role: 'Native winit + wgpu Cross-Platform Window & Headless Screenshot Runner', highlights: ['Windows DX12 & Vulkan', 'Linux Vulkan', 'macOS Apple Metal', '--headless-shot Mode'], unsafeCode: 'Forbid' },
  { name: 'manifold-cli', layer: 'Apps', role: 'Headless LLM Developer CLI: Validate, Render, Playtest, Audio/Level Inspect & Scaffold', highlights: ['manifold playtest JSON', 'CPU/GPU Parity (agree)', '1080p GPU Benchmark', 'manifold new Scaffolder'], unsafeCode: 'Forbid' },
  { name: 'euclidean-starter', layer: 'Apps', role: 'Playable Multi-Level Campaign Template (6 Levels via LevelManager + AudioCenter)', highlights: ['Clone & Run Instantly', 'Full HUD & Menus', 'Physics & Rules Wired'], unsafeCode: 'Forbid' },
  { name: 'non-euclidean-backrooms', layer: 'Apps', role: 'Playable Liminal Non-Euclidean Horror Showcase (VHS Profile + Möbius Portals)', highlights: ['RetroCamcorder Post', 'Stalker AI Pursuit', 'Möbius Mirror Loop'], unsafeCode: 'Forbid' },
];

export const HARDWARE_MATRIX = [
  {
    vendor: 'NVIDIA GeForce / RTX',
    architectures: 'Blackwell · Ada · Ampere · Turing',
    backends: 'DX12 · Vulkan',
    upscaler: 'Native DLSS Super Resolution & DLAA (NGX) + WGSL FSR/TSR fallback',
    status: 'Verified (RTX Spark N1X — 74.4 FPS @ 1080p High RT)',
    badge: 'DLSS + RT',
  },
  {
    vendor: 'AMD Radeon RX',
    architectures: 'RDNA 4 · RDNA 3 · RDNA 2',
    backends: 'Vulkan · DX12',
    upscaler: 'Cross-Vendor WGSL FSR/TSR + AMD FidelityFX RCAS Sharpening',
    status: 'First-Class Cross-Vendor Pipeline (0 Proprietary Deps)',
    badge: 'FSR + RCAS',
  },
  {
    vendor: 'Apple Silicon',
    architectures: 'M4 · M3 · M2 · M1 (Pro/Max/Ultra)',
    backends: 'Apple Metal',
    upscaler: 'Metal TSR + RCAS within Apple 32B/sample Tile Memory Limits',
    status: 'Zero-Warning CI on macos-latest ARM64',
    badge: 'Metal Native',
  },
  {
    vendor: 'Intel Arc / Integrated',
    architectures: 'Battlemage · Alchemist · Xe',
    backends: 'Vulkan · DX12',
    upscaler: 'Cross-Vendor WGSL TSR + RCAS within Standard 8-Storage Limits',
    status: 'Universal wgpu::Limits::default() Compliant',
    badge: 'Universal RHI',
  },
];
