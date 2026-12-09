export interface LevelInfo {
  id: string;
  title: string;
  shortTitle: string;
  geometryMode: 'Euclidean' | 'Hybrid' | 'Non-Euclidean';
  postProfile: 'CleanModern' | 'HighContrastSciFi' | 'CinematicFilmic' | 'RetroCamcorder';
  cells: number;
  reachable: number;
  exitSteps: number;
  npcCount: number;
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

export interface GuiScreenCapture {
  id: string;
  label: string;
  image: string;
  caption: string;
  cliFlag: string;
}

export interface NpcTemplateInfo {
  id: string;
  name: string;
  title: string;
  faction: string;
  role: string;
  mesh: string;
  accentHex: string;
}

export interface MeshAssetInfo {
  id: string;
  category:
    | 'Articulated NPCs'
    | 'Sci-Fi'
    | 'Architectural'
    | 'Industrial'
    | 'Office & Interior'
    | 'Fantasy & Dungeon'
    | 'Nature & Pawns';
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

export const GUI_SHOWCASE_SCREENS: GuiScreenCapture[] = [
  {
    id: 'dialogue',
    label: 'NPC Dialogue',
    image: '/renders/gui_dialogue_vance.png',
    caption: 'Branching [1-4] dialogue overlay with procedural NPC avatar portrait, role/faction pills & item-gated quest choices.',
    cliFlag: '--talk-npc npc_dr_vance --ui-screen dialogue',
  },
  {
    id: 'hud',
    label: 'Glass HUD',
    image: '/renders/gui_hud_citadel.png',
    caption: 'Live cardinal compass, portal-aware radar minimap, dynamic reticle, contextual [E] prompt, vitals & plasma segments.',
    cliFlag: '--ui-screen hud',
  },
  {
    id: 'codex-npcs',
    label: 'NPC Codex',
    image: '/renders/gui_codex_npcs.png',
    caption: 'Live NPC Directory [Tab] displaying all 6 Nexus Citadel residents with procedural portraits, AI behaviors & distances.',
    cliFlag: '--ui-screen codex-npcs',
  },
  {
    id: 'codex',
    label: 'Quest Journal',
    image: '/renders/gui_codex_quests.png',
    caption: 'Integrated Quest Journal & collected keycards/items tracker synced directly with declarative blueprint rules.',
    cliFlag: '--ui-screen codex',
  },
  {
    id: 'settings',
    label: 'Settings',
    image: '/renders/gui_settings.png',
    caption: 'Draggable 5-bus Audio Center sliders + live Ray-Tracing Quality, Upscaler, Quality Preset, Debug G-Buffer & HUD toggles.',
    cliFlag: '--ui-screen settings',
  },
  {
    id: 'pause',
    label: 'Pause Menu',
    image: '/renders/gui_pause.png',
    caption: 'Glassmorphic two-column pause dashboard with real-time session telemetry, NPCs met, quests & asset library counts.',
    cliFlag: '--ui-screen pause',
  },
  {
    id: 'levels',
    label: '8 Worlds',
    image: '/renders/gui_levels.png',
    caption: 'Level Manager browser covering all 8 Euclidean, Hybrid & Non-Euclidean campaign worlds with instant hot-swap.',
    cliFlag: '--ui-screen levels',
  },
  {
    id: 'controls',
    label: 'Inspector',
    image: '/renders/gui_controls.png',
    caption: 'Remappable controls.toml reference paired with live Engine Asset & RHI Inspector (100 GLB · 64 PBR · 48 WAV).',
    cliFlag: '--ui-screen controls',
  },
];

export const NPC_TEMPLATES: NpcTemplateInfo[] = [
  { id: 'scientist_researcher', name: 'Dr. Elena Vance', title: 'Lead Manifold Physicist', faction: 'Aether Science', role: 'Quest Giver', mesh: 'npc_scientist', accentHex: '#38ccf8' },
  { id: 'companion_drone', name: 'ECHO-9', title: 'Portal Companion Drone', faction: 'Player Ally', role: 'Companion', mesh: 'npc_companion_drone', accentHex: '#38f5c0' },
  { id: 'bazaar_merchant', name: 'Vex Solari', title: 'Quartermaster & Supplies', faction: 'Free Traders', role: 'Merchant', mesh: 'npc_merchant', accentHex: '#f8c642' },
  { id: 'citadel_guard', name: 'Officer Dax Sterling', title: 'Citadel Patrol', faction: 'Citadel Guard', role: 'Guard', mesh: 'npc_guard', accentHex: '#56a8fa' },
  { id: 'cyber_netrunner', name: 'Zero-Bit', title: 'Cyber-Grid Netrunner', faction: 'Neon Syndicate', role: 'Scholar', mesh: 'npc_cyber_hacker', accentHex: '#f84ac0' },
  { id: 'arcane_archivist', name: 'Archivist Orin', title: 'Folded Vault Keeper', faction: 'Arcane Order', role: 'Scholar', mesh: 'npc_archivist', accentHex: '#b876ff' },
  { id: 'station_engineer', name: 'Chief Kael Mercer', title: 'Fusion Reactor Engineer', faction: 'Helios Ops', role: 'Scholar', mesh: 'npc_engineer', accentHex: '#f89830' },
  { id: 'trauma_medic', name: 'Dr. Mara Chen', title: 'Field Trauma Specialist', faction: 'Polar Med', role: 'Medic', mesh: 'npc_medic', accentHex: '#3ee098' },
  { id: 'sanctum_knight', name: 'Sir Rowan Vale', title: 'Sanctum Guardian Knight', faction: 'Dawn Order', role: 'Guard', mesh: 'npc_knight', accentHex: '#e8ba54' },
  { id: 'museum_docent', name: 'AURA-7', title: 'Synthetic Concierge', faction: 'Pantheon Trust', role: 'Guide', mesh: 'npc_android_guide', accentHex: '#6ce4ff' },
  { id: 'hazmat_mapper', name: 'Scout R. Mercer', title: 'Hazmat Anomaly Mapper', faction: 'Async Research', role: 'Scholar', mesh: 'npc_hazmat_scout', accentHex: '#ecce3e' },
  { id: 'frontier_wanderer', name: 'Kira Sol', title: 'Manifold Drifter', faction: 'Nomads', role: 'Villager', mesh: 'npc_wanderer', accentHex: '#f48c58' },
];

export const LEVELS: LevelInfo[] = [
  {
    id: 'nexus_citadel_hub',
    title: 'Nexus Citadel — Living NPC Hub & Archive',
    shortTitle: 'Nexus Citadel',
    geometryMode: 'Hybrid',
    postProfile: 'CinematicFilmic',
    cells: 70,
    reachable: 64,
    exitSteps: 10,
    npcCount: 6,
    musicTrack: 'track_citadel_hub_plaza',
    ambienceTrack: 'ambient_cyber_city_rain',
    renderImage: '/renders/nexus_citadel_hub.png',
    normalImage: '/renders/nexus_citadel_normal.png',
    giImage: '/renders/nexus_citadel_gi.png',
    hudImage: '/renders/gui_hud_citadel.png',
    blueprintPath: '/starter/levels/nexus_citadel_hub.toml',
    description:
      'Flagship Hybrid civic hub populated with 6 articulated NPCs — including Dr. Elena Vance (branching quest giver), ECHO-9 (portal-following companion drone), Vex Solari (merchant), Officer Dax (patrol), Zero-Bit in the neon Cyber Bazaar, and Archivist Orin inside the chirality-reversing Folded Archive.',
    accentHex: '#38ccf8',
    objective: 'SPEAK WITH DR. ELENA VANCE [E] & RECOVER THE FOLDED ARCHIVE CORE',
    dialogueSpeaker: 'DR. ELENA VANCE',
    dialogueBody:
      'Welcome to Nexus Citadel! Our Folded Archive to the north reverses portal chirality, and our Quantum Data Core is stranded inside. Can you retrieve it?',
    lightsSummary: 'Golden Concourse Sun (1.55) · Magenta/Cyan Bazaar Neon (3.4) · Archive Gold (3.0)',
    rulesSummary: 'Branching NPC Quest (citadel_data_core) -> CompleteQuest + citadel_passkey + OpenDoor(bazaar_gate)',
  },
  {
    id: 'scifi_reactor_station',
    title: 'Helios Sci-Fi Orbital Reactor Station',
    shortTitle: 'Helios Reactor',
    geometryMode: 'Euclidean',
    postProfile: 'HighContrastSciFi',
    cells: 55,
    reachable: 54,
    exitSteps: 12,
    npcCount: 1,
    musicTrack: 'track_helios_cyber_pulse',
    ambienceTrack: 'ambient_reactor_drone',
    renderImage: '/renders/scifi_reactor_station.png',
    normalImage: '/renders/scifi_reactor_normal.png',
    giImage: '/renders/scifi_reactor_gi.png',
    hudImage: '/renders/scifi_reactor_hud.png',
    blueprintPath: '/starter/levels/scifi_reactor_station.toml',
    description:
      'Orbital fusion reactor hall featuring portal-unfolded cyan core lighting, Chief Kael Mercer (suit-recharge engineer NPC), automated dual sentry turrets, destructible physics props, and a keycard-locked Cryo-Medbay bulkhead.',
    accentHex: '#22d3ee',
    objective: 'COLLECT CLEARANCE CARD TO UNLOCK CRYO-MEDBAY BULKHEAD',
    dialogueSpeaker: 'CHIEF KAEL MERCER',
    dialogueBody:
      'The fusion core is running hot and the Cryo-Medbay bulkhead is locked down. Grab the Clearance Card nearby, or want me to top off your suit battery?',
    lightsSummary: 'Cyan Fusion Core (4.0) · Red Sentry Spots (1.8) · Cryo Teal (2.4)',
    rulesSummary: 'OnActorInteracted(clearance_card) -> GiveItem + UnlockDoor + OpenDoor + GI Rebake',
  },
  {
    id: 'arctic_anomaly_observatory',
    title: 'Borealis Arctic Anomaly Observatory',
    shortTitle: 'Arctic Observatory',
    geometryMode: 'Hybrid',
    postProfile: 'CinematicFilmic',
    cells: 50,
    reachable: 49,
    exitSteps: 9,
    npcCount: 2,
    musicTrack: 'track_frozen_observatory',
    ambienceTrack: 'ambient_arctic_wind',
    renderImage: '/renders/arctic_anomaly_observatory.png',
    blueprintPath: '/starter/levels/arctic_anomaly_observatory.toml',
    description:
      'Polar open-sky glacier camp featuring snow_pack & glacier_ice PBR surfaces, a flickering stone-ringed campfire, footprints in the snow, expedition scientist & field medic NPCs, and the glowing Borealis Dome crystal anomaly.',
    accentHex: '#67e8f9',
    objective: 'ACCEPT BOREALIS THERMAL SCAN QUEST & REACH THE CRYSTAL DOME',
    dialogueSpeaker: 'DR. MARA CHEN',
    dialogueBody:
      'The crystal tree harmonics stabilize thermal drop inside the Borealis Dome. Step out of the arctic chill and let me restore your vitals.',
    lightsSummary: 'Polar Twilight Sky (1.15) · Warm Campfire Glow (3.8) · Borealis Cyan Crystal (3.6)',
    rulesSummary: 'Multi-NPC Quest Chain (borealis_scan) -> HealPlayer + aurora_prism Reward',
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
    npcCount: 1,
    musicTrack: 'track_arcane_cathedral_choir',
    ambienceTrack: 'ambient_dungeon_rumble',
    renderImage: '/renders/medieval_arcane_sanctum.png',
    blueprintPath: '/starter/levels/medieval_arcane_sanctum.toml',
    description:
      'Hybrid Euclidean sandstone nave guarded by Sir Rowan Vale (Dawn Order Knight NPC) linked seamlessly into a chirality-reversing Non-Euclidean TARDIS reliquary vault with flickering torches and violet arcane crystals.',
    accentHex: '#f59e0b',
    objective: 'SPEAK WITH SIR ROWAN VALE & CLAIM THE ARCANE BLADE',
    dialogueSpeaker: 'SIR ROWAN VALE',
    dialogueBody:
      'Beyond the North Archway lies the TARDIS Reliquary—larger inside than its stone doorway permits. Claim the Arcane Blade in the Ember Vault first.',
    lightsSummary: 'Flickering Wall Torches (3.4) · Violet Crystal Pool (2.8) · Amber Altar (3.6)',
    rulesSummary: 'NPC Quest (sanctum_blade) + OnActorInteracted(excalibur_stone) -> arcane_blade',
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
    npcCount: 1,
    musicTrack: 'track_aether_ambient_synth',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/euclidean_facility.png',
    blueprintPath: '/starter/levels/euclidean_facility.toml',
    description:
      'Strict 3D Euclidean open-sky sunlit courtyard and multi-room laboratory proving mathematically valid R3 meter embedding, ray-traced directional sun shadows, Dr. Elena Vance briefing NPC, and dynamic crates.',
    accentHex: '#38bdf8',
    objective: 'ACCEPT OPTICS BRIEFING [E], CALIBRATE SURVEY DRONE & REACH EAST LAB',
    dialogueSpeaker: 'DR. ELENA VANCE',
    dialogueBody:
      'Our open-sky Euclidean courtyard validates sun shadows and GI before entering the East Lab. Want me to log the calibration briefing?',
    lightsSummary: 'Directional Noon Sun (2.7) · Courtyard Sky Dome · Obelisk Gold (3.2)',
    rulesSummary: 'Euclidean Embedding Verified + NPC Quest (aether_optics_check) + Survey Drone',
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
    npcCount: 1,
    musicTrack: 'track_marble_classical_arp',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/classical_marble_museum.png',
    blueprintPath: '/starter/levels/classical_marble_museum.toml',
    description:
      'Carrara & Nero Marquina polished marble rotunda guided by AURA-7 (synthetic museum docent NPC) with multi-bounce glossy floor reflections, golden-hour directional sun shafts, and an open-air sculpture courtyard.',
    accentHex: '#e2e8f0',
    objective: 'TOUR THE MARBLE ROTUNDA WITH AURA-7 & EXPLORE SCULPTURE GARDEN',
    dialogueSpeaker: 'AURA-7 DOCENT',
    dialogueBody:
      'This rotunda pairs Carrara marble with ray-traced golden-hour sunlight spilling from the Sculpture Garden. Continue east to the Noir Gallery.',
    lightsSummary: 'Golden Hour Sunset Sun (2.9) · Noir Gallery Gold Accent (3.0)',
    rulesSummary: 'Interactive Android Docent NPC + Glossy Multi-Bounce Marble Reflections',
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
    npcCount: 1,
    musicTrack: 'track_industrial_foundry_beat',
    ambienceTrack: 'ambient_wind_courtyard',
    renderImage: '/renders/industrial_warehouse_yard.png',
    blueprintPath: '/starter/levels/industrial_warehouse_yard.toml',
    description:
      'Brick loading dock and open-sky asphalt freight yard overseen by Foreman Vance NPC, stocked with pushable cargo crates, forklift carts, and chain-reacting explosive red barrels.',
    accentHex: '#fb923c',
    objective: 'ACCEPT FOUNDRY BLAST TEST & DETONATE VOLATILE RED BARREL',
    dialogueSpeaker: 'FOREMAN VANCE',
    dialogueBody:
      'We are testing rigid-body debris shockwaves in the loading bay. Detonate the volatile red barrel safely, then exit east through the Asphalt Freight Yard.',
    lightsSummary: 'Overcast Industrial Sky (2.0) · Sodium Bay Glow (2.8) · Red Hazard Beacon',
    rulesSummary: 'NPC Quest (foundry_blast_test) + Explosive Radial Shockwave + Scorch Decals',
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
    npcCount: 1,
    musicTrack: 'track_liminal_tape_drone',
    ambienceTrack: 'ambient_fluorescent_hum',
    renderImage: '/renders/non_euclidean_backrooms.png',
    mapImage: '/renders/non_euclidean_map.png',
    blueprintPath: '/starter/levels/non_euclidean_backrooms.toml',
    description:
      'Found-footage VHS Non-Euclidean labyrinth featuring orientation-reversing Möbius mirror loops, Hazmat Scout Mercer (anomaly mapper NPC), a TARDIS pocket chamber, and a portal-aware Stalker AI.',
    accentHex: '#eab308',
    objective: 'SPEAK WITH HAZMAT SCOUT MERCER & NAVIGATE THE MÖBIUS LOOP',
    dialogueSpeaker: 'SCOUT R. MERCER',
    dialogueBody:
      'You are inside a Möbius portal fold. Walk East to flip your chirality, or head South into the Pocket Sanctum to reach the exit.',
    lightsSummary: 'Flickering Overhead Fluorescents · Dynamic Director Outages · CRT Glow',
    rulesSummary: 'Möbius Flip Portals + Hazmat Mapper NPC + Adaptive AI Threat Music',
  },
];

export const MESH_CATALOG: MeshAssetInfo[] = [
  // Articulated Animated NPCs (12)
  { id: 'npc_scientist', category: 'Articulated NPCs', animated: true, description: 'Animated research scientist NPC in lab coat holding cyan data pad' },
  { id: 'npc_guard', category: 'Articulated NPCs', animated: true, description: 'Animated security guard NPC with armor pauldrons & amber visor' },
  { id: 'npc_merchant', category: 'Articulated NPCs', animated: true, description: 'Animated cloaked merchant NPC with supply pack & glowing lantern' },
  { id: 'npc_engineer', category: 'Articulated NPCs', animated: true, description: 'Animated industrial technician NPC with hard hat & hydraulic wrench' },
  { id: 'npc_medic', category: 'Articulated NPCs', animated: true, description: 'Animated field trauma medic NPC with crimson emblem & bio-heal pack' },
  { id: 'npc_archivist', category: 'Articulated NPCs', animated: true, description: 'Animated robed arcane archivist NPC carrying luminous spell tome' },
  { id: 'npc_knight', category: 'Articulated NPCs', animated: true, description: 'Animated plate-armored knight NPC with crested helm & shield' },
  { id: 'npc_android_guide', category: 'Articulated NPCs', animated: true, description: 'Animated white-ceramic synthetic concierge droid with cyan halo' },
  { id: 'npc_hazmat_scout', category: 'Articulated NPCs', animated: true, description: 'Animated yellow hazmat anomaly scout NPC with air tank & visor' },
  { id: 'npc_wanderer', category: 'Articulated NPCs', animated: true, description: 'Animated desert/frontier traveler NPC with scarf & satchel' },
  { id: 'npc_cyber_hacker', category: 'Articulated NPCs', animated: true, description: 'Animated cyberpunk netrunner NPC with neon-magenta AR goggles' },
  { id: 'npc_companion_drone', category: 'Articulated NPCs', animated: true, description: 'Hovering spherical portal companion drone with orbiting cyan gyro-ring' },
  // Sci-Fi & Robotics (18)
  { id: 'survey_drone', category: 'Sci-Fi', animated: true, description: 'Hovering autonomous orbital scanner drone with pulsing optic ring' },
  { id: 'defense_turret', category: 'Sci-Fi', animated: true, description: 'Twin-barrel automated security turret with sweeping radar head' },
  { id: 'energy_reactor', category: 'Sci-Fi', animated: true, description: 'Containment column with spinning luminous fusion plasma core' },
  { id: 'cryo_pod', category: 'Sci-Fi', animated: false, description: 'Pressurized stasis chamber with tinted cylindrical canopy' },
  { id: 'holo_terminal', category: 'Sci-Fi', animated: true, description: 'Angled control console projecting an animated cyan hologram' },
  { id: 'power_battery', category: 'Sci-Fi', animated: false, description: 'Portable glowing energy cell pickup with armored endcaps' },
  { id: 'medkit_case', category: 'Sci-Fi', animated: false, description: 'Field trauma kit with red medical cross emblem (+50 HP)' },
  { id: 'keycard_badge', category: 'Sci-Fi', animated: true, description: 'Floating security clearance badge for rule-locked bulkheads' },
  { id: 'plasma_conduit', category: 'Sci-Fi', animated: true, description: 'Vertical plasma containment pylon with animated energy rings' },
  { id: 'teleporter_pad', category: 'Sci-Fi', animated: true, description: 'Circular quantum teleportation platform with glowing phase rings' },
  { id: 'server_tower', category: 'Sci-Fi', animated: false, description: 'High-density cybernetic server rack with LED telemetry bars' },
  { id: 'radar_dish', category: 'Sci-Fi', animated: true, description: 'Rotating deep-space orbital telemetry parabolic dish' },
  { id: 'airlock_console', category: 'Sci-Fi', animated: false, description: 'Dual-screen airlock pressurization control desk' },
  { id: 'vending_machine', category: 'Sci-Fi', animated: false, description: 'Illuminated cyber-bazaar refreshment vending unit' },
  { id: 'neon_billboard', category: 'Sci-Fi', animated: true, description: 'Floating holographic neon signage pylon for cyber plazas' },
  { id: 'hover_bike', category: 'Sci-Fi', animated: false, description: 'Sleek anti-gravity repulsor cruiser with glowing thruster pods' },
  { id: 'data_core', category: 'Sci-Fi', animated: true, description: 'Levitating crystalline quantum data core objective artifact' },
  { id: 'stasis_tube', category: 'Sci-Fi', animated: false, description: 'Bioluminescent glass containment cylinder for lab specimens' },
  // Architectural & Structural (15)
  { id: 'column_pillar', category: 'Architectural', animated: false, description: 'Fluted classical stone column with plinth and capital' },
  { id: 'stone_archway', category: 'Architectural', animated: false, description: 'Load-bearing dressed-stone portal frame and keystone' },
  { id: 'spiral_pedestal', category: 'Architectural', animated: false, description: 'Stepped museum exhibition plinth for relics and sculptures' },
  { id: 'security_door', category: 'Architectural', animated: false, description: 'Reinforced pneumatic blast bulkhead frame' },
  { id: 'wall_sconce', category: 'Architectural', animated: false, description: 'Bracketed architectural corridor luminaire housing' },
  { id: 'street_lamp', category: 'Architectural', animated: false, description: 'Outdoor courtyard iron lamp post with lantern dome' },
  { id: 'fountain_basin', category: 'Architectural', animated: false, description: 'Tiered stone plaza fountain with reflective water basin' },
  { id: 'gothic_pillar', category: 'Architectural', animated: false, description: 'Clustered cathedral stone buttress column' },
  { id: 'iron_railing', category: 'Architectural', animated: false, description: 'Wrought-iron architectural balustrade segment' },
  { id: 'stone_stair_block', category: 'Architectural', animated: false, description: 'Modular stepped dressed-stone dais staircase' },
  { id: 'park_bench', category: 'Architectural', animated: false, description: 'Slatted timber & cast-iron civic plaza bench' },
  { id: 'clock_tower_dial', category: 'Architectural', animated: true, description: 'Animated bronze civic clock face with sweeping hands' },
  { id: 'gazebo_pavilion', category: 'Architectural', animated: false, description: 'Four-column domed courtyard shelter pavilion' },
  { id: 'stone_statue', category: 'Architectural', animated: false, description: 'Classical carved marble bust on exhibition plinth' },
  { id: 'bridge_span', category: 'Architectural', animated: false, description: 'Arched structural courtyard footbridge segment' },
  // Industrial & Warehouse (15)
  { id: 'cargo_crate', category: 'Industrial', animated: false, description: 'Dynamic pushable heavy reinforced shipping crate' },
  { id: 'wooden_pallet', category: 'Industrial', animated: false, description: 'Low-profile slatted timber warehouse loading pallet' },
  { id: 'oil_drum', category: 'Industrial', animated: false, description: 'Ribbed steel 55-gallon industrial barrel' },
  { id: 'explosive_barrel', category: 'Industrial', animated: false, description: 'Hazard-red pressurized fuel barrel with radial shockwave detonation' },
  { id: 'traffic_cone', category: 'Industrial', animated: false, description: 'High-visibility reflective safety cone' },
  { id: 'forklift_cart', category: 'Industrial', animated: false, description: 'Compact warehouse freight lift with dual steel tines' },
  { id: 'pipe_valve_assembly', category: 'Industrial', animated: false, description: 'Industrial manifold pipe junction with crimson handwheel' },
  { id: 'shipping_container', category: 'Industrial', animated: false, description: 'Corrugated steel intermodal freight yard container' },
  { id: 'generator_unit', category: 'Industrial', animated: false, description: 'Heavy diesel backup power generator housing' },
  { id: 'conveyor_roller', category: 'Industrial', animated: false, description: 'Steel factory floor conveyor roller track' },
  { id: 'welding_tank', category: 'Industrial', animated: false, description: 'Pressurized dual-cylinder workshop welding cart' },
  { id: 'toolbox_chest', category: 'Industrial', animated: false, description: 'Rolling crimson steel mechanic tool chest' },
  { id: 'warning_beacon', category: 'Industrial', animated: true, description: 'Rotating amber industrial safety strobe pylon' },
  { id: 'crane_hoist', category: 'Industrial', animated: false, description: 'Overhead gantry chain hoist block & forged hook' },
  { id: 'fuel_silo', category: 'Industrial', animated: false, description: 'Vertical cylindrical refinery pressure storage tank' },
  // Office & Interior (14)
  { id: 'office_chair', category: 'Office & Interior', animated: false, description: 'Five-caster ergonomic swivel office chair' },
  { id: 'wood_desk', category: 'Office & Interior', animated: false, description: 'Liminal corporate cubicle writing desk' },
  { id: 'filing_cabinet', category: 'Office & Interior', animated: false, description: 'Four-drawer brushed steel archive cabinet' },
  { id: 'vhs_camcorder', category: 'Office & Interior', animated: false, description: '1990s shoulder-mount analog VHS tape recorder prop' },
  { id: 'crt_television', category: 'Office & Interior', animated: false, description: 'Curved-glass broadcast CRT monitor with phosphor glow' },
  { id: 'wet_floor_sign', category: 'Office & Interior', animated: false, description: 'Yellow A-frame janitorial hazard placard' },
  { id: 'sofa_couch', category: 'Office & Interior', animated: false, description: 'Plush three-seat executive lobby lounge sofa' },
  { id: 'bookshelf_tall', category: 'Office & Interior', animated: false, description: 'Multi-shelf walnut library bookcase filled with volumes' },
  { id: 'conference_table', category: 'Office & Interior', animated: false, description: 'Long polished boardroom & lab briefing table' },
  { id: 'water_cooler', category: 'Office & Interior', animated: false, description: 'Classic office dispenser with translucent blue jug' },
  { id: 'elevator_panel', category: 'Office & Interior', animated: false, description: 'Brushed brass floor-indicator elevator call station' },
  { id: 'arcade_cabinet', category: 'Office & Interior', animated: true, description: 'Retro glowing neon arcade kiosk for cyber lounges' },
  { id: 'grand_piano', category: 'Office & Interior', animated: false, description: 'Lacquered ebony concert grand piano with ivory keys' },
  { id: 'bed_frame', category: 'Office & Interior', animated: false, description: 'Modular quarters bunk & medbay recovery bed' },
  // Fantasy & Dungeon (14)
  { id: 'obelisk_core', category: 'Fantasy & Dungeon', animated: true, description: 'Levitating runic obsidian monolith with rotating arcane ring' },
  { id: 'treasure_chest', category: 'Fantasy & Dungeon', animated: false, description: 'Iron-banded oak reliquary chest with gold trim' },
  { id: 'wall_torch', category: 'Fantasy & Dungeon', animated: true, description: 'Forged iron sconce with animated flickering flame' },
  { id: 'crystal_cluster', category: 'Fantasy & Dungeon', animated: false, description: 'Faceted luminescent amethyst crystal formation' },
  { id: 'ancient_altar', category: 'Fantasy & Dungeon', animated: false, description: 'Carved monolithic temple dais' },
  { id: 'sword_in_stone', category: 'Fantasy & Dungeon', animated: false, description: 'Heroic broadsword embedded in a weathered ritual stone' },
  { id: 'iron_chandelier', category: 'Fantasy & Dungeon', animated: false, description: 'Wrought-iron candle ring cathedral chandelier' },
  { id: 'cauldron_brew', category: 'Fantasy & Dungeon', animated: true, description: 'Bubbling emerald alchemist iron cauldron' },
  { id: 'bookshelf_arcane', category: 'Fantasy & Dungeon', animated: false, description: 'Scroll-lined arcane study shelf with glowing grimoires' },
  { id: 'weapon_rack', category: 'Fantasy & Dungeon', animated: false, description: 'Timber armory stand displaying blades and shields' },
  { id: 'throne_chair', category: 'Fantasy & Dungeon', animated: false, description: 'Carved gilded royal throne with crimson velvet cushion' },
  { id: 'gargoyle_perch', category: 'Fantasy & Dungeon', animated: false, description: 'Weathered carved stone sanctum guardian statue' },
  { id: 'portal_mirror', category: 'Fantasy & Dungeon', animated: true, description: 'Ornate gilded mirror framing a shimmering arcane rift' },
  { id: 'anvil_forge', category: 'Fantasy & Dungeon', animated: false, description: 'Heavy cast-iron blacksmith anvil on timber block' },
  // Nature & Pawns (12)
  { id: 'pine_tree', category: 'Nature & Pawns', animated: false, description: 'Layered conifer tree for outdoor Euclidean courtyards' },
  { id: 'potted_plant', category: 'Nature & Pawns', animated: false, description: 'Ceramic atrium planter with broad foliage' },
  { id: 'boulder_rock', category: 'Nature & Pawns', animated: false, description: 'Faceted granite courtyard boulder' },
  { id: 'sentinel_construct', category: 'Nature & Pawns', animated: true, description: 'Tall portal-aware Stalker AI construct with emissive visor' },
  { id: 'security_bot', category: 'Nature & Pawns', animated: true, description: 'Articulated bipedal facility patrol droid' },
  { id: 'mannequin_pawn', category: 'Nature & Pawns', animated: false, description: 'Unreal-style 1.80m humanoid scale & proportion reference pawn' },
  { id: 'oak_tree', category: 'Nature & Pawns', animated: false, description: 'Broad-canopy deciduous civic plaza oak tree' },
  { id: 'palm_tree', category: 'Nature & Pawns', animated: false, description: 'Curved tropical courtyard palm with arched fronds' },
  { id: 'crystal_tree', category: 'Nature & Pawns', animated: true, description: 'Bioluminescent cyan crystalline anomaly tree' },
  { id: 'mushroom_cluster', category: 'Nature & Pawns', animated: false, description: 'Glowing subterranean fungal cluster' },
  { id: 'campfire_pit', category: 'Nature & Pawns', animated: true, description: 'Animated stone-ringed outdoor campfire with flickering embers' },
  { id: 'lily_pad_rock', category: 'Nature & Pawns', animated: false, description: 'Mossy zen garden stone surrounded by floating lotus pads' },
];

export const MATERIAL_CATALOG: MaterialAssetInfo[] = [
  // Core 32 PBR Materials (0..31)
  { id: 0, slug: 'concrete', category: 'Architectural', roughness: 0.82, metallic: 0.0, emissive: false },
  { id: 1, slug: 'carpet', category: 'Architectural', roughness: 0.95, metallic: 0.0, emissive: false },
  { id: 2, slug: 'wallpaper', category: 'Architectural', roughness: 0.78, metallic: 0.0, emissive: false },
  { id: 3, slug: 'ceil_tile', category: 'Architectural', roughness: 0.88, metallic: 0.0, emissive: true },
  { id: 4, slug: 'white_tile', category: 'Architectural', roughness: 0.20, metallic: 0.05, emissive: false },
  { id: 5, slug: 'brushed_steel', category: 'Metal', roughness: 0.25, metallic: 0.92, emissive: false },
  { id: 6, slug: 'wood_planks', category: 'Natural', roughness: 0.38, metallic: 0.0, emissive: false },
  { id: 7, slug: 'brick', category: 'Architectural', roughness: 0.86, metallic: 0.0, emissive: false },
  { id: 8, slug: 'plaster', category: 'Architectural', roughness: 0.70, metallic: 0.0, emissive: false },
  { id: 9, slug: 'asphalt', category: 'Architectural', roughness: 0.90, metallic: 0.0, emissive: false },
  { id: 10, slug: 'cobblestone', category: 'Stone & Marble', roughness: 0.75, metallic: 0.0, emissive: false },
  { id: 11, slug: 'rusted_iron', category: 'Metal', roughness: 0.78, metallic: 0.55, emissive: false },
  { id: 12, slug: 'glass_panel', category: 'Sci-Fi & FX', roughness: 0.07, metallic: 0.10, emissive: false },
  { id: 13, slug: 'mirror', category: 'Sci-Fi & FX', roughness: 0.01, metallic: 1.0, emissive: false },
  { id: 14, slug: 'neon_trim', category: 'Sci-Fi & FX', roughness: 0.22, metallic: 0.40, emissive: true },
  { id: 15, slug: 'hazard_stripe', category: 'Sci-Fi & FX', roughness: 0.46, metallic: 0.15, emissive: false },
  { id: 16, slug: 'marble_white', category: 'Stone & Marble', roughness: 0.12, metallic: 0.05, emissive: false },
  { id: 17, slug: 'marble_black', category: 'Stone & Marble', roughness: 0.11, metallic: 0.12, emissive: false },
  { id: 18, slug: 'granite', category: 'Stone & Marble', roughness: 0.24, metallic: 0.04, emissive: false },
  { id: 19, slug: 'sandstone', category: 'Stone & Marble', roughness: 0.84, metallic: 0.0, emissive: false },
  { id: 20, slug: 'terracotta', category: 'Stone & Marble', roughness: 0.58, metallic: 0.0, emissive: false },
  { id: 21, slug: 'checker_tile', category: 'Architectural', roughness: 0.16, metallic: 0.05, emissive: false },
  { id: 22, slug: 'parquet_wood', category: 'Natural', roughness: 0.30, metallic: 0.0, emissive: false },
  { id: 23, slug: 'dark_walnut', category: 'Natural', roughness: 0.32, metallic: 0.0, emissive: false },
  { id: 24, slug: 'diamond_plate', category: 'Metal', roughness: 0.32, metallic: 0.90, emissive: false },
  { id: 25, slug: 'copper_patina', category: 'Metal', roughness: 0.44, metallic: 0.78, emissive: false },
  { id: 26, slug: 'gold_leaf', category: 'Metal', roughness: 0.18, metallic: 0.96, emissive: false },
  { id: 27, slug: 'carbon_fiber', category: 'Sci-Fi & FX', roughness: 0.24, metallic: 0.35, emissive: false },
  { id: 28, slug: 'scifi_hull', category: 'Sci-Fi & FX', roughness: 0.30, metallic: 0.65, emissive: true },
  { id: 29, slug: 'grass_turf', category: 'Natural', roughness: 0.92, metallic: 0.0, emissive: false },
  { id: 30, slug: 'dirt_gravel', category: 'Natural', roughness: 0.93, metallic: 0.0, emissive: false },
  { id: 31, slug: 'lava_ember', category: 'Sci-Fi & FX', roughness: 0.85, metallic: 0.0, emissive: true },
  // Expanded 32 PBR Materials (32..63)
  { id: 32, slug: 'slate_roof', category: 'Architectural', roughness: 0.72, metallic: 0.04, emissive: false },
  { id: 33, slug: 'travertine', category: 'Stone & Marble', roughness: 0.56, metallic: 0.0, emissive: false },
  { id: 34, slug: 'basalt_hex', category: 'Stone & Marble', roughness: 0.68, metallic: 0.06, emissive: false },
  { id: 35, slug: 'mosaic_tile', category: 'Stone & Marble', roughness: 0.22, metallic: 0.25, emissive: false },
  { id: 36, slug: 'stucco_cream', category: 'Architectural', roughness: 0.86, metallic: 0.0, emissive: false },
  { id: 37, slug: 'acoustic_foam', category: 'Architectural', roughness: 0.96, metallic: 0.0, emissive: false },
  { id: 38, slug: 'subway_tile', category: 'Architectural', roughness: 0.16, metallic: 0.02, emissive: false },
  { id: 39, slug: 'terrazzo', category: 'Stone & Marble', roughness: 0.19, metallic: 0.04, emissive: false },
  { id: 40, slug: 'bamboo_slats', category: 'Natural', roughness: 0.42, metallic: 0.0, emissive: false },
  { id: 41, slug: 'mahogany', category: 'Natural', roughness: 0.24, metallic: 0.02, emissive: false },
  { id: 42, slug: 'weathered_timber', category: 'Natural', roughness: 0.82, metallic: 0.0, emissive: false },
  { id: 43, slug: 'velvet_crimson', category: 'Architectural', roughness: 0.90, metallic: 0.0, emissive: false },
  { id: 44, slug: 'tatami_mat', category: 'Natural', roughness: 0.86, metallic: 0.0, emissive: false },
  { id: 45, slug: 'leather_tufted', category: 'Architectural', roughness: 0.44, metallic: 0.02, emissive: false },
  { id: 46, slug: 'corrugated_metal', category: 'Metal', roughness: 0.36, metallic: 0.86, emissive: false },
  { id: 47, slug: 'brass_trim', category: 'Metal', roughness: 0.22, metallic: 0.92, emissive: false },
  { id: 48, slug: 'chrome_ribbed', category: 'Metal', roughness: 0.06, metallic: 0.98, emissive: false },
  { id: 49, slug: 'anodized_titanium', category: 'Metal', roughness: 0.28, metallic: 0.88, emissive: false },
  { id: 50, slug: 'cast_iron', category: 'Metal', roughness: 0.64, metallic: 0.82, emissive: false },
  { id: 51, slug: 'chainlink_grate', category: 'Metal', roughness: 0.38, metallic: 0.85, emissive: false },
  { id: 52, slug: 'hex_energy_grid', category: 'Sci-Fi & FX', roughness: 0.20, metallic: 0.45, emissive: true },
  { id: 53, slug: 'circuit_board', category: 'Sci-Fi & FX', roughness: 0.28, metallic: 0.65, emissive: true },
  { id: 54, slug: 'holo_glass', category: 'Sci-Fi & FX', roughness: 0.08, metallic: 0.20, emissive: true },
  { id: 55, slug: 'neon_magenta', category: 'Sci-Fi & FX', roughness: 0.22, metallic: 0.35, emissive: true },
  { id: 56, slug: 'rune_stone', category: 'Sci-Fi & FX', roughness: 0.66, metallic: 0.10, emissive: true },
  { id: 57, slug: 'bio_chitin', category: 'Sci-Fi & FX', roughness: 0.30, metallic: 0.28, emissive: false },
  { id: 58, slug: 'snow_pack', category: 'Natural', roughness: 0.78, metallic: 0.0, emissive: false },
  { id: 59, slug: 'glacier_ice', category: 'Natural', roughness: 0.10, metallic: 0.08, emissive: false },
  { id: 60, slug: 'desert_sand', category: 'Natural', roughness: 0.88, metallic: 0.0, emissive: false },
  { id: 61, slug: 'mossy_stone', category: 'Stone & Marble', roughness: 0.84, metallic: 0.0, emissive: false },
  { id: 62, slug: 'water_ripple', category: 'Natural', roughness: 0.04, metallic: 0.12, emissive: false },
  { id: 63, slug: 'obsidian_glass', category: 'Stone & Marble', roughness: 0.08, metallic: 0.25, emissive: false },
];

export const AUDIO_CATALOG: AudioEntryInfo[] = [
  // 12 Stereo Music Tracks
  { id: 'track_citadel_hub_plaza', bus: 'Music', category: 'Civic Sci-Fi Hub', durationSecs: 6.0, looping: true, url: '/starter/music/track_citadel_hub_plaza.wav', description: 'Warm sunlit Nexus Citadel civic synth anthem & harmonic chimes' },
  { id: 'track_neon_cyber_market', bus: 'Music', category: 'Cyberpunk Bazaar', durationSecs: 6.0, looping: true, url: '/starter/music/track_neon_cyber_market.wav', description: 'Vibrant arpeggiated neon market groove for Cyber Bazaar' },
  { id: 'track_frozen_observatory', bus: 'Music', category: 'Arctic Ambient', durationSecs: 6.0, looping: true, url: '/starter/music/track_frozen_observatory.wav', description: 'Crystalline glass bell pads & polar shimmer for Borealis Observatory' },
  { id: 'track_helios_cyber_pulse', bus: 'Music', category: 'Sci-Fi Synthwave', durationSecs: 6.0, looping: true, url: '/starter/music/track_helios_cyber_pulse.wav', description: 'Driving 120 BPM orbital fusion station pulse & arpeggio' },
  { id: 'track_arcane_cathedral_choir', bus: 'Music', category: 'Dark Fantasy', durationSecs: 6.0, looping: true, url: '/starter/music/track_arcane_cathedral_choir.wav', description: 'Haunting minor-key cathedral organ & harmonic choir pad' },
  { id: 'track_aether_ambient_synth', bus: 'Music', category: 'Ambient Sci-Fi', durationSecs: 6.0, looping: true, url: '/starter/music/track_aether_ambient_synth.wav', description: 'Clean atmospheric research facility synth chords' },
  { id: 'track_liminal_tape_drone', bus: 'Music', category: 'Liminal Horror', durationSecs: 6.0, looping: true, url: '/starter/music/track_liminal_tape_drone.wav', description: 'Wow-and-flutter detuned analog VHS tape drone' },
  { id: 'track_marble_classical_arp', bus: 'Music', category: 'Classical Gallery', durationSecs: 6.0, looping: true, url: '/starter/music/track_marble_classical_arp.wav', description: 'Elegant harpsichord-inspired classical museum arpeggio' },
  { id: 'track_industrial_foundry_beat', bus: 'Music', category: 'Industrial', durationSecs: 6.0, looping: true, url: '/starter/music/track_industrial_foundry_beat.wav', description: 'Heavy syncopated pneumatic anvil & bass groove' },
  { id: 'track_chase_tension_percussion', bus: 'Music', category: 'Adaptive Combat', durationSecs: 4.8, looping: true, url: '/starter/music/track_chase_tension_percussion.wav', description: 'High-adrenaline AI pursuit percussion (auto-crossfaded on threat > 0.48)' },
  { id: 'track_boss_anomaly_overdrive', bus: 'Music', category: 'Boss Encounter', durationSecs: 4.8, looping: true, url: '/starter/music/track_boss_anomaly_overdrive.wav', description: 'High-tempo boss anomaly synth drive' },
  { id: 'track_victory_horizon_theme', bus: 'Music', category: 'Triumph', durationSecs: 6.0, looping: true, url: '/starter/music/track_victory_horizon_theme.wav', description: 'Uplifting major-key campaign completion brass & shimmer' },
  // NPC Voices, Quest Fanfares, UI & Combat SFX
  { id: 'npc_greet_chime', bus: 'Ui', category: 'NPC', durationSecs: 0.42, looping: false, url: '/starter/audio/npc_greet_chime.wav', description: 'Warm friendly two-note NPC conversation greeting chime' },
  { id: 'npc_voice_synth_friendly', bus: 'Sfx', category: 'NPC Voice', durationSecs: 0.35, looping: false, url: '/starter/audio/npc_voice_synth_friendly.wav', description: 'Melodic synthesized speech cadence for friendly NPCs' },
  { id: 'npc_quest_accepted', bus: 'Ui', category: 'Quest', durationSecs: 0.78, looping: false, url: '/starter/audio/npc_quest_accepted.wav', description: 'Heroic rising fifth quest-accepted journal fanfare' },
  { id: 'npc_quest_complete', bus: 'Ui', category: 'Quest', durationSecs: 1.05, looping: false, url: '/starter/audio/npc_quest_complete.wav', description: 'Triumphant four-note harmonic quest completion chord' },
  { id: 'ui_click_confirm', bus: 'Ui', category: 'UI', durationSecs: 0.16, looping: false, url: '/starter/audio/ui_click_confirm.wav', description: 'Tactile glassmorphic UI button confirm click' },
  { id: 'hitmarker_ping', bus: 'Ui', category: 'Combat', durationSecs: 0.14, looping: false, url: '/starter/audio/hitmarker_ping.wav', description: 'High-precision projectile hitmarker confirmation ping' },
  { id: 'laser_turret_pulse', bus: 'Sfx', category: 'Combat', durationSecs: 0.36, looping: false, url: '/starter/audio/laser_turret_pulse.wav', description: 'High-energy plasma bolt discharge' },
  { id: 'explosion_thud', bus: 'Sfx', category: 'Combat', durationSecs: 1.10, looping: false, url: '/starter/audio/explosion_thud.wav', description: 'Sub-bass radial barrel detonation & shockwave tail' },
  { id: 'portal_transition', bus: 'Sfx', category: 'Portal', durationSecs: 0.85, looping: false, url: '/starter/audio/portal_transition.wav', description: 'Riemannian chart crossing spatial shimmer' },
  { id: 'mirror_chirality_flip', bus: 'Sfx', category: 'Portal', durationSecs: 0.95, looping: false, url: '/starter/audio/mirror_chirality_flip.wav', description: 'Orientation-reversing Möbius mirror phase sweep' },
  { id: 'door_hydraulic_open', bus: 'Sfx', category: 'Interact', durationSecs: 0.80, looping: false, url: '/starter/audio/door_hydraulic_open.wav', description: 'Heavy pneumatic security bulkhead release' },
  { id: 'sentinel_alert_horn', bus: 'Sfx', category: 'AI', durationSecs: 0.95, looping: false, url: '/starter/audio/sentinel_alert_horn.wav', description: 'Dissonant Stalker AI line-of-sight detection horn' },
  { id: 'footstep_metal', bus: 'Sfx', category: 'Footstep', durationSecs: 0.28, looping: false, url: '/starter/audio/footstep_metal.wav', description: 'Metallic grating & diamond-plate boot impact' },
  { id: 'terminal_chime', bus: 'Ui', category: 'UI', durationSecs: 0.65, looping: false, url: '/starter/audio/terminal_chime.wav', description: 'Crisp sci-fi terminal acknowledgement chime' },
  { id: 'keycard_pickup', bus: 'Ui', category: 'UI', durationSecs: 0.38, looping: false, url: '/starter/audio/keycard_pickup.wav', description: 'Security clearance card acquisition chirp' },
  { id: 'powerup_collect', bus: 'Ui', category: 'UI', durationSecs: 0.72, looping: false, url: '/starter/audio/powerup_collect.wav', description: 'Four-note ascending medkit & relic arpeggio' },
  { id: 'heal_chime', bus: 'Ui', category: 'Interact', durationSecs: 0.62, looping: false, url: '/starter/audio/heal_chime.wav', description: 'Restorative harmonic medical regeneration shimmer' },
  { id: 'ambient_cyber_city_rain', bus: 'Ambience', category: 'Environment', durationSecs: 2.00, looping: true, url: '/starter/audio/ambient_cyber_city_rain.wav', description: 'Atmospheric cyber-plaza rainfall and distant neon city hum' },
  { id: 'ambient_arctic_wind', bus: 'Ambience', category: 'Environment', durationSecs: 2.00, looping: true, url: '/starter/audio/ambient_arctic_wind.wav', description: 'High-altitude polar howling gale across frozen glacial ridges' },
];

export const WORKSPACE_CRATES: CrateInfo[] = [
  { name: 'manifold-core', layer: 'Core', role: 'Unified Euclidean & Non-Euclidean World, Portals, NPC/Quest Schemas, CPU Tracer & Rules', highlights: ['192B GpuCell', '64 Mats / 24 Props', 'Declarative [[npcs]]', 'Exact CPU/GPU parity'], unsafeCode: 'Forbid' },
  { name: 'manifold-physics', layer: 'Simulation', role: 'Portal-Aware 3D Physics Engine (Character, Rigid Bodies, Projectiles, Shockwaves & Triggers)', highlights: ['Gravity & Coyote Time', 'Möbius Chirality Flips', 'Swept Portal Projectiles', 'Radial Explosions'], unsafeCode: 'Forbid' },
  { name: 'manifold-procgen', layer: 'Core', role: 'Deterministic Euclidean & Non-Euclidean Procedural Level Set Pieces', highlights: ['Cone-5 Singularities', 'Möbius Loops', 'TARDIS Pocket Rooms', 'Hyperbolic {4,5} Halls'], unsafeCode: 'Forbid' },
  { name: 'manifold-light', layer: 'Simulation', role: 'Portal-Aware Radiosity, Area Light & Skylight Baker with Incremental Rebaking', highlights: ['1-Bounce Diffuse GI', 'Portal-Crossing Light', 'Real-Time Door Rebake'], unsafeCode: 'Forbid' },
  { name: 'manifold-assets', layer: 'Media & UI', role: 'glTF 2.0 / .glb Pipeline, SAH BVH, 64 PBR Materials, 100 Meshes & 447-File Baker', highlights: ['100 Built-in .glb Meshes', '192 256px PBR Maps', '12 Animated NPC Rigs', '12 NPC Templates'], unsafeCode: 'Forbid' },
  { name: 'manifold-upscale', layer: 'Rendering', role: 'Multi-Vendor Temporal Upscaling & Sharpening Abstraction', highlights: ['Native NVIDIA DLSS NGX', 'WGSL FSR/TSR + RCAS', 'Apple Metal TSR', 'Halton Subpixel Jitter'], unsafeCode: 'Isolated NGX FFI' },
  { name: 'manifold-render', layer: 'Rendering', role: 'Cross-Vendor Single-State-Machine WGSL Ray Tracer, 64-Slot PBR, Denoiser & Post', highlights: ['DX12 / Vulkan / Metal', '256 Portal Lights', 'À-Trous Denoiser', '10 G-Buffer Views'], unsafeCode: 'Forbid' },
  { name: 'manifold-audio', layer: 'Media & UI', role: 'Centralized Audio Center: 5-Bus Submix, 48 Built-In Clips & Portal Spatializer', highlights: ['12 Stereo Music Tracks', '36 SFX & NPC Voices', 'Sidechain Ducking', 'Adaptive AI Threat'], unsafeCode: 'Forbid' },
  { name: 'manifold-ui', layer: 'Media & UI', role: 'Pure-Rust Glassmorphic RGBA8 HUD, Branching NPC Dialogue, Radar, Codex & Mouse Sliders', highlights: ['Procedural NPC Portraits', 'Live Radar Minimap', 'Quest & NPC Codex', 'Draggable Bus Sliders'], unsafeCode: 'Forbid' },
  { name: 'manifold-input', layer: 'Media & UI', role: 'Remappable Semantic Controls (controls.toml) & Live Cross-Platform Gamepad Support', highlights: ['19 Remappable Actions', 'gilrs Xbox/DualSense/Deck', 'Radial Deadzones'], unsafeCode: 'Forbid' },
  { name: 'manifold-gameplay', layer: 'Simulation', role: 'Unreal-Style GameSession, Portal-Aware NPCs, Branching Quests, LevelManager & Rules', highlights: ['8-World Campaigns', 'Portal Companion AI', 'Quest Journal & Dialogue', 'F5/F9 Checkpoints'], unsafeCode: 'Forbid' },
  { name: 'manifold-app', layer: 'Apps', role: 'Native winit + wgpu Cross-Platform Window, Full Mouse UI & Headless Runner', highlights: ['Mouse Hover/Click/Drag', 'Tab Codex & 1-4 Choices', 'DX12 / Vulkan / Metal', '--headless-shot Mode'], unsafeCode: 'Forbid' },
  { name: 'manifold-cli', layer: 'Apps', role: 'Headless LLM Developer CLI: Validate, Render, GUI Capture, NPC Playtests & Scaffold', highlights: ['--ui-screen Captures', 'NPC & Quest Playtests', 'CPU/GPU Parity (agree)', '1080p GPU Benchmark'], unsafeCode: 'Forbid' },
  { name: 'euclidean-starter', layer: 'Apps', role: 'Playable 8-World Multi-Genre Campaign Template (LevelManager + NPCs + AudioCenter)', highlights: ['Clone & Run Instantly', 'Glassmorphic HUD & Codex', '6-NPC Citadel Hub'], unsafeCode: 'Forbid' },
  { name: 'non-euclidean-backrooms', layer: 'Apps', role: 'Playable Liminal Non-Euclidean Horror Showcase (VHS Profile + Möbius Portals)', highlights: ['RetroCamcorder Post', 'Stalker AI Pursuit', 'Hazmat Scout NPC'], unsafeCode: 'Forbid' },
];

export const HARDWARE_MATRIX = [
  {
    vendor: 'NVIDIA GeForce / RTX',
    architectures: 'Blackwell · Ada · Ampere · Turing',
    backends: 'DX12 · Vulkan',
    upscaler: 'Native DLSS Super Resolution & DLAA (NGX) + WGSL FSR/TSR fallback',
    status: 'Verified (RTX Spark N1X — 80.9 FPS @ 1080p High RT)',
    badge: 'DLSS + RT',
  },
  {
    vendor: 'AMD Radeon RX',
    architectures: 'RDNA 4 · RDNA 3 · RDNA 2',
    backends: 'Vulkan · DX12',
    upscaler: 'Cross-Vendor WGSL FSR/TSR Temporal Upscaling + FidelityFX RCAS',
    status: 'Universal WGSL Pipeline (Zero Proprietary SDK)',
    badge: 'FSR + RCAS',
  },
  {
    vendor: 'Apple Silicon',
    architectures: 'M4 · M3 · M2 · M1',
    backends: 'Metal',
    upscaler: 'Apple Metal TSR + RCAS within 32B/sample MRT Tile Limits',
    status: 'CI Verified (macos-14 aarch64)',
    badge: 'Metal',
  },
  {
    vendor: 'Intel Arc & Qualcomm',
    architectures: 'Battlemage · Alchemist · Adreno',
    backends: 'Vulkan · DX12',
    upscaler: 'Cross-Vendor WGSL TSR + RCAS (wgpu::Limits::default())',
    status: 'Single-State-Machine Sub-Second Shader Compile',
    badge: 'Universal',
  },
];
