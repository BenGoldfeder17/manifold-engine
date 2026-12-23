# Manifold Engine

**[Website](https://manifoldengine.dev)** · [Walk a browser sketch of its portal world](https://bengoldfeder.com/tools/manifold)

![A marble gallery with a checkered floor, two robots and a doorway, ray-traced by Manifold Engine](website/public/renders/classical_marble_museum.png)

**Manifold Engine** is a modular, clone-and-build, **ray-traced Rust 3D game engine** modeled on the capabilities and starter-content philosophy of Unreal Engine — without a bloated GUI editor — specifically engineered **for LLMs and developers to build Euclidean and Non-Euclidean 3D games**.

Every pixel is GPU ray-traced across a unified chart-and-portal world model supporting both **strict 3D Euclidean spaces** (open-sky courtyards, indoor facilities, global `(X, Y, Z)` meter coordinates) and **impossible Non-Euclidean manifolds** (5-fold cone singularities, orientation-reversing Möbius mirror loops, TARDIS pocket rooms bigger on the inside, Penrose endless ramps, and hyperbolic `{4, 5}` tilings), alongside **animated 3D `.glb` / glTF 2.0 meshes** traced via a stackless skip-pointer SAH BVH.

---

## Key Capabilities

| Subsystem | What Ships Out of the Box |
|---|---|
| **Geometry** | Unified **Euclidean** (`GeometryMode::Euclidean` + `EuclideanEmbedding`), **Non-Euclidean** (`GeometryMode::NonEuclidean`), and **Hybrid** spaces. |
| **3D Physics (`manifold-physics`)** | Portal-aware 3D physics: **per-material surface friction/bounciness/drag** (glacier ice sliding, elastic trampoline pads, water drag, mud/sand damping), **portal-aware 3D Force Fields** (`GravityZone` 0G/low-G, `WaterBuoyancy` Archimedes floating & swimming, `WindTunnel`, `VortexAttractor`, `JumpPad`), **portal-aware 3D Constraints & Joints** (`DistanceRope` with tension breaking, `SpringDamper`, `SliderRail`, `MotorSpinner`; validated when bound, and they break when their anchor becomes unreachable), **3D rigid-body crate stacking** with sleeping bodies woken by impacts, moving hitboxes, force fields or removal of their support, sub-stepped integration (`1..16` steps), angular tilt wobble, deterministic **fracture/shatter debris spawning**, parkour character movement (wall-jumping, mid-air double-jump, crouch power-sliding, coyote time, standing on stacked crates, opt-in **wall-running** with a camera lean), **void rooms and a kill plane** for sky-island levels, **solid actors and NPCs** the player cannot walk through, Möbius chirality flips, **swept portal-crossing projectiles** (against the world, bodies and the player), raycast hitboxes, radial shockwave explosions & trigger volumes. A gravity-grab carry controller exists in the physics API (`PhysicsWorld::grab_body`) but is not bound to an input yet. |
| **Ray Tracing & Dynamic Lighting** | Cross-vendor single-state-machine WGSL GPU ray tracer with both **stylised** (default) and opt-in **physical PBR (`ShadingModel::Physical`, `cd/m²` & `lux`)** shading models: primary rays, soft area-light shadows, directional sun shadows & procedural/physical sky dome with HDR environment maps and height-based volumetric fog, **portal-unfolded colored dynamic point/spot lights** in stylised units, candela or lumens, with point, sphere, rectangle or disc sources (shadowed with luminaire profiles and RIS over luminaires + local lights in physical mode, soft-edged from sized sources; unshadowed in stylised mode; one 4,096-entry per-cell table), a tunable flashlight (colour, cone, reach, 2,000 cd by default in physical mode; headlamp or handheld), emissive meshes fitted as physical area lights (with per-placement and per-material opt-outs), **4 portal-aware VFX particle archetypes** (`spark`, `fireball`, `smoke`, `portal_ring`) with per-particle tint, up to **1,024 billboard sprites per frame** (default particle budget 768; each ray searches only its cell's sprites), **sprite kinds and decals added from PNGs**, **placed decals** (bullet holes, blood, scorch marks: up to 32 per cell on floors, ceilings and walls, 4,096 in all), mirror and glossy GGX VNDF reflections across portals, **thin and solid refractive glass** (IOR, Fresnel, Beer-Lambert absorption, total internal reflection, glass shadow transmission, up to 6 stacked thin panes or flame cards seen through), translucent thin sheets (foliage, cloth, canvas) and softened subsurface diffuse (skin, wax, marble) in physical mode, 1-bounce diffuse GI (stylised) or **portal-aware multi-bounce irradiance probes + near-field ray GI** (physical), **custom image PBR texture overrides** (world-continuous UVs, `16×` anisotropic filtering with analytic ray differentials in physical mode) for the built-in material slots (from `assets/textures/custom/` or from game code) and for game material ids 128-254 (from game code), **per-edge wall materials and glowing portal frames**, **per-cell floor blends**, GPU histogram **auto-exposure (`EV100`)**, **AgX / AgX Punchy / Khronos PBR Neutral / ACES** tone mappers, Bradford chromatic white balance, physical dual-filter bloom, and a spatiotemporal **SVGF-style denoiser** (portal-aware reprojection, diffuse/specular history, variance-guided a-trous; single-pass edge-aware spatial filter in stylised mode). Reference: `manifold bench` measures 10.8 ms per frame (92 FPS) at 1920x1080 with High stylised ray tracing and TSR + RCAS on an NVIDIA RTX Spark N1X laptop GPU (Vulkan); measure your own machine with the same command. |
| **3D Meshes & Animations** | Standard **glTF 2.0 / `.glb`** importer & exporter (nodes, materials, embedded textures, every animation clip by name; the exporter's output re-imports to the same mesh), TRS node animations (linear, step and cubic-spline keys) and **linear-blend skinning with animated BVH refit** and posing on a persistent worker pool (unchanged poses are reused from frame to frame), **MikkTSpace tangent-space normal, ORM and emissive maps**, glTF texture transforms (`KHR_texture_transform`), glass extensions (`KHR_materials_transmission` / `ior` / `volume`), per-vertex colour baking, **smooth shading** from vertex normals, **sRGB base-colour textures** with tiling UVs, **alpha cutouts** (glTF `MASK`/`BLEND`) with coverage-preserving physical alpha mips and **conservative 2-bit opacity micromaps (`OMM`)**, mipmapped `256x256`, `1024x1024`, and `2048x2048` texture arrays (stock content stays within the 256-layer `256x256` baseline), glTF import at a target height, at real scale or by an explicit factor, optionally keeping the authored origin, **pitch and roll** for mesh instances, **first-person view models** drawn over walls without shadows, reflections or TSR smear, automatic portal-boundary duplication (a mesh of any size is drawn in every cell it overlaps), per-object and deforming-mesh motion vectors, placement ray masks & shadow proxies, and a persistent static-mesh geometry pool + stackless binned-SAH BVH traced on the GPU (up to 65,536 mesh instances per frame, tested past 2.6M unique triangles). |
| **Multi-Vendor RHI** | Pure crates.io `wgpu` + `winit` supporting **NVIDIA** (DX12 / Vulkan), **AMD** (Vulkan / DX12), **Apple Silicon M1/M2/M3/M4+** (Metal), and **Intel / Qualcomm** within standard `32B/sample` MRT limits. |
| **Upscaling** | **Cross-Vendor TSR** on every GPU, including Apple Silicon on Metal (jitter-aware temporal reconstruction, 5-tap Catmull-Rom history, YCoCg variance clipping, closest-depth velocity dilation) + **AMD FidelityFX RCAS** sharpening. **NVIDIA DLSS** Super Resolution & DLAA is an optional, experimental path (native NGX D3D12 via `--features dlss` + `DLSS_SDK`): it is not built or tested in CI and has a known frame-ordering defect, see *Known Limitations*. |
| **837-File Starter Content Pack** | `assets/` pack materialized via `manifold bake-assets`: **200 `.glb` 3D models** across 9 categories (including **24 articulated animated NPCs & creatures**, **16 vehicles & mechs**, **16 weapons & pickups**), **128 PBR `.toml` materials** with **384 seamless `256x256` Albedo/Normal/ORM `.png` texture maps**, **3 hi-res `.png` atlases** (31 wall decors, 27 floor decals, 18 billboard sprite kinds), **49 `.wav` spatial SFX/ambience/physics foley/NPC voice clips** (footsteps for concrete, carpet, metal, wood, gravel, grass and water), **16 multi-bar stereo `.wav` music tracks** (`assets/music/`), **`audio_center.toml`**, **20 `.toml` sky & atmosphere presets**, **20 reusable declarative NPC templates** (`assets/npcs/*.toml`), **10 playable `.toml` multi-genre level blueprints** (with `[[force_fields]]`, `[[constraints]]`, `[[npcs]]`, branching dialogue trees, quests, `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **`level_playlist.toml`**, **`config/controls.toml`**, **`playtests/smoke_test.toml`, `npc_quest_playtest.toml` & `physics_proving_playtest.toml`**, and master `assets.toml` manifest. |
| **Portal-Aware NPCs & Quests (`manifold-gameplay::npc`)** | Declarative `[[npcs]]` with roles (`QuestGiver`, `Merchant`, `Guard`, `Companion`, `Scholar`, `Villager`, `Patrol`, `Hostile`), dispositions (`Friendly`, `Neutral`, `Cautious`, `Hostile`), autonomous portal-aware behaviours (`FollowPlayer` across Möbius flips, `Patrol`, `Wander`, `GuardPost` returning to its post, `Flee`, `ChaseHostile` with real line of sight and path-finding around walls and low props, `Ranged` attackers that hold their distance and fire portal-aware bolts), hovering/flying NPCs, per-NPC combat tuning (`[npcs.tuning]`), branching `[1..4]` dialogue trees with item-gated choices, live Quest Journal, and floating world-space quest/talk overhead indicators. |
| **Navigation & Body Queries for Game-Run Agents (`manifold_core::nav`, `manifold_physics::query`)** | Deterministic path queries for agents a game simulates itself: `cell_path` cell routes and `find_path` sub-cell grid A* round walls, props and physics bodies, through doors and turned, mirrored and lifted portals (`GameSession::find_path`, `PhysicsWorld::nav_blocker`), walked with a `PathFollower`. Portal-aware overlap queries over rigid bodies (`overlap_circle`, `overlap_box`, `any_overlap_circle`, `push_out_circle`, indexed `cast_ray_with`) with a per-cell `BodyIndex`; thousands of static colliders cost nothing in the body solver. |
| **Audio Center (`manifold-audio`)** | Centralized 5-bus submix (`Master`, `Music`, `Ambience`, `Sfx`, `Ui`), equal-power soundtrack & ambience crossfading, automatic sidechain music ducking, adaptive AI-chase tension music, and 3D portal-spatialized `.wav`/`.ogg` playback of **65 built-in clips** (49 SFX/foley + 16 music tracks) plus any file dropped under `assets/audio/` or `assets/music/`. **Game-specific scores and sound design**: music states with beat/bar-quantized transitions and bridges, vertical stems driven by parameters, stingers and leitmotif bindings to zones, NPCs and game events, a sound palette that re-skins every engine sound with variation, and diegetic emitters heard through portals, all declared in TOML (`score.toml`, `palette.toml`), checked by `manifold audio validate`, with deterministic offline renders of scripted timelines (`manifold audio timeline`); see [`docs/AUDIO.md`](docs/AUDIO.md). |
| **Level Manager (`manifold-gameplay`)** | Centralized `LevelManager` & `ManagedGame` handling **10-world** `level_playlist.toml` campaigns (levels can also be worlds built in Rust: `LevelDescriptor::from_world` / `generated`), inventory and completed quests carried into every level, `F5`/`F9` checkpoints that restore the full level state (doors, items, quests, actors, NPCs, fired rules), automatic respawn after a 2.5 s Game Over screen, `F6`/`F7` level switching, `F8` live `.toml` blueprint hot-reloading, and automatic Audio Center soundtrack transitions. |
| **Glassmorphic GUI, HUD & Input (`manifold-ui`, `manifold-input`)** | Pure-Rust alpha-composited glassmorphic GUI with mixed-case typography, drop shadows, mouse hover/click & draggable Audio Center sliders, top cardinal compass strip, live portal-aware radar minimap, dynamic reticle + hitmarker, contextual `[E]` interaction pills, procedural NPC avatar portraits in branching dialogue modals, **Quest Journal & NPC Codex (`Tab`)**, **10-world Level Manager** browser, Controls & Asset Inspector, remappable `controls.toml`, and `gilrs` gamepad support (bindings from `controls.toml`, held and pressed states, analog triggers with a configurable threshold, and one input frame per connected pad). |
| **Gameplay & Rules Engine** | Unreal-inspired `GameSession`, 3D `CharacterController`, `Actor` (`StaticProp`, `AnimatedProp`, `StalkerAi`, automated `DefenseTurret`), lockable doors that open from either side with incremental light rebaking, **data-driven weapons** (`WeaponDef`: semi-auto, full-auto and burst fire, magazines, reserves and reloads, pellets and spread, recoil, explosive projectiles; presets and strict TOML), explosive chain reactions with owners and per-hit `NpcDamaged` events, declarative `[[rules]]` event graphs, **runtime portals**, two-way and one-way (`open_portal` / `open_one_way_portal` / `close_portal`, a portal gun in a few lines), runtime NPC and actor spawning, world edits and whole-world swaps (`replace_world`), stalkers that patrol, chase what they see and investigate what they hear (tunable per actor), game hooks (`before_step`, `before_step_players`, `on_tick`, `on_level_loaded`), **local co-op for up to four players with split-screen** (`--players N`, `--split vertical`; one renderer and HUD per view, per-pad input, threats that go for the nearest standing player, Game Over when everyone is down), custom HUD elements (shared or per player) and switches for every built-in HUD panel, game cameras (`set_camera_override`) and a portal-aware follow-camera helper (`manifold_core::follow`), positional sound from game code (pitched, heard as far as it is audible), sounds made in code, and `PostProfile` (`CleanModern`, `CinematicFilmic`, `RetroCamcorder`, `HighContrastSciFi`). A built-in **third-person view** per local player (`GameSession::set_view_mode`, `V` / right-stick click to switch): a portal-aware over-the-shoulder camera, pulled in by walls and through doorways, with the player's own body drawn whole and the crosshair aiming where it points. A game can give each player a **mesh avatar** (`GameSession::set_player_avatar`) whose animation clip follows walking, running, crouching, jumping and being down. |
| **Universal Asset Forge (`manifold asset` / `manifold make`)** | Create new assets in **1 command** or via editable `.toml` recipes in `assets/recipes/`: declarative **3D `.glb` models** (`box`/`cylinder`/`cone`/`frustum`/`sphere`/`torus`/`crystal`/`pyramid`/`capsule` parts, `wire` tubes and pixel-wide `line`s along polylines, each with colour, roughness, metallic, emissive, a rotation about its pivot and optional **textures** (not on lines), animated nodes, 8 starter templates; exported as real glTF with materials, embedded textures and animation clips), **PBR materials** (seamless tileable patterns, or a **single-image PNG/JPG -> Albedo + Sobel Normal + ORM** converter; drawn in the world when they override a built-in slot), **procedural `.wav` SFX & stereo music tracks**, **auto-rigged NPCs**, **sky presets**, **pre-validated playable levels** registered in the Level Manager playlist, and **headless Ultra RT studio preview renders** (`manifold asset preview`). Unknown names are errors that list the valid ones, and built-in assets are never replaced without `--force`. |
| **Headless LLM Tooling** | `manifold` CLI (`info`, `asset`/`make`, `bake-assets`, `audio`, `levels`, `validate`, `shot`, `playtest`, `map`, `agree`, `bench`, `look-hashes`, `realism-demo`, `realism-reference`, `new`; `--help` after any of them) giving LLMs deterministic eyes, 1-command asset authoring, strict scripted playtests (`playtest --schema` documents the script format; unknown keys are errors), audio/level inspectors, topological linters, G-buffer debug views, deterministic CPU path-traced reference comparisons, and mesh-aware CPU-vs-GPU pixel parity checks without opening a window. Failures exit non-zero, so they can gate CI. |

---

## Bundled Starter Content Catalog (`assets/` — 837 Files)

- **200 3D `.glb` Models (`assets/meshes/*.glb`)**:
  - *Articulated Animated NPCs & Creatures (24)*: `npc_scientist`, `npc_guard`, `npc_merchant`, `npc_engineer`, `npc_medic`, `npc_archivist`, `npc_knight`, `npc_android_guide`, `npc_hazmat_scout`, `npc_wanderer`, `npc_cyber_hacker`, `npc_companion_drone`, `npc_pilot`, `npc_blacksmith`, `npc_alchemist`, `npc_chef`, `npc_officer`, `npc_monk`, `npc_diver`, `npc_astronaut`, `npc_rogue`, `npc_bartender`, `creature_golem`, `creature_hound`
  - *Vehicles, Craft & Mechs (16)*: `mech_walker`, `cargo_truck`, `cyber_car`, `shuttle_craft`, `mine_cart`, `sail_boat`, `forklift_heavy`, `tram_car`, `rover_buggy`, `jet_ski`, `speeder_pod`, `submersible`, `helicopter_rotor`, `train_locomotive`, `cargo_drone_xl`, `monorail_pod`
  - *Weapons, Gear & Pickups (16)*: `plasma_rifle`, `energy_sword`, `medieval_shield`, `battle_axe`, `longbow_stand`, `rocket_launcher`, `grapple_hook`, `ammo_crate`, `armor_vest`, `shield_cell`, `relic_chalice`, `golden_crown`, `compass_artifact`, `health_vial`, `key_skeleton`, `emp_grenade`
  - *Sci-Fi & Robotics (18)*: `survey_drone`, `defense_turret`, `energy_reactor`, `cryo_pod`, `holo_terminal`, `power_battery`, `medkit_case`, `keycard_badge`, `plasma_conduit`, `teleporter_pad`, `server_tower`, `radar_dish`, `airlock_console`, `vending_machine`, `neon_billboard`, `hover_bike`, `data_core`, `stasis_tube`
  - *Architectural & Urban (31)*: 15 core classical/civic props + 16 expanded urban & monumental models (`roman_aqueduct_arch`, `pagoda_lantern`, `victorian_lamp`, `fire_hydrant`, `mailbox_post`, `bus_shelter`, `traffic_light`, `phone_booth`, `subway_turnstile`, `ticket_kiosk`, `marble_fountain_grand`, `bell_tower`, `windmill_blade`, `drawbridge_gate`, `obelisk_tall`, `triumphal_arch`)
  - *Industrial, Mining & Energy (27)*: 15 warehouse/cargo props + 12 heavy energy & machinery rigs (`wind_turbine`, `solar_array`, `oil_pumpjack`, `mining_drill`, `furnace_smelter`, `transformer_coil`, `cooling_tower`, `cable_spool`, `scaffolding_frame`, `pallet_stack`, `pressure_boiler`, `steam_turbine`)
  - *Office, Tavern, Lab & Medical Interiors (30)*: 14 office/liminal props + 16 tavern, medical & kitchen fixtures (`bar_counter`, `bar_stool`, `dining_table`, `chandelier_crystal`, `fireplace_hearth`, `jukebox_retro`, `pool_table`, `lab_centrifuge`, `microscope_bench`, `surgical_lamp`, `mri_scanner`, `kitchen_stove`, `fridge_unit`, `wardrobe_closet`, `grandfather_clock`, `globe_stand`)
  - *Fantasy, Dungeon & Adventure (14)*: `obelisk_core`, `treasure_chest`, `wall_torch`, `crystal_cluster`, `ancient_altar`, `sword_in_stone`, `iron_chandelier`, `cauldron_brew`, `bookshelf_arcane`, `weapon_rack`, `throne_chair`, `gargoyle_perch`, `portal_mirror`, `anvil_forge`
  - *Nature, Biomes & Pawns (24)*: 12 core trees/pawns + 12 biome & marine flora (`redwood_tree`, `birch_tree`, `willow_tree`, `cactus_saguaro`, `coral_reef`, `giant_fern`, `bamboo_grove`, `ice_spire`, `lava_vent`, `stalagmite_cluster`, `flower_bed`, `bonsai_tree`)
- **128 PBR Materials (`assets/materials/*.toml`) & 384 Seamless `256x256` PBR Maps (`_albedo.png`, `_normal.png`, `_orm.png`)**:
  - Includes all 64 core + expanded surfaces (`concrete`..`obsidian_glass`) plus **64 Mega-Pack PBR materials (`64..127`)**: architectural & urban (`limestone_ashlar`, `red_slate`, `herringbone_brick`, `stucco_terracotta`, `concrete_ribbed`, `concrete_wet`, `asphalt_cracked`, `sidewalk_paver`, `ceramic_emerald`, `ceramic_cobalt`, `porcelain_ivory`, `plaster_venetian`), gemstones & carved masonry (`jade_polished`, `malachite_vein`, `lapis_lazuli`, `amethyst_geode`, `onyx_banded`, `alabaster_glow`, `basalt_rough`, `limestone_carved`, `egyptian_sandstone`, `temple_mosaic`), woods & interiors (`cherry_wood`, `birch_plywood`, `ebony_lacquer`, `cork_panel`, `wicker_weave`, `linen_cream`, `silk_royal_blue`, `denim_indigo`, `tartan_plaid`, `carpet_plush_red`, `carpet_cyber_grid`, `rubber_mat`), metals & tech (`galvanized_steel`, `copper_brushed`, `bronze_aged`, `titanium_hex`, `carbon_kevlar`, `steel_riveted`, `hazard_bio_green`, `solar_cell_blue`, `vent_louver`, `pipe_insulated`, `gold_filigree`, `chrome_mirror_hex`), sci-fi & physics pads (`neon_emerald`, `neon_amber`, `neon_violet`, `plasma_conduit`, `quantum_lattice`, `void_starfield`, `forcefield_amber`, `holo_scanline`, `reactor_core_wall`, `trampoline_pad`), and biomes/liquids (`deep_water`, `frozen_pond`, `mud_wet`, `autumn_leaves`, `pine_needles`, `coral_pink`, `volcanic_ash`, `moss_velvet`, plus `"sky"`).
- **3 Engine Atlases (`assets/textures/*.png`) & 31 Inline Cell Props**:
  - `decor_atlas.png` (`512x1024`, **31 wall signs/fixtures**), `decal_atlas.png` (`512x896`, **27 floor decals** including jump chevrons, helipads, petal scatter, ice patches & water drains), `sprite_atlas.png` (**18 sprite archetypes** including NPC quest stars, talk badges, gravity rings, water splashes, grapple hooks & debris bursts). Games can add their own sprite kinds and decals by dropping PNGs into `assets/sprites/` and `assets/decals/`; placed decals (bullet holes, blood, scorch marks) go on floors, ceilings and walls, several per cell.
- **49 Spatial `.wav` SFX, Ambience, Physics Foley & NPC Voice Clips (`assets/audio/*.wav`) + 16 Stereo `.wav` Music Tracks (`assets/music/*.wav`) + `audio_center.toml`**:
  - *Music Tracks (16)*: includes `track_proving_grounds_pulse`, `track_zen_bamboo_flute`, `track_deep_ocean_abyss`, and `track_desert_oasis_oud` alongside the 12 existing multi-genre tracks.
  - *SFX & Physics Foley (49)*: 12 new kinetic physics foley clips (`jump_pad_boing`, `water_splash_big`, `water_swim_stroke`, `ice_slide_scrape`, `rope_snap_twang`, `crate_wood_smash`, `glass_shatter_burst`, `gravity_field_hum`, `wall_jump_kick`, `grapple_fire_zip`, `wind_tunnel_rush`, `ambient_zen_waterfall`) + 37 existing SFX, ambience, NPC voices & UI ticks. Footsteps are chosen by floor material: grass and lawn floors (`grass_turf`) play the soft `footstep_grass` (clip id 116), dirt and gravel play `footstep_gravel`. An assets folder baked before `footstep_grass` existed falls back to `footstep_gravel` on grass; to get the soft step there, copy `assets/audio/footstep_grass.wav` into that folder's `audio/` folder (it is picked up by file name), or re-run `manifold bake-assets --dir <folder>`, which rewrites every starter file in the folder, stock levels and built-in catalog entries included. The grass room of `classical_marble_museum` is the place to hear it.
- **20 Sky & Atmosphere Environment Presets (`assets/environments/*.toml`)** & **20 Reusable NPC Templates (`assets/npcs/*.toml`)**.
- **10 Multi-Genre Playable Level Blueprints (`assets/levels/*.toml`) + `level_playlist.toml`**:
  - `euclidean_facility.toml`, `scifi_reactor_station.toml`, `medieval_arcane_sanctum.toml`, `classical_marble_museum.toml`, `industrial_warehouse_yard.toml`, `non_euclidean_backrooms.toml`, `nexus_citadel_hub.toml`, `arctic_anomaly_observatory.toml`, **`physics_proving_grounds.toml`** (live Jump Pad, 0.25G Low-G Dome + Wind Updraft, Archimedes Buoyancy Pool, Frozen Pond Ice Möbius Loop, 3D stackable crates, tethered pendulum orb, spring-suspended crate, motor spinner, Mech Walker, Shuttle Craft & 3 NPCs), and **`zen_garden_sanctuary.toml`** (Sakura Zen Courtyard with grand Carrara marble fountain, Jade Tea Pavilion, buoyant Koi Pond Cloister & folded garden arch).

---

## Quick Start (Clone & Build)

```bash
# 1. Materialize the 837-file Unreal-style Starter Content Pack into ./assets
cargo run -p manifold-cli -- bake-assets

# 2. Discover GPUs, backends (DX12 / Vulkan / Metal), and upscaler capabilities
cargo run -p manifold-cli -- info

# 3. Play Starter Template 1: 10-World Multi-Genre Campaign (Advanced Physics, NPCs, Quests & Enhanced GUI)
cargo run -p euclidean-starter

# 4. Play Starter Template 2: Non-Euclidean Liminal Backrooms
cargo run -p non-euclidean-backrooms

# 5. Create ANY brand-new asset in 1 command (3D mesh, PBR material, SFX, music, NPC, sky, level) or import external files
cargo run -p manifold-cli -- make mesh plasma_lantern --template crystal --color "#38ccf8" --accent gold
cargo run -p manifold-cli -- make material aether_hex --pattern hex --color "#101b2e" --color2 gold --emissive cyan --override concrete
cargo run -p manifold-cli -- make npc dr_nova --role quest_giver --color "#1e3a5f" --accent cyan
cargo run -p manifold-cli -- make sfx gravity_ping --preset portal
cargo run -p manifold-cli -- make music neon_lab --mood synthwave --bpm 122
cargo run -p manifold-cli -- make level neon_arena --mode hybrid --theme physics
cargo run -p manifold-cli -- asset import my_texture.jpg --as rust_wall --override brick   # auto-generates Sobel Normal + ORM!
cargo run -p manifold-cli -- asset preview plasma_lantern --out out/preview_lantern.png  # instant GPU ray-traced studio photo!

# 6. Scaffold a new game in games/<slug> (a workspace of its own), check it renders, then play it
cargo run -p manifold-cli -- new my-dream-game --mode euclidean
cd games/my-dream-game
cargo run -- --headless-shot out/my-dream-game.png
# The same shot with every player started in the built-in third-person view
cargo run -- --headless-shot out/my-dream-game-third.png --third-person
cargo run
```

### Controls (In-Window — Gameplay Actions Remappable via `assets/config/controls.toml`, with Mouse UI & Gamepad Support)
- **Move / Strafe**: `W A S D` / Arrow Keys / Left Analog Stick
- **Look**: Raw Mouse (click window to capture cursor) / Right Analog Stick
- **Jump / Sprint / Crouch**: `Space` (`A`) Jump / Double-Jump / Wall-Jump / Swim Up | `Shift` (`L3`) Sprint | either `Ctrl` or `C` (`B`) Crouch / Power-Slide
- **Combat & Physics**: Left Click (`RT`) Fire the equipped weapon (the plasma bolt by default) | `R` (`RB`) Reload | Right Click or `G` (`LT`) Throw Physics Orb / Push & Shatter Props
- **NPC Dialogue & Interaction**: `E` (`X`) Talk to NPC / Interact / Pickup | `1`–`4`, Mouse Click or Gamepad D-pad + `A` to pick Dialogue Choices | `F` Flashlight | `V` (`R3`) Third-person / first-person view | `Q` Drop Marker | `M` Mute Music
- **Glassmorphic Menus & Codex**: `Tab` Quest Journal & NPC Codex | `Esc` (`Start`) Pause Menu, 10-World Level Manager, Draggable Audio Center & RT Settings Sliders, Controls & Engine Asset Inspector (full mouse hover/click/drag + keyboard/gamepad navigation)
- **Local Co-op**: start a game binary with `--players 2` (up to 4; `--split vertical` for side by side): the first player uses the keyboard, mouse and the first gamepad, the second player the second gamepad, and so on; menus and the pause screen are full-window and pause everyone
- **Third-person view**: `V` (right-stick click) switches each player between first and third person (each pad switches its own player); start a game binary with `--third-person` (or `--first-person`) to start every player in that view. A game can lock the view (`PlayerView::locked`).
- **Level Manager Hotkeys**: `F5` Save Checkpoint (only while playing) | `F9` Restore Checkpoint | `F6` / `PageDown` Next Level | `F7` / `PageUp` Previous Level | `F8` Hot-Reload Current `.toml` Blueprint
- **Live Render Toggles**: `F1` Cycle G-Buffer/GI Debug Views | `F2` Cycle Ray-Tracing Quality (`Off`/`Low`/`Medium`/`High`/`Ultra`) | `F3` Cycle Upscaler (`Auto`/`TSR+RCAS`/`Bilinear`) | `F4` Cycle Quality Preset | `F11` Fullscreen (start in fullscreen with `--fullscreen`)
- **Remapping**: every gameplay action above can be bound in `controls.toml` to keys, mouse buttons (`MouseLeft`, `MouseRight`, `MouseMiddle`, `MouseBack`, `MouseForward`) and gamepad buttons; a partial file is merged over the defaults and mistakes are reported on start. A file that binds `V` or the right-stick click to another action but does not list `toggle_view` keeps that binding; `toggle_view` gives the name up, with a warning. Seventeen extra actions for your own game are unbound by default: `ability_1`..`ability_16` (press edges, e.g. weapon slots and grenades) and a held `aim`; games also get the raw mouse wheel (`PlayerInput::scroll`). Analog triggers count as held past `gamepad_trigger_threshold` (default 0.5). `Tab`, `F1`–`F4`, `F11` and the menu navigation keys are fixed. Losing window focus pauses the game, and the window then redraws only 4 times a second, without running a game that is still playing (when a dialogue kept the pause menu from opening); a minimized window draws nothing until it is restored.
- **Command-line flags**: a game binary warns on stderr about any `--` flag it does not know (with a "did you mean" hint for typos such as `--fulscreen`) instead of ignoring it silently; games with flags of their own declare them with `AppOptions::from_env_args_with(&[...])`.
- **Resolution and frame rate**: game binaries take `--size WxH` (the window size in logical pixels, so 1280x720 at 150 % display scaling opens a 1920x1080-pixel window; headless shots are exactly that many pixels), `--preset native|quality|balanced|performance|ultra` (the share of the output that is ray traced before upscaling; default `quality`, 66.7 %), `--max-render-height N` (never trace more than N rows, whatever the window size; 0 = no cap) and `--target-fps N` (dynamic resolution: every 1.5 s of play the traced height drops 15 % when the frame rate is more than 10 % under N, and rises 10 % once it has stayed within 5 % of N for 4 s, between 360 rows and the preset's height or `--max-render-height`; a height that proved too slow is not tried again for 15 s, longer each time it fails again, so the height settles instead of hunting, and `AppOptions::dynamic_resolution` holds all of these numbers; the window presents with vsync, so N above the monitor's refresh rate aims at the refresh rate instead (`--target-fps 144` on a 60 Hz display aims at 60); it waits while a menu is open, the game is paused or the window has no focus). A game can do the same itself every frame with `ManifoldGame::adjust_render_config` (see AGENTS.md).
  - Headless shots report a fixed 60 fps and ignore `--target-fps` unless `--headless-timing measured` or `--headless-timing <ms>` (a simulated frame time, reproducible) is given. Dynamic resolution then decides every 1.5 s of simulated time by default (90 frames; `AppOptions::dynamic_resolution`), so it shows in a `run_scripted_shot` or a `--shot-frames` run of more frames, not in the default four frames of `--headless-shot`. `--headless-shot` also prints the median GPU time of every render pass and the CPU split of a frame.
- **A game's own assets**: inside `games/<slug>`, `cargo run -- --assets assets --assets ../../assets` searches the game's folder first and the engine's second. The game's sounds and controls replace the engine's, and the engine's other sounds are still there. Meshes, textures and levels are still read from one folder.

---

## Headless Workflow for LLMs (`manifold` CLI)

LLMs building on Manifold Engine never need a GUI editor: every level, shader, material, and 3D `.glb` actor can be validated and inspected headlessly:

```bash
# Inspect the Audio Center (65 clips: 49 SFX/foley/ambience + 16 music tracks) or render an offline stereo WAV preview
cargo run -p manifold-cli -- audio list
cargo run -p manifold-cli -- audio preview track_proving_grounds_pulse --secs 3.0 --out out/proving_music.wav

# Check a game's score.toml, palette.toml and audio rule actions; render a scripted music timeline offline
cargo run -p manifold-cli -- audio validate
cargo run -p manifold-cli -- audio timeline out/hunt.toml --out out/hunt.wav

# Sounds a game registers from code: export them with the game binary (`cargo run -- --export-audio out/game_audio`
# in the game's folder), then give every audio command the game's assets, the engine's and the export
cargo run -p manifold-cli -- audio list --dir games/<slug>/assets --dir assets --dir games/<slug>/out/game_audio

# Inspect the Level Manager campaign playlist and validate all 10 registered levels in one sweep
cargo run -p manifold-cli -- levels list
cargo run -p manifold-cli -- levels validate

# Validate a single level blueprint (JSON report with errors and reachability warnings; --strict fails on warnings too)
cargo run -p manifold-cli -- validate --blueprint assets/levels/physics_proving_grounds.toml

# Render headless GPU ray-traced screenshots including live glassmorphic GUI & NPC dialogue overlays
cargo run -p manifold-cli -- shot --blueprint assets/levels/physics_proving_grounds.toml --quality ultra --no-hud --out out/proving_grounds.png
cargo run -p manifold-cli -- shot --blueprint assets/levels/zen_garden_sanctuary.toml --quality ultra --no-hud --out out/zen_garden.png
cargo run -p manifold-cli -- shot --blueprint assets/levels/nexus_citadel_hub.toml --talk-npc npc_dr_vance --ui-screen dialogue --quality ultra --out out/citadel_dialogue.png

# The same kind of shot from player 0's built-in third-person camera
cargo run -p manifold-cli -- shot --blueprint assets/levels/euclidean_facility.toml --showcase 0 --third-person --out out/third_person.png

# Print the playtest script format (every key; unknown keys are errors)
cargo run -p manifold-cli -- playtest --schema

# Run deterministic scripted playtests (advanced physics force fields/constraints, keycards, NPC quests & portal companions)
cargo run -p manifold-cli -- playtest --script assets/playtests/smoke_test.toml
cargo run -p manifold-cli -- playtest --script assets/playtests/npc_quest_playtest.toml
cargo run -p manifold-cli -- playtest --script assets/playtests/physics_proving_playtest.toml

# Run pixel-by-pixel CPU vs GPU ray-tracer agreement test (including meshes & physical mode), realism reference, & 1080p benchmark
cargo run -p manifold-cli -- agree --blueprint assets/levels/physics_proving_grounds.toml
cargo run -p manifold-cli -- agree --fixture all --meshes --shading physical
# A world built in Rust and saved with World::to_ron_string works wherever --blueprint does
cargo run -p manifold-cli -- agree --world out/my_world.ron
# Write the generated realism kit (meshes, PBR surface sets, kit.toml; conventions in AGENTS.md section 3)
cargo run -p manifold-cli -- make realism-kit --quick --out out/realism-kit
# Realism demo: 16 checks, some known to fail (docs/ARCHITECTURE.md, "Realism demo checks"); --strict exits with an error on any other failure, or a known one that got worse
cargo run -p manifold-cli -- realism-demo --reduced --out out/realism-demo
cargo run -p manifold-cli -- bench --size 1920x1080 --frames 30
```

---

## Workspace Layout

```text
manifold-engine/
├── AGENTS.md                         # Instructions & verification playbook for LLM coding agents
├── CLAUDE.md                         # Entry pointer to AGENTS.md
├── docs/ARCHITECTURE.md              # Deep technical contracts, math, shaders & upscaler notes
├── docs/UPGRADING.md                 # Upgrade notes: compile breaks, changed defaults and looks, known limits
├── docs/AUDIO.md                     # Game author's guide to scores, sound palettes & emitters
├── assets/                           # 837-file Starter Content Pack (.glb, .toml, .png, .wav)
│   ├── meshes/                       # 200 multi-genre 3D glTF 2.0 .glb models (24 articulated NPCs/creatures)
│   ├── materials/                    # 128 PBR material .toml definitions
│   ├── textures/                     # 384 PBR maps (_albedo, _normal, _orm) + 3 engine atlases + custom/ overrides
│   ├── audio/                        # 49 spatial 16-bit PCM .wav SFX, physics foley, ambience & NPC voices + audio_center.toml
│   ├── music/                        # 16 multi-bar stereo .wav music tracks
│   ├── environments/                 # 20 sky, sun, fog & post-process .toml presets
│   ├── npcs/                         # 20 reusable declarative NPC blueprint templates
│   ├── levels/                       # 10 multi-genre playable .toml level blueprints + level_playlist.toml
│   ├── config/                       # Remappable keyboard/mouse/gamepad controls.toml
│   └── playtests/                    # Deterministic scripted LLM smoke, NPC quest & advanced physics playtests
├── crates/
│   ├── manifold-core/                # Euclidean & Non-Euclidean World, Portals, Force Fields, Constraints, CPU Tracer & Rules
│   ├── manifold-physics/             # Portal-aware 3D physics: 128-mat surfaces, force fields, constraints, stacking, wall-jump & shatter
│   ├── manifold-procgen/             # Modular Euclidean & Non-Euclidean procedural set pieces
│   ├── manifold-light/               # Portal-aware area light & skylight baker + incremental rebake
│   ├── manifold-assets/              # glTF/GLB loader & exporter, SAH BVH, 128 PBR materials, 200 meshes & 837-file baker
│   ├── manifold-upscale/             # Cross-vendor TSR + RCAS upscaler; optional experimental NVIDIA DLSS (NGX)
│   ├── manifold-render/              # Multi-vendor GPU ray tracer, 128-slot PBR, dynamic lights, VFX, denoiser & post
│   ├── manifold-audio/               # Audio Center 5-bus submix, 65 clips, music decks & 3D portal-spatialized SFX
│   ├── manifold-ui/                  # Pure-Rust RGBA8 HUD, Pause Menu, Level Select, Settings & Dialogue UI
│   ├── manifold-input/               # Remappable semantic InputMap (controls.toml) & live gilrs gamepad poller
│   ├── manifold-gameplay/            # Physics-wired GameSession, LevelManager, Rules, AI, Doors & VFX
│   ├── manifold-app/                 # Cross-platform winit + wgpu window & headless runner
│   └── manifold-cli/                 # `manifold` headless LLM verification, playtest & scaffolding CLI
├── games/                            # Your games: `manifold new <slug>` scaffolds a standalone workspace here
├── templates/
│   ├── euclidean-starter/            # Playable 3D Euclidean Research Facility starter game
│   └── non-euclidean-backrooms/      # Playable Non-Euclidean Backrooms horror/exploration starter game
└── website/                          # manifoldengine.dev site (Vite + React, built by CI)
```

---

## Enabling Native NVIDIA DLSS (Optional, Experimental)

Out of the box, `cargo build` requires **zero proprietary SDKs** and automatically uses the cross-vendor WGSL **FSR/TSR + FidelityFX RCAS** temporal upscaler across AMD, NVIDIA, Apple Silicon, and Intel.

To enable native hardware **NVIDIA DLSS Super Resolution & DLAA** on Windows (`x86_64` or `aarch64` D3D12):
1. Download the public [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) into `third_party/dlss-sdk` (or point `DLSS_SDK` to its root directory, and set `DLSS_DLL_DIR` to `lib/Windows_<arch>/rel` or place `nvngx_dlss.dll` beside the binary). The static library is looked up in `lib/Windows_<arch>/x64` (or `arm64`) and directly in `lib/Windows_<arch>`.
2. Build or run with `--features dlss`:
   ```bash
   cargo run -p euclidean-starter --features dlss
   ```

This path is experimental: it is compiled only when the SDK is present, CI does not build or run it, and it has a known defect (NGX is evaluated before the frame's render passes are submitted, so it upscales the previous frame's inputs). The default TSR + RCAS upscaler is the supported path on every GPU.

---

## Known Limitations

- **Portals** sit on vertical cell edges at floor level, with the fixed opening sizes of `EdgeKind` on the 2 m grid. Floor and ceiling portals (and momentum flings through them) are not possible.
- **Blueprints** cannot express sloped floors or ramps (use `WorldBuilder`: `Plane::sloped` or `set_floor_heights`), floor blends (`paint_floor_band`, `Cell::floor_blend`) or open-sky world edges (`open_boundary`), and levels above 65,536 cells are not supported by the renderer.
- **Lighting**: in stylised mode, dynamic lights and the flashlight cast no shadows (in a third-person view, or with `FlashlightMode::Handheld`, the flashlight is a dynamic spot light, which physical mode shadows; the camera headlamp is never shadowed), and reflection and GI bounces use a reduced shading model (two baked lights per hit, no dynamic lights, and mesh textures, floor and placed decals and wall decor are not seen in them). Physical mode (`ShadingModel::Physical`) adds shadowed dynamic lights with RIS, multi-bounce irradiance probes, GGX VNDF reflections, glass transmission and SVGF denoising; `--quality medium` traces its reflections without the near-field GI rays, at `low` smooth surfaces and glass under open sky reflect the sky map (no ray, so not what stands in front of the sky), a physical frame starts from automatic exposure and the photographic look unless the game set its own, and `RenderConfig::physical` holds the per-feature switches and the probe and denoiser budgets (see AGENTS.md); stylised reflections blur with roughness, and the default stylised sun (`SkySettings::default()`, 2.0) is softer than the old 2.6; dense outdoor foliage scenes are expensive (around 105 ms GPU traced at 1280x720 on an RTX Spark N1X laptop GPU in the full realism demo, measured before crowded cells got a per-cell instance BVH and alpha-card meshes a direction-ordered BVH; not re-measured since), and interior doorway probe seams and ground anti-tiling remain active optimisation items (animated and skinned meshes are posed on a persistent thread pool, and a pose unchanged since the last frames is reused rather than posed again). First-person view models are lit without secondary rays and cast no shadow.
- **Decals and tilt**: placed decals go on floors, ceilings and the room-facing side of wall slabs only (not on props, pillars, meshes, or door and window jambs, sills and lintels), are clipped at their cell's border, and blueprints cannot name a custom decal yet. Mesh pitch and roll are visual only: colliders stay upright.
- **glTF import**: linear-blend skinning (with animated BVH refit), tangent-space normal/ORM/emissive maps, texture transforms (`KHR_texture_transform`), per-vertex colour (baked over the UVs, or drawn per vertex where it cannot be baked), and thin/solid glass extensions (`KHR_materials_transmission` / `ior` / `volume`, in physical shading) are supported. Morph targets and arbitrary alpha-blended translucency (outside physical glass and thin translucent sheets such as cloth and foliage) are not supported (`BLEND` materials in stylised mode cut out at 50% alpha).
- **Texture slots**: `256x256`, `1024x1024`, and `2048x2048` texture arrays store uncompressed RGBA8 maps (up to 2,048 layers on GPUs that support them and 256 on the baseline; stock content uses at most 256 `256x256` layers). When a larger class or the total texture budget fills, extra images downgrade to a smaller class with an explicit warning rather than being dropped silently.
- **`manifold agree`** checks CPU and GPU primary-ray parity on cell geometry by default, and includes mesh instances when passed `--meshes` (in both stylised and `--shading physical` modes).
- **Split-screen** has been verified through the headless multi-view path (`--headless-shot` with `--players N`, one renderer per view into one image) and unit tests of the layout and pad routing, never in a real window. Pad-bound hotkeys (checkpoints, level switching, mute) work from the first pad only, and the built-in audio parameters (`health`, `speed`, `in_water`) follow the first player (player 0).
- **Audio scores and palettes** are verified by deterministic offline renders and numeric checks, not yet by listening; the live output-device path has not been run with them.
- **Materials**: a forged material is drawn in the world only when it overrides one of the 128 built-in slots; game code can also give images to game material ids 128-254 (`AssetRegistry::set_material_override`), but levels cannot yet reference new material names, and per-edge wall materials take built-in ids only. Texture overrides are filtered on primary hits only (reflection and GI rays read the full-size image).
- **Third-person view**: the camera is pulled in by cell geometry only (a camera can end inside a large mesh actor); there is no orbit camera, built-in fixed-angle mode or per-view audio listener; sprites other than the player's own body (NPC badges, other players' bodies, particles) are still cut where they reach over a cell edge; in a 16:9 view the built-in body is not seen with a wall about 0.3 cells behind the player or closer (in a side-by-side split, less than about 0.57 cells), and at level pitch the feet are below the frame even with the camera fully out. Mesh avatars have no clip blending, aim pitch or foot IK. The view toggle, the start-up flags and avatars have been checked in headless shots and tests, never in a real window.
- **Resolution control** (`--target-fps` dynamic resolution and its reading of the monitor's refresh rate, the `adjust_render_config` hook in a window, and the window opening at a logical size) has been verified through headless shots and unit tests of its decisions, never in a real window. Each dynamic-resolution step rebuilds the render targets and restarts the TSR history, so the image is briefly softer after a step; the controller keeps the steps few (a simulated steady load settled in two steps, a load swaying by 6 % took 8 steps in two minutes where the old controller took 153), but history is not carried across a step. The cap reduces only the traced passes, not the full-resolution work (TSR, RCAS, bloom, post, HUD upload): headless at 3840x2160 in a small room on one machine, capping the traced height from 1440 to 1080 rows saved about 1-2 ms per frame and to 720 rows about 3 ms (about 8 ms to 5 ms), so in that scene roughly half of the frame time did not scale with the traced size. The cap does not apply with DLSS on `Auto`/`Dlss`, which picks its own internal size. The TSR jitter sequence follows the preset, not the actual (capped) ratio.
- **Background throttling** (4 redraws a second without focus, none while minimized or hidden) is decided by unit-tested rules (`manifold_app::redraw_policy`) but has not been run in a real window, and its GPU saving has not been measured. A window that opens without focus draws at full speed until its first focus event. winit reports a fully covered window only on macOS, X11 and the web; on Windows and Wayland a covered window that is not minimized counts as visible, so without focus it keeps its 4 redraws a second.
- **DLSS** is experimental and unverified (see above); there is no MetalFX path.
- **A hardware GPU is required** for the ray tracer. On a machine that only has a software adapter (Microsoft Basic Render Driver, llvmpipe), games and GPU commands stop with an error and GPU tests skip, because a software adapter needs minutes per frame even at `160x90`. `validate`, `levels`, `playtest`, `map` and `shot --cpu` need no GPU. `MANIFOLD_SOFTWARE_GPU=allow` uses a software adapter when there is no hardware GPU; `MANIFOLD_SOFTWARE_GPU=force` uses it always.
- **DirectX 12 start-up**: with `dxcompiler.dll` (from the Windows SDK or a DirectXShaderCompiler release) next to the executable or on `PATH`, the shaders compile in about 2 s. Without it `wgpu` falls back to the old FXC compiler and the first frame takes about 40 s. Vulkan compiles them in about 0.2 s (measured on an RTX Spark N1X).
- **Determinism**: a seed and a playtest script replay identically on one machine; results are not guaranteed bit-identical across operating systems.
- **UI**: the HUD overlay is drawn on the CPU. It is kept between frames and only the parts that changed are redrawn and uploaded when only fast-changing values change (compass, radar, pills, crosshair, vitals, weapon dock, `hud_custom` values: about 0.25 ms per frame at 3840x2160 on one machine); a change of message, prompt, dialogue, title or menu redraws all of it (about 6 ms in game, about 30 ms under the pause menu at 3840x2160).
- **Audio**: an output device that disappears is not reconnected; restart the game.

## License

Manifold Engine is source-available under the [Manifold Engine Non-Commercial License](LICENSE) (`Copyright (c) 2026 Ben Goldfeder`).

- **Personal & non-commercial projects**: Anyone may use, modify, and share projects built with Manifold Engine free of charge, provided nothing is sold or monetized.
- **Commercial use & businesses**: You may not sell a project built with Manifold Engine or use the engine to build a commercial product without a separate written commercial license. Only **Ben Goldfeder** can grant commercial licenses to businesses or individuals for commercial products — see [LICENSE](LICENSE) or [manifoldengine.dev/license](https://manifoldengine.dev/license).
