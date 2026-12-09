# Manifold Engine

**Manifold Engine** is a modular, clone-and-build, **ray-traced Rust 3D game engine** modeled on the capabilities and starter-content philosophy of Unreal Engine — without a bloated GUI editor — specifically engineered **for LLMs and developers to build Euclidean and Non-Euclidean 3D games**.

Every pixel is GPU ray-traced across a unified chart-and-portal world model supporting both **strict 3D Euclidean spaces** (open-sky courtyards, indoor facilities, global `(X, Y, Z)` meter coordinates) and **impossible Non-Euclidean manifolds** (5-fold cone singularities, orientation-reversing Möbius mirror loops, TARDIS pocket rooms bigger on the inside, Penrose endless ramps, and hyperbolic `{4, 5}` tilings), alongside **animated 3D `.glb` / glTF 2.0 meshes** traced via a stackless skip-pointer SAH BVH.

---

## Key Capabilities

| Subsystem | What Ships Out of the Box |
|---|---|
| **Geometry** | Unified **Euclidean** (`GeometryMode::Euclidean` + `EuclideanEmbedding`), **Non-Euclidean** (`GeometryMode::NonEuclidean`), and **Hybrid** spaces. |
| **3D Physics (`manifold-physics`)** | Portal-aware 3D character physics (gravity, jumping, coyote time, jump buffering, prop stepping), dynamic rigid bodies with wall/floor/pillar/prop collisions, player/body pushing, Möbius chirality flips, swept portal-crossing projectiles, raycast hitboxes, radial shockwave explosions & trigger volumes. |
| **Ray Tracing & Dynamic Lighting** | Cross-vendor single-state-machine WGSL GPU ray tracer: primary rays, soft area-light shadows, directional sun shadows & procedural sky dome, **portal-unfolded colored dynamic point/spot lights**, **4 portal-aware VFX particle archetypes** (`spark`, `fireball`, `smoke`, `portal_ring`), multi-bounce PBR reflections, 1-bounce diffuse GI, custom image PBR texture overrides (`assets/textures/custom/`), and spatial À-Trous denoising. |
| **3D Meshes & Animations** | Standard **glTF 2.0 / `.glb`** importer & binary exporter, TRS node animations, `256x256` RGBA8 texture array layers, automatic portal-boundary duplication, and stackless SAH BVH (`GpuBvhNode` 32B, `GpuMeshTri` 64B, `GpuMeshInst` 96B). |
| **Multi-Vendor RHI** | Pure crates.io `wgpu` + `winit` supporting **NVIDIA** (DX12 / Vulkan), **AMD** (Vulkan / DX12), **Apple Silicon M1/M2/M3/M4+** (Metal), and **Intel / Qualcomm** within standard `32B/sample` MRT limits. |
| **Upscaling** | **NVIDIA DLSS** Super Resolution & DLAA (native NGX D3D12 `x86_64` & `aarch64` via optional `--features dlss` + `DLSS_SDK`), **Cross-Vendor FSR/TSR** (5-tap Catmull-Rom + YCoCg variance clipping + closest-depth velocity dilation) + **AMD FidelityFX RCAS** sharpening, and **Apple Metal TSR+RCAS**. |
| **447-File Starter Content Pack** | `assets/` pack materialized via `manifold bake-assets`: **100 `.glb` 3D models** across 7 categories (including **12 articulated animated NPC rigs**), **64 PBR `.toml` materials** with **192 seamless `256x256` Albedo/Normal/ORM `.png` texture maps**, **3 hi-res `.png` atlases** (24 wall decors, 20 floor decals, 14 billboard sprite kinds), **36 `.wav` spatial SFX/ambience/NPC voice clips**, **12 multi-bar stereo `.wav` music tracks** (`assets/music/`), **`audio_center.toml`**, **14 `.toml` sky & atmosphere presets**, **12 reusable declarative NPC templates** (`assets/npcs/*.toml`), **8 playable `.toml` multi-genre level blueprints** (with `[[npcs]]`, branching dialogue trees, quests, `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **`level_playlist.toml`**, **`config/controls.toml`**, **`playtests/smoke_test.toml` & `npc_quest_playtest.toml`**, and master `assets.toml` manifest. |
| **Portal-Aware NPCs & Quests (`manifold-gameplay::npc`)** | Declarative `[[npcs]]` with roles (`QuestGiver`, `Merchant`, `Guard`, `Companion`, `Scholar`, `Villager`, `Patrol`, `Hostile`), dispositions (`Friendly`, `Neutral`, `Cautious`, `Hostile`), autonomous portal-aware locomotion (`FollowPlayer` across Möbius flips, `Patrol`, `Wander`, `GuardPost`, `Flee`, `ChaseHostile`), branching `[1..4]` dialogue trees with item-gated choices, live Quest Journal, and floating world-space quest/talk overhead indicators. |
| **Audio Center (`manifold-audio`)** | Centralized 5-bus submix (`Master`, `Music`, `Ambience`, `Sfx`, `Ui`), dual-deck equal-power soundtrack & ambience crossfading, automatic sidechain music ducking, adaptive AI-chase tension music, and 3D portal-spatialized `.wav`/`.ogg` playback across 48 built-in clips. |
| **Level Manager (`manifold-gameplay`)** | Centralized `LevelManager` & `ManagedGame` handling 8-world `level_playlist.toml` campaigns, cross-level `PersistentProgress` (including talked NPCs & completed quests), instant `F5`/`F9` checkpoints, `F6`/`F7` level switching, `F8` live `.toml` blueprint hot-reloading, and automatic Audio Center soundtrack transitions. |
| **Glassmorphic GUI, HUD & Input (`manifold-ui`, `manifold-input`)** | Pure-Rust alpha-composited glassmorphic GUI with mixed-case typography, drop shadows, mouse hover/click & draggable Audio Center sliders, top cardinal compass strip, live portal-aware radar minimap, dynamic reticle + hitmarker, contextual `[E]` interaction pills, procedural NPC avatar portraits in branching dialogue modals, **Quest Journal & NPC Codex (`Tab`)**, 8-world Level Manager browser, Controls & Asset Inspector, remappable `controls.toml`, and `gilrs` gamepad support. |
| **Gameplay & Rules Engine** | Unreal-inspired `GameSession`, 3D `CharacterController`, `Actor` (`StaticProp`, `AnimatedProp`, `StalkerAi`, automated `DefenseTurret`), lockable doors with incremental light rebaking, explosive chain reactions, declarative `[[rules]]` event graphs, and `PostProfile` (`CleanModern`, `CinematicFilmic`, `RetroCamcorder`, `HighContrastSciFi`). |
| **Headless LLM Tooling** | `manifold` CLI (`info`, `bake-assets`, `audio`, `levels`, `validate`, `shot`, `playtest`, `map`, `agree`, `bench`, `new`) giving LLMs deterministic eyes, scripted playtest verification, audio/level inspectors, topological linters, G-buffer debug views, and CPU-vs-GPU pixel parity checks without opening a window. |

---

## Bundled Starter Content Catalog (`assets/` — 447 Files)

- **100 3D `.glb` Models (`assets/meshes/*.glb`)**:
  - *Articulated Animated NPCs (12)*: `npc_scientist`, `npc_guard`, `npc_merchant`, `npc_engineer`, `npc_medic`, `npc_archivist`, `npc_knight`, `npc_android_guide`, `npc_hazmat_scout`, `npc_wanderer`, `npc_cyber_hacker`, `npc_companion_drone`
  - *Sci-Fi & Robotics (18)*: `survey_drone`, `defense_turret`, `energy_reactor`, `cryo_pod`, `holo_terminal`, `power_battery`, `medkit_case`, `keycard_badge`, `plasma_conduit`, `teleporter_pad`, `server_tower`, `radar_dish`, `airlock_console`, `vending_machine`, `neon_billboard`, `hover_bike`, `data_core`, `stasis_tube`
  - *Architectural & Structural (15)*: `column_pillar`, `stone_archway`, `spiral_pedestal`, `security_door`, `wall_sconce`, `street_lamp`, `fountain_basin`, `gothic_pillar`, `iron_railing`, `stone_stair_block`, `park_bench`, `clock_tower_dial`, `gazebo_pavilion`, `stone_statue`, `bridge_span`
  - *Industrial & Warehouse (15)*: `cargo_crate`, `wooden_pallet`, `oil_drum`, `explosive_barrel`, `traffic_cone`, `forklift_cart`, `pipe_valve_assembly`, `shipping_container`, `generator_unit`, `conveyor_roller`, `welding_tank`, `toolbox_chest`, `warning_beacon`, `crane_hoist`, `fuel_silo`
  - *Office & Liminal / Interior (14)*: `office_chair`, `wood_desk`, `filing_cabinet`, `vhs_camcorder`, `crt_television`, `wet_floor_sign`, `sofa_couch`, `bookshelf_tall`, `conference_table`, `water_cooler`, `elevator_panel`, `arcade_cabinet`, `grand_piano`, `bed_frame`
  - *Fantasy, Dungeon & Adventure (14)*: `obelisk_core`, `treasure_chest`, `wall_torch`, `crystal_cluster`, `ancient_altar`, `sword_in_stone`, `iron_chandelier`, `cauldron_brew`, `bookshelf_arcane`, `weapon_rack`, `throne_chair`, `gargoyle_perch`, `portal_mirror`, `anvil_forge`
  - *Nature & Characters / Pawns (12)*: `pine_tree`, `potted_plant`, `boulder_rock`, `sentinel_construct`, `security_bot`, `mannequin_pawn`, `oak_tree`, `palm_tree`, `crystal_tree`, `mushroom_cluster`, `campfire_pit`, `lily_pad_rock`
- **64 PBR Materials (`assets/materials/*.toml`) & 192 Seamless `256x256` PBR Maps (`_albedo.png`, `_normal.png`, `_orm.png`)**:
  - Includes all 32 core materials (`concrete`..`lava_ember`) plus 32 expanded surfaces (`slate_roof`, `travertine`, `basalt_hex`, `mosaic_tile`, `stucco_cream`, `acoustic_foam`, `subway_tile`, `terrazzo`, `bamboo_slats`, `mahogany`, `weathered_timber`, `velvet_crimson`, `tatami_mat`, `leather_tufted`, `corrugated_metal`, `brass_trim`, `chrome_ribbed`, `anodized_titanium`, `cast_iron`, `chainlink_grate`, `hex_energy_grid`, `circuit_board`, `holo_glass`, `neon_magenta`, `rune_stone`, `bio_chitin`, `snow_pack`, `glacier_ice`, `desert_sand`, `mossy_stone`, `water_ripple`, `obsidian_glass`, plus `"sky"`).
- **3 Engine Atlases (`assets/textures/*.png`)**:
  - `decor_atlas.png` (`512x768`, 24 wall signs/fixtures), `decal_atlas.png` (`512x640`, 20 floor decals including glowing summon sigils & puddles), `sprite_atlas.png` (14 sprite archetypes including NPC quest stars, talk badges, heal rings & electric arcs).
- **36 Spatial `.wav` SFX, Ambience & NPC Voice Clips (`assets/audio/*.wav`) + 12 Stereo `.wav` Music Tracks (`assets/music/*.wav`) + `audio_center.toml`**:
  - *Music Tracks (12)*: includes `track_citadel_hub_plaza`, `track_neon_cyber_market`, `track_frozen_observatory`, and `track_boss_anomaly_overdrive` alongside the original 8 tracks.
  - *SFX & Ambience (36)*: 8 ambient loops, 6 surface footsteps, NPC voice synths & greetings, quest fanfares, UI glass hover/click/back ticks, hitmarker ping, portal warps, heal/shield & combat FX.
- **14 Sky & Atmosphere Environment Presets (`assets/environments/*.toml`)** & **12 Reusable NPC Templates (`assets/npcs/*.toml`)**.
- **8 Multi-Genre Playable Level Blueprints (`assets/levels/*.toml`) + `level_playlist.toml`**:
  - `euclidean_facility.toml`, `scifi_reactor_station.toml`, `medieval_arcane_sanctum.toml`, `classical_marble_museum.toml`, `industrial_warehouse_yard.toml`, `non_euclidean_backrooms.toml`, **`nexus_citadel_hub.toml`** (6 interactive NPCs, Cyber Bazaar, chirality-reversing Folded Archive & branching quests), and **`arctic_anomaly_observatory.toml`** (glacier landing camp & Borealis dome).

---

## Quick Start (Clone & Build)

```bash
# 1. Materialize the 447-file Unreal-style Starter Content Pack into ./assets
cargo run -p manifold-cli -- bake-assets

# 2. Discover GPUs, backends (DX12 / Vulkan / Metal), and upscaler capabilities
cargo run -p manifold-cli -- info

# 3. Play Starter Template 1: 8-World Multi-Genre Campaign (with NPCs, Quests & Enhanced GUI)
cargo run -p euclidean-starter

# 4. Play Starter Template 2: Non-Euclidean Liminal Backrooms
cargo run -p non-euclidean-backrooms

# 5. Scaffold a brand-new standalone game crate
cargo run -p manifold-cli -- new my-dream-game --mode euclidean
```

### Controls (In-Window — Remappable via `assets/config/controls.toml` + Full Mouse UI & Gamepad Support)
- **Move / Strafe**: `W A S D` / Arrow Keys / Left Analog Stick
- **Look**: Raw Mouse (click window to capture cursor) / Right Analog Stick
- **Jump / Sprint / Crouch**: `Space` (`A`) / `Shift` (`L3`) / `Ctrl` or `C` (`B`)
- **Combat & Physics**: Left Click (`RT`) Fire Plasma Bolt | Right Click or `G` (`LT`) Throw Physics Orb / Push Props
- **NPC Dialogue & Interaction**: `E` (`X`) Talk to NPC / Interact / Pickup | `1`–`4` or Mouse Click to pick Dialogue Choices | `F` Flashlight | `Q` Drop Marker | `M` Mute Music
- **Glassmorphic Menus & Codex**: `Tab` Quest Journal & NPC Codex | `Esc` (`Start`) Pause Menu, 8-World Level Manager, Draggable Audio Center & RT Settings Sliders, Controls & Engine Asset Inspector (full mouse hover/click/drag + keyboard/gamepad navigation)
- **Level Manager Hotkeys**: `F5` Save Checkpoint | `F9` Restore Checkpoint | `F6` / `PageDown` Next Level | `F7` / `PageUp` Previous Level | `F8` Hot-Reload Current `.toml` Blueprint
- **Live Render Toggles**: `F1` Cycle G-Buffer/GI Debug Views | `F2` Cycle Ray-Tracing Quality (`Off`/`Low`/`High`/`Ultra`) | `F3` Cycle Upscaler (`Auto`/`TSR+RCAS`/`Bilinear`) | `F4` Cycle Quality Preset | `F11` Fullscreen

---

## Headless Workflow for LLMs (`manifold` CLI)

LLMs building on Manifold Engine never need a GUI editor: every level, shader, material, and 3D `.glb` actor can be validated and inspected headlessly:

```bash
# Inspect the Audio Center (28 SFX, ambience beds & music tracks) or render an offline stereo WAV preview
cargo run -p manifold-cli -- audio list
cargo run -p manifold-cli -- audio preview track_helios_cyber_pulse --secs 3.0 --out out/helios_music.wav

# Inspect the Level Manager campaign playlist and validate every registered level in one sweep
cargo run -p manifold-cli -- levels list
cargo run -p manifold-cli -- levels validate

# Validate a single level blueprint (JSON report)
cargo run -p manifold-cli -- validate --blueprint assets/levels/scifi_reactor_station.toml

# Render headless GPU ray-traced screenshots including live glassmorphic GUI & NPC dialogue overlays
cargo run -p manifold-cli -- shot --blueprint assets/levels/nexus_citadel_hub.toml --talk-npc npc_dr_vance --ui-screen dialogue --quality ultra --out out/citadel_dialogue.png
cargo run -p manifold-cli -- shot --blueprint assets/levels/nexus_citadel_hub.toml --ui-screen codex-npcs --quality ultra --out out/citadel_codex.png
cargo run -p manifold-cli -- shot --blueprint assets/levels/arctic_anomaly_observatory.toml --quality ultra --no-hud --out out/arctic.png

# Run deterministic scripted playtests (physics, keycards, NPC branching dialogue, quests & portal companions)
cargo run -p manifold-cli -- playtest --script assets/playtests/smoke_test.toml
cargo run -p manifold-cli -- playtest --script assets/playtests/npc_quest_playtest.toml

# Run pixel-by-pixel CPU vs GPU ray-tracer agreement test & 1080p performance benchmark
cargo run -p manifold-cli -- agree --archetype euclidean
cargo run -p manifold-cli -- bench --size 1920x1080 --frames 30
```

---

## Workspace Layout

```text
manifold-engine/
├── AGENTS.md                         # Instructions & verification playbook for LLM coding agents
├── CLAUDE.md                         # Entry pointer to AGENTS.md
├── docs/ARCHITECTURE.md              # Deep technical contracts, math, shaders & DLSS/Metal/FSR notes
├── assets/                           # 447-file Starter Content Pack (.glb, .toml, .png, .wav)
│   ├── meshes/                       # 100 multi-genre 3D glTF 2.0 .glb models (12 articulated NPC rigs)
│   ├── materials/                    # 64 PBR material .toml definitions
│   ├── textures/                     # 192 PBR maps (_albedo, _normal, _orm) + 3 engine atlases + custom/ overrides
│   ├── audio/                        # 36 spatial 16-bit PCM .wav SFX, ambience & NPC voices + audio_center.toml
│   ├── music/                        # 12 multi-bar stereo .wav music tracks
│   ├── environments/                 # 14 sky, sun, fog & post-process .toml presets
│   ├── npcs/                         # 12 reusable declarative NPC blueprint templates
│   ├── levels/                       # 8 multi-genre playable .toml level blueprints + level_playlist.toml
│   ├── config/                       # Remappable keyboard/mouse/gamepad controls.toml
│   └── playtests/                    # Deterministic scripted LLM smoke & NPC/quest playtests
├── crates/
│   ├── manifold-core/                # Euclidean & Non-Euclidean World, Portals, CPU Tracer, Blueprints & Rules
│   ├── manifold-physics/             # Portal-aware 3D character physics, rigid bodies, projectiles & triggers
│   ├── manifold-procgen/             # Modular Euclidean & Non-Euclidean procedural set pieces
│   ├── manifold-light/               # Portal-aware area light & skylight baker + incremental rebake
│   ├── manifold-assets/              # glTF/GLB loader & exporter, SAH BVH, 32 PBR materials, 40 meshes
│   ├── manifold-upscale/             # NVIDIA DLSS (NGX), Cross-Vendor FSR/TSR + RCAS, Apple Metal TSR
│   ├── manifold-render/              # Multi-vendor GPU ray tracer, dynamic lights, VFX, denoiser & post
│   ├── manifold-audio/               # Audio Center 5-bus submix, music decks & 3D portal-spatialized SFX
│   ├── manifold-ui/                  # Pure-Rust RGBA8 HUD, Pause Menu, Level Select, Settings & Dialogue UI
│   ├── manifold-input/               # Remappable semantic InputMap (controls.toml) & live gilrs gamepad poller
│   ├── manifold-gameplay/            # Physics-wired GameSession, LevelManager, Rules, AI, Doors & VFX
│   ├── manifold-app/                 # Cross-platform winit + wgpu window & headless runner
│   └── manifold-cli/                 # `manifold` headless LLM verification, playtest & scaffolding CLI
└── templates/
    ├── euclidean-starter/            # Playable 3D Euclidean Research Facility starter game
    └── non-euclidean-backrooms/      # Playable Non-Euclidean Backrooms horror/exploration starter game
```

---

## Enabling Native NVIDIA DLSS (Optional)

Out of the box, `cargo build` requires **zero proprietary SDKs** and automatically uses the cross-vendor WGSL **FSR/TSR + FidelityFX RCAS** temporal upscaler across AMD, NVIDIA, Apple Silicon, and Intel.

To enable native hardware **NVIDIA DLSS Super Resolution & DLAA** on Windows (`x86_64` or `aarch64` D3D12):
1. Download the public [NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) into `third_party/dlss-sdk` (or point `DLSS_SDK` to its root directory, and set `DLSS_DLL_DIR` to `lib/Windows_<arch>/rel` or place `nvngx_dlss.dll` beside the binary).
2. Build or run with `--features dlss`:
   ```bash
   cargo run -p euclidean-starter --features dlss
   ```
