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
| **218-File Starter Content Pack** | `assets/` pack materialized via `manifold bake-assets`: **40 `.glb` 3D models** across 6 genres, **32 PBR `.toml` materials** with **96 seamless `256x256` Albedo/Normal/ORM `.png` texture maps**, **3 hi-res `.png` atlases**, **20 `.wav` spatial SFX/ambience clips**, **8 multi-bar stereo `.wav` music tracks** (`assets/music/`), **`audio_center.toml`**, **8 `.toml` sky & atmosphere presets**, **6 playable `.toml` multi-genre level blueprints** (with `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **`level_playlist.toml`**, **`config/controls.toml`**, **`playtests/smoke_test.toml`**, and master `assets.toml` manifest. |
| **Audio Center (`manifold-audio`)** | Centralized 5-bus submix (`Master`, `Music`, `Ambience`, `Sfx`, `Ui`), dual-deck equal-power soundtrack & ambience crossfading, automatic sidechain music ducking, adaptive AI-chase tension music, and 3D portal-spatialized `.wav`/`.ogg` playback. |
| **Level Manager (`manifold-gameplay`)** | Centralized `LevelManager` & `ManagedGame` handling `level_playlist.toml` campaigns, cross-level `PersistentProgress` & save files, instant `F5`/`F9` checkpoints, `F6`/`F7` level switching, `F8` live `.toml` blueprint hot-reloading, and automatic Audio Center soundtrack transitions. |
| **UI, HUD & Input (`manifold-ui`, `manifold-input`)** | Interactive Pause Menu, Level Select browser, live Audio Center & RT Settings sliders, Health/Stamina/Ammo/Inventory HUD, NPC Dialogue overlay, remappable `controls.toml` action bindings, and live cross-platform gamepad support (`gilrs`). |
| **Gameplay & Rules Engine** | Unreal-inspired `GameSession`, 3D `CharacterController`, `Actor` (`StaticProp`, `AnimatedProp`, `StalkerAi`, automated `DefenseTurret`), lockable doors with incremental light rebaking, explosive chain reactions, declarative `[[rules]]` event graphs, and `PostProfile` (`CleanModern`, `CinematicFilmic`, `RetroCamcorder`, `HighContrastSciFi`). |
| **Headless LLM Tooling** | `manifold` CLI (`info`, `bake-assets`, `audio`, `levels`, `validate`, `shot`, `playtest`, `map`, `agree`, `bench`, `new`) giving LLMs deterministic eyes, scripted playtest verification, audio/level inspectors, topological linters, G-buffer debug views, and CPU-vs-GPU pixel parity checks without opening a window. |

---

## Bundled Starter Content Catalog (`assets/` — 218 Files)

- **40 3D `.glb` Models (`assets/meshes/*.glb`)**:
  - *Sci-Fi & Robotics (8)*: `survey_drone` *(anim)*, `defense_turret` *(anim)*, `energy_reactor` *(anim)*, `cryo_pod`, `holo_terminal` *(anim)*, `power_battery`, `medkit_case`, `keycard_badge` *(anim)*
  - *Architectural & Structural (7)*: `column_pillar`, `stone_archway`, `spiral_pedestal`, `security_door`, `wall_sconce`, `street_lamp`, `fountain_basin`
  - *Industrial & Warehouse (7)*: `cargo_crate`, `wooden_pallet`, `oil_drum`, `explosive_barrel`, `traffic_cone`, `forklift_cart`, `pipe_valve_assembly`
  - *Office & Liminal / Backrooms (6)*: `office_chair`, `wood_desk`, `filing_cabinet`, `vhs_camcorder`, `crt_television`, `wet_floor_sign`
  - *Fantasy, Dungeon & Adventure (6)*: `obelisk_core` *(anim)*, `treasure_chest`, `wall_torch` *(anim)*, `crystal_cluster`, `ancient_altar`, `sword_in_stone`
  - *Nature & Characters / Pawns (6)*: `pine_tree`, `potted_plant`, `boulder_rock`, `sentinel_construct` *(anim)*, `security_bot` *(anim)*, `mannequin_pawn` *(Unreal-style 1.80m humanoid scale reference)*
- **32 PBR Materials (`assets/materials/*.toml`) & 96 Seamless `256x256` PBR Maps (`_albedo.png`, `_normal.png`, `_orm.png`)**:
  - `concrete`, `carpet`, `wallpaper`, `ceil_tile`, `white_tile`, `brushed_steel`, `wood_planks`, `brick`, `plaster`, `asphalt`, `cobblestone`, `rusted_iron`, `glass_panel`, `mirror`, `neon_trim`, `hazard_stripe`, `marble_white`, `marble_black`, `granite`, `sandstone`, `terracotta`, `checker_tile`, `parquet_wood`, `dark_walnut`, `diamond_plate`, `copper_patina`, `gold_leaf`, `carbon_fiber`, `scifi_hull`, `grass_turf`, `dirt_gravel`, `lava_ember`, plus `"sky"` open-air atmosphere.
- **3 Engine Atlases (`assets/textures/*.png`)**:
  - `decor_atlas.png` (`512x512`, 16 wall signs/fixtures), `decal_atlas.png` (`512x384`, 12 floor decals including reflective puddles, oil slicks & glowing arcane runes), `sprite_atlas.png` (6 archetypes x 3 facings x 4 frames = 72 frames).
- **20 Spatial `.wav` SFX & Ambience Clips (`assets/audio/*.wav`) + 8 Stereo `.wav` Music Tracks (`assets/music/*.wav`) + `audio_center.toml`**:
  - *Music Tracks (8)*: `track_aether_ambient_synth`, `track_liminal_tape_drone`, `track_helios_cyber_pulse`, `track_arcane_cathedral_choir`, `track_marble_classical_arp`, `track_industrial_foundry_beat`, `track_chase_tension_percussion`, `track_victory_horizon_theme`.
  - *SFX & Ambience (20)*: 4 ambient loops (`ambient_fluorescent_hum`, `ambient_wind_courtyard`, `ambient_reactor_drone`, `ambient_dungeon_rumble`), 6 surface footsteps (`concrete`, `carpet`, `metal`, `wood`, `gravel`, `water_splash`), 4 interactions (`terminal_chime`, `door_hydraulic_open`, `keycard_pickup`, `powerup_collect`), 2 non-Euclidean portal warps (`portal_transition`, `mirror_chirality_flip`), and 4 combat/AI/horror SFX (`laser_turret_pulse`, `explosion_thud`, `sentinel_alert_horn`, `vhs_tape_glitch`).
- **8 Sky & Atmosphere Environment Presets (`assets/environments/*.toml`)**:
  - `clear_daylight`, `golden_hour_sunset`, `overcast_courtyard`, `moonlit_night`, `mars_red_dusk`, `cyberpunk_neon_fog`, `liminal_fluorescent`, `abyssal_dungeon`.
- **6 Multi-Genre Playable Level Blueprints (`assets/levels/*.toml`) + `level_playlist.toml`**:
  - `euclidean_facility.toml`, `non_euclidean_backrooms.toml`, `scifi_reactor_station.toml`, `medieval_arcane_sanctum.toml`, `classical_marble_museum.toml`, `industrial_warehouse_yard.toml`.

---

## Quick Start (Clone & Build)

```bash
# 1. Materialize the 218-file Unreal-style Starter Content Pack into ./assets
cargo run -p manifold-cli -- bake-assets

# 2. Discover GPUs, backends (DX12 / Vulkan / Metal), and upscaler capabilities
cargo run -p manifold-cli -- info

# 3. Play Starter Template 1: Pure 3D Euclidean Research Facility
cargo run -p euclidean-starter

# 4. Play Starter Template 2: Non-Euclidean Liminal Backrooms
cargo run -p non-euclidean-backrooms

# 5. Scaffold a brand-new standalone game crate
cargo run -p manifold-cli -- new my-dream-game --mode euclidean
```

### Controls (In-Window — Remappable via `assets/config/controls.toml` + Gamepad Support)
- **Move / Strafe**: `W A S D` / Arrow Keys / Left Analog Stick
- **Look**: Raw Mouse (click window to capture cursor) / Right Analog Stick
- **Jump / Sprint / Crouch**: `Space` (`A`) / `Shift` (`L3`) / `Ctrl` or `C` (`B`)
- **Combat & Physics**: Left Click (`RT`) Fire Plasma Bolt | Right Click or `G` (`LT`) Throw Physics Orb / Push Props
- **Interaction & Tools**: `E` (`X`) Interact / Pickup Keycard / Dismiss Dialogue | `F` (`Y`) Flashlight | `Q` Drop Marker | `M` Mute Music | Mouse Wheel Zoom
- **Interactive Menus**: `Esc` (`Start`) Toggle Pause Menu, Level Select & Live Audio/RT Settings (navigate with Arrows/WASD/D-Pad + `Enter`/`A`)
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

# Render headless GPU ray-traced screenshots across any blueprint or procedural archetype
cargo run -p manifold-cli -- shot --blueprint assets/levels/classical_marble_museum.toml --quality ultra --out out/museum.png
cargo run -p manifold-cli -- shot --blueprint assets/levels/medieval_arcane_sanctum.toml --showcase arcane_altar_view --out out/sanctum.png
cargo run -p manifold-cli -- shot --archetype backrooms --quality high --out out/backrooms.png

# Inspect G-buffer normals, portal step depth, or diffuse GI irradiance directly
cargo run -p manifold-cli -- shot --archetype hybrid --debug normal --out out/debug_normals.png

# Render an honest 2D unfolded architectural / overlapping non-Euclidean topology map
cargo run -p manifold-cli -- map --archetype backrooms --out out/backrooms_map.png

# Run deterministic scripted playtests (asserts jumps, physics, keycard rules, doors, & optional GPU captures)
cargo run -p manifold-cli -- playtest --script assets/playtests/smoke_test.toml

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
├── assets/                           # 218-file Starter Content Pack (.glb, .toml, .png, .wav)
│   ├── meshes/                       # 40 multi-genre 3D glTF 2.0 .glb models
│   ├── materials/                    # 32 PBR material .toml definitions
│   ├── textures/                     # 96 PBR maps (_albedo, _normal, _orm) + 3 engine atlases + custom/ overrides
│   ├── audio/                        # 20 spatial 16-bit PCM .wav SFX & ambience clips + audio_center.toml
│   ├── music/                        # 8 multi-bar stereo .wav music tracks
│   ├── environments/                 # 8 sky, sun, fog & post-process .toml presets
│   ├── levels/                       # 6 multi-genre playable .toml level blueprints + level_playlist.toml
│   ├── config/                       # Remappable keyboard/mouse/gamepad controls.toml
│   └── playtests/                    # Deterministic scripted LLM smoke playtests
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
