# AGENTS.md — LLM Agent Guide for Building Games on Manifold Engine

Manifold Engine is built specifically for autonomous LLM agents and multi-agent teams. Read this file before modifying or creating a game.

## 1. Core Mental Model

Manifold replaces a GUI scene editor with **deterministic Rust builders**, **declarative TOML/RON blueprints** (rooms, portals, `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **standard `.glb` / `.wav` / `.png` assets** (218 bundled Starter Content files), and **headless GPU visual, topological & playtest verification**.

### Coordinate & Scale Conventions
- **Right-handed Z-up** inside every cell chart: `+x` East (`0..1`), `+y` North (`0..1`), `+z` Up.
- **Physical Scale**: `1.0` cell unit = `2.0` meters (`CELL_METERS = 2.0`). Default indoor ceiling `CEIL = 1.40` (2.8m); player eye height `EYE = 0.82` (1.64m).
- **Cardinal Edges**: `0 = East (+x)`, `1 = North (+y)`, `2 = West (-x)`, `3 = South (-y)`.
- **Corners**: `0 = SE (1,0)`, `1 = NE (1,1)`, `2 = NW (0,1)`, `3 = SW (0,0)`.
- **glTF 2.0 / `.glb` Models**: Imported in standard glTF `+Y`-up space and automatically mapped & normalized to Manifold `+Z`-up space with feet resting at `z = 0.0`.

## 2. Choosing Euclidean vs. Non-Euclidean Geometry

1. **Pure 3D Euclidean Games (`GeometryMode::Euclidean`)**:
   - Use `WorldBuilder::euclidean_room(...)` or `LevelBlueprint` with `geometry_mode = "euclidean"`.
   - Set `open_sky = true` (`ceil_mat = "sky"`) on outdoor courtyards/arenas to enable procedural atmospheric sky + directional ray-traced sun shadows.
   - Use `EuclideanEmbedding::from_world(&world, root_cell)` whenever your gameplay logic wants global `(X, Y, Z)` meter coordinates (`pose_to_meters`, `meters_to_pose`).
   - `manifold_core::validate(&world)` mathematically proves your level embeds in $\mathbb{R}^3$ without overlaps, twists, or vertical drift!

2. **Non-Euclidean / Impossible-Space Games (`GeometryMode::NonEuclidean` or `Hybrid`)**:
   - Glue any edge `(cell_a, edge_a)` to any `(cell_b, edge_b)` using `WorldBuilder::link_ex(a, ea, b, eb, kind, flip, dz)` or `[[connections]]` in a `.toml`/`.ron` blueprint:
     - **Cone Singularities**: Stitch 3, 5, 6, or 7 quadrants around a corner and call `builder.pillar(cell, corner)` so the impossible seam is enclosed by a column (`manifold_procgen::non_euclidean::cone_room`).
     - **Möbius / Mirror Portals**: Pass `flip = true` to invert left/right chirality when players or rays cross (`Pose::mirror` flips automatically).
     - **Pocket Dimensions (TARDIS)**: Link a 1x1 exterior doorway into a 10x10 interior hall (`pocket_kiosk`).
     - **Endless Ramps**: Combine sloped `Plane::sloped(...)` floors with portal elevation offset `dz` (`endless_ramp`).
     - **Hyperbolic Halls**: Use `{4, 5}` square tilings (`hyperbolic_hall`) for exponential room growth.

## 3. Starter Content Catalog (`assets/` — 218 Files)

Run `cargo run -p manifold-cli -- bake-assets` if `assets/` has not been materialized yet, or inspect `assets/assets.toml` for the complete machine-readable manifest:

- **Drop-In Custom PBR Textures (`assets/textures/custom/`)**: Override any built-in material ID (`0..31`) on the GPU by placing `<material_slug>_albedo.png` (and optional `_normal.png` / `_orm.png`) in `assets/textures/custom/`. `AssetRegistry::load_from_dir` automatically loads them into the GPU `256x256` PBR texture array!
- **Declarative Blueprints, Physics & Event Rules (`assets/levels/*.toml`)**: Blueprints support `[[lights]]` (colored dynamic point/spot lights with flicker unfolded across portals), `[[triggers]]` (spherical walk-in volumes), `[[doors]]` (lockable/openable doors with incremental GI rebaking), `[actors.physics]` (`mass`, `restitution`, `health`, `destructible`, `explosive_radius`, `explosive_force`), and `[[rules]]` (`OnTrigger`, `OnActorInteracted`, `OnActorDestroyed`, `OnDoorOpened` -> `UnlockDoor`, `OpenDoor`, `CloseDoor`, `GiveItem`, `HealPlayer`, `DamagePlayer`, `ShowMessage`, `ShowDialogue`, `SetObjective`, `PlaySfx`, `PlayMusic`, `SpawnExplosion`).

- **Drop-In 3D Models (`assets/meshes/*.glb`)**: Place any `.glb` or `.gltf` file into `assets/meshes/<slug>.glb`. `AssetRegistry::load_from_dir(Path::new("assets"))` automatically imports its mesh, node hierarchy, TRS animations, and baseColor textures, builds a stackless SAH BVH, and ray-traces it with full shadows and mirror reflections.
- **40 Built-In Starter `.glb` Meshes**:
  - *Sci-Fi*: `"survey_drone"`, `"defense_turret"`, `"energy_reactor"`, `"cryo_pod"`, `"holo_terminal"`, `"power_battery"`, `"medkit_case"`, `"keycard_badge"`
  - *Architectural*: `"column_pillar"`, `"stone_archway"`, `"spiral_pedestal"`, `"security_door"`, `"wall_sconce"`, `"street_lamp"`, `"fountain_basin"`
  - *Industrial*: `"cargo_crate"`, `"wooden_pallet"`, `"oil_drum"`, `"explosive_barrel"`, `"traffic_cone"`, `"forklift_cart"`, `"pipe_valve_assembly"`
  - *Office & Liminal*: `"office_chair"`, `"wood_desk"`, `"filing_cabinet"`, `"vhs_camcorder"`, `"crt_television"`, `"wet_floor_sign"`
  - *Fantasy & Dungeon*: `"obelisk_core"`, `"treasure_chest"`, `"wall_torch"`, `"crystal_cluster"`, `"ancient_altar"`, `"sword_in_stone"`
  - *Nature & Characters*: `"pine_tree"`, `"potted_plant"`, `"boulder_rock"`, `"sentinel_construct"`, `"security_bot"`, `"mannequin_pawn"`
- **32 Built-In PBR Materials (with 96 `256x256` `_albedo.png`, `_normal.png`, `_orm.png` textures)**:
  - `"concrete"`, `"carpet"`, `"wallpaper"`, `"ceil_tile"`, `"white_tile"`, `"brushed_steel"`, `"wood_planks"`, `"brick"`, `"plaster"`, `"asphalt"`, `"cobblestone"`, `"rusted_iron"`, `"glass_panel"`, `"mirror"`, `"neon_trim"`, `"hazard_stripe"`, `"marble_white"`, `"marble_black"`, `"granite"`, `"sandstone"`, `"terracotta"`, `"checker_tile"`, `"parquet_wood"`, `"dark_walnut"`, `"diamond_plate"`, `"copper_patina"`, `"gold_leaf"`, `"carbon_fiber"`, `"scifi_hull"`, `"grass_turf"`, `"dirt_gravel"`, `"lava_ember"`, plus `"sky"`.
- **16 Inline Cell Architectural Props (`prop`)**: `"cabinet"`, `"crates"`, `"desk"`, `"column"`, `"shelf"`, `"terminal"`, `"pedestal"`, `"barrel_cluster"`, `"bench"`, `"workbench"`, `"server_rack"`, `"altar_block"`, `"planter_box"`, `"barricade"`, `"locker_bank"`.
- **16 Wall Signs & Decors (`decor`)**: `"arrow_left"`, `"arrow_right"`, `"exit_sign"`, `"room_plaque"`, `"hazard_placard"`, `"scrawl"`, `"outlet"`, `"notice"`, `"vent_grille"`, `"mirror_frame"`, `"fire_alarm"`, `"security_poster"`, `"biohazard_sign"`, `"control_panel"`, `"pipe_conduit"`.
- **12 Floor Decals (`decal`)**: `"marker"`, `"stain"`, `"puddle"`, `"hazard_box"`, `"floor_arrow"`, `"manhole_cover"`, `"oil_slick"`, `"rune_circle"`, `"crosswalk_stripe"`, `"scorch_mark"`, `"moss_patch"`.
- **20 Spatial `.wav` Audio Clips (`assets/audio/*.wav`)**, **8 Stereo `.wav` Music Tracks (`assets/music/*.wav`)**, **8 Environment Presets (`assets/environments/*.toml`)**, and **6 Playable Blueprints (`assets/levels/*.toml`)**.
- **Audio Center (`manifold_audio::AudioCenter` & `assets/audio/audio_center.toml`)**:
  - 5 mix buses (`Master`, `Music`, `Ambience`, `Sfx`, `Ui`), dual-deck equal-power crossfading (`play_music`, `set_ambience`), automatic sidechain ducking, adaptive AI-chase tension music (`track_chase_tension_percussion`), and 3D portal-spatialized SFX (`play_sfx_at`). Inspect via `cargo run -p manifold-cli -- audio list`.
- **Level Manager (`manifold_gameplay::LevelManager`, `ManagedGame` & `assets/levels/level_playlist.toml`)**:
  - Manages multi-level campaigns, procedural depth tiers, cross-level `PersistentProgress` & `.toml` save files, instant mid-level checkpoints (`F5`/`F9`), level switching (`F6`/`F7`), live `.toml` hot-reloading (`F8`), and automatic Audio Center soundtrack crossfades. Inspect & validate all levels via `cargo run -p manifold-cli -- levels list` and `cargo run -p manifold-cli -- levels validate`.
- **Portal-Aware 3D Physics (`manifold-physics`)**: Character jumping/gravity/coyote time/prop stepping, dynamic rigid bodies with Möbius chirality flips, swept portal-crossing projectiles, raycast hitboxes, and radial shockwave explosions.
- **Interactive Menus, HUD & Remappable Controls (`manifold-ui`, `manifold-input`)**: Pause Menu, Level Select, live Audio Center & RT Settings sliders, Dialogue boxes, remappable `assets/config/controls.toml`, and `gilrs` gamepad polling.
- **Camera Look Profiles (`PostProfile`)**: `CleanModern` (default FPS/3D), `CinematicFilmic`, `RetroCamcorder` (found-footage VHS), `HighContrastSciFi`.

## 4. Mandatory LLM Verification Loop (Run Before Finishing Any Task!)

Never guess whether your level, custom `.glb` placement, lighting, or shader change looks right. Always run these commands:

1. **Compile & Test Changed Crates**:
   ```bash
   cargo test -p <crate>
   ```
2. **Topological & Walkability Lint**:
   ```bash
   cargo run -p manifold-cli -- validate --blueprint <your_level.toml>
   ```
   Confirm `"errors": []`, `"reachable"` covers playable space, and `"exit_steps"` is finite if exits exist.
3. **CPU vs. GPU Ray-Tracer Parity Check**:
   ```bash
   cargo run -p manifold-cli -- agree --blueprint <your_level.toml>
   ```
4. **Deterministic Scripted Playtest Verification**:
   ```bash
   cargo run -p manifold-cli -- playtest --script assets/playtests/smoke_test.toml
   ```
   Write custom `.toml` playtests to prove jumping, keycard pickups, locked-door rules, explosive barrels, and AI encounters work deterministically (add `capture_shot = "step.png"` to capture mid-playtest GPU frames).
5. **Visual Inspection (2D Map + Ray-Traced Screenshot)**:
   ```bash
   cargo run -p manifold-cli -- map --blueprint <your_level.toml> --out out/verify_map.png
   cargo run -p manifold-cli -- shot --blueprint <your_level.toml> --out out/verify_shot.png
   ```
   Read `out/verify_map.png` and `out/verify_shot.png` with your vision/file-reading tool! If diagnosing lighting or geometry, render `--debug normal`, `--debug albedo`, `--debug diffuse`, or `--debug steps`.

## 5. Multi-Agent Workspace Rules

- Every library crate enforces `#![forbid(unsafe_code)]` (all raw OS/D3D12 NGX FFI is isolated inside `crates/manifold-upscale/src/dlss.rs`).
- Use `manifold_core::Rng` for procedural generation (never non-deterministic OS `rand`) so seeds reproduce identically across Windows, Linux, and macOS Apple Silicon.
- Keep WGSL shaders free of `textureSample` / `dpdx` / `dpdy` inside ray-marching loops (use `textureLoad` or `textureSampleLevel(..., 0.0)`) and maintain at most one state-machine ray-walk loop per entry point so DX12, Vulkan, and Metal compile times stay sub-second.
