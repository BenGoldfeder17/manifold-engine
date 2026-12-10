# AGENTS.md — LLM Agent Guide for Building Games on Manifold Engine

Manifold Engine is built specifically for autonomous LLM agents and multi-agent teams. Read this file before modifying or creating a game.

## 1. Core Mental Model

Manifold replaces a GUI scene editor with **deterministic Rust builders**, **declarative TOML/RON blueprints** (rooms, portals, `[[force_fields]]`, `[[constraints]]`, `[[npcs]]`, branching dialogue trees, quests, `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **standard `.glb` / `.wav` / `.png` assets** (836 bundled Starter Content files), and **headless GPU visual, topological & playtest verification**.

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
   - `manifold_core::validate(&world)` checks the embedding: no two cells share a unit column with intersecting floor-to-ceiling spans, chart rotations, offsets and lifts agree around every loop, and there are no mirror flips or one-way portals.

2. **Non-Euclidean / Impossible-Space Games (`GeometryMode::NonEuclidean` or `Hybrid`)**:
   - Glue any edge `(cell_a, edge_a)` to any `(cell_b, edge_b)` using `WorldBuilder::link_ex(a, ea, b, eb, kind, flip, dz)` or `[[connections]]` in a `.toml`/`.ron` blueprint:
     - **Cone Singularities**: Stitch quadrants around a corner and call `builder.pillar(cell, corner)` so the impossible seam is enclosed by a column. `manifold_procgen::non_euclidean::cone_room` picks 5 or 6 sheets; `cone_room_sheets(b, params, n)` builds any count from 3 to 8.
     - **Möbius / Mirror Portals**: Pass `flip = true` to invert left/right chirality when players or rays cross. `GameSession` tracks this for the player, NPCs, bodies and projectiles; if you move things yourself with `try_move`, XOR the returned `Moved.xf.mirror` into `Pose::mirror` and map the heading with `xf.yaw`.
     - **Pocket Dimensions (TARDIS)**: Link a 1x1 exterior doorway into a larger interior (`pocket_kiosk` builds a 5x3 hall).
     - **Endless Ramps**: Combine sloped `Plane::sloped(...)` floors with portal elevation offset `dz` (`endless_ramp`). Sloped floors exist only through `WorldBuilder`; blueprints cannot express slopes.
     - **Hyperbolic Halls**: `hyperbolic_hall` is a fixed 13-cell patch in which five rooms meet at each corner of the central room (it is not an expanding tiling).
     - **One-Way Doors**: `one_way = true` on a `[[connections]]` entry lets bodies walk from → to only. If the target wall has no other connection it links back as a see-through doorway that cannot be walked back through; if it already leads elsewhere, the door behind you leads there.
     - **Runtime Portals (portal gun)**: `world.glue_runtime((cell_a, edge_a), (cell_b, edge_b), kind)` returns a `GlueHandle`; `world.unglue(handle)` restores the world exactly. Both report the cells whose edges changed. Portals sit on vertical cell edges at floor level with the fixed opening sizes of `EdgeKind`; floor and ceiling portals are not possible.

## 3. Starter Content Catalog (`assets/` — 836 Files)

Run `cargo run -p manifold-cli -- bake-assets` if `assets/` has not been materialized yet, or inspect `assets/assets.toml` for the complete machine-readable manifest:

- **Universal Asset Forge (`manifold asset` / `manifold make`) — Create ANY Asset in 1 Command or TOML Recipe**:
  - **New 3D `.glb` Model**: `manifold make mesh <slug> --template <prop|npc|vehicle|weapon|tree|crystal|pillar|creature> --color <hex|name> --accent <hex|name>` -> writes editable `assets/recipes/meshes/<slug>.toml` + compiles `assets/meshes/<slug>.glb` (auto-reloaded by `AssetRegistry::load_from_dir` even if you edit the TOML directly!).
  - **New PBR Material & Seamless Maps**: `manifold make material <slug> --pattern <hex|brick|marble|wood|metal|neon|organic|checker|weave|stone|circuit|water|tiles> --color <c1> --color2 <c2> [--override <builtin_slot>]` -> bakes seamless `256x256` `_albedo.png`, Sobel `_normal.png`, and `_orm.png`.
  - **New Audio SFX / Music**: `manifold make sfx <slug> --preset <laser|explosion|jump|chime|footstep|portal|impact|whoosh|voice|ambient>` and `manifold make music <slug> --mood <synthwave|ambient|zen|dungeon|boss|classical|cyber|ocean> --bpm 120` -> writes `.toml` recipe + `.wav` + registers in `audio_center.toml`.
  - **New NPC / Sky / Level**: `manifold make npc <slug>` (auto-generates an animated custom `.glb` rig if `--mesh` is omitted!), `manifold make sky <slug> --mood <sunset|cyberpunk|arctic|zen|volcanic|space|noir|tropical>`, `manifold make level <slug> --mode <euclidean|hybrid|non_euclidean> --theme <scifi|zen|dungeon|physics|marble|arctic|backrooms>`.
  - **1-Command External File Import**: `manifold asset import <file.glb|file.png|file.jpg|file.wav|file.ogg> [--as <slug>] [--override <mat_slot>]` — automatically converts any single PNG/JPG photo into seamless `256x256` Albedo + Sobel Normal + ORM maps!
  - **Instant Studio Preview & Schemas**: `manifold asset preview <slug> [--kind mesh|material] --out out/preview.png`, `manifold asset build`, and `manifold asset schema <mesh|material|sfx|music>`.
- **Drop-In Custom PBR Textures (`assets/textures/custom/`)**: Override any built-in material ID (`0..127`) on the GPU by placing `<material_slug>_albedo.png` (and optional `_normal.png` / `_orm.png`) in `assets/textures/custom/`. `AssetRegistry::load_from_dir` automatically loads them into the GPU `256x256` PBR texture array!
- **Declarative Blueprints, Advanced Physics, NPCs, Quests & Event Rules (`assets/levels/*.toml`, `assets/npcs/*.toml`)**: Blueprints support `[[force_fields]]` (`gravity_zone`, `water_buoyancy`, `wind_tunnel`, `vortex_attractor`, `jump_pad`), `[[constraints]]` (`distance_rope`, `spring_damper`, `slider_rail`, `motor_spinner`), `[[npcs]]` (with `role`, `disposition`, `behavior`, `waypoints`, `mesh_asset`, `voice_sfx`, `portrait_color`, `quest_id`, and branching `[[npcs.dialogue]]` + `[[npcs.dialogue.choices]]`), `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[actors.physics]`, and `[[rules]]`.
- **200 Built-In Starter `.glb` Meshes** (including 24 articulated animated NPCs & creatures, 16 vehicles & mechs, 16 weapons & gear, plus 144 Sci-Fi, Architectural/Urban, Industrial/Energy, Office/Tavern/Lab/Medical, Fantasy, and Nature/Biome models — inspect `assets/assets.toml` for the full list).
- **128 Built-In PBR Materials (with 384 `256x256` `_albedo.png`, `_normal.png`, `_orm.png` maps & per-material physics friction/restitution/drag)**, **32 Inline Cell Props**, **32 Wall Signs & Decors**, **28 Floor Decals**, and **18 Billboard Sprite Kinds**.
- **48 Spatial `.wav` Audio, Physics Foley & NPC Voice Clips (`assets/audio/*.wav`)**, **16 Stereo `.wav` Music Tracks (`assets/music/*.wav`)**, **20 Environment Presets (`assets/environments/*.toml`)**, **20 Reusable NPC Templates (`assets/npcs/*.toml`)**, and **10 Playable Blueprints (`assets/levels/*.toml`, including `physics_proving_grounds.toml`, `zen_garden_sanctuary.toml`, `nexus_citadel_hub.toml` & `arctic_anomaly_observatory.toml`)**.
- **Glassmorphic GUI, Codex & Controls (`manifold-ui`, `manifold-input`)**: Alpha-blended rounded glass HUD with compass strip, portal-aware radar minimap, branching NPC dialogue with procedural portraits & `[1..4]`/mouse choices, Quest Journal & NPC Codex (`Tab`), 10-world Level Manager, draggable Audio Center & RT Settings sliders, Controls & Asset Inspector, remappable `assets/config/controls.toml`, and `gilrs` gamepad polling. Inspect headlessly via `manifold shot --ui-screen <hud|dialogue|pause|codex|codex-npcs|levels|settings|controls> --talk-npc <id>`.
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
   cargo run -p manifold-cli -- playtest --script assets/playtests/npc_quest_playtest.toml
   cargo run -p manifold-cli -- playtest --script assets/playtests/physics_proving_playtest.toml
   ```
   Write custom `.toml` playtests to prove jumping, jump pads, buoyancy pools, constraints, keycard pickups, locked-door rules, explosive barrels, and AI encounters work deterministically (add `capture_shot = "step.png"` to capture mid-playtest GPU frames). `manifold playtest --schema` prints every key a script may contain; a misspelled or unknown key is an error, not a silent pass. A playtest runs the engine's built-in gameplay on one blueprint; to script a game crate's own Rust logic and screenshot it, use `manifold_app::run_scripted_shot` (section 6).
5. **Visual Inspection (2D Map + Ray-Traced Screenshot)**:
   ```bash
   cargo run -p manifold-cli -- map --blueprint <your_level.toml> --out out/verify_map.png
   cargo run -p manifold-cli -- shot --blueprint <your_level.toml> --out out/verify_shot.png
   ```
   Read `out/verify_map.png` and `out/verify_shot.png` with your vision/file-reading tool! If diagnosing lighting or geometry, render `--debug normal`, `--debug albedo`, `--debug diffuse`, or `--debug steps`.

## 5. Multi-Agent Workspace Rules

- Every library crate enforces `#![forbid(unsafe_code)]`, except `manifold-upscale`, which denies unsafe code everywhere but its `dlss` module (the D3D12/NGX FFI, compiled only when the DLSS SDK is present).
- Use `manifold_core::Rng` for procedural generation (never non-deterministic OS `rand`) and never iterate a `HashMap` where order reaches the simulation, so a seed and a playtest script replay identically on one machine. Results are not guaranteed bit-identical across operating systems, because the simulation uses the platform's `sin`/`cos`/`atan2`.
- Keep WGSL shaders free of `textureSample` / `dpdx` / `dpdy` inside ray-marching loops (use `textureLoad` or `textureSampleLevel(..., 0.0)`) and maintain at most one state-machine ray-walk loop per entry point so DX12, Vulkan, and Metal compile times stay sub-second.
