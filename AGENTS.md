# AGENTS.md — LLM Agent Guide for Building Games on Manifold Engine

Manifold Engine is built specifically for autonomous LLM agents and multi-agent teams. Read this file before modifying or creating a game.

## 1. Core Mental Model

Manifold replaces a GUI scene editor with **deterministic Rust builders**, **declarative TOML/RON blueprints** (rooms, portals, `[[force_fields]]`, `[[constraints]]`, `[[npcs]]`, branching dialogue trees, quests, `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[[rules]]`, & actor physics), **standard `.glb` / `.wav` / `.png` assets** (836 bundled Starter Content files), and **headless GPU visual, topological & playtest verification**.

### Coordinate & Scale Conventions
- **Right-handed Z-up** inside every cell chart: `+x` East (`0..1`), `+y` North (`0..1`), `+z` Up.
- **Physical Scale**: `1.0` cell unit = `2.0` meters (`CELL_METERS = 2.0`). Default indoor ceiling `CEIL = 1.40` (2.8m); player eye height `EYE = 0.82` (1.64m).
- **Cardinal Edges**: `0 = East (+x)`, `1 = North (+y)`, `2 = West (-x)`, `3 = South (-y)`.
- **Corners**: `0 = SE (1,0)`, `1 = NE (1,1)`, `2 = NW (0,1)`, `3 = SW (0,0)`.
- **glTF 2.0 / `.glb` Models**: Imported from the file's default scene in standard glTF `+Y`-up space and mapped to Manifold `+Z`-up space. A model is centred on X/Y, scaled so its height equals the target height and grounded at `z = 0.0`, using its bounds over the whole animation (a flat model is sized by its largest extent instead). Every animation clip is imported with its name; an `Actor` or `NpcEntity` picks one with `anim_clip` (default: the first). Base-colour textures are sRGB, while `baseColorFactor` and vertex colours are linear (the importer converts them). Per-vertex normals give smooth shading, tiled UVs (`0..N`) repeat correctly, and `alphaMode` `MASK` uses `alphaCutoff` while `BLEND` is cut at 0.5 (there is no translucency). Not supported: skinning (skinned meshes import in their bind pose), morph targets, texture transforms, and normal / occlusion / metallic-roughness textures. Malformed files are rejected with an error, never a crash.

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
     - **Runtime Portals (portal gun)**: in a game, call `session.open_portal((cell_a, edge_a), (cell_b, edge_b), kind)` (or `open_portal_with(.., &PortalStyle::tinted(rgb_a, rgb_b, strength))` to give each mouth its own glowing frame) and `session.close_portal(handle)`; they edit the world, rebake lighting, refresh the GPU cells and wake nearby bodies. `session.portal_target(max_dist)` returns the wall the player is looking at. Underneath, `world.glue_runtime(..)` returns a `GlueHandle` and `world.unglue(handle)` restores the world exactly. Portals sit on vertical cell edges at floor level with the fixed opening sizes of `EdgeKind`; floor and ceiling portals are not possible, and an edge that holds a declared door or exit is refused.
     - **Per-Edge Looks**: `visuals = { wall_mat = "neon_amber", frame_tint = [1.0, 0.43, 0.0], frame_strength = 2.0 }` on a `[[connections]]` or `[[exits]]` entry gives that one wall its own material and its opening a glowing frame, without recolouring the cell's other walls (colours are linear RGB stored coarsely; strength `0..4`, and high strengths tone-map toward white). At runtime use `world.set_edge_visuals(..)`.

## 3. Starter Content Catalog (`assets/` — 836 Files)

Run `cargo run -p manifold-cli -- bake-assets` if `assets/` has not been materialized yet, or inspect `assets/assets.toml` for the complete machine-readable manifest:

- **Universal Asset Forge (`manifold asset` / `manifold make`) — create an asset with one command or an editable TOML recipe.** Every unknown name (template, pattern, preset, mood, theme, mode, role, behaviour, override slot) and every unknown option is an error that lists the valid names; nothing falls back silently. A name that would replace a built-in asset is refused unless you pass `--force`. Add `--dir <assets_dir>` to work on another assets folder, and `--help` after any command for its options:
  - **New 3D `.glb` Model**: `manifold make mesh <slug> --template <prop|npc|vehicle|weapon|tree|crystal|pillar|creature> --color <hex|name> --accent <hex|name>` -> writes editable `assets/recipes/meshes/<slug>.toml` + compiles `assets/meshes/<slug>.glb` (recompiled by `AssetRegistry::load_from_dir` when you edit the TOML). Recipe parts are `box`/`cylinder`/`cone`/`frustum`/`sphere`/`torus`/`crystal`/`pyramid`/`capsule` with `color`, `roughness`, `metallic`, `emissive` and an optional `texture = "path.png"` (each shape has full `0..1` UVs), plus animated nodes; `manifold asset schema mesh` prints every field. The `.glb` it writes is real glTF (nodes, materials, embedded textures, animation clips) and re-imports to the same mesh.
  - **New PBR Material & Seamless Maps**: `manifold make material <slug> --pattern <hex|brick|marble|wood|metal|neon|organic|checker|weave|stone|circuit|water|tiles> --color <c1> --color2 <c2> [--emissive <c>] [--override <builtin_slot>]` -> bakes seamless `256x256` `_albedo.png`, Sobel `_normal.png`, and `_orm.png` (13 pattern names, 10 distinct looks: `neon`=`circuit`, `checker`=`tiles`, `organic`=`stone`; `--scale` is rounded to an even tile count so the maps tile). **A material is drawn in the world only when it overrides one of the 128 built-in slots with `--override`**; without it the maps are written and can be previewed, but no level can reference them yet.
  - **New Audio SFX / Music**: `manifold make sfx <slug> --preset <laser|explosion|jump|chime|footstep|portal|impact|whoosh|voice|ambient>` and `manifold make music <slug> --mood <synthwave|ambient|zen|dungeon|boss|classical|cyber|ocean> --bpm 120` -> writes `.toml` recipe + `.wav` + registers in `audio_center.toml`.
  - **New NPC / Sky / Level**: `manifold make npc <slug> [--role ..] [--behavior idle|follow|patrol|wander|guard|flee|chase|ranged]` (auto-generates an animated custom `.glb` rig if `--mesh` is omitted), `manifold make sky <slug> --mood <sunset|cyberpunk|arctic|zen|volcanic|space|noir|tropical>`, `manifold make level <slug> --mode <euclidean|hybrid|non_euclidean> --theme <scifi|zen|dungeon|physics|marble|arctic|backrooms>` (the level is validated and added to `level_playlist.toml`, so the Level Manager lists it).
  - **1-Command External File Import**: `manifold asset import <file.glb|file.png|file.jpg|file.wav|file.ogg> [--as <slug>] [--override <mat_slot>]` — converts a single PNG/JPG photo (decoded from sRGB) into seamless `256x256` Albedo + Sobel Normal + ORM maps; audio is decoded on import, so an unsupported file fails here rather than playing a beep later.
  - **Instant Studio Preview & Schemas**: `manifold asset preview <slug> [--kind mesh|material] --out out/preview.png`, `manifold asset build`, `manifold asset list [mesh|material|audio|npc|sky|level]`, and `manifold asset schema <mesh|material|sfx|music>`. `bake-assets` rewrites the starter pack but keeps the assets you forged.
- **Drop-In Custom PBR Textures (`assets/textures/custom/`)**: Override a built-in material slot on the GPU by placing `<material_slug>_albedo.png` (and optional `_normal.png` / `_orm.png`) in `assets/textures/custom/`; `AssetRegistry::load_from_dir` loads them into the `256x256` PBR texture array. An optional `<material_slug>.toml` beside them sets an emissive colour and strength, and the ORM map's alpha channel is the emission mask. Each override uses 3 texture layers. Texture arrays hold up to 2,048 layers where the GPU allows, so all 128 slots can be overridden on a GPU with at least 384 layers; on a baseline 256-layer device the first 85 slots are kept and the rest keep their procedural look, with a warning. Mesh textures share the same rule: up to 2,048 layers, and stock content never needs more than 256 (all `256x256`). Set `MANIFOLD_MAX_TEXTURE_LAYERS=256` to test the baseline on a bigger GPU.
- **Declarative Blueprints, Advanced Physics, NPCs, Quests & Event Rules (`assets/levels/*.toml`, `assets/npcs/*.toml`)**: Blueprints support `[[force_fields]]` (`gravity_zone`, `water_buoyancy`, `wind_tunnel`, `vortex_attractor`, `jump_pad`), `[[constraints]]` (`distance_rope`, `spring_damper`, `slider_rail`, `motor_spinner`), `[[npcs]]` (with `role`, `disposition`, `behavior` = `idle`/`wander`/`patrol`/`follow_player`/`guard_post`/`flee`/`chase_hostile`/`ranged`, `waypoints`, `mesh_asset`, `voice_sfx`, `portrait_color`, `quest_id`, branching `[[npcs.dialogue]]` + `[[npcs.dialogue.choices]]`, and an optional `[npcs.tuning]` table: `chase_cells`, `melee_damage`, `attack_interval`, `ranged_range`, `ranged_cooldown`, `projectile_speed`, `projectile_damage`, `projectile_radius`, `projectile_explosion_radius`, `hover`, `hitbox_radius`, `hitbox_height`), `[[lights]]`, `[[triggers]]`, `[[doors]]`, `[actors.physics]`, and `[[rules]]` (actions include `open_door`, `close_door`, `unlock_door`, `give_item`, `start_quest`, `complete_quest`, `set_npc_behavior`, `load_level`, ...).
  - **Blueprints are checked strictly.** An unknown or misspelled key is an error. Ids used by rules, dialogue (`next_node`) and constraints must exist, and ids must be unique. A `[[doors]]` entry must sit on a connected wall and an exit on an unconnected one; a wall carries one connection (except as the target of a `one_way` connection). `compile()` returns an error for all of these; it never panics on bad input.
  - **Heights** given as `z` in `[[lights]]` and `[[force_fields]]`, and `anchor_z` in `[[constraints]]`, are measured from the room's floor.
  - **RON**: blueprints round-trip through `.ron`; inside rule actions write behaviours and dispositions as quoted strings (`behavior: "follow_player"`).
- **200 Built-In Starter `.glb` Meshes** (including 24 articulated animated NPCs & creatures, 16 vehicles & mechs, 16 weapons & gear, plus 144 Sci-Fi, Architectural/Urban, Industrial/Energy, Office/Tavern/Lab/Medical, Fantasy, and Nature/Biome models — inspect `assets/assets.toml` for the full list).
- **128 Built-In PBR Materials (with 384 `256x256` `_albedo.png`, `_normal.png`, `_orm.png` maps; friction, bounce and drag per material live in `manifold-physics`, where about three quarters of the ids have tuned values and the rest use the default)**, **31 Inline Cell Props**, **31 Wall Signs & Decors**, **27 Floor Decals**, and **18 Billboard Sprite Kinds**.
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
- Keep WGSL shaders free of `textureSample` / `dpdx` / `dpdy` inside ray-marching loops (use `textureLoad` or `textureSampleLevel(..., 0.0)`) and maintain at most one state-machine ray-walk loop per entry point so shader compile times stay low: about 0.2 s on Vulkan and about 2 s on DX12 with `dxcompiler.dll` on `PATH` (without it `wgpu` falls back to FXC, which takes about 40 s).
- GPU code and GPU tests need a hardware GPU. With only a software adapter (Microsoft Basic Render Driver, llvmpipe) `create_headless_context` and `manifold_render::request_adapter` return an error, so GPU tests skip and games stop with a message; a software adapter needs minutes per frame. `MANIFOLD_SOFTWARE_GPU=allow` uses a software adapter when there is no hardware GPU and `MANIFOLD_SOFTWARE_GPU=force` uses it always (to reproduce a machine without a GPU).

## 6. Writing Game Logic in Rust

A game is a crate that implements `manifold_gameplay::ManifoldGame` (or wraps a `LevelManager` in `ManagedGame`) and calls `manifold_app::run_game`. `manifold new <slug>` scaffolds one in `games/<slug>`, which is a workspace member (`cargo run -p <slug>`); with `--dir` outside `games/` it writes a standalone crate that points at this checkout. Hooks and APIs a game can use:

- **Per-frame hooks**: `before_step(&mut self, input: &mut PlayerInput, dt)` runs before the simulation and may read or rewrite the input (`PlayerInput::abilities` holds the press edges of `ability_1`..`ability_4`, unbound by default in `controls.toml`; `fire_held` is true while fire is held, for hold-to-fire) and edit the session; `on_tick(&mut self, events, dt)` runs after it; `on_level_loaded(&mut self)` runs after a level is loaded, restored or hot-reloaded. `manifold_app::tick_game` is the one place these are called, in the window and headlessly.
- **World and entities at runtime**: `session.spawn_npc(&NpcSpawnDef)`, `session.refresh_cells(&[cell])` after editing cells (rebakes lighting and re-uploads them), `session.open_portal(..)` / `close_portal(..)`, `session.open_door(..)` / `close_door(..)`, `session.aim_at_player(shooter_pose, muzzle_z, &ShotSpec)` for portal-aware enemy fire, and `assets.add_mesh(..)` / `add_texture_layer(..)` for generated content.
- **Tuning**: `session.particle_budget`, `session.sight_depth` / `sight_max_cells`, `Projectile::explosion_damage`, and per-NPC `NpcEntity` fields (`melee_damage`, `attack_interval`, `chase_cells`, `ranged_*`, `hover`, `hitbox_radius`, `hitbox_height`).
- **HUD**: push `UiCustomElement::{Label, Bar, Counter, Banner}` into `session.hud_custom` (boss bars, score and wave counters, banners; nine anchors), and set `session.status_line_override` to replace the built-in status line.
- **Sound**: `session.play_sfx_at(cell, pos, slug, gain)` plays a clip at a place in the world, panned and attenuated through portals; `session.queued_sfx` stays for flat UI sounds.
- **Death and respawn**: when health reaches 0 from any cause the status becomes `GameOver` and `PlayerCaught` is emitted. A `LevelManager` shows Game Over for `respawn_delay_secs` (2.5 s) and then restores the current level's checkpoint; checkpoints restore the whole level state (doors, items, quests, actors, NPCs, fired rules).
- **Scripted screenshots of your own game**: `manifold_app::run_scripted_shot(&mut game, &opts, frames, |game, frame| { /* stage the scene */ PlayerInput::default() }, path)` steps your game with your hooks and writes a PNG; `--headless-shot <file>` on any game binary is the four-frame version. Never launch a game binary without `--headless-shot` from an automated session: it opens a window and waits for a player.
- **Assets folder**: a game looks for `assets/` in `--assets <dir>`, then `MANIFOLD_ASSETS_DIR`, then the working directory, then upward from the executable, and says on stderr which one it used when it is not the default.
