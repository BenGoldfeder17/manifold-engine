# Upgrading from the engine at commit 7176291

This guide is for a game developer whose game compiled and ran against the engine at commit
`7176291` (the last commit before pull request 175) and who now updates to the release that
contains pull request 175 and the review fixes that followed it. For each item it says what
changed, how you will notice, and what to do. Everything here is checked against the code of this
release; where the pull request's own description says something else, the code is right.

How to read it:

1. [Code that no longer compiles](#1-code-that-no-longer-compiles). Read it first and fix the
   errors `cargo build` reports with it open.
2. [Things that look, sound or behave differently](#2-things-that-look-sound-or-behave-differently).
   Each item is marked **all games** when a game that changed nothing sees it, or **opt-in** when
   only a game that uses the new feature, setting or file key does.
3. [Files and formats](#3-files-and-formats).
4. [Known limits](#4-known-limits).
5. [For contributors](#5-for-contributors).

The API lists below were produced by comparing the public items of every library crate of the
workspace (`manifold-core`, `-procgen`, `-light`, `-assets`, `-physics`, `-ui`, `-input`,
`-upscale`, `-render`, `-audio`, `-gameplay`, `-app`; `manifold-cli` is a binary and has no
library API) with rustdoc's JSON output, including `#[doc(hidden)]` items: at `7176291` against
the final tree of this release (sections 1.1 to 1.6) and at `9ae7320` against it (1.7). They are complete for the public API: no public function, method, trait
item or trait implementation was removed or changed its signature (see 1.6), and one enum gained
variants (1.1).

---

## 1. Code that no longer compiles

### 1.1 `GameEvent` gained two variants

`manifold_gameplay::GameEvent` is not `#[non_exhaustive]` and gained:

- `PlayerDamaged { player: usize, amount: f32, health: f32, source: String, from: Option<(CellId, [f32; 2])> }`
  (every hit that takes health from a player, including the engine's own damage from NPCs,
  projectiles, explosions and falls),
- `NpcBlocked { npc_id: String, body_id: BodyId, actor_id: Option<String>, cell: CellId, pos: [f32; 2] }`
  (only for bodies that set `blocks_npcs`).

**You notice:** `error[E0004]: non-exhaustive patterns: PlayerDamaged { .. } and NpcBlocked { .. } not covered`
in every `match` on a `GameEvent` without a `_` arm.
**Do:** add an arm for each, or `_ => {}`. `PlayerDamaged` also arrives for damage your game
never caused, so a game that counts hits or plays its own hurt sound will now see events it did
not see before (see 2.6).

Every other public enum of the engine is unchanged (variants, order and `#[non_exhaustive]`):
this was checked for all public enums, not only the ones the pull request names.
(`manifold_audio::GAME_EVENT_SOUND_NAMES` gained `"player_damaged"` and `"npc_blocked"`, so a
palette or score may now name them; that is not a break.)

### 1.2 Structs without `Default` that gained public fields: every literal breaks

A struct literal `T { a, b, c }` must name every public field. These types had no `Default`
before and still have none, so a literal of one cannot be saved by `..Default::default()`. Use the
named constructor, or a struct update from an existing value (`T { new_field: .., ..existing }`).

| Type | New public fields (value that keeps the old behaviour) | What to do |
|---|---|---|
| `manifold_core::gpu::GpuCell` (GPU record, 208 to 224 bytes) | `water: [u32; 4]` (`[0; 4]` = no water) | Build with `GpuCell::zeroed()` (`bytemuck::Zeroable`) and set fields, or use `manifold_core::gpu::pack_cell`. |
| `manifold_assets::bvh::GpuMeshInst` (GPU record, 96 to 112 bytes) | `extra: [u32; 4]` (`[0; 4]` = untinted, opaque; words 1 to 3 must stay 0) | `GpuMeshInst::zeroed()` then set fields, or add `extra: [0; 4]`. |
| `manifold_assets::MeshAsset` | `sizing_bounds: MeshBounds` (`MeshBounds::Animation`) and a `#[doc(hidden)]` `sized_stamp: u64` | Build code-made meshes with `MeshAsset::builder(id)` (new, accepts all texture sizes, clips and a skin). To keep a literal, add `sizing_bounds: MeshBounds::Animation` and `sized_stamp: 0`; `add_mesh` then sees a mesh whose clips it did not measure and rebuilds its rest BVH with a warning (`needs_refresh`). Struct update from a built mesh (`..mesh.clone()`) avoids both. |
| `manifold_assets::realism_kit::gltf_writer::KitMaterial` | `diffuse_transmission: Option<f32>` (`None`) | `KitMaterial::new(name)` gives a neutral white dielectric; set fields on it or write `..KitMaterial::new(name)`. |
| `manifold_audio::AudioCenterStatus` (what `AudioCenter::status()` returns) | `loaded_pcm_bytes: usize` (0), `compressed_clips: usize` (0), `limiter: OutputLimiter` (`Tanh`) | Read it from `status()`; do not build it. A copy loaded from old JSON gets the three defaults. |
| `manifold_physics::RigidBody` | `blocks_npcs: bool` (`false`) | Use `RigidBody::dynamic_prop(..)` or `RigidBody::static_hitbox(..)`, then set the field. |
| `manifold_gameplay::Actor` | `tint: [f32; 3]` (`[1.0; 3]`), `opacity: f32` (`1.0`), `emits_light: bool` (`true`), `view_model_parent: Option<ViewModelAttach>` (`None`) | `Actor { ..Actor::from_spawn_def(&def) }`, the pattern AGENTS.md already shows. |
| `manifold_gameplay::npc::NpcEntity` | `tint` (`[1.0; 3]`), `opacity` (`1.0`), `blocked_by: Option<BodyId>` (`None`), `blocked_secs: f32` (0.0), `blocked_event_timer: f32` (0.0) | `NpcEntity::from_spawn_def(&def)`. |
| `manifold_render::realism_demo::DemoRunReport` (output of `run_demo_suite`) | `failed_parts: Vec<FailedPart>` (empty) | Read it; do not build it. |

For these nine types no `Default` is added in this release: each needs data the engine cannot
invent (a shape, a spawn definition, a name, a sample rate, a mesh) or is an internal GPU record.

Types that cannot be built by a literal outside their crate (they have private fields or are
`#[non_exhaustive]`) gained fields too, but break nothing: `CharacterController`
(`battery_drain`, `battery_drains`), `GameSession`, `SessionAudio` (`ambient_hum`),
`MaterialOverride`, `MaterialImport`, `SurfaceLayout`, `FrameBuildStats`.

### 1.3 Structs that gained `Default` in this release: the literal still breaks, `..Default::default()` fixes it

These four had no `Default` at `7176291`. They have one now, so adding `..Default::default()` to
an existing literal makes it compile and keeps compiling when fields are added later.

| Type | New public fields | Value of the new fields in `Default` |
|---|---|---|
| `manifold_core::world::DynamicLightDef` | `units`, `shape`, `half_size`, `axis_u`, `axis_v`, `two_sided`, `casts_shadow`, `profile_id` | `LightUnits::Stylised`, `LightShape::Point`, `[0.0; 2]`, `[0.0; 3]`, `[0.0; 3]`, `false`, **`true`**, `0`. The whole default is a white stylised point light of intensity 1 and radius 3 in cell 0. |
| `manifold_core::blueprint::BlueprintLightDef` | `units`, `shape`, `source_radius`, `half_size`, `two_sided`, `casts_shadow` | `Stylised`, `Point`, `0.0`, `[0.0; 2]`, `false`, **`true`**. The whole default is a white stylised point light in the middle of room `""`. |
| `manifold_assets::forge::MeshPartRecipe` | `rings`, `caps`, `smooth`, `rotation`, `rotation_quat`, `pivot`, `points`, `double_sided` | `None`, `None`, `false`, `None`, `None`, `None`, empty, `false`. The whole default is a box on `root` with the TOML defaults. |
| `manifold_assets::forge::MeshNodeRecipe` | `rotation`, `rotation_quat`, `scale` | `None`, `None`, `None`. The whole default is an unnamed node under `root` at the origin. |

`DynamicLightDef` also has the constructors `point`, `candela` and `lumens`; prefer them.
These are the only types that gained `Default` in this release. A `Default` for each of the nine
types in 1.2 was considered and refused for the reason given there.

### 1.4 Structs that already had `Default` and gained public fields

A literal that names every field and has no `..Default::default()` stops compiling
("missing fields"), and so does an exhaustive destructuring pattern. **Do:** add
`..Default::default()` (or `..T::default()`) at the end of the literal; the new fields then take
the values below, which keep the old behaviour. `AGENTS.md` already advised this form for most of
them.

| Type | New public fields and their default |
|---|---|
| `manifold_app::AppOptions` | `dynamic_resolution` (`DynamicResolution::default()`), `export_audio: Option<PathBuf>` (`None`), `shot_frames: u32` (4), `shot_supersample: u32` (1), `headless_frame_timing: HeadlessFrameTiming` (`Fixed`) |
| `manifold_app::ScriptedShotStats` | `frame_timings: Vec<ShotFrameTimings>` (empty), `gpu_timing_supported: bool` (false) |
| `manifold_assets::forge::MeshRecipe` | `clips: Vec<MeshClipRecipe>` (empty) |
| `manifold_assets::gltf_mesh::PartSurface` | `double_sided`, `vertex_colors`, `line` (all `false`) |
| `manifold_assets::mesh_material::MeshMaterial` | `casts_shadow` (`true`), `visible_to_secondary` (`true`), `emits_light` (`true`). Note that `MeshMaterial::default().metallic` also changed, see 2.3. |
| `manifold_assets::starter::CustomSlotMeta` | `anti_tiling` (0.0), `scroll` (`[0.0; 2]`), `macro_hue` (0.0), `triplanar` (false) |
| `manifold_assets::starter::MeshManifestEntry` | `lods` (empty), `shadow_proxy` (`None`), `secondary_proxy` (`None`), `ordered_bvh` (`None`) |
| `manifold_assets::starter::MeshMaterialKeys` | `translucency`, `casts_shadow`, `secondary`, `emits_light` (all `None`) |
| `manifold_assets::starter::MeshPlacement` | `emits_light` (`true`), `tint` (`[1.0; 3]`), `opacity` (`1.0`) |
| `manifold_core::blueprint::BlueprintActorDef` | `emits_light` (`true`) |
| `manifold_core::world::ActorPhysicsDef` | `blocks_npcs: Option<bool>` (`None`) |
| `manifold_core::world::ActorSpawnDef` | `emits_light` (`true`) |
| `manifold_core::world::Cell` | `floor_splat: Option<FloorSplat>` (`None`), `water: Option<WaterSurface>` (`None`) |
| `manifold_core::world::HeightFog` | `density: Option<f32>` (`None`: physical fog uses the level's `fog_density`) |
| `manifold_core::world::SkySettings` | `moon`, `night`, `clouds` (all off). Note that `SkySettings::default().sun_intensity` also changed, see 2.1. |
| `manifold_gameplay::ExtraMesh` | `mesh: Option<MeshHandle>` (`None`), `emits_light` (`true`), `clip: Option<u32>` (`None`), `cull_distance` (0.0 = never culled), `lod` (`true`), `tint` (`[1.0; 3]`), `opacity` (`1.0`) |
| `manifold_gameplay::FrameStats` | `shading: ShadingModel` (`Stylised`) |
| `manifold_render::DynamicLightInput` | `stylised_intensity: f32` (0.0) |
| `manifold_render::FlashlightState` | `color: [f32; 3]` (`[1.0, 0.94, 0.82]`), `candela: f32` (2000.0). See 2.2. |
| `manifold_render::RenderConfig` | `physical: PhysicalOptions` (default), `fog_shafts: bool` (**`true`**, see 2.1), `view_range: f32` (0.0 = engine default), `sun_shadow_reach: f32` (0.0 = 96 cells), `rcas_sharpness_explicit: bool` (`false`: the sharpening follows the shading model, see 2.9) |
| `manifold_render::reference::scene::RefCellWorldUv` | `macro_hue` (0.0), `anti_tiling` (0.0), `triplanar` (false) |
| `manifold_ui::UiRenderContext` | `hurt_alpha: f32` (0.0), `hurt_angle: Option<f32>` (`None`) |

`manifold_render::probes::ProbeBatchPlan` (a `#[doc(hidden)]` engine-internal type) also gained
`warming: bool` (false) and has `Default`.

### 1.5 Constants and bit layouts that changed

These compile, but code that copies their values, or builds GPU data by hand, gives wrong results.

| Item | Old | New | Who is affected |
|---|---|---|---|
| `manifold_assets::TRI_MATERIAL_MASK` | `0xFFF` (12 bits) | `0x3FF` (10 bits) | Code that packs or reads the material id in `GpuMeshTri::material` (bits 16 and up). The id space is the 1,024-entry table (id 0 is "none", so 1,023 usable); a compile-time assert guards it. |
| `GpuMeshTri::material` flag bits | bits 26 and 27 were the top of the material id; bit 29 `TRI_FLAG_HASHED_ALPHA` was reserved and unused | bit 26 `TRI_FLAG_NO_SHADOW`, 27 `TRI_FLAG_NO_SECONDARY`, 30 `TRI_FLAG_DOUBLE_SIDED`, 31 `TRI_FLAG_VERTEX_COLOR`; `TRI_FLAG_LINE` is bit 29 (the same bit as `TRI_FLAG_HASHED_ALPHA`) | Hand-built triangles that used those bits for their own purpose. |
| `manifold_assets::INST_RAY_MASK_BITS` | `INST_FLAG_NO_SHADOW \| SHADOW_ONLY \| NO_SECONDARY` (0x70) | also `INST_FLAG_NO_PRIMARY` (bit 12), 0x1070 | Code that masks the ray bits of `GpuMeshInst::meta[2]`. Bits 13 (`INST_FLAG_ORDERED_BVH`) and 14 (`INST_FLAG_CLIPPED_BVH`) are also taken now. |
| `manifold_assets::LARGE_MESH_TEXTURE_LAYERS` | 64 | 256 | See 2.3 (texture array capacity and memory). |
| `manifold_render::atmosphere::MULTI_SCATTERING_LUT_SIZE` | `(32, 32)` | `(64, 32)` | Code that allocates or uploads the multiple-scattering table. |
| `manifold_app::APP_FLAGS`, `manifold_assets::forge::MESH_SHAPES` | | gained entries (`--upscale`, `--sharpness`, `--shot-frames`, `--shot-supersample`, `--export-audio`, `--headless-timing`; `wire`, `line`) | Code that checks a flag or shape name against the list. |

**GPU record sizes.** `GpuCell` is 224 bytes (was 208) and `GpuMeshInst` is 112 bytes (was 96). The
engine's own shaders and buffers use the new sizes. Code that uploads these records with its own
stride, or reads them in its own WGSL, must use the new layout (`water` and `extra` are
appended). No other public GPU record changed a field or its size.

### 1.6 Verified: what did not change

- No public function, method, associated constant or type alias was removed, renamed or given a
  different signature (rustdoc comparison over all library crates, `#[doc(hidden)]` items
  included). `register_clip` only gained a `mut` on its argument.
- The traits `ManifoldGame` and `KitSink` have the same items, and no public trait or derive
  implementation (`Clone`, `Copy`, `PartialEq`, `Default`, `Serialize`, ...) was lost by any type.
- `manifold_render::LightShape` and `LightUnits` moved to `manifold_core::world` and are
  re-exported from `manifold_render`, so both paths name the same types, with the same variants,
  derives and defaults.
- `manifold new` scaffolds (`templates/`) still compile unchanged.

### 1.7 If you already built against the merge of pull request 175 (commit 9ae7320)

These APIs were added by pull request 175, so they cannot break code written against
`7176291`. The review fixes changed them afterwards:

- `MeshAsset::refresh`, `add_animation`, `add_animations` and `set_animations` now return
  `Result` (`Result<(), String>`, `Result<usize, String>`, `Result<Range<usize>, String>` and
  `Result<(), String>`). They return `Err` and leave the mesh unchanged for a hand-written skin
  that does not line up with the mesh, where they used to panic. `.unwrap()` or `?` them. Dropping
  the result of `refresh` or `set_animations` only warns (`unused_must_use`).
  `MeshBuilder::add_animation` is unchanged.
- `MeshAsset::validate` (and so `add_mesh`) accepts a skin with fewer `parts` entries than the
  mesh has parts again (a part without an entry is posed by its node, as before pull request
  175); a skin with more entries is still refused. `with_skin` and `MeshBuilder::build` still
  require exactly one entry per part.
- `SoundRegistration::channels` is 1 for a stereo clip whose channels are identical (how it is
  stored).
- `MeshAsset::needs_refresh` also notices changed key values.
- `manifold_render::test_support` (a `#[doc(hidden)]` test-helper module) gained `REQUIRE_GPU_ENV`,
  `require_gpu`, `require_gpu_from_value`, `gpu_unavailable_decision`, `gpu_unavailable`,
  `skip_unsupported`, `NO_GPU_MESSAGES`, `cli_stderr_means_no_gpu`, `cli_stderr_means_no_physical`
  and `cli_failure_is_skip`.
- `RenderConfig` gained the public field `rcas_sharpness_explicit: bool` (default `false`,
  `#[serde(default)]`, so saved settings load unchanged) and the methods
  `set_rcas_sharpness(&mut self, f32)` and `with_rcas_sharpness(self, f32)`; a
  `RenderConfig { .. }` literal written without `..Default::default()` needs the field (it is in
  the table in 1.4). `RenderConfig::for_shading`, `default_rcas_sharpness` and
  `effective_rcas_sharpness` keep their signatures.
- `Renderer::fog_shafts_pipeline_ready()` is a new `#[doc(hidden)]` method (a test hook). A
  private function in `manifold-app` also changed. Neither can break code.

---

## 2. Things that look, sound or behave differently

Each item gives the old behaviour, the new behaviour and how to get the old one back where there
is a way. **All games** = a game that changed nothing sees it. **Opt-in** = only a game that uses
the new feature, key or setting sees it.

**What a game that changed nothing will see**, each item explained below: a dimmer default
stylised sun (2.1), blurrier stylised reflections (2.1), sky instead of fog grey at the edge of
stylised open-sky views (2.1), rays and sight lines that stop at lower sky lids (2.1), floor
instead of riser in small terrain wedges (2.1), physical frames with auto exposure and the
photographic look (2.1), bluer physical twilight (2.1), fog light shafts (2.1), sky-map
reflections at `Low` (2.1), a dimmer flashlight (2.2), darker lit sides of translucent sheets
(2.2), a matte default `MeshMaterial` (2.3), shared and reused material-table entries (2.3),
a bigger 1024 texture array (2.3), new grass and leaf textures (2.3), new triangle counts and
order for recipe shapes (2.3), a red hurt arc on every hit (2.6), exact body ray hits (2.6), no
luminaire hum (2.7), single-channel mono clips (2.7), compressed long Ogg beds (2.7),
resampler output that is not bit-identical (2.7), trimmed Ogg clip lengths (2.7), and stricter
mesh checks (2.3, 3.2).

### 2.1 Rendering defaults

- **Default stylised sun is dimmer (all games that build a world in Rust, or use a blueprint
  with no `[sky]` table).** `SkySettings::default().sun_intensity` is 2.0 (was 2.6), so the
  sun-to-shade contrast is about 23 % lower; `SkySettings::soft_daylight()` is softer still.
  Shipped levels and starter blueprints set their own value and are unchanged. In physical
  shading with `SkyModel::Gradient`, `sun_intensity` also scales the dome halo and the sky light
  used for ambient light and reflections, so a Rust-built physical world with the default sky is
  slightly dimmer too. Three sky-less environment presets (`abyssal_dungeon`,
  `liminal_fluorescent`, `warm_tavern_hearth`) were re-baked at 2.0 with no visible effect.
  **Old look:** `sky.sun_intensity = 2.6` (`SkySettings::NOON_SUN_INTENSITY`).
- **Stylised reflections blur with roughness (all games, stylised shading, the default `High`
  ray quality).** A surface with roughness 0.04 to 0.72 (or gloss of 0.06 and more) now reflects
  through a lobe about 6 times wider, and above roughness 0.35 the reflection is up to 50 %
  dimmer, so a glossy floor at roughness 0.3 shows a blurred, dimmer reflection where it showed
  a near mirror. Roughness 0.04 or less is still an exact mirror. There is no switch; lower the
  roughness of surfaces that should mirror.
- **Stylised rays that run out of range show sky, not fog colour (all games, stylised shading,
  open-sky levels).** A level or rising primary, reflection or GI ray that runs out of range in a
  cell open to the sky now shows sky, as physical shading does, so the grey arc over wide
  valleys is gone. Under a sky lid more than 12 cells above the floor, stylised GI now gathers
  sky light from rising rays, so open-sky floors under high lids are brighter. Level and falling
  run-outs, and run-outs under a roof, are still painted in the fog colour. `RenderConfig::view_range`
  (cells, 0 = default 60 stylised / 160 physical, at least 8, cannot be raised) shortens the
  range; in a foggy open-sky level a short range replaces distant wall tops and hills by clear
  sky (sky gets no fog), so give the fog colour and the sky's `horizon_color` one colour or keep
  the default.
- **A ray that rises at or above a lower sky lid ends in sky at once (all games with open-sky
  cells and lids, which includes every terrain level).** Sight lines (`clear_line`, NPC
  sight), `cast_ray`, projectiles and follow-camera booms that rise past a lower lid now stop at
  it, including a ray that starts above its own cell's lid (a hilltop camera built with
  `set_floor_heights` under a flat lid sees only sky in every upward direction, and the
  third-person boom shrinks to the eye there). A lid that slopes down along a ray (made with
  `set_ceil_heights`) also stops level and falling rays. There is no switch: keep each lid above
  whatever must be seen or hit from below it, usually one flat plane above the highest hill and
  the tallest mesh.
- **Small wedges between twisted terrain cells are floor, not riser (all games with
  `set_floor_heights` terrain).** A wedge of up to 0.25 cells across an open two-way edge whose
  floors agree at the midpoint is drawn and lit as the floor of the cell the ray enters, and
  `march` / `cast_ray` return `Surf::Floor` there (normal up) where they returned `Surf::Riser`,
  at a point up to 0.25 below the floor plane. This also applies to a hand-built ramp that slopes
  along a shared edge next to a flat cell: its steps of up to 0.25 cells draw as floor. Real
  steps and taller wedges are risers; walking physics is unchanged.
- **Physical frames start from automatic exposure and the photographic look (all games that use
  physical shading through the app or CLI).** Frames drawn by `manifold-app` and `manifold-cli`
  start from automatic exposure with EV100 limits 2 to 16 (was fixed EV100 9) and the photographic
  look (AgX tone mapping, physical bloom) unless the game set its own, and the sharpening default
  follows the shading model. Untouched physical scenes no longer blow out. Physical benchmark
  timings now include auto exposure, so they are not comparable with older ones. **Old look:**
  `session.physical_post_defaults = false` draws physical frames with `session.post` exactly as
  it is. Code that drives a `Renderer` directly (not through the app or CLI) still gets fixed
  EV100 9, with a one-time warning that names the fix.
- **Physical twilight is bluer and dims smoothly (all games, physical shading).** Between -8 and
  -10 degrees the land is lit blue (about 0.41 : 0.44 : 1 at -8 degrees) instead of violet and the
  light falls about 2.5 to 3 times per degree instead of about 20 times in two degrees. A low sun
  is slightly less red (about 12 % at 5 degrees) but still orange. A physical `Gradient` dome now
  dims to nearly black below the horizon: a game that keeps `SkyModel::Gradient` in physical
  shading with the sun set, and counts on `zenith_color` for night light, now gets a dark dome.
- **Fog light shafts are on by default (all games, physical shading).** A physical frame whose
  fog has a sun glow now shadows that glow where the camera sees it, so haze in the shade of
  walls and trees stops glowing and shafts form. The pass runs only when all of these hold:
  physical shading, `RenderConfig::fog_shafts` (default `true`), ray quality `High` or `Ultra`,
  no debug view, an enabled sky, a fog density above 0 (`sky.height_fog.density`, else the
  level's `fog_density`), `height_fog.phase_g` not 0, and a direct light (the sun, or the moon
  once it has taken over) with lux above 0 that is more than 0.01 above the horizon (about
  0.57 degrees). It costs about 1 to 2.6 ms at 1280x720 and fog in shade renders darker. The glow
  seen in reflections and indirect light is still unshadowed. Because nothing about the fog is
  known when the physical renderer is prepared, the shaft shader is built then, for every
  physical renderer with `fog_shafts` on at `High` or `Ultra` (not for stylised ones), so the
  first fog frame does not stall: this adds about 40 ms to `prepare_physical` with a warm driver
  cache and about 1.0 s once with a cold one (measured at 256x144, High), and shows in
  `compile_times.physical_*`. Pictures are identical either way. **Old look and old start-up
  time:** `config.fog_shafts = false`, which a game without fog may as well set.
- **Glass and smooth surfaces under open sky at `RayQuality::Low` (all games, physical shading,
  `--quality low` or reflections off).** They now reflect the prefiltered sky map along the
  mirror direction (smooth floors, water materials and metal change colour and brightness toward
  the sky), and glass there mixes probe light toward the sky instead of adding the two. It cannot
  see what stands between the surface and the sky. **Old look:**
  `config.physical.sky_reflection = Some(false)`.
- **Rough glass no longer sparkles (all games with `transmission` glass above roughness 0.05).**
  Between roughness 0.06 and 0.6 glass frosts toward the probes' light, and at 0.6 or more (or
  below quality `High`) it reflects probe light where it reflected nothing; steady from frame
  to frame. True rough refraction is not available.
- **Dynamic resolution settles instead of hunting (all games run with `--target-fps`).** It now
  decides every 1.5 s (was 0.5 s) with hysteresis: it lowers the traced height by 15 % when the
  frame rate is more than 10 % under the target, raises it by 10 % only after 4 s within 5 % of
  the target, and does not try a height that proved too slow for 15 s (longer each time). Steps
  are much rarer but each still restarts the temporal history. Every number is in
  `AppOptions::dynamic_resolution` (`DynamicResolution`), also for games that run
  `DynamicResolutionController` themselves.
- **`--quality medium` exists (opt-in).** It is `RayQuality::High` with
  `config.physical.near_field_gi = Some(false)` (reflections without near-field GI). There is no
  `RayQuality::Medium` variant. `High` still traces both.
- **Headless shots report timing (all games using headless shots).** Scripted and headless
  shots report the CPU split and per-pass GPU timings for every frame, `--headless-shot` prints a
  two-line summary, and `fps` is no longer a constant 60 (`--headless-timing measured|<ms>`
  chooses a measured or simulated frame time; the default 4-frame shot never changes the
  height).
- **Posing and frame statistics.** `FrameBuildStats` counts node-animated poses in
  `poses_refit` / `poses_rebuilt` instead of `poses_rigid`, and has `poses_reused`.
  `GBufferReadback::instances` has a different order in cells that hold 12 or more mesh instances
  (they get a per-cell instance BVH). `set_pose_threads` values above 8 act as 8. Frame contents
  are byte-identical regardless of thread count.

### 2.2 Physical shading, flashlight and light units

- **The physical flashlight is far dimmer (all games, physical shading).** The default is
  2,000 cd, a handheld LED torch (was about 94,000 cd, a car's high beam). The third-person spot
  went from about 30,000 cd (2.2 stylised units at 13,659.84 cd per unit) to 2,000 cd. The
  pull request says the third-person spot now casts shadows; it already did, only the intensity
  changed. `FlashlightState` has `color` (default `[1.0, 0.94, 0.82]`, in both shading models) and
  `candela`. Stylised frames look the same: the third-person spot's colour converts back to
  exactly the old `[1.0, 0.972, 0.914]`. **Old look:** `session.flashlight.candela = 94_000.0`.
  `session.flashlight_mode` can make the flashlight a shadowed handheld spot.
- **A mesh that glows lights the scene unless it opts out (opt-in for the opt-out).**
  `emits_light = false` on a placement, actor, extra mesh, blueprint actor or material (or in
  `assets.toml`) keeps the glow for the camera and sharp reflections but lights nothing.
  The default is `true`, the old behaviour.
- **Dynamic lights near the first-person hands no longer burn the view model out (all games,
  physical shading).** View models are lit as if every dynamic light and the flashlight were at
  least 0.75 cells (1.5 m) away.
- **View models get probe ambient and specular light (all games with a view model, physical
  shading).** Held tools gain ambient and specular light from the probes around the camera, so
  they look lit and glossier than before (no fill light is added: under a dark sky a held tool is
  as dark as the scene, and a view model still casts no shadow). A view model can be attached to another
  (`Actor::view_model_parent`, `ViewModelAttach`), opt-in.
- **Spot lights in lumens keep the candela of the unspotted light (opt-in).** A
  `LightUnits::Lumens` light divides its flux by the divisor of its shape whatever the cone
  (4 pi lm per cd for a point or sphere, pi for a one-sided rectangle or disc, 2 pi for a
  two-sided one), so narrowing the cone keeps the beam as bright and drops the light outside it:
  the beam carries only part of the stated lumens (the "masked point light" convention of
  Filament and Unreal; this is a documented convention, not a change from 7176291). The shader
  ramps a spot with cone cosine `c` up from `c` to `c2 = min(c + 0.12, 0.999)`, smoothly in the
  cosine. Far from the source a point or sphere spot's beam carries `(2 - c - c2) / 4` of its
  lumens, so a beam of flux `F` needs `F / (pi (2 - c - c2))` cd, which is
  `F / (2 pi (0.94 - c))` for `c` up to 0.879 (use `LightUnits::Candela` with that value). For a
  rectangle or disc spot, with `k = 1 - c2^2 + (c2 - c)(c + 0.7 (c2 - c))`, the beam carries `k`
  of the lumens (`k / 2` two-sided) and a beam of flux `F` needs `F / (pi k)` cd.
- **Stacked transmissive cards are seen through (all games with glass or flame cards).** Up to
  six stacked thin panes or flame cards are seen through in physical shading, each tinting what
  is behind it and adding its own glow; before, everything behind the first card was drawn
  opaque, which turned flames white.
- **Rough transmissive glass shadows take per-vertex colour (all games that use vertex-coloured
  glass).** A physical glass shadow of a vertex-coloured pane is coloured per vertex (was one flat
  colour per triangle).
- **Glowing meshes are fitted with a light by a rule that only adds lights (all games with
  glowing meshes, physical shading; the pull request's "crossed or double-sided flame cards
  now always light the scene" is not exactly what the code does).** Every mesh placement with
  triangles brighter than `EMISSIVE_MESH_THRESHOLD_NITS` is fitted with one sphere light unless
  it is judged a hollow enclosure (a sphere light at the centre of a furnace lining would light
  its cavity twice). The judgement:
  1. The faces vote by their winding, as in the pull request: each glowing triangle votes the
     cosine between its normal and its offset from the flux centre, weighted by its light, and a
     mean below -0.25 means hollow. This vote is unchanged from the previous release.
  2. A hollow verdict stands only if the faces that voted inward block more than half of the
     directions from the centre. One flat face never does.
  3. For a shape too small to hold a standing player (its circumscribing radius about the
     centre below `emissive_room_min_radius()`, 0.494 cells: the smallest sphere round the
     character's collision cylinder), a hollow verdict is checked again with its double-sided
     faces left out. If the single-sided faces alone do not say hollow, or there are none, the
     shape gets its light. The size is the mesh's own after import sizing, not a placement's
     `scale`.

  **Guarantee: against the previous release this can only add a light, never remove one.**
  Both repairs only turn a hollow verdict into a light, so a mesh the winding vote lights is
  always lit; the engine's furnace energy tests give identical values.
  - Gain a light: crossed flame cards over an ember quad facing up, at any size; and small
    (below 0.494 cells) double-sided shapes authored facing inward: rings, A-frames and teepees
    of flame cards (separate or welded), a double-sided ember quad under cards, small closed
    shells, domes, open boxes and tori wound inward (a bulb exported with flipped normals).
  - Lose a light: nothing.
  - Unchanged: every room-sized emitter (linings, panel rooms, large shells, the furnaces),
    every single-sided shell, double-sided shells wound outward.
  - Limits. A **large** fire of double-sided cards authored facing inward stays unlit: wind its
    cards outward. A **small** double-sided inward niche set into a wall now gets a light, which
    lights what is in front of it; set `emits_light = false` on it to turn that off. A
    **room-sized closed double-sided shell of mixed winding** (some faces in, some out, which
    does not show on a double-sided material) keeps its sphere light, which lights its cavity a
    second time: recalculate its normals (outward for an object, inward for a room lining) or set
    `emits_light = false`.
  - Extraction costs a little more for an emitter the vote calls hollow: about 1.8 to 2 ms per
    fit at 50,000 triangles for the enclosure check (a small emitter also pays a second pass over
    its triangles); every other emitter costs what it did.
- **`CpuMeshHit::albedo`** (the result of `cpu_ray_mesh_in_cell*` and `cpu_ray_view_model*`) is
  the interpolated per-vertex colour for vertex-coloured triangles (was the triangle's flat mean
  colour). `manifold shot --cpu` does not draw meshes, so it never showed the difference.
- **Translucent sheets keep their energy (all games with `translucency` above 0, which includes
  the realism kit's foliage; physical shading).** The lit side now reflects `1 - translucency` of
  the light on it for direct light (sun, local lights, flashlight), sky and bounce light,
  reflections and probe specular alike, and the far side receives the `translucency` share, as
  the CPU reference integrator always did. The realism kit's leaves (0.35) are 0.65 times as
  bright on their lit side (a front-lit tree crown measures 0.63 of its old luminance, a back-lit
  one 0.87), and a sheet at translucency 1 reflects nothing. Bounce light from foliage drops a
  little. Light that comes through a sheet with a base colour below white leaves as
  `base * translucency * E / pi` everywhere; before, lamp and probe light through a sheet was
  `kd * base` (about 9 % less for a dielectric), so the far side under lamps or sky is about 9 %
  brighter. Local-light sampling gives the far side the share `translucency` of the samples
  (was `translucency / 2`): unbiased either way, only the noise differs. The pull request says
  existing foliage gets slightly brighter from behind; it gets brighter from behind and darker on
  its lit side. Stylised shading is unchanged.
- **Subsurface materials look different (opt-in: `subsurface = skin | wax | marble`).**
  `SubsurfaceClass` now softens diffuse light in physical shading (it was a silent no-op).
- **Per-triangle roughness, metallic and emission are replaced by the material (all games with
  code-built mesh materials).** A mesh material in the GPU table replaces the triangles' own
  values in every shading path, and reflections and bounce light now follow the same rule
  (before they used the triangles' values). Use `MeshMaterial::with_surface(roughness, metallic)`.

### 2.3 Materials and meshes

- **`MeshMaterial::default()` is a matte dielectric (all games that build `MeshMaterial` in
  code).** `metallic` is 0.0 (was 1.0). Imported glTF files are unaffected. An ORM-map material
  started from `..MeshMaterial::default()` now multiplies the ORM map's metallic channel by 0 and
  draws as a dielectric. **Old default:** `MeshMaterial::gltf_default()` or `metallic: 1.0`.
- **Material table sharing (all games that edit `mesh_materials[id]` in place).** Identical mesh
  materials share one entry of the 1,023-entry table across meshes, and a mesh replaced with
  `add_mesh(.., true)` gives its entries back, so editing `mesh_materials[id]` in place affects
  every mesh that shares the entry, and ids are reused after a replace. Replacing a split group
  by fewer chunks (or by one mesh of the group's id) now removes the old chunks from the
  registry (`mesh("x__3")` is `None`) and frees their entries; a chunk that comes back takes the
  index it had, so `AssetRegistry::meshes()` does not grow over reloads.
- **The 1024 texture array holds 256 layers (all games with more than 64 large textures).**
  `LARGE_MESH_TEXTURE_LAYERS` is 256 (was 64), up to 288 with `set_large_texture_capacity`. A
  game with more than 64 `1024x1024` layers used to see layers 65 and up demoted to 256x256; they
  now stay at 1024, so they are sharper and the array can grow from about 341 MiB to about
  1.37 GiB (about 2.5 GiB peak while it grows). A full array still falls back to 256x256 with a
  warning that names the setter; `assets.set_texture_overflow(TextureOverflow::Error)` or
  `try_add_large_texture_layer` make it an error instead. `add_*_texture_layer_of_kind` also
  obeys `TextureOverflow::Error`. **Old limit:** `assets.set_large_texture_capacity(64)`.
- **Game material ids 128 to 254 are never metallic unless their override says so (all games
  with game materials).** They no longer take material 127's procedural metallic; an override
  without an ORM map is roughness 0.8, metallic 0. Output is unchanged for the built-in slots.
- **Built-in `grass_turf` (29) and `autumn_leaves` (123) look natural (all games that use them).**
  `grass_turf` is a muted olive turf with dry patches and `autumn_leaves` is brown leaf litter
  with a few amber leaves; ids and slugs are unchanged and the files `assets/materials/*.toml`
  and `assets/textures/*.png` (and the website copies) were replaced. **Old look:** override the
  slot with your own maps.
- **Kit surface and rock albedo no longer bake in ambient occlusion (opt-in: the realism kit).**
  It stays in ORM.r, so crevices are no longer darkened twice and kit albedo bytes differ.
- **Material overrides warn when a world-UV-only field is ignored (all games that set
  `macro_strength`, `anti_tiling` or `macro_hue` on a slot without `world_uv`).** The call still
  succeeds, and `AssetRegistry::warnings` gains `material slot N: macro_strength needs world_uv
  and is ignored` for each. A test that asserts `warnings` is empty after such a call fails.
- **Per-vertex colours reach the GPU (all games with `COLOR_0` meshes).** glTF `COLOR_0` that
  cannot be baked into the base colour used to be averaged per triangle and is now drawn per
  vertex (7 bits per channel; triangles with vertex tangents or textured cut-outs keep one flat
  colour). A part that uses `add_tri_colors` and `add_indexed_tri` together draws the indexed
  triangles in their own colour (they get vertices of their own at `finish`).
- **Recipes and `PartBuilder` shapes (all games with mesh recipes).**
  - A misspelled or unknown key anywhere in a mesh recipe is a parse error that lists the valid
    keys (it was ignored). A non-positive or non-finite radius or height, a negative `radius_top`,
    a non-finite coordinate, `anim_duration` or `anim_amplitude`, or a box with no surface is an
    error that names the part.
  - Shapes use far fewer triangles, in a different order (real cone and crystal tips, `n - 2`
    cap triangles, a smallest sphere of 6 triangles), so triangle counts, ids and BVH shapes
    change. Flat-shaded output of `PartBuilder` calls is byte-identical.
  - `wire` and `line` parts follow `rotation`, and a node with a negative scale (a mirror) now
    faces outward in recipes, code-built meshes and imported .glb files (skinned parts are not
    corrected).
  - `smooth = true` does not shade `crystal`, `diamond`, `octahedron` or `pyramid` smooth (it did
    before; the docs always said they stay faceted).
  - `smooth_normals` merges slightly more: corners within the tolerance on either side of a grid
    boundary are merged. The engine's own primitives are unchanged.
- **Code-built meshes with NaN or infinite data are rejected (all games that build meshes in
  code).** `add_mesh`, `add_mesh_group` and `MeshBuilder::build` reject non-finite vertex data,
  node transforms and clip keys with an error that names the mesh, part and vertex, and leave
  the registry unchanged. `.glb` files get such values replaced and listed in the import report
  (see 3.2).
- **Instance cut-out and tint (opt-in).** `tint` and `opacity` on `ExtraMesh`, `Actor`,
  `NpcEntity` and `MeshPlacement` are new; opacity below 1 is a stochastic cut-out that TSR
  blends, not alpha blending. A placement's tint multiplies the base colour texture included;
  the product is clamped after the texture (the reference integrator now does the same, so a tint
  above 1 on a textured mesh is brighter there than before).
- **Ray masks (all games that set `RayMask` fields by hand).** The bits are independent now.
  `{primary: false, shadow: true, secondary: true}` is seen by reflections and GI (it used to act
  as shadow-only: use `RayMask::SHADOW_ONLY`), and `{primary: false, shadow: false, secondary:
  true}` used to place nothing and is now a visible reflection-and-GI stand-in
  (`RayMask::SECONDARY_ONLY`); `RayMask::any()` includes `secondary`. A placement with a
  secondary proxy is never an area light.
- **Thin geometry (opt-in).** `LineBuilder` and the `line` recipe
  shape build wires that stay at least a pixel wide and fade by coverage.
- **Alpha-card meshes use an ordered BVH (all games with alpha-card meshes such as tree
  crowns).** They take 8 to 16 times their BVH nodes (capped by a node budget), a ray through
  the transparent margin of a card skips it, and the picture should not change. **Old way:**
  `ordered_bvh = false` in `assets.toml`.
- **Culling and LOD (opt-in).** `ExtraMesh::cull_distance` (0.0 = always drawn) and a mesh's
  `lods` chain are measured from the view's camera through portals. `ExtraMesh::lod` is `true` by
  default, but a mesh without a LOD chain is unchanged.

### 2.4 Lights, sky and fog

- **Dynamic lights.** `DynamicLightDef` takes physical units (`LightUnits::Candela` or
  `Lumens`), a source shape and size, axes, a shadow switch and a profile. The defaults are the
  old behaviour (stylised units, point, shadowed). Light files saved before still load.
- **Physical sky.** A physical sky now prints a one-time note, also in `Renderer::sky_notes()` and
  `manifold validate --physical`, for each stylised-only sky or fog value a level set without its
  physical counterpart (for example a dim stylised "moon" that would otherwise be a 100,000 lux
  sun); `SkySettings` gains lux constants, `lux_from_stylised` and `with_physical_from_stylised`
  (opt-in). A game that sets `sky.height_fog.density` (to any value, on or off) is no longer
  told that `fog_color` is ignored, so `manifold validate --physical` and
  `Renderer::sky_notes()` drop that note for such levels (a game that supports both shading
  models sets both sets of values once and leaves them).
- **Moon, stars, clouds, backdrop, environment map (opt-in).** `sky.moon`, `sky.night`,
  `sky.clouds`, `session.set_backdrop`, `session.sky_backdrop`, `session.sky_environment`.
  Cloud coverage 0 (the default) renders exactly the old sky. `replace_world` keeps the backdrop,
  a `LevelManager` level load starts without one, and checkpoints do not save it. Stylised
  shading ignores backdrop and environment map.
- **The physical sky rebuilds on a worker thread in windows (all games with a window).**
  `SkyUpdate::Background` (set by `manifold-app` for every window view) makes a moving sun cost
  about 4 ms a frame instead of about 35 ms; the frame that swaps in a new sky costs about 3 ms
  more. Headless shots and tests stay `Blocking` and deterministic. With any moon or night layer
  on, every change of `sun_illuminance_lux` forces a full rebuild, so a lux animation in
  blocking mode costs the full build per frame.
- **Physical sun shadow reach.** `RenderConfig::sun_shadow_reach` (0 = 96 cells, 4 to 96) is new
  (opt-in); shortening it loses the shadows of occluders farther than the reach.
- **The CPU reference sun follows the renderer's rules (opt-in: code and tests that use the
  reference integrator, `ref_sun_from_settings` and `ref_sun_from_sky_frame`).** The reference
  now takes the light the renderer takes: the moon takes the direct light when the sun is at or
  below `z = 0.01` (0.573 degrees) or gives no light (before, only below the horizon), and the
  light is dimmed by cloud cover as the renderer dims it; a sun or moon at or below `z = 0.01`
  is `None` (before it was returned although the light shaders drop it); the angular radius is
  clamped to `1e-4..=0.2` for the physical sun and the moon and to `1e-4..=0.5` for the gradient
  sun (before `0.1` everywhere, and `RefSun::validate` now accepts `(0, 0.5]`), so a pose whose
  sun radius is above 0.1 no longer makes `ref_scene_from_pose*` return an error: the radius is
  clamped and a warning is added; a negative or non-finite lux is the default lux (before: no
  sun); a zero or non-finite physical `sun_dir` is the default direction (before: straight up
  for zero). No expected value or tolerance of an existing reference test changed.

### 2.5 Terrain and water

- **Splat border noise moved (opt-in, but changes every level that already paints floor
  splats).** The border noise of a splat layer of material `m` is seeded by `m` (was by layer slot,
  0 or 1) so that a material meets itself across a cell edge. Border positions in the noisy band
  shift in every cell that has a corner layer; `floor_material_weights` and `floor_material_at`
  follow. Cells with floor blends, line layers, `floor_mat`-only cells and `noise = 0` splats are
  unchanged, and no packed data or saved file changes.
- **New terrain tools (opt-in).** `paint_floor_splat`, `paint_floor_strip`, height blending,
  `set_ceil_heights`, per-cell water (`Cell::water`, `set_water`), `match_wall_mats_to_floor`,
  triplanar world-UV overrides (`triplanar`), anti-tiling, scroll and macro hue. Material
  overrides gain these fields with all off, so existing slots render exactly as before.
  `OverrideCache` and `set_material_override_cached` are new (see 3.3).

### 2.6 Rays, physics and gameplay

- **Engine damage emits `PlayerDamaged` and draws a hurt arc (all games).** Every hit that takes
  health (NPC melee, projectiles, explosions, falls, the `damage_player` rule action) emits
  `GameEvent::PlayerDamaged`, sets `hurt_flash()` and `hurt_direction()` and makes the built-in
  HUD draw a red arc round the screen centre toward the source for 0.45 s. NaN or non-positive
  damage from engine sources is ignored instead of zeroing health. **Old HUD:**
  `session.hurt_feedback = false`. The sound-event name `player_damaged` can be given a sound in
  a palette.
- **Body ray hits are exact (all games with physics bodies).** A box is hit as its turned shape,
  cylinders and spheres as themselves, including bodies that reach over a cell edge or through a
  portal. Plain `cast_ray` builds a body index per call (about 27 us per ray with 3,600 bodies,
  up from 2.5 us); for many rays per frame build one `BodyIndex` and use `cast_ray_with`
  (about 2 to 6 us).
- **One-way links and overwritten links: bodies in a folded room are not met from the query
  cell (all games with such links, or with bodies that reach beyond one cell round a corner
  with more than four cells).** A room that a one-way link folds onto the query cell no longer
  gives ghost hits: rays, projectiles, prop kicks, the third-person aim, `overlap_*`,
  `any_overlap_circle`, `push_out_circle`, `nav_blocker` and `GameSession::find_path`, and the
  player's body tests (stand on, push out, shove) and the NPC push-out, leave such bodies out.
  Nothing changes in levels whose links all lead back when no body reaches beyond one cell.
- **`find_path` treats bodies that block NPCs as obstacles (all games that call `find_path`).**
  A grid move is used only if the agent's straight walk along it passes `try_move` with
  `blocked` false at every sub-step, tested inside the search, so a small agent is routed round a
  thin wall. Near obstacles paths can be longer, or `None` or partial where every way crossed an
  obstacle; with `|_, _| false` results are otherwise unchanged. The legs from `start` to the
  first grid node and from the last node to `goal` are tested only at the node.
- **NPCs stop at bodies that set `blocks_npcs` (opt-in; default off).** `NpcBlocked` and
  `npc.blocked_by` name the body; NPC path-finding, sight and melee reach still ignore bodies.
- **`death_ends_game` and the battery (opt-in).** `death_ends_game` resets to
  `true` on a level load or `replace_world`; `battery_drains = true` with a drain rate that is not
  finite and positive no longer switches the flashlight off at an empty battery (it behaves like
  `battery_drains = false`); a level load restores the battery defaults.
- **`replace_world` keeps the sky backdrop** (as it keeps `sky_environment`); a `LevelManager`
  level load starts without one.

### 2.7 Audio

- **The luminaire hum is off (all games).** The synthesized 60/120/240 Hz hum no longer plays.
  **Old sound:** `session.audio.ambient_hum = AmbientHum::Auto` (0.012 with a sky, 0.045
  without) or `AmbientHum::Level(g)` (0 to 0.2). A `LevelManager` game sets it in
  `on_level_loaded`, because each loaded level is a new session. Offline renders of an
  `AudioCenter` no longer contain it unless asked for.
- **Mono clips store one channel (all games that read `AudioClip` fields).** A mono clip
  (`from_mono`, a one-channel file, or a stereo clip with identical channels passed to
  `register_clip` or `register_sound`) has an **empty** `samples_right`. Code that indexes it
  panics; code that takes `min(left.len(), right.len())` silently gets an empty clip. Use
  `right()`, `len_frames()`, `channels()` and `is_mono()`.
- **Long Ogg beds stay compressed (all games with `.ogg` files of 10 s or more under
  `assets/`).** They are decoded while they play (`VorbisClip`), so loading is faster and memory
  smaller. The decoding happens on the audio callback: one block decode of a 44.1 kHz mono bed
  allocates about 620 times and adds 0.15 to 0.25 ms, and 8 compressed beds started together take
  2.3 to 2.5 ms in the buffer where they cross a block edge (16 beds 3.4 to 4.2 ms, against under
  0.25 ms decoded). A compressed clip can keep up to 182 decoded blocks (about 6 MB in stereo)
  while that many places play it at once, and its setup header holds 130 to 370 KB per link that
  `memory_bytes` does not count. **Do:** with small device buffers, or many stems that play in
  sync, decode the stems once instead (`decode_ogg` and `register_sound_with`), or keep each file
  under 10 s.
- **Resampled playback is not bit-identical (all games).** Clips are resampled with a 4-point
  Hermite read at or below their native step and a windowed-sinc low-pass when pitched up or when
  the clip's rate is above the device's, instead of linear interpolation. Aliases are strongly
  reduced; tones above about 11 kHz on a 44.1 kHz device are rolled off when pitched up, and a
  48 kHz clip on a 44.1 kHz device takes the sinc path at pitch 1 (-1.2 dB at 15 kHz, -4.8 dB at
  19 kHz). Pitched-up voices cost about 2 to 3 times a plain read; a step above 4 (up to 6) uses
  up to 48 taps (1.5 times the cost; steps of 4 and below are bit-identical to the first
  version).
- **`decode_ogg` trims every clip to the stream's final granule (all games with Ogg).** Clips
  that used to carry junk samples past the end are shorter, loops wrap without a click, and the
  lead-in frames of a stream whose first page holds more frames than its granule are dropped. A
  game no longer needs its own granule trim. A first-page granule of 2^63 or more is ignored
  (it panicked in debug builds and wrapped silently in release builds).
- **Damaged Ogg files load (all games with damaged Ogg).** An unreadable or empty Vorbis packet
  is skipped as libvorbis does (a warning, in `AudioCenter::load_warnings` and
  `manifold audio list`/`validate`), where the whole file failed; a broken page keeps the audio
  before it. A file with more than 8 unreadable packets and more than a quarter of its audio
  packets is still an error.
- **Previews leave the centre alone.** `preview_wav` and `render_preview_wav` render on a private
  copy: they no longer change the centre's hum, clock or playing sounds.
- **`SoundRegistration::channels`, new registration calls (opt-in).** `register_sound_with` and
  `SoundOptions` set a sound's gain, pitch variance and rolloff and return `Err` with a reason;
  `session.sound_registrations()` lists what was registered. The limiter default is still tanh
  (unchanged bit for bit); `set_limiter(OutputLimiter::Knee | Clip)` switches it.
- **Sound-event names.** A palette or score may name `player_damaged` and `npc_blocked`; a
  palette event that picks a sound under another name needs `play_sound_event_at_range` to get a
  longer range.

### 2.8 Asset loading and importing

- **`fbm2_periodic_xy` is finite for non-finite input (opt-in: the realism kit's noise).**
  `value_noise2_periodic_xy`, and so `fbm2_periodic_xy`, treat a NaN or infinite coordinate as 0
  like the other new noises (it returned NaN before).
- **Imported `.glb` with bad values (all games that import glTF).** Non-finite vertex attributes,
  node transforms and animation key values are replaced and reported in the import report (a
  non-finite key value takes the previous key's value, the identity for the first key; a
  CUBICSPLINE tangent becomes zero; a non-finite position of a vertex no triangle uses becomes 0;
  a position a triangle uses still refuses the file). Before, a non-finite key value loaded and
  broke later or was refused at `add_mesh`.
- **Posed meshes cost less (all games with animated meshes).** Animated meshes are posed once per
  vertex, node-animated meshes refit their BVH, a pose unchanged for two builds is reused and
  `session.recycle_visual_entities` lets the next build allocate nothing (`run_game`, headless
  shots and the CLI already do this). Mesh sizes are unchanged bit for bit; measuring now poses
  vertex positions only.
- **`add_mesh` after hand-edited clips (opt-in).** A mesh whose clips were pushed by hand now
  gets its rest BVH rebuilt with a warning; `needs_refresh()` reports it and `refresh()` /
  `add_animation(s)` / `set_animations` repair it. `needs_refresh` also notices changed key
  values (but not skin weights, joints, nodes or parts).

### 2.9 Command line and tools

- **Game binaries (`AppOptions::from_env_args`).** New flags: `--upscale`, `--sharpness`,
  `--shot-frames`, `--shot-supersample` (native-resolution or supersampled headless stills),
  `--export-audio <dir>` (no window: write the sounds the game registers from code as WAVs plus a
  manifest; only sounds registered within the first 4 headless frames are exported
  automatically, later ones with `export_game_audio` or `export_sounds`) and
  `--headless-timing measured|<ms>`. `--quality medium` is new (see 2.1). `--target-fps` decides
  every 1.5 s. The `AGENTS.md` list of command-line flags now names every entry of `APP_FLAGS`
  (`--shading`, `--simulate` and `--headless-timing` were missing from it).
- **`--sharpness` is kept exactly as given (all games that pass it; also `manifold shot`).**
  `--sharpness <v>` (in the app and in `manifold shot`) calls the new
  `RenderConfig::set_rcas_sharpness`, which sets `rcas_sharpness_explicit`: the value is then
  the one every frame uses, on either shading model, at any value (`0.45` and `0.15` too), and
  `set_shading` leaves it alone, so `--sharpness 0.15 --shading stylised` and
  `--shading stylised --sharpness 0.15` agree (the first gave 0.45 before, because 0.15 equals
  the physical default and was read as "not set"; `--sharpness 0.45 --shading physical` gave
  0.15). Without the flag, sharpening follows the model: 0.45 stylised, 0.15 physical, as before.
  A game that assigns `config.rcas_sharpness` directly sees no change: the value is used as
  given, except that a physical frame reads exactly 0.45 as "not set" and uses 0.15; call
  `set_rcas_sharpness` / `with_rcas_sharpness` for a value that must be kept. A game that
  switches models by assigning `config.shading` in `adjust_render_config` gets the new model's
  default when it leaves the sharpness alone.
- **`manifold` CLI.** `manifold audio list|preview|validate|score|timeline` take `--dir` once per
  folder (`--dir games/<slug>/assets --dir assets --dir games/<slug>/out/game_audio`);
  `manifold realism-demo --strict` exits non-zero only for failures that are new or worse than
  the recorded known ones (the demo still fails 3 of its 16 checks on the reference machine);
  `manifold validate --physical` prints the sky notes; `manifold shot` gains `--upscale`,
  `--sharpness`, `--shot-frames` and `--shot-supersample`.
- **Realism-demo report.** `DemoRunReport::failed_parts` lists each missed measurement with its
  value, limit and reason; known failures print as `FAIL (known)`.

---

## 3. Files and formats

### 3.1 What still loads unchanged

Every new field of a type that is read from a file has a serde default, so these load as before
(the new keys are all optional; checked for every field added to a `Deserialize` type):

- level blueprints (TOML, including `[[lights]]`, `[[actors]]` and `[actors.physics]`), the
  `.ron` and `.json` worlds written by `World::to_ron_string` / `to_json_string`
  (`Cell`, `SkySettings`, `HeightFog`, `DynamicLightDef`, `ActorSpawnDef` ...), saved light files
  (`DynamicLightDef` units, shapes and profile default to the old stylised point light),
  serialized `RigidBody` data (`blocks_npcs` is `false`), serialized `AudioCenterStatus`,
  `RenderConfig`, `assets.toml` (material keys, `lods`, proxies, `ordered_bvh`, `triplanar`,
  ...) and the side-car material files.
- The other direction (a file written by this release, read by the old engine) is not
  guaranteed: a blueprint that uses a new key is refused where the type has
  `deny_unknown_fields`, and types without it (worlds, `DynamicLightDef`, `RigidBody`) are read
  with the new keys silently ignored. Most new keys are written only when they differ from the
  default, but `DynamicLightDef` (and `RigidBody`, `RenderConfig`) write theirs always.

### 3.2 What is stricter now

- **Mesh recipes** (`MeshRecipe`, `MeshPartRecipe`, `MeshNodeRecipe`) reject unknown keys
  (`deny_unknown_fields`) with an error that lists the valid keys, and reject non-positive or
  non-finite sizes (see 2.3). This is the only new `deny_unknown_fields` on a type an existing
  file can have; the new recipe-animation and audio-export manifest types are new.
- **Ogg Vorbis files.** A header that declares more than its packet holds, codebooks larger than
  any encoder writes (more than 262,144 entries or 256 dimensions in one, 2^20 entries or 2^23
  vector values in all, a codeword longer than 32 bits, a codebook of 0 dimensions) or more than
  65,536 comments is refused with an error (it used to abort the process while loading; in a
  later link of a chained file it stops the decode there). A packet that makes the decoder panic
  is caught and skipped as damage, and a compressed clip whose decode panics while it plays goes
  silent for good. Catching needs unwinding: a game built with `panic = "abort"` still aborts, and
  the process's panic hook still prints a line per caught panic. No real file within the caps is
  affected (the six real files tested are at least 30 times below every cap).
- **Imported `.glb`.** See 2.8: bad values are replaced and listed, not refused, except a
  position a triangle uses.
- **Code-built meshes.** See 2.3: non-finite data is refused.
- **Material overrides.** `macro_strength`, `anti_tiling` and `macro_hue` outside `[0, 1]`, a
  `scroll` that is not finite or beyond +-8 (`MAX_OVERRIDE_SCROLL`), and `triplanar` without
  `world_uv` are errors (the registry is unchanged).

### 3.3 Caches and generated files that are rebuilt

- **The override cache** (`OverrideCache`, `*.mfo`, format version 2) is new; damaged or
  old-format files are rebuilt automatically. It writes and deletes only `*.mfo` and `*.tmp` under
  its cache directory (`.cache/` is in `.gitignore`). Nothing from `7176291` is read.
- **`bake-assets`** rewrites the starter textures (`grass_turf`, `autumn_leaves`: albedo, normal
  and ORM, in `assets/textures` and `website/public/starter/textures`). Copies of the old PNGs
  in your game are not updated.
- **`PbrSet::save_dir`** deletes stale normal, ORM and height PNGs in its target folder and
  writes a small `pbr_set.toml` next to them.
- **`--export-audio`** writes WAVs and a manifest (`registered_sounds/sounds.toml`) under the
  folder you give.
- **Cargo.lock** gains `rayon-core` 1.13.0 (the persistent posing pool, at most 7 threads named
  `manifold-pose-N`) with `crossbeam-deque` and `crossbeam-epoch`; `ogg` becomes a direct
  dependency of `manifold-audio`; `bytemuck` gains `extern_crate_alloc`. All are registry
  crates; no git or path dependency was added. Build with `--locked` to check your own lock file.

---

## 4. Known limits

Limits the pull request documented and ones the follow-up round documented instead of fixing.
Each gives the advice the engine's documentation gives.

### 4.1 Rendering and shading

- **DX12 without `dxcompiler.dll` (already on `7176291`).** Under `BackendPreference::Auto` a
  Windows machine can get a DX12 adapter whose FXC compiler rejects the lighting shader
  (`error X3511: unable to unroll loop`) in stylised and physical shading. Vulkan is unaffected.
  Put `dxcompiler.dll` on `PATH` or choose `--backend vulkan`.
- **The realism demo fails 3 of its 16 checks on the reference machine (checks 3, 4 and 5; 7
  and 8 at full settings).** They are recorded as known with their values and limits;
  `realism-demo --strict` fails only on new or worse failures.
- **Subsurface classes gain energy on a large flat surface lit at a grazing angle.** The soft
  curve moves light from where the surface faces the light to the terminator, and balances
  exactly over a sphere or under even light, but a flat plate under a sun 10 degrees up (white
  wax) sends out about twice the light it receives (peak response 2.7 for skin red, 3.9 for wax
  red, 2.2 for marble red). Use `skin`, `wax` and `marble` on rounded forms, not large flat
  surfaces at grazing light. Capping the response at the cosine would keep 86 to 95 % of the
  brightness and remove the soft terminator.
- **Glowing meshes: large inward double-sided fires and room-sized mixed-winding shells (#111).**
  A large fire of double-sided flame cards authored facing inward stays unlit (wind its cards
  outward), and a room-sized closed double-sided shell of mixed winding keeps a sphere light that
  lights its cavity a second time (recalculate its normals or set `emits_light = false`); see 2.2.
- **No rough refraction (#157), no water refraction (#131), no decals on meshes (#158).**
  Reflections in deep water seen at grazing angles are shifted; swimming needs a
  `water_buoyancy` force field. An object above the surface seen from below gets no tint.
- **Cells are still single planes (#126).** Only wedges of up to 0.25 cells are drawn as floor;
  walking physics is unchanged.
- **Three splat materials can leave a seam (#100).** A cell holds three materials (`floor_mat`
  plus two corner layers, or one corner layer and a line). When a third is painted, each cell
  drops the lighter of its two layers by its own corner weights, so neighbouring cells can drop
  different materials, and a dropped material that still has weight on the shared edge ends
  there in a visible seam along the cell grid. Keep to two painted materials per cell where
  borders must be seamless. `floor_material_at` and `floor_material_weights` match the screen to
  float rounding, not exactly.
- **Opacity below 1 is a stochastic cut-out, not alpha blending (#97)**, and there is no
  per-instance texture swap. Impostors are authored LOD levels, not baked.
- **`view_range` and sky lids.** Shortening the range in an open-sky level replaces distant
  walls, hills and trees by clear sky (see 2.1); a point above its cell's lid sees sky in every
  upward direction. Cull and LOD distances flood at most 16,384 cells breadth-first by portal
  steps (about 70 cells' radius in an open grid); entries beyond count as out of range (culled,
  or drawn at the last LOD level). Keep distances below that, or cull by your own measure with
  `cull_distance: 0.0`.
- **Per-material ray bits are read from the mesh's own materials**, so editing
  `mesh_materials[id].casts_shadow` at runtime has no effect. A placement with a secondary
  proxy is never an area light.
- **Vertex colours are stored at 7 bits per channel**, and triangles with vertex tangents or
  textured cut-outs keep one flat colour. The stylised secondary path reads the flat colour of a
  vertex-coloured transmissive triangle.
- **The sun disc and the CPU reference.** The physical sky shader draws the sun disc whenever
  the sun is enabled, whatever its height, while the light shaders drop a direct light at or
  below `z = 0.01` (0.573 degrees); the CPU reference treats such a sun as absent for both
  light and disc. The effect is limited to a sun lower than 0.573 degrees and was not measured
  against the GPU.

### 4.2 Physics, navigation and gameplay

- **A body that pokes through a one-way door is missed from the near side.** A cell that a
  one-way link folds onto the query cell is left out whole (see 2.6). A body in the room behind
  the arrival side of a one-way door that pokes through that door is therefore not met by a
  player or NPC still on the near side, whose body reaches over the door, only once they are
  through it. A ray from the near side still hits it inside the folded room. Meeting it from
  the near side needs the body clipped at the door edge, which is new contact geometry. Keep such
  bodies further from the door than their own reach.
- **Corners with more or fewer than four cells.** Two cells the same number of steps out can
  share a square beside the corner (both are kept), and a cell that only touches the corner can
  be left out. Positions across such a corner were already approximate.
- **Floods outside the query code still see ghosts in one-way levels:** the carry spring,
  triggers and explosions use `manifold_core::topo::unfold` directly.
- **`find_path` end legs.** The first and last legs of a path are tested only at the node, so an
  agent standing against an obstacle can still leave. `None` means no way of walkable moves
  exists.
- **Bodies are still stopped at an `open_boundary` edge**; stylised shading ignores the
  backdrop; `manifold shot` cannot show one.

### 4.3 Meshes

- **Rest-pose sizing is not written on glTF export.** A mesh sized with
  `MeshBuilder::rest_pose_bounds()` and a clip that leaves the rest box re-imports sized over the
  animation, so its scale and grounding differ from the mesh you exported. After re-importing, set
  `sizing_bounds` again and call `refresh()`.
- **`needs_refresh` does not notice edited skin weights or joints, nodes or parts.** Call
  `refresh()` after changing them by hand. `add_mesh` of a mesh whose skin has fewer entries than
  it has parts is accepted without a warning.
- **Alpha-card BVHs have a node budget**; `set_ordered_bvh` costs eight times the mesh's BVH
  nodes for an ordered copy and sixteen for the default clipped layout.

### 4.4 Audio

- **Compressed audio is decoded on the audio callback.** See 2.7 for the cost. Moving the decode
  to another thread is not done. With small device buffers, or many stems that play in sync,
  decode the stems once instead (`decode_ogg` and `register_sound_with`), or keep each file under
  10 s.
- **Setup-header memory** of a compressed clip (130 to 370 KB per link) is not in
  `memory_bytes`.
- **The resampler's kernel is full length up to a step of 6** (48 taps); above that (a clip rate
  well above the device's, for example 96 kHz at pitch 3) the cutoff rises and a tone near Nyquist
  folds back.
- **`looping = true` on a registration only selects actor emitters** (`actor_emitters = true`).
  What loops is the way a clip is played: emitters, ambience and stems always loop and one-shots
  never do.
- **The reporter's exact Wikimedia recording (#174) was not tested**, and panic containment
  needs unwinding.

---

## 5. For contributors

- **Format check:** `tools/fmt-check.sh` replaces `cargo fmt --all --check`; `tools/fmt-check.sh
  --fix` formats. `cargo fmt --all` passes the root file of about 350 test targets to rustfmt on
  one command line and fails on Windows from a long checkout path ("The filename or extension
  is too long", Windows limits a command line to 32,767 characters). The script runs
  `cargo fmt -p <package>` for every workspace package; CI runs it on all three operating
  systems. For a package use `cargo fmt -p <package> -- --check`.
- **GPU tests:** set `MANIFOLD_REQUIRE_GPU=1` on a machine that has a GPU. A GPU test that would
  skip because there is no adapter or the device request failed then fails with the reason
  instead of printing `skipping ...` and passing. Before pushing a new GPU test, also run the
  suite once with `MANIFOLD_NO_GPU=1`, which hides the GPU the way a CI runner without one does:
  every GPU test must then skip and pass. Use the helpers of `manifold_render::test_support`
  (`gpu_context_or_skip`, `gpu_unavailable`, `cli_failure_is_skip`); do not print your own
  `skipping` line. A device that works but lacks a capability the test needs (timestamp
  queries, 1,024-texel layers, physical shading) still prints `skipping` through `skip_unsupported`
  and does not fail. `MANIFOLD_SOFTWARE_GPU=allow|force` selects a software adapter. A test that
  runs the `manifold` CLI as a subprocess skips only on the CLI's own "no usable GPU adapter" or
  "failed to request GPU device" message; any other failure of the subprocess (a wgpu error, a
  shader compile error) now fails the test instead of counting as a skip.
- **Where issue tests go:** a new test for an issue goes in the crate's `tests/issues/` folder
  (CPU) or `tests/issues_gpu/` folder (creates a GPU device), as a module `issue_<n>_<what>.rs`
  listed in that folder's `main.rs`. Every `#[test]` in `issues_gpu` starts with
  `let _gpu = crate::gpu_lock();`; the lock covers only that binary, and the older GPU test
  files directly under `tests/` run their tests on parallel threads. Do not add a new file
  directly under `tests/`: each is its own test target and adds to the command line `cargo fmt
  --all` builds. Run one module with `cargo test -p <crate> --test issues issue_<n>_`.
- **Build limits on a small machine:** pass `-j 4`, test the crates you changed
  (`cargo test -p <crate>`) rather than the whole workspace, and run clippy as CI does
  (`cargo clippy --workspace --all-targets -- -D warnings`).
