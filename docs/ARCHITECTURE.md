# Manifold Engine — Architecture & Hardware Contracts

## 1. Design Philosophy

Manifold Engine adapts the modular, deterministic, agent-friendly architecture pioneered in *Five Right Turns* into a general-purpose, multi-vendor 3D Rust engine analogous to Unreal Engine's runtime and Starter Content — stripped of editor GUI complexity so LLMs can author, test, lint, and visually inspect entire games directly through code, `.toml`/`.ron` blueprints, standard `.glb` assets, and CLI commandlets.

## 2. Crate Dependency DAG

```text
                    manifold-core
        (Charts, Portals, EuclideanEmbedding,
       CPU March, Collision, Blueprints, WGSL)
          /            |              \
manifold-procgen  manifold-light  manifold-assets
 (Euclidean &     (Area + Sky     (glTF/GLB, SAH BVH,
  Non-Euclidean)   Light Bake)     128 PBR Mats, 200 GLBs)
          \            |              /
           \           |             /    manifold-upscale
            \          |            /   (TSR + RCAS on every GPU,
             v         v           v      experimental DLSS NGX)
                  manifold-render <---------------/
          (Multi-Vendor GPU Ray Tracer,
          128-Slot PBR, Denoiser & Post)
                       |
               manifold-gameplay          manifold-audio
          (NPCs, Quests, Dialogue,       (AudioCenter 5-Bus +
           Advanced Physics, Rules)       64 Clips + Spatial DSP)
                       \                  /
                        v                v
                     manifold-app & manifold-cli
                     /                        \
        templates/euclidean-starter   templates/non-euclidean-backrooms
```

## 3. Rendering & Multi-Vendor GPU Pipeline

All render targets stay within `wgpu::Limits::default()` (`max_color_attachment_bytes_per_sample == 32`) so the engine runs without fallback paths across discrete desktop GPUs, laptops, and unified-memory SoCs. The one limit requested above the default is `max_texture_array_layers`: `manifold_render::required_limits` asks for the adapter's value capped at 2,048 and never below the 256-layer baseline. Stock content stays within 256 layers of `256x256`; beyond the device's limit, extra mesh layers render untextured and extra material overrides keep their procedural look, each with a warning. Mesh textures live in two arrays: `256x256` layers (G-buffer/lighting binding 7) and opt-in `1024x1024` layers (G-buffer binding 8, lighting binding 19, at most 64), selected by bit 31 of a triangle's `tex_layer` (`MESH_TEX_LARGE_BIT`). Both carry full CPU-built mip chains (box filter in linear light, alpha-weighted). A device with only the baseline texture-array layers, or with 2D textures smaller than 1024, stores the large layers at `256x256`. The lighting pass binds 8 storage buffers, the default per-stage limit, so new per-frame data there goes into an existing buffer (as the placed decals do) or a texture.

1. **Pass 1 — Primary Ray Tracer (`gbuffer.wgsl`)**:
   - Sub-pixel Halton(2,3) jittered primary rays through Euclidean/Non-Euclidean cell portals and stackless skip-pointer 3D `.glb` mesh BVHs (`SURF_MESH = 11u`, `SURF_SKY = 12u`). Mesh instances are uploaded sorted by cell (each cell's view-model instances first), and a ray entering a cell binary-searches that cell's run of instances and scans it 16 instances per loop iteration. An instance is copied into every cell its footprint overlaps, through portals up to `MAX_INSTANCE_COPY_STEPS` (32) steps from its pivot cell (`manifold_assets::instance_unfold_limits`: 2 steps for footprints up to about 2 cells across, more for larger meshes, whose copies beyond 2 steps must also overlap the cell with their posed box); a hit is only accepted inside the cell being walked. Instances can pitch and roll (`MeshTilt`; tight rotated AABBs). When the frame has view models (view-flag bit 3), the first pass of the walk tests only the camera cell's `INST_FLAG_VIEWMODEL` instances out to `VIEW_MODEL_REACH` (1.5 cells), ignoring the world; a hit there ends the ray with a zero motion vector. Every other scan, and every secondary ray in the lighting pass, skips view models. BVH leaves hold up to 4 triangles, and texels cut out by glTF `MASK`/`BLEND` alpha are skipped. A mesh hit stores a 16-bit instance and a 19-bit triangle index relative to the instance's first triangle (limits: 65,536 instances per frame, 524,288 triangles per posed mesh, 16.7M triangles per frame); barycentrics are recomputed in pass 2.
   - Sprites are uploaded sorted by cell (the first `MAX_SPRITES` = 1,024 of the frame's list; the rest are counted in `Renderer::dropped_sprites`), and `march_cell_step` binary-searches the cell's run (`sprite_lower_bound`), like mesh instances. A sprite hit stores a 16-bit index into the cell-sorted sprite buffer: `index | ((extra >> 10) & 0xFF) << 8` (extra bits 0..7 = v, 8..9 = facing). Sprite atlas: 64x96 frames, a kind is a 4x3 block (4 frames, 3 facings), up to 28 kinds per column block (kinds per block = atlas height / 288), 256 kinds at most; per-sprite tint is packed into the free bits of the sprite's frame word.
   - Outputs `g_pos_t` (`Rgba32Float`, 16B), `g_ids` (`Rg32Uint`, 8B: a 16-bit cell id, the 2-bit rotation and mirrored bit of the dihedral $D_4$ portal frame, and the hit's surface data), and `g_norm_mot` (`Rgba16Float`, 8B: octahedral normal + jitter-free reprojection motion vectors `prev_uv - cur_uv` of the sampled point).
   - Because the cell id is 16 bits, levels above 65,536 cells are not supported (`manifold_render::MAX_SHADED_CELLS`; the renderer warns on upload).
2. **Pass 2 — Secondary Ray-Traced Lighting (`light.wgsl`)**:
   - Evaluates the **128-material** procedural PBR library (compact parameterized band-limited WGSL helpers, with image overrides for any built-in slot at 3 texture layers per material: all 128 on a GPU with at least 384 layers, the first 85 on a 256-layer device), 32 wall decors, 28 floor decals (including mirror-wet puddles, jump chevrons, sakura petals & emissive arcane sigils), 3D mesh textures/roughness/emissive, and atmospheric sky dome.
   - A single state-machine loop traces soft area-light shadows, outdoor sun shadows, mirror/glossy reflections across portals, and 1-bounce cosine-weighted diffuse GI. Reflection and GI hits are shaded with a reduced model (two baked lights, no dynamic lights); image overrides replace albedo and emission there too.
   - Meshes are shaded with interpolated vertex normals (flat when a triangle's three normals are equal), unwrapped UVs wrapped per texel, per-triangle roughness and metallic, and sRGB base colour. Mesh base colour at the primary hit is sampled with `textureSampleLevel` (repeat + trilinear sampler, binding 18) at a level from the pixel footprint, the triangle's UV density, the instance scale and the view angle (bias -0.25); alpha cutouts inside the ray walks still read level 0 with `textureLoad`, like the CPU twin `tri_alpha_layers`. Reflection and GI hits on meshes use the triangle's base colour without its texture.
   - A first-person view-model pixel is lit like `quality = Off` (analytic ceiling lights, unshadowed), plus the flashlight, dynamic lights and, in an open-sky cell, an unshadowed sun term; no secondary ray starts from it, so it never shades from a point beyond a wall.
   - The decal buffer (binding 11) holds the decal table (one 64-byte record per decal id: wet flag, UV rect, floor placement, glow, wet tint) followed by the placed decals sorted by cell; `RenderUniforms::vfx_counts` = (table entries, placed decals). A primary hit on a floor, ceiling or wall slab binary-searches its cell's placed decals and blends up to `MAX_DECALS_PER_CELL` (32) after the cell's own floor decal; wet decals smooth and gloss the surface. Decals are not seen by reflection or GI rays.
   - Wall slabs use their edge's material override (`EdgeVisuals::wall_mat`) in direct and reflected shading, so one wall of a cell can differ from the rest.
   - Dynamic point and spot lights are unshadowed. Each light is unfolded through portals into the cells within its radius and takes one entry per lit cell in a 256-entry table; when the table is full, whole lights are dropped farthest-first (`Renderer::dropped_dynamic_lights`).
3. **Pass 3 — Edge-Aware Spatial Denoiser (`resolve.wgsl`)**:
   - A normal- and depth-guided single-pass 12-tap bilateral filter producing linear HDR `Rgba16Float`, hyperbolic `[0..1]` depth (`R32Float`), and motion vectors (`Rg16Float`; velocity dilation happens in the upscaler).
   - Adds the emissive frame tint of wall openings (`EdgeVisuals::frame_tint`, a 0.05-cell band including the reveal faces) after the spatial filter, so it stays sharp; the tint also appears in reflection and GI bounces. Exit panels are not tinted.
4. **Pass 4 — Multi-Vendor Upscaling (`manifold-upscale`)**:
   - **All vendors (NVIDIA, AMD, Intel, Qualcomm, Apple Silicon on Metal)**: WGSL Temporal Super Resolution: jitter-aware reconstruction (current samples weighted by their distance to the output pixel), weight-accumulating history, 3x3 closest-depth velocity dilation, 5-tap Catmull-Rom bicubic history, YCoCg 1st/2nd moment variance clipping and Karis anti-flicker weighting, followed by **AMD FidelityFX RCAS** sharpening with a per-channel clamp. There is no MetalFX path; Apple Silicon runs the same shaders.
   - **NVIDIA DLSS (optional, experimental)**: native NGX D3D12 DLSS Super Resolution / DLAA, compiled only with `--features dlss` and the DLSS SDK present, on `x86_64` or `aarch64` Windows; falls back to TSR+RCAS otherwise. This path is not built or run by CI and has a known defect: NGX is evaluated before the frame's wgpu passes are submitted, so it upscales the previous frame's inputs. Treat it as a starting point, not a finished feature.
5. **Pass 5 — HDR Bloom, Tone Mapping & Glassmorphic UI (`post.wgsl` + `manifold-ui`)**:
   - Single-pass quarter-resolution bloom (threshold downsample + bilinear upsample) + selectable `PostProfile` (`CleanModern`, `CinematicFilmic`, `RetroCamcorder`, `HighContrastSciFi`) + exact sRGB encoding for both sRGB and linear swapchains + a pure-Rust alpha-blended glassmorphic RGBA8 HUD/Dialogue/Codex/Menu overlay, drawn on the CPU and cached between frames when nothing on it changes.

## 4. Audio Center

The Audio Center's music is a score: states of up to 8 sample-locked stems on a crossfading deck. Transitions are scheduled in output frames: a request computes on the game thread the frame of the next beat, bar or loop end from the playing track's cursor and tempo and stores a fully built deck track; the audio callback compares its frame counter with that frame and swaps on the exact sample. The callback never allocates, parses or looks up names: states, clips and parameters are indices, stems live in fixed arrays, and the vectors it pushes into have reserved capacity (this is by construction and review; it has not been measured with an allocation counter). Parameters are smoothed per frame in the callback; layer gains slew over at most 20 ms. Binding evaluation (zones, portal-aware NPC proximity) and emitter hearing run on the game thread before the audio lock is taken. Without `score.toml` the stock score (`explore` = level track, `chase` = chase track under the `threat` auto rule) reproduces the earlier behaviour bit for bit. The author's guide is [`AUDIO.md`](AUDIO.md).
