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

All render targets stay within `wgpu::Limits::default()` (`max_color_attachment_bytes_per_sample == 32`) so the engine runs without fallback paths across discrete desktop GPUs, laptops, and unified-memory SoCs. The one limit requested above the default is `max_texture_array_layers`: `manifold_render::required_limits` asks for the adapter's value capped at 2,048 and never below the 256-layer baseline. Stock content stays within 256 layers of `256x256`; beyond the device's limit, extra mesh layers render untextured and extra material overrides keep their procedural look, each with a warning.

1. **Pass 1 — Primary Ray Tracer (`gbuffer.wgsl`)**:
   - Sub-pixel Halton(2,3) jittered primary rays through Euclidean/Non-Euclidean cell portals and stackless skip-pointer 3D `.glb` mesh BVHs (`SURF_MESH = 11u`, `SURF_SKY = 12u`). Mesh instances are uploaded sorted by cell, and a ray entering a cell binary-searches that cell's run of instances. BVH leaves hold up to 4 triangles, and texels cut out by glTF `MASK`/`BLEND` alpha are skipped. A mesh hit stores a 16-bit instance and a 19-bit triangle index relative to the instance's first triangle (limits: 65,536 instances per frame, 524,288 triangles per posed mesh, 16.7M triangles per frame); barycentrics are recomputed in pass 2.
   - Outputs `g_pos_t` (`Rgba32Float`, 16B), `g_ids` (`Rg32Uint`, 8B: a 16-bit cell id, the 2-bit rotation and mirrored bit of the dihedral $D_4$ portal frame, and the hit's surface data), and `g_norm_mot` (`Rgba16Float`, 8B: octahedral normal + jitter-free reprojection motion vectors `prev_uv - cur_uv` of the sampled point).
   - Because the cell id is 16 bits, levels above 65,536 cells are not supported (`manifold_render::MAX_SHADED_CELLS`; the renderer warns on upload).
2. **Pass 2 — Secondary Ray-Traced Lighting (`light.wgsl`)**:
   - Evaluates the **128-material** procedural PBR library (compact parameterized band-limited WGSL helpers, with image overrides for any built-in slot at 3 texture layers per material: all 128 on a GPU with at least 384 layers, the first 85 on a 256-layer device), 32 wall decors, 28 floor decals (including mirror-wet puddles, jump chevrons, sakura petals & emissive arcane sigils), 3D mesh textures/roughness/emissive, and atmospheric sky dome.
   - A single state-machine loop traces soft area-light shadows, outdoor sun shadows, mirror/glossy reflections across portals, and 1-bounce cosine-weighted diffuse GI. Reflection and GI hits are shaded with a reduced model (two baked lights, no dynamic lights); image overrides replace albedo and emission there too.
   - Meshes are shaded with interpolated vertex normals (flat when a triangle's three normals are equal), unwrapped UVs wrapped per texel, per-triangle roughness and metallic, and sRGB base colour.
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
