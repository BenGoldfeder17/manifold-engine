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
            \          |            /   (DLSS NGX, FSR/TSR+RCAS,
             v         v           v         Apple Metal TSR)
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

All render targets stay within `wgpu::Limits::default()` (`max_color_attachment_bytes_per_sample == 32`) so the engine executes without fallback hacks across discrete desktop GPUs, laptops, and unified-memory SoCs:

1. **Pass 1 — Primary Ray Tracer (`gbuffer.wgsl`)**:
   - Sub-pixel Halton(2,3) jittered primary rays through Euclidean/Non-Euclidean cell portals and stackless skip-pointer 3D `.glb` mesh BVHs (`SURF_MESH = 11u`, `SURF_SKY = 12u`).
   - Outputs `g_pos_t` (`Rgba32Float`, 16B), `g_ids` (`Rg32Uint`, 8B, including exact 3-bit dihedral $D_4$ portal frame orientation), and `g_norm_mot` (`Rgba16Float`, 8B, octahedral normal + portal-unfolded reprojection motion vectors `prev_uv - cur_uv`).
2. **Pass 2 — Secondary Ray-Traced Lighting (`light.wgsl`)**:
   - Evaluates the **128-material** procedural PBR library (with compact parameterized band-limited WGSL helpers keeping Ultra Vulkan compile times around **23–27 ms** and **128-slot** custom image texture override support), 32 wall decors, 28 floor decals (including mirror-wet puddles, jump chevrons, sakura petals & emissive arcane sigils), 3D mesh textures/roughness/emissive, and atmospheric sky dome.
   - Single state-machine loop traces soft area-light shadows, outdoor sun shadows, multi-bounce mirror/glossy reflections across portals, and 1-bounce cosine-weighted diffuse GI.
3. **Pass 3 — Edge-Aware Spatial Denoiser (`resolve.wgsl`)**:
   - Normal- and depth-guided 5x5 À-Trous bilateral filter producing linear HDR `Rgba16Float`, hyperbolic `[0..1]` depth (`R32Float`), and dilated motion vectors (`Rg16Float`).
4. **Pass 4 — Multi-Vendor Upscaling (`manifold-upscale`)**:
   - **NVIDIA (`0x10DE`)**: Optional native NGX D3D12 DLSS Super Resolution / DLAA (`--features dlss` with `DLSS_SDK` on `x86_64` or `aarch64` Windows) using a dedicated 3-allocator D3D12 command list & fence ring; automatically falls back to WGSL TSR+RCAS when unconfigured.
   - **AMD (`0x1002`), Intel (`0x8086`), Qualcomm (`0x5143`)**: Cross-vendor WGSL Temporal Super Resolution (3x3 closest-depth velocity dilation, 5-tap Catmull-Rom bicubic history, YCoCg 1st/2nd moment variance clipping, Karis anti-flicker weighting) followed by **AMD FidelityFX RCAS** sharpening.
   - **Apple Silicon (`0x106B` / Metal)**: Native Metal execution of TSR+RCAS with `MetalFX` scale & preset negotiation.
5. **Pass 5 — HDR Bloom, Tone Mapping & Glassmorphic UI (`post.wgsl` + `manifold-ui`)**:
   - Quarter-res Kawase HDR bloom + selectable `PostProfile` (`CleanModern`, `CinematicFilmic`, `RetroCamcorder`, `HighContrastSciFi`) + pure-Rust alpha-blended glassmorphic RGBA8 HUD/Dialogue/Codex/Menu overlay.
