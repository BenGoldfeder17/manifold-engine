// Physical declarations (bindings 20, 21, 24-28, 30, 31; PendingHit, job constants: R3b1b, R3b2, R3c1, R4).
// Frozen after stage 0.

struct LightProfiles {
  placeholder: vec4<f32>,
}

// Physical environment uniforms (R4).
@group(0) @binding(20) var<uniform> env: EnvUniforms;
// Blue-noise sample table (R6a).
@group(0) @binding(21) var t_blue_noise: texture_2d<f32>;
// Prefiltered environment map (R21b).
@group(0) @binding(24) var t_env_map: texture_2d<f32>;
// Environment map sampler (R21b).
@group(0) @binding(25) var s_env: sampler;
// Diffuse irradiance probe atlas (R24a2/R24b/R30a).
@group(0) @binding(26) var t_probe_atlas: texture_2d<f32>;
// Light photometric profiles (R33b).
@group(0) @binding(27) var<uniform> light_profiles: LightProfiles;
// Anisotropic filtering sampler (R47).
@group(0) @binding(28) var s_aniso: sampler;
// Decal / splat texture binding (R49).
@group(0) @binding(30) var t_splat: texture_2d<f32>;

struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // Rgba16Float: noisy diffuse irradiance (rgb) + hit_t (a)
  @location(1) spec_emissive: vec4<f32>, // Rgba16Float: specular + emissive (rgb)
  @location(2) albedo_rough: vec4<f32>,  // Rgba8Unorm:  surface albedo (rgb) + roughness (a)
}
