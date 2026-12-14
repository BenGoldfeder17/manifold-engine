// Stylised light-pass outputs (moved from light.wgsl; physical output contract lives in light_phys.wgsl).
// Frozen after stage 0.

struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // Rgba16Float: noisy diffuse irradiance (rgb) + hit_t (a)
  @location(1) spec_emissive: vec4<f32>, // Rgba16Float: specular + emissive (rgb)
  @location(2) albedo_rough: vec4<f32>,  // Rgba8Unorm:  surface albedo (rgb) + roughness (a)
}
