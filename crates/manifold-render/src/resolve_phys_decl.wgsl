// Physical resolve-pass bindings 8-14. Bindings 8-13 are frozen after stage 0.

@group(0) @binding(8) var<uniform> env: EnvUniforms;
@group(0) @binding(9) var t_aux: texture_2d<f32>;
@group(0) @binding(10) var t_sun_term: texture_2d<f32>;
// Sun visibility in .a: stage 0 binds sun_term itself, the denoiser (R10) its filtered visibility.
@group(0) @binding(11) var t_sun_vis: texture_2d<f32>;
@group(0) @binding(12) var t_env_map: texture_2d<f32>;
@group(0) @binding(13) var s_env: sampler;
// Fog shafts: quarter-resolution fraction of each primary ray's fog that the sun reaches (`.r`),
// or a single white texel when the fog-shafts pass did not run this frame.
@group(0) @binding(14) var t_fog_shafts: texture_2d<f32>;
