// Physical resolve-pass bindings 8-13. Frozen after stage 0.

@group(0) @binding(8) var<uniform> env: EnvUniforms;
@group(0) @binding(9) var t_aux: texture_2d<f32>;
@group(0) @binding(10) var t_sun_term: texture_2d<f32>;
// Sun visibility in .a: stage 0 binds sun_term itself, the denoiser (R10) its filtered visibility.
@group(0) @binding(11) var t_sun_vis: texture_2d<f32>;
@group(0) @binding(12) var t_env_map: texture_2d<f32>;
@group(0) @binding(13) var s_env: sampler;
