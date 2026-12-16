// Stylised stubs for the physical resolve hooks (never reached when PHYSICAL is false).
fn resolve_phys_color(ip: vec2<i32>, ray_dir: vec3<f32>, ids: vec2<u32>, hit_t: f32) -> vec4<f32> { return vec4<f32>(0.0); }
fn resolve_phys_depth(view_z: f32, is_far: bool) -> f32 { return 0.0; }
