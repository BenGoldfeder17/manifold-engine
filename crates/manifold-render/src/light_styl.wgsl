// Stylised light-pass output struct and one-line physical-hook stubs (stylised module only).
// Frozen after stage 0.

struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // Rgba16Float: noisy diffuse irradiance (rgb) + hit_t (a)
  @location(1) spec_emissive: vec4<f32>, // Rgba16Float: specular + emissive (rgb)
  @location(2) albedo_rough: vec4<f32>,  // Rgba8Unorm:  surface albedo (rgb) + roughness (a)
}

// Walk-cost view: encode counters in place of the light pass's outputs.
fn walk_cost_light_out(c: WalkCostCounts) -> LightOut {
  var o: LightOut;
  o.diff_irrad = vec4<f32>(
    walk_cost_half(c.job[0]),
    walk_cost_half(c.job[1]),
    walk_cost_half(c.job[2]),
    walk_cost_half(c.job[3]),
  );
  o.spec_emissive = vec4<f32>(
    walk_cost_half(c.job[4]),
    walk_cost_half(c.job[5]),
    walk_cost_half(c.job[6]),
    walk_cost_half(c.job[7]),
  );
  let total = min(c.total, 65535u);
  o.albedo_rough = vec4<f32>(
    walk_cost_byte(c.cut),
    walk_cost_byte(((c.cut >> 8u) & 3u) | (c.exhausted << 2u)),
    walk_cost_byte(total),
    walk_cost_byte(total >> 8u),
  );
  return o;
}

struct PhysPixel { unused: u32 }
const PHYS_LOOP_BOUND: i32 = 0;
fn phys_job_is_shadow(job: u32) -> bool { return false; }
fn phys_miss_pixel(ip: vec2<i32>, hit_surf: u32, hit_t: f32, primary_dir: vec3<f32>) -> LightOut { var o: LightOut; return o; }
fn phys_sky_pixel(ip: vec2<i32>, primary_dir: vec3<f32>, rot_code: u32, flip: bool) -> LightOut { var o: LightOut; return o; }
fn phys_begin_pixel(s: PrimarySurface, h: PrimaryHit, ip: vec2<i32>, pixel_seed: u32) -> PhysPixel { return PhysPixel(0u); }
fn phys_start_job(pp: ptr<function, PhysPixel>, r_cell: ptr<function, u32>, r_o: ptr<function, vec3<f32>>, r_d: ptr<function, vec3<f32>>, r_tmax: ptr<function, f32>, r_mirrored: ptr<function, bool>) -> bool { return false; }
fn phys_active_job(pp: ptr<function, PhysPixel>) -> u32 { return 0u; }
fn phys_tick(pp: ptr<function, PhysPixel>) -> bool { return true; }
fn phys_abort_job(pp: ptr<function, PhysPixel>) {}
fn phys_resolve_step(pp: ptr<function, PhysPixel>, step: CellStepOut, r_cell: u32, r_o: ptr<function, vec3<f32>>, r_d: ptr<function, vec3<f32>>, r_t: ptr<function, f32>, r_tmax: f32, r_steps: u32, r_crossed: ptr<function, bool>, w_state: ptr<function, u32>) -> u32 { return PHYS_STEP_ADVANCE; }
fn phys_finish_pixel(pp: ptr<function, PhysPixel>) -> LightOut { var o: LightOut; return o; }
