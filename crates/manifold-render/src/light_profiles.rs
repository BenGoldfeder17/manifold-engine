//! Light photometric profile uniform buffer (`LightProfiles`, binding 27, 64 x 64 B = 4096 B).

use bytemuck::{Pod, Zeroable};

/// Number of luminaire profiles stored in the `LightProfiles` uniform table.
pub const MAX_LIGHT_PROFILES: usize = 64;
/// Byte size of the `LightProfiles` uniform buffer (`64 * 64 = 4096` bytes).
pub const LIGHT_PROFILES_BYTES: u64 = (MAX_LIGHT_PROFILES * std::mem::size_of::<GpuLightProfile>()) as u64;

/// `GpuLightProfile.flags[0]` bit 0: emitter radiates from both faces (`2 * PI * A` flux divisor).
pub const LIGHT_PROFILE_FLAG_TWO_SIDED: u32 = 1 << 0;
/// `GpuLightProfile.flags[0]` bit 1: multiply emitted radiance by `srgb_to_lin(u.light_time.rgb)`
/// (enabled on default profile 0 so scene `light_color` continues tinting default ceiling panels).
pub const LIGHT_PROFILE_FLAG_SCENE_TINT: u32 = 1 << 1;

/// Default ceiling panel dimensions `[width, height]` in cells (`CEIL_TILE` inset `0.24..0.76 x 0.34..0.66`).
pub const DEFAULT_PANEL_SIZE: [f32; 2] = [0.52, 0.32];
/// Default ceiling panel linear colour tint (matches `PANEL_RADIANCE = [1.0, 0.96, 0.86] * 3.8`).
pub const DEFAULT_PANEL_COLOR: [f32; 3] = [1.0, 0.96, 0.86];
/// Default ceiling panel total luminous flux in lumens (`PI * area_m2 * 3.8 * STYL_TO_NITS`).
pub const DEFAULT_PANEL_LUMENS: f32 =
    std::f32::consts::PI * (DEFAULT_PANEL_SIZE[0] * DEFAULT_PANEL_SIZE[1] * 4.0) * (3.8 * crate::STYL_TO_NITS);

/// Photometric luminaire profile uploaded via [`crate::Renderer::upload_light_profiles`] and
/// referenced by `Cell::light_profile` (packed in `GpuCell::light_src` bits `16..31`) or
/// `DynamicLightInput::profile_id`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightProfile {
    /// Linear RGB emission tint.
    pub color: [f32; 3],
    /// Total luminous flux in lumens (lm).
    pub lumens: f32,
    /// Panel / emitter dimensions `[width, height]` in cells (`1 cell = 2.0 m`).
    pub size: [f32; 2],
    /// Optional spotlight outer-cone cosine (`<= 0.0` = pure Lambertian hemisphere).
    pub spot_cos: f32,
    /// When true, radiates from both sides of the emitter plane.
    pub two_sided: bool,
}

impl Default for LightProfile {
    fn default() -> Self {
        Self {
            color: DEFAULT_PANEL_COLOR,
            lumens: DEFAULT_PANEL_LUMENS,
            size: DEFAULT_PANEL_SIZE,
            spot_cos: 0.0,
            two_sided: false,
        }
    }
}

/// 64-byte GPU luminaire profile record matching `struct GpuLightProfile` in `light_phys.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuLightProfile {
    /// `rgb` = linear emitted radiance (cd/m^2), `w` = total luminous flux (lm).
    pub radiance_lumens: [f32; 4],
    /// `x` = panel width (cells), `y` = panel height (cells), `z` = spot outer cos (`<= 0` = none),
    /// `w` = panel area (m^2).
    pub geom: [f32; 4],
    /// `rgb` = linear colour tint, `w` = axial luminous intensity scalar `lumens / (PI * sides)` (cd).
    pub color_cd: [f32; 4],
    /// `x` = `LIGHT_PROFILE_FLAG_*`, `yzw` = reserved.
    pub flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuLightProfile>() == 64);
const _: () = assert!(LIGHT_PROFILES_BYTES == 4096);

impl GpuLightProfile {
    pub(crate) fn from_profile(p: &LightProfile, scene_tint: bool) -> Self {
        const METRES_PER_CELL: f32 = 2.0;
        let fin_pos = |v: f32| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        let w = if p.size[0].is_finite() { p.size[0].clamp(0.01, 4.0) } else { DEFAULT_PANEL_SIZE[0] };
        let h = if p.size[1].is_finite() { p.size[1].clamp(0.01, 4.0) } else { DEFAULT_PANEL_SIZE[1] };
        let area_m2 = w * h * (METRES_PER_CELL * METRES_PER_CELL);
        let lumens = fin_pos(p.lumens);
        let sides = if p.two_sided { 2.0 } else { 1.0 };
        let axial_cd = lumens / (std::f32::consts::PI * sides);
        let rad_scalar = axial_cd / area_m2.max(1.0e-6);
        let c = [fin_pos(p.color[0]), fin_pos(p.color[1]), fin_pos(p.color[2])];
        let spot_cos = if p.spot_cos.is_finite() && p.spot_cos > 0.01 { p.spot_cos.min(0.999) } else { 0.0 };
        let mut flags = 0u32;
        if p.two_sided {
            flags |= LIGHT_PROFILE_FLAG_TWO_SIDED;
        }
        if scene_tint {
            flags |= LIGHT_PROFILE_FLAG_SCENE_TINT;
        }
        Self {
            radiance_lumens: [c[0] * rad_scalar, c[1] * rad_scalar, c[2] * rad_scalar, lumens],
            geom: [w, h, spot_cos, area_m2],
            color_cd: [c[0], c[1], c[2], axial_cd],
            flags: [flags, 0, 0, 0],
        }
    }
}

pub(crate) struct LightProfiles {
    buf: wgpu::Buffer,
    cpu: [GpuLightProfile; MAX_LIGHT_PROFILES],
}

impl LightProfiles {
    fn default_table() -> [GpuLightProfile; MAX_LIGHT_PROFILES] {
        [GpuLightProfile::from_profile(&LightProfile::default(), true); MAX_LIGHT_PROFILES]
    }

    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let cpu = Self::default_table();
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-light-profiles"),
            size: LIGHT_PROFILES_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(&cpu));
        Self { buf, cpu }
    }

    pub(crate) fn upload(&mut self, queue: &wgpu::Queue, profiles: &[LightProfile]) {
        let mut table = Self::default_table();
        let def = LightProfile::default();
        for (i, p) in profiles.iter().take(MAX_LIGHT_PROFILES).enumerate() {
            let scene_tint = i == 0 && *p == def;
            table[i] = GpuLightProfile::from_profile(p, scene_tint);
        }
        self.cpu = table;
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&self.cpu));
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-light-profiles", self.buf.size())]
    }
}
