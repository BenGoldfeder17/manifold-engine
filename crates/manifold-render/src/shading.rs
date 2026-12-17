//! Shading-model selection, per-model WGSL source assembly, physical pipeline storage, and
//! compile-time reporting.

use crate::{color_target, storage_ro_entry, tex_float_entry, tex_uint_entry, uniform_entry};
use manifold_assets::materials_wgsl;
use serde::{Deserialize, Serialize};

/// Which shader assembly the renderer uses. Physical is opt-in (see `docs/ARCHITECTURE.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadingModel {
    #[default]
    Stylised,
    Physical,
}

impl ShadingModel {
    /// `"stylised"` / `"physical"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Stylised => "stylised",
            Self::Physical => "physical",
        }
    }

    /// Case-insensitive `stylised` (also `stylized`) or `physical`; `None` otherwise.
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stylised" | "stylized" => Some(Self::Stylised),
            "physical" => Some(Self::Physical),
            _ => None,
        }
    }
}

/// Shader compile time in milliseconds: naga parsing and validation (`create_shader_module`)
/// apart from layout and pipeline creation (backend translation and the driver).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompileTimes {
    pub stylised_naga_ms: f64,
    pub stylised_pipeline_ms: f64,
    /// `None` until [`crate::Renderer::prepare_physical`] succeeded.
    pub physical_naga_ms: Option<f64>,
    pub physical_pipeline_ms: Option<f64>,
}

/// `Ok` when `flags` let physical mode run (it writes a storage texture from the light pass's
/// fragment stage); otherwise an error naming `FRAGMENT_WRITABLE_STORAGE`.
pub fn physical_mode_support_for_flags(flags: wgpu::DownlevelFlags) -> Result<(), String> {
    if flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE) {
        Ok(())
    } else {
        Err("physical shading needs the downlevel capability FRAGMENT_WRITABLE_STORAGE \
             (the light pass writes a storage texture); this adapter does not offer it. \
             Use stylised shading."
            .to_string())
    }
}

/// [`physical_mode_support_for_flags`] on `adapter`'s downlevel capabilities.
pub fn physical_mode_support(adapter: &wgpu::Adapter) -> Result<(), String> {
    physical_mode_support_for_flags(adapter.get_downlevel_capabilities().flags)
}

fn physical_const_line(m: ShadingModel) -> &'static str {
    match m {
        ShadingModel::Stylised => "const PHYSICAL: bool = false;",
        ShadingModel::Physical => "const PHYSICAL: bool = true;",
    }
}

fn walk_cost_const_line(walk_cost: bool) -> &'static str {
    if walk_cost { "const WALK_COST: bool = true;" } else { "const WALK_COST: bool = false;" }
}

/// Ordered G-buffer WGSL files after `PHYSICAL` and the prelude.
#[doc(hidden)]
pub fn gbuffer_files(m: ShadingModel) -> &'static [(&'static str, &'static str)] {
    match m {
        ShadingModel::Stylised => &[
            ("env.wgsl", include_str!("env.wgsl")),
            ("march.wgsl", include_str!("march.wgsl")),
            ("gbuffer.wgsl", include_str!("gbuffer.wgsl")),
            ("gbuffer_styl.wgsl", include_str!("gbuffer_styl.wgsl")),
        ],
        ShadingModel::Physical => &[
            ("env.wgsl", include_str!("env.wgsl")),
            ("march.wgsl", include_str!("march.wgsl")),
            ("gbuffer.wgsl", include_str!("gbuffer.wgsl")),
            ("gbuffer_phys.wgsl", include_str!("gbuffer_phys.wgsl")),
        ],
    }
}

/// Ordered light-pass WGSL files after `PHYSICAL`, the prelude, and `materials_wgsl()`.
#[doc(hidden)]
pub fn light_files(m: ShadingModel) -> &'static [(&'static str, &'static str)] {
    match m {
        ShadingModel::Stylised => &[
            ("march.wgsl", include_str!("march.wgsl")),
            ("shade_common.wgsl", include_str!("shade_common.wgsl")),
            ("light_decl.wgsl", include_str!("light_decl.wgsl")),
            ("light_styl.wgsl", include_str!("light_styl.wgsl")),
            ("light_brdf.wgsl", include_str!("light_brdf.wgsl")),
            ("light_sky.wgsl", include_str!("light_sky.wgsl")),
            ("light_surface.wgsl", include_str!("light_surface.wgsl")),
            ("light_mesh.wgsl", include_str!("light_mesh.wgsl")),
            ("light_mesh_styl.wgsl", include_str!("light_mesh_styl.wgsl")),
            ("light_cell.wgsl", include_str!("light_cell.wgsl")),
            ("light_cell_styl.wgsl", include_str!("light_cell_styl.wgsl")),
            ("light_lights.wgsl", include_str!("light_lights.wgsl")),
            ("light_jobs.wgsl", include_str!("light_jobs.wgsl")),
            ("light_secondary.wgsl", include_str!("light_secondary.wgsl")),
            ("light.wgsl", include_str!("light.wgsl")),
        ],
        ShadingModel::Physical => &[
            ("march.wgsl", include_str!("march.wgsl")),
            ("shade_common.wgsl", include_str!("shade_common.wgsl")),
            ("env.wgsl", include_str!("env.wgsl")),
            ("light_decl.wgsl", include_str!("light_decl.wgsl")),
            ("light_phys.wgsl", include_str!("light_phys.wgsl")),
            ("light_brdf.wgsl", include_str!("light_brdf.wgsl")),
            ("light_sky.wgsl", include_str!("light_sky.wgsl")),
            ("light_surface.wgsl", include_str!("light_surface.wgsl")),
            ("light_mesh.wgsl", include_str!("light_mesh.wgsl")),
            ("light_mesh_phys.wgsl", include_str!("light_mesh_phys.wgsl")),
            ("light_cell.wgsl", include_str!("light_cell.wgsl")),
            ("light_cell_phys.wgsl", include_str!("light_cell_phys.wgsl")),
            ("light_lights.wgsl", include_str!("light_lights.wgsl")),
            ("light_jobs.wgsl", include_str!("light_jobs.wgsl")),
            ("light_secondary.wgsl", include_str!("light_secondary.wgsl")),
            ("light_phys_brdf.wgsl", include_str!("light_phys_brdf.wgsl")),
            ("light_phys_sky.wgsl", include_str!("light_phys_sky.wgsl")),
            ("phys_fog.wgsl", include_str!("phys_fog.wgsl")),
            ("light_phys_probe.wgsl", include_str!("light_phys_probe.wgsl")),
            ("light_phys_lights.wgsl", include_str!("light_phys_lights.wgsl")),
            ("cell_sample_light.wgsl", include_str!("cell_sample_light.wgsl")),
            ("light_phys_secondary.wgsl", include_str!("light_phys_secondary.wgsl")),
            ("light_phys_jobs.wgsl", include_str!("light_phys_jobs.wgsl")),
            ("light.wgsl", include_str!("light.wgsl")),
        ],
    }
}

/// Ordered resolve-pass WGSL files after `PHYSICAL` and the prelude.
#[doc(hidden)]
pub fn resolve_files(m: ShadingModel) -> &'static [(&'static str, &'static str)] {
    match m {
        ShadingModel::Stylised => &[
            ("resolve_styl.wgsl", include_str!("resolve_styl.wgsl")),
            ("resolve.wgsl", include_str!("resolve.wgsl")),
        ],
        ShadingModel::Physical => &[
            ("shade_common.wgsl", include_str!("shade_common.wgsl")),
            ("env.wgsl", include_str!("env.wgsl")),
            ("resolve_phys_decl.wgsl", include_str!("resolve_phys_decl.wgsl")),
            ("light_sky.wgsl", include_str!("light_sky.wgsl")),
            ("light_phys_sky.wgsl", include_str!("light_phys_sky.wgsl")),
            ("phys_fog.wgsl", include_str!("phys_fog.wgsl")),
            ("resolve_phys.wgsl", include_str!("resolve_phys.wgsl")),
            ("resolve.wgsl", include_str!("resolve.wgsl")),
        ],
    }
}

/// The G-buffer assembly of `m`, with `const WALK_COST: bool = <walk_cost>;` as the line after
/// `const PHYSICAL ..;`. [`gbuffer_shader_source_for`] calls this with `false`.
pub fn gbuffer_shader_source_with(m: ShadingModel, walk_cost: bool) -> String {
    let mut s = String::from(physical_const_line(m));
    s.push('\n');
    s.push_str(walk_cost_const_line(walk_cost));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for &(_, part) in gbuffer_files(m) {
        s.push('\n');
        s.push_str(part);
    }
    s
}

/// The light assembly of `m`, with `const WALK_COST: bool = <walk_cost>;` as the line after
/// `const PHYSICAL ..;`. [`light_shader_source_for`] calls this with `false`.
pub fn light_shader_source_with(m: ShadingModel, walk_cost: bool) -> String {
    let mut s = String::from(physical_const_line(m));
    s.push('\n');
    s.push_str(walk_cost_const_line(walk_cost));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    s.push('\n');
    s.push_str(materials_wgsl());
    for &(_, part) in light_files(m) {
        s.push('\n');
        s.push_str(part);
    }
    s
}

pub fn gbuffer_shader_source_for(m: ShadingModel) -> String {
    gbuffer_shader_source_with(m, false)
}

pub fn light_shader_source_for(m: ShadingModel) -> String {
    light_shader_source_with(m, false)
}

pub fn resolve_shader_source_for(m: ShadingModel) -> String {
    let mut s = String::from(physical_const_line(m));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for &(_, part) in resolve_files(m) {
        s.push('\n');
        s.push_str(part);
    }
    s
}

/// Physical-only irradiance probe module (no `materials_wgsl()`).
pub fn probe_shader_source() -> String {
    let mut s = String::from(physical_const_line(ShadingModel::Physical));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for part in [
        include_str!("march.wgsl"),
        include_str!("shade_common.wgsl"),
        include_str!("env.wgsl"),
        include_str!("light_decl.wgsl"),
        include_str!("light_phys.wgsl"),
        include_str!("light_brdf.wgsl"),
        include_str!("light_sky.wgsl"),
        include_str!("light_surface.wgsl"),
        include_str!("light_mesh.wgsl"),
        include_str!("light_mesh_phys.wgsl"),
        include_str!("light_phys_brdf.wgsl"),
        include_str!("light_phys_sky.wgsl"),
        include_str!("phys_fog.wgsl"),
        include_str!("light_phys_probe.wgsl"),
        include_str!("light_phys_lights.wgsl"),
        include_str!("cell_sample_probe.wgsl"),
        include_str!("light_phys_secondary.wgsl"),
        include_str!("probe.wgsl"),
    ] {
        s.push('\n');
        s.push_str(part);
    }
    s
}

/// Physical-only fog-shafts module (`fs_fog_shafts`): the probe module's shared walk and physical
/// parts, then `fog_shafts.wgsl`.
pub fn fog_shafts_shader_source() -> String {
    let mut s = String::from(physical_const_line(ShadingModel::Physical));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for part in [
        include_str!("march.wgsl"),
        include_str!("shade_common.wgsl"),
        include_str!("env.wgsl"),
        include_str!("light_decl.wgsl"),
        include_str!("light_phys.wgsl"),
        include_str!("light_brdf.wgsl"),
        include_str!("light_sky.wgsl"),
        include_str!("light_surface.wgsl"),
        include_str!("light_mesh.wgsl"),
        include_str!("light_mesh_phys.wgsl"),
        include_str!("light_phys_brdf.wgsl"),
        include_str!("light_phys_sky.wgsl"),
        include_str!("phys_fog.wgsl"),
        include_str!("light_phys_probe.wgsl"),
        include_str!("light_phys_lights.wgsl"),
        include_str!("cell_sample_probe.wgsl"),
        include_str!("light_phys_secondary.wgsl"),
        include_str!("fog_shafts.wgsl"),
    ] {
        s.push('\n');
        s.push_str(part);
    }
    s
}

/// Physical-only denoiser module.
pub fn denoise_shader_source() -> String {
    let mut s = String::from(physical_const_line(ShadingModel::Physical));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for part in [include_str!("env.wgsl"), include_str!("denoise.wgsl")] {
        s.push('\n');
        s.push_str(part);
    }
    s
}

/// Post-processing and bloom shader module (`env.wgsl` + `post.wgsl`, shared by both models).
pub fn post_shader_source() -> String {
    let mut s = String::from(include_str!("env.wgsl"));
    s.push('\n');
    s.push_str(include_str!("post.wgsl"));
    s
}

pub(crate) fn tex_array_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// G-buffer bind-group layout entries: 0-8 plus 9 (`mesh_prev`), 10 (`t_cell_runs`), 11 (`env`).
#[doc(hidden)]
pub fn gbuffer_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        uniform_entry(0),
        storage_ro_entry(1),
        storage_ro_entry(2),
        tex_float_entry(3, false),
        storage_ro_entry(4),
        storage_ro_entry(5),
        storage_ro_entry(6),
        tex_array_entry(7, false),
        tex_array_entry(8, false),
        storage_ro_entry(9),
        tex_uint_entry(10),
        uniform_entry(11),
    ]
}

/// Light-pass bind-group layout entries: stylised = 0-15, 17-19 plus 22, 23, 29; physical = 0-15, 17-31.
#[doc(hidden)]
pub fn light_layout_entries(m: ShadingModel) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = vec![
        uniform_entry(0),
        storage_ro_entry(1),
        storage_ro_entry(2),
        tex_float_entry(3, false),
        storage_ro_entry(4),
        storage_ro_entry(5),
        storage_ro_entry(6),
        tex_array_entry(7, true),
        tex_float_entry(8, false),
        storage_ro_entry(9),
        tex_float_entry(10, false),
        storage_ro_entry(11),
        tex_float_entry(12, false),
        tex_uint_entry(13),
        tex_float_entry(14, false),
        storage_ro_entry(15),
        uniform_entry(17),
        sampler_entry(18),
        tex_array_entry(19, true),
    ];
    match m {
        ShadingModel::Stylised => {
            entries.push(tex_array_entry(22, true));
            entries.push(uniform_entry(23));
            entries.push(tex_uint_entry(29));
        }
        ShadingModel::Physical => {
            entries.push(uniform_entry(20));
            entries.push(tex_float_entry(21, false));
            entries.push(tex_array_entry(22, true));
            entries.push(uniform_entry(23));
            entries.push(tex_float_entry(24, true));
            entries.push(sampler_entry(25));
            entries.push(tex_float_entry(26, false));
            entries.push(uniform_entry(27));
            entries.push(sampler_entry(28));
            entries.push(tex_uint_entry(29));
            entries.push(tex_float_entry(30, true));
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 31,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            });
        }
    }
    entries
}

/// Resolve-pass bind-group layout entries: stylised = 0-7; physical = 0-13.
#[doc(hidden)]
pub fn resolve_layout_entries(m: ShadingModel) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = vec![
        uniform_entry(0),
        tex_float_entry(1, false),
        tex_uint_entry(2),
        tex_float_entry(3, false),
        tex_float_entry(4, false),
        tex_float_entry(5, false),
        tex_float_entry(6, false),
        storage_ro_entry(7),
    ];
    if m == ShadingModel::Physical {
        entries.push(uniform_entry(8));
        entries.push(tex_float_entry(9, false));
        entries.push(tex_float_entry(10, false));
        entries.push(tex_float_entry(11, false));
        entries.push(tex_float_entry(12, true));
        entries.push(sampler_entry(13));
        entries.push(tex_float_entry(14, false));
    }
    entries
}

/// Targets that exist only in physical mode (inside `RenderTargets`).
pub(crate) struct PhysicalTargets {
    pub aux: wgpu::Texture,
    pub aux_view: wgpu::TextureView,
    pub sun_term: wgpu::Texture,
    pub sun_term_storage: wgpu::TextureView,
    pub sun_term_view: wgpu::TextureView,
}

impl PhysicalTargets {
    pub(crate) fn new(device: &wgpu::Device, render_size: (u32, u32)) -> Self {
        let rw = render_size.0.max(1);
        let rh = render_size.1.max(1);
        let aux = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-aux"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let aux_view = aux.create_view(&wgpu::TextureViewDescriptor::default());

        let sun_term = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-sun-term"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let sun_term_storage = sun_term.create_view(&wgpu::TextureViewDescriptor::default());
        let sun_term_view = sun_term.create_view(&wgpu::TextureViewDescriptor::default());
        Self { aux, aux_view, sun_term, sun_term_storage, sun_term_view }
    }

    /// List every texture this physical target set creates, with `memory::texture_bytes`;
    /// `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("manifold-aux", crate::memory::texture_bytes(&self.aux)),
            ("manifold-sun-term", crate::memory::texture_bytes(&self.sun_term)),
        ]
    }
}

fn oct_encode_n(n: [f32; 3]) -> [f32; 2] {
    let inv = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1.0e-6);
    let (mut px, mut py) = (n[0] * inv, n[1] * inv);
    if n[2] < 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        (px, py) = ((1.0 - py.abs()) * sx, (1.0 - px.abs()) * sy);
    }
    [px, py]
}

fn oct_decode_n(p: [f32; 2]) -> [f32; 3] {
    let nz = 1.0 - p[0].abs() - p[1].abs();
    let (mut nx, mut ny) = (p[0], p[1]);
    if nz < 0.0 {
        nx = (1.0 - p[1].abs()) * if p[0] >= 0.0 { 1.0 } else { -1.0 };
        ny = (1.0 - p[0].abs()) * if p[1] >= 0.0 { 1.0 } else { -1.0 };
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1.0e-12);
    [nx / len, ny / len, nz / len]
}

fn unpack_bits_11(a: f32) -> u32 {
    if a.is_nan() { 0 } else { a.round_ties_even().clamp(0.0, 2047.0) as u32 }
}

/// Rust twin of `pack_diff_alpha` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn pack_diff_alpha(n: [f32; 3], indirect_valid: bool) -> f32 {
    let p = oct_encode_n(n);
    let qx = ((p[0] * 0.5 + 0.5) * 31.0).round_ties_even().clamp(0.0, 31.0) as u32;
    let qy = ((p[1] * 0.5 + 0.5) * 31.0).round_ties_even().clamp(0.0, 31.0) as u32;
    let bits = qx | (qy << 5) | (u32::from(indirect_valid) << 10);
    bits as f32
}

/// Rust twin of `unpack_diff_alpha` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn unpack_diff_alpha(a: f32) -> ([f32; 3], bool) {
    let b = unpack_bits_11(a);
    let px = ((b & 31) as f32 / 31.0) * 2.0 - 1.0;
    let py = (((b >> 5) & 31) as f32 / 31.0) * 2.0 - 1.0;
    (oct_decode_n([px, py]), (b & 1024) != 0)
}

/// Bit 4 of `aux.a` (`AUX_FLAG_REACTIVE` in `light_phys.wgsl`): marks reactive pixels
/// (emissive, glass, flicker-lit) for physical TSR history attenuation.
#[doc(hidden)]
pub const AUX_FLAG_REACTIVE: u32 = 16;

/// Rust twin of `pack_aux_alpha_flags` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn pack_aux_alpha_flags(direct_valid: bool, class: u32, extra_flags: u32) -> f32 {
    let bits = u32::from(direct_valid) | ((class & 7) << 1) | (extra_flags & 0x7F0);
    bits as f32
}

/// Rust twin of `pack_aux_alpha` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn pack_aux_alpha(direct_valid: bool, class: u32) -> f32 {
    pack_aux_alpha_flags(direct_valid, class, 0)
}

/// Rust twin of `unpack_aux_alpha` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn unpack_aux_alpha(a: f32) -> (bool, u32) {
    let b = unpack_bits_11(a);
    ((b & 1) != 0, (b >> 1) & 7)
}

/// Rust twin of `aux_alpha_flags` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn unpack_aux_alpha_flags(a: f32) -> u32 {
    unpack_bits_11(a) & 0x7F0
}

/// Rust twin of `dir_in_hit_chart` in `light_decl.wgsl`.
#[doc(hidden)]
pub fn dir_in_hit_chart(d: [f32; 3], rot_code: u32, flip_x: bool) -> [f32; 3] {
    let mut xy = [if flip_x { -d[0] } else { d[0] }, d[1]];
    xy = match rot_code & 3 {
        1 => [-xy[1], xy[0]],
        2 => [-xy[0], -xy[1]],
        3 => [xy[1], -xy[0]],
        _ => xy,
    };
    [xy[0], xy[1], d[2]]
}

/// Rust twin of `dir_hit_to_root` in `light_phys.wgsl` (with explicit `camera_mirrored`).
#[doc(hidden)]
pub fn dir_hit_to_root(d: [f32; 3], rot_code: u32, flip_x: bool, camera_mirrored: bool) -> [f32; 3] {
    let mut xy = match rot_code & 3 {
        1 => [d[1], -d[0]],
        2 => [-d[0], -d[1]],
        3 => [-d[1], d[0]],
        _ => [d[0], d[1]],
    };
    if flip_x {
        xy[0] = -xy[0];
    }
    if camera_mirrored {
        xy[0] = -xy[0];
    }
    [xy[0], xy[1], d[2]]
}

/// Rust twin of `chart_code` in `light_phys.wgsl` (`gbuffer.wgsl`'s quarter-turn code).
#[doc(hidden)]
pub fn chart_code(basis_e1: [f32; 2], mirrored: bool, start_mirrored: bool) -> u32 {
    let rot_vec = if mirrored != start_mirrored { [-basis_e1[0], -basis_e1[1]] } else { basis_e1 };
    if rot_vec[1] > 0.5 {
        1
    } else if rot_vec[0] < -0.5 {
        2
    } else if rot_vec[1] < -0.5 {
        3
    } else {
        0
    }
}

/// Rust twin of `chart_basis` in `light_phys.wgsl` (inverse of `chart_code`).
#[doc(hidden)]
pub fn chart_basis(code: u32, flip: bool) -> [f32; 2] {
    let r = match code & 3 {
        1 => [0.0, 1.0],
        2 => [-1.0, 0.0],
        3 => [0.0, -1.0],
        _ => [1.0, 0.0],
    };
    if flip { [-r[0], -r[1]] } else { r }
}

/// Rust twin of `pending_chart` in `light_phys.wgsl` returning `(mirrored_bit, rot_code)`.
#[doc(hidden)]
pub fn pending_chart(mirrored: u32) -> (u32, u32) {
    (mirrored & 1, (mirrored >> 1) & 3)
}

/// Rust twin of `pack_pending_chart` in `light_phys.wgsl`.
#[doc(hidden)]
pub fn pack_pending_chart(mirrored: bool, code: u32) -> u32 {
    u32::from(mirrored) | ((code & 3) << 1)
}

/// The physical pipeline set (compiled on demand by [`crate::Renderer::prepare_physical`]).
pub(crate) struct PhysicalPipelines {
    pub gbuf_pipe: wgpu::RenderPipeline,
    pub light_bgl: wgpu::BindGroupLayout,
    pub light_pipe: wgpu::RenderPipeline,
    pub resolve_bgl: wgpu::BindGroupLayout,
    pub resolve_pipe: wgpu::RenderPipeline,
}

pub(crate) fn gbuffer_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_gbuffer"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_gbuffer"),
            compilation_options: Default::default(),
            targets: &[
                Some(color_target(wgpu::TextureFormat::Rgba32Float)),
                Some(color_target(wgpu::TextureFormat::Rg32Uint)),
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
            ],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn light_color_targets(m: ShadingModel) -> Vec<Option<wgpu::ColorTargetState>> {
    let mut targets = vec![
        Some(color_target(wgpu::TextureFormat::Rgba16Float)),
        Some(color_target(wgpu::TextureFormat::Rgba16Float)),
        Some(color_target(wgpu::TextureFormat::Rgba8Unorm)),
    ];
    if m == ShadingModel::Physical {
        targets.push(Some(color_target(wgpu::TextureFormat::Rgba16Float)));
    }
    targets
}

pub(crate) fn light_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    targets: &[Option<wgpu::ColorTargetState>],
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_light"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_light"),
            compilation_options: Default::default(),
            targets,
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn resolve_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_resolve"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_resolve"),
            compilation_options: Default::default(),
            targets: &[
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                Some(color_target(wgpu::TextureFormat::R32Float)),
                Some(color_target(wgpu::TextureFormat::Rg16Float)),
            ],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
