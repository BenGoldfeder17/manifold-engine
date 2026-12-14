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
            ("light.wgsl", include_str!("light.wgsl")),
        ],
    }
}

/// Ordered resolve-pass WGSL files after `PHYSICAL` and the prelude.
#[doc(hidden)]
pub fn resolve_files(m: ShadingModel) -> &'static [(&'static str, &'static str)] {
    match m {
        ShadingModel::Stylised => &[("resolve.wgsl", include_str!("resolve.wgsl"))],
        ShadingModel::Physical => &[("resolve.wgsl", include_str!("resolve.wgsl"))],
    }
}

pub fn gbuffer_shader_source_for(m: ShadingModel) -> String {
    let mut s = String::from(physical_const_line(m));
    s.push('\n');
    s.push_str(&manifold_core::wgsl::prelude());
    for &(_, part) in gbuffer_files(m) {
        s.push('\n');
        s.push_str(part);
    }
    s
}

pub fn light_shader_source_for(m: ShadingModel) -> String {
    let mut s = String::from(physical_const_line(m));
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
        include_str!("probe.wgsl"),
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

/// Light-pass bind-group layout entries: stylised = 0-19 plus 22, 23, 29; physical = 0-30.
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
        tex_array_entry(16, true),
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
        }
    }
    entries
}

/// The physical pipeline set (compiled on demand by [`crate::Renderer::prepare_physical`]).
pub(crate) struct PhysicalPipelines {
    pub gbuf_pipe: wgpu::RenderPipeline,
    pub light_bgl: wgpu::BindGroupLayout,
    pub light_pipe: wgpu::RenderPipeline,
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
