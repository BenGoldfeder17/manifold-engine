//! Multi-vendor GPU adapter discovery and RHI context creation (DX12, Vulkan, Apple Metal).

use manifold_upscale::GpuVendor;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPreference {
    /// Automatically pick the platform's primary high-performance graphics API
    /// (DX12/Vulkan on Windows, Vulkan on Linux, Metal on Apple Silicon macOS).
    #[default]
    Auto,
    Vulkan,
    Dx12,
    Metal,
}

impl BackendPreference {
    pub fn to_wgpu_backends(self) -> wgpu::Backends {
        match self {
            Self::Auto => wgpu::Backends::PRIMARY,
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Dx12 => wgpu::Backends::DX12,
            Self::Metal => wgpu::Backends::METAL,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdapterReport {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vendor: GpuVendor,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub supports_hardware_ray_query: bool,
    pub supports_dlss_ngx_build: bool,
    pub recommended_upscaler: String,
    /// Texture-array layers the adapter supports (the renderer requests up to 2,048).
    pub max_texture_array_layers: u32,
}

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub report: GpuAdapterReport,
}

pub fn build_adapter_report(adapter: &wgpu::Adapter) -> GpuAdapterReport {
    let info = adapter.get_info();
    let vendor = GpuVendor::from_id(info.vendor, info.backend);
    let features = adapter.features();
    let supports_rq = features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
    let has_ngx = manifold_upscale::dlss::compiled_with_ngx()
        && vendor == GpuVendor::Nvidia
        && info.backend == wgpu::Backend::Dx12;

    let recommended_upscaler = if has_ngx {
        "NVIDIA DLSS (NGX D3D12)"
    } else if vendor == GpuVendor::Apple {
        "Apple Metal TSR+RCAS (MetalFX-compatible)"
    } else {
        "Cross-Vendor FSR/TSR + FidelityFX RCAS"
    };

    GpuAdapterReport {
        name: info.name.clone(),
        vendor_id: info.vendor,
        device_id: info.device,
        vendor,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: if info.driver_info.is_empty() {
            info.driver.clone()
        } else {
            format!("{} ({})", info.driver, info.driver_info)
        },
        supports_hardware_ray_query: supports_rq,
        supports_dlss_ngx_build: has_ngx,
        recommended_upscaler: recommended_upscaler.into(),
        max_texture_array_layers: adapter.limits().max_texture_array_layers,
    }
}

/// Enumerate all available graphics adapters across Vulkan, DX12, and Metal on this machine.
pub fn enumerate_adapters() -> Vec<GpuAdapterReport> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
    adapters.iter().map(build_adapter_report).collect()
}

/// Environment variable that lowers the texture-array layer count [`required_limits`] requests
/// (for testing how content degrades on a smaller device, e.g. `MANIFOLD_MAX_TEXTURE_LAYERS=256`).
pub const TEXTURE_LAYERS_ENV: &str = "MANIFOLD_MAX_TEXTURE_LAYERS";

/// Texture-array layers to request: the adapter's limit capped at
/// [`manifold_assets::MAX_TEXTURE_LAYERS`] (2,048), never below the
/// [`manifold_assets::BASELINE_TEXTURE_LAYERS`] (256) every device has, optionally lowered by
/// [`TEXTURE_LAYERS_ENV`].
pub fn texture_layers_to_request(adapter_layers: u32, env_override: Option<&str>) -> u32 {
    let baseline = manifold_assets::BASELINE_TEXTURE_LAYERS as u32;
    let mut layers = adapter_layers.min(manifold_assets::MAX_TEXTURE_LAYERS as u32);
    if let Some(cap) = env_override.and_then(|v| v.trim().parse::<u32>().ok()) {
        layers = layers.min(cap);
    }
    layers.max(baseline)
}

/// Device limits the renderer should request: `wgpu::Limits::default()` raised to the adapter's
/// texture resolution and to [`texture_layers_to_request`] texture-array layers (mesh textures and
/// custom PBR overrides live in texture arrays; at the 256-layer default only 85 of the 128
/// material slots can be overridden).
pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let supported = adapter.limits();
    let mut limits = wgpu::Limits::default().using_resolution(supported.clone());
    let env = std::env::var(TEXTURE_LAYERS_ENV).ok();
    limits.max_texture_array_layers =
        texture_layers_to_request(supported.max_texture_array_layers, env.as_deref());
    limits
}

/// Create a headless high-performance GPU device across NVIDIA, AMD, Apple Silicon, or Intel.
pub fn create_headless_context(pref: BackendPreference) -> Result<GpuContext, String> {
    create_headless_context_with_texture_layers(pref, u32::MAX)
}

/// Like [`create_headless_context`], with the device's `max_texture_array_layers` capped at
/// `max_texture_layers` (never below the 256-layer baseline): for testing how content degrades
/// on a device with fewer texture-array layers.
pub fn create_headless_context_with_texture_layers(
    pref: BackendPreference,
    max_texture_layers: u32,
) -> Result<GpuContext, String> {
    let backends = pref.to_wgpu_backends();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            apply_limit_buckets: false,
        }))
    })
    .map_err(|e| format!("no compatible GPU adapter found for {pref:?}: {e}"))?;

    let info = adapter.get_info();
    let report = build_adapter_report(&adapter);
    let mut limits = required_limits(&adapter);
    limits.max_texture_array_layers = limits
        .max_texture_array_layers
        .min(max_texture_layers)
        .max(manifold_assets::BASELINE_TEXTURE_LAYERS as u32);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("manifold-gpu-device"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("failed to request GPU device '{}': {e}", info.name))?;

    Ok(GpuContext {
        instance,
        adapter,
        device,
        queue,
        info,
        report,
    })
}
