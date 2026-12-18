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
/// texture resolution, to [`texture_layers_to_request`] texture-array layers (mesh textures and
/// custom PBR overrides live in texture arrays; at the 256-layer default only 85 of the 128
/// material slots can be overridden), and to the adapter's `max_storage_buffer_binding_size` and
/// `max_buffer_size` (never below the defaults of 128 and 256 MiB): the per-frame mesh triangles,
/// BVH nodes and instances each live in one storage buffer, so these bound how many fit in a frame.
pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let supported = adapter.limits();
    let mut limits = wgpu::Limits::default().using_resolution(supported.clone());
    let env = std::env::var(TEXTURE_LAYERS_ENV).ok();
    limits.max_texture_array_layers = texture_layers_to_request(supported.max_texture_array_layers, env.as_deref());
    limits.max_storage_buffer_binding_size =
        supported.max_storage_buffer_binding_size.max(limits.max_storage_buffer_binding_size);
    limits.max_buffer_size = supported.max_buffer_size.max(limits.max_buffer_size);
    limits
}

/// Environment variable that turns optional GPU features off for testing the fallbacks:
/// `MANIFOLD_GPU_TIMESTAMPS=off` stops [`required_features`] asking for `TIMESTAMP_QUERY`.
pub const GPU_TIMESTAMPS_ENV: &str = "MANIFOLD_GPU_TIMESTAMPS";

/// Optional features the engine uses when an adapter offers them. None of them is ever required.
pub const OPTIONAL_FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY;

/// Features to request from an adapter offering `adapter_features`: the [`OPTIONAL_FEATURES`] it
/// has, minus `TIMESTAMP_QUERY` when `timestamps_env` (the value of [`GPU_TIMESTAMPS_ENV`]) is
/// `off`, `0` or `false` (case-insensitive, trimmed). Pure, for tests.
pub fn features_to_request(adapter_features: wgpu::Features, timestamps_env: Option<&str>) -> wgpu::Features {
    let mut features = adapter_features & OPTIONAL_FEATURES;
    if let Some(val) = timestamps_env
        && matches!(val.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false")
    {
        features.remove(wgpu::Features::TIMESTAMP_QUERY);
    }
    features
}

/// Features the renderer requests on `adapter` (every device-request site uses this):
/// `features_to_request(adapter.features(), env)`.
pub fn required_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let env = std::env::var(GPU_TIMESTAMPS_ENV).ok();
    features_to_request(adapter.features(), env.as_deref())
}

/// Environment variable that chooses the [`SoftwareGpuPolicy`]: `allow` or `force`.
pub const SOFTWARE_GPU_ENV: &str = "MANIFOLD_SOFTWARE_GPU";

/// Environment variable that hides every GPU from [`request_adapter`] when set to `1`, so the
/// call fails as it does on a machine without a hardware GPU. A test aid: `MANIFOLD_NO_GPU=1
/// cargo test --workspace` on a machine that has a GPU shows what a CI runner without one sees,
/// so a GPU test that fails there instead of skipping is found before it is pushed.
pub const NO_GPU_ENV: &str = "MANIFOLD_NO_GPU";

/// Whether a [`NO_GPU_ENV`] value hides the GPU: only `1` (surrounding white space ignored) does.
pub fn no_gpu_from_value(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// What to do with a software (CPU) adapter such as the Microsoft Basic Render Driver or
/// llvmpipe. The ray tracer needs minutes per frame there even at 160x90, and some drivers lose
/// the device outright, so by default a machine without a hardware GPU gets an error.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SoftwareGpuPolicy {
    /// Only hardware GPUs; a software adapter is an error. The default.
    #[default]
    Refuse,
    /// Use a software adapter when there is no hardware GPU (`MANIFOLD_SOFTWARE_GPU=allow`).
    Allow,
    /// Use the software adapter even when a hardware GPU exists (`MANIFOLD_SOFTWARE_GPU=force`):
    /// reproduces what a machine without a GPU does.
    Force,
}

impl SoftwareGpuPolicy {
    /// Parse a [`SOFTWARE_GPU_ENV`] value; anything but `allow` or `force` refuses.
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("allow") => Self::Allow,
            Some("force") => Self::Force,
            _ => Self::Refuse,
        }
    }

    /// The policy [`SOFTWARE_GPU_ENV`] selects.
    pub fn from_env() -> Self {
        Self::from_env_value(std::env::var(SOFTWARE_GPU_ENV).ok().as_deref())
    }
}

/// Whether the engine may render on an adapter of `device_type` named `name`: `Err` with a
/// readable message for a software (CPU) adapter under [`SoftwareGpuPolicy::Refuse`].
pub fn check_adapter_kind(name: &str, device_type: wgpu::DeviceType, policy: SoftwareGpuPolicy) -> Result<(), String> {
    if device_type == wgpu::DeviceType::Cpu && policy == SoftwareGpuPolicy::Refuse {
        return Err(format!(
            "no hardware GPU: the only adapter is the software renderer '{name}', which needs \
             minutes per frame; use `manifold shot --cpu` for a CPU preview, or set \
             {SOFTWARE_GPU_ENV}=allow to render on it anyway"
        ));
    }
    Ok(())
}

/// Pick the adapter the engine renders with: the fastest hardware GPU `instance` offers (one
/// that can present to `surface` when given). Software adapters follow
/// [`SoftwareGpuPolicy::from_env`]; using one prints a warning. With [`NO_GPU_ENV`] set to `1`
/// it finds no adapter at all.
pub fn request_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, String> {
    if no_gpu_from_value(std::env::var(NO_GPU_ENV).ok().as_deref()) {
        return Err(format!("no GPU adapter found: {NO_GPU_ENV}=1 hides every adapter"));
    }
    request_adapter_with_policy(instance, surface, SoftwareGpuPolicy::from_env())
}

/// [`request_adapter`] with an explicit policy.
pub fn request_adapter_with_policy(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    policy: SoftwareGpuPolicy,
) -> Result<wgpu::Adapter, String> {
    let request = |power_preference, force_fallback_adapter| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface: surface,
            force_fallback_adapter,
            apply_limit_buckets: false,
        }))
    };
    let software =
        || request(wgpu::PowerPreference::LowPower, true).map_err(|e| format!("no software GPU adapter found: {e}"));
    let adapter = match policy {
        SoftwareGpuPolicy::Force => software()?,
        SoftwareGpuPolicy::Allow => request(wgpu::PowerPreference::HighPerformance, false).or_else(|_| software())?,
        SoftwareGpuPolicy::Refuse => {
            request(wgpu::PowerPreference::HighPerformance, false).map_err(|e| format!("no GPU adapter found: {e}"))?
        }
    };
    let info = adapter.get_info();
    check_adapter_kind(&info.name, info.device_type, policy)?;
    if info.device_type == wgpu::DeviceType::Cpu {
        eprintln!(
            "manifold-render: warning: rendering on the software adapter '{}'; expect minutes per frame",
            info.name
        );
    }
    Ok(adapter)
}

/// Create a headless high-performance GPU device across NVIDIA, AMD, Apple Silicon, or Intel.
/// Fails on a machine with no hardware GPU unless [`SOFTWARE_GPU_ENV`] allows a software adapter.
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
    create_headless_context_with_caps(pref, max_texture_layers, u64::MAX)
}

/// `create_headless_context` with `max_storage_buffer_binding_size` capped at `max_storage_binding`
/// (never below 128 MiB, the wgpu default): for testing how big frames degrade on small devices.
pub fn create_headless_context_with_storage_limit(
    pref: BackendPreference,
    max_storage_binding: u64,
) -> Result<GpuContext, String> {
    create_headless_context_with_caps(pref, u32::MAX, max_storage_binding)
}

fn create_headless_context_with_caps(
    pref: BackendPreference,
    max_texture_layers: u32,
    max_storage_binding: u64,
) -> Result<GpuContext, String> {
    let backends = pref.to_wgpu_backends();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });

    let adapter =
        request_adapter(&instance, None).map_err(|e| format!("no usable GPU adapter for backend {pref:?}: {e}"))?;

    let info = adapter.get_info();
    let report = build_adapter_report(&adapter);
    let mut limits = required_limits(&adapter);
    limits.max_texture_array_layers =
        limits.max_texture_array_layers.min(max_texture_layers).max(manifold_assets::BASELINE_TEXTURE_LAYERS as u32);
    limits.max_storage_buffer_binding_size = limits
        .max_storage_buffer_binding_size
        .min(max_storage_binding)
        .max(wgpu::Limits::default().max_storage_buffer_binding_size);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("manifold-gpu-device"),
        required_features: required_features(&adapter),
        required_limits: limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| format!("failed to request GPU device '{}': {e}", info.name))?;

    Ok(GpuContext { instance, adapter, device, queue, info, report })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only `1` hides the GPU, and the error a hidden GPU gives is one the tests' skip helpers
    /// recognise as "no GPU" (`test_support::NO_GPU_MESSAGES`), so `MANIFOLD_NO_GPU=1` reproduces a
    /// CI runner without a GPU.
    #[test]
    fn no_gpu_switch_hides_the_gpu_only_for_the_value_one() {
        assert!(!no_gpu_from_value(None));
        assert!(!no_gpu_from_value(Some("")));
        assert!(!no_gpu_from_value(Some("0")));
        assert!(!no_gpu_from_value(Some("true")));
        assert!(no_gpu_from_value(Some("1")));
        assert!(no_gpu_from_value(Some(" 1 ")));
        let hidden = format!(
            "no usable GPU adapter for backend {:?}: no GPU adapter found: {NO_GPU_ENV}=1 hides every adapter",
            BackendPreference::Auto
        );
        assert!(crate::test_support::cli_stderr_means_no_gpu(&hidden));
    }

    #[test]
    fn software_gpu_policy_parses_allow_and_force_and_refuses_anything_else() {
        assert_eq!(SoftwareGpuPolicy::from_env_value(None), SoftwareGpuPolicy::Refuse);
        assert_eq!(SoftwareGpuPolicy::from_env_value(Some("")), SoftwareGpuPolicy::Refuse);
        assert_eq!(SoftwareGpuPolicy::from_env_value(Some("1")), SoftwareGpuPolicy::Refuse);
        assert_eq!(SoftwareGpuPolicy::from_env_value(Some("allow")), SoftwareGpuPolicy::Allow);
        assert_eq!(SoftwareGpuPolicy::from_env_value(Some(" Force ")), SoftwareGpuPolicy::Force);
    }

    #[test]
    fn a_software_adapter_is_refused_unless_the_policy_allows_it() {
        let warp = "Microsoft Basic Render Driver";
        let err = check_adapter_kind(warp, wgpu::DeviceType::Cpu, SoftwareGpuPolicy::Refuse).unwrap_err();
        assert!(err.contains(warp) && err.contains(SOFTWARE_GPU_ENV), "{err}");
        assert!(check_adapter_kind(warp, wgpu::DeviceType::Cpu, SoftwareGpuPolicy::Allow).is_ok());
        assert!(check_adapter_kind(warp, wgpu::DeviceType::Cpu, SoftwareGpuPolicy::Force).is_ok());
        // Hardware of every kind is always fine.
        for kind in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ] {
            assert!(check_adapter_kind("gpu", kind, SoftwareGpuPolicy::Refuse).is_ok());
        }
    }

    #[test]
    fn features_to_request_respects_adapter_and_env() {
        let offered = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::SHADER_F16;
        assert_eq!(features_to_request(offered, None), wgpu::Features::TIMESTAMP_QUERY);
        assert_eq!(features_to_request(wgpu::Features::empty(), None), wgpu::Features::empty());
        for off in [" OFF ", "0", "false", "False"] {
            assert_eq!(features_to_request(offered, Some(off)), wgpu::Features::empty());
        }
        assert_eq!(features_to_request(offered, Some("on")), wgpu::Features::TIMESTAMP_QUERY);
    }
}
