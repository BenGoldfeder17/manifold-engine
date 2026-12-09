//! Optional NVIDIA NGX D3D12 DLSS Super Resolution & DLAA backend (`cfg(manifold_has_ngx)`).
//!
//! When built without the proprietary NVIDIA DLSS SDK (the default for `git clone && cargo build`),
//! provides zero-cost no-op stubs so `manifold-upscale` compiles cleanly on every OS and architecture.

use crate::QualityPreset;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DlssProbeInfo {
    pub compiled_with_ngx: bool,
    pub available_on_device: bool,
}

#[cfg(manifold_has_ngx)]
mod imp {
    use super::*;
    use std::ffi::{CString, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use wgpu::hal::api::Dx12;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventA, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const NGX_SUCCESS: u32 = 0x1;
    const FLAG_IS_HDR: i32 = 1 << 0;
    const FLAG_MV_LOW_RES: i32 = 1 << 1;
    const FLAG_AUTO_EXPOSURE: i32 = 1 << 6;
    const PROJECT_GUID: &str = "7b8f2c14-9a4e-4d3b-8e21-51c92a47d613";

    #[repr(C)]
    #[derive(Default)]
    struct NgxCaps {
        available: i32,
        needs_updated_driver: i32,
        min_driver_major: u32,
        min_driver_minor: u32,
        feature_init_result: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct NgxOptimal {
        render_w: u32,
        render_h: u32,
        max_w: u32,
        max_h: u32,
        min_w: u32,
        min_h: u32,
        sharpness: f32,
    }

    unsafe extern "C" {
        fn manifold_ngx_init(
            project_id: *const c_char,
            engine_version: *const c_char,
            log_dir: *const u16,
            dll_dir: *const u16,
            dev: *mut c_void,
        ) -> u32;
        fn manifold_ngx_caps(out: *mut NgxCaps) -> i32;
        fn manifold_ngx_optimal(out_w: u32, out_h: u32, quality: i32, out: *mut NgxOptimal) -> u32;
        fn manifold_ngx_create(
            list: *mut c_void,
            render_w: u32,
            render_h: u32,
            out_w: u32,
            out_h: u32,
            quality: i32,
            flags: i32,
            params: *mut *mut c_void,
            handle: *mut *mut c_void,
        ) -> u32;
        fn manifold_ngx_eval(
            list: *mut c_void,
            handle: *mut c_void,
            params: *mut c_void,
            color: *mut c_void,
            depth: *mut c_void,
            motion: *mut c_void,
            output: *mut c_void,
            jitter_x: f32,
            jitter_y: f32,
            mv_scale_x: f32,
            mv_scale_y: f32,
            render_w: u32,
            render_h: u32,
            reset: i32,
        ) -> u32;
        fn manifold_ngx_release(handle: *mut c_void, params: *mut c_void) -> u32;
        fn manifold_ngx_shutdown(dev: *mut c_void) -> u32;
    }

    fn wide_nul(p: &Path) -> Vec<u16> {
        p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    }

    fn quality_to_ngx(q: QualityPreset) -> i32 {
        match q {
            QualityPreset::NativeAA => 5,         // DLAA
            QualityPreset::Quality => 2,          // MaxQuality
            QualityPreset::Balanced => 1,         // Balanced
            QualityPreset::Performance => 0,      // MaxPerf
            QualityPreset::UltraPerformance => 3, // UltraPerformance
        }
    }

    pub struct DlssBackend {
        d3d: ID3D12Device,
        rawq: ID3D12CommandQueue,
        allocs: [ID3D12CommandAllocator; 3],
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        fence_val: u64,
        slot_fence: [u64; 3],
        frame_no: u64,
        handle: *mut c_void,
        params: *mut c_void,
        cur_sizes: ((u32, u32), (u32, u32), QualityPreset),
        /// Sizes/preset whose feature creation or evaluation failed: not retried until they change.
        failed_key: Option<((u32, u32), (u32, u32), QualityPreset)>,
        raw_out: Option<ID3D12Resource>,
        pub wrapped_out: Option<wgpu::Texture>,
    }

    unsafe impl Send for DlssBackend {}
    unsafe impl Sync for DlssBackend {}

    impl DlssBackend {
        pub fn try_new(device: &wgpu::Device, queue: &wgpu::Queue, vendor_id: u32) -> Option<Self> {
            if vendor_id != 0x10DE {
                return None;
            }
            let d3d: ID3D12Device = unsafe { device.as_hal::<Dx12>()?.raw_device().clone() };
            let rawq: ID3D12CommandQueue = unsafe { queue.as_hal::<Dx12>()?.as_raw().clone() };

            unsafe {
                // Create every D3D12 object before NGX so no failure path below leaves NGX initialised.
                let a0: ID3D12CommandAllocator =
                    d3d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let a1: ID3D12CommandAllocator =
                    d3d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let a2: ID3D12CommandAllocator =
                    d3d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = d3d
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a0, None)
                    .ok()?;
                list.Close().ok()?;
                let fence: ID3D12Fence = d3d.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;

                let _ = std::env::var_os("__NGX_DISABLE_UPDATER");
                let log_dir = std::env::temp_dir().join("manifold-ngx");
                let _ = std::fs::create_dir_all(&log_dir);
                let log_w = wide_nul(&log_dir);

                let dll_dir = std::env::var("DLSS_DLL_DIR")
                    .ok()
                    .map(std::path::PathBuf::from);
                let dll_w = dll_dir.as_deref().map(wide_nul);
                let dll_ptr = dll_w.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null());

                let pid = CString::new(PROJECT_GUID).ok()?;
                let ver = CString::new(env!("CARGO_PKG_VERSION")).ok()?;
                let r = manifold_ngx_init(
                    pid.as_ptr(),
                    ver.as_ptr(),
                    log_w.as_ptr(),
                    dll_ptr,
                    d3d.as_raw(),
                );
                if r != NGX_SUCCESS {
                    return None;
                }
                let mut caps = NgxCaps::default();
                if manifold_ngx_caps(&mut caps) == 0 || caps.available != 1 {
                    let _ = manifold_ngx_shutdown(d3d.as_raw());
                    return None;
                }

                Some(Self {
                    d3d,
                    rawq,
                    allocs: [a0, a1, a2],
                    list,
                    fence,
                    fence_val: 0,
                    slot_fence: [0; 3],
                    frame_no: 0,
                    handle: std::ptr::null_mut(),
                    params: std::ptr::null_mut(),
                    cur_sizes: ((0, 0), (0, 0), QualityPreset::Quality),
                    failed_key: None,
                    raw_out: None,
                    wrapped_out: None,
                })
            }
        }

        pub fn optimal_render_size(&self, out_w: u32, out_h: u32, preset: QualityPreset) -> Option<(u32, u32)> {
            let mut opt = NgxOptimal::default();
            let r = unsafe { manifold_ngx_optimal(out_w, out_h, quality_to_ngx(preset), &mut opt) };
            if r == NGX_SUCCESS && opt.render_w > 0 && opt.render_h > 0 {
                Some((opt.render_w, opt.render_h))
            } else {
                None
            }
        }

        fn wait_fence(&self, target: u64) {
            unsafe {
                if self.fence.GetCompletedValue() >= target {
                    return;
                }
                if let Ok(ev) = CreateEventA(None, false, false, None) {
                    if self.fence.SetEventOnCompletion(target, ev).is_ok() {
                        let _ = WaitForSingleObject(ev, INFINITE);
                    }
                    let _ = CloseHandle(ev);
                }
            }
        }

        pub fn ensure_feature(
            &mut self,
            device: &wgpu::Device,
            render_size: (u32, u32),
            output_size: (u32, u32),
            preset: QualityPreset,
        ) -> bool {
            let key = (render_size, output_size, preset);
            if self.failed_key == Some(key) {
                // Failed before for exactly this configuration: do not stall the GPU retrying every frame.
                return false;
            }
            if !self.handle.is_null() && self.cur_sizes == key && self.wrapped_out.is_some() {
                return true;
            }
            let ok = self.create_feature(device, key);
            if !ok {
                self.failed_key = Some(key);
                self.raw_out = None;
                self.wrapped_out = None;
                if !self.handle.is_null() || !self.params.is_null() {
                    let _ = unsafe { manifold_ngx_release(self.handle, self.params) };
                    self.handle = std::ptr::null_mut();
                    self.params = std::ptr::null_mut();
                }
            }
            ok
        }

        fn create_feature(
            &mut self,
            device: &wgpu::Device,
            key: ((u32, u32), (u32, u32), QualityPreset),
        ) -> bool {
            let (render_size, output_size, preset) = key;
            unsafe {
                self.fence_val += 1;
                let _ = self.rawq.Signal(&self.fence, self.fence_val);
                self.wait_fence(self.fence_val);

                if !self.handle.is_null() || !self.params.is_null() {
                    let _ = manifold_ngx_release(self.handle, self.params);
                    self.handle = std::ptr::null_mut();
                    self.params = std::ptr::null_mut();
                }

                // Allocate raw UAV output texture so wgpu never zero-clears NGX output.
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Alignment: 0,
                    Width: output_size.0 as u64,
                    Height: output_size.1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                };
                let mut raw_tex: Option<ID3D12Resource> = None;
                if self
                    .d3d
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        None,
                        &mut raw_tex,
                    )
                    .is_err()
                {
                    return false;
                }
                let raw_tex = match raw_tex {
                    Some(t) => t,
                    None => return false,
                };
                let size = wgpu::Extent3d {
                    width: output_size.0,
                    height: output_size.1,
                    depth_or_array_layers: 1,
                };
                let hal_tex = wgpu::hal::dx12::Device::texture_from_raw(
                    raw_tex.clone(),
                    wgpu::TextureFormat::Rgba16Float,
                    wgpu::TextureDimension::D2,
                    size,
                    1,
                    1,
                );
                let wgpu_tex = device.create_texture_from_hal::<Dx12>(
                    hal_tex,
                    &wgpu::TextureDescriptor {
                        label: Some("manifold-dlss-out"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::STORAGE_BINDING,
                        view_formats: &[],
                    },
                );

                if self.allocs[0].Reset().is_err() || self.list.Reset(&self.allocs[0], None).is_err()
                {
                    return false;
                }
                let flags = FLAG_IS_HDR | FLAG_MV_LOW_RES | FLAG_AUTO_EXPOSURE;
                let rc = manifold_ngx_create(
                    self.list.as_raw(),
                    render_size.0,
                    render_size.1,
                    output_size.0,
                    output_size.1,
                    quality_to_ngx(preset),
                    flags,
                    &mut self.params,
                    &mut self.handle,
                );
                let _ = self.list.Close();
                if rc != NGX_SUCCESS {
                    return false;
                }
                if let Ok(cmd) = self.list.cast::<ID3D12CommandList>() {
                    self.rawq.ExecuteCommandLists(&[Some(cmd)]);
                    self.fence_val += 1;
                    let _ = self.rawq.Signal(&self.fence, self.fence_val);
                    self.wait_fence(self.fence_val);
                }
                self.raw_out = Some(raw_tex);
                self.wrapped_out = Some(wgpu_tex);
                self.cur_sizes = key;
                true
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn evaluate(
            &mut self,
            color: &wgpu::Texture,
            depth: &wgpu::Texture,
            motion: &wgpu::Texture,
            jitter: [f32; 2],
            render_size: (u32, u32),
            reset: bool,
        ) -> bool {
            let Some(raw_out) = self.raw_out.clone() else {
                return false;
            };
            let raw_color = match unsafe { color.as_hal::<Dx12>() } {
                Some(t) => unsafe { t.raw_resource().clone() },
                None => return false,
            };
            let raw_depth = match unsafe { depth.as_hal::<Dx12>() } {
                Some(t) => unsafe { t.raw_resource().clone() },
                None => return false,
            };
            let raw_motion = match unsafe { motion.as_hal::<Dx12>() } {
                Some(t) => unsafe { t.raw_resource().clone() },
                None => return false,
            };

            unsafe {
                let slot = (self.frame_no % 3) as usize;
                self.wait_fence(self.slot_fence[slot]);
                if self.allocs[slot].Reset().is_err()
                    || self.list.Reset(&self.allocs[slot], None).is_err()
                {
                    return false;
                }

                // Evaluated with proven sign (-jitter_x, -jitter_y) and MV scale (render_w, render_h).
                // Motion vectors are jitter-free (measured from the jittered sample position in
                // gbuffer.wgsl), so the MVJittered creation flag is deliberately not set.
                let r = manifold_ngx_eval(
                    self.list.as_raw(),
                    self.handle,
                    self.params,
                    raw_color.as_raw(),
                    raw_depth.as_raw(),
                    raw_motion.as_raw(),
                    raw_out.as_raw(),
                    -jitter[0],
                    -jitter[1],
                    render_size.0 as f32,
                    render_size.1 as f32,
                    render_size.0,
                    render_size.1,
                    if reset { 1 } else { 0 },
                );
                let _ = self.list.Close();
                if let Ok(cmd) = self.list.cast::<ID3D12CommandList>() {
                    self.rawq.ExecuteCommandLists(&[Some(cmd)]);
                    self.fence_val += 1;
                    let _ = self.rawq.Signal(&self.fence, self.fence_val);
                    self.slot_fence[slot] = self.fence_val;
                    self.frame_no += 1;
                }
                if r != NGX_SUCCESS {
                    // Latch: fall back to TSR until the sizes or preset change.
                    self.failed_key = Some(self.cur_sizes);
                }
                r == NGX_SUCCESS
            }
        }
    }

    impl Drop for DlssBackend {
        fn drop(&mut self) {
            unsafe {
                self.fence_val += 1;
                let _ = self.rawq.Signal(&self.fence, self.fence_val);
                self.wait_fence(self.fence_val);
                if !self.handle.is_null() || !self.params.is_null() {
                    let _ = manifold_ngx_release(self.handle, self.params);
                }
                let _ = manifold_ngx_shutdown(self.d3d.as_raw());
            }
        }
    }
}

#[cfg(manifold_has_ngx)]
pub use imp::DlssBackend;

#[cfg(not(manifold_has_ngx))]
pub struct DlssBackend {
    pub wrapped_out: Option<wgpu::Texture>,
}

#[cfg(not(manifold_has_ngx))]
impl DlssBackend {
    pub fn try_new(_device: &wgpu::Device, _queue: &wgpu::Queue, _vendor_id: u32) -> Option<Self> {
        None
    }

    pub fn optimal_render_size(
        &self,
        _out_w: u32,
        _out_h: u32,
        _preset: QualityPreset,
    ) -> Option<(u32, u32)> {
        None
    }

    pub fn ensure_feature(
        &mut self,
        _device: &wgpu::Device,
        _render_size: (u32, u32),
        _output_size: (u32, u32),
        _preset: QualityPreset,
    ) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        _color: &wgpu::Texture,
        _depth: &wgpu::Texture,
        _motion: &wgpu::Texture,
        _jitter: [f32; 2],
        _render_size: (u32, u32),
        _reset: bool,
    ) -> bool {
        false
    }
}

pub const fn compiled_with_ngx() -> bool {
    cfg!(manifold_has_ngx)
}
