#![allow(dead_code)]

use manifold_core::gpu::GpuCell;
use manifold_core::view::Camera;
use manifold_render::env_map::{EnvironmentMap, uv_to_dir};
use manifold_render::{ENV_MAP_HEIGHT, ENV_MAP_WIDTH, EnvMapTexture, GpuContext, env_sampler};
use std::num::NonZeroU64;

/// Builder for a raw 512-byte `EnvUniforms` buffer matching the fixed GPU offsets.
#[derive(Clone)]
pub struct EnvBytes {
    bytes: [u8; 512],
}

impl Default for EnvBytes {
    fn default() -> Self {
        let mut s = Self { bytes: [0u8; 512] };
        s.set_exposure([1.0, 0.0, 1.0, 1.0]);
        s.set_ground([0.3, 0.3, 0.3, 1.0]);
        s
    }
}

impl EnvBytes {
    fn write_f32x4(&mut self, offset: usize, v: [f32; 4]) {
        self.bytes[offset..offset + 16].copy_from_slice(bytemuck::bytes_of(&v));
    }

    fn write_u32x4(&mut self, offset: usize, v: [u32; 4]) {
        self.bytes[offset..offset + 16].copy_from_slice(bytemuck::bytes_of(&v));
    }

    pub fn set_exposure(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(0, v);
        self
    }

    pub fn set_sun_dir_radius(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(16, v);
        self
    }

    pub fn set_sun_radiance(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(32, v);
        self
    }

    pub fn set_sky_sh(&mut self, sh: &[[f32; 3]; 9]) -> &mut Self {
        for (i, c) in sh.iter().enumerate() {
            self.write_f32x4(48 + i * 16, [c[0], c[1], c[2], 0.0]);
        }
        self
    }

    pub fn set_fog(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(192, v);
        self
    }

    pub fn set_fog_height(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(208, v);
        self
    }

    pub fn set_flags(&mut self, v: [u32; 4]) -> &mut Self {
        self.write_u32x4(272, v);
        self
    }

    pub fn set_ground(&mut self, v: [f32; 4]) -> &mut Self {
        self.write_f32x4(288, v);
        self
    }

    pub fn as_bytes(&self) -> &[u8; 512] {
        &self.bytes
    }
}

/// Assemble a compute-shader WGSL module containing the prelude, `EnvUniforms`, harness bindings
/// (`env`, `t_env_map`, `s_env`, `cells`, `inputs`, `outputs`), `extra_files`, and `entry`.
pub fn harness_module(extra_files: &[&str], entry: &str) -> String {
    let mut s = String::from("const PHYSICAL: bool = true;\n");
    s.push_str(&manifold_core::wgsl::prelude());
    s.push('\n');
    s.push_str(include_str!("../../src/env.wgsl"));
    s.push_str(
        "
@group(0) @binding(0) var<uniform> env: EnvUniforms;
@group(0) @binding(1) var t_env_map: texture_2d<f32>;
@group(0) @binding(2) var s_env: sampler;
@group(0) @binding(3) var<storage, read> cells: array<Cell>;
@group(0) @binding(4) var<storage, read> inputs: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> outputs: array<vec4<f32>>;
",
    );
    for file in extra_files {
        s.push('\n');
        s.push_str(file);
    }
    s.push('\n');
    s.push_str(entry);
    s
}

/// Run a compute harness module built by [`harness_module`] over `inputs` and return `outputs`.
pub fn run(
    ctx: &GpuContext,
    module_src: &str,
    env_bytes: &[u8; 512],
    map: &EnvMapTexture,
    cells: &[GpuCell],
    inputs: &[[f32; 4]],
) -> Vec<[f32; 4]> {
    let n = inputs.len();
    if n == 0 {
        return Vec::new();
    }

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sky-harness-shader"),
        source: wgpu::ShaderSource::Wgsl(module_src.into()),
    });

    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sky-harness-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(512),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pl = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sky-harness-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("sky-harness-pipe"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let env_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-env"),
        size: 512,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&env_buf, 0, env_bytes);

    let fallback_cell = [GpuCell::zeroed_cell()];
    let cell_slice = if cells.is_empty() { &fallback_cell[..] } else { cells };
    let cell_bytes = bytemuck::cast_slice(cell_slice);
    let cells_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-cells"),
        size: cell_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&cells_buf, 0, cell_bytes);

    let in_bytes = bytemuck::cast_slice(inputs);
    let in_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-in"),
        size: in_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&in_buf, 0, in_bytes);

    let out_size = (n * 16) as u64;
    let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-read"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let sampler = env_sampler(&ctx.device);
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sky-harness-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: env_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&map.view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: cells_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: in_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
        ],
    });

    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sky-harness-enc") });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sky-harness-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, out_size);
    ctx.queue.submit(Some(enc.finish()));

    let slice = read_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map sky-harness readback buffer");
    let mapped = slice.get_mapped_range().expect("mapped sky-harness buffer");
    let result: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    read_buf.unmap();
    result
}

/// Pure-integer IEEE 754 binary16 -> binary32 decoder.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }
}

/// Read back one mip level of an [`EnvMapTexture`] as linear RGB `f32` texels.
pub fn read_level(ctx: &GpuContext, map: &EnvMapTexture, level: u32) -> Vec<[f32; 3]> {
    let w = (ENV_MAP_WIDTH >> level).max(1);
    let h = (ENV_MAP_HEIGHT >> level).max(1);
    let unpadded_bpr = w * 8;
    let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
    let size = u64::from(padded_bpr) * u64::from(h);

    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sky-harness-level-read"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sky-level-copy") });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &map.texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded_bpr), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc.finish()));

    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map env level readback buffer");
    let mapped = slice.get_mapped_range().expect("mapped env level buffer");

    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..(h as usize) {
        let row = &mapped[y * (padded_bpr as usize)..y * (padded_bpr as usize) + (unpadded_bpr as usize)];
        for px in row.as_chunks::<8>().0 {
            let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
            let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
            let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
            out.push([r, g, b]);
        }
    }
    drop(mapped);
    buf.unmap();
    out
}

trait ZeroedCellExt {
    fn zeroed_cell() -> Self;
}

impl ZeroedCellExt for GpuCell {
    fn zeroed_cell() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

/// Smooth three-hue synthetic environment map (values ~10..5000, no sun peak).
pub fn smooth_test_map(w: u32, h: u32) -> EnvironmentMap {
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            let up = (d[2] * 0.5 + 0.5).clamp(0.0, 1.0);
            let az_r = (0.5 + 0.5 * d[0]).clamp(0.0, 1.0);
            let az_g = (0.5 + 0.5 * d[1]).clamp(0.0, 1.0);
            let r = 120.0 + 1800.0 * az_r * (0.2 + 0.8 * (1.0 - up * 0.5));
            let g = 150.0 + 2400.0 * az_g * (0.3 + 0.7 * up);
            let b = 200.0 + 4200.0 * up * up + 400.0 * (1.0 - az_r);
            texels.push([r, g, b]);
        }
    }
    EnvironmentMap::new(w, h, texels).unwrap()
}

/// Primary camera ray direction at pixel `(x, y)` (zero jitter, matching `gbuffer.wgsl`).
pub fn camera_ray_dir(cam: &Camera, x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let (fwd, right, up) = cam.basis();
    let ndc_x = ((x as f32 + 0.5) / (w as f32)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((y as f32 + 0.5) / (h as f32)) * 2.0;
    let tan_half = (cam.fov_y * 0.5).tan();
    let aspect = (w as f32) / (h as f32);
    let dx = fwd[0] + (right[0] * (ndc_x * aspect) + up[0] * ndc_y) * tan_half;
    let dy = fwd[1] + (right[1] * (ndc_x * aspect) + up[1] * ndc_y) * tan_half;
    let dz = fwd[2] + (right[2] * (ndc_x * aspect) + up[2] * ndc_y) * tan_half;
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    [dx / len, dy / len, dz / len]
}
