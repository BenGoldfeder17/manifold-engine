use manifold_core::view::ToneMapper;
use manifold_render::fixtures::{self, FixtureId};
use manifold_render::{GpuContext, PassId, RayQuality, RenderConfig, UpscaleMode, post_shader_source, test_support};

const ROWS: [[f32; 3]; 8] = [
    [1.0, 0.0, 0.0],    // red
    [0.0, 1.0, 0.0],    // green
    [0.0, 0.0, 1.0],    // blue
    [1.0, 0.5, 0.1],    // orange
    [0.0, 1.0, 1.0],    // cyan
    [1.0, 0.0, 1.0],    // magenta
    [0.8, 0.5, 0.4],    // skin
    [0.18, 0.18, 0.18], // grey
];

const COLS: u32 = 64;

fn col_scale(k: u32) -> f32 {
    (-7.0 + 17.0 * (k as f32) / 63.0).exp2()
}

fn srgb_eotf_ch(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn srgb_eotf(c: [f32; 3]) -> [f32; 3] {
    [srgb_eotf_ch(c[0]), srgb_eotf_ch(c[1]), srgb_eotf_ch(c[2])]
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    if c > 0.0031308 { 1.055 * c.max(0.0).powf(1.0 / 2.4) - 0.055 } else { c * 12.92 }
}

fn linear_to_srgb(c: [f32; 3]) -> [f32; 3] {
    [linear_to_srgb_ch(c[0]), linear_to_srgb_ch(c[1]), linear_to_srgb_ch(c[2])]
}

fn rec709_luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn hue_deg(c: [f32; 3]) -> f32 {
    let y = 3.0_f32.sqrt() * (c[1] - c[2]);
    let x = 2.0 * c[0] - c[1] - c[2];
    y.atan2(x).to_degrees()
}

fn hue_diff_deg(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

fn mat3_col_mul(cols: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    ]
}

fn agx_contrast_twin(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
}

fn agx_display_twin(c: [f32; 3], punchy: bool) -> [f32; 3] {
    let inset = [
        [0.842_479_06, 0.042_328_24, 0.042_375_655],
        [0.078_433_6, 0.878_468_64, 0.078_433_6],
        [0.079_223_75, 0.079_166_13, 0.879_143],
    ];
    let outset = [
        [1.196_879, -0.052_896_85, -0.052_971_635],
        [-0.098_020_88, 1.151_903_1, -0.098_043_45],
        [-0.099_029_74, -0.098_961_18, 1.151_073_7],
    ];
    let min_ev = -12.47393_f32;
    let max_ev = 4.026069_f32;
    let c = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
    let mut v = mat3_col_mul(inset, c);
    for ch in &mut v {
        let lv = ch.max(1.0e-10).log2().clamp(min_ev, max_ev);
        *ch = agx_contrast_twin((lv - min_ev) / (max_ev - min_ev));
    }
    if punchy {
        let luma = rec709_luma(v);
        for ch in &mut v {
            let p = ch.max(0.0).powf(1.35);
            *ch = luma + 1.4 * (p - luma);
        }
    }
    let out = mat3_col_mul(outset, v);
    [out[0].clamp(0.0, 1.0), out[1].clamp(0.0, 1.0), out[2].clamp(0.0, 1.0)]
}

fn khronos_neutral_twin(c_in: [f32; 3]) -> [f32; 3] {
    let start = 0.76_f32;
    let desat = 0.15_f32;
    let mut c = [c_in[0].max(0.0), c_in[1].max(0.0), c_in[2].max(0.0)];
    let x = c[0].min(c[1].min(c[2]));
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    for ch in &mut c {
        *ch -= offset;
    }
    let peak = c[0].max(c[1].max(c[2]));
    if peak < start {
        return linear_to_srgb([c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    let scale = new_peak / peak;
    for ch in &mut c {
        *ch *= scale;
    }
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    for ch in &mut c {
        *ch = *ch * (1.0 - g) + new_peak * g;
    }
    linear_to_srgb([c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)])
}

fn read_rgba32f(ctx: &GpuContext, tex: &wgpu::Texture, w: u32, h: u32) -> Vec<[f32; 4]> {
    let bpp = 16u32;
    let unpadded = w * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r25-readback"),
        size: u64::from(padded) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r25-copy") });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc.finish()));
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let row_start = (y * padded) as usize;
        let row = &mapped[row_start..row_start + unpadded as usize];
        for px in row.as_chunks::<16>().0 {
            out.push([
                f32::from_le_bytes(px[0..4].try_into().unwrap()),
                f32::from_le_bytes(px[4..8].try_into().unwrap()),
                f32::from_le_bytes(px[8..12].try_into().unwrap()),
                f32::from_le_bytes(px[12..16].try_into().unwrap()),
            ]);
        }
    }
    drop(mapped);
    buf.unmap();
    out
}

fn run_post_fragment(ctx: &GpuContext, extra_wgsl: &str, entry: &str, w: u32, h: u32) -> Vec<[f32; 4]> {
    let mut src = post_shader_source();
    src.push('\n');
    src.push_str(extra_wgsl);
    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let empty_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("r25-empty-layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipe = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&empty_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_post"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r25-target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r25-enc") });
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(entry),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        pass.draw(0..3, 0..1);
    }
    ctx.queue.submit(Some(enc.finish()));
    read_rgba32f(ctx, &tex, w, h)
}

fn tone_wgsl(mapper: u32) -> String {
    format!(
        r#"
const R25_MAPPER: u32 = {mapper}u;
fn r25_input(pos: vec2<f32>) -> vec3<f32> {{
  let k = u32(pos.x);
  let row = u32(pos.y);
  let scale = exp2(-7.0 + 17.0 * f32(k) / 63.0);
  var base = vec3<f32>(0.18, 0.18, 0.18);
  switch row {{
    case 0u: {{ base = vec3<f32>(1.0, 0.0, 0.0); }}
    case 1u: {{ base = vec3<f32>(0.0, 1.0, 0.0); }}
    case 2u: {{ base = vec3<f32>(0.0, 0.0, 1.0); }}
    case 3u: {{ base = vec3<f32>(1.0, 0.5, 0.1); }}
    case 4u: {{ base = vec3<f32>(0.0, 1.0, 1.0); }}
    case 5u: {{ base = vec3<f32>(1.0, 0.0, 1.0); }}
    case 6u: {{ base = vec3<f32>(0.8, 0.5, 0.4); }}
    default: {{ base = vec3<f32>(0.18, 0.18, 0.18); }}
  }}
  return base * scale;
}}
@fragment
fn fs_r25_tone(in: VsOut) -> @location(0) vec4<f32> {{
  return vec4<f32>(tone_map_display(r25_input(in.pos.xy), R25_MAPPER), 1.0);
}}
@fragment
fn fs_r25_aces_old(in: VsOut) -> @location(0) vec4<f32> {{
  return vec4<f32>(linear_to_srgb(aces_filmic(r25_input(in.pos.xy))), 1.0);
}}
"#
    )
}

fn dither_wgsl(frame: u32) -> String {
    format!(
        r#"
const R25_FRAME: u32 = {frame}u;
@fragment
fn fs_r25_dither(in: VsOut) -> @location(0) vec4<f32> {{
  let x = f32(u32(in.pos.x));
  let v = (100.0 + 4.0 * x / 63.0) / 255.0;
  let d = post_dither(vec3<f32>(v), vec2<u32>(in.pos.xy), R25_FRAME);
  return vec4<f32>(round(255.0 * d), 1.0);
}}
@fragment
fn fs_r25_plain(in: VsOut) -> @location(0) vec4<f32> {{
  let x = f32(u32(in.pos.x));
  let v = (100.0 + 4.0 * x / 63.0) / 255.0;
  return vec4<f32>(round(255.0 * vec3<f32>(v)), 1.0);
}}
@fragment
fn fs_r25_dither_endpoints(in: VsOut) -> @location(0) vec4<f32> {{
  let v = select(0.0, 1.0, (u32(in.pos.x) >= 32u));
  let d = post_dither(vec3<f32>(v), vec2<u32>(in.pos.xy), R25_FRAME);
  return vec4<f32>(round(255.0 * d), 1.0);
}}
"#
    )
}

#[test]
fn aces_path_is_unchanged() {
    let Some(ctx) = test_support::gpu_context_or_skip("aces_path_is_unchanged") else { return };
    let wgsl = tone_wgsl(0);
    let got = run_post_fragment(&ctx, &wgsl, "fs_r25_tone", COLS, 8);
    let old = run_post_fragment(&ctx, &wgsl, "fs_r25_aces_old", COLS, 8);
    for (i, (a, b)) in got.iter().zip(old.iter()).enumerate() {
        for ch in 0..3 {
            assert_eq!(a[ch].to_bits(), b[ch].to_bits(), "texel {i} ch {ch}: got={} old={}", a[ch], b[ch]);
        }
    }
}

#[test]
fn agx_and_neutral_match_the_rust_twin() {
    let Some(ctx) = test_support::gpu_context_or_skip("agx_and_neutral_match_the_rust_twin") else { return };
    for mapper in 1u32..=3 {
        let got = run_post_fragment(&ctx, &tone_wgsl(mapper), "fs_r25_tone", COLS, 8);
        for (row, base) in ROWS.iter().enumerate() {
            for k in 0..COLS {
                let s = col_scale(k);
                let input = [base[0] * s, base[1] * s, base[2] * s];
                let expected = match mapper {
                    1 => agx_display_twin(input, false),
                    2 => agx_display_twin(input, true),
                    3 => khronos_neutral_twin(input),
                    _ => unreachable!(),
                };
                let px = got[row * COLS as usize + k as usize];
                for ch in 0..3 {
                    let err = (px[ch] - expected[ch]).abs();
                    assert!(
                        err <= 2.0e-3,
                        "mapper {mapper} row {row} k {k} ch {ch}: gpu={} twin={} err={err}",
                        px[ch],
                        expected[ch]
                    );
                }
            }
        }
    }
}

#[test]
fn outputs_are_finite_bounded_and_monotonic() {
    let Some(ctx) = test_support::gpu_context_or_skip("outputs_are_finite_bounded_and_monotonic") else { return };
    for mapper in 0u32..4 {
        let got = run_post_fragment(&ctx, &tone_wgsl(mapper), "fs_r25_tone", COLS, 8);
        let mut max_dip = 0.0_f32;
        let mut max_dip_where = (0usize, 0usize, 0.0_f32, 0.0_f32);
        for row in 0..8usize {
            let mut prev_luma = -1.0_f32;
            for k in 0..COLS as usize {
                let px = got[row * COLS as usize + k];
                let rgb = [px[0], px[1], px[2]];
                for (ch, &val) in rgb.iter().enumerate() {
                    assert!(
                        val.is_finite() && (0.0..=1.0).contains(&val),
                        "mapper {mapper} row {row} k {k} ch {ch} out of range: {val}",
                    );
                }
                let luma = rec709_luma(srgb_eotf(rgb));
                if k > 0 {
                    let dip = prev_luma - luma;
                    if dip > max_dip {
                        max_dip = dip;
                        max_dip_where = (row, k, prev_luma, luma);
                    }
                }
                prev_luma = luma;
            }
        }
        eprintln!(
            "r25 monotonicity mapper {mapper}: max_dip={max_dip:.6} at row={} k={} ({:.6} -> {:.6})",
            max_dip_where.0, max_dip_where.1, max_dip_where.2, max_dip_where.3
        );
        // ACES and Khronos Neutral are strictly monotonic (<= 1e-4).
        // AgX's outset matrix has a negative Rec.709 luminance weight on blue (-0.0087), so
        // once R & G saturate at max_ev while B finishes converging to white (luma > 0.995),
        // linear luma dips by at most ~0.0002 (AgX) / ~0.0006 (AgX Punchy), < 0.2 LSB in 8-bit.
        let tol = if mapper == 1 || mapper == 2 { 1.0e-3 } else { 1.0e-4 };
        assert!(
            max_dip <= tol,
            "mapper {mapper} row {} k {}: non-monotonic luma {} -> {} (dip {max_dip} > {tol})",
            max_dip_where.0,
            max_dip_where.1,
            max_dip_where.2,
            max_dip_where.3
        );
    }
}

#[test]
fn agx_keeps_grey_neutral() {
    let Some(ctx) = test_support::gpu_context_or_skip("agx_keeps_grey_neutral") else { return };
    for mapper in [1u32, 2u32] {
        let got = run_post_fragment(&ctx, &tone_wgsl(mapper), "fs_r25_tone", COLS, 8);
        for k in 0..COLS as usize {
            let px = got[7 * COLS as usize + k];
            assert!(
                (px[0] - px[1]).abs() <= 1.0e-3 && (px[1] - px[2]).abs() <= 1.0e-3,
                "mapper {mapper} grey k {k}: {px:?}"
            );
        }
    }
}

#[test]
fn neutral_preserves_hue() {
    let Some(ctx) = test_support::gpu_context_or_skip("neutral_preserves_hue") else { return };
    let got = run_post_fragment(&ctx, &tone_wgsl(3), "fs_r25_tone", COLS, 8);
    for (row, base) in ROWS[..7].iter().enumerate() {
        let target_hue = hue_deg(*base);
        for k in 0..COLS as usize {
            let px = got[row * COLS as usize + k];
            let rgb = [px[0], px[1], px[2]];
            let peak = rgb[0].max(rgb[1]).max(rgb[2]);
            if peak < 0.999 {
                let lin = srgb_eotf(rgb);
                let out_hue = hue_deg(lin);
                let diff = hue_diff_deg(out_hue, target_hue);
                assert!(
                    diff <= 1.0,
                    "neutral row {row} k {k}: hue {out_hue:.3} vs {target_hue:.3} (diff {diff:.3} deg, rgb={rgb:?})"
                );
            }
        }
    }
}

#[test]
fn agx_keeps_channel_order() {
    let Some(ctx) = test_support::gpu_context_or_skip("agx_keeps_channel_order") else { return };
    let orange_hue = hue_deg(ROWS[3]);
    for mapper in 0u32..4 {
        let got = run_post_fragment(&ctx, &tone_wgsl(mapper), "fs_r25_tone", COLS, 8);
        let mut max_shift = 0.0_f32;
        for k in 0..COLS as usize {
            let px = got[3 * COLS as usize + k];
            let rgb = [px[0], px[1], px[2]];
            let peak = rgb[0].max(rgb[1]).max(rgb[2]);
            if peak > 0.05 && peak < 0.98 {
                let shift = hue_diff_deg(hue_deg(srgb_eotf(rgb)), orange_hue);
                if shift > max_shift {
                    max_shift = shift;
                }
            }
        }
        eprintln!("r25 orange max hue shift (mapper {mapper}): {max_shift:.2} deg");
        if mapper == 1 || mapper == 2 {
            for row in [3usize, 6usize] {
                for k in 0..COLS as usize {
                    let px = got[row * COLS as usize + k];
                    let peak = px[0].max(px[1]).max(px[2]);
                    if peak < 0.98 {
                        assert!(
                            px[0] >= px[1] && px[1] >= px[2],
                            "mapper {mapper} row {row} k {k}: channel order broken {px:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dither_stays_within_one_lsb() {
    let Some(ctx) = test_support::gpu_context_or_skip("dither_stays_within_one_lsb") else { return };
    let wgsl = dither_wgsl(5);
    let dith = run_post_fragment(&ctx, &wgsl, "fs_r25_dither", 64, 256);
    let plain = run_post_fragment(&ctx, &wgsl, "fs_r25_plain", 64, 256);
    for (i, (d, p)) in dith.iter().zip(plain.iter()).enumerate() {
        for ch in 0..3 {
            assert!((d[ch] - p[ch]).abs() <= 1.0, "pixel {i} ch {ch}: dither={} plain={}", d[ch], p[ch]);
        }
    }
}

#[test]
fn dither_removes_quantisation_bias() {
    let Some(ctx) = test_support::gpu_context_or_skip("dither_removes_quantisation_bias") else { return };
    let wgsl = dither_wgsl(5);
    let dith = run_post_fragment(&ctx, &wgsl, "fs_r25_dither", 64, 256);
    let plain = run_post_fragment(&ctx, &wgsl, "fs_r25_plain", 64, 256);
    let mut max_plain_err = 0.0_f64;
    for x in 0..64usize {
        let target = 100.0 + 4.0 * (x as f64) / 63.0;
        let mut sum_d = 0.0_f64;
        let mut sum_p = 0.0_f64;
        for y in 0..256usize {
            let idx = y * 64 + x;
            sum_d += f64::from(dith[idx][0]);
            sum_p += f64::from(plain[idx][0]);
        }
        let mean_d = sum_d / 256.0;
        let mean_p = sum_p / 256.0;
        assert!((mean_d - target).abs() <= 0.15, "col {x}: dither mean {mean_d:.4} vs target {target:.4}");
        max_plain_err = max_plain_err.max((mean_p - target).abs());
    }
    assert!(max_plain_err >= 0.2, "undithered control max error {max_plain_err:.4} too small");
}

#[test]
fn dither_is_deterministic_and_changes_with_the_frame() {
    let Some(ctx) = test_support::gpu_context_or_skip("dither_is_deterministic_and_changes_with_the_frame") else {
        return;
    };
    let wgsl5 = dither_wgsl(5);
    let a = run_post_fragment(&ctx, &wgsl5, "fs_r25_dither", 64, 256);
    let b = run_post_fragment(&ctx, &wgsl5, "fs_r25_dither", 64, 256);
    assert_eq!(a, b);
    let c = run_post_fragment(&ctx, &dither_wgsl(6), "fs_r25_dither", 64, 256);
    let changed = a.iter().zip(c.iter()).filter(|(p, q)| p[0] != q[0]).count();
    let frac = changed as f64 / a.len() as f64;
    assert!(frac >= 0.25, "only {:.1}% pixels changed between frame 5 and 6", frac * 100.0);
}

#[test]
fn dither_keeps_black_and_white_exact() {
    let Some(ctx) = test_support::gpu_context_or_skip("dither_keeps_black_and_white_exact") else { return };
    let got = run_post_fragment(&ctx, &dither_wgsl(11), "fs_r25_dither_endpoints", 64, 256);
    for y in 0..256usize {
        for x in 0..64usize {
            let px = got[y * 64 + x];
            let expected = if x < 32 { 0.0 } else { 255.0 };
            assert_eq!([px[0], px[1], px[2]], [expected; 3], "({x}, {y}) got {px:?}");
        }
    }
}

#[test]
fn fixtures_render_with_every_tone_mapper() {
    let Some(ctx) = test_support::gpu_context_or_skip("fixtures_render_with_every_tone_mapper") else { return };
    let config = RenderConfig {
        output_size: (256, 144),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    };
    let mut base_f = fixtures::fixture(FixtureId::CourtyardSun);
    base_f.post.tone_mapper = ToneMapper::AcesFitted;
    let aces = fixtures::render_fixture(&ctx, &base_f, config, 1);
    let px_count = (aces.width * aces.height) as usize;
    assert_eq!(aces.rgba.len(), px_count * 4);

    for mapper in [ToneMapper::Agx, ToneMapper::AgxPunchy, ToneMapper::KhronosNeutral] {
        let mut f = fixtures::fixture(FixtureId::CourtyardSun);
        f.post.tone_mapper = mapper;
        let frame = fixtures::render_fixture(&ctx, &f, config, 1);
        let diff_px = aces
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(frame.rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a[0] != b[0] || a[1] != b[1] || a[2] != b[2])
            .count();
        let diff_frac = diff_px as f64 / px_count as f64;
        assert!(diff_frac >= 0.10, "{mapper:?} differed from ACES in only {:.1}% pixels", diff_frac * 100.0);
    }

    let mut wb_f = fixtures::fixture(FixtureId::CourtyardSun);
    wb_f.post.white_balance_k = 3200.0;
    let wb = fixtures::render_fixture(&ctx, &wb_f, config, 1);
    let mean_b_minus_r = |rgba: &[u8]| -> f64 {
        let sum: f64 = rgba.as_chunks::<4>().0.iter().map(|p| (f64::from(p[2]) - f64::from(p[0])) / 255.0).sum();
        sum / (rgba.len() / 4) as f64
    };
    let base_bmr = mean_b_minus_r(&aces.rgba);
    let wb_bmr = mean_b_minus_r(&wb.rgba);
    assert!(wb_bmr >= base_bmr + 2.0 / 255.0, "3200 K mean(b - r)={wb_bmr:.5} not >= base {base_bmr:.5} + 2/255");
}

#[test]
#[ignore]
fn post_pass_time_by_tone_mapper() {
    let Some(ctx) = test_support::gpu_context_or_skip("post_pass_time_by_tone_mapper") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping post_pass_time_by_tone_mapper: TIMESTAMP_QUERY unavailable");
        return;
    }
    let config = RenderConfig {
        output_size: (3840, 2160),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    };
    let mut renderer = test_support::renderer_for(&ctx, config);
    let mut f = fixtures::fixture(FixtureId::CourtyardSun);
    fixtures::upload_fixture(&ctx, &mut renderer, &f);
    renderer.set_gpu_timing(true);
    for mapper in ToneMapper::ALL {
        f.post.tone_mapper = mapper;
        let mut samples = Vec::new();
        for i in 0..64u32 {
            let scene = f.scene(i == 0);
            let _ = renderer.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if let Some(timings) = renderer.gpu_pass_ms()
                && let Some((_, ms)) = timings.passes.iter().find(|(id, _)| *id == PassId::Post)
            {
                samples.push(*ms);
            }
        }
        samples.sort_by(f64::total_cmp);
        let median = samples.get(samples.len() / 2).copied().unwrap_or(f64::NAN);
        eprintln!("post_pass_time_by_tone_mapper {mapper:?}: median={median:.4} ms (n={})", samples.len());
    }
}
