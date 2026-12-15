//! Unit and synthetic GPU tests for the physical denoiser module.

use super::*;
use crate::env::{EnvUniforms, build_env_uniforms};
use crate::readback::read_texture;
use crate::shading::{pack_aux_alpha, pack_diff_alpha};
use crate::test_support::physical_context_or_skip;
use crate::{FrameScene, RenderConfig};
use manifold_core::view::ExposureMode;
use std::mem::{offset_of, size_of};

#[test]
fn denoise_uniforms_layout() {
    assert_eq!(size_of::<DenoiseUniforms>(), 160);
    assert_eq!(offset_of!(DenoiseUniforms, flags), 16);
    assert_eq!(offset_of!(DenoiseUniforms, prev_own_pos_tan), 32);
    assert_eq!(offset_of!(DenoiseUniforms, hist), 96);
    assert_eq!(offset_of!(DenoiseUniforms, filter2), 144);
}

#[test]
fn mode_bit1_marks_raw_physical_frames() {
    let mut scene = FrameScene::default();
    scene.post.exposure_mode = ExposureMode::Manual { ev100: 9.0 };
    scene.sky.enabled = true;

    let cfg_filtered = RenderConfig { denoise: Denoise::Filtered, ..RenderConfig::default() };
    let cfg_raw = RenderConfig { denoise: Denoise::Raw, ..RenderConfig::default() };

    let phys_f = build_env_uniforms(&scene, &cfg_filtered, true, None);
    let phys_r = build_env_uniforms(&scene, &cfg_raw, true, None);
    let styl_f = build_env_uniforms(&scene, &cfg_filtered, false, None);
    let styl_r = build_env_uniforms(&scene, &cfg_raw, false, None);

    assert_eq!(phys_f.flags[1] & 2, 0, "physical Filtered must leave flags.y bit 1 clear");
    assert_eq!(phys_r.flags[1] & 2, 2, "physical Raw must set flags.y bit 1");
    assert_eq!(styl_f.flags[1] & 2, 0, "stylised Filtered must leave flags.y bit 1 clear");
    assert_eq!(styl_r.flags[1] & 2, 0, "stylised Raw must leave flags.y bit 1 clear");

    // Physical Filtered and Raw differ only in flags.y bit 1.
    let mut phys_r_masked = phys_r;
    phys_r_masked.flags[1] &= !2;
    assert_eq!(bytemuck::bytes_of(&phys_f), bytemuck::bytes_of(&phys_r_masked));

    // Stylised Filtered and Raw are byte-identical.
    assert_eq!(bytemuck::bytes_of(&styl_f), bytemuck::bytes_of(&styl_r));
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TestDnFrame {
    cam_pos_tan: [f32; 4],
    cam_fwd_aspect: [f32; 4],
    cam_right_jx: [f32; 4],
    cam_up_jy: [f32; 4],
    prev_pos_tan: [f32; 4],
    prev_fwd_aspect: [f32; 4],
    prev_right: [f32; 4],
    prev_up_valid: [f32; 4],
    res_info: [f32; 4],
    counts: [u32; 4],
    mode_flags: [u32; 4],
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full = 0x0080_0000 | mant;
        let shift = (-14 - unbiased) as u32 + 13;
        return sign | ((full >> shift) as u16);
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = ((mant + 0x0000_1000) >> 13) as u16;
    sign | (h_exp + h_mant)
}

fn encode_rgba16f(px: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(px.len() * 8);
    for p in px {
        for &c in p {
            out.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
        }
    }
    out
}

fn upload_4x1(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    bytes: &[u8],
    px_bytes: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 4, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * px_bytes), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 4, height: 1, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

struct SyntheticHarness {
    module: DenoiseModule,
    frame: TestDnFrame,
    frame_buf: wgpu::Buffer,
    dn_buf: wgpu::Buffer,
    env_buf: wgpu::Buffer,
    _cur_pos: wgpu::Texture,
    cur_pos_v: wgpu::TextureView,
    _cur_ids: wgpu::Texture,
    cur_ids_v: wgpu::TextureView,
    _cur_nm: wgpu::Texture,
    cur_nm_v: wgpu::TextureView,
    _prev_pos: wgpu::Texture,
    prev_pos_v: wgpu::TextureView,
    _prev_ids: wgpu::Texture,
    prev_ids_v: wgpu::TextureView,
    _prev_nm: wgpu::Texture,
    prev_nm_v: wgpu::TextureView,
    out_diff: TexView,
    out_mom: TexView,
    out_spec: TexView,
    out_key: TexView,
}

struct SyntheticInputs<'a> {
    flags_x: u32,
    exp_w: f32,
    tuning: DenoiseTuning,
    raw_diff: &'a [[f32; 4]; 4],
    raw_spec: &'a [[f32; 4]; 4],
    aux_a: [f32; 4],
    sun_vis: [f32; 4],
    roughness: [f32; 4],
    hist_diff: &'a [[f32; 4]; 4],
    hist_mom: &'a [[f32; 4]; 4],
    hist_spec: &'a [[f32; 4]; 4],
}

type RgbaVec = Vec<[f32; 4]>;

impl SyntheticHarness {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mut module = DenoiseModule::new(device, queue);
        let _ = module.create_pipelines(device);
        let frame = TestDnFrame {
            cam_pos_tan: [0.0, 0.0, 1.0, 0.5],
            cam_fwd_aspect: [1.0, 0.0, 0.0, 4.0],
            cam_right_jx: [0.0, -1.0, 0.0, 0.0],
            cam_up_jy: [0.0, 0.0, 1.0, 0.0],
            prev_pos_tan: [0.0, 0.0, 1.0, 0.5],
            prev_fwd_aspect: [1.0, 0.0, 0.0, 4.0],
            prev_right: [0.0, -1.0, 0.0, 0.0],
            prev_up_valid: [0.0, 0.0, 1.0, 1.0],
            res_info: [4.0, 1.0, 4.0, 1.0],
            counts: [0, 1, 0, 0],
            mode_flags: [2, 0, 1, 0],
        };
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-dn-frame"),
            size: size_of::<TestDnFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&frame_buf, 0, bytemuck::bytes_of(&frame));
        let dn_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-dn-params"),
            size: size_of::<DenoiseUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let env_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-dn-env"),
            size: size_of::<EnvUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let g_pos_bytes: Vec<u8> =
            [[0.5f32, 0.5, 0.0, 2.0]; 4].iter().flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes())).collect();
        let g_ids_bytes: Vec<u8> =
            [[0u32, 2u32]; 4].iter().flat_map(|p| p.iter().flat_map(|u| u.to_le_bytes())).collect();
        let g_nm_bytes = encode_rgba16f(&[[-1.0, 0.0, 0.0, 0.0]; 4]);

        let (cur_pos, cur_pos_v) =
            upload_4x1(device, queue, "t-cur-pos", wgpu::TextureFormat::Rgba32Float, &g_pos_bytes, 16);
        let (cur_ids, cur_ids_v) =
            upload_4x1(device, queue, "t-cur-ids", wgpu::TextureFormat::Rg32Uint, &g_ids_bytes, 8);
        let (cur_nm, cur_nm_v) =
            upload_4x1(device, queue, "t-cur-nm", wgpu::TextureFormat::Rgba16Float, &g_nm_bytes, 8);
        let (prev_pos, prev_pos_v) =
            upload_4x1(device, queue, "t-prev-pos", wgpu::TextureFormat::Rgba32Float, &g_pos_bytes, 16);
        let (prev_ids, prev_ids_v) =
            upload_4x1(device, queue, "t-prev-ids", wgpu::TextureFormat::Rg32Uint, &g_ids_bytes, 8);
        let (prev_nm, prev_nm_v) =
            upload_4x1(device, queue, "t-prev-nm", wgpu::TextureFormat::Rgba16Float, &g_nm_bytes, 8);

        let out_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let out_diff = TexView::new_2d(device, "out-diff", 4, 1, wgpu::TextureFormat::Rgba16Float, out_usage);
        let out_mom = TexView::new_2d(device, "out-mom", 4, 1, wgpu::TextureFormat::Rgba16Float, out_usage);
        let out_spec = TexView::new_2d(device, "out-spec", 4, 1, wgpu::TextureFormat::Rgba16Float, out_usage);
        let out_key = TexView::new_2d(device, "out-key", 4, 1, wgpu::TextureFormat::Rgba16Uint, out_usage);

        Self {
            module,
            frame,
            frame_buf,
            dn_buf,
            env_buf,
            _cur_pos: cur_pos,
            cur_pos_v,
            _cur_ids: cur_ids,
            cur_ids_v,
            _cur_nm: cur_nm,
            cur_nm_v,
            _prev_pos: prev_pos,
            prev_pos_v,
            _prev_ids: prev_ids,
            prev_ids_v,
            _prev_nm: prev_nm,
            prev_nm_v,
            out_diff,
            out_mom,
            out_spec,
            out_key,
        }
    }

    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inp: &SyntheticInputs<'_>,
    ) -> (RgbaVec, RgbaVec, RgbaVec) {
        let mut env_u = EnvUniforms::zeroed();
        env_u.exposure = [1.0, 9.0, 1.0, inp.exp_w];
        queue.write_buffer(&self.env_buf, 0, bytemuck::bytes_of(&env_u));

        let t = inp.tuning;
        let dn_u = DenoiseUniforms {
            sizes: [4.0, 1.0, 4.0, 1.0],
            flags: [inp.flags_x, 0, 0, 0],
            prev_own_pos_tan: self.frame.prev_pos_tan,
            prev_own_fwd_aspect: self.frame.prev_fwd_aspect,
            prev_own_right: self.frame.prev_right,
            prev_own_up: [
                self.frame.prev_up_valid[0],
                self.frame.prev_up_valid[1],
                self.frame.prev_up_valid[2],
                0.0,
            ],
            hist: [t.diff_max_len, t.moments_alpha_min, t.antilag_k, t.antilag_len],
            spec: [t.spec_len_smooth, t.spec_len_rough, t.virtual_max_rough, t.spec_antilag_k],
            filter: [t.sigma_luminance, t.normal_power, t.shading_normal_power, t.plane_sigma_px],
            filter2: [0.0, t.sigma_visibility, 0.0, t.short_history_len],
        };
        queue.write_buffer(&self.dn_buf, 0, bytemuck::bytes_of(&dn_u));

        let (_rd_t, rd_v) =
            upload_4x1(device, queue, "t-raw-diff", wgpu::TextureFormat::Rgba16Float, &encode_rgba16f(inp.raw_diff), 8);
        let (_rs_t, rs_v) =
            upload_4x1(device, queue, "t-raw-spec", wgpu::TextureFormat::Rgba16Float, &encode_rgba16f(inp.raw_spec), 8);
        let aux_px = [
            [0.0, 0.0, 0.0, inp.aux_a[0]],
            [0.0, 0.0, 0.0, inp.aux_a[1]],
            [0.0, 0.0, 0.0, inp.aux_a[2]],
            [0.0, 0.0, 0.0, inp.aux_a[3]],
        ];
        let (_aux_t, aux_v) =
            upload_4x1(device, queue, "t-aux", wgpu::TextureFormat::Rgba16Float, &encode_rgba16f(&aux_px), 8);
        let sun_px = [
            [0.0, 0.0, 0.0, inp.sun_vis[0]],
            [0.0, 0.0, 0.0, inp.sun_vis[1]],
            [0.0, 0.0, 0.0, inp.sun_vis[2]],
            [0.0, 0.0, 0.0, inp.sun_vis[3]],
        ];
        let (_st_t, st_v) =
            upload_4x1(device, queue, "t-sun-term", wgpu::TextureFormat::Rgba16Float, &encode_rgba16f(&sun_px), 8);
        let (_hd_t, hd_v) = upload_4x1(
            device,
            queue,
            "t-hist-diff",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(inp.hist_diff),
            8,
        );
        let (_hm_t, hm_v) =
            upload_4x1(device, queue, "t-hist-mom", wgpu::TextureFormat::Rgba16Float, &encode_rgba16f(inp.hist_mom), 8);
        let (_hs_t, hs_v) = upload_4x1(
            device,
            queue,
            "t-hist-spec",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(inp.hist_spec),
            8,
        );
        let mut alb_bytes = [255u8; 16];
        for i in 0..4 {
            alb_bytes[i * 4 + 3] = (inp.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let (_alb_t, alb_v) = upload_4x1(device, queue, "t-albedo", wgpu::TextureFormat::Rgba8Unorm, &alb_bytes, 4);

        let bind = AccumulateViews {
            frame_uniforms: &self.frame_buf,
            denoise_uniforms: &self.dn_buf,
            env_uniforms: &self.env_buf,
            cur_pos_t: &self.cur_pos_v,
            cur_ids: &self.cur_ids_v,
            cur_norm_mot: &self.cur_nm_v,
            prev_pos_t: &self.prev_pos_v,
            prev_ids: &self.prev_ids_v,
            prev_norm_mot: &self.prev_nm_v,
            raw_diff: &rd_v,
            raw_spec: &rs_v,
            aux: &aux_v,
            sun_term: &st_v,
            hist_diff: &hd_v,
            hist_moments: &hm_v,
            hist_spec: &hs_v,
            albedo_rough: &alb_v,
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test-dn-accum") });
        self.module.encode_accumulate(
            device,
            &mut enc,
            &bind,
            [&self.out_diff.view, &self.out_mom.view, &self.out_spec.view, &self.out_key.view],
            (4, 1),
        );
        queue.submit([enc.finish()]);

        let d = decode_rgba16f(&read_texture(device, queue, &self.out_diff.tex, 4, 1, 8));
        let m = decode_rgba16f(&read_texture(device, queue, &self.out_mom.tex, 4, 1, 8));
        let s = decode_rgba16f(&read_texture(device, queue, &self.out_spec.tex, 4, 1, 8));
        (d, m, s)
    }
}

#[test]
fn accumulate_rules_on_synthetic_texels() {
    let Some(ctx) = physical_context_or_skip("r8b accumulate_rules_on_synthetic_texels") else {
        return;
    };
    let h = SyntheticHarness::new(&ctx.device, &ctx.queue);

    let diff_ok_a = pack_diff_alpha([0.0, 0.0, 1.0], true);
    let diff_bad_a = pack_diff_alpha([0.0, 0.0, 1.0], false);
    let aux_valid = [pack_aux_alpha(true, 0); 4];
    let zeros = [[0.0; 4]; 4];

    let raw_1 = [
        [2.0, 2.0, 2.0, diff_ok_a],
        [2.0, 2.0, 2.0, diff_bad_a],
        [f32::NAN, f32::NAN, f32::NAN, diff_ok_a],
        [2.0, 2.0, 2.0, diff_ok_a],
    ];
    let vis_1 = [1.0, -1.0, -1.0, -1.0];
    let hist_1 = [[1.0, 1.0, 1.0, 3.0]; 4];
    let mom_1 = [[1.0, 1.0, 0.5, 0.5]; 4];
    let no_antilag = DenoiseTuning { antilag_k: 0.0, spec_antilag_k: 0.0, ..DenoiseTuning::default() };

    let mk = |flags_x, exp_w, tuning, raw_diff, sun_vis, hist_diff, hist_mom| SyntheticInputs {
        flags_x,
        exp_w,
        tuning,
        raw_diff,
        raw_spec: &zeros,
        aux_a: aux_valid,
        sun_vis,
        roughness: [0.8; 4],
        hist_diff,
        hist_mom,
        hist_spec: &zeros,
    };

    // Run 1: blend, invalid indirect bit, NaN sample, unknown visibility.
    let (d1, m1, _) = h.run(&ctx.device, &ctx.queue, &mk(3, 1.0, no_antilag, &raw_1, vis_1, &hist_1, &mom_1));
    assert!((d1[0][0] - 1.25).abs() < 1e-3 && (d1[0][3] - 4.0).abs() < 1e-3, "run1 px0 diff: {:?}", d1[0]);
    assert!((m1[0][2] - 0.625).abs() < 1e-3, "run1 px0 moments: {:?}", m1[0]);
    assert!((d1[1][0] - 1.0).abs() < 1e-3 && (d1[1][3] - 3.0).abs() < 1e-3, "run1 px1 diff: {:?}", d1[1]);
    assert!((m1[1][0] - 1.0).abs() < 1e-3 && (m1[1][1] - 1.0).abs() < 1e-3, "run1 px1 mom: {:?}", m1[1]);
    assert!((d1[2][0] - 1.0).abs() < 1e-3 && (d1[2][3] - 3.0).abs() < 1e-3, "run1 px2 diff: {:?}", d1[2]);
    assert!((m1[2][0] - 1.0).abs() < 1e-3 && (m1[2][1] - 1.0).abs() < 1e-3, "run1 px2 mom: {:?}", m1[2]);
    assert!((d1[3][0] - 1.25).abs() < 1e-3 && (d1[3][3] - 4.0).abs() < 1e-3, "run1 px3 diff: {:?}", d1[3]);
    assert!((m1[3][2] - 0.5).abs() < 1e-3 && (m1[3][3] - 0.5).abs() < 1e-3, "run1 px3 vis: {:?}", m1[3]);

    // Run 2: exposure ratio w = 0.5 rescales history before blend.
    let (d2, _, _) = h.run(&ctx.device, &ctx.queue, &mk(3, 0.5, no_antilag, &raw_1, vis_1, &hist_1, &mom_1));
    assert!((d2[0][0] - 0.875).abs() < 1e-3 && (d2[0][3] - 4.0).abs() < 1e-3, "run2 px0 diff: {:?}", d2[0]);

    // Run 3: flags.x = 1 (histories invalid) -> valid pixels are exact raw sample with len = 1.
    let (d3, _, _) = h.run(&ctx.device, &ctx.queue, &mk(1, 1.0, no_antilag, &raw_1, vis_1, &hist_1, &mom_1));
    assert_eq!(d3[0], [2.0, 2.0, 2.0, 1.0], "run3 px0: {:?}", d3[0]);
    assert_eq!(d3[3], [2.0, 2.0, 2.0, 1.0], "run3 px3: {:?}", d3[3]);

    // Run 4: antilag cut, drop, and no-fire with default tuning.
    let raw_4 = [[2.0, 2.0, 2.0, diff_ok_a]; 4];
    let vis_4 = [1.0; 4];
    let hist_4 = [
        [1.0, 1.0, 1.0, 3.0],
        [10.0, 10.0, 10.0, 20.0],
        [2.1, 2.1, 2.1, 20.0],
        [2.1, 2.1, 2.1, 20.0],
    ];
    let mom_4 = [
        [1.0, 1.0, 1.0, 1.0],
        [10.0, 100.0, 1.0, 1.0],
        [2.1, 4.41, 1.0, 1.0],
        [2.1, 4.41, 1.0, 1.0],
    ];
    let (d4, m4, _) =
        h.run(&ctx.device, &ctx.queue, &mk(3, 1.0, DenoiseTuning::default(), &raw_4, vis_4, &hist_4, &mom_4));
    assert!((d4[0][0] - 4.0 / 3.0).abs() < 1e-3 && (d4[0][3] - 3.0).abs() < 1e-3, "run4 px0 cut: {:?}", d4[0]);
    assert_eq!(d4[1], [2.0, 2.0, 2.0, 1.0], "run4 px1 drop: {:?}", d4[1]);
    assert!((m4[1][0] - 2.0).abs() < 1e-3 && (m4[1][1] - 4.0).abs() < 1e-3, "run4 px1 mom: {:?}", m4[1]);
    for px in [2usize, 3] {
        let expected = 2.1 + (2.0 - 2.1) / 21.0;
        // At magnitude 2.0, 1 f16 ULP is 1/512 (~1.95e-3).
        assert!(
            (d4[px][0] - expected).abs() < 2.0e-3 && (d4[px][3] - 21.0).abs() < 1e-3,
            "run4 px{px} no-fire: {:?}",
            d4[px]
        );
    }
}

#[test]
fn accumulate_specular_rules_on_synthetic_texels() {
    let Some(ctx) = physical_context_or_skip("r9 accumulate_specular_rules_on_synthetic_texels") else {
        return;
    };
    let h = SyntheticHarness::new(&ctx.device, &ctx.queue);

    let diff_ok = [[1.0, 1.0, 1.0, pack_diff_alpha([0.0, 0.0, 1.0], true)]; 4];
    let mom_ok = [[1.0, 1.0, 1.0, 1.0]; 4];
    let no_antilag = DenoiseTuning { antilag_k: 0.0, spec_antilag_k: 0.0, ..DenoiseTuning::default() };

    // Run 1: roughness-dependent max length (0.1 -> 4, 0.8 -> 11 of 24, 0.45 -> 14, solid glass -> 2).
    let raw_spec_1 = [[2.0, 2.0, 2.0, -1.0]; 4];
    let hist_spec_1 = [
        [1.0, 1.0, 1.0, 10.0],
        [1.0, 1.0, 1.0, 10.0],
        [1.0, 1.0, 1.0, 20.0],
        [1.0, 1.0, 1.0, 10.0],
    ];
    let aux_1 = [
        pack_aux_alpha(true, 0),
        pack_aux_alpha(true, 0),
        pack_aux_alpha(true, 0),
        pack_aux_alpha(true, 2),
    ];
    let (_, _, s1) = h.run(
        &ctx.device,
        &ctx.queue,
        &SyntheticInputs {
            flags_x: 3,
            exp_w: 1.0,
            tuning: no_antilag,
            raw_diff: &diff_ok,
            raw_spec: &raw_spec_1,
            aux_a: aux_1,
            sun_vis: [1.0; 4],
            roughness: [0.1, 0.8, 0.45, 0.8],
            hist_diff: &diff_ok,
            hist_mom: &mom_ok,
            hist_spec: &hist_spec_1,
        },
    );
    let q8 = |r: f32| (r.clamp(0.0, 1.0) * 255.0).round() / 255.0;
    let spec_max = |r: f32| 4.0 + 20.0 * ((q8(r) - 0.1) / 0.7).clamp(0.0, 1.0);
    let max_01 = spec_max(0.1);
    assert!(
        (s1[0][3] - max_01).abs() < 0.02 && (s1[0][0] - (1.0 + 1.0 / max_01)).abs() < 3e-3,
        "rough 0.1: {:?} (expect len {max_01})",
        s1[0]
    );
    assert!((s1[1][3] - 11.0).abs() < 1e-2 && (s1[1][0] - (1.0 + 1.0 / 11.0)).abs() < 2e-3, "rough 0.8: {:?}", s1[1]);
    let expect_mid = spec_max(0.45);
    assert!((s1[2][3] - expect_mid).abs() < 0.05, "rough 0.45: got {:?}, expect len {expect_mid}", s1[2]);
    assert!((s1[3][3] - 2.0).abs() < 1e-2 && (s1[3][0] - 1.5).abs() < 2e-3, "solid glass: {:?}", s1[3]);

    // Run 2: NaN raw specular keeps history, spec.a = -2.0 keeps history, spec.a = -1.0 blends,
    // and exposure ratio 0.5 halves history before blending.
    let raw_spec_2 = [
        [f32::NAN, f32::NAN, f32::NAN, -1.0],
        [5.0, 5.0, 5.0, -2.0],
        [2.0, 2.0, 2.0, -1.0],
        [2.0, 2.0, 2.0, -1.0],
    ];
    let hist_spec_2 = [[1.0, 1.0, 1.0, 10.0]; 4];
    let (_, _, s2) = h.run(
        &ctx.device,
        &ctx.queue,
        &SyntheticInputs {
            flags_x: 3,
            exp_w: 1.0,
            tuning: no_antilag,
            raw_diff: &diff_ok,
            raw_spec: &raw_spec_2,
            aux_a: [pack_aux_alpha(true, 0); 4],
            sun_vis: [1.0; 4],
            roughness: [0.8; 4],
            hist_diff: &diff_ok,
            hist_mom: &mom_ok,
            hist_spec: &hist_spec_2,
        },
    );
    assert!((s2[0][0] - 1.0).abs() < 1e-3 && (s2[0][3] - 10.0).abs() < 1e-2, "NaN spec: {:?}", s2[0]);
    assert!((s2[1][0] - 1.0).abs() < 1e-3 && (s2[1][3] - 10.0).abs() < 1e-2, "spec.a=-2: {:?}", s2[1]);
    assert!((s2[2][0] - (1.0 + 1.0 / 11.0)).abs() < 2e-3 && (s2[2][3] - 11.0).abs() < 1e-2, "spec.a=-1: {:?}", s2[2]);

    let (_, _, s2_exp) = h.run(
        &ctx.device,
        &ctx.queue,
        &SyntheticInputs {
            flags_x: 3,
            exp_w: 0.5,
            tuning: no_antilag,
            raw_diff: &diff_ok,
            raw_spec: &raw_spec_1,
            aux_a: [pack_aux_alpha(true, 0); 4],
            sun_vis: [1.0; 4],
            roughness: [0.05; 4],
            hist_diff: &diff_ok,
            hist_mom: &mom_ok,
            hist_spec: &hist_spec_2,
        },
    );
    // History 1.0 * 0.5 = 0.5, clamped len 4 (rough 0.05 <= 0.1), blend with 2.0 at 1/4 -> 0.5 + 1.5 / 4 = 0.875.
    assert!((s2_exp[0][0] - 0.875).abs() < 2e-3 && (s2_exp[0][3] - 4.0).abs() < 1e-2, "exp 0.5: {:?}", s2_exp[0]);

    // Run 3: default tuning (antilag on), valid specular 2.0 at roughness 0.8:
    // px 0 history (10, len 10) -> ratio 5 dropped: rgb == 2.0, len == 1;
    // px 1 history (1, len 10) -> ratio 2 cut: len = min(2 + 1, 24) = 3, rgb = 1 + (2 - 1) / 3.
    let hist_spec_3 = [
        [10.0, 10.0, 10.0, 10.0],
        [1.0, 1.0, 1.0, 10.0],
        [2.0, 2.0, 2.0, 10.0],
        [2.0, 2.0, 2.0, 10.0],
    ];
    let (_, _, s3) = h.run(
        &ctx.device,
        &ctx.queue,
        &SyntheticInputs {
            flags_x: 3,
            exp_w: 1.0,
            tuning: DenoiseTuning::default(),
            raw_diff: &diff_ok,
            raw_spec: &raw_spec_1,
            aux_a: [pack_aux_alpha(true, 0); 4],
            sun_vis: [1.0; 4],
            roughness: [0.8; 4],
            hist_diff: &diff_ok,
            hist_mom: &mom_ok,
            hist_spec: &hist_spec_3,
        },
    );
    assert_eq!(s3[0], [2.0, 2.0, 2.0, 1.0], "spec antilag drop: {:?}", s3[0]);
    assert!((s3[1][3] - 3.0).abs() < 1e-2 && (s3[1][0] - 4.0 / 3.0).abs() < 2e-3, "spec antilag cut: {:?}", s3[1]);
}

fn pack_oct8_cpu(n: [f32; 3]) -> u16 {
    let inv = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1.0e-6);
    let (mut px, mut py) = (n[0] * inv, n[1] * inv);
    if n[2] < 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        (px, py) = ((1.0 - py.abs()) * sx, (1.0 - px.abs()) * sy);
    }
    let qx = ((px * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    let qy = ((py * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    qx | (qy << 8)
}

fn make_key(n: [f32; 3], n_shade: [f32; 3], t: f32, lit: bool, vm: bool, rough: f32) -> [u16; 4] {
    if !lit {
        return [0, 0, 0, 0];
    }
    let r = (rough.clamp(0.0, 1.0) * 255.0).round() as u16;
    let w = 1u16 | if vm { 2 } else { 0 } | (r << 8);
    [pack_oct8_cpu(n), pack_oct8_cpu(n_shade), f32_to_f16_bits(t), w]
}

fn upload_2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    bytes: &[u8],
    px_bytes: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let (w, h) = size;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * px_bytes), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn encode_rgba16u(px: &[[u16; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(px.len() * 8);
    for p in px {
        for &c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

#[test]
fn atrous_rules_on_synthetic_texels() {
    let Some(ctx) = physical_context_or_skip("r10a atrous_rules_on_synthetic_texels") else {
        return;
    };
    let mut module = DenoiseModule::new(&ctx.device, &ctx.queue);
    let _ = module.create_pipelines(&ctx.device);

    // 3x3 flat wall facing camera (-X) at t = 2.0, static camera looking +X.
    let frame = TestDnFrame {
        cam_pos_tan: [0.0, 0.0, 1.0, 0.5],
        cam_fwd_aspect: [1.0, 0.0, 0.0, 1.0],
        cam_right_jx: [0.0, -1.0, 0.0, 0.0],
        cam_up_jy: [0.0, 0.0, 1.0, 0.0],
        prev_pos_tan: [0.0, 0.0, 1.0, 0.5],
        prev_fwd_aspect: [1.0, 0.0, 0.0, 1.0],
        prev_right: [0.0, -1.0, 0.0, 0.0],
        prev_up_valid: [0.0, 0.0, 1.0, 1.0],
        res_info: [3.0, 3.0, 3.0, 3.0],
        counts: [0, 1, 0, 0],
        mode_flags: [2, 0, 1, 0],
    };
    let frame_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-atrous-frame"),
        size: size_of::<TestDnFrame>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&frame_buf, 0, bytemuck::bytes_of(&frame));

    let t = DenoiseTuning::default();
    let dn_u = DenoiseUniforms {
        sizes: [3.0, 3.0, 3.0, 3.0],
        flags: [3, 0, 0, 0],
        prev_own_pos_tan: frame.prev_pos_tan,
        prev_own_fwd_aspect: frame.prev_fwd_aspect,
        prev_own_right: frame.prev_right,
        prev_own_up: [frame.prev_up_valid[0], frame.prev_up_valid[1], frame.prev_up_valid[2], 0.0],
        hist: [t.diff_max_len, t.moments_alpha_min, t.antilag_k, t.antilag_len],
        spec: [t.spec_len_smooth, t.spec_len_rough, t.virtual_max_rough, t.spec_antilag_k],
        filter: [t.sigma_luminance, t.normal_power, t.shading_normal_power, t.plane_sigma_px],
        filter2: [t.spec_min_rough, t.sigma_visibility, t.sigma_spec_rel, t.short_history_len],
    };
    let dn_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-atrous-params"),
        size: size_of::<DenoiseUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&dn_buf, 0, bytemuck::bytes_of(&dn_u));

    let out_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let out_diff = TexView::new_2d(&ctx.device, "a-out-diff", 3, 3, wgpu::TextureFormat::Rgba16Float, out_usage);
    let out_spec = TexView::new_2d(&ctx.device, "a-out-spec", 3, 3, wgpu::TextureFormat::Rgba16Float, out_usage);
    let out_var = TexView::new_2d(&ctx.device, "a-out-var", 3, 3, wgpu::TextureFormat::Rg16Float, out_usage);
    let out_fb = TexView::new_2d(&ctx.device, "a-out-fb", 3, 3, wgpu::TextureFormat::Rgba16Float, out_usage);

    let run_first = |keys: &[[u16; 4]; 9],
                     in_diff: &[[f32; 4]; 9],
                     in_spec: &[[f32; 4]; 9],
                     moments: &[[f32; 4]; 9]|
     -> ([f32; 4], [f32; 4], [f32; 2], [f32; 4]) {
        let (_kt, kv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "a-key",
            (3, 3),
            wgpu::TextureFormat::Rgba16Uint,
            &encode_rgba16u(keys),
            8,
        );
        let (_dt, dv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "a-diff",
            (3, 3),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(in_diff),
            8,
        );
        let (_st, sv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "a-spec",
            (3, 3),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(in_spec),
            8,
        );
        let (_mt, mv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "a-mom",
            (3, 3),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(moments),
            8,
        );
        let bind = AtrousViews {
            frame_uniforms: &frame_buf,
            denoise_uniforms: &dn_buf,
            pass_uniform: &module.pipelines.as_ref().unwrap().pass_bufs[0],
            key: &kv,
            in_diff: &dv,
            in_spec: &sv,
            in_var: &mv,
            moments: &mv,
        };
        let mut enc =
            ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test-atrous-enc") });
        module.encode_atrous_first(
            &ctx.device,
            &mut enc,
            &bind,
            [&out_diff.view, &out_spec.view, &out_var.view, &out_fb.view],
            (3, 3),
        );
        ctx.queue.submit([enc.finish()]);
        let d = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_diff.tex, 3, 3, 8));
        let s = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_spec.tex, 3, 3, 8));
        let v = decode_rg16f(&read_texture(&ctx.device, &ctx.queue, &out_var.tex, 3, 3, 4));
        let fb = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_fb.tex, 3, 3, 8));
        (d[4], s[4], v[4], fb[4])
    };

    let n_face = [-1.0, 0.0, 0.0];
    let n_perp = [0.0, 0.0, 1.0];
    let base_keys = [make_key(n_face, n_face, 2.0, true, false, 0.5); 9];
    let base_diff = [[1.0, 1.0, 1.0, 10.0]; 9];
    let base_spec = [[0.5, 0.5, 0.5, 8.0]; 9];
    let base_mom = [[1.0, 1.0, 1.0, 1.0]; 9];

    // 1. Uniform 3x3 with zero variance -> output equals input exactly; feedback preserves length.
    let (d, s, _, fb) = run_first(&base_keys, &base_diff, &base_spec, &base_mom);
    assert_eq!(d, [1.0, 1.0, 1.0, 1.0], "uniform diff: {d:?}");
    assert_eq!(s, [0.5, 0.5, 0.5, 8.0], "spec passthrough: {s:?}");
    assert_eq!(fb, [1.0, 1.0, 1.0, 10.0], "feedback: {fb:?}");

    // 2. Centre visibility unknown (-1), neighbours 1.0 -> centre output a == 1.0.
    let mut mom_unk = base_mom;
    mom_unk[4] = [1.0, 1.0, -1.0, 0.0];
    let (d, _, _, _) = run_first(&base_keys, &base_diff, &base_spec, &mom_unk);
    assert!((d[3] - 1.0).abs() < 1e-3, "unknown vis filled from neighbours: {d:?}");

    // 3. One unlit neighbour with diffuse 1000 contributes nothing.
    let mut keys_unlit = base_keys;
    let mut diff_spike = base_diff;
    let mut mom_var = [[1.0, 100.0, 1.0, 1.0]; 9]; // large variance so luminance stop is wide open
    keys_unlit[1] = make_key(n_face, n_face, 2.0, false, false, 0.5);
    diff_spike[1] = [1000.0, 1000.0, 1000.0, 10.0];
    let (d, _, _, _) = run_first(&keys_unlit, &diff_spike, &base_spec, &mom_var);
    assert_eq!(d[0], 1.0, "unlit neighbour leaked: {d:?}");

    // 4. One neighbour with normal 90 deg off contributes < 1e-6 of weight.
    let mut keys_perp = base_keys;
    keys_perp[1] = make_key(n_perp, n_perp, 2.0, true, false, 0.5);
    mom_var[1] = [1000.0, 10000.0, 1.0, 1.0];
    let (d, _, _, _) = run_first(&keys_perp, &diff_spike, &base_spec, &mom_var);
    assert!((d[0] - 1.0).abs() < 1e-3, "90-deg normal neighbour leaked: {d:?}");

    // 5. One neighbour flagged view model while centre is not contributes nothing.
    let mut keys_vm = base_keys;
    keys_vm[1] = make_key(n_face, n_face, 2.0, true, true, 0.5);
    let (d, _, _, fb) = run_first(&keys_vm, &diff_spike, &base_spec, &mom_var);
    assert_eq!(d[0], 1.0, "view-model neighbour leaked: {d:?}");
    assert_eq!(fb, [1.0, 1.0, 1.0, 10.0], "feedback length preserved: {fb:?}");
}

#[test]
fn atrous_specular_rules_on_synthetic_texels() {
    let Some(ctx) = physical_context_or_skip("r10b atrous_specular_rules_on_synthetic_texels") else {
        return;
    };
    let mut module = DenoiseModule::new(&ctx.device, &ctx.queue);
    let _ = module.create_pipelines(&ctx.device);

    // 5x5 flat wall at x = 2.0 facing -X, static camera at (0, 0, 1) looking +X.
    // Every pixel's hit distance t is computed on the exact plane x = 2.0 so w_plane == 1.
    let tan_half = 0.5f32;
    let frame = TestDnFrame {
        cam_pos_tan: [0.0, 0.0, 1.0, tan_half],
        cam_fwd_aspect: [1.0, 0.0, 0.0, 1.0],
        cam_right_jx: [0.0, -1.0, 0.0, 0.0],
        cam_up_jy: [0.0, 0.0, 1.0, 0.0],
        prev_pos_tan: [0.0, 0.0, 1.0, tan_half],
        prev_fwd_aspect: [1.0, 0.0, 0.0, 1.0],
        prev_right: [0.0, -1.0, 0.0, 0.0],
        prev_up_valid: [0.0, 0.0, 1.0, 1.0],
        res_info: [5.0, 5.0, 5.0, 5.0],
        counts: [0, 1, 0, 0],
        mode_flags: [2, 0, 1, 0],
    };
    let frame_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-spec-atrous-frame"),
        size: size_of::<TestDnFrame>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&frame_buf, 0, bytemuck::bytes_of(&frame));

    let t = DenoiseTuning::default();
    let dn_u = DenoiseUniforms {
        sizes: [5.0, 5.0, 5.0, 5.0],
        flags: [3, 0, 0, 0],
        prev_own_pos_tan: frame.prev_pos_tan,
        prev_own_fwd_aspect: frame.prev_fwd_aspect,
        prev_own_right: frame.prev_right,
        prev_own_up: [frame.prev_up_valid[0], frame.prev_up_valid[1], frame.prev_up_valid[2], 0.0],
        hist: [t.diff_max_len, t.moments_alpha_min, t.antilag_k, t.antilag_len],
        spec: [t.spec_len_smooth, t.spec_len_rough, t.virtual_max_rough, t.spec_antilag_k],
        filter: [t.sigma_luminance, t.normal_power, t.shading_normal_power, t.plane_sigma_px],
        filter2: [t.spec_min_rough, t.sigma_visibility, t.sigma_spec_rel, t.short_history_len],
    };
    let dn_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-spec-atrous-params"),
        size: size_of::<DenoiseUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&dn_buf, 0, bytemuck::bytes_of(&dn_u));

    let out_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let out_diff = TexView::new_2d(&ctx.device, "sa-out-diff", 5, 5, wgpu::TextureFormat::Rgba16Float, out_usage);
    let out_spec = TexView::new_2d(&ctx.device, "sa-out-spec", 5, 5, wgpu::TextureFormat::Rgba16Float, out_usage);
    let out_var = TexView::new_2d(&ctx.device, "sa-out-var", 5, 5, wgpu::TextureFormat::Rg16Float, out_usage);
    let out_fb = TexView::new_2d(&ctx.device, "sa-out-fb", 5, 5, wgpu::TextureFormat::Rgba16Float, out_usage);

    let plane_t = |x: usize, y: usize| -> f32 {
        let ndc_x = ((x as f32 + 0.5) / 5.0) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((y as f32 + 0.5) / 5.0) * 2.0;
        let dx = 1.0f32;
        let dy = -ndc_x * tan_half;
        let dz = ndc_y * tan_half;
        2.0 * (dx * dx + dy * dy + dz * dz).sqrt()
    };

    let n_face = [-1.0, 0.0, 0.0];
    let make_grid_keys = |rough: f32| -> [[u16; 4]; 25] {
        let mut keys = [[0u16; 4]; 25];
        for y in 0..5 {
            for x in 0..5 {
                keys[y * 5 + x] = make_key(n_face, n_face, plane_t(x, y), true, false, rough);
            }
        }
        keys
    };

    let base_diff = [[1.0, 1.0, 1.0, 10.0]; 25];
    let base_mom = [[1.0, 1.0, 1.0, 1.0]; 25];

    let run_pass = |iter_idx: usize, keys: &[[u16; 4]; 25], in_spec: &[[f32; 4]; 25]| -> [f32; 4] {
        let (_kt, kv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "sa-key",
            (5, 5),
            wgpu::TextureFormat::Rgba16Uint,
            &encode_rgba16u(keys),
            8,
        );
        let (_dt, dv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "sa-diff",
            (5, 5),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(&base_diff),
            8,
        );
        let (_st, sv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "sa-spec",
            (5, 5),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(in_spec),
            8,
        );
        let (_mt, mv) = upload_2d(
            &ctx.device,
            &ctx.queue,
            "sa-mom",
            (5, 5),
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(&base_mom),
            8,
        );
        let bind = AtrousViews {
            frame_uniforms: &frame_buf,
            denoise_uniforms: &dn_buf,
            pass_uniform: &module.pipelines.as_ref().unwrap().pass_bufs[iter_idx],
            key: &kv,
            in_diff: &dv,
            in_spec: &sv,
            in_var: &mv,
            moments: &mv,
        };
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test-sa-enc") });
        if iter_idx == 0 {
            module.encode_atrous_first(
                &ctx.device,
                &mut enc,
                &bind,
                [&out_diff.view, &out_spec.view, &out_var.view, &out_fb.view],
                (5, 5),
            );
        } else {
            module.encode_atrous(
                &ctx.device,
                &mut enc,
                "test-sa-later",
                &bind,
                [&out_diff.view, &out_spec.view, &out_var.view],
                (5, 5),
            );
        }
        ctx.queue.submit([enc.finish()]);
        let s = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_spec.tex, 5, 5, 8));
        s[12] // centre pixel (2, 2)
    };

    // 1. Centre roughness 0.2 -> specular output equals input bit for bit despite bright neighbours.
    let mut keys_smooth = make_grid_keys(0.8);
    keys_smooth[12] = make_key(n_face, n_face, plane_t(2, 2), true, false, 0.2);
    let mut spec_bright_n = [[100.0, 50.0, 25.0, 8.0]; 25];
    spec_bright_n[12] = [0.3125, 0.625, 1.25, 4.0];
    let s1 = run_pass(0, &keys_smooth, &spec_bright_n);
    for ch in 0..4 {
        assert_eq!(s1[ch].to_bits(), spec_bright_n[12][ch].to_bits(), "smooth rough 0.2 ch {ch} changed: {s1:?}");
    }

    // 2. Centre 0.8 with one tap at roughness 0.1 (bright 100) -> that tap gets weight 0.
    let mut keys_mix = make_grid_keys(0.8);
    keys_mix[7] = make_key(n_face, n_face, plane_t(2, 1), true, false, 0.1);
    let mut spec_one_smooth = [[1.0, 1.0, 1.0, 8.0]; 25];
    spec_one_smooth[7] = [100.0, 100.0, 100.0, 8.0];
    let s2 = run_pass(0, &keys_mix, &spec_one_smooth);
    assert_eq!(s2, [1.0, 1.0, 1.0, 8.0], "smooth tap 0.1 leaked into rough 0.8: {s2:?}");

    // 3. Centre 0.35 at step 2 (iter 1) -> passed through bit for bit (dn_spec_max_step(0.35) = 1.375);
    //    at step 1 (iter 0) it IS filtered.
    let keys_mid = make_grid_keys(0.35);
    let mut spec_step = [[2.0, 2.0, 2.0, 8.0]; 25];
    spec_step[12] = [1.0, 1.0, 1.0, 6.0];
    let s3_step2 = run_pass(1, &keys_mid, &spec_step);
    for ch in 0..4 {
        assert_eq!(
            s3_step2[ch].to_bits(),
            spec_step[12][ch].to_bits(),
            "rough 0.35 at step 2 should pass through: {s3_step2:?}"
        );
    }
    let s3_step1 = run_pass(0, &keys_mid, &spec_step);
    assert!(s3_step1[0] > 1.2 && s3_step1[3] == 6.0, "rough 0.35 at step 1 should filter: {s3_step1:?}");

    // 4. Centre 0.8, all taps 0.8 with equal luminance -> output == input bit for bit.
    let keys_rough = make_grid_keys(0.8);
    let spec_eq = [[0.75, 0.5, 0.25, 12.0]; 25];
    let s4 = run_pass(0, &keys_rough, &spec_eq);
    for ch in 0..4 {
        assert_eq!(s4[ch].to_bits(), spec_eq[12][ch].to_bits(), "uniform rough 0.8 ch {ch}: {s4:?}");
    }

    // 5. Relative luminance stop: single active neighbour (2, 1) with specular 10x brighter than centre
    //    gets weight ~ exp(-1.8) of a matching tap (strictly < exp(-1.8) at > 10x).
    let mut keys_pair = [[0u16; 4]; 25];
    keys_pair[12] = make_key(n_face, n_face, plane_t(2, 2), true, false, 0.8);
    keys_pair[7] = make_key(n_face, n_face, plane_t(2, 1), true, false, 0.8);
    let mut spec_10x = [[1.0, 1.0, 1.0, 8.0]; 25];
    spec_10x[7] = [10.0, 10.0, 10.0, 8.0];
    let s5 = run_pass(0, &keys_pair, &spec_10x);
    // out = 1 + w * 9 / (0.25 + w) => w = 0.25 * (out - 1) / (10 - out); matching tap w_match = 0.125.
    let rel_w_10x = 2.0 * (s5[0] - 1.0) / (10.0 - s5[0]);
    let exp_m18 = (-1.8f32).exp();
    assert!(
        rel_w_10x <= exp_m18 + 2.0e-3 && rel_w_10x > 0.12,
        "10x brighter specular tap relative weight {rel_w_10x:.5} expected ~exp(-1.8)={exp_m18:.5}"
    );
    let mut spec_11x = spec_10x;
    spec_11x[7] = [11.0, 11.0, 11.0, 8.0];
    let s5b = run_pass(0, &keys_pair, &spec_11x);
    let rel_w_11x = 2.0 * (s5b[0] - 1.0) / (11.0 - s5b[0]);
    assert!(
        rel_w_11x < exp_m18,
        "11x brighter specular tap relative weight {rel_w_11x:.5} must be < exp(-1.8)={exp_m18:.5}"
    );
}
