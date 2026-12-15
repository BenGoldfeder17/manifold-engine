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

#[test]
fn accumulate_rules_on_synthetic_texels() {
    let Some(ctx) = physical_context_or_skip("r8b accumulate_rules_on_synthetic_texels") else {
        return;
    };
    let mut module = DenoiseModule::new(&ctx.device, &ctx.queue);
    let _ = module.create_pipelines(&ctx.device);

    // Static camera looking +X; floor surface at t = 2.0 with normal (-1, 0, 0) (oct = (-1, 0)).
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
    let frame_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-dn-frame"),
        size: size_of::<TestDnFrame>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&frame_buf, 0, bytemuck::bytes_of(&frame));

    let dn_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-dn-params"),
        size: size_of::<DenoiseUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let env_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-dn-env"),
        size: size_of::<EnvUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let g_pos_bytes: Vec<u8> =
        [[0.5f32, 0.5, 0.0, 2.0]; 4].iter().flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes())).collect();
    let g_ids_bytes: Vec<u8> = [[0u32, 2u32]; 4].iter().flat_map(|p| p.iter().flat_map(|u| u.to_le_bytes())).collect();
    let g_nm_bytes = encode_rgba16f(&[[-1.0, 0.0, 0.0, 0.0]; 4]);

    let (_cur_pos_t, cur_pos_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-cur-pos", wgpu::TextureFormat::Rgba32Float, &g_pos_bytes, 16);
    let (_cur_ids_t, cur_ids_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-cur-ids", wgpu::TextureFormat::Rg32Uint, &g_ids_bytes, 8);
    let (_cur_nm_t, cur_nm_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-cur-nm", wgpu::TextureFormat::Rgba16Float, &g_nm_bytes, 8);
    let (_prev_pos_t, prev_pos_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-prev-pos", wgpu::TextureFormat::Rgba32Float, &g_pos_bytes, 16);
    let (_prev_ids_t, prev_ids_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-prev-ids", wgpu::TextureFormat::Rg32Uint, &g_ids_bytes, 8);
    let (_prev_nm_t, prev_nm_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-prev-nm", wgpu::TextureFormat::Rgba16Float, &g_nm_bytes, 8);

    let zeros_f16 = encode_rgba16f(&[[0.0; 4]; 4]);
    let (_raw_spec_t, raw_spec_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-raw-spec", wgpu::TextureFormat::Rgba16Float, &zeros_f16, 8);
    let (_hist_spec_t, hist_spec_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-hist-spec", wgpu::TextureFormat::Rgba16Float, &zeros_f16, 8);
    let (_albedo_t, albedo_v) =
        upload_4x1(&ctx.device, &ctx.queue, "t-albedo", wgpu::TextureFormat::Rgba8Unorm, &[255u8; 16], 4);

    let aux_valid = pack_aux_alpha(true, 0);
    let aux_bytes = encode_rgba16f(&[[0.0, 0.0, 0.0, aux_valid]; 4]);
    let (_aux_t, aux_v) = upload_4x1(&ctx.device, &ctx.queue, "t-aux", wgpu::TextureFormat::Rgba16Float, &aux_bytes, 8);

    let out_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let out_diff = TexView::new_2d(&ctx.device, "out-diff", 4, 1, wgpu::TextureFormat::Rgba16Float, out_usage);
    let out_mom = TexView::new_2d(&ctx.device, "out-mom", 4, 1, wgpu::TextureFormat::Rgba16Float, out_usage);

    let run_pass = |flags_x: u32,
                    exp_w: f32,
                    tuning: DenoiseTuning,
                    raw_diff: &[[f32; 4]; 4],
                    sun_vis: [f32; 4],
                    hist_diff: &[[f32; 4]; 4],
                    hist_mom: &[[f32; 4]; 4]|
     -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let mut env_u = EnvUniforms::zeroed();
        env_u.exposure = [1.0, 9.0, 1.0, exp_w];
        ctx.queue.write_buffer(&env_buf, 0, bytemuck::bytes_of(&env_u));

        let dn_u = DenoiseUniforms {
            sizes: [4.0, 1.0, 4.0, 1.0],
            flags: [flags_x, 0, 0, 0],
            prev_own_pos_tan: frame.prev_pos_tan,
            prev_own_fwd_aspect: frame.prev_fwd_aspect,
            prev_own_right: frame.prev_right,
            prev_own_up: [frame.prev_up_valid[0], frame.prev_up_valid[1], frame.prev_up_valid[2], 0.0],
            hist: [
                tuning.diff_max_len,
                tuning.moments_alpha_min,
                tuning.antilag_k,
                tuning.antilag_len,
            ],
            spec: [0.0; 4],
            filter: [0.0; 4],
            filter2: [0.0; 4],
        };
        ctx.queue.write_buffer(&dn_buf, 0, bytemuck::bytes_of(&dn_u));

        let (_rd_t, rd_v) = upload_4x1(
            &ctx.device,
            &ctx.queue,
            "t-raw-diff",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(raw_diff),
            8,
        );
        let sun_px = [
            [0.0, 0.0, 0.0, sun_vis[0]],
            [0.0, 0.0, 0.0, sun_vis[1]],
            [0.0, 0.0, 0.0, sun_vis[2]],
            [0.0, 0.0, 0.0, sun_vis[3]],
        ];
        let (_st_t, st_v) = upload_4x1(
            &ctx.device,
            &ctx.queue,
            "t-sun-term",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(&sun_px),
            8,
        );
        let (_hd_t, hd_v) = upload_4x1(
            &ctx.device,
            &ctx.queue,
            "t-hist-diff",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(hist_diff),
            8,
        );
        let (_hm_t, hm_v) = upload_4x1(
            &ctx.device,
            &ctx.queue,
            "t-hist-mom",
            wgpu::TextureFormat::Rgba16Float,
            &encode_rgba16f(hist_mom),
            8,
        );

        let bind = AccumulateViews {
            frame_uniforms: &frame_buf,
            denoise_uniforms: &dn_buf,
            env_uniforms: &env_buf,
            cur_pos_t: &cur_pos_v,
            cur_ids: &cur_ids_v,
            cur_norm_mot: &cur_nm_v,
            prev_pos_t: &prev_pos_v,
            prev_ids: &prev_ids_v,
            prev_norm_mot: &prev_nm_v,
            raw_diff: &rd_v,
            raw_spec: &raw_spec_v,
            aux: &aux_v,
            sun_term: &st_v,
            hist_diff: &hd_v,
            hist_moments: &hm_v,
            hist_spec: &hist_spec_v,
            albedo_rough: &albedo_v,
        };
        let mut enc =
            ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test-dn-accum") });
        module.encode_accumulate(&ctx.device, &mut enc, &bind, [&out_diff.view, &out_mom.view], (4, 1));
        ctx.queue.submit([enc.finish()]);

        let d = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_diff.tex, 4, 1, 8));
        let m = decode_rgba16f(&read_texture(&ctx.device, &ctx.queue, &out_mom.tex, 4, 1, 8));
        (d, m)
    };

    let diff_ok_a = pack_diff_alpha([0.0, 0.0, 1.0], true);
    let diff_bad_a = pack_diff_alpha([0.0, 0.0, 1.0], false);
    let raw_1 = [
        [2.0, 2.0, 2.0, diff_ok_a],
        [2.0, 2.0, 2.0, diff_bad_a],
        [f32::NAN, f32::NAN, f32::NAN, diff_ok_a],
        [2.0, 2.0, 2.0, diff_ok_a],
    ];
    let vis_1 = [1.0, -1.0, -1.0, -1.0];
    let hist_1 = [[1.0, 1.0, 1.0, 3.0]; 4];
    let mom_1 = [[1.0, 1.0, 0.5, 0.5]; 4];
    let no_antilag = DenoiseTuning { antilag_k: 0.0, ..DenoiseTuning::default() };

    // Run 1: blend, invalid indirect bit, NaN sample, unknown visibility.
    let (d1, m1) = run_pass(3, 1.0, no_antilag, &raw_1, vis_1, &hist_1, &mom_1);
    assert!((d1[0][0] - 1.25).abs() < 1e-3 && (d1[0][3] - 4.0).abs() < 1e-3, "run1 px0 diff: {:?}", d1[0]);
    assert!((m1[0][2] - 0.625).abs() < 1e-3, "run1 px0 moments: {:?}", m1[0]);
    assert!((d1[1][0] - 1.0).abs() < 1e-3 && (d1[1][3] - 3.0).abs() < 1e-3, "run1 px1 diff: {:?}", d1[1]);
    assert!((m1[1][0] - 1.0).abs() < 1e-3 && (m1[1][1] - 1.0).abs() < 1e-3, "run1 px1 mom: {:?}", m1[1]);
    assert!((d1[2][0] - 1.0).abs() < 1e-3 && (d1[2][3] - 3.0).abs() < 1e-3, "run1 px2 diff: {:?}", d1[2]);
    assert!((m1[2][0] - 1.0).abs() < 1e-3 && (m1[2][1] - 1.0).abs() < 1e-3, "run1 px2 mom: {:?}", m1[2]);
    assert!((d1[3][0] - 1.25).abs() < 1e-3 && (d1[3][3] - 4.0).abs() < 1e-3, "run1 px3 diff: {:?}", d1[3]);
    assert!((m1[3][2] - 0.5).abs() < 1e-3 && (m1[3][3] - 0.5).abs() < 1e-3, "run1 px3 vis: {:?}", m1[3]);

    // Run 2: exposure ratio w = 0.5 rescales history before blend.
    let (d2, _) = run_pass(3, 0.5, no_antilag, &raw_1, vis_1, &hist_1, &mom_1);
    assert!((d2[0][0] - 0.875).abs() < 1e-3 && (d2[0][3] - 4.0).abs() < 1e-3, "run2 px0 diff: {:?}", d2[0]);

    // Run 3: flags.x = 1 (histories invalid) -> valid pixels are exact raw sample with len = 1.
    let (d3, _) = run_pass(1, 1.0, no_antilag, &raw_1, vis_1, &hist_1, &mom_1);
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
    let (d4, m4) = run_pass(3, 1.0, DenoiseTuning::default(), &raw_4, vis_4, &hist_4, &mom_4);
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
