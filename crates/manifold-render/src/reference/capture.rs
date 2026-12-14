//! GPU sky-dome capture into a root-frame [`RefEquirect`] for the CPU reference.

use super::gpu::pre_exposure;
use super::sampling::dot3;
use super::scene::{RefEquirect, RefSun};
use super::translate::ref_sun_from_settings;
use crate::{
    DebugView, FlashlightState, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    test_support,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, SkySettings};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Default cube-face resolution used by [`capture_sky_gpu`].
pub const CAPTURE_FACE_SIZE: u32 = 128;

/// Default equirectangular map dimensions `(width, height)` produced by [`capture_sky_gpu`].
pub const CAPTURE_EQUIRECT: (u32, u32) = (512, 256);

/// Camera for cube face `i` in order `+x, -x, +y, -y, +z, -z`, at cell 0 `(0.5, 0.5, 1.0)` with
/// a 90-degree vertical field of view and `roll = 0`, `mirror = false`.
pub fn capture_camera(i: usize) -> Camera {
    let (yaw, pitch) = match i {
        0 => (0.0, 0.0),        // +x
        1 => (PI, 0.0),         // -x
        2 => (FRAC_PI_2, 0.0),  // +y
        3 => (-FRAC_PI_2, 0.0), // -y
        4 => (0.0, FRAC_PI_2),  // +z
        _ => (0.0, -FRAC_PI_2), // -z
    };
    Camera { cell: 0, pos: [0.5, 0.5, 1.0], yaw, pitch, roll: 0.0, mirror: false, fov_y: FRAC_PI_2 }
}

/// Direction on the unit sphere corresponding to equirect texel `(i, j)` of a `w x h` map.
fn equirect_dir(i: u32, j: u32, w: u32, h: u32) -> [f32; 3] {
    let u = (i as f32 + 0.5) / w as f32;
    let v = (j as f32 + 0.5) / h as f32;
    let phi = (u - 0.5) * TAU;
    let theta = v * PI;
    let (sin_t, cos_t) = theta.sin_cos();
    let (sin_p, cos_p) = phi.sin_cos();
    [sin_t * cos_p, sin_t * sin_p, cos_t]
}

/// Bilinearly resample six `face x face` linear RGB cube faces (`+x, -x, +y, -y, +z, -z`, rendered
/// with [`capture_camera`]) into an equirectangular map of `size = (width, height)`.
pub fn equirect_from_faces(faces: &[Vec<[f32; 3]>; 6], face: u32, size: (u32, u32)) -> RefEquirect {
    let (w, h) = size;
    let mut bases = [([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]); 6];
    for (i, b) in bases.iter_mut().enumerate() {
        *b = capture_camera(i).basis();
    }

    let ff = face as f32;
    let max_i = (face.saturating_sub(1)) as i32;
    let mut texels = Vec::with_capacity((w as usize) * (h as usize));

    for j in 0..h {
        for i in 0..w {
            let d = equirect_dir(i, j, w, h);
            let mut best_face = 0usize;
            let mut best_dot = f32::NEG_INFINITY;
            for (fi, (fwd, _, _)) in bases.iter().enumerate() {
                let dp = dot3(d, *fwd);
                if dp > best_dot {
                    best_dot = dp;
                    best_face = fi;
                }
            }
            let (fwd, right, up) = bases[best_face];
            let inv_z = 1.0 / dot3(d, fwd).max(1.0e-8);
            // tan(45 deg) == 1.0, aspect == 1.0.
            let ndc_x = dot3(d, right) * inv_z;
            let ndc_y = dot3(d, up) * inv_z;
            let fx = (ndc_x * 0.5 + 0.5) * ff - 0.5;
            let fy = (0.5 - ndc_y * 0.5) * ff - 0.5;

            let x0 = (fx.floor() as i32).clamp(0, max_i);
            let y0 = (fy.floor() as i32).clamp(0, max_i);
            let x1 = (x0 + 1).clamp(0, max_i);
            let y1 = (y0 + 1).clamp(0, max_i);
            let tx = f64::from((fx - fx.floor()).clamp(0.0, 1.0));
            let ty = f64::from((fy - fy.floor()).clamp(0.0, 1.0));

            let img = &faces[best_face];
            let stride = face as usize;
            let c00 = img[y0 as usize * stride + x0 as usize];
            let c10 = img[y0 as usize * stride + x1 as usize];
            let c01 = img[y1 as usize * stride + x0 as usize];
            let c11 = img[y1 as usize * stride + x1 as usize];

            let bilerp = |ch: usize| -> f32 {
                let top = f64::from(c00[ch]) + (f64::from(c10[ch]) - f64::from(c00[ch])) * tx;
                let bot = f64::from(c01[ch]) + (f64::from(c11[ch]) - f64::from(c01[ch])) * tx;
                (top + (bot - top) * ty) as f32
            };
            texels.push([bilerp(0), bilerp(1), bilerp(2)]);
        }
    }

    RefEquirect { width: w, height: h, texels }
}

/// Replace equirect texels within `mask_radius` radians of `sun.dir_root` by the mean radiance of
/// the surrounding ring `(mask_radius, 2 * mask_radius]`.
pub fn mask_sun(env: &mut RefEquirect, sun: &RefSun, mask_radius: f32) {
    let inner = f64::from(mask_radius.max(0.0));
    let outer = 2.0 * inner;
    if inner <= 0.0 || env.width == 0 || env.height == 0 {
        return;
    }
    let cos_inner = inner.cos();
    let cos_outer = outer.cos();
    let sdir = [
        f64::from(sun.dir_root[0]),
        f64::from(sun.dir_root[1]),
        f64::from(sun.dir_root[2]),
    ];

    let mut ring_sum = [0.0f64; 3];
    let mut ring_n = 0u64;
    let mut masked_idx = Vec::new();

    for j in 0..env.height {
        for i in 0..env.width {
            let d = equirect_dir(i, j, env.width, env.height);
            let mu = f64::from(d[0]) * sdir[0] + f64::from(d[1]) * sdir[1] + f64::from(d[2]) * sdir[2];
            let idx = (j * env.width + i) as usize;
            if mu >= cos_inner {
                masked_idx.push(idx);
            } else if mu >= cos_outer {
                let c = env.texels[idx];
                ring_sum[0] += f64::from(c[0]);
                ring_sum[1] += f64::from(c[1]);
                ring_sum[2] += f64::from(c[2]);
                ring_n += 1;
            }
        }
    }

    if ring_n == 0 {
        return;
    }
    let inv = 1.0 / ring_n as f64;
    let fill = [
        (ring_sum[0] * inv) as f32,
        (ring_sum[1] * inv) as f32,
        (ring_sum[2] * inv) as f32,
    ];
    for idx in masked_idx {
        env.texels[idx] = fill;
    }
}

/// Replace nadir texels within 1 degree of `-z` by the mean of the ring from 1 to 2 degrees
/// (eliminates the tiny primary-ray miss spot at the nadir of the sky-capture cell).
fn fill_nadir(env: &mut RefEquirect) {
    let cos_1 = 1.0_f64.to_radians().cos();
    let cos_2 = 2.0_f64.to_radians().cos();
    let mut ring_sum = [0.0f64; 3];
    let mut ring_n = 0u64;
    let mut nadir_idx = Vec::new();

    for j in 0..env.height {
        for i in 0..env.width {
            let d = equirect_dir(i, j, env.width, env.height);
            let mu = -f64::from(d[2]); // dot(d, -z)
            let idx = (j * env.width + i) as usize;
            if mu >= cos_1 {
                nadir_idx.push(idx);
            } else if mu >= cos_2 {
                let c = env.texels[idx];
                ring_sum[0] += f64::from(c[0]);
                ring_sum[1] += f64::from(c[1]);
                ring_sum[2] += f64::from(c[2]);
                ring_n += 1;
            }
        }
    }

    if ring_n == 0 {
        return;
    }
    let inv = 1.0 / ring_n as f64;
    let fill = [
        (ring_sum[0] * inv) as f32,
        (ring_sum[1] * inv) as f32,
        (ring_sum[2] * inv) as f32,
    ];
    for idx in nadir_idx {
        env.texels[idx] = fill;
    }
}

/// Capture the GPU's physical sky dome for `sky` as six `face x face` cube faces and resample them
/// to a [`CAPTURE_EQUIRECT`] equirectangular map in cd/m^2, with the sun disc and nadir masked out.
pub fn capture_sky_gpu(ctx: &GpuContext, sky: &SkySettings, time_secs: f32, face: u32) -> Result<RefEquirect, String> {
    if face == 0 {
        return Err("capture face size must be >= 1".to_string());
    }
    if !sky.enabled {
        let (w, h) = CAPTURE_EQUIRECT;
        return Ok(RefEquirect { width: w, height: h, texels: vec![[0.0; 3]; (w as usize) * (h as usize)] });
    }

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(1, 1, -1000.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta::default());
    let bake = LightBake::flat(world.len(), 0.0);
    let gpu_cells = pack_cells(&world, &bake);

    let rcfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (face, face),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, rcfg);
    renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
    renderer.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("manifold-sky-capture"),
        size: wgpu::Extent3d { width: face, height: face, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let render_faces = |renderer: &mut Renderer, ev100: f32| -> Result<[Vec<[f32; 3]>; 6], String> {
        let p = pre_exposure(ev100);
        let inv_p = 1.0 / p;
        let mut faces: [Vec<[f32; 3]>; 6] = std::array::from_fn(|_| Vec::new());
        for (fi, slot) in faces.iter_mut().enumerate() {
            renderer.frame_index = 0;
            renderer.prev_camera = None;
            let cam = capture_camera(fi);
            for step in 0..2u32 {
                let scene = FrameScene {
                    world: Some(&world),
                    camera: cam,
                    flashlight: FlashlightState { enabled: false, ..FlashlightState::default() },
                    sprites: &[],
                    meshes: None,
                    dynamic_lights: &[],
                    sky: *sky,
                    fog_density: 0.0,
                    time_secs,
                    post: test_support::manual_exposure(ev100),
                    hud: None,
                    reset_history: step == 0,
                    ..FrameScene::default()
                };
                let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("manifold-sky-capture-enc"),
                });
                renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, &out_view, &scene);
                ctx.queue.submit([enc.finish()]);
            }
            let res = renderer
                .read_resolved(&ctx.device, &ctx.queue)
                .ok_or_else(|| "sky capture: read_resolved returned None".to_string())?;
            *slot = res
                .color
                .into_iter()
                .map(|c| {
                    [
                        if c[0].is_finite() { (c[0] * inv_p).max(0.0) } else { 0.0 },
                        if c[1].is_finite() { (c[1] * inv_p).max(0.0) } else { 0.0 },
                        if c[2].is_finite() { (c[2] * inv_p).max(0.0) } else { 0.0 },
                    ]
                })
                .collect();
        }
        Ok(faces)
    };

    // Pass 1: probe peak sky luminance at Manual EV100 12.
    let probe_faces = render_faces(&mut renderer, 12.0)?;
    let mut l_max = 0.0f32;
    for f in &probe_faces {
        for px in f {
            l_max = l_max.max(px[0]).max(px[1]).max(px[2]);
        }
    }

    // Pass 2: re-render at exposure placing peak around 1000 inside f16 with headroom.
    let ev2 = if l_max > 0.0 && l_max.is_finite() { (l_max / 1200.0).log2().clamp(-10.0, 24.0) } else { 0.0 };
    let faces = render_faces(&mut renderer, ev2)?;

    let mut eq = equirect_from_faces(&faces, face, CAPTURE_EQUIRECT);
    fill_nadir(&mut eq);
    if let Some(sun) = ref_sun_from_settings(sky) {
        let face_px_angle = FRAC_PI_2 / face as f32;
        mask_sun(&mut eq, &sun, sun.angular_radius + 2.0 * face_px_angle);
    }
    Ok(eq)
}
