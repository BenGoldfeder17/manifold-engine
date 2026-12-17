//! Frame pass orchestration (`Renderer::render_frame`), pass encoders, and shared frame context.

use crate::bloom::PostInputs;
use crate::env::EnvState;
use crate::instances::InstanceCtx;
use crate::timing::{GpuTimer, PassId, PassSpan};
use crate::{
    DebugView, FrameScene, MAX_GPU_DYN_LIGHTS, PostUniforms, RenderConfig, RenderTargets, RenderUniforms, Renderer,
    ShadingModel, UpscaleMode, clear_att, dynamic_light_from_emissive, pack_dynamic_lights, pack_sprites,
    sort_instances_by_cell_with_order, storage_max_elems, upload_dynamic_storage,
};
use manifold_assets::{GpuMeshInst, MeshGpuFrame, draw_hud_rgba};
use manifold_core::topo::find_relative_xf;
use manifold_core::view::{Camera, MAX_SPRITES, PostEffectsState, PostProfile, ToneMapper};
use manifold_core::world::SkySettings;
use manifold_upscale::{Upscaler, halton_jitter};
use std::borrow::Cow;

/// Per-frame state shared by every pass and hook.
#[allow(dead_code)] // read by stage-A hooks
pub(crate) struct PassCtx<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub targets: &'a RenderTargets,
    pub env: &'a EnvState,
    pub uniforms: &'a wgpu::Buffer,
    pub config: RenderConfig,
    pub shading: ShadingModel,
    pub camera: Camera,
    pub prev_camera: Option<Camera>,
    pub render_size: (u32, u32),
    pub output_size: (u32, u32),
    pub frame_index: u32,
    pub reset: bool,
    pub scene_reset: bool,
    pub sky: SkySettings,
    pub fog: [f32; 4],
    pub time_secs: f32,
    /// The renderer's pass timer: `timer.render_writes(..)` for a pass's `timestamp_writes`.
    pub timer: &'a GpuTimer,
}

/// Label of the empty compute passes that time the hooks.
const TIME_MARK_LABEL: &str = "manifold-time-mark";

/// Writes one timestamp of a hook (`First` before the hook's call, `Last` after it) with an empty
/// compute pass: no pipeline, no dispatch. GPU timestamps are written once the work encoded before
/// them has finished, so the pair spans whatever passes, copies or clears the hook encoded.
/// Encodes nothing when this frame is not timed.
fn time_mark(ctx: &mut PassCtx<'_>, id: PassId, span: PassSpan) {
    let timer = ctx.timer;
    if let Some(writes) = timer.compute_writes(id, span) {
        let _pass = ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(TIME_MARK_LABEL),
            timestamp_writes: Some(writes),
        });
    }
}

/// Shared GPU resources that stage-A hooks may bind at the light pass's binding indices.
#[allow(dead_code)] // read by stage-A hooks
pub(crate) struct SharedBindings<'a> {
    pub cells: &'a wgpu::Buffer,
    pub sprites: &'a wgpu::Buffer,
    pub sprite_atlas: &'a wgpu::TextureView,
    pub mesh_nodes: &'a wgpu::Buffer,
    pub mesh_tris: &'a wgpu::Buffer,
    pub mesh_insts: &'a wgpu::Buffer,
    pub mesh_tex: &'a wgpu::TextureView,
    pub decor_atlas: &'a wgpu::TextureView,
    pub decor_rects: &'a wgpu::Buffer,
    pub decal_atlas: &'a wgpu::TextureView,
    pub decal_rects: &'a wgpu::Buffer,
    pub dyn_lights: &'a wgpu::Buffer,
    pub custom_pbr_slots: &'a wgpu::Buffer,
    pub mesh_sampler: &'a wgpu::Sampler,
    pub mesh_tex_large: &'a wgpu::TextureView,
    pub mesh_tex_huge: &'a wgpu::TextureView,
    pub blue_noise: &'a wgpu::TextureView,
    pub mesh_materials: &'a wgpu::Buffer,
    pub env_map: &'a wgpu::TextureView,
    pub env_sampler: &'a wgpu::Sampler,
    pub light_profiles: &'a wgpu::Buffer,
    pub aniso_sampler: &'a wgpu::Sampler,
    pub cell_runs: &'a wgpu::TextureView,
    pub splat: &'a wgpu::TextureView,
}

struct FrameUniformMeta {
    jitter: [f32; 2],
    prev_camera: Option<Camera>,
    reset: bool,
}

impl Renderer {
    /// Encode a complete ray-traced + denoised + upscaled + post-processed frame into `target_view`.
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        scene: &FrameScene<'_>,
    ) {
        self.timer.begin_frame(device);

        // 0. Effective shading model (warn once when physical is requested but unprepared).
        let phys = self.config.shading == ShadingModel::Physical && self.physical.is_some();
        if self.config.shading == ShadingModel::Physical && !phys && !self.warned_physical_unprepared {
            self.warned_physical_unprepared = true;
            let reason = self.physical_refusal.as_deref().unwrap_or("call Renderer::prepare_physical");
            eprintln!(
                "manifold-render: warning: physical shading is not prepared ({reason}); rendering stylised (warned once)"
            );
        }
        let shading = if phys { ShadingModel::Physical } else { ShadingModel::Stylised };
        if self.config.debug_view == DebugView::WalkCost {
            let light_bgl = match shading {
                ShadingModel::Physical => &self.physical.as_ref().unwrap().light_bgl,
                ShadingModel::Stylised => &self.light_bgl,
            };
            let light_targets = crate::shading::light_color_targets(shading);
            self.walk_cost.ensure(device, shading, &self.gbuf_bgl, light_bgl, &light_targets);
        }

        // 1. Sizes and render targets.
        let out_sz = (self.config.output_size.0.max(1), self.config.output_size.1.max(1));
        let render_sz = self.planned_render_size(out_sz);
        if self
            .targets
            .as_ref()
            .is_none_or(|t| t.render_size != render_sz || t.output_size != out_sz || t.physical.is_some() != phys)
        {
            self.targets = Some(RenderTargets::new(device, render_sz, out_sz, phys));
            self.prev_camera = None;
        }

        // 2. Sprites upload.
        let sprite_count = self.upload_frame_sprites(queue, scene.sprites);

        // 3. Meshes, instance preparation, and cell-run table.
        self.dropped_mesh_instances = 0;
        let (mesh_inst_count, has_view_model) = if let Some(full) = scene.meshes
            && !full.is_empty()
        {
            let mf = self.upload_frame_meshes(device, queue, full);
            self.upload_frame_instances(device, queue, scene, &mf, shading)
        } else {
            self.mesh_insts_sorted.clear();
            self.mesh_inst_order.clear();
            self.instances.clear_motion_history();
            self.cell_runs.update(device, queue, &[], self.cell_count);
            (0, false)
        };

        // 4. Jitter, previous camera reprojection, dynamic lights, and RenderUniforms write.
        let umeta = self.write_frame_uniforms(
            queue,
            scene,
            shading,
            (render_sz, out_sz),
            (sprite_count, mesh_inst_count, has_view_model),
        );

        // 5. Physical environment uniform write.
        self.env.write_frame(queue, scene, &self.config, phys, scene.reset_history);

        // 6. HUD overlay upload.
        self.update_hud_overlay(queue, scene, out_sz);

        // 7-17. GPU passes and hooks.
        let targets = self.targets.as_ref().unwrap();
        let mut ctx = PassCtx {
            device,
            queue,
            encoder,
            targets,
            env: &self.env,
            uniforms: &self.uniform_buf,
            config: self.config,
            shading,
            camera: scene.camera,
            prev_camera: umeta.prev_camera,
            render_size: render_sz,
            output_size: out_sz,
            frame_index: self.frame_index,
            reset: umeta.reset,
            scene_reset: scene.reset_history,
            sky: scene.sky,
            fog: [scene.fog_color[0], scene.fog_color[1], scene.fog_color[2], scene.fog_density],
            time_secs: scene.time_secs,
            timer: &self.timer,
        };
        self.environment.encode_upload(&mut ctx);
        self.encode_gbuffer(&mut ctx);
        {
            let shared = SharedBindings {
                cells: &self.cells_buf,
                sprites: &self.sprites_buf,
                sprite_atlas: &self.sprite_atlas_view,
                mesh_nodes: &self.mesh_nodes_buf,
                mesh_tris: &self.mesh_tris_buf,
                mesh_insts: &self.mesh_insts_buf,
                mesh_tex: &self.mesh_tex_view,
                decor_atlas: &self.decor_atlas_view,
                decor_rects: &self.decor_rects_buf,
                decal_atlas: &self.decal_atlas_view,
                decal_rects: &self.decal_rects_buf,
                dyn_lights: &self.dyn_lights_buf,
                custom_pbr_slots: &self.custom_pbr_slots_buf,
                mesh_sampler: &self.mesh_sampler,
                mesh_tex_large: &self.large_tex_view,
                mesh_tex_huge: &self.huge_tex_view,
                blue_noise: self.blue_noise.view(),
                mesh_materials: self.mesh_materials.buffer(),
                env_map: self.environment.view(),
                env_sampler: self.environment.sampler(),
                light_profiles: self.light_profiles.buffer(),
                aniso_sampler: &self.aniso_sampler,
                cell_runs: self.cell_runs.view(),
                splat: &self.default_texture_view,
            };
            if ctx.shading == ShadingModel::Physical {
                time_mark(&mut ctx, PassId::Probe, PassSpan::First);
            }
            self.probes.encode(&mut ctx, &shared);
            // Timed with the probes (`PassId::Probe`): both are physical-only side walks.
            self.fog_shafts.encode(&mut ctx, &shared);
            if ctx.shading == ShadingModel::Physical {
                time_mark(&mut ctx, PassId::Probe, PassSpan::Last);
            }
        }
        self.encode_light(&mut ctx);
        if ctx.shading == ShadingModel::Physical {
            time_mark(&mut ctx, PassId::Denoise, PassSpan::First);
        }
        self.denoise.encode(&mut ctx);
        if ctx.shading == ShadingModel::Physical {
            time_mark(&mut ctx, PassId::Denoise, PassSpan::Last);
        }
        self.encode_resolve(&mut ctx);
        if ctx.shading == ShadingModel::Physical {
            time_mark(&mut ctx, PassId::Exposure, PassSpan::First);
        }
        self.exposure.encode(&mut ctx);
        if ctx.shading == ShadingModel::Physical {
            time_mark(&mut ctx, PassId::Exposure, PassSpan::Last);
        }
        self.upscaler.set_exposure_source((ctx.shading == ShadingModel::Physical).then(|| self.env.buffer()));
        self.upscaler.set_physical_reconstructor(ctx.shading == ShadingModel::Physical);
        self.upscaler.set_timestamp_writes(ctx.timer.upscale_writes());
        let upscaled = Self::encode_upscale(&mut self.upscaler, &mut ctx, umeta.jitter);

        // 15. Post uniforms write (between upscale and bloom).
        let post_exp = if phys { scene.post.exposure * self.env.last_exposure() } else { scene.post.exposure };
        let post_physical = ctx.shading == ShadingModel::Physical;
        let post_u = post_uniforms_for(&PostFrame {
            post: &scene.post,
            output_size: out_sz,
            debug_view: self.config.debug_view,
            srgb_surface: self.target_format.is_srgb(),
            physical: post_physical,
            frame_index: ctx.frame_index,
            exposure_scale: post_exp,
            auto_exposure: self.exposure.will_publish(),
            physical_bloom: self.bloom.will_run_physical(&scene.post, post_physical, self.config.debug_view),
        });
        queue.write_buffer(&self.post_uniform_buf, 0, bytemuck::bytes_of(&post_u));

        // 16-17. Bloom and present passes.
        let post_inputs = PostInputs {
            layout: &self.post_bgl,
            uniforms: &self.post_uniform_buf,
            hdr: &upscaled,
            hud: &targets.hud_tex_view,
            sampler: &self.linear_sampler,
            env: self.env.buffer(),
            target: &targets.bloom_tex_view,
        };
        time_mark(&mut ctx, PassId::Bloom, PassSpan::First);
        self.bloom.encode(&mut ctx, &post_inputs);
        time_mark(&mut ctx, PassId::Bloom, PassSpan::Last);
        self.encode_post(&mut ctx, &upscaled, target_view);

        self.timer.end_frame(encoder);

        // 18. Frame bookkeeping.
        let _ = &targets.g_norm_mot;
        self.walk_cost.last_frame = (self.config.debug_view == DebugView::WalkCost).then_some((shading, render_sz));
        self.prev_camera = Some(scene.camera);
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    fn upload_frame_sprites(&mut self, queue: &wgpu::Queue, sprites: &[manifold_core::view::SpriteInst]) -> u32 {
        let dropped_sprites = pack_sprites(sprites, &mut self.sprites_sorted);
        if dropped_sprites > 0 && !self.warned_sprite_cap {
            self.warned_sprite_cap = true;
            eprintln!(
                "manifold-render: warning: {dropped_sprites} sprite(s) dropped this frame: only the first \
                 {MAX_SPRITES} of the list are drawn (warned once)"
            );
        }
        self.dropped_sprites = dropped_sprites;
        let sprite_count = self.sprites_sorted.len();
        if sprite_count > 0 {
            queue.write_buffer(&self.sprites_buf, 0, bytemuck::cast_slice(&self.sprites_sorted));
        }
        sprite_count as u32
    }

    pub(crate) fn upload_frame_meshes<'f>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        full: &'f MeshGpuFrame,
    ) -> Cow<'f, MeshGpuFrame> {
        let (cap_n, cap_t) = crate::mesh_buffer_capacity(device);
        let cap_i = storage_max_elems::<GpuMeshInst>(device).min(manifold_assets::MAX_FRAME_INSTANCES);
        let mf = if full.node_count() > cap_n || full.tri_count() > cap_t || full.instances.len() > cap_i {
            let mut t = full.clone();
            let dropped = t.truncate_to_fit(cap_n, cap_t, cap_i);
            if dropped > 0 && !self.warned_mesh_drop {
                self.warned_mesh_drop = true;
                eprintln!(
                    "manifold-render: warning: {dropped} mesh instance(s) dropped this frame: the frame needs \
                     {} triangles / {} nodes / {} instances but at most {cap_t} / {cap_n} / {cap_i} fit on this GPU \
                     (warned once)",
                    full.tri_count(),
                    full.node_count(),
                    full.instances.len()
                );
            }
            self.dropped_mesh_instances = dropped;
            Cow::Owned(t)
        } else {
            Cow::Borrowed(full)
        };
        self.mesh_upload.upload_frame_geometry(
            device,
            queue,
            &mut self.mesh_nodes_buf,
            &mut self.mesh_nodes_cap,
            &mut self.mesh_tris_buf,
            &mut self.mesh_tris_cap,
            &mf,
            cap_n,
            cap_t,
        );
        if !self.warned_mesh_limits {
            let problems = full.limit_warnings();
            if !problems.is_empty() {
                self.warned_mesh_limits = true;
                for p in problems {
                    eprintln!("manifold-render: warning: {p} (warned once)");
                }
            }
        }
        mf
    }

    pub(crate) fn upload_frame_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &FrameScene<'_>,
        frame: &MeshGpuFrame,
        shading: ShadingModel,
    ) -> (u32, bool) {
        let has_view_model =
            sort_instances_by_cell_with_order(&frame.instances, &mut self.mesh_insts_sorted, &mut self.mesh_inst_order);
        // Per-cell instance BVHs: reorders the instances of crowded cells into leaf order, so it
        // runs before anything below records positions in the sorted list.
        self.cell_runs.build_tlas(&mut self.mesh_insts_sorted, &mut self.mesh_inst_order);
        let targets = self.targets.as_ref().expect("targets allocated before upload_frame_instances");
        let inst_ctx = InstanceCtx {
            camera: scene.camera,
            config: self.config,
            shading,
            render_size: targets.render_size,
            output_size: targets.output_size,
            world: scene.world,
            frame,
            large_tex_size: self.large_tex_size,
            reset: scene.reset_history,
        };
        self.instances.prepare(&mut self.mesh_insts_sorted, &inst_ctx);
        let reset_motion = scene.reset_history || self.prev_camera.is_none();
        let max_prev = storage_max_elems::<[f32; 4]>(device);
        let any_prev = self.instances.prepare_motion(
            &self.mesh_insts_sorted,
            &self.mesh_inst_order,
            frame,
            reset_motion,
            max_prev,
            &mut self.mesh_prev_scratch,
        );
        if any_prev {
            let old_cap = self.mesh_prev_cap;
            upload_dynamic_storage(
                device,
                queue,
                "manifold-mesh-prev",
                &mut self.mesh_prev_buf,
                &mut self.mesh_prev_cap,
                &self.mesh_prev_scratch,
                max_prev,
            );
            let written = self.mesh_prev_scratch.len().min(max_prev);
            if self.mesh_prev_cap != old_cap {
                self.mesh_prev_dirty_elems = written;
            } else {
                self.mesh_prev_dirty_elems = self.mesh_prev_dirty_elems.max(written);
            }
        } else if self.mesh_prev_dirty_elems > 0 {
            let clear_len = self.mesh_prev_dirty_elems.min(self.mesh_prev_cap);
            self.mesh_prev_scratch.clear();
            self.mesh_prev_scratch.resize(clear_len, [0.0; 4]);
            queue.write_buffer(&self.mesh_prev_buf, 0, bytemuck::cast_slice(&self.mesh_prev_scratch));
            self.mesh_prev_dirty_elems = 0;
        }
        let cap_i = storage_max_elems::<GpuMeshInst>(device).min(manifold_assets::MAX_FRAME_INSTANCES);
        upload_dynamic_storage(
            device,
            queue,
            "manifold-mesh-insts",
            &mut self.mesh_insts_buf,
            &mut self.mesh_insts_cap,
            &self.mesh_insts_sorted,
            cap_i,
        );
        self.cell_runs.update(device, queue, &self.mesh_insts_sorted, self.cell_count);
        (self.mesh_insts_sorted.len() as u32, has_view_model)
    }

    fn write_frame_uniforms(
        &mut self,
        queue: &wgpu::Queue,
        scene: &FrameScene<'_>,
        shading: ShadingModel,
        (render_sz, out_sz): ((u32, u32), (u32, u32)),
        (sprite_count, mesh_inst_count, has_view_model): (u32, u32, bool),
    ) -> FrameUniformMeta {
        let use_jitter = self.config.debug_view == DebugView::None && self.config.upscale_mode != UpscaleMode::Bilinear;
        let jitter = if use_jitter {
            halton_jitter(self.frame_index, self.config.quality_preset.jitter_phase_count())
        } else {
            [0.0, 0.0]
        };

        let aspect = out_sz.0 as f32 / out_sz.1 as f32;
        let (fwd, right, up) = scene.camera.basis();
        let tan_half = (scene.camera.fov_y * 0.5).tan();

        let mut prev_pos_tan = [0.0f32; 4];
        let mut prev_fwd_aspect = [0.0f32; 4];
        let mut prev_right = [0.0f32; 4];
        let mut prev_up_valid = [0.0f32; 4];
        let mut reprojected_prev = None;

        if !scene.reset_history
            && let Some(prev_cam) = self.prev_camera
        {
            let maybe_xf = if prev_cam.cell == scene.camera.cell {
                Some(manifold_core::topo::Xf::IDENTITY)
            } else if let Some(w) = scene.world {
                find_relative_xf(w, prev_cam.cell, scene.camera.cell, 4)
            } else {
                None
            };
            if let Some(xf) = maybe_xf {
                let p_pos = xf.point3(prev_cam.pos);
                let mut xformed_prev = prev_cam;
                xformed_prev.cell = scene.camera.cell;
                xformed_prev.pos = p_pos;
                xformed_prev.yaw = xf.yaw(prev_cam.yaw);
                xformed_prev.mirror = prev_cam.mirror ^ xf.mirror;
                let (pf, pr, pu) = xformed_prev.basis();
                prev_pos_tan = [p_pos[0], p_pos[1], p_pos[2], (prev_cam.fov_y * 0.5).tan()];
                prev_fwd_aspect = [pf[0], pf[1], pf[2], aspect];
                prev_right = [pr[0], pr[1], pr[2], 0.0];
                prev_up_valid = [pu[0], pu[1], pu[2], 1.0];
                reprojected_prev = Some(xformed_prev);
            }
        }

        let emissive_slice = if shading == ShadingModel::Physical {
            scene.meshes.map(|m| m.emissive_lights.as_slice()).unwrap_or(&[])
        } else {
            &[]
        };
        let stylised_convert = shading != ShadingModel::Physical
            && scene.dynamic_lights.iter().any(|dl| dl.units != crate::LightUnits::Stylised);
        let dropped = if stylised_convert {
            // Stylised shading reads every light on the stylised scale: convert physical ones.
            self.merged_dyn_lights.clear();
            self.merged_dyn_lights.extend(scene.dynamic_lights.iter().map(crate::stylised_dynamic_light));
            pack_dynamic_lights(
                scene.world,
                Some(scene.camera.cell),
                &self.merged_dyn_lights,
                &mut self.dyn_lights_scratch,
            )
        } else if emissive_slice.is_empty() {
            pack_dynamic_lights(
                scene.world,
                Some(scene.camera.cell),
                scene.dynamic_lights,
                &mut self.dyn_lights_scratch,
            )
        } else {
            self.merged_dyn_lights.clear();
            self.merged_dyn_lights.reserve(scene.dynamic_lights.len() + emissive_slice.len());
            self.merged_dyn_lights.extend_from_slice(scene.dynamic_lights);
            for em in emissive_slice {
                self.merged_dyn_lights.push(dynamic_light_from_emissive(em));
            }
            pack_dynamic_lights(
                scene.world,
                Some(scene.camera.cell),
                &self.merged_dyn_lights,
                &mut self.dyn_lights_scratch,
            )
        };
        if dropped > 0 && !self.warned_dyn_light_cap {
            self.warned_dyn_light_cap = true;
            eprintln!(
                "manifold-render: warning: {dropped} dynamic light(s) dropped this frame: their cell images \
                 do not fit the {MAX_GPU_DYN_LIGHTS}-entry GPU light table (warned once)"
            );
        }
        self.dropped_dyn_lights = dropped;
        let gpu_dyn_lights = &self.dyn_lights_scratch;
        if !gpu_dyn_lights.is_empty() {
            queue.write_buffer(&self.dyn_lights_buf, 0, bytemuck::cast_slice(gpu_dyn_lights));
        }
        let dyn_light_count = gpu_dyn_lights.len().min(MAX_GPU_DYN_LIGHTS) as u32;

        let mut view_flags = if scene.camera.mirror { 1u32 } else { 0 };
        if scene.sky.enabled {
            view_flags |= 2;
        }
        if scene.flashlight.enabled {
            view_flags |= 4;
        }
        if has_view_model {
            view_flags |= 8;
        }
        view_flags |= (dyn_light_count & 0xFFFF) << 8;

        let uniforms = RenderUniforms {
            cam_pos_tan: [scene.camera.pos[0], scene.camera.pos[1], scene.camera.pos[2], tan_half],
            cam_fwd_aspect: [fwd[0], fwd[1], fwd[2], aspect],
            cam_right_jx: [right[0], right[1], right[2], jitter[0]],
            cam_up_jy: [up[0], up[1], up[2], jitter[1]],
            prev_pos_tan,
            prev_fwd_aspect,
            prev_right,
            prev_up_valid,
            res_info: [render_sz.0 as f32, render_sz.1 as f32, out_sz.0 as f32, out_sz.1 as f32],
            counts: [scene.camera.cell, self.cell_count, sprite_count, mesh_inst_count],
            mode_flags: [
                self.config.quality.as_u32(),
                self.config.debug_view.as_u32(),
                self.frame_index,
                view_flags,
            ],
            fog_info: [scene.fog_color[0], scene.fog_color[1], scene.fog_color[2], scene.fog_density],
            light_time: [
                scene.light_color[0],
                scene.light_color[1],
                scene.light_color[2],
                scene.time_secs,
            ],
            sky_zenith: [
                scene.sky.zenith_color[0],
                scene.sky.zenith_color[1],
                scene.sky.zenith_color[2],
                scene.sky.sun_intensity,
            ],
            sky_horizon: [
                scene.sky.horizon_color[0],
                scene.sky.horizon_color[1],
                scene.sky.horizon_color[2],
                scene.flashlight.range,
            ],
            sun_dir: [
                scene.sky.sun_dir[0],
                scene.sky.sun_dir[1],
                scene.sky.sun_dir[2],
                scene.flashlight.spot_cos,
            ],
            sun_color: [
                scene.sky.sun_color[0],
                scene.sky.sun_color[1],
                scene.sky.sun_color[2],
                scene.flashlight.intensity,
            ],
            vfx_counts: [
                self.decal_kind_count,
                (self.decal_records.len() as u32).saturating_sub(self.decal_kind_count),
                0,
                0,
            ],
            view_player: [scene.view_player as u32, 0, 0, 0],
            flash_color_cd: {
                let fin = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
                let c = scene.flashlight.color;
                [fin(c[0]), fin(c[1]), fin(c[2]), fin(scene.flashlight.candela)]
            },
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        FrameUniformMeta { jitter, prev_camera: reprojected_prev, reset: scene.reset_history || prev_up_valid[3] < 0.5 }
    }

    fn update_hud_overlay(&mut self, queue: &wgpu::Queue, scene: &FrameScene<'_>, out_sz: (u32, u32)) {
        let targets = self.targets.as_mut().unwrap();
        let full_rect = [0, 0, out_sz.0, out_sz.1];
        if let Some(overlay) = scene.hud_overlay_rgba
            && overlay.len() == targets.hud_cpu_buf.len()
        {
            let revision = scene.hud_overlay_revision;
            let previous = revision.and_then(|r| r.checked_sub(1));
            if revision.is_some() && revision == targets.hud_revision {
                self.hud_overlay_uploads.2 += 1;
            } else if let Some(rects) = scene.hud_overlay_dirty
                && previous.is_some()
                && previous == targets.hud_revision
            {
                for &[x, y, w, h] in rects {
                    let (x0, y0) = (x.min(out_sz.0), y.min(out_sz.1));
                    let (x1, y1) = (x.saturating_add(w).min(out_sz.0), y.saturating_add(h).min(out_sz.1));
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    for row in y0 as usize..y1 as usize {
                        let a = (row * out_sz.0 as usize + x0 as usize) * 4;
                        let b = (row * out_sz.0 as usize + x1 as usize) * 4;
                        targets.hud_cpu_buf[a..b].copy_from_slice(&overlay[a..b]);
                    }
                    targets.write_hud_rect(queue, [x0, y0, x1 - x0, y1 - y0]);
                }
                self.hud_overlay_uploads.1 += 1;
            } else {
                targets.hud_cpu_buf.copy_from_slice(overlay);
                targets.write_hud_rect(queue, full_rect);
                self.hud_overlay_uploads.0 += 1;
            }
            targets.hud_revision = revision;
        } else {
            if let Some(hud) = scene.hud {
                draw_hud_rgba(hud, scene.post.profile, &mut targets.hud_cpu_buf, out_sz.0, out_sz.1);
            } else {
                targets.hud_cpu_buf.fill(0);
            }
            targets.write_hud_rect(queue, full_rect);
            self.hud_overlay_uploads.0 += 1;
            targets.hud_revision = None;
        }
    }

    pub(crate) fn encode_gbuffer(&self, ctx: &mut PassCtx<'_>) {
        let gbuf_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-gbuf-bg"),
            layout: &self.gbuf_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.sprites_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.sprite_atlas_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: self.mesh_nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.mesh_tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.mesh_insts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.mesh_tex_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.large_tex_view) },
                wgpu::BindGroupEntry { binding: 9, resource: self.mesh_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(self.cell_runs.view()),
                },
                wgpu::BindGroupEntry { binding: 11, resource: ctx.env.buffer().as_entire_binding() },
            ],
        });
        let timer = ctx.timer;
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-pass-gbuffer"),
            color_attachments: &[
                Some(clear_att(&ctx.targets.g_pos_t_view)),
                Some(clear_att(&ctx.targets.g_ids_view)),
                Some(clear_att(&ctx.targets.g_norm_mot_view)),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes(PassId::Gbuffer, PassSpan::Whole),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pipe = if ctx.config.debug_view == DebugView::WalkCost {
            &self.walk_cost.pipelines(ctx.shading).expect("walk-cost pipelines are created before the pass").gbuffer
        } else {
            match ctx.shading {
                ShadingModel::Physical => &self.physical.as_ref().unwrap().gbuf_pipe,
                ShadingModel::Stylised => &self.gbuf_pipe,
            }
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &gbuf_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(crate) fn encode_light(&self, ctx: &mut PassCtx<'_>) {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: self.sprites_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.sprite_atlas_view) },
            wgpu::BindGroupEntry { binding: 4, resource: self.mesh_nodes_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: self.mesh_tris_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: self.mesh_insts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.mesh_tex_view) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.decor_atlas_view) },
            wgpu::BindGroupEntry { binding: 9, resource: self.decor_rects_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.decal_atlas_view) },
            wgpu::BindGroupEntry { binding: 11, resource: self.decal_rects_buf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&ctx.targets.g_pos_t_view),
            },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&ctx.targets.g_ids_view) },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&ctx.targets.g_norm_mot_view),
            },
            wgpu::BindGroupEntry { binding: 15, resource: self.dyn_lights_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: self.custom_pbr_slots_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::Sampler(&self.mesh_sampler) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&self.large_tex_view) },
        ];
        if let (ShadingModel::Physical, Some(pt)) = (ctx.shading, ctx.targets.physical.as_ref()) {
            let p = self.physical.as_ref().unwrap();
            entries.extend([
                wgpu::BindGroupEntry { binding: 20, resource: ctx.env.buffer().as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(self.blue_noise.view()),
                },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.huge_tex_view) },
                wgpu::BindGroupEntry { binding: 23, resource: self.mesh_materials.buffer().as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: wgpu::BindingResource::TextureView(self.environment.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: wgpu::BindingResource::Sampler(self.environment.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: wgpu::BindingResource::TextureView(self.probes.atlas_view()),
                },
                wgpu::BindGroupEntry { binding: 27, resource: self.light_profiles.buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 28, resource: wgpu::BindingResource::Sampler(&self.aniso_sampler) },
                wgpu::BindGroupEntry {
                    binding: 29,
                    resource: wgpu::BindingResource::TextureView(self.cell_runs.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 30,
                    resource: wgpu::BindingResource::TextureView(&self.default_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 31,
                    resource: wgpu::BindingResource::TextureView(&pt.sun_term_storage),
                },
            ]);
            let light_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-light-phys-bg"),
                layout: &p.light_bgl,
                entries: &entries,
            });
            let timer = ctx.timer;
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-light"),
                color_attachments: &[
                    Some(clear_att(&ctx.targets.diff_irrad_view)),
                    Some(clear_att(&ctx.targets.spec_em_view)),
                    Some(clear_att(&ctx.targets.albedo_rough_view)),
                    Some(clear_att(&pt.aux_view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(PassId::Light, PassSpan::Whole),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let pipe = if ctx.config.debug_view == DebugView::WalkCost {
                &self.walk_cost.pipelines(ctx.shading).expect("walk-cost pipelines are created before the pass").light
            } else {
                &p.light_pipe
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &light_bg, &[]);
            pass.draw(0..3, 0..1);
        } else {
            entries.extend([
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.huge_tex_view) },
                wgpu::BindGroupEntry { binding: 23, resource: self.mesh_materials.buffer().as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 29,
                    resource: wgpu::BindingResource::TextureView(self.cell_runs.view()),
                },
            ]);
            let light_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-light-bg"),
                layout: &self.light_bgl,
                entries: &entries,
            });
            let timer = ctx.timer;
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-light"),
                color_attachments: &[
                    Some(clear_att(&ctx.targets.diff_irrad_view)),
                    Some(clear_att(&ctx.targets.spec_em_view)),
                    Some(clear_att(&ctx.targets.albedo_rough_view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(PassId::Light, PassSpan::Whole),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let pipe = if ctx.config.debug_view == DebugView::WalkCost {
                &self.walk_cost.pipelines(ctx.shading).expect("walk-cost pipelines are created before the pass").light
            } else {
                &self.light_pipe
            };
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &light_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub(crate) fn encode_resolve(&self, ctx: &mut PassCtx<'_>) {
        let (resolve_bg, pipe) =
            if let (ShadingModel::Physical, Some(pt)) = (ctx.shading, ctx.targets.physical.as_ref()) {
                let p = self.physical.as_ref().unwrap();
                let dv = self.denoise.resolve_inputs(ctx.targets, pt);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("manifold-resolve-phys-bg"),
                    layout: &p.resolve_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_pos_t_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_ids_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_norm_mot_view),
                        },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(dv.diffuse) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(dv.specular) },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.albedo_rough_view),
                        },
                        wgpu::BindGroupEntry { binding: 7, resource: self.cells_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: ctx.env.buffer().as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&pt.aux_view) },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(&pt.sun_term_view),
                        },
                        wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(dv.sun_vis) },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::TextureView(self.environment.view()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::Sampler(self.environment.sampler()),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(self.fog_shafts.resolve_view()),
                        },
                    ],
                });
                (bg, &p.resolve_pipe)
            } else {
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("manifold-resolve-bg"),
                    layout: &self.resolve_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_pos_t_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_ids_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.g_norm_mot_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.diff_irrad_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.spec_em_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&ctx.targets.albedo_rough_view),
                        },
                        wgpu::BindGroupEntry { binding: 7, resource: self.cells_buf.as_entire_binding() },
                    ],
                });
                (bg, &self.resolve_pipe)
            };
        let timer = ctx.timer;
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-pass-resolve"),
            color_attachments: &[
                Some(clear_att(&ctx.targets.resolved_hdr_view)),
                Some(clear_att(&ctx.targets.dlss_depth_view)),
                Some(clear_att(&ctx.targets.dlss_motion_view)),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes(PassId::Resolve, PassSpan::Whole),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &resolve_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(crate) fn encode_upscale(
        upscaler: &mut Upscaler,
        ctx: &mut PassCtx<'_>,
        jitter: [f32; 2],
    ) -> wgpu::TextureView {
        let eff_upscale_mode =
            if ctx.config.debug_view != DebugView::None { UpscaleMode::Bilinear } else { ctx.config.upscale_mode };
        let eff_sharpness = ctx.config.effective_rcas_sharpness(ctx.shading);
        upscaler
            .upscale_view(
                ctx.device,
                ctx.queue,
                ctx.encoder,
                0,
                eff_upscale_mode,
                ctx.config.quality_preset,
                eff_sharpness,
                ctx.render_size,
                ctx.output_size,
                jitter,
                ctx.reset,
                &ctx.targets.resolved_hdr,
                &ctx.targets.resolved_hdr_view,
                &ctx.targets.dlss_depth,
                &ctx.targets.dlss_depth_view,
                &ctx.targets.dlss_motion,
                &ctx.targets.dlss_motion_view,
            )
            .clone()
    }

    pub(crate) fn encode_post(
        &self,
        ctx: &mut PassCtx<'_>,
        upscaled: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
    ) {
        self.exposure.publish(ctx.encoder, ctx.env.buffer());
        let present_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-present-bg"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.post_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(upscaled) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(self.bloom.present_view(&ctx.targets.bloom_tex_view)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ctx.targets.hud_tex_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: self.env.buffer().as_entire_binding() },
            ],
        });
        let mut att = clear_att(target_view);
        if self.present_rect.is_some() {
            // Split-screen: keep what the other views drew.
            att.ops.load = wgpu::LoadOp::Load;
        }
        let timer = ctx.timer;
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-pass-present"),
            color_attachments: &[Some(att)],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes(PassId::Post, PassSpan::Whole),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some([x, y, w, h]) = self.present_rect {
            pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
            pass.set_scissor_rect(x, y, w, h);
        }
        pass.set_pipeline(&self.present_pipe);
        pass.set_bind_group(0, &present_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// One view's post inputs for one frame.
pub(crate) struct PostFrame<'a> {
    pub post: &'a PostEffectsState,
    pub output_size: (u32, u32),
    pub debug_view: DebugView,
    pub srgb_surface: bool,
    pub physical: bool,
    pub frame_index: u32,
    pub exposure_scale: f32,
    pub auto_exposure: bool,
    pub physical_bloom: bool,
}

pub(crate) fn post_dither_enabled(t: ToneMapper, physical: bool, debug_view: DebugView) -> bool {
    debug_view == DebugView::None && (t != ToneMapper::AcesFitted || physical)
}

pub(crate) fn post_uniforms_for(f: &PostFrame<'_>) -> PostUniforms {
    let profile_code = match f.post.profile {
        PostProfile::CleanModern => 0.0,
        PostProfile::CinematicFilmic => 1.0,
        PostProfile::RetroCamcorder => 2.0,
        PostProfile::HighContrastSciFi => 3.0,
    };
    let is_srgb_surface = if f.srgb_surface { 1.0 } else { 0.0 };
    let is_none = f.debug_view == DebugView::None;
    let mut bits = 0u32;
    if post_dither_enabled(f.post.tone_mapper, f.physical, f.debug_view) {
        bits |= crate::POST_FLAG_DITHER;
    }
    let wb = if is_none { f.post.white_balance() } else { None };
    if wb.is_some() {
        bits |= crate::POST_FLAG_WHITE_BALANCE;
    }
    if is_none && f.auto_exposure {
        bits |= crate::POST_FLAG_AUTO_EXPOSURE;
    }
    if is_none && f.physical_bloom {
        bits |= crate::POST_FLAG_PHYSICAL_BLOOM;
    }
    let m = wb.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let tone_code = if is_none { f.post.tone_mapper.as_u32() } else { 0 };
    let exp_w = if is_none && f.auto_exposure { f.post.exposure } else { f.exposure_scale };
    let bloom_clean = if f.post.bloom_intensity.is_finite() { f.post.bloom_intensity.max(0.0) } else { 0.0 };
    let bloom_amt = if !is_none {
        0.0
    } else if f.physical_bloom {
        bloom_clean.min(1.0)
    } else {
        bloom_clean
    };
    PostUniforms {
        size_time_exp: [f.output_size.0 as f32, f.output_size.1 as f32, f.post.time, exp_w],
        effects: [bloom_amt, f.post.glitch, f.post.threat, f.post.snow],
        flags: [
            if is_none { profile_code } else { 0.0 },
            is_srgb_surface,
            if is_none { f.post.vignette } else { 0.0 },
            if !is_none { 1.0 } else { 0.0 },
        ],
        tone: [tone_code, bits, f.frame_index, 0],
        wb_row0: [m[0][0], m[0][1], m[0][2], 0.0],
        wb_row1: [m[1][0], m[1][1], m[1][2], 0.0],
        wb_row2: [m[2][0], m[2][1], m[2][2], 0.0],
    }
}

#[cfg(test)]
mod post_uniform_tests {
    use super::*;
    use manifold_core::view::white_balance_matrix;

    #[test]
    fn default_state_fills_todays_members_and_no_flags() {
        let post = PostEffectsState::default();
        let u = post_uniforms_for(&PostFrame {
            post: &post,
            output_size: (256, 144),
            debug_view: DebugView::None,
            srgb_surface: true,
            physical: false,
            frame_index: 17,
            exposure_scale: 1.0,
            auto_exposure: false,
            physical_bloom: false,
        });
        assert_eq!(u.size_time_exp, [256.0, 144.0, 0.0, 1.0]);
        assert_eq!(u.effects, [0.18, 0.0, 0.0, 0.0]);
        assert_eq!(u.flags, [0.0, 1.0, 0.22, 0.0]);
        assert_eq!(u.tone, [0, 0, 17, 0]);
        assert_eq!(u.wb_row0, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(u.wb_row1, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(u.wb_row2, [0.0, 0.0, 1.0, 0.0]);

        let phys_exp = 0.5_f32 / 614.4_f32;
        let u_phys = post_uniforms_for(&PostFrame {
            post: &post,
            output_size: (256, 144),
            debug_view: DebugView::None,
            srgb_surface: true,
            physical: true,
            frame_index: 17,
            exposure_scale: phys_exp,
            auto_exposure: false,
            physical_bloom: false,
        });
        assert_eq!(u_phys.size_time_exp[3].to_bits(), phys_exp.to_bits());
        assert_eq!(u_phys.tone[1] & crate::POST_FLAG_DITHER, crate::POST_FLAG_DITHER);
    }

    #[test]
    fn dither_rule() {
        for mapper in ToneMapper::ALL {
            for physical in [false, true] {
                for debug in [DebugView::None, DebugView::Albedo] {
                    let expected = debug == DebugView::None && (mapper != ToneMapper::AcesFitted || physical);
                    assert_eq!(
                        post_dither_enabled(mapper, physical, debug),
                        expected,
                        "mapper={mapper:?} physical={physical} debug={debug:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn white_balance_flag_follows_the_matrix() {
        let post =
            PostEffectsState { tone_mapper: ToneMapper::Agx, white_balance_k: 3200.0, ..PostEffectsState::default() };
        let u = post_uniforms_for(&PostFrame {
            post: &post,
            output_size: (256, 144),
            debug_view: DebugView::None,
            srgb_surface: false,
            physical: false,
            frame_index: 3,
            exposure_scale: 1.0,
            auto_exposure: false,
            physical_bloom: false,
        });
        assert_ne!(u.tone[1] & crate::POST_FLAG_WHITE_BALANCE, 0);
        let m = white_balance_matrix(3200.0, 0.0);
        assert_eq!(u.wb_row0, [m[0][0], m[0][1], m[0][2], 0.0]);
        assert_eq!(u.wb_row1, [m[1][0], m[1][1], m[1][2], 0.0]);
        assert_eq!(u.wb_row2, [m[2][0], m[2][1], m[2][2], 0.0]);

        let u_dbg = post_uniforms_for(&PostFrame {
            post: &post,
            output_size: (256, 144),
            debug_view: DebugView::Normal,
            srgb_surface: false,
            physical: true,
            frame_index: 3,
            exposure_scale: 1.0,
            auto_exposure: false,
            physical_bloom: false,
        });
        assert_eq!(u_dbg.tone[0], 0);
        assert_eq!(u_dbg.tone[1], 0);
        assert_eq!(u_dbg.wb_row0, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn non_finite_and_negative_bloom_intensity_sanitizes_to_zero() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
            let post = PostEffectsState { bloom_intensity: bad, ..PostEffectsState::default() };
            for physical_bloom in [false, true] {
                let u = post_uniforms_for(&PostFrame {
                    post: &post,
                    output_size: (256, 144),
                    debug_view: DebugView::None,
                    srgb_surface: true,
                    physical: true,
                    frame_index: 0,
                    exposure_scale: 1.0,
                    auto_exposure: false,
                    physical_bloom,
                });
                assert_eq!(u.effects[0], 0.0, "bad={bad:?} physical_bloom={physical_bloom}");
            }
        }
    }

    #[test]
    fn post_uniforms_match_the_wgsl_struct() {
        let src = crate::post_shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("PostUniforms"))
            .expect("PostUniforms in post WGSL");
        assert_eq!(std::mem::size_of::<PostUniforms>(), 112);
        assert_eq!(layouter[handle].size as usize, std::mem::size_of::<PostUniforms>());
    }
}
