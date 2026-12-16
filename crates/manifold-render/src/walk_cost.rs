//! Walk-cost counters: the G-buffer and light loops count their iterations in the walk-cost
//! variants of their pipelines (`DebugView::WalkCost`); this module reads them back.

use crate::readback::{f16_to_f32, read_texture};
use crate::shading::{
    ShadingModel, gbuffer_pipeline, gbuffer_shader_source_with, light_pipeline, light_shader_source_with,
};

/// Jobs of the light loop (0-9).
pub const WALK_COST_JOBS: usize = 10;
/// The stylised G-buffer loop's iteration bound (`fs_gbuffer`'s `select(384, GBUFFER_PHYS_LOOP_BOUND, PHYSICAL)`).
pub const GBUFFER_LOOP_BOUND: u32 = 384;
/// The physical G-buffer loop's iteration bound (`GBUFFER_PHYS_LOOP_BOUND`).
pub const PHYSICAL_GBUFFER_LOOP_BOUND: u32 = 1024;
/// The stylised light loop's iteration bound (`fs_light`'s `420`).
pub const STYLISED_LIGHT_LOOP_BOUND: u32 = 420;
/// The physical light loop's iteration bound (`PHYS_LOOP_BOUND`).
pub const PHYSICAL_LIGHT_LOOP_BOUND: u32 = 1032;

/// One pixel's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkCostPixel {
    /// G-buffer loop iterations (every iteration that passed the `cell >= cell_count` exit).
    pub gbuffer_iterations: u32,
    /// Of those, iterations in the instance-scan and BVH states.
    pub gbuffer_mesh_iterations: u32,
    /// Every iteration the light loop started (job starts that found nothing to do, iterations a
    /// cap ended, and the last iteration that found no job left, included). 0 when the light pass
    /// returned before its loop (miss and sky pixels; stylised quality Off and view models);
    /// physical quality Off and view-model pixels start the loop and stop at its first iteration
    /// (1).
    pub light_iterations: u32,
    /// Iterations whose running job was `j` (the walk of job `j`'s ray, its start included).
    pub job_iterations: [u32; WALK_COST_JOBS],
    /// Bit `j`: job `j`'s ray was still walking when it had to stop: its cap (physical) or the
    /// loop's bound (both models).
    pub cut_short: u16,
    /// The light loop used all its iterations (stylised: the jobs after the running one never
    /// ran).
    pub light_exhausted: bool,
}

impl WalkCostPixel {
    pub fn job_cut_short(&self, job: usize) -> bool {
        job < WALK_COST_JOBS && (self.cut_short & (1u16 << job)) != 0
    }

    /// `gbuffer_iterations >= GBUFFER_LOOP_BOUND`: the primary ray reached its stylised bound.
    pub fn gbuffer_exhausted(&self) -> bool {
        self.gbuffer_iterations >= GBUFFER_LOOP_BOUND
    }

    /// True when `gbuffer_iterations` reached `shading`'s primary loop bound
    /// (`GBUFFER_LOOP_BOUND` stylised, `PHYSICAL_GBUFFER_LOOP_BOUND` physical).
    pub fn gbuffer_exhausted_for(&self, shading: ShadingModel) -> bool {
        let bound = match shading {
            ShadingModel::Stylised => GBUFFER_LOOP_BOUND,
            ShadingModel::Physical => PHYSICAL_GBUFFER_LOOP_BOUND,
        };
        self.gbuffer_iterations >= bound
    }
}

/// The counters of the last frame, traced size, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct WalkCostPixels {
    pub width: u32,
    pub height: u32,
    pub shading: ShadingModel,
    pub pixels: Vec<WalkCostPixel>,
}

impl WalkCostPixels {
    pub fn at(&self, x: u32, y: u32) -> &WalkCostPixel {
        &self.pixels[(y * self.width + x) as usize]
    }

    /// `report_in(0, 0, width, height)`.
    pub fn report(&self) -> WalkCostReport {
        self.report_in(0, 0, self.width, self.height)
    }

    /// Means over the rectangle clipped to the frame (an empty rectangle gives `pixels == 0` and
    /// zeros; never NaN).
    pub fn report_in(&self, x: u32, y: u32, w: u32, h: u32) -> WalkCostReport {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = x.saturating_add(w).min(self.width);
        let y1 = y.saturating_add(h).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return WalkCostReport { shading: self.shading, ..WalkCostReport::default() };
        }

        let mut pixels = 0u64;
        let mut sum_gbuf = 0u64;
        let mut sum_gbuf_mesh = 0u64;
        let mut count_gbuf_exhausted = 0u64;
        let mut sum_light = 0u64;
        let mut sum_jobs = [0u64; WALK_COST_JOBS];
        let mut count_jobs_cut = [0u64; WALK_COST_JOBS];
        let mut count_any_cut = 0u64;
        let mut count_light_exhausted = 0u64;
        let mut max_gbuf = 0u32;
        let mut max_light = 0u32;

        for py in y0..y1 {
            let row = (py * self.width) as usize;
            for px in x0..x1 {
                let p = &self.pixels[row + px as usize];
                pixels += 1;
                sum_gbuf += u64::from(p.gbuffer_iterations);
                sum_gbuf_mesh += u64::from(p.gbuffer_mesh_iterations);
                if p.gbuffer_exhausted_for(self.shading) {
                    count_gbuf_exhausted += 1;
                }
                sum_light += u64::from(p.light_iterations);
                for j in 0..WALK_COST_JOBS {
                    sum_jobs[j] += u64::from(p.job_iterations[j]);
                    if p.job_cut_short(j) {
                        count_jobs_cut[j] += 1;
                    }
                }
                if p.cut_short != 0 || p.light_exhausted {
                    count_any_cut += 1;
                }
                if p.light_exhausted {
                    count_light_exhausted += 1;
                }
                max_gbuf = max_gbuf.max(p.gbuffer_iterations);
                max_light = max_light.max(p.light_iterations);
            }
        }

        let denom = pixels as f64;
        let mut job_iterations = [0.0f64; WALK_COST_JOBS];
        let mut jobs_cut_short = [0.0f64; WALK_COST_JOBS];
        for j in 0..WALK_COST_JOBS {
            job_iterations[j] = sum_jobs[j] as f64 / denom;
            jobs_cut_short[j] = count_jobs_cut[j] as f64 / denom;
        }
        WalkCostReport {
            pixels,
            shading: self.shading,
            gbuffer_iterations: sum_gbuf as f64 / denom,
            gbuffer_mesh_iterations: sum_gbuf_mesh as f64 / denom,
            gbuffer_exhausted: count_gbuf_exhausted as f64 / denom,
            light_iterations: sum_light as f64 / denom,
            job_iterations,
            jobs_cut_short,
            any_cut_short: count_any_cut as f64 / denom,
            light_exhausted: count_light_exhausted as f64 / denom,
            max_gbuffer_iterations: max_gbuf,
            max_light_iterations: max_light,
        }
    }
}

/// Means per pixel across a frame or region. All numeric fields are zero when `pixels == 0`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WalkCostReport {
    /// Pixels averaged over. 0: nothing to report (no frame, or the last frame was not a WalkCost
    /// frame).
    pub pixels: u64,
    pub shading: ShadingModel,
    pub gbuffer_iterations: f64,
    pub gbuffer_mesh_iterations: f64,
    /// Fraction (0..1) of pixels whose primary ray ran out of iterations.
    pub gbuffer_exhausted: f64,
    pub light_iterations: f64,
    pub job_iterations: [f64; WALK_COST_JOBS],
    /// Fraction (0..1) of pixels with bit `j` of `cut_short`.
    pub jobs_cut_short: [f64; WALK_COST_JOBS],
    /// Fraction of pixels with any bit of `cut_short` or `light_exhausted`.
    pub any_cut_short: f64,
    /// Fraction of pixels whose light loop ran out.
    pub light_exhausted: f64,
    pub max_gbuffer_iterations: u32,
    pub max_light_iterations: u32,
}

impl WalkCostReport {
    /// Pixel-weighted mean of several frames' reports (maxima: the largest); `shading` of the
    /// first.
    pub fn mean_of(reports: &[WalkCostReport]) -> WalkCostReport {
        let shading = reports.first().map(|r| r.shading).unwrap_or_default();
        let total_pixels: u64 = reports.iter().map(|r| r.pixels).sum();
        if total_pixels == 0 {
            return WalkCostReport { shading, ..WalkCostReport::default() };
        }
        let mut gbuf = 0.0;
        let mut gbuf_mesh = 0.0;
        let mut gbuf_exh = 0.0;
        let mut light = 0.0;
        let mut jobs = [0.0f64; WALK_COST_JOBS];
        let mut jobs_cut = [0.0f64; WALK_COST_JOBS];
        let mut any_cut = 0.0;
        let mut light_exh = 0.0;
        let mut max_gbuf = 0u32;
        let mut max_light = 0u32;

        for r in reports {
            if r.pixels == 0 {
                continue;
            }
            let w = r.pixels as f64;
            gbuf += r.gbuffer_iterations * w;
            gbuf_mesh += r.gbuffer_mesh_iterations * w;
            gbuf_exh += r.gbuffer_exhausted * w;
            light += r.light_iterations * w;
            for j in 0..WALK_COST_JOBS {
                jobs[j] += r.job_iterations[j] * w;
                jobs_cut[j] += r.jobs_cut_short[j] * w;
            }
            any_cut += r.any_cut_short * w;
            light_exh += r.light_exhausted * w;
            max_gbuf = max_gbuf.max(r.max_gbuffer_iterations);
            max_light = max_light.max(r.max_light_iterations);
        }

        let denom = total_pixels as f64;
        for j in 0..WALK_COST_JOBS {
            jobs[j] /= denom;
            jobs_cut[j] /= denom;
        }
        WalkCostReport {
            pixels: total_pixels,
            shading,
            gbuffer_iterations: gbuf / denom,
            gbuffer_mesh_iterations: gbuf_mesh / denom,
            gbuffer_exhausted: gbuf_exh / denom,
            light_iterations: light / denom,
            job_iterations: jobs,
            jobs_cut_short: jobs_cut,
            any_cut_short: any_cut / denom,
            light_exhausted: light_exh / denom,
            max_gbuffer_iterations: max_gbuf,
            max_light_iterations: max_light,
        }
    }
}

/// Human-readable name for light-loop job `job` in shading model `m`, or `None` when unused.
pub fn walk_cost_job_name(m: ShadingModel, job: usize) -> Option<&'static str> {
    match (m, job) {
        (ShadingModel::Stylised, 0) => Some("light 0"),
        (ShadingModel::Stylised, 1) => Some("light 1"),
        (ShadingModel::Stylised, 2) => Some("light 2"),
        (ShadingModel::Stylised, 3) => Some("light 3"),
        (ShadingModel::Stylised, 4) => Some("sun"),
        (ShadingModel::Stylised, 5) => Some("reflection"),
        (ShadingModel::Stylised, 6) => Some("gi"),
        (ShadingModel::Physical, 0) => Some("light pick 0"),
        (ShadingModel::Physical, 1) => Some("light pick 1"),
        (ShadingModel::Physical, 4) => Some("sun"),
        (ShadingModel::Physical, 5) => Some("reflection"),
        (ShadingModel::Physical, 6) => Some("gi"),
        (ShadingModel::Physical, 7) => Some("sun from slot A"),
        (ShadingModel::Physical, 8) => Some("transmission"),
        (ShadingModel::Physical, 9) => Some("sun from slot B"),
        _ => None,
    }
}

fn decode_half_u32(bytes: [u8; 2]) -> u32 {
    let v = f16_to_f32(u16::from_le_bytes(bytes));
    if v.is_finite() && v > 0.0 { v.round() as u32 } else { 0 }
}

/// Decode one pixel from the raw little-endian texels of the G-buffer and light targets.
/// `aux` is `None` in stylised mode.
#[doc(hidden)]
pub fn decode_walk_cost_pixel(
    norm_mot: [u8; 8],
    diff: [u8; 8],
    spec: [u8; 8],
    albedo: [u8; 4],
    aux: Option<[u8; 8]>,
) -> WalkCostPixel {
    let gbuffer_iterations = decode_half_u32([norm_mot[4], norm_mot[5]]);
    let gbuffer_mesh_iterations = decode_half_u32([norm_mot[6], norm_mot[7]]);
    let mut job_iterations = [0u32; WALK_COST_JOBS];
    job_iterations[0] = decode_half_u32([diff[0], diff[1]]);
    job_iterations[1] = decode_half_u32([diff[2], diff[3]]);
    job_iterations[2] = decode_half_u32([diff[4], diff[5]]);
    job_iterations[3] = decode_half_u32([diff[6], diff[7]]);
    job_iterations[4] = decode_half_u32([spec[0], spec[1]]);
    job_iterations[5] = decode_half_u32([spec[2], spec[3]]);
    job_iterations[6] = decode_half_u32([spec[4], spec[5]]);
    job_iterations[7] = decode_half_u32([spec[6], spec[7]]);
    if let Some(a) = aux {
        job_iterations[8] = decode_half_u32([a[0], a[1]]);
        job_iterations[9] = decode_half_u32([a[2], a[3]]);
    }
    let cut_short = u16::from(albedo[0]) | (u16::from(albedo[1] & 3) << 8);
    let light_exhausted = (albedo[1] & 4) != 0;
    let light_iterations = u32::from(albedo[2]) | (u32::from(albedo[3]) << 8);
    WalkCostPixel {
        gbuffer_iterations,
        gbuffer_mesh_iterations,
        light_iterations,
        job_iterations,
        cut_short,
        light_exhausted,
    }
}

impl crate::Renderer {
    /// The counters of the last frame if it was rendered with `DebugView::WalkCost`, else `None`
    /// (also before the first frame). Blocks until the GPU is done (like `read_gbuffer`).
    pub fn read_walk_cost_pixels(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<WalkCostPixels> {
        let (shading, (w, h)) = self.walk_cost.last_frame?;
        let targets = self.targets.as_ref()?;
        if targets.render_size != (w, h) {
            return None;
        }
        let nm = read_texture(device, queue, &targets.g_norm_mot, w, h, 8);
        let diff = read_texture(device, queue, &targets.diff_irrad, w, h, 8);
        let spec = read_texture(device, queue, &targets.spec_em, w, h, 8);
        let alb = read_texture(device, queue, &targets.albedo_rough, w, h, 4);
        let aux = if shading == ShadingModel::Physical {
            Some(read_texture(device, queue, &targets.physical.as_ref()?.aux, w, h, 8))
        } else {
            None
        };
        let n = (w * h) as usize;
        let mut pixels = Vec::with_capacity(n);
        for i in 0..n {
            let o8 = i * 8;
            let o4 = i * 4;
            let nm_px: [u8; 8] = nm[o8..o8 + 8].try_into().unwrap();
            let diff_px: [u8; 8] = diff[o8..o8 + 8].try_into().unwrap();
            let spec_px: [u8; 8] = spec[o8..o8 + 8].try_into().unwrap();
            let alb_px: [u8; 4] = alb[o4..o4 + 4].try_into().unwrap();
            let aux_px = aux.as_ref().map(|b| b[o8..o8 + 8].try_into().unwrap());
            pixels.push(decode_walk_cost_pixel(nm_px, diff_px, spec_px, alb_px, aux_px));
        }
        Some(WalkCostPixels { width: w, height: h, shading, pixels })
    }

    /// `read_walk_cost_pixels(..).report()`, or `WalkCostReport::default()` (`pixels == 0`) when
    /// the last frame was not a WalkCost frame.
    pub fn read_walk_cost(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> WalkCostReport {
        self.read_walk_cost_pixels(device, queue).map_or_else(WalkCostReport::default, |p| p.report())
    }
}

/// Walk-cost pipelines of one shading model, created on the first WalkCost frame in that model.
pub(crate) struct WalkCostPipelines {
    pub gbuffer: wgpu::RenderPipeline,
    pub light: wgpu::RenderPipeline,
}

pub(crate) struct WalkCostState {
    stylised: Option<WalkCostPipelines>,
    physical: Option<WalkCostPipelines>,
    /// Effective shading model and traced size of the last frame when it was a WalkCost frame.
    pub(crate) last_frame: Option<(ShadingModel, (u32, u32))>,
}

impl WalkCostState {
    pub(crate) fn new() -> Self {
        Self { stylised: None, physical: None, last_frame: None }
    }

    /// Create `m`'s pipelines if they do not exist (the same layouts and colour targets as that
    /// model's normal G-buffer and light pipelines, with the walk-cost shader modules).
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        m: ShadingModel,
        gbuffer_layout: &wgpu::BindGroupLayout,
        light_layout: &wgpu::BindGroupLayout,
        light_targets: &[Option<wgpu::ColorTargetState>],
    ) {
        let slot = match m {
            ShadingModel::Stylised => &mut self.stylised,
            ShadingModel::Physical => &mut self.physical,
        };
        if slot.is_some() {
            return;
        }
        let gbuf_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-gbuffer-walk-cost-sm"),
            source: wgpu::ShaderSource::Wgsl(gbuffer_shader_source_with(m, true).into()),
        });
        let light_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-light-walk-cost-sm"),
            source: wgpu::ShaderSource::Wgsl(light_shader_source_with(m, true).into()),
        });
        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-gbuf-walk-cost-pl"),
            bind_group_layouts: &[Some(gbuffer_layout)],
            immediate_size: 0,
        });
        let light_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-light-walk-cost-pl"),
            bind_group_layouts: &[Some(light_layout)],
            immediate_size: 0,
        });
        let gbuffer = gbuffer_pipeline(device, &gbuf_pl, &gbuf_sm, "manifold-gbuf-walk-cost-pipe");
        let light = light_pipeline(device, &light_pl, &light_sm, light_targets, "manifold-light-walk-cost-pipe");
        *slot = Some(WalkCostPipelines { gbuffer, light });
    }

    pub(crate) fn pipelines(&self, m: ShadingModel) -> Option<&WalkCostPipelines> {
        match m {
            ShadingModel::Stylised => self.stylised.as_ref(),
            ShadingModel::Physical => self.physical.as_ref(),
        }
    }
}
