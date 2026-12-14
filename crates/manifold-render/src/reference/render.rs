//! Public render entry point, configuration, AOVs, statistics, and thread-count-independent
//! parallel execution for the CPU reference.

use super::camera::{PixelFilter, RefCamera, RefCrop};
use super::integrator::{pixel_rng, trace_pixel_aov, trace_sample};
use super::scene::{RefScene, luminance};
use super::trace::Prepared;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Centre ray reached `primary_range` (or a void edge).
pub const AOV_MISS: u32 = 1;

/// Centre ray hit a view-model instance (radiance is zero).
pub const AOV_VIEW_MODEL: u32 = 2;

/// First hit's cell material had no entry in `cell_materials` (fallback material used).
pub const AOV_UNSUPPORTED: u32 = 4;

/// At least one sample of this pixel produced a non-finite channel (dropped).
pub const AOV_NONFINITE: u32 = 8;

/// Centre ray escaped to the sky inside the sun disc.
pub const AOV_SUN: u32 = 16;

/// Area-light sampling strategy used by [`render_reference`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightSampling {
    /// Combine NEE and BSDF hits on visible area lights with the power heuristic (default).
    #[default]
    Mis,
    /// Sample area lights via NEE only (visible-light hits after the camera vertex contribute 0).
    NeeOnly,
    /// Skip NEE on visible area lights and rely on BSDF hits (points, spots, invisible shapes, and sun keep NEE).
    BsdfOnly,
}

/// How shadow rays treat solid refractive glass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolidGlassShadows {
    /// Straight-line attenuation through both interfaces plus Beer-Lambert absorption (default stand-in for caustics).
    #[default]
    Straight,
    /// Shadow rays stop on solid glass (opaque shadow).
    Opaque,
}

/// Configuration for [`render_reference`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefConfig {
    /// Samples per pixel (`>= 1`).
    pub spp: u32,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Worker threads (`0` = `std::thread::available_parallelism()`, capped at 4096).
    pub threads: usize,
    /// Maximum scattering bounces before reaching the first hit (`0` = direct light only).
    pub max_bounces: u32,
    /// Bounce index at which Russian roulette begins.
    pub rr_start: u32,
    /// Maximum ray distance (cells) for secondary and shadow rays.
    pub max_distance: f32,
    /// Maximum ray distance (cells) for primary camera rays.
    pub primary_range: f32,
    /// Maximum portal crossings for any ray.
    pub max_portal_steps: u32,
    /// Sub-pixel sampling pattern (`Box` or `Centre`).
    pub pixel_filter: PixelFilter,
    /// Radiance returned when a camera ray reaches `primary_range` without hitting anything.
    pub miss_radiance: [f32; 3],
    /// Optional diagnostic luminance clamp applied to contributions after the first vertex (`None` = unbiased).
    pub clamp: Option<f32>,
    /// Apply material occlusion maps to indirect lighting (default `true`; `false` ignores occlusion maps).
    pub material_occlusion: bool,
    /// Area-light sampling mode (`Mis`, `NeeOnly`, or `BsdfOnly`).
    pub light_sampling: LightSampling,
    /// Shadow-ray mode for solid glass (`Straight` or `Opaque`).
    pub solid_glass_shadows: SolidGlassShadows,
}

impl Default for RefConfig {
    fn default() -> Self {
        Self {
            spp: 64,
            seed: 1,
            threads: 0,
            max_bounces: 32,
            rr_start: 3,
            max_distance: 1024.0,
            primary_range: 1024.0,
            max_portal_steps: 4096,
            pixel_filter: PixelFilter::Box,
            miss_radiance: [0.0; 3],
            clamp: None,
            material_occlusion: true,
            light_sampling: LightSampling::Mis,
            solid_glass_shadows: SolidGlassShadows::Straight,
        }
    }
}

impl RefConfig {
    /// Validate configuration parameters before rendering.
    pub fn validate(&self) -> Result<(), String> {
        if self.spp == 0 {
            return Err("config.spp must be >= 1, got 0".to_string());
        }
        if self.threads > 4096 {
            return Err(format!("config.threads must be <= 4096, got {}", self.threads));
        }
        if !self.max_distance.is_finite() || self.max_distance <= 0.0 {
            return Err(format!("config.max_distance must be finite and > 0, got {}", self.max_distance));
        }
        if !self.primary_range.is_finite() || self.primary_range <= 0.0 {
            return Err(format!("config.primary_range must be finite and > 0, got {}", self.primary_range));
        }
        for (c, &v) in self.miss_radiance.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("config.miss_radiance[{c}] must be finite and >= 0, got {v}"));
            }
        }
        if let Some(lim) = self.clamp
            && (!lim.is_finite() || lim <= 0.0)
        {
            return Err(format!("config.clamp must be finite and > 0, got {lim}"));
        }
        Ok(())
    }
}

/// Deterministic centre-ray hit record for one pixel, in GPU G-buffer terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefAov {
    /// Unfolded hit distance (`primary_range` on a miss).
    pub t: f32,
    /// Surface id matching `SURF_*` in `march.wgsl` (`11` = mesh, `12` = sky).
    pub surf: u32,
    /// Hit cell id.
    pub cell: u32,
    /// Normal in the hit chart (geometric normal on cell surfaces, facing shading normal on meshes).
    pub normal: [f32; 3],
    /// For mesh hits: `(instance index into RefMeshes::instances, absolute triangle index)`.
    pub mesh: Option<(u32, u32)>,
    /// Number of portal crossings before the hit.
    pub portal_steps: u32,
    /// Bitmask of `AOV_*` flags.
    pub flags: u32,
}

/// Counters collected over one [`render_reference`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RefStats {
    /// Total camera paths traced (`crop.w * crop.h * spp`).
    pub paths: u64,
    /// Total ray segments traced (primary, secondary, shadow, view-model).
    pub rays: u64,
    /// Shadow rays traced for NEE.
    pub shadow_rays: u64,
    /// Samples dropped because at least one RGB channel was NaN or infinite.
    pub nonfinite_samples: u64,
    /// Non-camera rays that reached `max_distance`, `max_portal_steps`, or an invalid offset.
    pub out_of_range: u64,
    /// Path vertices shaded with the fallback material or an unsupported feature.
    pub unsupported_hits: u64,
    /// Mesh hits whose material id exceeded `RefScene::mesh_materials.len()` and fell back.
    pub material_fallbacks: u64,
    /// Texture lookups whose `tex_layer` handle named a missing or invalid layer.
    pub missing_layers: u64,
    /// Total portal-unfolded light images built across all cells.
    pub light_images: u64,
    /// Lights whose portal unfold reached [`crate::reference::REF_LIGHT_UNFOLD_MAX_CELLS`].
    pub light_images_dropped: u64,
    /// Camera and secondary rays that directly hit a visible area light shape.
    pub light_hits: u64,
    /// Transmissive glass scattering events evaluated along paths.
    pub glass_events: u64,
    /// Paths terminated after exceeding [`crate::reference::REF_MAX_GLASS_CROSSINGS`].
    pub glass_cut: u64,
    /// NEE attempts skipped because the shading point lay inside a sphere light.
    pub inside_light: u64,
    /// Wall-clock duration of [`render_reference`] in milliseconds (excluded from determinism checks).
    pub millis: f64,
}

impl RefStats {
    fn add_worker(&mut self, other: &RefStats) {
        self.paths += other.paths;
        self.rays += other.rays;
        self.shadow_rays += other.shadow_rays;
        self.nonfinite_samples += other.nonfinite_samples;
        self.out_of_range += other.out_of_range;
        self.unsupported_hits += other.unsupported_hits;
        self.material_fallbacks += other.material_fallbacks;
        self.missing_layers += other.missing_layers;
        self.light_hits += other.light_hits;
        self.glass_events += other.glass_events;
        self.glass_cut += other.glass_cut;
        self.inside_light += other.inside_light;
    }
}

/// Rendered rectangular crop in linear radiance (cd/m^2), row-major `crop.w x crop.h`.
#[derive(Clone, Debug)]
pub struct RefImage {
    /// Crop rectangle within `image_size`.
    pub crop: RefCrop,
    /// Full image dimensions `(width, height)` in pixels.
    pub image_size: (u32, u32),
    /// Samples per pixel rendered.
    pub spp: u32,
    /// Mean linear RGB radiance (cd/m^2) per pixel.
    pub radiance: Vec<[f32; 3]>,
    /// Estimated variance of the mean of pixel luminance (`s^2 / n`, `0` when `n <= 1`).
    pub variance: Vec<f32>,
    /// Deterministic centre-ray AOV per pixel.
    pub aov: Vec<RefAov>,
    /// Aggregated ray and path counters.
    pub stats: RefStats,
    /// True when `RefConfig::clamp` was enabled (biased diagnostic render).
    pub clamped: bool,
}

struct RowResult {
    row: u32,
    radiance: Vec<[f32; 3]>,
    variance: Vec<f32>,
    aov: Vec<RefAov>,
    stats: RefStats,
}

fn render_row(p: &Prepared<'_>, cam: &RefCamera, crop: RefCrop, cfg: &RefConfig, row: u32) -> RowResult {
    let w = crop.w as usize;
    let mut radiance = Vec::with_capacity(w);
    let mut variance = Vec::with_capacity(w);
    let mut aov = Vec::with_capacity(w);
    let mut stats = RefStats::default();
    let py = crop.y + row;

    for col in 0..crop.w {
        let px = crop.x + col;
        let mut px_aov = trace_pixel_aov(p, cam, px, py, cfg);
        let mut rng = pixel_rng(cfg.seed, px, py);

        let mut sum = [0.0f64; 3];
        let mut mean_l = 0.0f64;
        let mut m2 = 0.0f64;
        let mut nonfinite = false;

        for s in 0..cfg.spp {
            let mut sample = trace_sample(p, cam, px, py, cfg, &mut rng, &mut stats);
            if !sample[0].is_finite() || !sample[1].is_finite() || !sample[2].is_finite() {
                stats.nonfinite_samples += 1;
                nonfinite = true;
                sample = [0.0; 3];
            }
            sum[0] += f64::from(sample[0]);
            sum[1] += f64::from(sample[1]);
            sum[2] += f64::from(sample[2]);

            let l = f64::from(luminance(sample));
            let n = f64::from(s + 1);
            let delta = l - mean_l;
            mean_l += delta / n;
            m2 += delta * (l - mean_l);
        }

        if nonfinite {
            px_aov.flags |= AOV_NONFINITE;
        }
        let inv_spp = 1.0 / f64::from(cfg.spp);
        radiance.push([(sum[0] * inv_spp) as f32, (sum[1] * inv_spp) as f32, (sum[2] * inv_spp) as f32]);
        let var_mean = if cfg.spp > 1 {
            let nf = f64::from(cfg.spp);
            (m2 / (nf * (nf - 1.0))) as f32
        } else {
            0.0
        };
        variance.push(var_mean);
        aov.push(px_aov);
    }

    RowResult { row, radiance, variance, aov, stats }
}

/// Render `crop` of the traced image of `camera` in `scene` on the CPU.
///
/// Validates all inputs first and returns `Err` naming the offending field without panicking.
/// Results (`radiance`, `variance`, `aov`, and all counters except `stats.millis`) are identical
/// byte-for-byte for any `cfg.threads`.
pub fn render_reference(
    scene: &RefScene<'_>,
    camera: &RefCamera,
    crop: RefCrop,
    cfg: &RefConfig,
) -> Result<RefImage, String> {
    let t0 = Instant::now();
    scene.validate()?;
    cfg.validate()?;
    camera.validate(scene.world.len())?;
    crop.check(camera.width, camera.height)?;

    let prepared = Prepared::build(scene);
    let requested_threads =
        if cfg.threads == 0 { std::thread::available_parallelism().map_or(1, usize::from) } else { cfg.threads };
    let n_threads = requested_threads.clamp(1, crop.h as usize);

    let next_row = AtomicU32::new(0);
    let worker_rows: Vec<Vec<RowResult>> = if n_threads == 1 {
        let mut out = Vec::with_capacity(crop.h as usize);
        for r in 0..crop.h {
            out.push(render_row(&prepared, camera, crop, cfg, r));
        }
        vec![out]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..n_threads)
                .map(|_| {
                    let prepared_ref = &prepared;
                    let next_ref = &next_row;
                    scope.spawn(move || {
                        let mut rows = Vec::new();
                        loop {
                            let r = next_ref.fetch_add(1, Ordering::Relaxed);
                            if r >= crop.h {
                                break;
                            }
                            rows.push(render_row(prepared_ref, camera, crop, cfg, r));
                        }
                        rows
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("reference worker panicked")).collect()
        })
    };

    let mut by_row: Vec<Option<RowResult>> = (0..crop.h).map(|_| None).collect();
    for batch in worker_rows {
        for rr in batch {
            let idx = rr.row as usize;
            by_row[idx] = Some(rr);
        }
    }

    let total_px = (crop.w as usize) * (crop.h as usize);
    let mut radiance = Vec::with_capacity(total_px);
    let mut variance = Vec::with_capacity(total_px);
    let mut aov = Vec::with_capacity(total_px);
    let mut stats = RefStats {
        light_images: prepared.light_images_built,
        light_images_dropped: prepared.light_images_dropped,
        ..RefStats::default()
    };

    for slot in by_row {
        let rr = slot.expect("every crop row must be rendered");
        radiance.extend(rr.radiance);
        variance.extend(rr.variance);
        aov.extend(rr.aov);
        stats.add_worker(&rr.stats);
    }

    stats.millis = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(RefImage {
        crop,
        image_size: (camera.width, camera.height),
        spp: cfg.spp,
        radiance,
        variance,
        aov,
        stats,
        clamped: cfg.clamp.is_some(),
    })
}
