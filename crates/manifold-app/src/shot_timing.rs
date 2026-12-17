//! Where a scripted shot's frame time goes ([`ShotFrameTimings`]) and what frame time a headless
//! run reports to the game ([`HeadlessFrameTiming`]).

use crate::dynres::{DynamicResolution, DynamicResolutionController, dynamic_resolution_step};
use crate::{AppOptions, HEADLESS_DT, ScriptedShotStats};
use manifold_assets::{FrameBuildStats, FrameBuildTimings};
use manifold_core::view::GameStatus;
use manifold_gameplay::FrameStats;
use manifold_render::{PassSummary, PassTimings, Renderer, summarize_pass_timings};
use std::time::Instant;

/// The frame time a headless shot reports to the game in [`FrameStats`]
/// ([`AppOptions::headless_frame_timing`], `--headless-timing fixed|measured|<ms>`). The
/// simulation always steps at [`HEADLESS_DT`]; this only changes `FrameStats::frame_secs` and
/// `FrameStats::fps`, and whether [`AppOptions::target_fps`] acts. Dynamic resolution decides
/// once per [`AppOptions::dynamic_resolution`] interval of simulated time (`interval_secs`,
/// default 1.5 s or 90 frames), so it shows only in shots longer than that, not in the default
/// four frames of `--headless-shot`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum HeadlessFrameTiming {
    /// [`HEADLESS_DT`] and 60 fps on every frame, and `target_fps` is not used: the same
    /// machine gives the same image every run. The default.
    #[default]
    Fixed,
    /// The wall time of the frame before (the script, the tick, the uploads, the render and the
    /// wait for the GPU; [`HEADLESS_DT`] on the first frame, at most 0.1 s), with the frame rate
    /// smoothed as in a window. `target_fps` acts on it. Not reproducible: it depends on the
    /// machine and on what else is using the GPU.
    Measured,
    /// A constant frame time in seconds (`--headless-timing 50` is 0.05 s, 20 fps), as if every
    /// frame took that long. `target_fps` acts on it, so dynamic resolution and a game's own
    /// `adjust_render_config` logic can be tested without a slow GPU, reproducibly.
    Simulated(f32),
}

impl HeadlessFrameTiming {
    /// Parses a `--headless-timing` value: `fixed`, `measured`, or a frame time in milliseconds
    /// above 0 (`50`, `33.3`).
    pub fn from_name(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fixed" => Some(Self::Fixed),
            "measured" => Some(Self::Measured),
            other => match other.parse::<f32>() {
                Ok(ms) if ms.is_finite() && ms > 0.0 => Some(Self::Simulated(ms / 1000.0)),
                _ => None,
            },
        }
    }
}

/// Where one frame of a scripted shot spent its time ([`ScriptedShotStats::frame_timings`]). The
/// `*_secs` fields are wall time on the CPU, one after the other, and add up to at most the
/// frame's [`ScriptedShotStats::frame_secs`]; [`Self::gpu_passes`] is time on the GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShotFrameTimings {
    /// The shot's script and the game tick (`before_step`, the session step, `on_tick`).
    pub script_tick_secs: f32,
    /// `adjust_render_config`, shader set-up, and uploading changed cells, textures and decals
    /// (a level switch uploads the whole session here).
    pub upload_secs: f32,
    /// `build_visual_entities` (which builds the mesh frame, see [`Self::frame_build`]) and
    /// `build_dynamic_lights`, for every view.
    pub visual_build_secs: f32,
    /// Drawing the HUD overlay on the CPU (the last frame only).
    pub hud_secs: f32,
    /// `Renderer::render_frame` on the CPU: buffer uploads and encoding the passes.
    pub encode_secs: f32,
    /// Submitting the frame and waiting until the GPU has finished it. Close to the GPU's frame
    /// time when nothing else uses the GPU; [`Self::gpu_passes`] splits it by pass.
    pub gpu_wait_secs: f32,
    /// Reading the image back from the GPU (the last frame only).
    pub readback_secs: f32,
    /// Size the frame was traced at (player 0's view), before upscaling.
    pub render_size: (u32, u32),
    /// Counted work of the frame's mesh-frame build (player 0's view in split-screen).
    pub frame_build: FrameBuildStats,
    /// Wall time of the frame's mesh-frame builds, by phase (summed over the views in
    /// split-screen). Part of [`Self::visual_build_secs`].
    pub frame_build_timings: FrameBuildTimings,
    /// GPU time per render pass, one entry per view that was drawn. Empty when the device has no
    /// `TIMESTAMP_QUERY` (see [`ScriptedShotStats::gpu_timing_supported`]).
    pub gpu_passes: Vec<PassTimings>,
}

impl ShotFrameTimings {
    /// The sum of the CPU-side parts, in seconds.
    pub fn accounted_secs(&self) -> f32 {
        self.script_tick_secs
            + self.upload_secs
            + self.visual_build_secs
            + self.hud_secs
            + self.encode_secs
            + self.gpu_wait_secs
            + self.readback_secs
    }

    /// GPU milliseconds of all views' traced-size passes (`PassTimings::traced_ms`).
    pub fn gpu_traced_ms(&self) -> f64 {
        self.gpu_passes.iter().map(|p| p.traced_ms).sum()
    }

    /// GPU milliseconds of all views' output-size passes (`PassTimings::output_ms`).
    pub fn gpu_output_ms(&self) -> f64 {
        self.gpu_passes.iter().map(|p| p.output_ms).sum()
    }

    /// Adds one mesh-frame build's phase times to [`Self::frame_build_timings`].
    pub(crate) fn add_frame_build(&mut self, t: FrameBuildTimings) {
        let sum = &mut self.frame_build_timings;
        sum.total_ns = sum.total_ns.saturating_add(t.total_ns);
        sum.pool_ns = sum.pool_ns.saturating_add(t.pool_ns);
        sum.pose_ns = sum.pose_ns.saturating_add(t.pose_ns);
        sum.instances_ns = sum.instances_ns.saturating_add(t.instances_ns);
    }
}

fn median_ms(mut secs: Vec<f32>) -> f32 {
    if secs.is_empty() {
        return 0.0;
    }
    secs.sort_by(f32::total_cmp);
    let n = secs.len();
    let mid = if n % 2 == 1 { secs[n / 2] } else { 0.5 * (secs[n / 2 - 1] + secs[n / 2]) };
    mid * 1000.0
}

impl ScriptedShotStats {
    /// Median and 90th percentile GPU time of every render pass over the shot: one sample per
    /// frame and view ([`ShotFrameTimings::gpu_passes`]). `frames` is 0 when nothing was measured.
    pub fn gpu_pass_summary(&self) -> PassSummary {
        let samples: Vec<PassTimings> = self.frame_timings.iter().flat_map(|f| f.gpu_passes.iter().cloned()).collect();
        summarize_pass_timings(&samples)
    }

    /// Two lines for a log: the median GPU milliseconds of each render pass, and the median CPU
    /// milliseconds of each part of a frame ([`ShotFrameTimings`]). `--headless-shot` prints it.
    pub fn timing_report(&self) -> String {
        let gpu = self.gpu_pass_summary();
        let gpu_line = if gpu.frames == 0 {
            let why = if self.gpu_timing_supported { "no pass was timed" } else { "no TIMESTAMP_QUERY on this device" };
            format!("GPU passes: not measured ({why})")
        } else {
            let passes: Vec<String> =
                gpu.passes.iter().map(|(id, ms)| format!("{} {:.2}", id.name(), ms.median)).collect();
            format!(
                "GPU passes (median ms per view, {} samples): {} | traced {:.2} (p90 {:.2}), output {:.2}",
                gpu.frames,
                passes.join(", "),
                gpu.traced.median,
                gpu.traced.p90,
                gpu.output.median
            )
        };
        let col = |f: fn(&ShotFrameTimings) -> f32| median_ms(self.frame_timings.iter().map(f).collect());
        let cpu_line = format!(
            "CPU (median ms): script+tick {:.2}, uploads {:.2}, visual build {:.2} (mesh frame {:.2}), encode {:.2}, GPU wait {:.2}",
            col(|t| t.script_tick_secs),
            col(|t| t.upload_secs),
            col(|t| t.visual_build_secs),
            col(|t| (t.frame_build_timings.total_ns as f64 / 1.0e9) as f32),
            col(|t| t.encode_secs),
            col(|t| t.gpu_wait_secs),
        );
        format!("{gpu_line}\n{cpu_line}")
    }
}

/// Splits a frame's wall time into consecutive parts: each [`Self::lap`] is the time since the
/// one before.
pub(crate) struct Lap(Instant);

impl Lap {
    pub(crate) fn start_at(at: Instant) -> Self {
        Self(at)
    }

    pub(crate) fn lap(&mut self) -> f32 {
        let now = Instant::now();
        let secs = now.saturating_duration_since(self.0).as_secs_f32();
        self.0 = now;
        secs
    }
}

/// The frame time a headless shot reports to the game, and dynamic resolution on it
/// ([`HeadlessFrameTiming`]).
pub(crate) struct HeadlessClock {
    mode: HeadlessFrameTiming,
    target_fps: Option<f32>,
    tuning: DynamicResolution,
    configured_cap: u32,
    frame_secs: f32,
    fps: f32,
    dynres: DynamicResolutionController,
}

impl HeadlessClock {
    pub(crate) fn new(opts: &AppOptions) -> Self {
        let frame_secs = match opts.headless_frame_timing {
            HeadlessFrameTiming::Simulated(secs) if secs.is_finite() && secs > 0.0 => secs,
            _ => HEADLESS_DT,
        };
        Self {
            mode: opts.headless_frame_timing,
            target_fps: opts.target_fps,
            tuning: opts.dynamic_resolution,
            configured_cap: opts.render_config.max_render_height,
            frame_secs,
            fps: 1.0 / frame_secs,
            dynres: DynamicResolutionController::new(),
        }
    }

    /// The [`FrameStats`] of the frame about to be drawn. Unless the mode is
    /// [`HeadlessFrameTiming::Fixed`], dynamic resolution runs first, as in a window (the same
    /// controller and [`AppOptions::dynamic_resolution`] tunables) but on simulated time
    /// ([`HEADLESS_DT`] a frame) and without a monitor's refresh rate: when a decision is due it
    /// writes `max_render_height` of `renderer` (player 0's view), before the game's
    /// `adjust_render_config` sees the settings.
    pub(crate) fn begin_frame(
        &mut self,
        output_size: (u32, u32),
        renderer: &mut Renderer,
        status: GameStatus,
    ) -> FrameStats {
        let stats = FrameStats {
            output_size,
            render_size: renderer.render_size(),
            frame_secs: self.frame_secs,
            fps: self.fps,
            shading: renderer.active_shading(),
        };
        if self.mode != HeadlessFrameTiming::Fixed {
            let can_step = status == GameStatus::Playing && renderer.render_cap_applies();
            if let Some(h) = dynamic_resolution_step(
                &mut self.dynres,
                &self.tuning,
                HEADLESS_DT,
                self.target_fps,
                None,
                can_step,
                self.fps,
                stats.render_size.1,
                &renderer.config,
                self.configured_cap,
            ) {
                renderer.config.max_render_height = h;
            }
        }
        stats
    }

    /// Records the wall time of the frame just finished ([`HeadlessFrameTiming::Measured`] only).
    pub(crate) fn end_frame(&mut self, wall_secs: f32) {
        if self.mode == HeadlessFrameTiming::Measured && wall_secs.is_finite() && wall_secs > 1.0e-4 {
            self.frame_secs = wall_secs.min(0.1);
            self.fps = self.fps * 0.90 + (1.0 / self.frame_secs) * 0.10;
        }
    }
}
