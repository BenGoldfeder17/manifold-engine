//! Per-feature switches and budgets of physical shading ([`RenderConfig::physical`]).

use crate::probes::{PROBE_BATCH_MAX, PROBE_NEAR_MAX, PROBE_ROUND_ROBIN};
use crate::{RayQuality, RenderConfig};
use serde::{Deserialize, Serialize};

/// `EnvUniforms.flags.w` bit: this frame traces reflection rays.
pub(crate) const ENV_FEATURE_REFLECTIONS: u32 = 1;
/// `EnvUniforms.flags.w` bit: this frame traces near-field GI rays.
pub(crate) const ENV_FEATURE_NEAR_FIELD_GI: u32 = 2;
/// `EnvUniforms.flags.w` bit: pixels without a traced reflection reflect the sky map.
pub(crate) const ENV_FEATURE_SKY_REFLECTION: u32 = 4;

/// Physical shading only: per-feature switches and budgets on top of [`RenderConfig::quality`].
/// Stylised shading ignores every field. Build it with `..PhysicalOptions::default()` so later
/// fields do not break your code.
///
/// [`RayQuality::High`] turns on two ray features at once, traced reflections and near-field GI;
/// `reflections` and `near_field_gi` switch them one by one (`None` follows the tier). The
/// probe and denoiser fields lower the part of the frame cost that does not depend on the traced
/// resolution; [`PhysicalOptions::performance`] sets them together.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicalOptions {
    /// Traced reflection rays (mirrors, glass, glossy surfaces below roughness 0.6). `None`
    /// (default) follows the tier: on at `High` and `Ultra`. `Some(true)` also turns them on at
    /// `Low`; nothing turns them on at `Off`. Without them glossy surfaces reflect the light
    /// probes and, under open sky, the sky (see `sky_reflection`).
    pub reflections: Option<bool>,
    /// Near-field GI rays (one short diffuse ray per pixel that adds contact detail to the probe
    /// lighting). `None` (default) follows the tier: on at `High` and `Ultra`. `Some(true)` also
    /// turns them on at `Low`; nothing turns them on at `Off`.
    pub near_field_gi: Option<bool>,
    /// Sky reflection for pixels that get no traced reflection ray (`Low`, or `reflections` off):
    /// smooth surfaces in a cell open to the sky (a sky ceiling, or `flag::OPEN_BOUNDARY`)
    /// reflect the prefiltered sky map instead of only the blurred probe, and glass there, which
    /// without a ray reflects the probes' light along its mirror direction by its Fresnel term,
    /// takes the sky map in place of that light the same way (under a roof glass keeps the probe
    /// reflection). It costs no ray, so it cannot see what stands
    /// between the surface and the sky (a tree over water still reflects sky). `None` (default)
    /// and `Some(true)` are on; `Some(false)` is the probe-only look. No effect at `Off`.
    pub sky_reflection: Option<bool>,
    /// Most cells whose light probes are traced in one frame (16 probes of 8 rays each per cell).
    /// Default 640, the most is 1024; four fifths go to the cells nearest the camera, the rest
    /// walk round the whole level. 0 stops probe updates (the cache keeps what it has). This is
    /// the largest part of physical mode's fixed frame cost; lower values make indirect light
    /// follow moving lights and the time of day more slowly.
    pub probe_cells_per_frame: u32,
    /// Trace probes every Nth frame (default 1 = every frame; 0 counts as 1). Frames in between
    /// reuse the cache. Ignored while the cache is still filling (a cell near the camera, the
    /// camera's own cell included, has had fewer than 33 updates, or a planned cell has had
    /// none), so level loads, teleports and [`crate::Renderer::warm_up_lighting`] converge as fast
    /// as with 1. A smaller value set while running applies from the next frame.
    pub probe_interval: u32,
    /// A-trous filter passes of the denoiser, 0..=3. `None` (default) keeps the denoiser's own
    /// setting (2). Fewer passes are cheaper and noisier.
    pub denoise_iterations: Option<u32>,
}

impl Default for PhysicalOptions {
    fn default() -> Self {
        Self {
            reflections: None,
            near_field_gi: None,
            sky_reflection: None,
            probe_cells_per_frame: (PROBE_NEAR_MAX + PROBE_ROUND_ROBIN) as u32,
            probe_interval: 1,
            denoise_iterations: None,
        }
    }
}

impl PhysicalOptions {
    /// Lower fixed frame cost: 256 probe cells every second frame and one denoiser filter pass.
    /// The ray features still follow the quality tier.
    pub fn performance() -> Self {
        Self { probe_cells_per_frame: 256, probe_interval: 2, denoise_iterations: Some(1), ..Self::default() }
    }

    /// `(near, round_robin)` cell limits of one probe frame: one fifth (at least one cell) walks
    /// round the level, the rest goes to the cells nearest the camera. `(0, 0)` for a budget of 0.
    pub(crate) fn probe_budget(&self) -> (usize, usize) {
        let total = (self.probe_cells_per_frame as usize).min(PROBE_BATCH_MAX);
        if total == 0 {
            return (0, 0);
        }
        let round_robin = (total / 5).max(1);
        (total - round_robin, round_robin)
    }

    /// `probe_interval` with 0 read as 1.
    pub(crate) fn probe_interval_frames(&self) -> u32 {
        self.probe_interval.max(1)
    }
}

impl RenderConfig {
    /// Whether physical frames trace reflection rays: [`PhysicalOptions::reflections`], or the
    /// tier (`High` and `Ultra`) when that is `None`; never at [`RayQuality::Off`].
    pub fn traces_reflections(&self) -> bool {
        self.quality != RayQuality::Off && self.physical.reflections.unwrap_or(self.quality.as_u32() >= 2)
    }

    /// Whether physical frames trace near-field GI rays: [`PhysicalOptions::near_field_gi`], or
    /// the tier (`High` and `Ultra`) when that is `None`; never at [`RayQuality::Off`].
    pub fn traces_near_field_gi(&self) -> bool {
        self.quality != RayQuality::Off && self.physical.near_field_gi.unwrap_or(self.quality.as_u32() >= 2)
    }

    /// Whether pixels without a traced reflection ray reflect the sky map
    /// ([`PhysicalOptions::sky_reflection`], on unless `Some(false)`); never at [`RayQuality::Off`].
    pub fn reflects_sky_without_rays(&self) -> bool {
        self.quality != RayQuality::Off && self.physical.sky_reflection.unwrap_or(true)
    }

    /// Set the ray tier from its command-line name (`--quality`, any case): `off`, `low`,
    /// `medium`, `high` or `ultra`. `medium` is the tier between `low` and `high` in physical
    /// shading: `High` with [`PhysicalOptions::near_field_gi`] off, so reflections are traced
    /// and the near-field GI rays are not (stylised shading draws it as `High`). Every name
    /// puts `reflections` and `near_field_gi` back to following the tier first. Returns `false`
    /// and changes nothing for another name.
    pub fn set_quality_name(&mut self, name: &str) -> bool {
        let (quality, near_field_gi) = match name.trim().to_ascii_lowercase().as_str() {
            "off" => (RayQuality::Off, None),
            "low" => (RayQuality::Low, None),
            "medium" => (RayQuality::High, Some(false)),
            "high" => (RayQuality::High, None),
            "ultra" => (RayQuality::Ultra, None),
            _ => return false,
        };
        self.quality = quality;
        self.physical.reflections = None;
        self.physical.near_field_gi = near_field_gi;
        true
    }

    /// The `--quality` name of this config's ray tier, as [`RenderConfig::set_quality_name`] sets
    /// it: `off`, `low`, `medium`, `high` or `ultra`. `None` when the feature switches
    /// (`physical.reflections`, `physical.near_field_gi`) are a mix of the game's own that none
    /// of the names sets.
    pub fn quality_name(&self) -> Option<&'static str> {
        match (self.quality, self.physical.reflections, self.physical.near_field_gi) {
            (RayQuality::Off, None, None) => Some("off"),
            (RayQuality::Low, None, None) => Some("low"),
            (RayQuality::High, None, Some(false)) => Some("medium"),
            (RayQuality::High, None, None) => Some("high"),
            (RayQuality::Ultra, None, None) => Some("ultra"),
            _ => None,
        }
    }

    /// Step to the next named tier, as the settings menu's ray-quality button (and F2) does:
    /// `off`, `low`, `medium`, `high`, `ultra`, then `off` again. A config whose switches match
    /// no name goes to the name after its `quality` (from a mix at `High`, to `ultra`).
    pub fn cycle_quality_name(&mut self) {
        const ORDER: [&str; 5] = ["off", "low", "medium", "high", "ultra"];
        let at = match self.quality_name() {
            Some(name) => ORDER.iter().position(|&n| n == name).unwrap_or(0),
            None => match self.quality {
                RayQuality::Off => 0,
                RayQuality::Low => 1,
                RayQuality::High => 3,
                RayQuality::Ultra => 4,
            },
        };
        self.set_quality_name(ORDER[(at + 1) % ORDER.len()]);
    }

    /// `EnvUniforms.flags.w` of a physical frame.
    pub(crate) fn physical_feature_bits(&self) -> u32 {
        let mut bits = 0;
        if self.traces_reflections() {
            bits |= ENV_FEATURE_REFLECTIONS;
        }
        if self.traces_near_field_gi() {
            bits |= ENV_FEATURE_NEAR_FIELD_GI;
        }
        if self.reflects_sky_without_rays() {
            bits |= ENV_FEATURE_SKY_REFLECTION;
        }
        bits
    }
}
