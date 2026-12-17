//! Physical sky source builds: one job description that runs either inline on the render thread
//! ([`SkyUpdate::Blocking`]) or on a worker thread ([`SkyUpdate::Background`]).
//!
//! A job owns everything it needs (parameters and shared, immutable inputs), so the result is the
//! same whichever thread runs it. `SkyCache` in `environment.rs` decides when a job is needed,
//! keeps at most one in flight, and swaps the finished source in on a later frame. Besides whole
//! builds, a worker can make a new backdrop composite of the built sky for a changed sun
//! illuminance ([`CompositeJob`]), so a level with a backdrop can dim its sun without
//! compositing on the render thread.

use crate::atmosphere::{Atmosphere, AtmosphereParams, PHYSICAL_SOURCE_SIZE};
use crate::clouds::{CloudKey, CloudLight, apply_clouds};
use crate::env_map::{ENV_SH_HEIGHT, ENV_SH_WIDTH, EnvironmentMap};
use crate::night_sky::{NightKey, add_night_layers};
use manifold_core::world::Backdrop;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// How the physical sky source (`SkyModel::Physical`) is rebuilt when the sun moves or the
/// atmosphere changes. Set with [`crate::Renderer::set_sky_update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SkyUpdate {
    /// Rebuild on the render thread inside the frame that asked for it (the default). Every frame
    /// shows exactly the sky of its own settings, so headless shots and tests are deterministic.
    #[default]
    Blocking,
    /// Rebuild on a worker thread. The frame keeps the previous sky dome until the new one is
    /// ready (usually one to three frames later). The direct sun's direction and strength follow
    /// every frame; its colour follows a turbidity or ground-albedo change only when the new sky
    /// lands, since it is taken from the atmosphere the sky was built with. With a backdrop, a
    /// change of sun illuminance is composited on the worker too. The first build and a change of
    /// sky model stay blocking, so there is never a frame without a sky. Meant for a window with
    /// a moving sun.
    Background,
}

/// Largest change of sun illuminance the built source is rescaled for before it is rebuilt.
const LUX_RESCALE_LIMIT: f32 = 1.0e9;

/// Steps per octave of the sky scale a backdrop composite is made at ([`backdrop_sky_scale`]).
pub(crate) const BACKDROP_SCALE_STEPS_PER_OCTAVE: f32 = 32.0;

/// The scale of the built sky (live sun illuminance over the illuminance it was built at) that a
/// backdrop is composited over: `scale` rounded to 1/32 of an octave, with `0` and `1` exact.
///
/// The backdrop's own radiance does not follow the sun, so a composite holds the sky at one
/// scale; the renderer shows the remainder (`scale / backdrop_sky_scale(scale)`, within 1.1 %)
/// through the map's decode factor, which applies it to the backdrop as well. A sun that dims
/// smoothly therefore recomposites once per step, not once per frame.
pub(crate) fn backdrop_sky_scale(scale: f32) -> f32 {
    if !(scale > 0.0 && scale.is_finite()) {
        return 0.0;
    }
    let steps = (scale.log2() * BACKDROP_SCALE_STEPS_PER_OCTAVE).round();
    if steps == 0.0 { 1.0 } else { (steps / BACKDROP_SCALE_STEPS_PER_OCTAVE).exp2() }
}

/// Inputs that decide the content of a physical sky source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhysicalKey {
    pub params: AtmosphereParams,
    pub sun_dir_built: [f32; 3],
    /// Sun illuminance (lux) the source was built for; a different live value only rescales it
    /// (while no night layer is active: those do not scale with the sun).
    pub built_lux: f32,
    /// Moon-lit sky, airglow and stars added to the sun's sky.
    pub night: NightKey,
    /// Cloud layer blended over the finished sky (`None` = clear).
    pub clouds: Option<CloudKey>,
}

pub(crate) fn atmosphere_params_bits(p: AtmosphereParams) -> [u32; 4] {
    [
        p.turbidity.to_bits(),
        p.ground_albedo[0].to_bits(),
        p.ground_albedo[1].to_bits(),
        p.ground_albedo[2].to_bits(),
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl PhysicalKey {
    /// Illuminance to build a source at for a live `lux`: never zero, so any later value can
    /// rescale it, unless a night layer is active (the source is then built for exactly `lux`).
    pub(crate) fn build_lux(lux: f32, night: &NightKey) -> f32 {
        if lux > 0.0 || night.active() { lux } else { manifold_core::world::SkySettings::default().sun_illuminance_lux }
    }

    /// Factor that turns the built source into the sky of a live sun illuminance `lux`.
    pub(crate) fn rescale(&self, lux: f32) -> f32 {
        if self.night.active() {
            1.0
        } else if self.built_lux > 0.0 {
            lux / self.built_lux
        } else {
            0.0
        }
    }

    /// Whether a source built for `self` has to be rebuilt to show `live` (`cos_thresh` is the
    /// cosine of the largest sun turn the built source may stand in for).
    pub(crate) fn needs_rebuild(&self, live: &PhysicalKey, live_lux: f32, cos_thresh: f32) -> bool {
        if atmosphere_params_bits(self.params) != atmosphere_params_bits(live.params) {
            return true;
        }
        if dot3(self.sun_dir_built, live.sun_dir_built) < cos_thresh {
            return true;
        }
        if self.night.needs_rebuild(&live.night, cos_thresh) || self.clouds != live.clouds {
            return true;
        }
        if live.night.active() {
            return self.built_lux.to_bits() != live.built_lux.to_bits();
        }
        if live_lux > 0.0 {
            let ratio = live_lux / self.built_lux;
            if !(1.0 / LUX_RESCALE_LIMIT..=LUX_RESCALE_LIMIT).contains(&ratio) {
                return true;
            }
        }
        false
    }
}

/// One physical sky build.
pub(crate) struct SkyBuildJob {
    pub key: PhysicalKey,
    /// The LUTs of `key.params` when they are already built (`None` precomputes them).
    pub atmosphere: Option<Arc<Atmosphere>>,
    /// Backdrop to composite over the finished source, with its revision in the cache.
    pub backdrop: Option<(Arc<Backdrop>, u64)>,
}

/// Backdrop composite a job made for the source it built.
pub(crate) struct BuiltComposite {
    pub map: Arc<EnvironmentMap>,
    pub backdrop_revision: u64,
    pub store_scale: f32,
}

/// Everything `SkyCache` swaps in when a job is done.
pub(crate) struct SkyBuildResult {
    pub key: PhysicalKey,
    pub atmosphere: Arc<Atmosphere>,
    pub source: Arc<EnvironmentMap>,
    pub store_scale: f32,
    /// The source with the job's backdrop over it (at map yaw 0 and intensity 1).
    pub composited: Option<BuiltComposite>,
    /// L2 SH of `composited` when present, else of `source`.
    pub sh: [[f32; 3]; 9],
}

pub(crate) fn compute_store_scale(map: &EnvironmentMap) -> f32 {
    let max_val = map.max_value().max(1.0e-20);
    (crate::environment::ENV_STORE_TARGET / max_val).min(1.0)
}

/// The light on the cloud sheet of a physical sky: the sun while it is up, else the moon.
fn cloud_light(atmosphere: &Atmosphere, key: &PhysicalKey) -> Option<CloudLight> {
    let sun = atmosphere.sun(key.sun_dir_built, key.built_lux, 0.00465);
    if sun.illuminance_lux > 0.0 {
        return Some(CloudLight { dir: sun.dir, illuminance: sun.illuminance_rgb });
    }
    let moon = key.night.moon?;
    let m = atmosphere.sun(moon.dir, moon.lux, 0.0045);
    (m.illuminance_lux > 0.0).then(|| CloudLight {
        dir: m.dir,
        illuminance: [
            m.illuminance_rgb[0] * moon.color[0],
            m.illuminance_rgb[1] * moon.color[1],
            m.illuminance_rgb[2] * moon.color[2],
        ],
    })
}

/// Run `job` on the calling thread.
pub(crate) fn run_job(job: SkyBuildJob) -> SkyBuildResult {
    match run_job_until(job, &|| true) {
        Some(res) => res,
        None => unreachable!("a build that is never cancelled runs to the end"),
    }
}

/// [`run_job`], checking `keep_going` between its steps (LUTs, sky view, night layers, clouds,
/// backdrop, SH) and giving up with `None` when it turns false.
fn run_job_until(job: SkyBuildJob, keep_going: &dyn Fn() -> bool) -> Option<SkyBuildResult> {
    let key = job.key;
    let atmosphere = job.atmosphere.unwrap_or_else(|| Arc::new(Atmosphere::new(key.params)));
    if !keep_going() {
        return None;
    }
    let e_toa = atmosphere.toa_illuminance(key.built_lux);
    let mut source =
        atmosphere.sky_view(key.sun_dir_built, e_toa).to_equirect(PHYSICAL_SOURCE_SIZE.0, PHYSICAL_SOURCE_SIZE.1);
    if !keep_going() {
        return None;
    }
    add_night_layers(&mut source, &atmosphere, &key.night);
    if let Some(clouds) = &key.clouds {
        if !keep_going() {
            return None;
        }
        apply_clouds(&mut source, clouds, cloud_light(&atmosphere, &key));
    }
    let source = Arc::new(source);
    let store_scale = compute_store_scale(&source);
    let composited = match job.backdrop {
        Some((backdrop, backdrop_revision)) => {
            if !keep_going() {
                return None;
            }
            let map = Arc::new(source.composite_backdrop_with_transform(&backdrop, 0.0, 1.0));
            let store_scale = compute_store_scale(&map);
            Some(BuiltComposite { map, backdrop_revision, store_scale })
        }
        None => None,
    };
    if !keep_going() {
        return None;
    }
    let sh_of = composited.as_ref().map_or(&source, |c| &c.map);
    let sh = sh_of.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0);
    Some(SkyBuildResult { key, atmosphere, source, store_scale, composited, sh })
}

/// A new backdrop composite of an installed physical source, for a changed sun illuminance.
pub(crate) struct CompositeJob {
    pub source: Arc<EnvironmentMap>,
    /// `SkyCache` revision of `source`.
    pub source_revision: u64,
    pub backdrop: Arc<Backdrop>,
    pub backdrop_revision: u64,
    /// Scale of the sky under the backdrop ([`backdrop_sky_scale`]).
    pub sky_scale: f32,
}

/// What a [`CompositeJob`] made.
pub(crate) struct CompositeResult {
    pub source_revision: u64,
    pub backdrop_revision: u64,
    pub sky_scale: f32,
    pub map: Arc<EnvironmentMap>,
    pub store_scale: f32,
    /// L2 SH of `map`.
    pub sh: [[f32; 3]; 9],
}

/// Run `job` on the calling thread.
pub(crate) fn run_composite(job: CompositeJob) -> CompositeResult {
    let map = Arc::new(job.source.composite_backdrop_with_transform(&job.backdrop, 0.0, job.sky_scale));
    let store_scale = compute_store_scale(&map);
    let sh = map.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0);
    CompositeResult {
        source_revision: job.source_revision,
        backdrop_revision: job.backdrop_revision,
        sky_scale: job.sky_scale,
        map,
        store_scale,
        sh,
    }
}

/// Work for a worker thread.
pub(crate) enum SkyJob {
    Build(SkyBuildJob),
    Composite(CompositeJob),
}

/// What a worker hands back.
pub(crate) enum SkyJobResult {
    Build(Box<SkyBuildResult>),
    Composite(Box<CompositeResult>),
}

/// A job running on its own worker thread. Dropping it (or [`Self::cancel`]) asks the worker to
/// stop at its next step.
pub(crate) struct PendingBuild {
    rx: Receiver<SkyJobResult>,
    cancel: Arc<AtomicBool>,
}

/// What [`PendingBuild::poll`] found.
pub(crate) enum Polled {
    Ready(SkyJobResult),
    Running,
    /// The worker ended without a result (it died, or it was cancelled).
    Lost,
}

impl PendingBuild {
    /// Start `job` on a new thread. Hands the job back when the thread cannot be started.
    pub(crate) fn spawn(job: SkyJob) -> Result<Self, Box<SkyJob>> {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let slot = Arc::new(std::sync::Mutex::new(Some(job)));
        let worker_slot = Arc::clone(&slot);
        let spawned = std::thread::Builder::new().name("manifold-sky-build".to_string()).spawn(move || {
            let job = worker_slot.lock().ok().and_then(|mut s| s.take());
            let keep_going = || !worker_cancel.load(Ordering::Relaxed);
            let res = match job {
                Some(SkyJob::Build(job)) => run_job_until(job, &keep_going).map(|r| SkyJobResult::Build(Box::new(r))),
                Some(SkyJob::Composite(job)) => {
                    keep_going().then(|| SkyJobResult::Composite(Box::new(run_composite(job))))
                }
                None => None,
            };
            if let Some(res) = res {
                // The receiver is gone when the renderer was dropped or the build was cancelled.
                let _ = tx.send(res);
            }
        });
        match spawned {
            Ok(_) => Ok(Self { rx, cancel }),
            Err(_) => match slot.lock().ok().and_then(|mut s| s.take()) {
                Some(job) => Err(Box::new(job)),
                // Unreachable: the thread that would have taken the job never ran.
                None => Ok(Self { rx, cancel }),
            },
        }
    }

    pub(crate) fn poll(&self) -> Polled {
        match self.rx.try_recv() {
            Ok(res) => Polled::Ready(res),
            Err(TryRecvError::Empty) => Polled::Running,
            Err(TryRecvError::Disconnected) => Polled::Lost,
        }
    }

    /// Block until the worker is done.
    pub(crate) fn wait(self) -> Option<SkyJobResult> {
        self.rx.recv().ok()
    }

    /// Ask the worker to stop at its next step; its result, if it still sends one, is ignored.
    pub(crate) fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for PendingBuild {
    fn drop(&mut self) {
        self.cancel();
    }
}
