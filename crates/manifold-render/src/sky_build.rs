//! Physical sky source builds: one job description that runs either inline on the render thread
//! ([`SkyUpdate::Blocking`]) or on a worker thread ([`SkyUpdate::Background`]).
//!
//! A job owns everything it needs (parameters and shared, immutable inputs), so the result is the
//! same whichever thread runs it. `SkyCache` in `environment.rs` decides when a job is needed,
//! keeps at most one in flight, and swaps the finished source in on a later frame.

use crate::atmosphere::{Atmosphere, AtmosphereParams, PHYSICAL_SOURCE_SIZE};
use crate::clouds::{CloudKey, CloudLight, apply_clouds};
use crate::env_map::{ENV_SH_HEIGHT, ENV_SH_WIDTH, EnvironmentMap};
use crate::night_sky::{NightKey, add_night_layers};
use manifold_core::world::Backdrop;
use std::sync::Arc;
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
    /// ready (usually one to three frames later); the direct sun is still exact every frame. The
    /// first build and a change of sky model stay blocking, so there is never a frame without a
    /// sky. Meant for a window with a moving sun.
    Background,
}

/// Largest change of sun illuminance the built source is rescaled for before it is rebuilt.
const LUX_RESCALE_LIMIT: f32 = 1.0e9;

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
    let key = job.key;
    let atmosphere = job.atmosphere.unwrap_or_else(|| Arc::new(Atmosphere::new(key.params)));
    let e_toa = atmosphere.toa_illuminance(key.built_lux);
    let mut source =
        atmosphere.sky_view(key.sun_dir_built, e_toa).to_equirect(PHYSICAL_SOURCE_SIZE.0, PHYSICAL_SOURCE_SIZE.1);
    add_night_layers(&mut source, &atmosphere, &key.night);
    if let Some(clouds) = &key.clouds {
        apply_clouds(&mut source, clouds, cloud_light(&atmosphere, &key));
    }
    let source = Arc::new(source);
    let store_scale = compute_store_scale(&source);
    let composited = job.backdrop.map(|(backdrop, backdrop_revision)| {
        let map = Arc::new(source.composite_backdrop_with_transform(&backdrop, 0.0, 1.0));
        let store_scale = compute_store_scale(&map);
        BuiltComposite { map, backdrop_revision, store_scale }
    });
    let sh_of = composited.as_ref().map_or(&source, |c| &c.map);
    let sh = sh_of.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0);
    SkyBuildResult { key, atmosphere, source, store_scale, composited, sh }
}

/// A job running on its own worker thread.
pub(crate) struct PendingBuild {
    rx: Receiver<SkyBuildResult>,
}

/// What [`PendingBuild::poll`] found.
pub(crate) enum Polled {
    Ready(Box<SkyBuildResult>),
    Running,
    /// The worker died without a result.
    Lost,
}

impl PendingBuild {
    /// Start `job` on a new thread. Hands the job back when the thread cannot be started.
    pub(crate) fn spawn(job: SkyBuildJob) -> Result<Self, Box<SkyBuildJob>> {
        let (tx, rx) = channel();
        let slot = Arc::new(std::sync::Mutex::new(Some(job)));
        let worker_slot = Arc::clone(&slot);
        let spawned = std::thread::Builder::new().name("manifold-sky-build".to_string()).spawn(move || {
            let job = worker_slot.lock().ok().and_then(|mut s| s.take());
            if let Some(job) = job {
                // The receiver is gone when the renderer was dropped or the build was cancelled.
                let _ = tx.send(run_job(job));
            }
        });
        match spawned {
            Ok(_) => Ok(Self { rx }),
            Err(_) => match slot.lock().ok().and_then(|mut s| s.take()) {
                Some(job) => Err(Box::new(job)),
                // Unreachable: the thread that would have taken the job never ran.
                None => Ok(Self { rx }),
            },
        }
    }

    pub(crate) fn poll(&self) -> Polled {
        match self.rx.try_recv() {
            Ok(res) => Polled::Ready(Box::new(res)),
            Err(TryRecvError::Empty) => Polled::Running,
            Err(TryRecvError::Disconnected) => Polled::Lost,
        }
    }

    /// Block until the worker is done.
    pub(crate) fn wait(self) -> Option<Box<SkyBuildResult>> {
        self.rx.recv().ok().map(Box::new)
    }
}
