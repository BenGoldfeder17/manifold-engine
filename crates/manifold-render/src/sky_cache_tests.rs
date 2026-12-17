//! CPU tests of `SkyCache` (no GPU): when the physical sky source is rebuilt, rescaled or swapped.

use super::*;

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn physical_sky(el_deg: f32) -> SkySettings {
    SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(el_deg, 0.0),
        ..SkySettings::default()
    }
}

/// One physical frame: the uniforms as `EnvState::write_frame` builds them (the stylised sun
/// block is in place before the sky cache runs), then the sky cache.
fn apply(cache: &mut SkyCache, sky: &SkySettings) -> EnvUniforms {
    let scene = crate::FrameScene { sky: *sky, ..crate::FrameScene::default() };
    let mut u = crate::env::build_env_uniforms(&scene, &crate::RenderConfig::default(), true, None);
    cache.apply(&mut u, sky, true);
    u
}

// Issue #103: a change of sun illuminance must not rebuild the sky source; the built source is
// rescaled (SH and decode factor) and stays exact for the value it was built at.
#[test]
fn issue_103_lux_change_rescales_without_a_rebuild() {
    let mut cache = SkyCache::default();
    let mut sky = physical_sky(35.0);
    let a = apply(&mut cache, &sky);
    let rev = cache.source_revision();
    let upload_a = cache.frame().unwrap().upload;

    sky.sun_illuminance_lux = 25_000.0;
    let b = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev, "a lux change must not rebuild the source");
    assert_eq!(cache.frame().unwrap().upload, upload_a, "a lux change must not upload the map again");
    assert!((b.ground[3] / a.ground[3] - 0.25).abs() < 1.0e-6, "decode {} vs {}", b.ground[3], a.ground[3]);
    for k in 0..9 {
        for c in 0..3 {
            let want = a.sky_sh[k][c] * 0.25;
            assert!((b.sky_sh[k][c] - want).abs() <= want.abs() * 1.0e-5 + 1.0e-9, "sh[{k}][{c}]");
        }
    }
    assert!((b.sun_radiance[3] / a.sun_radiance[3] - 0.25).abs() < 1.0e-5, "the direct sun follows lux");

    // Back at the built value the frame is bit-identical to the first one.
    sky.sun_illuminance_lux = 100_000.0;
    let c = apply(&mut cache, &sky);
    assert_eq!(bytemuck::bytes_of(&c), bytemuck::bytes_of(&a));

    // Zero lux is a black sky, still without a rebuild.
    sky.sun_illuminance_lux = 0.0;
    let z = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev);
    assert_eq!(z.ground[3], 0.0);
    assert!(z.sky_sh.iter().all(|k| k.iter().all(|v| *v == 0.0)));
}

// Issue #103: the rescaled source must match a source built at the new lux.
#[test]
fn issue_103_rescaled_sky_matches_a_fresh_build() {
    let mut moved = SkyCache::default();
    let mut sky = physical_sky(20.0);
    let _ = apply(&mut moved, &sky);
    sky.sun_illuminance_lux = 40_000.0;
    let rescaled = apply(&mut moved, &sky);

    let mut fresh = SkyCache::default();
    let built = apply(&mut fresh, &sky);
    for k in 0..9 {
        for c in 0..3 {
            let (x, y) = (rescaled.sky_sh[k][c], built.sky_sh[k][c]);
            assert!((x - y).abs() <= y.abs() * 1.0e-4 + 1.0e-6, "sh[{k}][{c}]: {x} vs {y}");
        }
    }
}

// Issue #103: in Background mode a sun move past the threshold must not rebuild inside the frame.
// The direct sun follows at once; the source swaps exactly once when the worker is done.
#[test]
fn issue_103_background_build_swaps_on_a_later_frame() {
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    let mut sky = physical_sky(35.0);
    let a = apply(&mut cache, &sky);
    let rev = cache.source_revision();
    assert_eq!(rev, 1, "the first build is blocking");
    assert!(!cache.update_pending());

    sky.sun_dir = dir_from_el_az(35.2, 0.0);
    let b = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev, "the frame that asks for a rebuild keeps the old source");
    assert!(cache.update_pending());
    assert_ne!(b.sun_dir_radius, a.sun_dir_radius, "the direct sun moves on the same frame");
    assert_eq!(b.sky_sh, a.sky_sh, "the sky dome waits for the worker");

    assert!(cache.wait_pending());
    let c = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 1, "the finished build swaps in exactly once");
    assert_ne!(c.sky_sh, a.sky_sh);
    assert!(!cache.update_pending());
    let d = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 1);
    assert_eq!(bytemuck::bytes_of(&d), bytemuck::bytes_of(&c));

    // The swapped-in sky is the one a blocking renderer builds for the same settings.
    let mut blocking = SkyCache::default();
    let want = apply(&mut blocking, &sky);
    assert_eq!(bytemuck::bytes_of(&c), bytemuck::bytes_of(&want));
}

// Issue #103: a burst of sun moves keeps one build in flight, and the sky ends at the last sun.
#[test]
fn issue_103_background_keeps_one_build_in_flight() {
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    let mut sky = physical_sky(30.0);
    let _ = apply(&mut cache, &sky);
    let frames = 40;
    for i in 1..=frames {
        sky.sun_dir = dir_from_el_az(30.0 + 0.3 * (i as f32), 0.0);
        let _ = apply(&mut cache, &sky);
    }
    assert!(cache.background_builds() >= 1);
    assert!(
        cache.source_revision() <= 1 + cache.background_builds(),
        "every swap comes from one background build ({} swaps, {} builds)",
        cache.source_revision() - 1,
        cache.background_builds()
    );
    // Settle: wait, swap, and let a follow-up build (for the newest sun) land too.
    for _ in 0..3 {
        cache.wait_pending();
        let _ = apply(&mut cache, &sky);
    }
    assert!(!cache.update_pending());
    let settled = apply(&mut cache, &sky);
    let mut blocking = SkyCache::default();
    let want = apply(&mut blocking, &sky);
    assert_eq!(settled.sky_sh, want.sky_sh, "the settled sky is the sky of the last sun direction");
}

// Issue #103: a turbidity change in Background mode also builds off the render thread, and a
// change of sky model drops the build in flight.
#[test]
fn issue_103_background_handles_atmosphere_and_model_changes() {
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    let mut sky = physical_sky(35.0);
    let _ = apply(&mut cache, &sky);
    sky.turbidity = 4.0;
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), 1);
    assert!(cache.update_pending());
    cache.wait_pending();
    let hazy = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), 2);
    let mut blocking = SkyCache::default();
    assert_eq!(hazy.sky_sh, apply(&mut blocking, &sky).sky_sh);

    sky.sun_dir = dir_from_el_az(50.0, 0.0);
    let _ = apply(&mut cache, &sky);
    assert!(cache.update_pending());
    sky.model = SkyModel::Gradient;
    let _ = apply(&mut cache, &sky);
    assert!(!cache.update_pending(), "leaving the physical model cancels its build");
    sky.model = SkyModel::Physical;
    let back = apply(&mut cache, &sky);
    let mut blocking = SkyCache::default();
    assert_eq!(back.sky_sh, apply(&mut blocking, &sky).sky_sh, "coming back builds blocking");
}

// Issue #103: with a backdrop, the composite made by the build is the one the render thread makes.
#[test]
fn issue_103_background_build_composites_the_backdrop() {
    let backdrop = Backdrop::new(8, 4, vec![200u8; 8 * 4 * 4], -0.05, 0.3).unwrap();
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    cache.set_backdrop(Some(Arc::new(backdrop.clone())));
    let mut sky = physical_sky(35.0);
    let _ = apply(&mut cache, &sky);
    sky.sun_dir = dir_from_el_az(36.0, 0.0);
    let _ = apply(&mut cache, &sky);
    cache.wait_pending();
    let swapped = apply(&mut cache, &sky);

    let mut blocking = SkyCache::default();
    blocking.set_backdrop(Some(Arc::new(backdrop)));
    let want = apply(&mut blocking, &sky);
    assert_eq!(swapped.sky_sh, want.sky_sh);
    assert_eq!(swapped.ground, want.ground);
    assert_eq!(cache.source_map().unwrap().texels(), blocking.source_map().unwrap().texels());
}

fn backdrop() -> Arc<Backdrop> {
    Arc::new(Backdrop::new(8, 4, vec![200u8; 8 * 4 * 4], -0.05, 0.3).unwrap())
}

// Issue #103 (review): the sky scale under a backdrop moves in 1/32-octave steps, keeps 0 and 1
// exact, and leaves at most half a step (1.1 %) to the decode factor.
#[test]
fn issue_103_backdrop_sky_scale_steps() {
    assert_eq!(backdrop_sky_scale(1.0), 1.0);
    assert_eq!(backdrop_sky_scale(1.004), 1.0);
    assert_eq!(backdrop_sky_scale(0.5), 0.5);
    assert_eq!(backdrop_sky_scale(0.0), 0.0);
    assert_eq!(backdrop_sky_scale(f32::NAN), 0.0);
    for i in 0..2000 {
        let s = 1.0e-6 * 1.013f32.powi(i);
        let q = backdrop_sky_scale(s);
        assert!((s / q - 1.0).abs() < 0.011, "{s} composites at {q}");
    }
}

// Issue #103 (review): with a backdrop, a lux change inside one composite step uploads nothing in
// either mode; the decode factor and the SH carry the change.
#[test]
fn issue_103_backdrop_small_lux_change_uploads_nothing() {
    for update in [SkyUpdate::Blocking, SkyUpdate::Background] {
        let mut cache = SkyCache::default();
        cache.set_update(update);
        cache.set_backdrop(Some(backdrop()));
        let mut sky = physical_sky(35.0);
        let a = apply(&mut cache, &sky);
        let (rev, upload) = (cache.source_revision(), cache.frame().unwrap().upload);
        sky.sun_illuminance_lux = 100_500.0;
        let b = apply(&mut cache, &sky);
        assert_eq!(cache.source_revision(), rev, "{update:?}");
        assert_eq!(cache.frame().unwrap().upload, upload, "{update:?}: no new upload");
        assert!(!cache.update_pending(), "{update:?}: no composite job");
        assert!((b.ground[3] / a.ground[3] - 1.005).abs() < 1.0e-5, "{update:?}: decode follows the lux");
        assert!((b.sky_sh[0][1] / a.sky_sh[0][1] - 1.005).abs() < 1.0e-5, "{update:?}: SH follows the lux");
    }
}

// Issue #103 (review): with a backdrop in Background mode, a lux change past a step is composited
// on the worker: the frame that asks keeps its upload and its source, and the composite that
// lands is the one a blocking renderer makes for the same settings.
#[test]
fn issue_103_backdrop_lux_change_composites_on_the_worker() {
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    cache.set_backdrop(Some(backdrop()));
    let mut sky = physical_sky(35.0);
    let a = apply(&mut cache, &sky);
    let (rev, upload) = (cache.source_revision(), cache.frame().unwrap().upload);

    sky.sun_illuminance_lux = 50_000.0;
    let b = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev, "a lux change never rebuilds the sky");
    assert_eq!(cache.frame().unwrap().upload, upload, "the frame that asks does not upload");
    assert_eq!(cache.background_composites(), 1);
    assert_eq!(cache.background_builds(), 0);
    assert!(cache.update_pending());
    // Meanwhile the old composite is shown rescaled (sky exact, backdrop dimmed with it).
    assert!((b.ground[3] / a.ground[3] - 0.5).abs() < 1.0e-6);

    assert!(cache.wait_pending());
    let c = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev);
    let landed = cache.frame().unwrap().upload;
    assert_ne!(landed, upload, "the finished composite uploads once");
    assert!(!cache.update_pending());
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.frame().unwrap().upload, landed);

    let mut blocking = SkyCache::default();
    blocking.set_backdrop(Some(backdrop()));
    let _ = apply(&mut blocking, &physical_sky(35.0));
    let want = apply(&mut blocking, &sky);
    assert_eq!(bytemuck::bytes_of(&c), bytemuck::bytes_of(&want));
    assert_eq!(cache.source_map().unwrap().texels(), blocking.source_map().unwrap().texels());
}

// Issue #103 (review): a sun that dims smoothly with a backdrop composites once per step, all of
// them on the worker, and never rebuilds the sky.
#[test]
fn issue_103_backdrop_smooth_dimming_composites_once_per_step() {
    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    cache.set_backdrop(Some(backdrop()));
    let mut sky = physical_sky(35.0);
    let _ = apply(&mut cache, &sky);
    let mut uploads = vec![cache.frame().unwrap().upload];
    // One octave in 64 frames: two frames per composite step.
    for i in 1..=64 {
        sky.sun_illuminance_lux = 100_000.0 * (-(i as f32) / 64.0).exp2();
        let _ = apply(&mut cache, &sky);
        cache.wait_pending();
        let up = cache.frame().unwrap().upload;
        if uploads.last() != Some(&up) {
            uploads.push(up);
        }
    }
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), 1, "the sky is never rebuilt");
    let composites = cache.background_composites();
    assert!((30..=34).contains(&composites), "{composites} composites for one octave");
    // Every upload after the first comes from a worker composite.
    assert!(uploads.len() as u64 <= composites + 1, "{} uploads, {composites} composites", uploads.len());
}

// Issue #103 (review): in Blocking mode a lux change past a step composites inside the frame,
// once, and leaves the sky source alone.
#[test]
fn issue_103_backdrop_blocking_lux_change_composites_once() {
    let mut cache = SkyCache::default();
    cache.set_backdrop(Some(backdrop()));
    let mut sky = physical_sky(35.0);
    let _ = apply(&mut cache, &sky);
    let (rev, upload) = (cache.source_revision(), cache.frame().unwrap().upload);
    sky.sun_illuminance_lux = 25_000.0;
    let _ = apply(&mut cache, &sky);
    let once = cache.frame().unwrap().upload;
    assert_ne!(once, upload);
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.frame().unwrap().upload, once);
    assert_eq!(cache.source_revision(), rev);
    assert!(!cache.update_pending());
}

// Issue #103 (review): a cancelled background build stops early and sends nothing, and the cache
// starts its next build once the cancelled one has ended.
#[test]
fn issue_103_cancelled_build_stops_and_the_next_one_starts() {
    let key = PhysicalKey {
        params: AtmosphereParams::from_sky(&physical_sky(30.0)),
        sun_dir_built: dir_from_el_az(30.0, 0.0),
        built_lux: 100_000.0,
        night: crate::night_sky::NightKey::from_sky(&physical_sky(30.0)),
        clouds: None,
    };
    let pending = PendingBuild::spawn(SkyJob::Build(SkyBuildJob { key, atmosphere: None, backdrop: None }))
        .unwrap_or_else(|_| panic!("a worker thread starts"));
    pending.cancel();
    assert!(pending.wait().is_none(), "a build cancelled during its first step sends no sky");

    let mut cache = SkyCache::default();
    cache.set_update(SkyUpdate::Background);
    let mut sky = physical_sky(30.0);
    let _ = apply(&mut cache, &sky);
    sky.sun_dir = dir_from_el_az(31.0, 0.0);
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.background_builds(), 1);
    sky.model = SkyModel::Gradient;
    let _ = apply(&mut cache, &sky);
    sky.model = SkyModel::Physical;
    let _ = apply(&mut cache, &sky);
    assert!(!cache.update_pending(), "the cancelled build is gone");
    sky.sun_dir = dir_from_el_az(32.0, 0.0);
    let start = std::time::Instant::now();
    while cache.background_builds() < 2 {
        assert!(start.elapsed().as_secs() < 30, "a new build must start once the cancelled one has ended");
        std::thread::sleep(std::time::Duration::from_millis(5));
        let _ = apply(&mut cache, &sky);
    }
    cache.wait_pending();
    let settled = apply(&mut cache, &sky);
    assert_eq!(settled.sky_sh, apply(&mut SkyCache::default(), &sky).sky_sh);
}

// Review of #104: the renderer re-runs the notes check only when a value it reads changes, so a
// game animating the sun, the moon, the cloud drift, the stars or a non-default lux does not pay
// for it every frame; and two settings with the same key always give the same notes.
#[test]
fn issue_104_notes_check_keys_on_what_it_reads() {
    use crate::env::sky_notes_inputs;
    let fog = [0.5, 0.5, 0.55];
    let base =
        SkySettings { enabled: true, sun_intensity: 0.12, sun_illuminance_lux: 4_000.0, ..SkySettings::default() };
    let mut animated = base;
    animated.sun_dir = dir_from_el_az(-12.0, 80.0);
    animated.sun_illuminance_lux = 3_000.0;
    animated.moon.dir = dir_from_el_az(40.0, 10.0);
    animated.moon.illuminance_lux = 0.1;
    animated.clouds.drift = [3.5, -1.0];
    animated.night.star_yaw = 2.0;
    animated.turbidity = 4.0;
    assert_eq!(sky_notes_inputs(&animated), sky_notes_inputs(&base));

    let mut variants = vec![base, animated, SkySettings { sun_illuminance_lux: 100_000.0, ..base }];
    for edit in [
        |s: &mut SkySettings| s.enabled = false,
        |s: &mut SkySettings| s.sun_intensity = 2.6,
        |s: &mut SkySettings| s.sun_color = [1.0, 0.5, 0.2],
        |s: &mut SkySettings| s.zenith_color = [0.0, 0.0, 0.1],
        |s: &mut SkySettings| s.horizon_color = [0.1, 0.0, 0.0],
        |s: &mut SkySettings| s.model = SkyModel::Physical,
        |s: &mut SkySettings| s.model = SkyModel::Map,
        |s: &mut SkySettings| s.height_fog.albedo = [0.5, 0.6, 1.0],
        |s: &mut SkySettings| s.moon.enabled = true,
        |s: &mut SkySettings| s.night.airglow_lux = 0.002,
        |s: &mut SkySettings| s.night.stars = 1.0,
        |s: &mut SkySettings| s.clouds.coverage = 0.4,
    ] {
        for lux in [4_000.0, 100_000.0] {
            let mut s = SkySettings { sun_illuminance_lux: lux, sun_color: [0.9, 0.9, 1.0], ..base };
            edit(&mut s);
            variants.push(s);
        }
    }
    for a in &variants {
        for b in &variants {
            if sky_notes_inputs(a) == sky_notes_inputs(b) {
                for density in [0.0, 0.1] {
                    assert_eq!(
                        manifold_core::physical_sky_notes(a, fog, density),
                        manifold_core::physical_sky_notes(b, fog, density),
                        "same key, different notes: {a:?} / {b:?}"
                    );
                }
            }
        }
    }
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn moonlit(sun_el: f32, moon_el: f32) -> SkySettings {
    let mut sky = physical_sky(sun_el);
    sky.moon.enabled = true;
    sky.moon.dir = dir_from_el_az(moon_el, 140.0);
    sky
}

fn sun_slot(u: &EnvUniforms) -> ([f32; 3], f32) {
    ([u.sun_dir_radius[0], u.sun_dir_radius[1], u.sun_dir_radius[2]], u.sun_radiance[3])
}

// Issue #105: with the sun below the horizon the moon is the direct light, while the sky is
// still the twilight of the real sun direction: the two coexist.
#[test]
fn issue_105_moon_takes_the_direct_light_after_sunset_and_twilight_stays() {
    let mut cache = SkyCache::default();
    let sky = moonlit(-8.0, 50.0);
    let u = apply(&mut cache, &sky);
    let (dir, lux) = sun_slot(&u);
    let want = dir_from_el_az(50.0, 140.0);
    for c in 0..3 {
        assert!((dir[c] - want[c]).abs() < 1.0e-5, "the direct light points at the moon: {dir:?}");
    }
    assert!(lux > 0.1 && lux < 0.25, "a full moon at 50 degrees is a little under 0.25 lux: {lux}");
    assert!((u.sun_dir_radius[3] - 0.0045).abs() < 1.0e-6, "the disc has the moon's radius");
    // The moon's colour tints the light: the default is cooler than a white moon by 1 / 0.8.
    let mut white = sky;
    white.moon.color = [1.0; 3];
    let w = apply(&mut SkyCache::default(), &white);
    let cool = (u.sun_radiance[2] / u.sun_radiance[0]) / (w.sun_radiance[2] / w.sun_radiance[0]);
    assert!((cool - 1.25).abs() < 1.0e-3, "blue over red, default against white moon: {cool}");

    // The twilight sky of the real sun (azimuth 0) is still there: brighter towards the sun
    // than away from it, and far brighter than the moon alone lights the sky.
    let map = cache.source_map().unwrap();
    let towards = luminance(map.sample_bilinear(dir_from_el_az(5.0, 0.0)));
    let away = luminance(map.sample_bilinear(dir_from_el_az(5.0, 180.0)));
    assert!(towards > 4.0 * away && away > 0.0, "twilight glow {towards} against {away}");

    let mut moon_only = SkyCache::default();
    let _ = apply(&mut moon_only, &moonlit(-40.0, 50.0));
    let moon_sky = luminance(moon_only.source_map().unwrap().sample_bilinear(dir_from_el_az(5.0, 0.0)));
    assert!(moon_sky > 0.0, "the moon lights the atmosphere");
    assert!(towards > 20.0 * moon_sky, "twilight {towards} outshines the moonlit sky {moon_sky}");
}

// Issue #105: the sun keeps the slot while it is up, and a disabled moon changes nothing.
#[test]
fn issue_105_sun_keeps_the_direct_light_by_day() {
    let mut with_moon = SkyCache::default();
    let u = apply(&mut with_moon, &moonlit(20.0, 50.0));
    let (dir, lux) = sun_slot(&u);
    let sun = dir_from_el_az(20.0, 0.0);
    for c in 0..3 {
        assert!((dir[c] - sun[c]).abs() < 1.0e-5, "the direct light is the sun: {dir:?}");
    }
    assert!(lux > 10_000.0);

    // A moon that is set but not enabled, or below the horizon, leaves the frame bit-identical.
    for (sun_el, moon_el, enabled) in [(20.0, 50.0, false), (-8.0, 50.0, false)] {
        let mut sky = moonlit(sun_el, moon_el);
        sky.moon.enabled = enabled;
        let mut a = SkyCache::default();
        let mut b = SkyCache::default();
        let plain = apply(&mut b, &physical_sky(sun_el));
        assert_eq!(bytemuck::bytes_of(&apply(&mut a, &sky)), bytemuck::bytes_of(&plain));
        assert_eq!(a.source_map().unwrap().texels(), b.source_map().unwrap().texels());
    }
    let mut down = SkyCache::default();
    let u = apply(&mut down, &moonlit(-30.0, -5.0));
    assert_eq!(u.sun_radiance, [0.0; 4], "neither light is up: no direct light");
}

// Issue #105: airglow is an even floor of the requested illuminance, and stars are deterministic
// points that brighten single texels.
#[test]
fn issue_105_airglow_and_stars_fill_the_night() {
    let mut black = SkyCache::default();
    let dark = physical_sky(-40.0);
    let _ = apply(&mut black, &dark);
    let dark_max = black.source_map().unwrap().max_value();
    assert!(dark_max < 1.0e-6, "the atmosphere alone is black at night: {dark_max}");

    let mut glow_sky = dark;
    glow_sky.night.airglow_lux = 0.002;
    let mut glow = SkyCache::default();
    let u = apply(&mut glow, &glow_sky);
    let zenith = glow.source_map().unwrap().sample_bilinear([0.0, 0.0, 1.0]);
    let want = 0.002 / std::f32::consts::PI;
    assert!((zenith[1] - want).abs() < 1.0e-6, "dome radiance {} for 0.002 lux, want {want}", zenith[1]);
    // SH band 0 of an even upper dome plus the lit ground below it.
    assert!(u.sky_sh[0][1] > 0.0);
    assert!(u.ground[3] > 0.0, "the map decodes to light");

    let mut star_sky = dark;
    star_sky.night.stars = 1.0;
    star_sky.night.seed = 7;
    let mut a = SkyCache::default();
    let mut b = SkyCache::default();
    let _ = apply(&mut a, &star_sky);
    let _ = apply(&mut b, &star_sky);
    let stars = a.source_map().unwrap();
    assert_eq!(stars.texels(), b.source_map().unwrap().texels(), "the same seed gives the same stars");
    let lit = stars.texels().iter().filter(|t| luminance(**t) > 1.0e-5).count();
    assert!(lit > 2_000 && lit < 40_000, "{lit} texels hold a star");
    assert!(stars.max_value() > 0.01, "the brightest star: {}", stars.max_value());
    let lower = &stars.texels()[stars.texels().len() / 2..];
    assert!(lower.iter().all(|t| luminance(*t) == 0.0), "no stars below the horizon");

    star_sky.night.seed = 8;
    let mut c = SkyCache::default();
    let _ = apply(&mut c, &star_sky);
    assert_ne!(stars.texels(), c.source_map().unwrap().texels(), "another seed gives other stars");
}

// Issue #105: the night layers are part of the build key (moon moves, lux with a moon).
#[test]
fn issue_105_night_settings_rebuild_the_sky_when_they_change() {
    let mut cache = SkyCache::default();
    let mut sky = moonlit(-8.0, 50.0);
    let _ = apply(&mut cache, &sky);
    let rev = cache.source_revision();
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev);

    sky.moon.dir = dir_from_el_az(50.05, 140.0);
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev, "a moon move under 0.1 degrees keeps the sky");
    sky.moon.dir = dir_from_el_az(51.0, 140.0);
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 1);
    sky.moon.illuminance_lux = 0.03;
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 2);
    // With a night layer the sky is not a multiple of the sun's: a sun lux change rebuilds.
    sky.sun_illuminance_lux = 50_000.0;
    let u = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 3);
    let mut fresh = SkyCache::default();
    assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&apply(&mut fresh, &sky)));
    sky.night.stars = 2.0;
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 4);
    // The star yaw and seed do not matter without stars.
    sky.night.stars = 0.0;
    let _ = apply(&mut cache, &sky);
    let rev = cache.source_revision();
    sky.night.star_yaw = 1.0;
    sky.night.seed = 99;
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev);
}

// Issue #105: setting the environment map or backdrop that is already set is free, so an
// application can hand the session's assets over every frame.
#[test]
fn issue_105_setting_the_same_sky_assets_again_is_free() {
    let map = EnvironmentMap::new(8, 4, vec![[10.0, 20.0, 30.0]; 32]).unwrap();
    let prepared = Arc::new(map.prepare());
    let backdrop = Arc::new(Backdrop::new(8, 4, vec![200u8; 8 * 4 * 4], -0.05, 0.3).unwrap());
    let mut cache = SkyCache::default();
    let sky = SkySettings { enabled: true, model: SkyModel::Map, ..SkySettings::default() };
    cache.set_map(Some(Arc::clone(&prepared)));
    cache.set_backdrop(Some(Arc::clone(&backdrop)));
    let _ = apply(&mut cache, &sky);
    let upload = cache.frame().unwrap().upload;
    for _ in 0..3 {
        cache.set_map(Some(Arc::clone(&prepared)));
        cache.set_backdrop(Some(Arc::clone(&backdrop)));
        let _ = apply(&mut cache, &sky);
        assert_eq!(cache.frame().unwrap().upload, upload, "nothing to upload again");
    }
    cache.set_backdrop(None);
    let _ = apply(&mut cache, &sky);
    assert_ne!(cache.frame().unwrap().upload, upload, "removing the backdrop uploads the bare map");
}

fn cloudy(model: SkyModel, coverage: f32) -> SkySettings {
    let mut sky = physical_sky(40.0);
    sky.model = model;
    sky.clouds.coverage = coverage;
    sky
}

/// Luminance spread (max / min) of the sky map along the half ring 50 degrees up, away from the sun.
fn ring_contrast(cache: &SkyCache) -> f32 {
    let map = cache.source_map().unwrap();
    let mut lo = f32::MAX;
    let mut hi = 0.0f32;
    for az in (90..270).step_by(2) {
        let l = luminance(map.sample_bilinear(dir_from_el_az(50.0, az as f32)));
        lo = lo.min(l);
        hi = hi.max(l);
    }
    hi / lo.max(1.0e-9)
}

// Issue #106: the physical sky models have a cloud layer, baked into the sky source.
#[test]
fn issue_106_clouds_are_baked_into_the_physical_sky_source() {
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        let mut clear = SkyCache::default();
        let u_clear = apply(&mut clear, &cloudy(model, 0.0));
        let mut cache = SkyCache::default();
        let u = apply(&mut cache, &cloudy(model, 0.55));
        let (a, b) = (clear.source_map().unwrap(), cache.source_map().unwrap());
        assert_ne!(a.texels(), b.texels(), "{model:?}: clouds change the sky");
        let half = a.texels().len() / 2;
        assert_eq!(&a.texels()[half..], &b.texels()[half..], "{model:?}: the ground half is the same");
        assert!(b.texels().iter().all(|t| t.iter().all(|v| v.is_finite() && *v >= 0.0)));
        // Away from the sun the clear sky is smooth; clouds give it structure.
        let (smooth, patchy) = (ring_contrast(&clear), ring_contrast(&cache));
        assert!(patchy > 1.5 * smooth && patchy > 2.0, "{model:?}: contrast {patchy} against {smooth}");
        // Indirect light sees the clouds too.
        assert_ne!(u.sky_sh, u_clear.sky_sh, "{model:?}");
    }
}

// Issue #106: a layer with no coverage leaves the frame bit-identical, whatever its other values.
#[test]
fn issue_106_no_coverage_is_the_cloudless_sky() {
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        let mut sky = cloudy(model, 0.0);
        sky.clouds.scale = 3.0;
        sky.clouds.drift = [5.0, 2.0];
        sky.clouds.seed = 9;
        let mut a = SkyCache::default();
        let mut b = SkyCache::default();
        let mut plain = physical_sky(40.0);
        plain.model = model;
        let ua = apply(&mut a, &sky);
        let ub = apply(&mut b, &plain);
        assert_eq!(bytemuck::bytes_of(&ua), bytemuck::bytes_of(&ub), "{model:?}");
        assert_eq!(a.source_map().unwrap().texels(), b.source_map().unwrap().texels(), "{model:?}");
    }
}

// Issue #106: the layer is part of the build key; drift is rounded so a slow drift does not
// rebuild every frame.
#[test]
fn issue_106_cloud_changes_rebuild_once_and_small_drift_does_not() {
    let mut cache = SkyCache::default();
    let mut sky = cloudy(SkyModel::Physical, 0.5);
    let _ = apply(&mut cache, &sky);
    let rev = cache.source_revision();
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev);

    sky.clouds.coverage = 0.7;
    let _ = apply(&mut cache, &sky);
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 1, "a coverage change rebuilds once");

    let quantum = crate::clouds::CLOUD_DRIFT_QUANTUM;
    sky.clouds.drift = [0.3 * quantum, 0.0];
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 1, "drift under half a step keeps the baked sky");
    sky.clouds.drift = [1.2 * quantum, 0.0];
    let _ = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 2, "a whole step rebuilds");

    // Sun lux still only rescales: the clouds are lit by the same sun.
    sky.sun_illuminance_lux = 20_000.0;
    let rescaled = apply(&mut cache, &sky);
    assert_eq!(cache.source_revision(), rev + 2);
    let fresh = apply(&mut SkyCache::default(), &sky);
    for k in 0..9 {
        for c in 0..3 {
            let (x, y) = (rescaled.sky_sh[k][c], fresh.sky_sh[k][c]);
            assert!((x - y).abs() <= y.abs() * 1.0e-4 + 1.0e-4, "sh[{k}][{c}]: {x} vs {y}");
        }
    }
}

// Issue #106: the direct light dims when a cloud is in front of it, per frame and smoothly.
#[test]
fn issue_106_a_cloud_in_front_of_the_sun_dims_it() {
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        let mut sky = cloudy(model, 0.5);
        // Find a clear and a clouded sun direction on one ring.
        let mut clear_az = None;
        let mut cloud_az = None;
        for az in 0..360 {
            let d = dir_from_el_az(40.0, az as f32);
            match crate::clouds::light_shade(&sky.clouds, d) {
                s if s == 1.0 && clear_az.is_none() => clear_az = Some(az as f32),
                s if s < 0.3 && cloud_az.is_none() => cloud_az = Some(az as f32),
                _ => {}
            }
        }
        let (clear_az, cloud_az) = (clear_az.expect("a clear direction"), cloud_az.expect("a clouded direction"));
        let frame = |sky: &SkySettings| -> (f32, [f32; 3]) {
            let u = apply(&mut SkyCache::default(), sky);
            (u.sun_radiance[3], [u.sun_radiance[0], u.sun_radiance[1], u.sun_radiance[2]])
        };
        sky.sun_dir = dir_from_el_az(40.0, clear_az);
        let (open_lux, open_rad) = frame(&sky);
        sky.sun_dir = dir_from_el_az(40.0, cloud_az);
        let (shaded_lux, shaded_rad) = frame(&sky);
        assert!(open_lux > 10_000.0, "{model:?}: open sun {open_lux}");
        assert!(shaded_lux < 0.3 * open_lux, "{model:?}: clouded sun {shaded_lux} against {open_lux}");
        assert!(shaded_rad[1] < 0.3 * open_rad[1], "{model:?}: the disc dims with the light");
        // With shade_sun off the sun stays at full strength behind the cloud.
        sky.clouds.shade_sun = false;
        let (unshaded, _) = frame(&sky);
        assert!((unshaded / open_lux - 1.0).abs() < 0.05, "{model:?}: {unshaded} against {open_lux}");
    }
}

// Issue #105/#106 follow-up: the CPU reference's sun (`ref_sun_from_settings`) is the direct light
// the renderer writes: the moon in the slot after sunset, and the cloud-dimmed sun or moon.

/// The direct light the renderer wrote for `sky`, as the reference reads it, against what
/// `ref_sun_from_settings` says. Returns the reference's sun.
fn assert_reference_sun_matches(sky: &SkySettings, what: &str) -> Option<crate::reference::RefSun> {
    let mut cache = SkyCache::default();
    let _ = apply(&mut cache, sky);
    let renderer = crate::reference::ref_sun_from_sky_frame(&cache.last_info().expect("a frame"));
    let reference = crate::reference::ref_sun_from_settings(sky);
    match (renderer, reference) {
        (None, None) => {}
        (Some(r), Some(c)) => {
            for k in 0..3 {
                assert!((r.dir_root[k] - c.dir_root[k]).abs() < 1.0e-5, "{what}: direction {r:?} against {c:?}");
                let (a, b) = (r.radiance[k], c.radiance[k]);
                assert!((a - b).abs() <= 1.0e-4 * a.abs().max(b.abs()), "{what}: radiance {r:?} against {c:?}");
            }
            assert!((r.angular_radius - c.angular_radius).abs() < 1.0e-6, "{what}: radius {r:?} against {c:?}");
        }
        (r, c) => panic!("{what}: the renderer's sun is {r:?}, the reference's is {c:?}"),
    }
    reference
}

#[test]
fn reference_sun_matches_the_renderer_by_day() {
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        for el in [10.0, 35.0, 80.0] {
            let mut sky = physical_sky(el);
            sky.model = model;
            let sun = assert_reference_sun_matches(&sky, &format!("{model:?} {el} degrees"));
            assert!(sun.is_some_and(|s| s.radiance[1] > 0.0), "{model:?} {el}: a daytime sun");
        }
    }
}

#[test]
fn reference_sun_matches_the_renderer_under_clouds() {
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        for coverage in [0.0, 0.5, 1.0] {
            let mut dimmed = 0;
            let mut clear = None;
            let mut darkest = f32::MAX;
            for az in (0..360).step_by(15) {
                let mut sky = cloudy(model, coverage);
                sky.sun_dir = dir_from_el_az(40.0, az as f32);
                let what = format!("{model:?} coverage {coverage} azimuth {az}");
                let sun =
                    assert_reference_sun_matches(&sky, &what).expect("the sun is up and the clouds let some through");
                let shade = crate::clouds::light_shade(&sky.clouds, sky.sun_dir);
                darkest = darkest.min(shade);
                let mut open = sky;
                open.clouds.shade_sun = false;
                let full = crate::reference::ref_sun_from_settings(&open).unwrap();
                let ratio = sun.radiance[1] / full.radiance[1];
                assert!((ratio - shade).abs() < 1.0e-4, "{what}: the reference sun is dimmed by {ratio}, not {shade}");
                if shade < 0.999 {
                    dimmed += 1;
                } else {
                    clear = Some(az);
                }
            }
            match coverage {
                0.0 => assert_eq!(dimmed, 0, "{model:?}: no coverage, no dimming"),
                1.0 => assert!(darkest < 0.3, "{model:?}: an overcast sky dims the sun to {darkest}"),
                _ => assert!(dimmed > 0 && clear.is_some(), "{model:?}: half cover dims some directions ({dimmed})"),
            }
        }
    }
}

#[test]
fn reference_sun_matches_the_renderer_in_twilight() {
    for el in [8.0, 2.0, 0.8, 0.5, -0.5, -4.0, -8.0] {
        let sky = physical_sky(el);
        let sun = assert_reference_sun_matches(&sky, &format!("twilight {el} degrees"));
        assert_eq!(sun.is_some(), el > 0.6, "{el}: the sun is the direct light only above z = 0.01 (0.573 degrees)");
    }
}

#[test]
fn reference_sun_matches_the_renderer_at_night_with_a_moon() {
    // The moon takes the slot once the sun is down ...
    for (sun_el, moon_el) in [(-8.0, 50.0), (-40.0, 20.0), (-1.0, 70.0)] {
        let sky = moonlit(sun_el, moon_el);
        let moon = assert_reference_sun_matches(&sky, &format!("moon {moon_el}, sun {sun_el}")).expect("moonlight");
        let want = dir_from_el_az(moon_el, 140.0);
        for k in 0..3 {
            assert!((moon.dir_root[k] - want[k]).abs() < 1.0e-5, "the reference sun is the moon: {moon:?}");
        }
        assert!((moon.angular_radius - 0.0045).abs() < 1.0e-6, "{moon:?}");
    }
    // ... and the moon under a cloud is dimmed like the sun is.
    let mut clouded = moonlit(-8.0, 50.0);
    clouded.clouds.coverage = 1.0;
    let mut dimmed = 0;
    for az in (0..360).step_by(20) {
        clouded.moon.dir = dir_from_el_az(50.0, az as f32);
        let moon = assert_reference_sun_matches(&clouded, &format!("clouded moon, azimuth {az}"));
        let open =
            SkySettings { clouds: manifold_core::world::CloudLayer { shade_sun: false, ..clouded.clouds }, ..clouded };
        if let (Some(m), Some(o)) = (moon, crate::reference::ref_sun_from_settings(&open)) {
            dimmed += usize::from(m.radiance[1] < 0.9 * o.radiance[1]);
        }
    }
    assert!(dimmed > 0, "some moon directions lie behind cloud");
    // A moon that is off, or below the horizon, leaves no direct light; by day the sun wins.
    let mut off = moonlit(-8.0, 50.0);
    off.moon.enabled = false;
    assert!(assert_reference_sun_matches(&off, "moon off").is_none());
    assert!(assert_reference_sun_matches(&moonlit(-8.0, -10.0), "moon below the horizon").is_none());
    let day = assert_reference_sun_matches(&moonlit(35.0, 50.0), "sun and moon up").unwrap();
    let sun_only = assert_reference_sun_matches(&physical_sky(35.0), "sun").unwrap();
    assert_eq!(day.dir_root, sun_only.dir_root);
}

// The reference sun and the renderer's direct light also agree where the renderer's own rules
// differ from a plain reading of the settings: the sun height at which the moon takes over and
// the shaders drop the sun, the clamp of the angular radius, and settings that are not usable.

#[test]
fn reference_sun_hands_over_to_the_moon_at_the_renderers_sun_height() {
    // `environment.rs`: the moon takes the slot when the sun's z is at or below 0.01, which is a
    // sun 0.573 degrees up; the sun itself is the light just above it.
    let low = 0.5f32.to_radians().sin();
    assert!(low < crate::environment::DIRECT_LIGHT_MIN_Z, "0.5 degrees is inside the band");
    for sun_el in [0.3, 0.5] {
        let moon = assert_reference_sun_matches(&moonlit(sun_el, 50.0), &format!("moon, sun at {sun_el} degrees"))
            .expect("moonlight");
        let want = dir_from_el_az(50.0, 140.0);
        for k in 0..3 {
            assert!((moon.dir_root[k] - want[k]).abs() < 1.0e-5, "{sun_el}: the light is the moon: {moon:?}");
        }
    }
    let sun = assert_reference_sun_matches(&moonlit(0.7, 50.0), "moon, sun at 0.7 degrees").expect("the sun");
    assert!((sun.dir_root[2] - 0.7f32.to_radians().sin()).abs() < 1.0e-5, "the sun above the band: {sun:?}");
}

#[test]
fn reference_sun_drops_a_sun_the_shaders_drop() {
    // A sun with z in (0, 0.01] and no moon: the uniforms carry it, the light shaders do not use it.
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        for el in [0.3, 0.5] {
            let mut sky = physical_sky(el);
            sky.model = model;
            let mut cache = SkyCache::default();
            let u = apply(&mut cache, &sky);
            assert!(u.sun_dir_radius[2] > 0.0 && u.sun_dir_radius[2] <= 0.01, "{model:?} {el}: {:?}", u.sun_dir_radius);
            let sun = assert_reference_sun_matches(&sky, &format!("{model:?} sun at {el} degrees"));
            assert!(sun.is_none(), "{model:?} {el}: the reference lights with a sun the shaders drop: {sun:?}");
        }
        let mut sky = physical_sky(0.8);
        sky.model = model;
        assert!(assert_reference_sun_matches(&sky, "just above the band").is_some());
    }
}

#[test]
fn reference_sun_uses_the_renderers_radius_clamps() {
    // Physical shading clamps to [1e-4, 0.2] (non-finite: 0.00465); the gradient sun block to
    // [1e-4, 0.5] (non-positive or non-finite: 0.00465).
    let cases = [
        (SkyModel::Physical, 0.15, 0.15),
        (SkyModel::Physical, 0.5, 0.2),
        (SkyModel::Physical, -1.0, 1.0e-4),
        (SkyModel::Physical, f32::NAN, 0.00465),
        (SkyModel::Gradient, 0.15, 0.15),
        (SkyModel::Gradient, 0.3, 0.3),
        (SkyModel::Gradient, 0.9, 0.5),
        (SkyModel::Gradient, -1.0, 0.00465),
        (SkyModel::Gradient, f32::NAN, 0.00465),
    ];
    for (model, radius, want) in cases {
        let mut sky = physical_sky(40.0);
        sky.model = model;
        sky.sun_angular_radius = radius;
        let sun = assert_reference_sun_matches(&sky, &format!("{model:?} radius {radius}")).expect("a sun");
        assert!((sun.angular_radius - want).abs() <= 1.0e-6, "{model:?} radius {radius}: {}", sun.angular_radius);
    }
    // The moon's radius too (the moon is clamped like the sun).
    let mut moon = moonlit(-10.0, 50.0);
    moon.moon.angular_radius = 0.15;
    let light = assert_reference_sun_matches(&moon, "wide moon").expect("moonlight");
    assert!((light.angular_radius - 0.15).abs() <= 1.0e-6, "{}", light.angular_radius);
}

#[test]
fn reference_sun_substitutes_the_defaults_the_renderer_does() {
    // A negative or non-finite lux is the default lux in the renderer, not "no sun"; zero is off.
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        for lux in [-5.0, f32::NAN, f32::INFINITY] {
            let mut sky = physical_sky(40.0);
            sky.model = model;
            sky.sun_illuminance_lux = lux;
            let sun = assert_reference_sun_matches(&sky, &format!("{model:?} lux {lux}"));
            assert!(sun.is_some_and(|s| s.illuminance() > 10_000.0), "{model:?} lux {lux}: {sun:?}");
        }
        let mut off = physical_sky(40.0);
        off.model = model;
        off.sun_illuminance_lux = 0.0;
        assert!(assert_reference_sun_matches(&off, "zero lux").is_none());
    }
    // A zero or non-finite sun direction: the physical model takes the default direction, the
    // gradient sun block straight up (non-finite: the default direction).
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        for dir in [[0.0; 3], [f32::NAN, 0.0, 1.0]] {
            let mut sky = physical_sky(40.0);
            sky.model = model;
            sky.sun_dir = dir;
            let _ = assert_reference_sun_matches(&sky, &format!("{model:?} sun_dir {dir:?}"));
        }
    }
}
