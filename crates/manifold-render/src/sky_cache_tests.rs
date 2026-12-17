//! CPU tests of `SkyCache` (no GPU): when the physical sky source is rebuilt, rescaled or swapped.

use super::*;
use bytemuck::Zeroable;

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

fn apply(cache: &mut SkyCache, sky: &SkySettings) -> EnvUniforms {
    let mut u = EnvUniforms::zeroed();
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
