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
