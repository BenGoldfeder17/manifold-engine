//! Issue #107: the physical twilight sky lit the land violet and dimmed about 20 times between a
//! sun elevation of -8 and -10 degrees.
//!
//! CPU tests of the atmosphere model: the colour and level of the light the twilight sky puts on
//! the ground, against the real clear-sky twilight curve, and a pin on the daytime sky the fix
//! must not move.

use manifold_render::atmosphere::{Atmosphere, AtmosphereParams, SkyViewLut};

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

/// Sky for a sun of 100,000 lux at `el_deg`, default (clear) atmosphere.
fn sky_at(atm: &Atmosphere, el_deg: f32) -> SkyViewLut {
    atm.sky_view(dir_from_el_az(el_deg, 0.0), atm.toa_illuminance(100_000.0))
}

fn ground_lux(atm: &Atmosphere, el_deg: f32) -> f32 {
    luminance(sky_at(atm, el_deg).horizontal_illuminance())
}

#[test]
fn twilight_light_is_blue_not_violet() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    for el in [-5.0f32, -6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0] {
        let sky = sky_at(&atm, el);
        // The light on the ground: blue strongest, red weakest (violet has red above green).
        let e = sky.horizontal_illuminance();
        assert!(e[2] > e[1] && e[1] > e[0], "sun {el}: ground light {e:?} must be blue > green > red");
        let (r, g) = (e[0] / e[2], e[1] / e[2]);
        assert!((0.25..0.60).contains(&r), "sun {el}: red/blue {r}");
        assert!((0.30..0.65).contains(&g), "sun {el}: green/blue {g}");
        // Overhead the sky is a clear blue.
        let z = sky.radiance([0.0, 0.0, 1.0]);
        assert!(z[2] > z[1] && z[1] > z[0], "sun {el}: zenith {z:?} must be blue > green > red");
    }
    // The reported case (-8 degrees) lit the land 1.2 : 0.84 : 1.9.
    let e = sky_at(&atm, -8.0).horizontal_illuminance();
    assert!(e[1] / e[0] > 1.0, "green {} must not fall below red {}", e[1], e[0]);
}

#[test]
fn twilight_dims_gradually() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    let lux: Vec<(f32, f32)> = (0..=18).map(|d| (-(d as f32), ground_lux(&atm, -(d as f32)))).collect();
    for pair in lux.windows(2) {
        let ((el0, e0), (el1, e1)) = (pair[0], pair[1]);
        assert!(e1 < e0, "illuminance must fall from {el0} ({e0}) to {el1} ({e1})");
        // Real clear-sky twilight falls about 2.5 to 3 times per degree past -4 degrees; a step
        // of the old lookup table fell 4 to 6 times in one degree and barely at all in the next.
        if (-13.0..=-3.0).contains(&el1) {
            let ratio = e0 / e1;
            assert!((1.6..3.9).contains(&ratio), "{el0} -> {el1}: fell {ratio} times ({e0} -> {e1})");
        }
    }
    let at = |el: f32| lux.iter().find(|(e, _)| *e == el).unwrap().1;
    let fall = at(-8.0) / at(-10.0);
    assert!((4.0..12.0).contains(&fall), "-8 -> -10 degrees fell {fall} times (reported: about 20)");
}

#[test]
fn twilight_levels_match_the_real_sky() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    // Standard clear-sky values: end of civil twilight 3.4 lux, end of nautical twilight 0.008 lux.
    for (el, real, factor) in [
        (-6.0f32, 3.4f32, 2.0f32),
        (-8.0, 0.4, 2.5),
        (-10.0, 0.056, 2.5),
        (-12.0, 0.008, 2.5),
    ] {
        let e = ground_lux(&atm, el);
        assert!(e > real / factor && e < real * factor, "sun {el}: {e} lux, the real sky gives about {real}");
    }
}

#[test]
fn daytime_sky_is_unchanged() {
    // Sky illuminance on the ground and zenith luminance of the model before issue #107.
    let before = [
        (60.0f32, 18_141.4f32, 4_212.0f32),
        (35.0, 14_741.3, 1_874.8),
        (20.0, 10_859.4, 1_237.4),
        (10.0, 6_609.9, 803.5),
        (5.0, 3_715.8, 515.0),
    ];
    let atm = Atmosphere::new(AtmosphereParams::default());
    for (el, e_before, zen_before) in before {
        let sky = sky_at(&atm, el);
        let e = luminance(sky.horizontal_illuminance());
        let zen = luminance(sky.radiance([0.0, 0.0, 1.0]));
        assert!((e / e_before - 1.0).abs() < 0.03, "sun {el}: sky illuminance {e} vs {e_before}");
        assert!((zen / zen_before - 1.0).abs() < 0.03, "sun {el}: zenith luminance {zen} vs {zen_before}");
    }
}

/// The table behind these tests: `cargo test -p manifold-render --test issues issue_107_twilight --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn print_twilight_table() {
    let t0 = std::time::Instant::now();
    let atm = Atmosphere::new(AtmosphereParams::default());
    println!("Atmosphere::new: {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
    for el in [
        60.0f32, 35.0, 20.0, 10.0, 5.0, 2.0, 0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0, -16.0, -18.0,
    ] {
        let sky = sky_at(&atm, el);
        let e = sky.horizontal_illuminance();
        let zen = sky.radiance([0.0, 0.0, 1.0]);
        println!(
            "sun {el:6.1}: sky light {:12.5} lux, r:g:b = {:.3} : {:.3} : 1 | zenith {:.4e} cd/m2, r:g:b = {:.2} : {:.2} : 1",
            luminance(e),
            e[0] / e[2],
            e[1] / e[2],
            luminance(zen),
            zen[0] / zen[2],
            zen[1] / zen[2],
        );
    }
}
