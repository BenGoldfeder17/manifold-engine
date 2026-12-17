//! Review of issue #107: what averaging ozone over each channel's band did to the colour of the
//! low sun and of the sky around it at sunset.
//!
//! The red channel now absorbs as the mean of 680, 640 and 600 nm instead of 680 nm alone, so a
//! long sunset path takes out more red than it used to. These tests compare the direct sun with
//! the one the old single coefficients give over the same path (the Rayleigh, Mie and ozone column
//! are unchanged), bound the change, and pin the new colours so a later change is seen.
//!
//! The size of the change is what the Chappuis band predicts: over ten air masses (a sun about
//! 5 degrees up) ozone passes roughly 0.67 at 600 nm, 0.75 at 640 nm and 0.85 at 680 nm, so the
//! mean over the red band is about 11 % below the 680 nm value alone.

use super::*;

/// Ozone absorption of the model before #107: one coefficient per channel (680, 550, 440 nm).
const OZONE_BEFORE_107: [f64; 3] = [0.650e-3, 1.881e-3, 0.085e-3];

/// Direct sun r:g:b over green at elevation `el_deg`: (now, with the coefficients before #107).
fn sun_colour(atm: &Atmosphere, el_deg: f64) -> ([f64; 3], [f64; 3]) {
    let mu = el_deg.to_radians().sin();
    let (t, n) = atm.transmittance_parts(R_GROUND + f64::from(VIEW_ALTITUDE_KM), mu);
    let now_oz = ozone_transmittance(n);
    let now = [t[0] * now_oz[0], t[1] * now_oz[1], t[2] * now_oz[2]];
    let old = [0, 1, 2].map(|c| t[c] * (-OZONE_BEFORE_107[c] * n).exp());
    (now.map(|v| v / now[1]), old.map(|v| v / old[1]))
}

/// Sky radiance r:g:b over green 3 degrees beside a sun at `el_deg` (and at its height).
fn sky_beside_sun(atm: &Atmosphere, el_deg: f32) -> [f32; 3] {
    let dir = |el: f32, az: f32| {
        let (e, a) = (el.to_radians(), az.to_radians());
        [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
    };
    let lut = atm.sky_view(dir(el_deg, 0.0), atm.toa_illuminance(100_000.0));
    let c = lut.radiance(dir(el_deg, 3.0));
    [c[0] / c[1], 1.0, c[2] / c[1]]
}

#[test]
fn issue_107_low_sun_is_a_little_less_red_and_still_orange() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    // Sun elevation, red over green now (measured), and how much lower red is than before #107.
    for (el, red_now, red_loss_now) in [
        (90.0, 1.066, 0.016),
        (30.0, 1.136, 0.031),
        (10.0, 1.426, 0.079),
        (5.0, 1.908, 0.121),
        (2.0, 3.251, 0.155),
    ] {
        let (now, old) = sun_colour(&atm, el);
        let red_loss = 1.0 - now[0] / old[0];
        eprintln!(
            "sun {el:4.1} deg: r:g:b now {:.3} : 1 : {:.3}, before #107 {:.3} : 1 : {:.3}, red {:.1} % lower",
            now[0],
            now[2],
            old[0],
            old[2],
            100.0 * red_loss
        );
        assert!((now[0] / red_now - 1.0).abs() < 0.02, "sun {el}: red over green {} (pinned {red_now})", now[0]);
        assert!((red_loss - red_loss_now).abs() < 0.01, "sun {el}: red {red_loss} lower (pinned {red_loss_now})");
        // Never more than the band average predicts (about 11 % at 5 degrees, see above).
        assert!((0.0..0.17).contains(&red_loss), "sun {el}: red {red_loss} lower");
        // Blue against green is unchanged: the green band's mean is the old green coefficient.
        assert!((now[2] / old[2] - 1.0).abs() < 0.005, "sun {el}: blue {now:?} against {old:?}");
    }
    // A low sun is still orange: red well above green, blue well below.
    for el in [2.0, 5.0] {
        let (now, _) = sun_colour(&atm, el);
        assert!(now[0] > 1.8 && now[2] < 0.3, "sun {el}: r:g:b {now:?}");
    }
}

#[test]
fn issue_107_sunset_sky_colour_is_pinned() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    // Measured with the model of #107: red over green and blue over green beside the sun.
    for (el, r, b) in [
        (30.0f32, 1.103f32, 0.840f32),
        (10.0, 1.386, 0.529),
        (5.0, 1.853, 0.289),
        (2.0, 3.105, 0.118),
    ] {
        let c = sky_beside_sun(&atm, el);
        eprintln!("sun {el:4.1} deg: sky beside it r:g:b {:.3} : 1 : {:.3}", c[0], c[2]);
        assert!((c[0] / r - 1.0).abs() < 0.03 && (c[2] / b - 1.0).abs() < 0.03, "sun {el}: {c:?}");
    }
}
