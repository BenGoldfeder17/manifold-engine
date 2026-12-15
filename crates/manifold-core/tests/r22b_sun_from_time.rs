use manifold_core::{SkySettings, sun_from_time};
use std::f32::consts::{FRAC_PI_2, PI};

fn elev_deg(d: [f32; 3]) -> f32 {
    d[2].clamp(-1.0, 1.0).asin().to_degrees()
}

fn len3(d: [f32; 3]) -> f32 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[test]
fn equinox_noon_at_the_equator_is_overhead() {
    let d = sun_from_time(0.0, 80.0, 12.0, 0.0);
    assert!((len3(d) - 1.0).abs() < 1.0e-5);
    assert!(elev_deg(d) > 88.5, "equinox noon at equator elev={:.2} deg", elev_deg(d));
}

#[test]
fn solstices_at_45_north() {
    let summer = sun_from_time(45.0, 172.0, 12.0, 0.0);
    assert!((elev_deg(summer) - 68.4).abs() < 1.0, "summer noon elev={:.2}", elev_deg(summer));
    assert!(summer[1] < 0.0 && summer[0].abs() < 0.01, "summer noon should be due south: {summer:?}");

    let winter = sun_from_time(45.0, 355.0, 12.0, 0.0);
    assert!((elev_deg(winter) - 21.6).abs() < 1.0, "winter noon elev={:.2}", elev_deg(winter));
    assert!(winter[1] < 0.0 && winter[0].abs() < 0.01, "winter noon should be due south: {winter:?}");
}

#[test]
fn morning_sun_is_in_the_east() {
    let d = sun_from_time(0.0, 80.0, 6.5, 0.0);
    let el = elev_deg(d);
    assert!((5.0..=10.0).contains(&el), "06:30 equator elev={el:.2}");
    assert!(d[0] > 0.9, "morning sun should be in the east (+x), got {d:?}");
}

#[test]
fn north_yaw_turns_the_compass() {
    let d_pi2 = sun_from_time(45.0, 172.0, 12.0, FRAC_PI_2);
    assert!(d_pi2[0] > 0.3 && d_pi2[1].abs() < 0.01, "north_yaw=pi/2 south should point +x: {d_pi2:?}");

    let d_pi = sun_from_time(45.0, 172.0, 12.0, PI);
    assert!(d_pi[1] > 0.3 && d_pi[0].abs() < 0.01, "north_yaw=pi south should point +y: {d_pi:?}");
}

#[test]
fn night_is_below_the_horizon() {
    let midnight = sun_from_time(45.0, 172.0, 0.0, 0.0);
    assert!(midnight[2] < 0.0, "midnight at 45N should be below horizon: {midnight:?}");

    let south_noon = sun_from_time(-33.9, 355.0, 12.0, 0.0);
    assert!((elev_deg(south_noon) - 79.5).abs() < 1.0, "Sydney summer noon elev={:.2}", elev_deg(south_noon));
    assert!(south_noon[1] > 0.0, "southern hemisphere noon should be to the north (+y): {south_noon:?}");
}

#[test]
fn bad_input_is_safe() {
    let def = SkySettings::default().sun_dir;
    assert_eq!(sun_from_time(f32::NAN, 80.0, 12.0, 0.0), def);
    assert_eq!(sun_from_time(45.0, f32::INFINITY, 12.0, 0.0), def);
    assert_eq!(sun_from_time(45.0, 80.0, f32::NAN, 0.0), def);
    assert_eq!(sun_from_time(45.0, 80.0, 12.0, f32::NEG_INFINITY), def);

    let clamped = sun_from_time(120.0, 172.0, 12.0, 0.0);
    let pole = sun_from_time(90.0, 172.0, 12.0, 0.0);
    assert_eq!(clamped, pole, "latitude 120 must clamp to 90");
    assert!((len3(clamped) - 1.0).abs() < 1.0e-5);
}
