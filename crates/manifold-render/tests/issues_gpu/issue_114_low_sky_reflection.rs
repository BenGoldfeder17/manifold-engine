//! Issue 114: at physical `RayQuality::Low` smooth surfaces under open sky reflect the sky map.

use crate::issue_113_scene::{config, default_sky, floor_pixels, luma, mean_over, scene};
use manifold_core::world::SkySettings;
use manifold_render::test_support::physical_context_or_skip;
use manifold_render::{PhysicalOptions, RayQuality};

const FRAMES: u32 = 40;

fn sky_term(on: bool) -> PhysicalOptions {
    PhysicalOptions { sky_reflection: Some(on), ..PhysicalOptions::default() }
}

fn bits_equal(a: &[[f32; 4]], b: &[[f32; 4]]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
}

#[test]
fn smooth_floor_under_open_sky_reflects_the_sky_at_low() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("smooth_floor_under_open_sky_reflects_the_sky_at_low") else { return };
    let s = scene(default_sky());
    let (off, g) = s.light(&ctx, config(RayQuality::Low, sky_term(false)), s.yard_camera, FRAMES);
    let (on, _) = s.light(&ctx, config(RayQuality::Low, sky_term(true)), s.yard_camera, FRAMES);
    let (default_on, _) = s.light(&ctx, config(RayQuality::Low, PhysicalOptions::default()), s.yard_camera, FRAMES);
    assert!(bits_equal(&default_on.spec, &on.spec), "the sky term is on by default");

    let smooth = floor_pixels(&g, |c| s.is_yard(c) && !s.is_rough_column(c));
    let rough = floor_pixels(&g, |c| s.is_rough_column(c));
    assert!(smooth.len() > 500 && rough.len() > 100, "floor pixels: {} smooth, {} rough", smooth.len(), rough.len());
    let mean_rough = mean_over(&on.albedo_rough, &smooth, |p| p[3]);
    assert!(mean_rough < 0.15, "the smooth floor should be smooth: roughness {mean_rough}");

    // No reflection ray was traced either way; the diffuse light is untouched.
    assert!(on.spec.iter().all(|p| p[3] < 0.0), "Low traces no reflection ray");
    assert!(bits_equal(&on.diff, &off.diff), "the sky term changes specular only");

    // The smooth floor's specular changes with the term: per pixel it now follows the sky map along
    // the mirror direction, which the blurred probe cannot (it has one low-order lobe per cell).
    let changed = smooth.iter().filter(|&&i| on.spec[i].map(f32::to_bits) != off.spec[i].map(f32::to_bits)).count();
    assert!(changed > smooth.len() * 9 / 10, "{changed} of {} smooth pixels changed", smooth.len());

    // The rough floor (roughness 0.8, past where reflections stop) is exactly as before.
    for &i in &rough {
        assert_eq!(on.spec[i].map(f32::to_bits), off.spec[i].map(f32::to_bits), "rough floor pixel {i} changed");
    }

    // The probe's blur mixes the warm, sunlit ground into every direction; the sky map does not, so
    // the smooth floor's specular turns bluer.
    let blue = |t: &[[f32; 4]]| mean_over(t, &smooth, |p| p[2]) / mean_over(t, &smooth, |p| p[0]).max(1.0e-9);
    eprintln!(
        "issue 114: smooth floor specular luminance {} -> {}, blue/red {} -> {}",
        mean_over(&off.spec, &smooth, luma),
        mean_over(&on.spec, &smooth, luma),
        blue(&off.spec),
        blue(&on.spec)
    );
    assert!(blue(&on.spec) > 1.1 * blue(&off.spec), "blue/red {} -> {}", blue(&off.spec), blue(&on.spec));
}

#[test]
fn sky_reflection_follows_the_sky_colour() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("sky_reflection_follows_the_sky_colour") else { return };
    // Two skies with the same horizon and sun, one with a red zenith and one with a blue zenith.
    let sky = |zenith: [f32; 3]| SkySettings { zenith_color: zenith, ..default_sky() };
    let ratio = |zenith: [f32; 3], on: bool| {
        let s = scene(sky(zenith));
        let (lt, g) = s.light(&ctx, config(RayQuality::Low, sky_term(on)), s.yard_camera, FRAMES);
        let smooth = floor_pixels(&g, |c| s.is_yard(c) && !s.is_rough_column(c));
        mean_over(&lt.spec, &smooth, |p| p[0]) / mean_over(&lt.spec, &smooth, |p| p[2]).max(1.0e-9)
    };
    let red_on = ratio([0.58, 0.10, 0.10], true);
    let blue_on = ratio([0.10, 0.10, 0.58], true);
    let red_off = ratio([0.58, 0.10, 0.10], false);
    let blue_off = ratio([0.10, 0.10, 0.58], false);
    eprintln!("issue 114: red/blue of the floor specular: on {red_on} vs {blue_on}, off {red_off} vs {blue_off}");
    assert!(red_on > 1.5 * blue_on, "the reflection follows the zenith colour: {red_on} vs {blue_on}");
    // The floor mirrors the sky low over the horizon, where both skies share the horizon colour:
    // the map resolves that, while the probe's single lobe per cell smears the zenith into it.
    assert!(red_on < 0.9 * red_off, "red zenith: the mirrored horizon band is less red: {red_on} vs {red_off}");
}

#[test]
fn roofed_cells_and_traced_reflections_are_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("roofed_cells_and_traced_reflections_are_unchanged") else { return };
    let s = scene(default_sky());

    // Under a roof: the same smooth floor, no sky lid over the cell, so no sky term.
    let (off, g) = s.light(&ctx, config(RayQuality::Low, sky_term(false)), s.room_camera, 12);
    let (on, _) = s.light(&ctx, config(RayQuality::Low, sky_term(true)), s.room_camera, 12);
    let room_floor = floor_pixels(&g, |c| !s.is_yard(c));
    assert!(room_floor.len() > 500, "room floor pixels: {}", room_floor.len());
    for &i in &room_floor {
        assert_eq!(on.spec[i].map(f32::to_bits), off.spec[i].map(f32::to_bits), "roofed floor pixel {i} changed");
    }

    // With reflection rays traced (High) the term never applies.
    let (h_off, _) = s.light(&ctx, config(RayQuality::High, sky_term(false)), s.yard_camera, 12);
    let (h_on, _) = s.light(&ctx, config(RayQuality::High, sky_term(true)), s.yard_camera, 12);
    assert!(bits_equal(&h_on.spec, &h_off.spec) && bits_equal(&h_on.diff, &h_off.diff), "High changed");

    // Off has no specular environment term at all.
    let (o_off, _) = s.light(&ctx, config(RayQuality::Off, sky_term(false)), s.yard_camera, 4);
    let (o_on, _) = s.light(&ctx, config(RayQuality::Off, sky_term(true)), s.yard_camera, 4);
    assert!(bits_equal(&o_on.spec, &o_off.spec), "Off changed");
}
