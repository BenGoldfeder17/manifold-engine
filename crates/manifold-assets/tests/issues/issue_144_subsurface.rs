//! Issue #144: the subsurface class is shaded. These check the response the shaders and the
//! reference integrator use (`SubsurfaceClass::diffuse_response`): it keeps the energy of the
//! Lambert lobe, is 0 at grazing light, is flatter than the cosine, scatters red furthest on skin,
//! and its band-1 factor matches the integral it stands for.

use manifold_assets::mesh_material::{GpuMeshMaterial, MeshMaterial, SubsurfaceClass};

const CLASSES: [SubsurfaceClass; 3] = [SubsurfaceClass::Skin, SubsurfaceClass::Wax, SubsurfaceClass::Marble];

/// `2 * integral_0^1 g(x) x^k dx` by the midpoint rule (the hemisphere integral over pi of a
/// function of the cosine, times `cos^k`).
fn hemi(g: impl Fn(f32) -> [f32; 3], k: i32) -> [f64; 3] {
    let n = 200_000;
    let mut acc = [0.0f64; 3];
    for i in 0..n {
        let x = (i as f64 + 0.5) / n as f64;
        let r = g(x as f32);
        for c in 0..3 {
            acc[c] += f64::from(r[c]) * x.powi(k);
        }
    }
    acc.map(|a| 2.0 * a / n as f64)
}

#[test]
fn none_is_lambert() {
    for x in [0.0f32, 0.1, 0.5, 0.9, 1.0] {
        assert_eq!(SubsurfaceClass::None.diffuse_response(x), [x; 3]);
        assert_eq!(SubsurfaceClass::None.diffuse_ratio(x), [1.0; 3]);
    }
    assert_eq!(SubsurfaceClass::None.irradiance_band1(), [1.0; 3]);
    assert_eq!(SubsurfaceClass::None.scatter_wrap(), None);
}

#[test]
fn every_class_keeps_the_energy_of_the_lambert_lobe() {
    let lambert = hemi(|x| [x; 3], 0);
    for class in CLASSES {
        let e = hemi(|x| class.diffuse_response(x), 0);
        for c in 0..3 {
            assert!((e[c] - lambert[c]).abs() < 1.0e-4, "{class:?} channel {c}: {} vs {}", e[c], lambert[c]);
        }
    }
}

#[test]
fn the_response_is_zero_at_grazing_light_and_flatter_than_the_cosine() {
    for class in CLASSES {
        assert_eq!(class.diffuse_response(0.0), [0.0; 3], "{class:?}: no light past the terminator");
        assert_eq!(class.diffuse_response(-0.5), [0.0; 3], "{class:?}: clamped below 0");
        let grazing = class.diffuse_response(0.15);
        let head_on = class.diffuse_response(1.0);
        for c in 0..3 {
            assert!(grazing[c] > 0.15, "{class:?} channel {c}: brighter than Lambert near the terminator");
            assert!(head_on[c] < 1.0, "{class:?} channel {c}: dimmer than Lambert facing the light");
        }
        let mut prev = [0.0f32; 3];
        for i in 1..=100 {
            let r = class.diffuse_response(i as f32 / 100.0);
            for c in 0..3 {
                assert!(r[c] > prev[c], "{class:?} channel {c}: rises with the cosine");
                let ratio = class.diffuse_ratio(i as f32 / 100.0)[c];
                assert!((ratio * (i as f32 / 100.0) - r[c]).abs() < 1.0e-5, "ratio = response / cos");
            }
            prev = r;
        }
    }
}

#[test]
fn skin_carries_red_furthest_toward_the_terminator() {
    let near = SubsurfaceClass::Skin.diffuse_response(0.1);
    assert!(near[0] > near[1] && near[1] > near[2], "red, then green, then blue near the terminator: {near:?}");
    let head_on = SubsurfaceClass::Skin.diffuse_response(1.0);
    assert!(head_on[0] < head_on[1], "red is spread away from the lit centre: {head_on:?}");
    let marble = SubsurfaceClass::Marble.diffuse_response(0.1);
    assert!((marble[0] - marble[2]).abs() < 0.2 * marble[0], "marble is nearly neutral: {marble:?}");
}

#[test]
fn the_band1_factor_is_the_first_moment_of_the_response() {
    // Lambert's band-1 weight is 2 * integral x^2 dx = 2/3 of its band 0; the class's is the same
    // moment of its response.
    for class in CLASSES {
        let m1 = hemi(|x| class.diffuse_response(x), 1);
        let band1 = class.irradiance_band1();
        for c in 0..3 {
            let expect = m1[c] / (2.0 / 3.0);
            assert!((f64::from(band1[c]) - expect).abs() < 1.0e-4, "{class:?} channel {c}: {} vs {expect}", band1[c]);
            assert!(band1[c] > 0.0 && band1[c] < 1.0, "softer than Lambert");
        }
    }
}

#[test]
fn the_class_round_trips_through_the_gpu_record() {
    for class in [
        SubsurfaceClass::None,
        SubsurfaceClass::Skin,
        SubsurfaceClass::Wax,
        SubsurfaceClass::Marble,
    ] {
        let m = MeshMaterial { subsurface: class, ..MeshMaterial::default() };
        let gpu: GpuMeshMaterial = m.to_gpu(|w| w);
        assert_eq!(SubsurfaceClass::from_gpu_flags(gpu.flags[0]), class);
    }
}
