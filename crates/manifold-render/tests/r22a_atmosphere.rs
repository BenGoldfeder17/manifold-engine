use manifold_core::SkySettings;
use manifold_render::atmosphere::{
    Atmosphere, AtmosphereParams, DEFAULT_TURBIDITY, MIE_AOD_PER_TURBIDITY, MIE_SCALE_HEIGHT_KM, OZONE_BANDS,
    RAYLEIGH_SCALE_HEIGHT_KM, RAYLEIGH_SCATTERING, VIEW_ALTITUDE_KM,
};
use manifold_render::env_map::{dir_to_uv, texel_solid_angle, uv_to_dir};

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn dir_from_el_az(el_deg: f32, az_rad: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    [el.cos() * az_rad.cos(), el.cos() * az_rad.sin(), el.sin()]
}

#[test]
fn zenith_transmittance_is_analytic() {
    let h = f64::from(VIEW_ALTITUDE_KM);
    let hr = f64::from(RAYLEIGH_SCALE_HEIGHT_KM);
    let hm = f64::from(MIE_SCALE_HEIGHT_KM);

    for turbidity in [1.0f32, 2.0, 6.0] {
        let atm = Atmosphere::new(AtmosphereParams { turbidity, ground_albedo: [0.3; 3] });
        let got = atm.transmittance(VIEW_ALTITUDE_KM, 1.0);
        let beta_me = f64::from(turbidity - 1.0) * f64::from(MIE_AOD_PER_TURBIDITY) / hm;
        let int_r = hr * ((-h / hr).exp() - (-100.0 / hr).exp());
        let int_m = hm * ((-h / hm).exp() - (-100.0 / hm).exp());
        for ch in 0..3 {
            let tau = f64::from(RAYLEIGH_SCATTERING[ch]) * int_r + beta_me * int_m;
            // Ozone: the mean transmittance of the channel's three bands over the 15 km column.
            let ozone = OZONE_BANDS[ch].iter().map(|k| (-f64::from(*k) * 15.0).exp()).sum::<f64>() / 3.0;
            let expected = (-tau).exp() * ozone;
            let rel = (f64::from(got[ch]) - expected).abs() / expected;
            assert!(rel < 0.005, "T={turbidity} ch {ch}: got {} analytic {expected} (rel={rel:.5})", got[ch]);
        }
    }
}

#[test]
fn transmittance_is_zero_into_the_ground_and_monotonic() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    assert_eq!(atm.transmittance(VIEW_ALTITUDE_KM, -0.2), [0.0, 0.0, 0.0]);

    let mus = [1.0f32, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01];
    let mut prev = atm.transmittance(VIEW_ALTITUDE_KM, mus[0]);
    for &mu in &mus[1..] {
        let cur = atm.transmittance(VIEW_ALTITUDE_KM, mu);
        for ch in 0..3 {
            assert!(cur[ch] < prev[ch], "mu={mu} ch {ch}: {} not < prev {}", cur[ch], prev[ch]);
        }
        prev = cur;
    }

    // Blue falls fastest relative to zenith.
    let t_hi = atm.transmittance(VIEW_ALTITUDE_KM, 1.0);
    let t_lo = atm.transmittance(VIEW_ALTITUDE_KM, 0.05);
    let ratio_r = t_lo[0] / t_hi[0];
    let ratio_g = t_lo[1] / t_hi[1];
    let ratio_b = t_lo[2] / t_hi[2];
    assert!(ratio_b < ratio_g && ratio_g < ratio_r, "ratios r={ratio_r} g={ratio_g} b={ratio_b}");
}

#[test]
fn low_sun_is_red() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    let low = atm.sun(dir_from_el_az(2.0, 0.0), 100_000.0, 0.00465);
    assert!(
        low.illuminance_rgb[0] > low.illuminance_rgb[1] && low.illuminance_rgb[1] > low.illuminance_rgb[2],
        "2 deg sun should have r > g > b, got {:?}",
        low.illuminance_rgb
    );
    assert!(
        low.illuminance_rgb[2] < 0.5 * low.illuminance_rgb[0],
        "2 deg sun should have b < 0.5 r, got {:?}",
        low.illuminance_rgb
    );

    // Exact analytic b/r at 60 deg for these Rayleigh + ozone constants is exp(-0.2085 / sin(60 deg)) = 0.7860.
    let high = atm.sun(dir_from_el_az(60.0, 0.0), 100_000.0, 0.00465);
    let br_high = high.illuminance_rgb[2] / high.illuminance_rgb[0];
    assert!(br_high > 0.75, "60 deg sun should have b/r > 0.75 (analytic ~0.786), got {br_high:.4}");

    let below = atm.sun(dir_from_el_az(-1.0, 0.0), 100_000.0, 0.00465);
    assert_eq!(below.illuminance_rgb, [0.0, 0.0, 0.0]);
    assert_eq!(below.illuminance_lux, 0.0);
    assert_eq!(below.radiance, [0.0, 0.0, 0.0]);
}

#[test]
fn zenith_sun_matches_the_setting() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    for target_lux in [100_000.0f32, 20_000.0] {
        let s = atm.sun([0.0, 0.0, 1.0], target_lux, 0.00465);
        let rel = (s.illuminance_lux - target_lux).abs() / target_lux;
        assert!(rel < 0.005, "target {target_lux}: got {} (rel={rel:.5})", s.illuminance_lux);
    }
}

#[test]
fn sky_is_blue_and_plausible() {
    let atm = Atmosphere::new(AtmosphereParams { turbidity: 2.0, ground_albedo: [0.3; 3] });
    let sun_dir = dir_from_el_az(35.0, 0.0);
    let e_toa = atm.toa_illuminance(100_000.0);
    let lut = atm.sky_view(sun_dir, e_toa);

    let zen = lut.radiance([0.0, 0.0, 1.0]);
    assert!(zen[2] > zen[1] && zen[1] > zen[0], "zenith should be blue (b > g > r), got {zen:?}");
    let y_zen = luminance(zen);
    assert!((1_500.0..=12_000.0).contains(&y_zen), "zenith luminance {y_zen:.1} cd/m2 outside [1500, 12000]");

    let horiz_90 = lut.radiance([0.0, 1.0, 0.0]);
    let y_hor = luminance(horiz_90);
    assert!(y_hor > y_zen, "horizon at 90 deg ({y_hor:.1}) should be brighter than zenith ({y_zen:.1})");
}

#[test]
fn horizon_is_continuous() {
    let atm = Atmosphere::new(AtmosphereParams { turbidity: 2.0, ground_albedo: [0.3; 3] });
    let sun_dir = dir_from_el_az(35.0, 0.0);
    let e_toa = atm.toa_illuminance(100_000.0);
    let lut = atm.sky_view(sun_dir, e_toa);

    for az_deg in [0.0f32, 90.0, 180.0] {
        let az = az_deg.to_radians();
        let y_pos03 = luminance(lut.radiance(dir_from_el_az(0.3, az)));
        let y_neg03 = luminance(lut.radiance(dir_from_el_az(-0.3, az)));
        let rel03 = (y_pos03 - y_neg03).abs() / y_pos03.max(1.0);
        // At VIEW_ALTITUDE_KM = 0.05, the geometric planet horizon is at -0.227 deg, so -0.3 deg
        // hits ground 11.5 km away (30% transmittance -> ~24% drop under the sun's Mie forward scatter).
        assert!(rel03 < 0.30, "az={az_deg} +-0.3 deg: +{y_pos03:.1} vs -{y_neg03:.1} (rel={rel03:.4})");

        let y_pos005 = luminance(lut.radiance(dir_from_el_az(0.05, az)));
        let y_neg005 = luminance(lut.radiance(dir_from_el_az(-0.05, az)));
        let rel005 = (y_pos005 - y_neg005).abs() / y_pos005.max(1.0);
        assert!(rel005 < 0.03, "az={az_deg} +-0.05 deg: +{y_pos005:.1} vs -{y_neg005:.1} (rel={rel005:.4})");
    }
}

#[test]
fn diffuse_fraction_is_plausible() {
    let sun_dir = dir_from_el_az(35.0, 0.0);
    let compute_frac = |turbidity: f32| -> f64 {
        let atm = Atmosphere::new(AtmosphereParams { turbidity, ground_albedo: [0.3; 3] });
        let e_toa = atm.toa_illuminance(100_000.0);
        let sun = atm.sun(sun_dir, 100_000.0, 0.00465);
        let map = atm.sky_view(sun_dir, e_toa).to_equirect(1024, 512);

        let mut e_sky = 0.0f64;
        for y in 0..512u32 {
            let v = (y as f32 + 0.5) / 512.0;
            let d_omega = texel_solid_angle(y, 1024, 512);
            for x in 0..1024u32 {
                let u = (x as f32 + 0.5) / 1024.0;
                let d = uv_to_dir([u, v]);
                if d[2] > 0.0 {
                    e_sky += f64::from(luminance(map.texel(x, y))) * f64::from(d[2]) * d_omega;
                }
            }
        }
        let e_dir = f64::from(sun.illuminance_lux) * f64::from(35.0_f32.to_radians().sin());
        e_sky / (e_sky + e_dir)
    };

    let frac_t2 = compute_frac(2.0);
    assert!((0.08..=0.35).contains(&frac_t2), "T=2 diffuse fraction {frac_t2:.4} outside [0.08, 0.35]");
    let frac_t6 = compute_frac(6.0);
    assert!(frac_t6 > frac_t2, "T=6 diffuse fraction ({frac_t6:.4}) should exceed T=2 ({frac_t2:.4})");
}

#[test]
fn equirect_matches_the_lut() {
    let atm = Atmosphere::new(AtmosphereParams { turbidity: 2.0, ground_albedo: [0.3; 3] });
    let sun_dir = dir_from_el_az(30.0, 0.7);
    let e_toa = atm.toa_illuminance(100_000.0);
    let lut = atm.sky_view(sun_dir, e_toa);
    let map = lut.to_equirect(1024, 512);

    let mut int_map = [0.0f64; 3];
    for y in 0..512u32 {
        let v = (y as f32 + 0.5) / 512.0;
        let d_omega = texel_solid_angle(y, 1024, 512);
        for x in 0..1024u32 {
            let u = (x as f32 + 0.5) / 1024.0;
            let d = uv_to_dir([u, v]);
            if d[2] > 0.0 {
                let c = map.texel(x, y);
                let wt = f64::from(d[2]) * d_omega;
                for ch in 0..3 {
                    int_map[ch] += f64::from(c[ch]) * wt;
                }
            }
        }
    }

    let mut int_lut = [0.0f64; 3];
    let (rw, rh) = (2048u32, 1024u32);
    for y in 0..(rh / 2) {
        let v = (y as f32 + 0.5) / (rh as f32);
        let d_omega = texel_solid_angle(y, rw, rh);
        for x in 0..rw {
            let u = (x as f32 + 0.5) / (rw as f32);
            let d = uv_to_dir([u, v]);
            if d[2] > 0.0 {
                let c = lut.radiance(d);
                let wt = f64::from(d[2]) * d_omega;
                for ch in 0..3 {
                    int_lut[ch] += f64::from(c[ch]) * wt;
                }
            }
        }
    }

    for ch in 0..3 {
        let rel = (int_map[ch] - int_lut[ch]).abs() / int_lut[ch];
        assert!(rel < 0.01, "ch {ch}: equirect={} vs lut={} (rel={rel:.5})", int_map[ch], int_lut[ch]);
    }
}

#[test]
fn symmetric_about_the_sun() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    let sun_az = 1.1f32;
    let sun_dir = dir_from_el_az(32.0, sun_az);
    let e_toa = atm.toa_illuminance(100_000.0);
    let lut = atm.sky_view(sun_dir, e_toa);

    for k in 0..20 {
        let el = -25.0 + (k as f32) * 5.0;
        let delta = 0.1 + (k as f32) * 0.14;
        let a = lut.radiance(dir_from_el_az(el, sun_az + delta));
        let b = lut.radiance(dir_from_el_az(el, sun_az - delta));
        for ch in 0..3 {
            let rel = (a[ch] - b[ch]).abs() / a[ch].max(1.0e-3);
            assert!(rel < 1.0e-5, "pair {k} ch {ch}: +delta={} -delta={} rel={rel}", a[ch], b[ch]);
        }
    }

    let map = lut.to_equirect(1024, 512);
    let d_target = dir_from_el_az(20.0, sun_az + std::f32::consts::FRAC_PI_2);
    let uv = dir_to_uv(d_target);
    let tx = ((uv[0] * 1024.0).floor() as u32).min(1023);
    let ty = ((uv[1] * 512.0).floor() as u32).min(511);
    let centre = uv_to_dir([(tx as f32 + 0.5) / 1024.0, (ty as f32 + 0.5) / 512.0]);
    let map_val = map.texel(tx, ty);
    let lut_val = lut.radiance(centre);
    for ch in 0..3 {
        let rel = (map_val[ch] - lut_val[ch]).abs() / lut_val[ch].max(1.0e-3);
        assert!(rel < 1.0e-4, "equirect vs lut ch {ch}: {} vs {} rel={rel}", map_val[ch], lut_val[ch]);
    }
}

#[test]
fn twilight_and_night_are_finite() {
    let atm = Atmosphere::new(AtmosphereParams::default());
    let e_toa = atm.toa_illuminance(100_000.0);

    let day_zen = luminance(atm.sky_view(dir_from_el_az(35.0, 0.0), e_toa).radiance([0.0, 0.0, 1.0]));
    let twilight = atm.sky_view(dir_from_el_az(-4.0, 0.0), e_toa);
    let twi_zen = luminance(twilight.radiance([0.0, 0.0, 1.0]));
    assert!(twi_zen.is_finite() && twi_zen > 0.0, "twilight zenith should be > 0, got {twi_zen}");
    assert!(twi_zen < 0.01 * day_zen, "twilight zenith ({twi_zen}) should be < 1% of 35 deg ({day_zen})");

    let night = atm.sky_view(dir_from_el_az(-30.0, 0.0), e_toa);
    for (idx, px) in night.texels().iter().enumerate() {
        for (ch, &v) in px.iter().enumerate() {
            assert!(v.is_finite() && (0.0..1.0e-3).contains(&v), "night texel {idx} ch {ch}: {v}");
        }
    }
}

#[test]
fn ground_albedo_lights_the_ground() {
    let sun_dir = dir_from_el_az(40.0, 0.0);
    let eval_ground = |a: f32| -> f32 {
        let atm = Atmosphere::new(AtmosphereParams { turbidity: 2.0, ground_albedo: [a; 3] });
        let e_toa = atm.toa_illuminance(100_000.0);
        let lut = atm.sky_view(sun_dir, e_toa);
        luminance(lut.radiance(dir_from_el_az(-30.0, 1.0)))
    };
    let g1 = eval_ground(0.1);
    let g3 = eval_ground(0.3);
    let g8 = eval_ground(0.8);
    assert!(g1 < g3 && g3 < g8, "ground luminance should grow with albedo: 0.1={g1:.1}, 0.3={g3:.1}, 0.8={g8:.1}");
}

#[test]
fn deterministic_for_any_thread_count() {
    let params = AtmosphereParams { turbidity: 2.5, ground_albedo: [0.25, 0.3, 0.2] };
    let sun_dir = dir_from_el_az(22.0, 0.9);

    let a1 = Atmosphere::with_threads(params, 1);
    let a4 = Atmosphere::with_threads(params, 4);
    let a4_again = Atmosphere::with_threads(params, 4);

    let e1 = a1.toa_illuminance(100_000.0);
    let e4 = a4.toa_illuminance(100_000.0);
    assert_eq!(e1.to_bits(), e4.to_bits());

    let lut1 = a1.sky_view_with_threads(sun_dir, e1, 1);
    let lut4 = a4.sky_view_with_threads(sun_dir, e4, 4);
    let lut4_again = a4_again.sky_view_with_threads(sun_dir, e4, 4);

    assert_eq!(lut1.texels().len(), lut4.texels().len());
    for (i, (p1, p4)) in lut1.texels().iter().zip(lut4.texels().iter()).enumerate() {
        for ch in 0..3 {
            assert_eq!(p1[ch].to_bits(), p4[ch].to_bits(), "1 vs 4 threads mismatch at texel {i} ch {ch}");
        }
    }
    assert_eq!(lut4.texels(), lut4_again.texels(), "two runs must be bit-identical");
}

#[test]
fn turbidity_defaults_and_clamps() {
    let mut wb = manifold_core::builder::WorldBuilder::new();
    let _ = wb.grid(1, 1);
    let world = wb.finish(manifold_core::world::LevelMeta::default());
    let json = world.to_json_string().expect("serialize world to JSON");
    assert!(!json.contains("\"turbidity\""), "default turbidity should be omitted from JSON");
    let loaded = manifold_core::World::from_json_str(&json).expect("World JSON without turbidity must load");
    assert_eq!(loaded.meta.sky.turbidity, DEFAULT_TURBIDITY);

    let low = AtmosphereParams::from_sky(&SkySettings { turbidity: 0.2, ..SkySettings::default() });
    assert_eq!(low.turbidity, 1.0);
    let high = AtmosphereParams::from_sky(&SkySettings { turbidity: 40.0, ..SkySettings::default() });
    assert_eq!(high.turbidity, 10.0);
    let nan = AtmosphereParams::from_sky(&SkySettings { turbidity: f32::NAN, ..SkySettings::default() });
    assert_eq!(nan.turbidity, 2.0);
}

#[test]
#[ignore]
fn atmosphere_timings() {
    let params = AtmosphereParams::default();
    let sun_dir = dir_from_el_az(35.0, 0.5);

    let t0 = std::time::Instant::now();
    let atm_mt = Atmosphere::new(params);
    let new_mt = t0.elapsed().as_secs_f64() * 1000.0;

    let e_toa = atm_mt.toa_illuminance(100_000.0);
    let t1 = std::time::Instant::now();
    let _eq_mt = atm_mt.sky_view(sun_dir, e_toa).to_equirect(1024, 512);
    let sky_mt = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = std::time::Instant::now();
    let atm_1 = Atmosphere::with_threads(params, 1);
    let new_1 = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = std::time::Instant::now();
    let _eq_1 = atm_1.sky_view_with_threads(sun_dir, e_toa, 1).to_equirect(1024, 512);
    let sky_1 = t3.elapsed().as_secs_f64() * 1000.0;

    println!(
        "R22a timings: default-threads(new={new_mt:.2}ms, sky_view+equirect={sky_mt:.2}ms); 1-thread(new={new_1:.2}ms, sky_view+equirect={sky_1:.2}ms)"
    );
}
