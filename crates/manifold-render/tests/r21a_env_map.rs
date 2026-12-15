use manifold_core::{Rng, SkySettings};
use manifold_render::env::{gradient_sky_radiance, project_sh};
use manifold_render::env_map::{
    EnvironmentMap, GRADIENT_SKY_NITS_PER_LUX, dir_to_uv, gradient_sky_source, sh9_irradiance, texel_solid_angle,
    uv_to_dir,
};
use manifold_render::hdr::{HDR_MAX_HEIGHT, HDR_MAX_WIDTH, decode_hdr, encode_hdr};
use std::f32::consts::{PI, TAU};

fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn random_unit_dir(rng: &mut Rng) -> [f32; 3] {
    let z = rng.f32() * 2.0 - 1.0;
    let phi = rng.f32() * TAU;
    let r = (1.0 - z * z).max(0.0).sqrt();
    [r * phi.cos(), r * phi.sin(), z]
}

fn build_rle_hdr_16x2(rows: &[[[u8; 4]; 16]; 2]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 16\n");
    for row in rows {
        // New-style RLE marker for width 16.
        out.extend_from_slice(&[2, 2, 0, 16]);
        for plane in 0..4 {
            // Encode first 10 identical bytes as a repeat run (128 + 10 = 138), then 6 literal bytes.
            out.push(128 + 10);
            out.push(row[0][plane]);
            out.push(6);
            for px in &row[10..16] {
                out.push(px[plane]);
            }
        }
    }
    out
}

#[test]
fn hdr_round_trip() {
    let w = 64u32;
    let h = 32u32;
    let mut rng = Rng::new(0x21A0_0001);
    let mut input = Vec::with_capacity((w * h) as usize);
    for i in 0..(w * h) as usize {
        if i % 11 == 0 {
            input.push([0.0, 0.0, 0.0]);
        } else if i % 13 == 0 {
            let v = 10.0_f32.powf(-4.0 + 9.0 * rng.f32());
            input.push([v, 0.0, v * 0.25]);
        } else {
            let exp_base = -4.0 + 9.0 * rng.f32();
            let scale = 10.0_f32.powf(exp_base);
            input.push([scale * rng.f32(), scale * rng.f32(), scale * rng.f32()]);
        }
    }

    let encoded = encode_hdr(w, h, &input).expect("encode_hdr must succeed");
    let (dw, dh, decoded) = decode_hdr(&encoded).expect("decode_hdr must succeed");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded.len(), input.len());

    for (idx, (&orig, &dec)) in input.iter().zip(decoded.iter()).enumerate() {
        let m = orig[0].max(orig[1]).max(orig[2]);
        let tol = m / 128.0 + 1.0e-30;
        for ch in 0..3 {
            if orig[ch] == 0.0 {
                assert_eq!(dec[ch], 0.0, "texel {idx} channel {ch}: exact zero must stay zero");
            } else {
                let err = (dec[ch] - orig[ch]).abs();
                assert!(
                    err <= tol,
                    "texel {idx} channel {ch}: orig={} dec={} err={} tol={}",
                    orig[ch],
                    dec[ch],
                    err,
                    tol
                );
            }
        }
    }
}

#[test]
fn hdr_reads_rle_scanlines() {
    let mut rows = [[[0u8; 4]; 16]; 2];
    for x in 0..10 {
        rows[0][x] = [128, 64, 32, 136]; // 128, 64, 32 exactly
        rows[1][x] = [200, 100, 50, 134]; // * 0.25 => 50, 25, 12.5
    }
    for x in 10..16 {
        rows[0][x] = [((x - 9) * 20) as u8, 0, 255, 136];
        rows[1][x] = [0, ((x - 9) * 16) as u8, 128, 137]; // * 2
    }

    let bytes = build_rle_hdr_16x2(&rows);
    let (w, h, decoded) = decode_hdr(&bytes).expect("RLE decode must succeed");
    assert_eq!((w, h), (16, 2));

    for y in 0..2usize {
        for x in 0..16usize {
            let px = rows[y][x];
            let scale = 2.0_f64.powi(i32::from(px[3]) - 136);
            let expected = [
                (f64::from(px[0]) * scale) as f32,
                (f64::from(px[1]) * scale) as f32,
                (f64::from(px[2]) * scale) as f32,
            ];
            assert_eq!(decoded[y * 16 + x], expected, "mismatch at ({x}, {y})");
        }
    }
}

#[test]
fn hdr_header_rules() {
    // #?RGBE accepted; EXPOSURE=2 and comment ignored; missing FORMAT accepted.
    let mut valid = Vec::new();
    valid.extend_from_slice(b"#?RGBE\n# synthetic comment\nEXPOSURE=2\nGAMMA=1.0\n\n-Y 1 +X 2\n");
    valid.extend_from_slice(&[128, 128, 128, 136, 0, 0, 0, 0]);
    let (w, h, px) = decode_hdr(&valid).expect("#?RGBE with comments and EXPOSURE must decode");
    assert_eq!((w, h), (2, 1));
    assert_eq!(px[0], [128.0, 128.0, 128.0]);
    assert_eq!(px[1], [0.0, 0.0, 0.0]);

    // xyze refused.
    let xyze = b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\x80\x80\x80\x88";
    let err = decode_hdr(xyze).expect_err("xyze must be refused");
    assert!(err.contains("xyze"), "error should name xyze: {err}");

    // +Y orientation refused.
    let bad_orient = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n+Y 2 +X 4\n";
    let err = decode_hdr(bad_orient).expect_err("+Y orientation must be refused");
    assert!(err.contains("orientation") && err.contains("+Y 2 +X 4"), "error should name orientation: {err}");

    // Missing magic refused.
    let bad_magic = b"NOT_A_HEADER\n\n-Y 1 +X 1\n\x00\x00\x00\x00";
    let err = decode_hdr(bad_magic).expect_err("missing magic must be refused");
    assert!(err.contains("Radiance"), "error should explain magic failure: {err}");
}

#[test]
fn hdr_bad_input_never_panics() {
    // Build a valid 16 x 4 RLE file.
    let mut valid = Vec::new();
    valid.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 16\n");
    for y in 0..4u8 {
        valid.extend_from_slice(&[2, 2, 0, 16]);
        for plane in 0..4u8 {
            valid.push(128 + 16);
            valid.push(100 + y + plane);
        }
    }
    assert!(decode_hdr(&valid).is_ok());

    // Every proper prefix must return Err without panicking.
    for len in 0..valid.len() {
        let res = decode_hdr(&valid[..len]);
        assert!(res.is_err(), "truncated prefix of length {len} unexpectedly succeeded");
    }

    // 2,000 random byte strings starting with the valid header must never panic.
    let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 16\n";
    let mut rng = Rng::new(0x21A0_0002);
    for _ in 0..2000 {
        let body_len = rng.below(513);
        let mut buf = Vec::with_capacity(header.len() + body_len);
        buf.extend_from_slice(header);
        for _ in 0..body_len {
            buf.push((rng.next_u32() & 0xFF) as u8);
        }
        let _ = decode_hdr(&buf);
    }

    // Sizes above HDR_MAX_* must be refused before allocating.
    let huge_w = format!("#?RADIANCE\n\n-Y 4 +X {}\n", HDR_MAX_WIDTH + 1);
    assert!(decode_hdr(huge_w.as_bytes()).is_err());
    let huge_h = format!("#?RADIANCE\n\n-Y {} +X 4\n", HDR_MAX_HEIGHT + 1);
    assert!(decode_hdr(huge_h.as_bytes()).is_err());
    let gigapixel = b"#?RADIANCE\n\n-Y 1000000 +X 1000000\n";
    assert!(decode_hdr(gigapixel).is_err());
}

#[test]
fn uv_mapping_is_unmirrored_and_invertible() {
    let uv_x = dir_to_uv([1.0, 0.0, 0.0]);
    assert!((uv_x[0] - 0.5).abs() < 1.0e-6 && (uv_x[1] - 0.5).abs() < 1.0e-6, "+x uv={uv_x:?}");

    let uv_y = dir_to_uv([0.0, 1.0, 0.0]);
    assert!((uv_y[0] - 0.25).abs() < 1.0e-6 && (uv_y[1] - 0.5).abs() < 1.0e-6, "+y uv={uv_y:?}");

    let uv_z = dir_to_uv([0.0, 0.0, 1.0]);
    assert!(uv_z[1].abs() < 1.0e-6, "zenith v={}", uv_z[1]);

    let mut rng = Rng::new(0x21A0_0003);
    for _ in 0..1000 {
        let d = random_unit_dir(&mut rng);
        let back = uv_to_dir(dir_to_uv(d));
        let err = ((d[0] - back[0]).powi(2) + (d[1] - back[1]).powi(2) + (d[2] - back[2]).powi(2)).sqrt();
        assert!(err < 1.0e-5, "round-trip dir error {err} for d={d:?} back={back:?}");
    }
}

#[test]
fn solid_angles_sum_to_four_pi() {
    let four_pi = 4.0 * std::f64::consts::PI;
    for &(w, h) in &[(64u32, 32u32), (2048, 1024)] {
        let mut sum = 0.0f64;
        for y in 0..h {
            sum += f64::from(w) * texel_solid_angle(y, w, h);
        }
        let rel = (sum - four_pi).abs() / four_pi;
        assert!(rel < 1.0e-6, "{w}x{h}: solid angle sum {sum} vs 4*pi {four_pi} (rel={rel})");
    }
}

#[test]
fn sh_of_linear_sky_is_exact() {
    let (w, h) = (256u32, 128u32);
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            let val = 1.0 + 0.5 * d[2];
            texels.push([val, val, val]);
        }
    }
    let map = EnvironmentMap::new(w, h, texels).unwrap();
    let sh = map.sh9(0.0);

    for n in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]] {
        let irr = sh9_irradiance(&sh, n);
        let expected = PI + (PI / 3.0) * n[2];
        for (ch, &val) in irr.iter().enumerate() {
            let rel = (val - expected).abs() / expected;
            assert!(rel < 0.003, "linear sky n={n:?} ch={ch}: got {val} expected {expected} (rel={rel})");
        }
    }

    // Constant map gives pi * L within 0.2 % for 20 random normals.
    let c = [2.5f32, 1.25, 0.75];
    let const_map = EnvironmentMap::new(64, 32, vec![c; 64 * 32]).unwrap();
    let const_sh = const_map.sh9(0.0);
    let mut rng = Rng::new(0x21A0_0004);
    for _ in 0..20 {
        let n = random_unit_dir(&mut rng);
        let irr = sh9_irradiance(&const_sh, n);
        for ch in 0..3 {
            let expected = PI * c[ch];
            let rel = (irr[ch] - expected).abs() / expected;
            assert!(rel < 0.002, "constant sky n={n:?} ch={ch}: got {} expected {expected} (rel={rel})", irr[ch]);
        }
    }
}

#[test]
fn sh_follows_yaw() {
    let (w, h) = (256u32, 128u32);
    let cos_cap = 20.0_f32.to_radians().cos();
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            if d[0] >= cos_cap {
                texels.push([10.0, 8.0, 6.0]);
            } else {
                texels.push([0.0, 0.0, 0.0]);
            }
        }
    }
    let map = EnvironmentMap::new(w, h, texels).unwrap();
    let sh0 = map.sh9(0.0);
    let sh90 = map.sh9(PI * 0.5);

    let irr0_x = sh9_irradiance(&sh0, [1.0, 0.0, 0.0]);
    let irr90_y = sh9_irradiance(&sh90, [0.0, 1.0, 0.0]);
    let irr90_x = sh9_irradiance(&sh90, [1.0, 0.0, 0.0]);
    let irr90_ny = sh9_irradiance(&sh90, [0.0, -1.0, 0.0]);

    assert!(luminance(irr90_y) > luminance(irr90_x) * 1.5, "irr90_y={irr90_y:?} vs irr90_x={irr90_x:?}");
    assert!(luminance(irr90_y) > luminance(irr90_ny) * 5.0, "irr90_y={irr90_y:?} vs irr90_ny={irr90_ny:?}");
    for ch in 0..3 {
        let rel = (irr90_y[ch] - irr0_x[ch]).abs() / irr0_x[ch];
        assert!(rel < 0.01, "ch {ch}: yaw=pi/2 at +y ({}) vs yaw=0 at +x ({}), rel={rel}", irr90_y[ch], irr0_x[ch]);
    }
}

#[test]
fn box_resample_preserves_energy() {
    let mut rng = Rng::new(0x21A0_0005);
    let (w, h) = (300u32, 150u32);
    let mut texels = Vec::with_capacity((w * h) as usize);
    for _ in 0..(w * h) {
        texels.push([rng.f32() * 5.0, rng.f32() * 3.0 + 0.1, rng.f32() * 10.0]);
    }
    let orig = EnvironmentMap::new(w, h, texels).unwrap();
    let mean_orig = orig.mean_radiance();

    for &(tw, th) in &[(128u32, 64u32), (64, 32), (1000, 500)] {
        let resampled = orig.box_resample(tw, th);
        assert_eq!((resampled.width(), resampled.height()), (tw, th));
        let mean_new = resampled.mean_radiance();
        for ch in 0..3 {
            let rel = (mean_new[ch] - mean_orig[ch]).abs() / mean_orig[ch];
            assert!(rel < 0.005, "resample to {tw}x{th} ch {ch}: rel={rel} ({} vs {})", mean_new[ch], mean_orig[ch]);
        }
    }
}

#[test]
fn sun_is_found_and_removed() {
    let (w, h) = (2048u32, 1024u32);
    let elev = 30.0_f64.to_radians();
    let az = 60.0_f64.to_radians();
    let sun_dir = [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()];
    let sun_rad = 0.27_f64.to_radians();
    let cos_sun = sun_rad.cos();
    let sun_rgb = [2.0e5_f64, 0.95 * 2.0e5_f64, 0.9 * 2.0e5_f64];

    let sky_at = |z: f64| -> [f32; 3] {
        let f = (0.5 + 0.5 * z.max(0.0)) as f32;
        [0.3 * f + 0.02, 0.5 * f + 0.02, 1.0 * f + 0.02]
    };

    let wf = w as f64;
    let hf = h as f64;
    let mut sky_only_texels = Vec::with_capacity((w * h) as usize);
    let mut painted_texels = Vec::with_capacity((w * h) as usize);
    let mut painted_excess = [0.0f64; 3];

    let sun_theta = sun_dir[2].acos();
    let band_margin = 1.0_f64.to_radians();
    let cos_near = (sun_rad + 0.5_f64.to_radians()).cos();

    for y in 0..h {
        let theta_c = ((y as f64 + 0.5) / hf) * std::f64::consts::PI;
        let near_row = (theta_c - sun_theta).abs() <= band_margin;
        let d_omega = texel_solid_angle(y, w, h);
        for x in 0..w {
            let phi_c = (0.5 - (x as f64 + 0.5) / wf) * std::f64::consts::TAU;
            let dc = [theta_c.sin() * phi_c.cos(), theta_c.sin() * phi_c.sin(), theta_c.cos()];
            let base = sky_at(dc[2]);
            sky_only_texels.push(base);

            let dot_c = dc[0] * sun_dir[0] + dc[1] * sun_dir[1] + dc[2] * sun_dir[2];
            if near_row && dot_c >= cos_near {
                // 8 x 8 supersampling within texel [x, x+1] x [y, y+1].
                let mut hits = 0u32;
                for sy in 0..8 {
                    let v = (y as f64 + (sy as f64 + 0.5) / 8.0) / hf;
                    let th = v * std::f64::consts::PI;
                    let sin_t = th.sin();
                    let cos_t = th.cos();
                    for sx in 0..8 {
                        let u = (x as f64 + (sx as f64 + 0.5) / 8.0) / wf;
                        let ph = (0.5 - u) * std::f64::consts::TAU;
                        let dot = sin_t * ph.cos() * sun_dir[0] + sin_t * ph.sin() * sun_dir[1] + cos_t * sun_dir[2];
                        if dot >= cos_sun {
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    let cov = f64::from(hits) / 64.0;
                    let px = [
                        (f64::from(base[0]) * (1.0 - cov) + sun_rgb[0] * cov) as f32,
                        (f64::from(base[1]) * (1.0 - cov) + sun_rgb[1] * cov) as f32,
                        (f64::from(base[2]) * (1.0 - cov) + sun_rgb[2] * cov) as f32,
                    ];
                    painted_excess[0] += (f64::from(px[0]) - f64::from(base[0])) * d_omega;
                    painted_excess[1] += (f64::from(px[1]) - f64::from(base[1])) * d_omega;
                    painted_excess[2] += (f64::from(px[2]) - f64::from(base[2])) * d_omega;
                    painted_texels.push(px);
                    continue;
                }
            }
            painted_texels.push(base);
        }
    }

    let sky_only = EnvironmentMap::new(w, h, sky_only_texels).unwrap();
    let mut map = EnvironmentMap::new(w, h, painted_texels).unwrap();

    let sun = map.extract_sun().expect("unclipped sun must be extracted");
    let dot =
        (f64::from(sun.dir[0]) * sun_dir[0] + f64::from(sun.dir[1]) * sun_dir[1] + f64::from(sun.dir[2]) * sun_dir[2])
            .clamp(-1.0, 1.0);
    let angle_deg = dot.acos().to_degrees();
    assert!(angle_deg < 0.15, "extracted sun direction off by {angle_deg} deg");

    let expected_lum = 0.2126 * painted_excess[0] + 0.7152 * painted_excess[1] + 0.0722 * painted_excess[2];
    let got_lum = f64::from(luminance(sun.illuminance));
    let lum_rel = (got_lum - expected_lum).abs() / expected_lum;
    assert!(lum_rel < 0.03, "extracted illuminance luminance {got_lum} vs expected {expected_lum} (rel={lum_rel})");

    // Every texel within 3 deg of the sun must now have Y <= 2 * Y_sky.
    let cos_3deg = 3.0_f64.to_radians().cos();
    for y in 0..h {
        let th = ((y as f64 + 0.5) / hf) * std::f64::consts::PI;
        if (th - sun_theta).abs() > 3.5_f64.to_radians() {
            continue;
        }
        let sin_t = th.sin();
        let cos_t = th.cos();
        for x in 0..w {
            let ph = (0.5 - (x as f64 + 0.5) / wf) * std::f64::consts::TAU;
            let dot = sin_t * ph.cos() * sun_dir[0] + sin_t * ph.sin() * sun_dir[1] + cos_t * sun_dir[2];
            if dot >= cos_3deg {
                let y_after = luminance(map.texel(x, y));
                let y_sky = luminance(sky_only.texel(x, y));
                assert!(y_after <= 2.0 * y_sky, "residual spike at ({x}, {y}): {y_after} > 2 * {y_sky}");
            }
        }
    }

    // Mean radiance within 1 % of sky-only map.
    let mean_after = map.mean_radiance();
    let mean_sky = sky_only.mean_radiance();
    for ch in 0..3 {
        let rel = (mean_after[ch] - mean_sky[ch]).abs() / mean_sky[ch];
        assert!(rel < 0.01, "mean radiance ch {ch}: after={} sky={} rel={rel}", mean_after[ch], mean_sky[ch]);
    }
}

#[test]
fn no_sun_in_an_overcast_map() {
    let (w, h) = (128u32, 64u32);
    let mut smooth_texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            let f = 0.5 + 0.5 * d[2].max(0.0);
            smooth_texels.push([0.4 * f + 0.1, 0.5 * f + 0.1, 0.6 * f + 0.1]);
        }
    }
    let mut overcast = EnvironmentMap::new(w, h, smooth_texels.clone()).unwrap();
    assert!(overcast.extract_sun().is_none(), "smooth sky has no sun");
    assert_eq!(overcast.texels(), smooth_texels.as_slice(), "overcast map must remain unchanged");

    // Clipped sun: peak 3x the sky.
    let mut clipped_texels = smooth_texels;
    let idx = 20 * (w as usize) + 64;
    clipped_texels[idx] = [
        clipped_texels[idx][0] * 3.0,
        clipped_texels[idx][1] * 3.0,
        clipped_texels[idx][2] * 3.0,
    ];
    let snapshot = clipped_texels.clone();
    let mut clipped = EnvironmentMap::new(w, h, clipped_texels).unwrap();
    assert!(clipped.extract_sun().is_none(), "clipped 3x sun must not be extracted");
    assert_eq!(clipped.texels(), snapshot.as_slice(), "clipped map must remain unchanged");
}

#[test]
fn prepare_fits_and_keeps_energy() {
    let mut rng = Rng::new(0x21A0_0006);
    let (w, h) = (2560u32, 1280u32);
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let row_bias = 0.5 + (y as f32) / (h as f32);
        for _ in 0..w {
            texels.push([
                row_bias * (0.5 + rng.f32()),
                row_bias * (0.4 + rng.f32()),
                row_bias * (0.3 + rng.f32()),
            ]);
        }
    }
    let map = EnvironmentMap::new(w, h, texels).unwrap();
    let mean_src = map.mean_radiance();

    let prep = map.prepare();
    assert!(prep.sun.is_none());
    assert_eq!(prep.source_size, (2560, 1280));
    assert_eq!((prep.base.width(), prep.base.height()), (1280, 640));
    assert_eq!((prep.small.width(), prep.small.height()), (128, 64));

    let mean_base = prep.base.mean_radiance();
    for ch in 0..3 {
        let rel = (mean_base[ch] - mean_src[ch]).abs() / mean_src[ch];
        assert!(rel < 0.005, "prepare base mean ch {ch}: rel={rel} ({} vs {})", mean_base[ch], mean_src[ch]);
    }

    // A 512 x 256 map is kept at 512 x 256.
    let small_src = EnvironmentMap::new(512, 256, vec![[1.0, 2.0, 3.0]; 512 * 256]).unwrap();
    let prep_small = small_src.prepare();
    assert_eq!((prep_small.base.width(), prep_small.base.height()), (512, 256));
    assert_eq!((prep_small.small.width(), prep_small.small.height()), (128, 64));
}

#[test]
fn sh_basis_matches_r4() {
    let f = |d: [f32; 3]| -> [f32; 3] {
        let s = 1.0 + 0.5 * d[0] + 0.3 * d[1] + 0.7 * d[2] + 0.2 * d[0] * d[1] + 0.4 * d[2] * d[2];
        [s, s * 0.8, s * 0.6]
    };

    let (w, h) = (256u32, 128u32);
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            texels.push(f(uv_to_dir([u, v])));
        }
    }
    let map = EnvironmentMap::new(w, h, texels).unwrap();
    let got = map.sh9(0.0);
    let r4 = project_sh(f);

    for k in 0..9 {
        for ch in 0..3 {
            let tol = 0.01 * r4[0][ch].abs();
            let err = (got[k][ch] - r4[k][ch]).abs();
            assert!(
                err <= tol,
                "SH coeff [{k}][{ch}] mismatch: env_map={} r4={} err={} tol={}",
                got[k][ch],
                r4[k][ch],
                err,
                tol
            );
        }
    }
}

#[test]
fn gradient_source_is_r4_gradient_in_physical_units() {
    let elev = 35.0_f32.to_radians();
    let sky = SkySettings { enabled: true, sun_dir: [elev.cos(), 0.0, elev.sin()], ..SkySettings::default() };

    let (w, h) = (512u32, 256u32);
    let map = gradient_sky_source(&sky, w, h);
    let scale = GRADIENT_SKY_NITS_PER_LUX * 100_000.0;

    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let px = map.texel(x, y);
            assert!(px.iter().all(|c| c.is_finite() && *c >= 0.0), "non-finite or negative texel at ({x},{y})");
            let d = uv_to_dir([u, v]);
            if d[2] >= 0.0 {
                let expected = gradient_sky_radiance(&sky, d);
                for ch in 0..3 {
                    let exp = expected[ch] * scale;
                    let rel = (px[ch] - exp).abs() / exp.max(1.0e-6);
                    assert!(rel < 1.0e-5, "upper texel ({x},{y}) ch {ch}: got {} exp {} rel={rel}", px[ch], exp);
                }
            }
        }
    }

    // Horizon continuity: d.z = -0.002 vs +0.002 at same azimuth within 2 %.
    let d_above = [0.0, (1.0 - 0.002_f32 * 0.002).sqrt(), 0.002];
    let d_below = [0.0, (1.0 - 0.002_f32 * 0.002).sqrt(), -0.002];
    let y_above = luminance(map.sample_bilinear(d_above));
    let y_below = luminance(map.sample_bilinear(d_below));
    let horiz_rel = (y_above - y_below).abs() / y_above;
    assert!(horiz_rel < 0.02, "horizon jump: above={y_above} below={y_below} rel={horiz_rel}");

    // Zenith luminance plausibility: 500..5000 cd/m2 (expected ~1700).
    let y_zenith = luminance(map.sample_bilinear([0.0, 0.0, 1.0]));
    assert!((500.0..=5000.0).contains(&y_zenith), "zenith luminance {y_zenith} cd/m2 outside [500, 5000]");

    // Horizontal sky illuminance plausibility: 15%..45% of lux * sin(35 deg) (expected ~31%).
    let sh = map.sh9(0.0);
    let e_sky_horiz = luminance(sh9_irradiance(&sh, [0.0, 0.0, 1.0]));
    let e_direct_horiz = 100_000.0 * elev.sin();
    let ratio = e_sky_horiz / e_direct_horiz;
    assert!(
        (0.15..=0.45).contains(&ratio),
        "sky/direct ratio {ratio:.3} (sky={e_sky_horiz:.1} lux, direct={e_direct_horiz:.1} lux) outside [0.15, 0.45]"
    );

    // sun_illuminance_lux = 20_000 scales every texel by 0.2 (1e-5).
    let sky_dim = SkySettings { sun_illuminance_lux: 20_000.0, ..sky };
    let map_dim = gradient_sky_source(&sky_dim, w, h);
    for (idx, (&a, &b)) in map.texels().iter().zip(map_dim.texels().iter()).enumerate() {
        for ch in 0..3 {
            let exp = a[ch] * 0.2;
            let rel = (b[ch] - exp).abs() / exp.max(1.0e-6);
            assert!(rel < 1.0e-5, "dim scale mismatch at texel {idx} ch {ch}: got {} exp {exp} rel={rel}", b[ch]);
        }
    }

    // enabled = false gives all zeros.
    let sky_off = SkySettings { enabled: false, ..sky };
    let map_off = gradient_sky_source(&sky_off, w, h);
    assert!(map_off.texels().iter().all(|&px| px == [0.0, 0.0, 0.0]), "disabled sky must be all zeros");
}

#[test]
#[ignore]
fn env_map_cpu_timings() {
    let mut rng = Rng::new(0x21A0_0099);
    let (w, h) = (4096u32, 2048u32);
    let mut texels = Vec::with_capacity((w * h) as usize);
    for _ in 0..(w * h) {
        texels.push([0.3 + rng.f32(), 0.4 + rng.f32(), 0.6 + rng.f32()]);
    }
    // Add a bright sun peak so extract_sun runs its full path.
    texels[512 * (w as usize) + 1024] = [2.0e5, 1.9e5, 1.8e5];
    let encoded = encode_hdr(w, h, &texels).expect("encode 4096x2048");

    let t0 = std::time::Instant::now();
    let (dw, dh, decoded) = decode_hdr(&encoded).expect("decode 4096x2048");
    let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let map = EnvironmentMap::new(dw, dh, decoded).expect("EnvironmentMap::new");
    let t1 = std::time::Instant::now();
    let _prep = map.prepare();
    let prepare_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    let t2 = std::time::Instant::now();
    let _grad = gradient_sky_source(&sky, 512, 256);
    let grad_ms = t2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "R21a CPU timings (4096x2048 / 512x256): decode_hdr={decode_ms:.1} ms, prepare={prepare_ms:.1} ms, gradient_sky_source={grad_ms:.1} ms"
    );
}
