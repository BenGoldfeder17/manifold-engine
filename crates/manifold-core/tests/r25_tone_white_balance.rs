use manifold_core::view::{
    BloomMode, PostEffectsState, PostProfile, ToneMapper, WHITE_BALANCE_NEUTRAL_K, white_balance_matrix,
    white_balance_source_xy,
};

fn mul3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_inv_f64(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ]
}

#[test]
fn tone_mapper_defaults_and_codes() {
    assert_eq!(ToneMapper::default(), ToneMapper::AcesFitted);
    assert_eq!(ToneMapper::ALL.map(ToneMapper::as_u32), [0, 1, 2, 3]);
    let expected = [
        (ToneMapper::AcesFitted, "\"aces_fitted\""),
        (ToneMapper::Agx, "\"agx\""),
        (ToneMapper::AgxPunchy, "\"agx_punchy\""),
        (ToneMapper::KhronosNeutral, "\"khronos_neutral\""),
    ];
    for (mapper, json) in expected {
        assert_eq!(serde_json::to_string(&mapper).unwrap(), json);
        assert_eq!(serde_json::from_str::<ToneMapper>(json).unwrap(), mapper);
    }
}

#[test]
fn old_post_state_json_still_loads() {
    let raw = r#"{
        "profile": "clean_modern",
        "time": 1.25,
        "exposure": 1.5,
        "bloom_intensity": 0.2,
        "glitch": 0.0,
        "threat": 0.1,
        "snow": 0.0,
        "vignette": 0.3
    }"#;
    let state: PostEffectsState = serde_json::from_str(raw).unwrap();
    assert_eq!(state.tone_mapper, ToneMapper::AcesFitted);
    assert_eq!(state.white_balance_k, WHITE_BALANCE_NEUTRAL_K);
    assert_eq!(state.white_balance_tint, 0.0);
    assert_eq!(state.exposure, 1.5);
    assert_eq!(state.vignette, 0.3);
}

#[test]
fn photographic_preset() {
    let p = PostEffectsState::photographic();
    assert_eq!(p.tone_mapper, ToneMapper::Agx);
    assert_eq!(p.vignette, 0.0);
    assert_eq!(p.bloom_mode, BloomMode::Physical);
    assert_eq!(p.bloom_intensity, 0.04);
    assert_eq!(p.profile, PostProfile::CleanModern);
    assert_eq!(p.white_balance_k, WHITE_BALANCE_NEUTRAL_K);
    assert_eq!(p.white_balance_tint, 0.0);
    assert!(p.white_balance().is_none());
}

#[test]
fn white_balance_is_exactly_identity_at_6500() {
    let id = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let m = white_balance_matrix(6500.0, 0.0);
    for r in 0..3 {
        for c in 0..3 {
            assert_eq!(m[r][c].to_bits(), id[r][c].to_bits(), "cell [{r}][{c}]");
        }
    }
    assert!(PostEffectsState::default().white_balance().is_none());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let s1 = PostEffectsState { white_balance_k: bad, ..PostEffectsState::default() };
        assert!(s1.white_balance().is_none());
        let s2 = PostEffectsState { white_balance_tint: bad, ..PostEffectsState::default() };
        assert!(s2.white_balance().is_none());
        assert_eq!(white_balance_matrix(bad, 0.0), id);
        assert_eq!(white_balance_matrix(6500.0, bad), id);
    }
}

#[test]
fn white_balance_is_continuous_through_6500() {
    let id = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (temp, tint) in [(6499.0, 0.0), (6501.0, 0.0), (6500.0, 0.001)] {
        let m = white_balance_matrix(temp, tint);
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (m[r][c] - id[r][c]).abs() <= 2.0e-3,
                    "({temp}, {tint}) [{r}][{c}] = {}, expected ~{}",
                    m[r][c],
                    id[r][c]
                );
            }
        }
    }
}

#[test]
fn white_balance_maps_the_source_white_to_neutral() {
    let rgb_to_xyz = [
        [0.412_456_4, 0.357_576_1, 0.180_437_5],
        [0.212_672_9, 0.715_152_2, 0.072_175_0],
        [0.019_333_9, 0.119_192_0, 0.950_304_1],
    ];
    let xyz_to_rgb = mat3_inv_f64(rgb_to_xyz);
    for temp in [2000.0, 3200.0, 4500.0, 9000.0, 12000.0] {
        for tint in [-0.5, 0.0, 0.5] {
            let [x, y] = white_balance_source_xy(temp, tint);
            let xyz = [
                f64::from(x) / f64::from(y),
                1.0,
                (1.0 - f64::from(x) - f64::from(y)) / f64::from(y),
            ];
            let rgb_src = [
                (xyz_to_rgb[0][0] * xyz[0] + xyz_to_rgb[0][1] * xyz[1] + xyz_to_rgb[0][2] * xyz[2]) as f32,
                (xyz_to_rgb[1][0] * xyz[0] + xyz_to_rgb[1][1] * xyz[1] + xyz_to_rgb[1][2] * xyz[2]) as f32,
                (xyz_to_rgb[2][0] * xyz[0] + xyz_to_rgb[2][1] * xyz[1] + xyz_to_rgb[2][2] * xyz[2]) as f32,
            ];
            let m = white_balance_matrix(temp, tint);
            let out = mul3(m, rgb_src);
            let max_c = out[0].max(out[1]).max(out[2]);
            let min_c = out[0].min(out[1]).min(out[2]);
            assert!((max_c - min_c) / max_c.abs().max(1.0e-6) <= 1.0e-3, "({temp}, {tint}) out={out:?} not neutral");
            let luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
            assert!((luma - 1.0).abs() <= 1.0e-3, "({temp}, {tint}) luma={luma} out={out:?}");
        }
    }
}

#[test]
fn lower_temperature_makes_grey_cooler() {
    let grey = [0.5_f32; 3];
    let warm_src = mul3(white_balance_matrix(3200.0, 0.0), grey);
    assert!(warm_src[2] > warm_src[0] + 0.05, "3200 K grey -> {warm_src:?}");
    let cool_src = mul3(white_balance_matrix(9000.0, 0.0), grey);
    assert!(cool_src[0] > cool_src[2] + 0.02, "9000 K grey -> {cool_src:?}");
}

#[test]
fn tint_moves_along_green_magenta() {
    let grey = [0.5_f32; 3];
    let pos = mul3(white_balance_matrix(6500.0, 0.5), grey);
    assert!(pos[1] < 0.5 * (pos[0] + pos[2]) - 0.005, "tint +0.5 grey -> {pos:?}");
    let neg = mul3(white_balance_matrix(6500.0, -0.5), grey);
    assert!(neg[1] > 0.5 * (neg[0] + neg[2]) + 0.005, "tint -0.5 grey -> {neg:?}");
}

#[test]
fn white_balance_never_returns_nan() {
    for temp in [0.0, -5.0, 1.0e9, 1500.0, 15000.0] {
        for tint in [-10.0, 10.0] {
            let xy = white_balance_source_xy(temp, tint);
            assert!(xy[0].is_finite() && xy[1].is_finite(), "xy({temp}, {tint}) = {xy:?}");
            let m = white_balance_matrix(temp, tint);
            for row in m {
                for v in row {
                    assert!(v.is_finite(), "matrix({temp}, {tint}) = {m:?}");
                }
            }
        }
    }
}
