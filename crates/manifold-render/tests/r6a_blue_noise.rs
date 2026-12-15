//! CPU tests for R6a: committed 128x128 RG8 blue-noise mask histogram, spectrum, channel
//! independence, determinism, and on-demand regeneration.

use manifold_render::{BLUE_NOISE_SEED, BLUE_NOISE_SIZE, blue_noise_data, generate_blue_noise};
use std::f64::consts::PI;
use std::path::PathBuf;
use std::time::Instant;

fn radial_power_ratio(ch: &[u8], n: usize, low_lo: f64, low_hi: f64, hi_lo: f64, hi_hi: f64) -> f64 {
    let mean = ch.iter().map(|&v| f64::from(v)).sum::<f64>() / (n * n) as f64;
    let mut row_re = vec![0.0f64; n * n];
    let mut row_im = vec![0.0f64; n * n];
    let inv_n = 2.0 * PI / n as f64;

    // Precompute 1-D trig table for `k in 0..n`.
    let mut cos_t = vec![0.0f64; n];
    let mut sin_t = vec![0.0f64; n];
    for k in 0..n {
        let (s, c) = (-inv_n * k as f64).sin_cos();
        cos_t[k] = c;
        sin_t[k] = s;
    }

    for y in 0..n {
        let row = &ch[y * n..(y + 1) * n];
        for fx in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for (x, &b) in row.iter().enumerate() {
                let v = f64::from(b) - mean;
                let idx = (fx * x) % n;
                re += v * cos_t[idx];
                im += v * sin_t[idx];
            }
            row_re[y * n + fx] = re;
            row_im[y * n + fx] = im;
        }
    }

    let half = (n / 2) as isize;
    let mut low_sum = 0.0;
    let mut low_cnt = 0u64;
    let mut hi_sum = 0.0;
    let mut hi_cnt = 0u64;
    for fy in 0..n {
        let sfy = if fy as isize >= half { fy as isize - n as isize } else { fy as isize };
        for fx in 0..n {
            let sfx = if fx as isize >= half { fx as isize - n as isize } else { fx as isize };
            let r = ((sfx * sfx + sfy * sfy) as f64).sqrt();
            let in_low = r >= low_lo && r <= low_hi;
            let in_hi = r >= hi_lo && r <= hi_hi;
            if !in_low && !in_hi {
                continue;
            }
            let mut re = 0.0;
            let mut im = 0.0;
            for y in 0..n {
                let idx = (fy * y) % n;
                let c = cos_t[idx];
                let s = sin_t[idx];
                let a = row_re[y * n + fx];
                let b = row_im[y * n + fx];
                re += a * c - b * s;
                im += a * s + b * c;
            }
            let pwr = re * re + im * im;
            if in_low {
                low_sum += pwr;
                low_cnt += 1;
            }
            if in_hi {
                hi_sum += pwr;
                hi_cnt += 1;
            }
        }
    }
    (low_sum / low_cnt.max(1) as f64) / (hi_sum / hi_cnt.max(1) as f64).max(1.0e-30)
}

#[test]
fn committed_mask_has_exact_histogram() {
    let data = blue_noise_data();
    assert_eq!(data.len(), (BLUE_NOISE_SIZE * BLUE_NOISE_SIZE * 2) as usize);
    let mut hist_r = [0u32; 256];
    let mut hist_g = [0u32; 256];
    for pair in data.as_chunks::<2>().0 {
        hist_r[usize::from(pair[0])] += 1;
        hist_g[usize::from(pair[1])] += 1;
    }
    let expected = (BLUE_NOISE_SIZE * BLUE_NOISE_SIZE) / 256;
    for v in 0..256 {
        assert_eq!(hist_r[v], expected, "R byte {v} occurred {} times (expected {expected})", hist_r[v]);
        assert_eq!(hist_g[v], expected, "G byte {v} occurred {} times (expected {expected})", hist_g[v]);
    }
}

#[test]
fn committed_mask_is_blue() {
    let data = blue_noise_data();
    let n = BLUE_NOISE_SIZE as usize;
    let r: Vec<u8> = data.as_chunks::<2>().0.iter().map(|p| p[0]).collect();
    let g: Vec<u8> = data.as_chunks::<2>().0.iter().map(|p| p[1]).collect();
    let ratio_r = radial_power_ratio(&r, n, 1.0, 8.0, 32.0, 64.0);
    let ratio_g = radial_power_ratio(&g, n, 1.0, 8.0, 32.0, 64.0);
    eprintln!("R6a CPU spectrum: low(1..8)/high(32..64) power ratio R={ratio_r:.5}, G={ratio_g:.5}");
    assert!(ratio_r < 0.3, "R channel not blue: ratio={ratio_r:.5}");
    assert!(ratio_g < 0.3, "G channel not blue: ratio={ratio_g:.5}");
}

#[test]
fn committed_mask_channels_are_uncorrelated() {
    let data = blue_noise_data();
    let n = (BLUE_NOISE_SIZE * BLUE_NOISE_SIZE) as f64;
    let mut sum_r = 0.0;
    let mut sum_g = 0.0;
    for pair in data.as_chunks::<2>().0 {
        sum_r += f64::from(pair[0]);
        sum_g += f64::from(pair[1]);
    }
    let mr = sum_r / n;
    let mg = sum_g / n;
    let mut cov = 0.0;
    let mut vr = 0.0;
    let mut vg = 0.0;
    for pair in data.as_chunks::<2>().0 {
        let dr = f64::from(pair[0]) - mr;
        let dg = f64::from(pair[1]) - mg;
        cov += dr * dg;
        vr += dr * dr;
        vg += dg * dg;
    }
    let pearson = cov / (vr * vg).sqrt();
    eprintln!("R6a CPU channel Pearson r = {pearson:.5}");
    assert!(pearson.abs() < 0.05, "R and G channels correlated: r={pearson:.5}");
}

#[test]
fn generator_is_deterministic_and_exact_small() {
    let a = generate_blue_noise(16, 7);
    let b = generate_blue_noise(16, 7);
    assert_eq!(a, b, "generate_blue_noise(16, 7) not deterministic");
    assert_eq!(a.len(), 16 * 16 * 2);
    let mut hr = [0u32; 256];
    let mut hg = [0u32; 256];
    for pair in a.as_chunks::<2>().0 {
        hr[usize::from(pair[0])] += 1;
        hg[usize::from(pair[1])] += 1;
    }
    for v in 0..256 {
        assert_eq!(hr[v], 1, "16x16 R byte {v} count = {}", hr[v]);
        assert_eq!(hg[v], 1, "16x16 G byte {v} count = {}", hg[v]);
    }
}

#[test]
#[ignore = "slow in debug (~1 s in release); set MANIFOLD_REGENERATE_BLUE_NOISE=1 to regenerate"]
fn committed_mask_matches_generator() {
    let t0 = Instant::now();
    let generated = generate_blue_noise(BLUE_NOISE_SIZE, BLUE_NOISE_SEED);
    let elapsed = t0.elapsed();
    eprintln!("R6a generate_blue_noise({BLUE_NOISE_SIZE}, 0x{BLUE_NOISE_SEED:X}) took {:.3} s", elapsed.as_secs_f64());

    if std::env::var("MANIFOLD_REGENERATE_BLUE_NOISE").as_deref() == Ok("1") {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/blue_noise_128_rg8.bin");
        std::fs::write(&path, &generated).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
        eprintln!("Wrote {} ({} bytes)", path.display(), generated.len());
        return;
    }

    assert_eq!(
        generated.as_slice(),
        blue_noise_data(),
        "committed src/blue_noise_128_rg8.bin does not match generate_blue_noise(128, 0x{BLUE_NOISE_SEED:X})"
    );
}
