//! Play-time resampling of [`AudioClip`]s.
//!
//! Clips keep the sample rate they were made or recorded at; every voice, deck track and emitter
//! reads its clip at the output rate times its pitch, `step` clip frames per output frame:
//!
//! - **`step <= 1`** (a clip at or below the output rate, played at pitch 1 or lower): a 4-point,
//!   3rd-order Hermite (Catmull-Rom) interpolation between the clip's frames. A read that lands on
//!   a clip frame returns that frame unchanged.
//! - **`step > 1`** (pitched up, or a clip rate above the output rate): a Kaiser-windowed sinc
//!   low-pass stretched by `step` and evaluated at the read position, so the clip is band-limited
//!   to what the output can carry before frames are skipped: cutoff at [`SINC_CUTOFF`] of the
//!   output's Nyquist frequency, [`SINC_ZEROS`] zero crossings (output frames) on each side, about
//!   `8 * step` clip frames per read and at most [`MAX_TAPS`] (above a step of 6, which only a
//!   clip rate above the output rate reaches, the kernel is compressed to fit, so its cutoff
//!   rises with the step).
//! - Between a step of 1 and `1 + STEP_BLEND` the two reads are crossfaded, so a pitch sweep
//!   through 1 has no jump in tone.
//!
//! A clip kept compressed ([`crate::VorbisClip`]) is read with the same arithmetic through its
//! decoded blocks ([`read_stepped`]), so it sounds sample for sample like its decoded twin.

use crate::AudioClip;
use std::sync::LazyLock;

/// A read position closer than this to a clip frame returns the frame itself (a clip at the
/// output rate and pitch 1 is passed through sample for sample), and a step closer than this to 1
/// reads like a step of 1.
const SNAP_FRAMES: f64 = 1.0e-6;
/// Zero crossings of the low-pass kernel on each side of the read, in output frames.
const SINC_ZEROS: usize = 4;
/// Low-pass cutoff as a fraction of the output's Nyquist frequency (the rest is the transition
/// band the 8-frame kernel needs).
const SINC_CUTOFF: f64 = 0.9;
/// Kaiser window shape: about 55 dB of stop-band attenuation for this kernel length.
const SINC_BETA: f64 = 6.0;
/// Kernel table entries per output frame; weights are interpolated linearly between them.
const SINC_RES: usize = 256;
/// Table length: the kernel from 0 to `SINC_ZEROS` output frames, plus two zero entries so a
/// lookup at or just past the end reads 0 without a branch.
const SINC_TABLE_LEN: usize = SINC_ZEROS * SINC_RES + 2;
/// Most clip frames one read sums: a step of 6 at `SINC_ZEROS` crossings on each side. A one-shot
/// at the highest pitch (4) with the most pitch variation (a rate of 1.35) reads a clip at the
/// device's rate at a step of 5.4, and a 44.1 kHz clip on an 8 kHz device is at 5.5; only clips
/// whose rate is above the device's go further.
const MAX_TAPS: usize = 48;
/// Width (in step) of the crossfade from the Hermite read to the low-passed read above a step of 1.
const STEP_BLEND: f64 = 0.05;

/// One side of the low-pass kernel, `sinc(SINC_CUTOFF * t) * kaiser(t / SINC_ZEROS)` for `t` in
/// output frames at `SINC_RES` entries per frame. Not normalised: a read divides by the sum of the
/// weights it used, so DC passes at exactly unit gain at any position and step.
static SINC_TABLE: LazyLock<[f32; SINC_TABLE_LEN]> = LazyLock::new(|| {
    let mut table = [0.0f32; SINC_TABLE_LEN];
    let zeros = SINC_ZEROS as f64;
    let norm = bessel_i0(SINC_BETA);
    for (i, w) in table.iter_mut().enumerate().take(SINC_ZEROS * SINC_RES) {
        let t = i as f64 / SINC_RES as f64;
        let x = std::f64::consts::PI * SINC_CUTOFF * t;
        let sinc = if i == 0 { 1.0 } else { x.sin() / x };
        let r = t / zeros;
        let window = bessel_i0(SINC_BETA * (1.0 - r * r).max(0.0).sqrt()) / norm;
        *w = (sinc * window) as f32;
    }
    table
});

/// Modified Bessel function of the first kind, order 0 (power series; for the Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0f64, 1.0f64);
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1.0e-12 {
            break;
        }
    }
    sum
}

impl AudioClip {
    /// Stereo sample at `time_secs` for a reader that advances `step` clip frames per output
    /// frame (`pitch * clip rate / output rate`; `1.0` or less reads a single interpolated point).
    /// Time is `f64` so that positions far into a long clip still resolve to the right sample. A
    /// looping read wraps from the last frame to the first; a one-shot read holds the first and
    /// last frames outside the clip. A mono clip gives the same sample on both sides.
    #[inline]
    pub(crate) fn sample_stereo_stepped(&self, time_secs: f64, looping: bool, step: f64) -> [f32; 2] {
        let n = self.len_frames();
        let (l, r) = (&self.samples_left[..n], &self.right()[..n]);
        read_stepped(n, self.sample_rate, time_secs, looping, step, |i| [l[i], r[i]])
    }
}

/// The resampling read of [`AudioClip::sample_stereo_stepped`] on any clip of `n` frames at
/// `sample_rate`: `frame(i)` gives clip frame `i < n` as `[left, right]` (decoded samples, or a
/// compressed clip's decoded blocks), so every kind of clip plays with the same arithmetic.
#[inline]
pub(crate) fn read_stepped(
    n: usize,
    sample_rate: u32,
    time_secs: f64,
    looping: bool,
    step: f64,
    mut frame: impl FnMut(usize) -> [f32; 2],
) -> [f32; 2] {
    if n == 0 {
        return [0.0, 0.0];
    }
    let pos = time_secs.max(0.0) * sample_rate as f64;
    let pos = if looping { pos.rem_euclid(n as f64) } else { pos.min((n - 1) as f64) };
    if step.is_nan() || step <= 1.0 + SNAP_FRAMES {
        return hermite_at(pos, n, looping, &mut frame);
    }
    let low_passed = sinc_at(pos, n, looping, step, &mut frame);
    let blend = (step - 1.0) / STEP_BLEND;
    if blend >= 1.0 {
        return low_passed;
    }
    let plain = hermite_at(pos, n, looping, &mut frame);
    let a = blend as f32;
    [
        plain[0] + (low_passed[0] - plain[0]) * a,
        plain[1] + (low_passed[1] - plain[1]) * a,
    ]
}

/// Low-passed read at `pos` clip frames for a reader advancing `step > 1` frames per output
/// frame (`n > 0` frames): the weighted mean of every clip frame within the kernel's reach,
/// weighted by the kernel stretched by `step`.
#[inline]
fn sinc_at(pos: f64, n: usize, looping: bool, step: f64, frame: &mut impl FnMut(usize) -> [f32; 2]) -> [f32; 2] {
    let table: &[f32; SINC_TABLE_LEN] = &SINC_TABLE;
    // Reach of the kernel in clip frames, and table entries per clip frame of distance.
    let reach = (step * SINC_ZEROS as f64).min((MAX_TAPS / 2) as f64);
    let scale = (SINC_ZEROS * SINC_RES) as f64 / reach;
    // Every clip frame strictly inside `pos +- reach` (the kernel is 0 at the ends).
    let first = (pos - reach).floor() as i64 + 1;
    let last = (pos + reach).ceil() as i64 - 1;
    // Table position of `first`, advanced by `scale` per frame (its sign flips at `pos`).
    let mut d = ((first as f64 - pos) * scale) as f32;
    let dd = scale as f32;
    let (mut acc_l, mut acc_r, mut weight) = (0.0f32, 0.0f32, 0.0f32);
    let mut tap = |[sl, sr]: [f32; 2]| {
        let u = d.abs();
        let i = (u as usize).min(SINC_TABLE_LEN - 2);
        let w = table[i] + (table[i + 1] - table[i]) * (u - i as f32);
        acc_l += sl * w;
        acc_r += sr * w;
        weight += w;
        d += dd;
    };
    if first >= 0 && last < n as i64 {
        for k in first as usize..last as usize + 1 {
            tap(frame(k));
        }
    } else {
        for j in first..=last {
            let k = if looping { j.rem_euclid(n as i64) } else { j.clamp(0, n as i64 - 1) } as usize;
            tap(frame(k));
        }
    }
    if weight > 0.0 { [acc_l / weight, acc_r / weight] } else { [0.0, 0.0] }
}

/// Catmull-Rom interpolation at `pos` clip frames (`n > 0` frames).
#[inline]
fn hermite_at(pos: f64, n: usize, looping: bool, frame: &mut impl FnMut(usize) -> [f32; 2]) -> [f32; 2] {
    let floor = pos.floor();
    let frac = pos - floor;
    let base = floor as i64;
    let at = |k: i64| -> usize {
        if looping { (base + k).rem_euclid(n as i64) as usize } else { (base + k).clamp(0, n as i64 - 1) as usize }
    };
    if frac < SNAP_FRAMES {
        return frame(at(0));
    }
    if frac > 1.0 - SNAP_FRAMES {
        return frame(at(1));
    }
    let (ym, y0, y1, y2) = (frame(at(-1)), frame(at(0)), frame(at(1)), frame(at(2)));
    let f = frac as f32;
    let tap = |c: usize| -> f32 {
        let (ym, y0, y1, y2) = (ym[c], y0[c], y1[c], y2[c]);
        let c1 = 0.5 * (y1 - ym);
        let c2 = ym - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym) + 1.5 * (y0 - y1);
        ((c3 * f + c2) * f + c1) * f + y0
    };
    [tap(0), tap(1)]
}
