//! Play-time resampling of [`AudioClip`]s.
//!
//! Clips keep the sample rate they were made or recorded at; every voice, deck track and emitter
//! reads its clip at the output rate times its pitch. A read uses a 4-point, 3rd-order Hermite
//! (Catmull-Rom) interpolator. When it advances by more than one source frame per output frame
//! (pitched up, or a clip rate above the output rate), up to [`MAX_TAPS`] linearly interpolated
//! reads spread over the skipped span are averaged with triangular weights instead, which
//! low-passes the clip before it is decimated. A read that lands on a source frame returns that
//! frame unchanged.

use crate::AudioClip;

/// A read position closer than this to a source frame returns the frame itself (a clip at the
/// output rate and pitch 1 is passed through sample for sample).
const SNAP_FRAMES: f64 = 1.0e-6;
/// Most interpolated reads averaged for one output frame when decimating (enough for one read
/// per source frame up to a step of 4, the highest pitch at a matching rate).
const MAX_TAPS: usize = 8;
/// The decimation low-pass fades in between a step of 1 and `1 + STEP_BLEND` source frames per
/// output frame, so a 48 kHz clip on a 44.1 kHz device (step 1.09) is hardly filtered and a
/// pitch sweep has no jump in tone.
const STEP_BLEND: f64 = 0.5;

impl AudioClip {
    /// Stereo sample at `time_secs` for a reader that advances `step` source frames per output
    /// frame (`pitch * clip rate / output rate`; `1.0` or less reads a single interpolated
    /// point). Time is `f64` so that positions far into a long clip still resolve to the right
    /// sample. A looping read wraps from the last frame to the first; a one-shot read holds the
    /// first and last frames outside the clip.
    #[inline]
    pub(crate) fn sample_stereo_stepped(&self, time_secs: f64, looping: bool, step: f64) -> [f32; 2] {
        let n = self.len_frames();
        if n == 0 {
            return [0.0, 0.0];
        }
        let pos = time_secs.max(0.0) * self.sample_rate as f64;
        let pos = if looping { pos.rem_euclid(n as f64) } else { pos.min((n - 1) as f64) };
        // Half-width (source frames) of the triangular decimation kernel.
        let half = if step > 1.0 + SNAP_FRAMES && step.is_finite() {
            step * ((step - 1.0) / STEP_BLEND).min(1.0)
        } else {
            0.0
        };
        if half <= 0.0 {
            return self.hermite_at(pos, n, looping);
        }
        let taps = ((2.0 * half).ceil() as usize).clamp(2, MAX_TAPS);
        let mut acc = [0.0f32; 2];
        let mut weight = 0.0f32;
        for k in 0..taps {
            // Tap centres at -1 + (2k + 1) / taps of the half-width: evenly spread, none on the
            // kernel's zero-weight ends.
            let u = (2 * k + 1) as f64 / taps as f64 - 1.0;
            let w = (1.0 - u.abs()) as f32;
            let s = self.linear_at(pos + u * half, n, looping);
            acc[0] += s[0] * w;
            acc[1] += s[1] * w;
            weight += w;
        }
        [acc[0] / weight, acc[1] / weight]
    }

    /// 2-point interpolation at `pos` source frames (`n = len_frames() > 0`), for the taps of the
    /// decimation kernel, whose own low-pass makes a longer interpolator pointless.
    #[inline]
    fn linear_at(&self, pos: f64, n: usize, looping: bool) -> [f32; 2] {
        let floor = pos.floor();
        let f = (pos - floor) as f32;
        let base = floor as i64;
        let (i0, i1) = if looping {
            (base.rem_euclid(n as i64) as usize, (base + 1).rem_euclid(n as i64) as usize)
        } else {
            (base.clamp(0, n as i64 - 1) as usize, (base + 1).clamp(0, n as i64 - 1) as usize)
        };
        let (l, r) = (&self.samples_left, &self.samples_right);
        [l[i0] + (l[i1] - l[i0]) * f, r[i0] + (r[i1] - r[i0]) * f]
    }

    /// Catmull-Rom interpolation at `pos` source frames (`n = len_frames() > 0`).
    #[inline]
    fn hermite_at(&self, pos: f64, n: usize, looping: bool) -> [f32; 2] {
        let floor = pos.floor();
        let frac = pos - floor;
        let base = floor as i64;
        let at = |k: i64| -> usize {
            if looping { (base + k).rem_euclid(n as i64) as usize } else { (base + k).clamp(0, n as i64 - 1) as usize }
        };
        if frac < SNAP_FRAMES {
            let i = at(0);
            return [self.samples_left[i], self.samples_right[i]];
        }
        if frac > 1.0 - SNAP_FRAMES {
            let i = at(1);
            return [self.samples_left[i], self.samples_right[i]];
        }
        let (im, i0, i1, i2) = (at(-1), at(0), at(1), at(2));
        let f = frac as f32;
        let tap = |s: &[f32]| -> f32 {
            let (ym, y0, y1, y2) = (s[im], s[i0], s[i1], s[i2]);
            let c1 = 0.5 * (y1 - ym);
            let c2 = ym - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
            let c3 = 0.5 * (y2 - ym) + 1.5 * (y0 - y1);
            ((c3 * f + c2) * f + c1) * f + y0
        };
        [tap(&self.samples_left), tap(&self.samples_right)]
    }
}
