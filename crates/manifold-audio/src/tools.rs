//! Offline audio editing tools (`manifold audio cut` and `manifold audio loop`): split field
//! recordings into individual clips by loudness and carve clean, crossfaded seamless loops.

use crate::{AudioClip, decode_ogg_report, decode_wav, encode_wav_pcm16};

use std::f32::consts::{FRAC_PI_2, PI};
use std::fs;
use std::path::Path;

/// Decode a `.wav` or `.ogg` file from disk into an [`AudioClip`]. An Ogg Vorbis file with
/// damaged packets still decodes ([`crate::decode_ogg_report`]); what was skipped is printed on
/// stderr. Use [`decode_audio_file_report`] to get those lines instead.
pub fn decode_audio_file(path: &Path) -> Result<AudioClip, String> {
    let (clip, warnings) = decode_audio_file_report(path)?;
    for w in warnings {
        eprintln!("manifold-audio: '{}': {w}", path.display());
    }
    Ok(clip)
}

/// [`decode_audio_file`] that returns the decoder's warnings (skipped Vorbis packets, decoding
/// that stopped early) instead of printing them; empty for a clean file and for every WAV.
pub fn decode_audio_file_report(path: &Path) -> Result<(AudioClip, Vec<String>), String> {
    let bytes = fs::read(path).map_err(|e| format!("failed reading '{}': {e}", path.display()))?;
    let ogg = |bytes: &[u8]| {
        decode_ogg_report(bytes).map(|d| {
            let warnings = d.warnings();
            (d.clip, warnings)
        })
    };
    if bytes.len() >= 4 && &bytes[..4] == b"RIFF" {
        return decode_wav(&bytes).map(|c| (c, Vec::new()));
    }
    if bytes.len() >= 4 && &bytes[..4] == b"OggS" {
        return ogg(&bytes);
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "wav" => decode_wav(&bytes).map(|c| (c, Vec::new())),
        "ogg" => ogg(&bytes),
        _ => Err(format!("unsupported audio format for '{}' (expected .wav or .ogg)", path.display())),
    }
}

/// Encode an [`AudioClip`] to 16-bit PCM WAV bytes (mono for a mono clip or when left == right,
/// else stereo).
pub fn encode_clip_wav(clip: &AudioClip) -> Vec<u8> {
    let n = clip.len_frames();
    let right = clip.right();
    let mono = clip.is_mono() || clip.samples_left[..n].iter().zip(&right[..n]).all(|(l, r)| (l - r).abs() <= 1.0e-6);
    if mono {
        encode_wav_pcm16(&clip.samples_left[..n], clip.sample_rate.max(1), 1)
    } else {
        let mut interleaved = Vec::with_capacity(n * 2);
        for i in 0..n {
            interleaved.push(clip.samples_left[i]);
            interleaved.push(right[i]);
        }
        encode_wav_pcm16(&interleaved, clip.sample_rate.max(1), 2)
    }
}

/// Parameters for [`cut_audio_by_loudness`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioCutOptions {
    /// Windowed RMS amplitude threshold (0..1) above which a segment is considered active.
    pub threshold: f32,
    /// Minimum continuous silence (seconds) required to split two active segments.
    pub min_silence_secs: f32,
    /// Active segments shorter than this duration (seconds) are discarded as clicks/noise.
    pub min_clip_secs: f32,
    /// Extra audio kept before and after each detected active region (seconds).
    pub pad_secs: f32,
    /// Edge fade-in/fade-out length (seconds) applied to prevent boundary clicks.
    pub fade_secs: f32,
}

impl Default for AudioCutOptions {
    fn default() -> Self {
        Self { threshold: 0.03, min_silence_secs: 0.15, min_clip_secs: 0.08, pad_secs: 0.02, fade_secs: 0.01 }
    }
}

/// One segment extracted by [`cut_audio_by_loudness`].
#[derive(Clone, Debug)]
pub struct AudioCutSegment {
    pub start_secs: f32,
    pub end_secs: f32,
    pub peak: f32,
    pub clip: AudioClip,
}

/// Split a recording into individual non-silent clips by windowed RMS loudness. The clips of a
/// mono recording are mono.
pub fn cut_audio_by_loudness(clip: &AudioClip, opts: &AudioCutOptions) -> Vec<AudioCutSegment> {
    let n = clip.len_frames();
    let clip_right = clip.right();
    let sr = clip.sample_rate;
    if n == 0 || sr == 0 {
        return Vec::new();
    }
    let threshold = if opts.threshold.is_finite() { opts.threshold.clamp(1.0e-5, 1.0) } else { 0.03 };
    let min_silence_secs = if opts.min_silence_secs.is_finite() { opts.min_silence_secs.max(0.0) } else { 0.15 };
    let min_clip_secs = if opts.min_clip_secs.is_finite() { opts.min_clip_secs.max(0.0) } else { 0.08 };
    let pad_secs = if opts.pad_secs.is_finite() { opts.pad_secs.max(0.0) } else { 0.02 };
    let fade_secs = if opts.fade_secs.is_finite() { opts.fade_secs.max(0.0) } else { 0.01 };

    // 10 ms RMS analysis frames.
    let win = ((sr as f32 * 0.01).round() as usize).max(1);
    let num_frames = n.div_ceil(win);
    let mut active = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let s = f * win;
        let e = (s + win).min(n);
        let mut sum_sq = 0.0f32;
        for i in s..e {
            let m = 0.5 * (clip.samples_left[i] + clip_right[i]);
            sum_sq += m * m;
        }
        let rms = (sum_sq / (e - s).max(1) as f32).sqrt();
        active.push(rms >= threshold);
    }

    // Bridge short silent gaps (< min_silence_secs) inside an active call.
    let min_silence_frames = ((min_silence_secs * sr as f32) / win as f32).round() as usize;
    let mut idx = 0;
    while idx < num_frames {
        if active[idx] {
            idx += 1;
            continue;
        }
        let gap_start = idx;
        while idx < num_frames && !active[idx] {
            idx += 1;
        }
        let gap_len = idx - gap_start;
        if gap_start > 0 && idx < num_frames && gap_len < min_silence_frames {
            for slot in &mut active[gap_start..idx] {
                *slot = true;
            }
        }
    }

    let min_clip_samples = (min_clip_secs * sr as f32).round() as usize;
    let pad_samples = (pad_secs * sr as f32).round() as usize;
    let fade_samples = (fade_secs * sr as f32).round() as usize;

    let mut out = Vec::new();
    let mut i = 0;
    while i < num_frames {
        if !active[i] {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < num_frames && active[i] {
            i += 1;
        }
        let raw_s = run_start * win;
        let raw_e = (i * win).min(n);
        if raw_e.saturating_sub(raw_s) < min_clip_samples {
            continue;
        }
        let s = raw_s.saturating_sub(pad_samples);
        let e = (raw_e + pad_samples).min(n);
        let mut left = clip.samples_left[s..e].to_vec();
        let mut right = clip_right[s..e].to_vec();
        let len = left.len();
        let fade = fade_samples.min(len / 2);
        for k in 0..fade {
            let g = k as f32 / fade.max(1) as f32;
            left[k] *= g;
            right[k] *= g;
            let tail = len - 1 - k;
            left[tail] *= g;
            right[tail] *= g;
        }
        let peak = left.iter().chain(&right).fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if clip.is_mono() {
            right = Vec::new();
        }
        out.push(AudioCutSegment {
            start_secs: s as f32 / sr as f32,
            end_secs: e as f32 / sr as f32,
            peak,
            clip: AudioClip { samples_left: left, samples_right: right, sample_rate: sr },
        });
    }
    out
}

/// Parameters for [`make_seamless_loop`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioLoopOptions {
    /// Desired duration of the output loop in seconds.
    pub target_secs: f32,
    /// Equal-power crossfade overlap at the loop seam in seconds.
    pub fade_secs: f32,
    /// Optional 1st-order high-pass cutoff in Hz (`<= 0` disables filtering).
    pub highpass_hz: f32,
    /// When `true`, apply a 3-tap anti-aliasing filter and halve the sample rate.
    pub half_rate: bool,
}

impl Default for AudioLoopOptions {
    fn default() -> Self {
        Self { target_secs: 2.0, fade_secs: 0.15, highpass_hz: 0.0, half_rate: false }
    }
}

fn highpass_first_order(samples: &mut [f32], cutoff_hz: f32, sample_rate: u32) {
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || sample_rate == 0 {
        return;
    }
    let dt = 1.0 / sample_rate as f32;
    let rc = 1.0 / (2.0 * PI * cutoff_hz);
    let alpha = rc / (rc + dt);
    let mut prev_x = 0.0f32;
    let mut prev_y = 0.0f32;
    for x in samples {
        let cur = if x.is_finite() { *x } else { 0.0 };
        let y = alpha * (prev_y + cur - prev_x);
        prev_x = cur;
        prev_y = y;
        *x = y;
    }
}

fn downsample_half(samples: &[f32]) -> Vec<f32> {
    let out_len = samples.len() / 2;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let c = i * 2;
        let a = if c > 0 { samples[c - 1] } else { samples[c] };
        let b = samples[c];
        let d = samples.get(c + 1).copied().unwrap_or(b);
        out.push(0.25 * a + 0.5 * b + 0.25 * d);
    }
    out
}

/// Extract the steadiest stretch of `clip`, apply optional high-pass / half-rate processing, and
/// equal-power crossfade the seam into a click-free loop. The loop of a mono clip is mono.
pub fn make_seamless_loop(clip: &AudioClip, opts: &AudioLoopOptions) -> Result<AudioClip, String> {
    let n = clip.len_frames();
    if n < 8 || clip.sample_rate == 0 {
        return Err("audio clip is too short or has a zero sample rate".into());
    }
    let mut left = clip.samples_left[..n].to_vec();
    let mut right = clip.right()[..n].to_vec();
    let mut sr = clip.sample_rate;

    if opts.highpass_hz.is_finite() && opts.highpass_hz > 0.0 {
        highpass_first_order(&mut left, opts.highpass_hz, sr);
        highpass_first_order(&mut right, opts.highpass_hz, sr);
    }
    if opts.half_rate && sr >= 2 && left.len() >= 16 {
        left = downsample_half(&left);
        right = downsample_half(&right);
        sr /= 2;
    }

    let len = left.len();
    let req_secs = if opts.target_secs.is_finite() && opts.target_secs > 0.05 { opts.target_secs } else { 2.0 };
    let req_fade = if opts.fade_secs.is_finite() && opts.fade_secs >= 0.0 { opts.fade_secs } else { 0.15 };

    let max_loop_samples = ((len as f32) / 1.15).floor().max(4.0) as usize;
    let loop_len = ((req_secs * sr as f32).round() as usize).clamp(4, max_loop_samples.min(len.saturating_sub(2)));
    let max_fade = (len - loop_len).min(loop_len / 2);
    let fade_len = ((req_fade * sr as f32).round() as usize).min(max_fade);
    let span = loop_len + fade_len;

    // Pick the steadiest non-silent window of length `span` by minimising sub-block RMS variance.
    let block = ((sr as f32 * 0.05).round() as usize).max(1);
    let num_blocks = len / block;
    let span_blocks = (span / block).max(1);
    let mut best_start = 0usize;
    if num_blocks > span_blocks {
        let mut block_rms = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let s = b * block;
            let e = (s + block).min(len);
            let mut sq = 0.0f32;
            for i in s..e {
                let m = 0.5 * (left[i] + right[i]);
                sq += m * m;
            }
            block_rms.push((sq / (e - s).max(1) as f32).sqrt());
        }
        let global_rms = block_rms.iter().sum::<f32>() / num_blocks as f32;
        let min_mean = global_rms * 0.15;
        let mut best_score = f32::INFINITY;
        let max_b = num_blocks - span_blocks;
        for b0 in 0..=max_b {
            let slice = &block_rms[b0..b0 + span_blocks];
            let mean = slice.iter().sum::<f32>() / span_blocks as f32;
            if mean < min_mean && global_rms > 1.0e-5 {
                continue;
            }
            let var = slice.iter().map(|&r| (r - mean) * (r - mean)).sum::<f32>() / span_blocks as f32;
            let rel_std = var.sqrt() / mean.max(1.0e-5);
            if rel_std < best_score {
                best_score = rel_std;
                best_start = b0 * block;
            }
        }
        best_start = best_start.min(len - span);
    }

    let mut out_l = left[best_start..best_start + loop_len].to_vec();
    let mut out_r = right[best_start..best_start + loop_len].to_vec();

    // Equal-power crossfade: blend the trailing `fade_len` samples past `loop_len` into the
    // leading `fade_len` samples so sample `loop_len - 1` flows smoothly into sample `0`.
    if fade_len > 0 {
        for k in 0..fade_len {
            let t = k as f32 / fade_len as f32;
            let w_head = (t * FRAC_PI_2).sin();
            let w_tail = (t * FRAC_PI_2).cos();
            let tail_i = best_start + loop_len + k;
            out_l[k] = out_l[k] * w_head + left[tail_i] * w_tail;
            out_r[k] = out_r[k] * w_head + right[tail_i] * w_tail;
        }
    }

    if clip.is_mono() {
        out_r = Vec::new();
    }
    Ok(AudioClip { samples_left: out_l, samples_right: out_r, sample_rate: sr })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_clip(sr: u32, secs: f32, freq: f32, amp: f32) -> AudioClip {
        let n = (sr as f32 * secs).round() as usize;
        let samples: Vec<f32> = (0..n).map(|i| (2.0 * PI * freq * i as f32 / sr as f32).sin() * amp).collect();
        AudioClip { samples_left: samples.clone(), samples_right: samples, sample_rate: sr }
    }

    #[test]
    fn cut_audio_splits_three_bursts_and_fades_edges() {
        let sr = 22_050;
        let n = sr * 3;
        let mut s = vec![0.0f32; n];
        // Three 0.25s bursts at 0.2s, 1.0s, 2.0s plus a tiny 0.02s click at 1.6s that must be skipped.
        for &(start, dur) in &[(0.2f32, 0.25f32), (1.0, 0.25), (1.6, 0.02), (2.0, 0.25)] {
            let i0 = (start * sr as f32) as usize;
            let i1 = ((start + dur) * sr as f32) as usize;
            for (k, slot) in s[i0..i1].iter_mut().enumerate() {
                *slot = (2.0 * PI * 440.0 * k as f32 / sr as f32).sin() * 0.5;
            }
        }
        let clip = AudioClip { samples_left: s.clone(), samples_right: s, sample_rate: sr as u32 };
        let segs = cut_audio_by_loudness(&clip, &AudioCutOptions::default());
        assert_eq!(segs.len(), 3, "expected 3 calls (skipping 20ms click), got {}", segs.len());
        for seg in &segs {
            assert!(seg.peak > 0.2);
            assert!(seg.clip.samples_left[0].abs() < 1.0e-5, "leading fade must start at 0");
            assert!(seg.clip.samples_left.last().unwrap().abs() < 1.0e-5, "trailing fade must end at 0");
        }
    }

    #[test]
    fn make_seamless_loop_picks_steady_stretch_and_supports_highpass_and_half_rate() {
        let sr = 22_050u32;
        let mut clip = sine_clip(sr, 4.0, 220.0, 0.3);
        // Inject a loud transient burst in the first 0.5s so the steady picker chooses the clean tail.
        for i in 0..(sr as usize / 2) {
            clip.samples_left[i] += if i % 40 < 20 { 0.6 } else { -0.6 };
            clip.samples_right[i] = clip.samples_left[i];
        }
        let looped = make_seamless_loop(
            &clip,
            &AudioLoopOptions { target_secs: 1.5, fade_secs: 0.15, highpass_hz: 60.0, half_rate: true },
        )
        .unwrap();
        assert_eq!(looped.sample_rate, sr / 2);
        assert!(looped.samples_left.iter().all(|v| v.is_finite()));
        let dur = looped.samples_left.len() as f32 / looped.sample_rate as f32;
        assert!((dur - 1.5).abs() < 0.05, "expected ~1.5s loop, got {dur}");
        // Peak should reflect the steady 0.3 sine, not the 0.9 transient burst.
        let peak = looped.samples_left.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(peak < 0.45, "steady window should avoid transient burst, peak={peak}");
        // WAV round-trip works cleanly.
        let wav = encode_clip_wav(&looped);
        let decoded = decode_wav(&wav).unwrap();
        assert_eq!(decoded.sample_rate, looped.sample_rate);
    }
}
