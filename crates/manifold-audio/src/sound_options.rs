//! How a sound made in memory is registered ([`crate::AudioCenter::register_sound_with`]): bus,
//! looping, entry gain, random pitch variation and distance rolloff.

use crate::{AudioBus, AudioClip, DEFAULT_ROLLOFF, MIN_AUDIBLE_GAIN, VorbisClip};

/// Largest [`SoundOptions::pitch_variance`].
pub const MAX_PITCH_VARIANCE: f32 = 0.9;

/// Options of a sound registered from memory. Build it with [`SoundOptions::new`] and the
/// `with_*` methods (the struct is `#[non_exhaustive]`: more options may follow).
///
/// ```
/// use manifold_audio::{AudioBus, SoundOptions};
/// let opts = SoundOptions::new(AudioBus::Sfx, false).with_gain(0.7).with_pitch_variance(0.08).with_rolloff(0.1);
/// assert!(opts.check().is_ok());
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SoundOptions {
    pub bus: AudioBus,
    pub looping: bool,
    /// Gain of the catalog entry (`AudioAssetEntry::default_gain`), multiplied with the gain
    /// the sound is played at. Finite and `>= 0`; default 1.
    pub gain: f32,
    /// Random playback-rate variation per one-shot play (`AudioAssetEntry::pitch_variance`):
    /// each play picks a rate of `1 +/- pitch_variance`, which the mixer keeps within
    /// `0.75..=1.35`. `0..=0.9`; default 0 (every play sounds the same). Loops on the ambience
    /// deck, score layers and emitters ignore it.
    pub pitch_variance: f32,
    /// Distance attenuation `1 / (1 + rolloff * d^2)` (`d` in cells) of positional plays of
    /// this sound. `None` (the default) is the engine's [`DEFAULT_ROLLOFF`] (0.35); a smaller
    /// value carries farther and `0` does not fade with distance at all. Finite and `>= 0`.
    pub rolloff: Option<f32>,
}

impl Default for SoundOptions {
    /// The sfx bus, not looping, gain 1, no pitch variation, the default rolloff.
    fn default() -> Self {
        Self::new(AudioBus::Sfx, false)
    }
}

impl SoundOptions {
    /// What `register_sound(slug, clip, bus, looping)` uses: gain 1, no pitch variation, the
    /// default rolloff.
    pub fn new(bus: AudioBus, looping: bool) -> Self {
        Self { bus, looping, gain: 1.0, pitch_variance: 0.0, rolloff: None }
    }

    pub fn with_gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    pub fn with_pitch_variance(mut self, pitch_variance: f32) -> Self {
        self.pitch_variance = pitch_variance;
        self
    }

    pub fn with_rolloff(mut self, rolloff: f32) -> Self {
        self.rolloff = Some(rolloff);
        self
    }

    /// The rolloff positional plays use: [`SoundOptions::rolloff`] or [`DEFAULT_ROLLOFF`].
    pub fn effective_rolloff(&self) -> f32 {
        self.rolloff.unwrap_or(DEFAULT_ROLLOFF)
    }

    /// The first option that is out of range, naming the field and the value.
    pub fn check(&self) -> Result<(), String> {
        if !self.gain.is_finite() || self.gain < 0.0 {
            return Err(format!("gain {} is not a finite number >= 0", self.gain));
        }
        if !self.pitch_variance.is_finite() || !(0.0..=MAX_PITCH_VARIANCE).contains(&self.pitch_variance) {
            return Err(format!("pitch_variance {} is outside 0..={MAX_PITCH_VARIANCE}", self.pitch_variance));
        }
        if let Some(r) = self.rolloff
            && (!r.is_finite() || r < 0.0)
        {
            return Err(format!("rolloff {r} is not a finite number >= 0"));
        }
        Ok(())
    }

    /// Why `clip` cannot be registered under `slug` with these options, if it cannot: an empty
    /// slug, a clip with no samples, a sample rate of 0 (a meaningless duration), a non-finite
    /// sample (it would turn the whole mix into NaN) or an option out of range.
    pub fn check_sound(&self, slug: &str, clip: &AudioClip) -> Result<(), String> {
        if slug.is_empty() {
            Err("the slug is empty".into())
        } else if clip.is_empty() {
            Err("the clip has no samples".into())
        } else if clip.sample_rate == 0 {
            Err("the clip's sample rate is 0".into())
        } else if !clip.samples_left.iter().chain(&clip.samples_right).all(|s| s.is_finite()) {
            Err("the clip has a non-finite sample".into())
        } else {
            self.check()
        }
    }

    /// [`SoundOptions::check_sound`] for a clip kept compressed: an empty slug, a clip with no
    /// frames, a sample rate of 0 or an option out of range (decoded Vorbis samples are always
    /// finite).
    pub fn check_compressed_sound(&self, slug: &str, clip: &VorbisClip) -> Result<(), String> {
        if slug.is_empty() {
            Err("the slug is empty".into())
        } else if clip.is_empty() {
            Err("the clip has no samples".into())
        } else if clip.sample_rate() == 0 {
            Err("the clip's sample rate is 0".into())
        } else {
            self.check()
        }
    }
}

/// [`crate::audible_distance`] for a given rolloff: the distance (cells) beyond which a
/// positional sound of `gain` (the play gain times the entry's gain) is inaudible,
/// `sqrt(max(gain / MIN_AUDIBLE_GAIN - 1, 0) / rolloff)`. 0 for `gain <= MIN_AUDIBLE_GAIN` or
/// NaN; infinite for an audible sound whose `rolloff` is 0 (or negative or NaN): it does not
/// fade with distance.
pub fn audible_distance_with(gain: f32, rolloff: f32) -> f32 {
    if gain.is_nan() || gain <= MIN_AUDIBLE_GAIN {
        return 0.0;
    }
    if rolloff.is_nan() || rolloff <= 0.0 {
        return f32::INFINITY;
    }
    ((gain / MIN_AUDIBLE_GAIN - 1.0) / rolloff).sqrt()
}
