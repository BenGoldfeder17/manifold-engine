//! The output limiter: the last stage of [`AudioCenter::render_stereo`](crate::AudioCenter::render_stereo).

use serde::{Deserialize, Serialize};

/// Level at which [`OutputLimiter::Knee`] starts to bend: below it the mix passes unchanged.
pub const LIMITER_KNEE: f32 = 0.7;

/// How the summed mix is kept inside `-1..=1`, per channel and per sample (no attack or release:
/// each sample is shaped on its own).
///
/// | summed mix | `Tanh` | `Knee` | `Clip` |
/// |---|---|---|---|
/// | 0.25 | 0.245 | 0.25 | 0.25 |
/// | 0.5 | 0.462 | 0.5 | 0.5 |
/// | 0.707 | 0.609 | 0.707 | 0.707 |
/// | 1.0 | 0.762 | 0.928 | 1.0 |
/// | 2.0 | 0.964 | 1.000 | 1.0 |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputLimiter {
    /// `tanh(x)` (the default, and what the engine has always done). It never clips and has no
    /// corner, but it is never transparent either: it compresses from the first sample
    /// (0.5 comes out 0.7 dB low, 0.707 comes out 1.3 dB low, 1.0 comes out 2.4 dB low).
    #[default]
    Tanh,
    /// Unchanged up to [`LIMITER_KNEE`] (0.7, about -3 dBFS), then a `tanh` curve scaled into
    /// the remaining headroom: `0.7 + 0.3 * tanh((|x| - 0.7) / 0.3)`. Smooth at the knee and
    /// never beyond `1`.
    Knee,
    /// A hard clamp to `-1..=1`: unchanged below full scale, distorted above it.
    Clip,
}

impl OutputLimiter {
    /// One sample through the limiter. NaN stays NaN.
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            OutputLimiter::Tanh => x.tanh(),
            OutputLimiter::Knee => {
                let a = x.abs();
                if a <= LIMITER_KNEE {
                    x
                } else {
                    let room = 1.0 - LIMITER_KNEE;
                    (LIMITER_KNEE + room * ((a - LIMITER_KNEE) / room).tanh()).copysign(x)
                }
            }
            OutputLimiter::Clip => x.clamp(-1.0, 1.0),
        }
    }
}
