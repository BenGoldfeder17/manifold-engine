//! Diegetic emitters: looping sources placed in the world (a radio, a machine, a fountain).
//!
//! Gameplay owns the positions; every frame it resolves each emitter relative to the listener
//! (the player, or view 0's game camera when one is set) through portals
//! (`manifold_core::view::hear`) and sends one [`EmitterFrame`] per emitter.
//! The Audio Center keeps one looping voice per emitter id, glides its gain and pan toward the
//! latest values (no zipper noise when the player moves or crosses a portal), and fades out
//! emitters that are no longer listed. Each emitter keeps its own loop position, so walking out
//! of earshot and back does not restart the loop. Its loop position advances at the frame's
//! `pitch` (playback rate), which takes effect at the next frame without a glide.
//!
//! At most [`MAX_EMITTERS`] play at once. An emitter that is out of earshot (listed with gain
//! `0`) gives up its slot once it has faded to silence; its loop position is remembered (on the
//! game thread) and continues from where the loop would be when it is heard again. When every
//! slot is taken, a new emitter louder than the quietest playing one makes that one fade out and
//! takes its slot once it is silent (a few game frames); a quieter newcomer waits.

use crate::{AudioBus, AudioCenter};

/// Most emitters heard at once (see the module documentation for who gets a slot).
pub const MAX_EMITTERS: usize = 16;
/// Glide time of emitter gain and pan.
const GLIDE_SECS: f64 = 0.03;
/// Gain below which a fading emitter counts as silent and its slot is freed.
const SILENT: f32 = 1.0e-4;

/// One emitter as heard this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterFrame {
    /// Stable id (the same id with the same sound keeps the same loop position; another sound
    /// fades the old one out and starts the new one).
    pub id: String,
    /// Looping clip slug.
    pub sound: String,
    /// Gain after distance attenuation (`0` = out of earshot this frame).
    pub gain: f32,
    /// `-1` left .. `1` right.
    pub pan: f32,
    /// Playback rate: `1` as recorded, `2` an octave up and twice as fast. Clamped to
    /// `0.25..=4.0`; NaN plays at `1`. Changing it on a playing emitter retunes it in place.
    pub pitch: f32,
}

impl Default for EmitterFrame {
    /// Empty id and sound, gain `0`, centred, pitch `1`.
    fn default() -> Self {
        EmitterFrame { id: String::new(), sound: String::new(), gain: 0.0, pan: 0.0, pitch: 1.0 }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Emitter {
    id: String,
    clip_id: u16,
    bus: AudioBus,
    cursor: f64,
    gain: f32,
    gain_target: f32,
    pan: f32,
    pan_target: f32,
    /// Playback rate (clamped), set from the frame each update.
    pitch: f32,
    listed: bool,
}

/// Loop position of an emitter that gave up its slot while out of earshot (game thread only).
#[derive(Clone, Debug)]
pub(crate) struct ParkedEmitter {
    id: String,
    clip_id: u16,
    cursor: f64,
    clock: u64,
    /// Playback rate when it was parked: the loop moves on at this rate while parked.
    pitch: f32,
    listed: bool,
}

impl AudioCenter {
    /// Update the diegetic emitters for this frame (see [`EmitterFrame`]). Emitters not in
    /// `frames` fade out and are dropped once silent; emitters listed with gain `0` give up
    /// their slot once silent and keep their loop position. Game thread only.
    pub fn update_emitters(&mut self, frames: &[EmitterFrame]) {
        for e in &mut self.emitters {
            e.listed = false;
        }
        for p in &mut self.parked_emitters {
            p.listed = false;
        }
        // Emitters that want a slot: (frame index, clip, bus, target gain, pan).
        let mut wanting: Vec<(usize, u16, AudioBus, f32, f32)> = Vec::new();
        for (fi, f) in frames.iter().enumerate() {
            let Some(entry) = self.entry(&f.sound).cloned() else {
                self.warn_once(format!("emitter '{}': unknown sound '{}'", f.id, f.sound));
                continue;
            };
            let gain = if f.gain.is_finite() { f.gain } else { 0.0 };
            let pan = if f.pan.is_finite() { f.pan.clamp(-1.0, 1.0) } else { 0.0 };
            // Gains are in catalog units: the clip's default gain applies.
            let raw_target = gain * entry.default_gain;
            let target = if raw_target.is_finite() { raw_target.clamp(0.0, 1.5) } else { 0.0 };
            // Same id and same sound: the same emitter. The same id with another sound does not
            // match, so the old one fades out as unlisted and the new sound starts.
            if let Some(e) = self.emitters.iter_mut().find(|e| e.id == f.id && e.clip_id == entry.clip_id) {
                e.listed = true;
                e.gain_target = target;
                e.pan_target = pan;
                e.pitch = crate::clamp_pitch(f.pitch);
                continue;
            }
            if let Some(p) = self.parked_emitters.iter_mut().find(|p| p.id == f.id && p.clip_id == entry.clip_id) {
                p.listed = true;
            }
            if gain > 0.0 && target > 0.0 {
                wanting.push((fi, entry.clip_id, entry.bus, target, pan));
            }
        }
        for e in &mut self.emitters {
            if !e.listed {
                e.gain_target = 0.0;
            }
        }
        // Silent emitters give up their slots: unlisted ones are dropped, listed ones out of
        // earshot are parked with their loop position.
        let clock = self.clock;
        let mut i = 0;
        while i < self.emitters.len() {
            let e = &self.emitters[i];
            if e.gain_target <= 0.0 && e.gain <= SILENT {
                let e = self.emitters.remove(i);
                if e.listed {
                    self.parked_emitters.push(ParkedEmitter {
                        id: e.id,
                        clip_id: e.clip_id,
                        cursor: e.cursor,
                        clock,
                        pitch: e.pitch,
                        listed: true,
                    });
                }
            } else {
                i += 1;
            }
        }
        // Parked positions are kept only while the game still lists the emitter.
        self.parked_emitters.retain(|p| p.listed);
        // Newcomers, loudest first (ties in the order given).
        wanting.sort_by(|a, b| b.3.total_cmp(&a.3));
        let mut yielding: Vec<usize> = Vec::new();
        for (fi, clip_id, bus, target, pan) in wanting {
            if self.emitters.len() >= MAX_EMITTERS {
                // The quietest emitter not already yielding gives way to a louder newcomer: it
                // fades out now and its slot is taken once it is silent.
                let quietest = self
                    .emitters
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| !yielding.contains(k))
                    .min_by(|a, b| a.1.gain_target.total_cmp(&b.1.gain_target).then(a.1.gain.total_cmp(&b.1.gain)))
                    .map(|(k, _)| k);
                let Some(q) = quietest.filter(|&q| self.emitters[q].gain_target < target) else {
                    continue;
                };
                if self.emitters[q].gain > SILENT {
                    self.emitters[q].gain_target = 0.0;
                    yielding.push(q);
                    continue;
                }
                let old = self.emitters.remove(q);
                for y in &mut yielding {
                    if *y > q {
                        *y -= 1;
                    }
                }
                if old.listed {
                    self.parked_emitters.push(ParkedEmitter {
                        id: old.id,
                        clip_id: old.clip_id,
                        cursor: old.cursor,
                        clock,
                        pitch: old.pitch,
                        listed: true,
                    });
                }
            }
            let f = &frames[fi];
            // Back in earshot: continue the loop where it would be now (at the rate it was
            // playing at when it was parked).
            let mut cursor = 0.0;
            if let Some(k) = self.parked_emitters.iter().position(|p| p.id == f.id && p.clip_id == clip_id) {
                let p = self.parked_emitters.remove(k);
                let dur = self.clips.get(&clip_id).map(|c| c.duration_secs_f64()).unwrap_or(0.0);
                let pos = p.cursor + clock.saturating_sub(p.clock) as f64 / self.sample_rate as f64 * p.pitch as f64;
                cursor = if dur > 0.0 { pos.rem_euclid(dur) } else { 0.0 };
            }
            self.emitters.push(Emitter {
                id: f.id.clone(),
                clip_id,
                bus,
                cursor,
                gain: 0.0,
                gain_target: target,
                pan,
                pan_target: pan,
                pitch: crate::clamp_pitch(f.pitch),
                listed: true,
            });
        }
    }

    /// `(id, clip slug, current gain)` of every emitter holding a slot.
    pub fn emitter_status(&self) -> Vec<(String, String, f32)> {
        self.emitters
            .iter()
            .map(|e| {
                let slug = self
                    .id_to_entry
                    .get(&e.clip_id)
                    .and_then(|&i| self.entries.get(i))
                    .map(|x| x.id.clone())
                    .unwrap_or_default();
                (e.id.clone(), slug, e.gain)
            })
            .collect()
    }

    /// Mix every emitter for one output frame (audio callback; no allocation for decoded clips,
    /// while an emitter of a compressed clip decodes and allocates when it reaches a block that
    /// is not cached, see [`crate::VorbisClip`]). `bus_gains` are the effective gains of
    /// `[sfx, ambience, music, ui]`.
    pub(crate) fn render_emitters(&mut self, dt: f64, bus_gains: [f32; 4]) -> [f32; 2] {
        let k = (dt / GLIDE_SECS).min(1.0) as f32;
        let mut out = [0.0f32; 2];
        for e in &mut self.emitters {
            e.gain += (e.gain_target - e.gain) * k;
            e.pan += (e.pan_target - e.pan) * k;
            let Some(clip) = self.clips.get(&e.clip_id) else { continue };
            let s = clip.sample_stereo_stepped(e.cursor, true, dt * e.pitch as f64 * clip.sample_rate() as f64);
            let dur = clip.duration_secs_f64();
            e.cursor += dt * e.pitch as f64;
            if dur > 0.0 && e.cursor >= dur {
                e.cursor = e.cursor.rem_euclid(dur);
            }
            let bus_g = match e.bus {
                AudioBus::Ambience => bus_gains[1],
                AudioBus::Music => bus_gains[2],
                AudioBus::Ui => bus_gains[3],
                _ => bus_gains[0],
            };
            let l_pan = ((1.0 - e.pan) * 0.5).sqrt();
            let r_pan = ((1.0 + e.pan) * 0.5).sqrt();
            out[0] += s[0] * e.gain * bus_g * l_pan;
            out[1] += s[1] * e.gain * bus_g * r_pan;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AudioClip;

    #[test]
    fn update_emitters_sanitizes_non_finite_gain_and_pan() {
        let sr = 8_000u32;
        let mut ac = AudioCenter::new(sr);
        ac.ambient_hum_gain = 0.0;
        let clip = AudioClip::from_mono(vec![0.5; sr as usize], sr);
        let id = ac.register_sound("hum", clip, AudioBus::Ambience, true);
        assert_ne!(id, u16::MAX);
        let mk = |id: &str, gain, pan| EmitterFrame { id: id.into(), sound: "hum".into(), gain, pan, pitch: 1.0 };

        // New emitter with NaN pan sanitizes pan to center and renders finite audio.
        ac.update_emitters(&[mk("radio", 0.8, f32::NAN)]);
        let mut out = vec![0.0f32; 400];
        ac.render_stereo(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(out.iter().any(|s| s.abs() > 0.01));

        // Updating an active emitter with NaN gain and NaN pan must not latch NaN; it fades out
        // cleanly and produces only finite samples.
        let nan_frames = [mk("radio", f32::NAN, f32::NAN), mk("ghost", f32::NAN, f32::NAN)];
        ac.update_emitters(&nan_frames);
        let mut fade = vec![0.0f32; sr as usize];
        ac.render_stereo(&mut fade);
        assert!(fade.iter().all(|s| s.is_finite()));
        ac.update_emitters(&nan_frames);
        assert!(ac.emitter_status().iter().all(|(_, _, g)| g.is_finite()));
        assert!(ac.emitter_status().is_empty(), "emitter with NaN gain should fade to silence and park");
    }
}
