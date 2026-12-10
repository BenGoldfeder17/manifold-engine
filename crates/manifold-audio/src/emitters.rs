//! Diegetic emitters: looping sources placed in the world (a radio, a machine, a fountain).
//!
//! Gameplay owns the positions; every frame it resolves each emitter relative to the player
//! through portals (`manifold_core::view::hear`) and sends one [`EmitterFrame`] per emitter.
//! The Audio Center keeps one looping voice per emitter id, glides its gain and pan toward the
//! latest values (no zipper noise when the player moves or crosses a portal), and fades out
//! emitters that are no longer listed. Each emitter keeps its own loop position, so walking out
//! of earshot and back does not restart the loop.

use crate::{AudioBus, AudioCenter};

/// Most emitters heard at once; beyond it the quietest new ones are not started.
pub const MAX_EMITTERS: usize = 16;
/// Glide time of emitter gain and pan.
const GLIDE_SECS: f64 = 0.03;

/// One emitter as heard this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterFrame {
    /// Stable id (the same id keeps the same loop position).
    pub id: String,
    /// Looping clip slug.
    pub sound: String,
    /// Gain after distance attenuation (`0` = out of earshot this frame).
    pub gain: f32,
    /// `-1` left .. `1` right.
    pub pan: f32,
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
    listed: bool,
}

impl AudioCenter {
    /// Update the diegetic emitters for this frame (see [`EmitterFrame`]). Emitters not in
    /// `frames` fade out and are dropped once silent.
    pub fn update_emitters(&mut self, frames: &[EmitterFrame]) {
        for e in &mut self.emitters {
            e.listed = false;
        }
        for f in frames {
            let Some(entry) = self.entry(&f.sound).cloned() else {
                self.warn_once(format!("emitter '{}': unknown sound '{}'", f.id, f.sound));
                continue;
            };
            // Gains are in catalog units: the clip's default gain applies.
            let target = (f.gain * entry.default_gain).clamp(0.0, 1.5);
            if let Some(e) = self.emitters.iter_mut().find(|e| e.id == f.id) {
                e.listed = true;
                e.gain_target = target;
                e.pan_target = f.pan.clamp(-1.0, 1.0);
                continue;
            }
            if self.emitters.len() >= MAX_EMITTERS || f.gain <= 0.0 {
                continue;
            }
            self.emitters.push(Emitter {
                id: f.id.clone(),
                clip_id: entry.clip_id,
                bus: entry.bus,
                cursor: 0.0,
                gain: 0.0,
                gain_target: target,
                pan: f.pan.clamp(-1.0, 1.0),
                pan_target: f.pan.clamp(-1.0, 1.0),
                listed: true,
            });
        }
        for e in &mut self.emitters {
            if !e.listed {
                e.gain_target = 0.0;
            }
        }
        // Unlisted emitters are dropped here (game thread) once they have faded out.
        self.emitters.retain(|e| e.listed || e.gain > 1.0e-4);
    }

    /// `(id, clip slug, current gain)` of every emitter.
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

    /// Mix every emitter for one output frame (audio callback; no allocation). `bus_gains` are
    /// the effective gains of `[sfx, ambience, music, ui]`.
    pub(crate) fn render_emitters(&mut self, dt: f64, bus_gains: [f32; 4]) -> [f32; 2] {
        let k = (dt / GLIDE_SECS).min(1.0) as f32;
        let mut out = [0.0f32; 2];
        for e in &mut self.emitters {
            e.gain += (e.gain_target - e.gain) * k;
            e.pan += (e.pan_target - e.pan) * k;
            let Some(clip) = self.clips.get(&e.clip_id) else { continue };
            let s = clip.sample_stereo_at(e.cursor, true);
            let dur = clip.duration_secs_f64();
            e.cursor += dt;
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
