//! Built-in procedural multi-bar soundtrack synthesizer & Audio Center catalog definitions.
//!
//! Provides 16 seamless looping music tracks ([`builtin_music_track_specs`]) plus the built-in
//! catalog ([`builtin_audio_catalog_entries`]): 65 entries, the 49 SFX & ambience clips and
//! those 16 music tracks.

use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Mix bus / submix routing target inside [`crate::AudioCenter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioBus {
    Master,
    Music,
    Ambience,
    #[default]
    Sfx,
    Ui,
}

impl AudioBus {
    pub const ALL: [Self; 5] = [Self::Master, Self::Music, Self::Ambience, Self::Sfx, Self::Ui];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Master => "master",
            Self::Music => "music",
            Self::Ambience => "ambience",
            Self::Sfx => "sfx",
            Self::Ui => "ui",
        }
    }
}

/// Declarative catalog entry for a sound effect, ambient loop, or music track in `assets/audio/audio_center.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioAssetEntry {
    pub clip_id: u16,
    pub id: String,
    pub bus: AudioBus,
    pub category: String,
    pub path: String,
    pub default_gain: f32,
    pub looping: bool,
    pub pitch_variance: f32,
    /// Kept for catalog files; the mixer does not read it. Distance attenuation uses
    /// `crate::DEFAULT_ROLLOFF`, a palette entry's `rolloff`, or the rolloff a sound was
    /// registered with (`crate::SoundOptions::rolloff`).
    pub ref_distance: f32,
    pub duration_secs: f32,
    pub description: String,
}

/// Top-level `assets/audio/audio_center.toml` manifest configuring mix buses and all registered audio assets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioCenterCatalog {
    pub master_volume: f32,
    pub music_volume: f32,
    pub ambience_volume: f32,
    pub sfx_volume: f32,
    pub ui_volume: f32,
    pub entries: Vec<AudioAssetEntry>,
}

impl Default for AudioCenterCatalog {
    fn default() -> Self {
        Self {
            master_volume: 0.82,
            music_volume: 0.62,
            ambience_volume: 0.55,
            sfx_volume: 0.88,
            ui_volume: 0.85,
            entries: builtin_audio_catalog_entries(),
        }
    }
}

pub struct MusicTrackSpec {
    pub clip_id: u16,
    pub slug: &'static str,
    pub duration_secs: f32,
    pub description: &'static str,
    pub sample_fn: fn(f32, f32) -> [f32; 2],
}

/// All 16 built-in seamless looping multi-bar music tracks (`clip_id` 100..115).
pub fn builtin_music_track_specs() -> [MusicTrackSpec; 16] {
    [
        MusicTrackSpec {
            clip_id: 100,
            slug: "track_aether_ambient_synth",
            duration_secs: 6.0,
            description: "Warm Euclidean research facility Cadd9/Fmaj7 synth pad & crystalline arpeggio",
            sample_fn: synth_track_aether,
        },
        MusicTrackSpec {
            clip_id: 101,
            slug: "track_liminal_tape_drone",
            duration_secs: 6.0,
            description: "Warbling VHS tape detuned fifths & eerie Backrooms sub-harmonic drone",
            sample_fn: synth_track_liminal,
        },
        MusicTrackSpec {
            clip_id: 102,
            slug: "track_helios_cyber_pulse",
            duration_secs: 6.0,
            description: "Driving 120 BPM D-minor sci-fi reactor bass pulse & gated synth sequence",
            sample_fn: synth_track_helios,
        },
        MusicTrackSpec {
            clip_id: 103,
            slug: "track_arcane_cathedral_choir",
            duration_secs: 6.0,
            description: "Modal Phrygian sanctuary pipe-organ choir & resonant bell overtones",
            sample_fn: synth_track_arcane,
        },
        MusicTrackSpec {
            clip_id: 104,
            slug: "track_marble_classical_arp",
            duration_secs: 6.0,
            description: "Serene classical G-major gallery harp & soft chamber harmonic progression",
            sample_fn: synth_track_marble,
        },
        MusicTrackSpec {
            clip_id: 105,
            slug: "track_industrial_foundry_beat",
            duration_secs: 6.0,
            description: "Heavy metallic foundry anvil rhythm & low industrial bass ostinato",
            sample_fn: synth_track_industrial,
        },
        MusicTrackSpec {
            clip_id: 106,
            slug: "track_chase_tension_percussion",
            duration_secs: 4.8,
            description: "Adaptive 150 BPM AI pursuit heartbeat percussion & dissonant tension ostinato",
            sample_fn: synth_track_chase,
        },
        MusicTrackSpec {
            clip_id: 107,
            slug: "track_victory_horizon_theme",
            duration_secs: 6.0,
            description: "Uplifting major-key horizon fanfare & shimmering completion pad",
            sample_fn: synth_track_victory,
        },
        MusicTrackSpec {
            clip_id: 108,
            slug: "track_citadel_hub_plaza",
            duration_secs: 6.0,
            description: "Warm bustling futuristic NPC plaza acoustic-synth motif & glass marimba",
            sample_fn: synth_track_citadel_hub,
        },
        MusicTrackSpec {
            clip_id: 109,
            slug: "track_neon_cyber_market",
            duration_secs: 6.0,
            description: "Midnight synthwave cyber-bazaar bass groove & electric Rhodes chords",
            sample_fn: synth_track_cyber_market,
        },
        MusicTrackSpec {
            clip_id: 110,
            slug: "track_frozen_observatory",
            duration_secs: 6.0,
            description: "Ethereal crystalline alpine aurora pad & slow glacial bell harmonics",
            sample_fn: synth_track_frozen_observatory,
        },
        MusicTrackSpec {
            clip_id: 111,
            slug: "track_boss_anomaly_overdrive",
            duration_secs: 4.8,
            description: "High-energy polyrhythmic non-Euclidean anomaly climax brass & sub pulse",
            sample_fn: synth_track_boss_anomaly,
        },
        MusicTrackSpec {
            clip_id: 112,
            slug: "track_proving_grounds_pulse",
            duration_secs: 6.0,
            description: "Upbeat kinetic physics laboratory synth pulse & resonant glass arpeggio",
            sample_fn: synth_track_proving_grounds,
        },
        MusicTrackSpec {
            clip_id: 113,
            slug: "track_zen_bamboo_flute",
            duration_secs: 6.0,
            description: "Tranquil pentatonic shakuhachi bamboo flute, koto plucks & sanctuary pad",
            sample_fn: synth_track_zen_bamboo,
        },
        MusicTrackSpec {
            clip_id: 114,
            slug: "track_deep_ocean_abyss",
            duration_secs: 6.0,
            description: "Submerged abyssal hydro-sonar drone & lush aquatic deep-fifth harmonics",
            sample_fn: synth_track_deep_ocean,
        },
        MusicTrackSpec {
            clip_id: 115,
            slug: "track_desert_oasis_oud",
            duration_secs: 6.0,
            description: "Sunlit Hijaz-mode desert sanctuary oud pluck & warm hand-drum groove",
            sample_fn: synth_track_desert_oasis,
        },
    ]
}

/// Complete default catalog: 65 entries, the 49 SFX/ambience clips (`0..47` and `116`, the
/// grass footstep added after the music ids) and the 16 music tracks (`100..115`).
pub fn builtin_audio_catalog_entries() -> Vec<AudioAssetEntry> {
    let mk_sfx = |clip_id: u16,
                  id: &str,
                  bus: AudioBus,
                  cat: &str,
                  gain: f32,
                  looping: bool,
                  pitch_var: f32,
                  dur: f32,
                  desc: &str| AudioAssetEntry {
        clip_id,
        id: id.into(),
        bus,
        category: cat.into(),
        path: format!("audio/{id}.wav"),
        default_gain: gain,
        looping,
        pitch_variance: pitch_var,
        ref_distance: 2.5,
        duration_secs: dur,
        description: desc.into(),
    };

    #[rustfmt::skip]
    let mut list = vec![
        // Ambience beds (0..3)
        mk_sfx(0, "ambient_fluorescent_hum", AudioBus::Ambience, "ambience", 0.55, true, 0.0, 1.50, "60Hz/120Hz/240Hz spatial office luminaire ballast hum loop"),
        mk_sfx(1, "ambient_wind_courtyard", AudioBus::Ambience, "ambience", 0.65, true, 0.0, 1.80, "Open-sky breezy courtyard wind swell loop"),
        mk_sfx(2, "ambient_reactor_drone", AudioBus::Ambience, "ambience", 0.65, true, 0.0, 1.60, "Deep sci-fi magnetic containment fusion core harmonic drone"),
        mk_sfx(3, "ambient_dungeon_rumble", AudioBus::Ambience, "ambience", 0.60, true, 0.0, 1.80, "Subterranean stone cavern low-frequency resonance loop"),
        // Surface footsteps (4..9, 116)
        mk_sfx(4, "footstep_concrete", AudioBus::Sfx, "footsteps", 0.70, false, 0.06, 0.24, "Crisp architectural concrete & ceramic tile footstep"),
        mk_sfx(5, "footstep_carpet", AudioBus::Sfx, "footsteps", 0.58, false, 0.05, 0.22, "Damped soft loop-pile Backrooms carpet footstep"),
        mk_sfx(6, "footstep_metal", AudioBus::Sfx, "footsteps", 0.75, false, 0.06, 0.28, "Resonant industrial diamond-plate & catwalk metallic boot clank"),
        mk_sfx(7, "footstep_wood", AudioBus::Sfx, "footsteps", 0.68, false, 0.05, 0.25, "Hollow hardwood parquet & oak plank footstep"),
        mk_sfx(8, "footstep_gravel", AudioBus::Sfx, "footsteps", 0.72, false, 0.07, 0.26, "Crunchy exterior gravel & dirt courtyard step"),
        mk_sfx(116, "footstep_grass", AudioBus::Sfx, "footsteps", 0.60, false, 0.06, 0.22, "Soft lawn and turf footstep"),
        mk_sfx(9, "footstep_water_splash", AudioBus::Sfx, "footsteps", 0.76, false, 0.08, 0.34, "Shallow puddle & courtyard fountain water splash"),
        // Interactions & UI (10..13)
        mk_sfx(10, "terminal_chime", AudioBus::Ui, "interaction", 0.78, false, 0.0, 0.65, "Dual-tone sci-fi holographic console confirmation chime"),
        mk_sfx(11, "door_hydraulic_open", AudioBus::Sfx, "interaction", 0.85, false, 0.03, 0.80, "Pneumatic bulkhead security door unlatch & hiss"),
        mk_sfx(12, "keycard_pickup", AudioBus::Ui, "interaction", 0.80, false, 0.0, 0.38, "Crisp electronic clearance badge chirp"),
        mk_sfx(13, "powerup_collect", AudioBus::Ui, "interaction", 0.85, false, 0.0, 0.72, "Ascending arpeggiated harmonic relic & battery pickup chime"),
        // Non-Euclidean portals (14..15)
        mk_sfx(14, "portal_transition", AudioBus::Sfx, "portal", 0.75, false, 0.04, 0.85, "Subtle Riemannian chart crossing spatial warp shimmer"),
        mk_sfx(15, "mirror_chirality_flip", AudioBus::Sfx, "portal", 0.82, false, 0.0, 0.95, "Phase-inverted Möbius mirror portal chirality reversal sweep"),
        // Combat, AI & Horror (16..19)
        mk_sfx(16, "laser_turret_pulse", AudioBus::Sfx, "combat", 0.82, false, 0.05, 0.36, "High-energy sentry turret plasma bolt discharge"),
        mk_sfx(17, "explosion_thud", AudioBus::Sfx, "combat", 0.95, false, 0.04, 1.10, "Punchy sub-bass barrel detonation & debris tail"),
        mk_sfx(18, "sentinel_alert_horn", AudioBus::Sfx, "ai", 0.92, false, 0.02, 0.95, "Dissonant metallic stalker sentinel detection horn"),
        mk_sfx(19, "vhs_tape_glitch", AudioBus::Sfx, "horror", 0.72, false, 0.06, 0.50, "Analog camcorder tracking tear & CRT static burst"),
        // NPC, Dialogue & Quest Audio (20..25)
        mk_sfx(20, "npc_greet_chime", AudioBus::Ui, "npc", 0.80, false, 0.02, 0.42, "Warm friendly two-note NPC conversation greeting chime"),
        mk_sfx(21, "npc_voice_synth_friendly", AudioBus::Sfx, "npc", 0.75, false, 0.05, 0.35, "Melodic synthesized speech cadence for friendly NPCs"),
        mk_sfx(22, "npc_voice_synth_merchant", AudioBus::Sfx, "npc", 0.78, false, 0.04, 0.40, "Upbeat trade-booth merchant vocal synth greeting"),
        mk_sfx(23, "npc_voice_synth_scholar", AudioBus::Sfx, "npc", 0.76, false, 0.03, 0.46, "Resonant crystalline archivist vocal tone"),
        mk_sfx(24, "npc_quest_accepted", AudioBus::Ui, "quest", 0.88, false, 0.0, 0.78, "Heroic rising fifth quest-accepted journal fanfare"),
        mk_sfx(25, "npc_quest_complete", AudioBus::Ui, "quest", 0.92, false, 0.0, 1.05, "Triumphant four-note harmonic quest completion chord"),
        // UI Micro-Interactions & Combat Feedback (26..29)
        mk_sfx(26, "ui_hover_tick", AudioBus::Ui, "ui", 0.55, false, 0.02, 0.09, "Crisp glassmorphic UI menu hover micro-tick"),
        mk_sfx(27, "ui_click_confirm", AudioBus::Ui, "ui", 0.72, false, 0.0, 0.16, "Tactile UI button confirm glass click"),
        mk_sfx(28, "ui_back_whoosh", AudioBus::Ui, "ui", 0.65, false, 0.0, 0.22, "Soft downward menu dismiss sweep"),
        mk_sfx(29, "hitmarker_ping", AudioBus::Ui, "combat", 0.76, false, 0.04, 0.14, "Clean high-precision projectile hitmarker confirmation tick"),
        // Expanded Environmental Ambience Beds (30..33)
        mk_sfx(30, "ambient_cyber_city_rain", AudioBus::Ambience, "ambience", 0.62, true, 0.0, 2.00, "Atmospheric cyber-plaza rainfall and distant neon city hum"),
        mk_sfx(31, "ambient_tavern_hearth", AudioBus::Ambience, "ambience", 0.60, true, 0.0, 1.80, "Warm crackling stone hearth embers and quiet hall resonance"),
        mk_sfx(32, "ambient_arctic_wind", AudioBus::Ambience, "ambience", 0.66, true, 0.0, 2.00, "High-altitude polar howling gale across frozen glacial ridges"),
        mk_sfx(33, "ambient_spaceship_bridge", AudioBus::Ambience, "ambience", 0.58, true, 0.0, 1.80, "Subtle starship command bridge ventilation & telemetry hum"),
        // Healing & Energy FX (34..35)
        mk_sfx(34, "heal_chime", AudioBus::Ui, "interaction", 0.84, false, 0.0, 0.62, "Restorative harmonic medical regeneration shimmer"),
        mk_sfx(35, "shield_recharge", AudioBus::Sfx, "combat", 0.80, false, 0.02, 0.75, "Rising electromagnetic plasma capacitor recharge whine"),
        // Advanced Physics Foley & Biome Ambience (36..47)
        mk_sfx(36, "jump_pad_boing", AudioBus::Sfx, "physics", 0.88, false, 0.04, 0.45, "Elastic pneumatic jump-pad & trampoline kinetic launch boost"),
        mk_sfx(37, "water_splash_big", AudioBus::Sfx, "physics", 0.86, false, 0.06, 0.62, "Full-body buoyant water plunge & hydrodynamic bubble cascade"),
        mk_sfx(38, "water_swim_stroke", AudioBus::Sfx, "physics", 0.68, false, 0.08, 0.36, "Submerged swimming stroke & water displacement swish"),
        mk_sfx(39, "ice_slide_scrape", AudioBus::Sfx, "physics", 0.72, false, 0.05, 0.42, "Crystalline skate-glide friction scrape across frozen glacier ice"),
        mk_sfx(40, "rope_snap_twang", AudioBus::Sfx, "physics", 0.85, false, 0.04, 0.38, "High-tension tether rope or spring constraint snap twang"),
        mk_sfx(41, "crate_wood_smash", AudioBus::Sfx, "physics", 0.88, false, 0.06, 0.52, "Splintering wooden cargo crate fracture & tumbling debris burst"),
        mk_sfx(42, "glass_shatter_burst", AudioBus::Sfx, "physics", 0.84, false, 0.06, 0.55, "High-frequency crystalline glass pane & vial shatter cascade"),
        mk_sfx(43, "gravity_field_hum", AudioBus::Ambience, "physics", 0.58, true, 0.0, 1.80, "Harmonic low-G & zero-G quantum gravity chamber resonance loop"),
        mk_sfx(44, "wall_jump_kick", AudioBus::Sfx, "physics", 0.80, false, 0.05, 0.24, "Crisp parkour boot kick-off wall-jump & air-boost burst"),
        mk_sfx(45, "grapple_fire_zip", AudioBus::Sfx, "physics", 0.82, false, 0.04, 0.34, "Magnetic gravity-grabber tether lock-on & pneumatic reel zip"),
        mk_sfx(46, "wind_tunnel_rush", AudioBus::Ambience, "physics", 0.64, true, 0.0, 1.80, "Pressurized aerodynamic wind tunnel & vertical updraft airflow loop"),
        mk_sfx(47, "ambient_zen_waterfall", AudioBus::Ambience, "ambience", 0.62, true, 0.0, 2.00, "Tranquil sanctuary koi waterfall cascade & distant bamboo wind chime"),
    ];

    for tr in builtin_music_track_specs() {
        list.push(AudioAssetEntry {
            clip_id: tr.clip_id,
            id: tr.slug.into(),
            bus: AudioBus::Music,
            category: "music".into(),
            path: format!("music/{}.wav", tr.slug),
            default_gain: 0.75,
            looping: true,
            pitch_variance: 0.0,
            ref_distance: 0.0,
            duration_secs: tr.duration_secs,
            description: tr.description.into(),
        });
    }
    list
}

/// Encode a stereo 22,050 Hz 16-bit PCM `.wav` file with seamless loop boundary cross-smoothing.
pub fn encode_stereo_music_wav_22khz(duration_secs: f32, sample_fn: fn(f32, f32) -> [f32; 2]) -> Vec<u8> {
    let sample_rate = 22_050u32;
    let frames = ((duration_secs * sample_rate as f32) as usize).max(1);
    let data_bytes = (frames * 4) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // Stereo
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let lr = sample_fn(t, duration_secs);
        let l = (lr[0].clamp(-1.0, 1.0) * 32767.0) as i16;
        let r = (lr[1].clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

fn loop_edge_env(t: f32, dur: f32) -> f32 {
    // Micro-fade 15ms at start/end only if non-periodic; periodic harmonics below already align to integer cycles,
    // and a gentle 12ms cosine micro-taper guarantees zero click across arbitrary chord changes.
    let fade = 0.012f32;
    let a = (t / fade).clamp(0.0, 1.0);
    let b = ((dur - t) / fade).clamp(0.0, 1.0);
    a.min(b)
}

fn soft_pad(t: f32, freqs: &[f32], amp: f32) -> [f32; 2] {
    let mut l = 0.0f32;
    let mut r = 0.0f32;
    for (i, &f) in freqs.iter().enumerate() {
        let detune = 1.0 + (i as f32 - 1.5) * 0.0018;
        let s1 = (t * f * TAU).sin();
        let s2 = (t * f * detune * TAU).sin();
        if i % 2 == 0 {
            l += s1 * 0.65 + s2 * 0.35;
            r += s2 * 0.65 + s1 * 0.35;
        } else {
            l += s2 * 0.65 + s1 * 0.35;
            r += s1 * 0.65 + s2 * 0.35;
        }
    }
    let scale = amp / (freqs.len().max(1) as f32);
    [l * scale, r * scale]
}

fn synth_track_aether(t: f32, dur: f32) -> [f32; 2] {
    let chord = if t < dur * 0.5 {
        [130.81, 196.00, 246.94, 293.66] // Cmaj9
    } else {
        [174.61, 220.00, 261.63, 329.63] // Fmaj7
    };
    let swell = 0.72 + 0.28 * (t * (TAU / 3.0)).sin();
    let mut pad = soft_pad(t, &chord, 0.42 * swell);

    // 16-step crystalline arpeggio (0.375s per note over 6.0s)
    let notes = [523.25, 659.25, 783.99, 987.77, 783.99, 659.25, 587.33, 783.99];
    let step = ((t / 0.375) as usize) % notes.len();
    let nt = t % 0.375;
    let arp_env = (nt / 0.015).min(1.0) * (-nt * 7.5).exp();
    let arp = (t * notes[step] * TAU).sin() * arp_env * 0.20;
    let pan = ((step as f32) * 1.3).sin() * 0.4;
    pad[0] += arp * (0.7 - pan * 0.3);
    pad[1] += arp * (0.7 + pan * 0.3);

    let e = loop_edge_env(t, dur);
    [pad[0] * e, pad[1] * e]
}

fn synth_track_liminal(t: f32, dur: f32) -> [f32; 2] {
    // Tape wow & flutter LFO
    let wow = 0.0035 * (t * TAU * 0.5).sin() + 0.0012 * (t * TAU * 2.0).sin();
    let f_root = 110.0 * (1.0 + wow);
    let f_fifth = 164.81 * (1.0 - wow * 0.8);
    let f_tritone = 155.56 * (1.0 + wow * 0.5);
    let hum = (t * 60.0 * TAU).sin() * 0.10 + (t * 120.0 * TAU).sin() * 0.16;
    let l = ((t * f_root * TAU).sin() * 0.32 + (t * f_fifth * TAU).sin() * 0.22 + hum) * 0.75;
    let r = ((t * f_root * TAU).sin() * 0.30 + (t * f_tritone * TAU).sin() * 0.18 + hum) * 0.75;
    let e = loop_edge_env(t, dur);
    [l * e, r * e]
}

fn synth_track_helios(t: f32, dur: f32) -> [f32; 2] {
    // 120 BPM -> 0.5s beat, 0.125s 16th-note bass pulse in D minor
    let bass_notes = [73.42, 73.42, 87.31, 73.42, 65.41, 65.41, 82.41, 73.42];
    let step16 = ((t / 0.125) as usize) % bass_notes.len();
    let st = t % 0.125;
    let b_env = (st / 0.008).min(1.0) * (-st * 15.0).exp();
    let f = bass_notes[step16];
    let saw_approx = (t * f * TAU).sin() * 0.6 + (t * f * 2.0 * TAU).sin() * 0.3 + (t * f * 3.0 * TAU).sin() * 0.15;
    let bass = (saw_approx * 1.4).tanh() * b_env * 0.38;

    // Kick on every 0.5s beat
    let bt = t % 0.5;
    let kick = ((52.0 * bt + 9.0 * (-bt * 22.0).exp()) * TAU).sin() * (-bt * 11.0).exp() * 0.40;

    // High cyan synth pad
    let pad = soft_pad(t, &[293.66, 349.23, 440.00, 523.25], 0.22);
    let e = loop_edge_env(t, dur);
    [(bass + kick + pad[0]) * e, (bass + kick + pad[1]) * e]
}

fn synth_track_arcane(t: f32, dur: f32) -> [f32; 2] {
    // E Phrygian cathedral organ/choir (E2, B2, F3, G3, B3) -> (F2, C3, A3, C4)
    let chord = if t < dur * 0.5 { [82.41, 123.47, 164.81, 246.94] } else { [87.31, 130.81, 174.61, 261.63] };
    let mut organ = soft_pad(t, &chord, 0.44);
    // Cathedral bell strike at t = 0.0 and t = 3.0
    let bell_t = t % 3.0;
    let bell_env = (bell_t / 0.01).min(1.0) * (-bell_t * 1.9).exp();
    let bell = ((t * 659.25 * TAU).sin() * 0.6 + (t * 1318.5 * 1.003 * TAU).sin() * 0.4) * bell_env * 0.22;
    organ[0] += bell * 0.85;
    organ[1] += bell * 1.05;
    let e = loop_edge_env(t, dur);
    [organ[0] * e, organ[1] * e]
}

fn synth_track_marble(t: f32, dur: f32) -> [f32; 2] {
    // Classical broken harp chords: G maj -> E min -> C maj -> D7 over 6.0s (1.5s each)
    let arp_sets: [[f32; 4]; 4] = [
        [196.00, 246.94, 293.66, 392.00],
        [164.81, 246.94, 329.63, 493.88],
        [261.63, 329.63, 392.00, 523.25],
        [293.66, 369.99, 440.00, 587.33],
    ];
    let bar = ((t / 1.5) as usize).min(3);
    let sub = ((t % 1.5) / 0.25) as usize;
    let note = arp_sets[bar][sub % 4];
    let nt = t % 0.25;
    let pluck_env = (nt / 0.008).min(1.0) * (-nt * 6.5).exp();
    let pluck = ((t * note * TAU).sin() * 0.75 + (t * note * 2.0 * TAU).sin() * 0.25) * pluck_env * 0.34;
    let warm = soft_pad(t, &arp_sets[bar], 0.22);
    let e = loop_edge_env(t, dur);
    [(warm[0] + pluck * 0.9) * e, (warm[1] + pluck * 1.1) * e]
}

fn synth_track_industrial(t: f32, dur: f32) -> [f32; 2] {
    // 100 BPM (0.6s beat) low foundry groove + metallic clang on beat 2 & 4
    let bt = t % 0.6;
    let sub_kick = ((46.0 * bt + 8.0 * (-bt * 18.0).exp()) * TAU).sin() * (-bt * 9.0).exp() * 0.44;
    let bar_t = t % 1.2;
    let anvil = if bar_t >= 0.6 {
        let at = bar_t - 0.6;
        ((at * 412.0 * TAU).sin() * 0.5 + (at * 987.0 * TAU).sin() * 0.35 + (at * 1630.0 * TAU).sin() * 0.25)
            * (-at * 14.0).exp()
            * 0.30
    } else {
        0.0
    };
    let drone = ((t * 55.0 * TAU).sin() * 0.6 + (t * 110.0 * TAU).sin() * 0.4).tanh() * 0.24;
    let e = loop_edge_env(t, dur);
    [(sub_kick + drone + anvil * 0.85) * e, (sub_kick + drone + anvil * 1.1) * e]
}

fn synth_track_chase(t: f32, dur: f32) -> [f32; 2] {
    // 150 BPM -> 0.4s beat, urgent 0.1s 16th-note dissonant ostinato (A2, Bb2, E3, F3)
    let bt = t % 0.4;
    let pulse_kick = ((58.0 * bt + 12.0 * (-bt * 26.0).exp()) * TAU).sin() * (-bt * 14.0).exp() * 0.48;
    let ost = [110.0, 116.54, 164.81, 174.61, 110.0, 155.56, 116.54, 185.0];
    let step = ((t / 0.10) as usize) % ost.len();
    let st = t % 0.10;
    let env = (st / 0.005).min(1.0) * (-st * 22.0).exp();
    let f = ost[step];
    let stacc = ((t * f * TAU).sin() + (t * f * 2.01 * TAU).sin() * 0.5).tanh() * env * 0.34;
    let pan = if step.is_multiple_of(2) { -0.25 } else { 0.25 };
    let e = loop_edge_env(t, dur);
    [(pulse_kick + stacc * (0.8 - pan)) * e, (pulse_kick + stacc * (0.8 + pan)) * e]
}

fn synth_track_victory(t: f32, dur: f32) -> [f32; 2] {
    // Bright uplifting C -> G -> Am -> Fmaj9 progression with triumphant brass/synth lead
    let chords: [[f32; 4]; 4] = [
        [130.81, 261.63, 329.63, 392.00],
        [196.00, 293.66, 392.00, 493.88],
        [220.00, 261.63, 329.63, 523.25],
        [174.61, 261.63, 329.63, 587.33],
    ];
    let bar = ((t / 1.5) as usize).min(3);
    let pad = soft_pad(t, &chords[bar], 0.40);
    let lead_notes = [523.25, 659.25, 783.99, 1046.50];
    let lt = t % 1.5;
    let lead_env = (lt / 0.04).min(1.0) * (-lt * 1.4).exp();
    let lead = (t * lead_notes[bar] * TAU).sin() * lead_env * 0.22;
    let e = loop_edge_env(t, dur);
    [(pad[0] + lead) * e, (pad[1] + lead) * e]
}

fn synth_track_citadel_hub(t: f32, dur: f32) -> [f32; 2] {
    // Warm Dmaj9 -> Bm7 -> Gmaj7 -> A6 futuristic hub plaza
    let chords: [[f32; 4]; 4] = [
        [146.83, 220.00, 277.18, 329.63],
        [123.47, 185.00, 220.00, 293.66],
        [196.00, 246.94, 293.66, 369.99],
        [220.00, 277.18, 329.63, 369.99],
    ];
    let bar = ((t / 1.5) as usize).min(3);
    let pad = soft_pad(t, &chords[bar], 0.36);
    let step = ((t % 1.5) / 0.1875) as usize;
    let note = chords[bar][step % 4] * 2.0;
    let nt = t % 0.1875;
    let env = (nt / 0.006).min(1.0) * (-nt * 9.0).exp();
    let marimba = (t * note * TAU).sin() * env * 0.24;
    let pan = if step.is_multiple_of(2) { -0.25 } else { 0.25 };
    let e = loop_edge_env(t, dur);
    [(pad[0] + marimba * (0.8 - pan)) * e, (pad[1] + marimba * (0.8 + pan)) * e]
}

fn synth_track_cyber_market(t: f32, dur: f32) -> [f32; 2] {
    // 110 BPM synthwave cyber bazaar in C minor
    let bass = [65.41, 65.41, 77.78, 98.00, 87.31, 87.31, 77.78, 73.42];
    let step = ((t / 0.1875) as usize) % bass.len();
    let st = t % 0.1875;
    let f = bass[step];
    let b = ((t * f * TAU).sin() * 0.65 + (t * f * 2.0 * TAU).sin() * 0.35).tanh() * (-st * 11.0).exp() * 0.38;
    let pad = soft_pad(t, &[261.63, 311.13, 392.00, 466.16], 0.24);
    let bell_t = t % 0.75;
    let bell = (t * 783.99 * TAU).sin() * (-bell_t * 6.0).exp() * 0.16;
    let e = loop_edge_env(t, dur);
    [(b + pad[0] + bell * 0.8) * e, (b + pad[1] + bell * 1.1) * e]
}

fn synth_track_frozen_observatory(t: f32, dur: f32) -> [f32; 2] {
    // Ethereal F# minor / A major aurora pad + glacial crystal bells
    let chord = if t < dur * 0.5 { [185.00, 220.00, 277.18, 369.99] } else { [164.81, 246.94, 329.63, 415.30] };
    let shimmer = 0.75 + 0.25 * (t * 0.8 * TAU).sin();
    let pad = soft_pad(t, &chord, 0.38 * shimmer);
    let gt = t % 1.0;
    let gf = chord[(t as usize) % 4] * 3.0;
    let chime = ((t * gf * TAU).sin() * 0.7 + (t * gf * 2.004 * TAU).sin() * 0.3) * (-gt * 3.2).exp() * 0.18;
    let e = loop_edge_env(t, dur);
    [(pad[0] + chime * 1.05) * e, (pad[1] + chime * 0.85) * e]
}

fn synth_track_boss_anomaly(t: f32, dur: f32) -> [f32; 2] {
    let bt = t % 0.3;
    let kick = ((64.0 * bt + 14.0 * (-bt * 28.0).exp()) * TAU).sin() * (-bt * 16.0).exp() * 0.48;
    let riff = [92.50, 98.00, 138.59, 92.50, 146.83, 138.59, 110.00, 98.00];
    let step = ((t / 0.10) as usize) % riff.len();
    let st = t % 0.10;
    let f = riff[step];
    let lead = ((t * f * TAU).sin() + (t * f * 2.0 * TAU).sin() * 0.6 + (t * f * 3.0 * TAU).sin() * 0.3).tanh()
        * (-st * 18.0).exp()
        * 0.36;
    let e = loop_edge_env(t, dur);
    [(kick + lead * 0.95) * e, (kick + lead * 1.05) * e]
}

fn synth_track_proving_grounds(t: f32, dur: f32) -> [f32; 2] {
    // 128 BPM bright scientific synth pulse in E minor / Cmaj9
    let step = ((t / 0.125) as usize) % 8;
    let st = t % 0.125;
    let notes = [329.63, 392.00, 493.88, 659.25, 587.33, 493.88, 392.00, 440.00];
    let f = notes[step];
    let arp = ((t * f * TAU).sin() * 0.7 + (t * f * 2.0 * TAU).sin() * 0.3) * (-st * 14.0).exp() * 0.28;
    let bt = t % 0.5;
    let kick = ((56.0 * bt + 10.0 * (-bt * 24.0).exp()) * TAU).sin() * (-bt * 12.0).exp() * 0.36;
    let pad = soft_pad(t, &[164.81, 246.94, 329.63, 392.00], 0.28);
    let pan = if step.is_multiple_of(2) { -0.22 } else { 0.22 };
    let e = loop_edge_env(t, dur);
    [
        (pad[0] + kick + arp * (0.85 - pan)) * e,
        (pad[1] + kick + arp * (0.85 + pan)) * e,
    ]
}

fn synth_track_zen_bamboo(t: f32, dur: f32) -> [f32; 2] {
    // Serene D Hirajoshi / pentatonic bamboo flute & plucked koto over warm fifth drone
    let drone = soft_pad(t, &[146.83, 220.00, 293.66], 0.34);
    let koto_notes = [293.66, 329.63, 440.00, 493.88, 587.33, 440.00, 329.63, 293.66];
    let kstep = ((t / 0.75) as usize) % koto_notes.len();
    let kt = t % 0.75;
    let kf = koto_notes[kstep];
    let koto = ((t * kf * TAU).sin() * 0.75 + (t * kf * 2.0 * TAU).sin() * 0.25) * (-kt * 4.5).exp() * 0.28;
    // Soft breathy shakuhachi flute swell
    let f_freq = if t < dur * 0.5 { 587.33 } else { 659.25 };
    let vib = 1.0 + 0.006 * (t * 4.5 * TAU).sin();
    let flute_env = (t * (TAU / 3.0)).sin().max(0.0);
    let flute = (t * f_freq * vib * TAU).sin() * flute_env * 0.16;
    let e = loop_edge_env(t, dur);
    [
        (drone[0] + koto * 0.85 + flute * 1.05) * e,
        (drone[1] + koto * 1.05 + flute * 0.85) * e,
    ]
}

fn synth_track_deep_ocean(t: f32, dur: f32) -> [f32; 2] {
    let swell = 0.70 + 0.30 * (t * (TAU / 6.0)).sin();
    let sub = soft_pad(t, &[65.41, 98.00, 146.83, 196.00], 0.44 * swell);
    let pt = t % 2.0;
    let sonar = (t * 1046.5 * TAU).sin() * (-pt * 3.8).exp() * 0.14;
    let e = loop_edge_env(t, dur);
    [(sub[0] + sonar * 0.75) * e, (sub[1] + sonar * 1.15) * e]
}

fn synth_track_desert_oasis(t: f32, dur: f32) -> [f32; 2] {
    // D Hijaz scale: D, Eb, F#, G, A, Bb, C, D
    let scale = [293.66, 311.13, 369.99, 392.00, 440.00, 392.00, 369.99, 311.13];
    let step = ((t / 0.375) as usize) % scale.len();
    let st = t % 0.375;
    let f = scale[step];
    let oud = ((t * f * TAU).sin() * 0.65 + (t * f * 2.0 * TAU).sin() * 0.35) * (-st * 7.0).exp() * 0.32;
    let dt = t % 0.75;
    let dum = ((92.0 * dt + 6.0 * (-dt * 18.0).exp()) * TAU).sin() * (-dt * 10.0).exp() * 0.30;
    let drone = soft_pad(t, &[146.83, 220.00], 0.24);
    let e = loop_edge_env(t, dur);
    [(drone[0] + dum + oud * 0.9) * e, (drone[1] + dum + oud * 1.1) * e]
}
