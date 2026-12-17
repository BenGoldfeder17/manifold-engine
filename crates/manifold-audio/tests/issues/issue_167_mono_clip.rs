//! Issue 167: a mono clip stores its samples once and `AudioClip` says how many channels it
//! has. `from_mono`, one-channel WAV files and the Audio Center's own storage keep one vector;
//! the mix is bit for bit what the duplicated stereo form gave.

use manifold_audio::{
    AudioBus, AudioCenter, AudioClip, AudioCutOptions, AudioLoopOptions, cut_audio_by_loudness, decode_wav,
    encode_clip_wav, encode_wav_pcm16, make_seamless_loop,
};

const SR: u32 = 22_050;

fn sine(hz: f32, secs: f32) -> Vec<f32> {
    let n = (SR as f32 * secs) as usize;
    (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect()
}

#[test]
fn from_mono_stores_the_samples_once_and_reports_one_channel() {
    let s = sine(220.0, 0.5);
    let clip = AudioClip::from_mono(s.clone(), SR);
    assert!(clip.samples_right.is_empty(), "the samples are not copied into a second vector");
    assert_eq!(clip.samples_left, s);
    assert_eq!((clip.channels(), clip.is_mono()), (1, true));
    assert_eq!(clip.len_frames(), s.len());
    assert!(!clip.is_empty());
    assert!((clip.duration_secs() - 0.5).abs() < 1e-3);
    assert_eq!(clip.right(), &s[..], "the right channel of a mono clip reads as the left one");
    assert_eq!(clip.memory_bytes(), s.len() * 4);

    let stereo = AudioClip::from_stereo(s.clone(), sine(330.0, 0.4), SR);
    assert_eq!((stereo.channels(), stereo.is_mono()), (2, false));
    assert_eq!(stereo.len_frames(), stereo.samples_right.len(), "cut to the shorter channel");
    assert_eq!(stereo.samples_left.len(), stereo.samples_right.len());
    assert_eq!(stereo.memory_bytes(), stereo.len_frames() * 8);
}

#[test]
fn compact_turns_identical_channels_into_mono_and_leaves_real_stereo_alone() {
    let s = sine(220.0, 0.1);
    let mut dup = AudioClip { samples_left: s.clone(), samples_right: s.clone(), sample_rate: SR };
    assert_eq!(dup.channels(), 2);
    assert!(dup.compact());
    assert_eq!((dup.channels(), dup.len_frames()), (1, s.len()));
    assert!(!dup.compact(), "already mono");

    let mut stereo = AudioClip::from_stereo(s.clone(), sine(330.0, 0.1), SR);
    assert!(!stereo.compact());
    assert_eq!(stereo.channels(), 2);
}

#[test]
fn the_audio_center_stores_mono_once() {
    let s = sine(220.0, 0.5);
    let mut ac = AudioCenter::builtin_starter(SR);
    let before = ac.inspect().loaded_pcm_bytes;
    assert!(before > 0);

    // A sound from `from_mono`, a duplicated-stereo struct literal and a real stereo clip.
    ac.register_sound("issue167_mono", AudioClip::from_mono(s.clone(), SR), AudioBus::Sfx, false);
    assert_eq!(ac.inspect().loaded_pcm_bytes - before, s.len() * 4, "4 bytes per frame");
    let dup = AudioClip { samples_left: s.clone(), samples_right: s.clone(), sample_rate: SR };
    ac.register_sound("issue167_dup", dup.clone(), AudioBus::Sfx, false);
    ac.register_clip(40_000, dup);
    assert_eq!(ac.clip("issue167_dup").unwrap().channels(), 1, "identical channels are stored once");
    assert_eq!(ac.inspect().loaded_pcm_bytes - before, 3 * s.len() * 4);
    ac.register_sound("issue167_stereo", AudioClip::from_stereo(s.clone(), sine(330.0, 0.5), SR), AudioBus::Sfx, false);
    assert_eq!(ac.clip("issue167_stereo").unwrap().channels(), 2);
    assert_eq!(ac.inspect().loaded_pcm_bytes - before, 5 * s.len() * 4);

    // The total is what the clips hold: mono clips count once.
    let clips: Vec<&AudioClip> = ac.entries().iter().filter_map(|e| ac.clip(&e.id)).collect();
    assert_eq!(ac.inspect().loaded_pcm_bytes, clips.iter().map(|c| c.memory_bytes()).sum::<usize>() + s.len() * 4);
    let mono = clips.iter().filter(|c| c.is_mono()).count();
    println!("starter: {mono} of {} clips are mono", clips.len());
    let all: usize = ac.entries().iter().filter_map(|e| ac.clip(&e.id)).map(|c| c.len_frames() * 8).sum();
    println!("starter: {} bytes held, {all} as two channels per clip", ac.inspect().loaded_pcm_bytes);
}

/// Render a one-shot, a panned positional play and an ambience loop of `clip`.
fn render_with(clip: AudioClip) -> Vec<u8> {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    ac.register_sound("issue167_a", clip.clone(), AudioBus::Sfx, false);
    ac.register_sound("issue167_bed", clip, AudioBus::Ambience, true);
    assert!(ac.set_ambience("issue167_bed", 0.0));
    assert!(ac.play_sfx("issue167_a", 0.0, 0.0, 1.0));
    assert!(ac.play_sfx_pitched("issue167_a", -0.6, 2.0, 0.8, 1.3));
    ac.render_offline_wav(1.0)
}

#[test]
fn a_mono_clip_mixes_bit_for_bit_like_its_duplicated_stereo_form() {
    let s = sine(220.0, 0.4);
    let mono = render_with(AudioClip::from_mono(s.clone(), SR));
    // A clip the mixer reads as stereo with (almost) the same content: the last right sample
    // differs by one bit, so it is not compacted.
    let mut right = s.clone();
    let last = right.len() - 1;
    right[last] = f32::from_bits(right[last].to_bits() ^ 1);
    let stereo_clip = AudioClip::from_stereo(s.clone(), right, SR);
    let mut probe = stereo_clip.clone();
    assert!(!probe.compact());
    let stereo = render_with(stereo_clip);
    assert_eq!(mono.len(), stereo.len());
    let differing = mono.iter().zip(&stereo).filter(|(a, b)| a != b).count();
    assert!(differing <= 16, "{differing} bytes differ; only the one changed sample may show");
    let decoded = decode_wav(&mono).unwrap();
    assert!(decoded.samples_left.iter().any(|v| v.abs() > 0.05), "the render is audible");
    assert!(decoded.right().iter().any(|v| v.abs() > 0.05), "a mono clip plays on both sides");
}

#[test]
fn wav_files_keep_their_channel_count() {
    let s = sine(220.0, 0.1);
    let mono = decode_wav(&encode_wav_pcm16(&s, SR, 1)).unwrap();
    assert_eq!((mono.channels(), mono.len_frames()), (1, s.len()));
    assert!(mono.samples_right.is_empty());

    let interleaved: Vec<f32> = s.iter().flat_map(|&v| [v, -v]).collect();
    let stereo = decode_wav(&encode_wav_pcm16(&interleaved, SR, 2)).unwrap();
    assert_eq!((stereo.channels(), stereo.len_frames()), (2, s.len()));
    assert!((stereo.samples_left[10] + stereo.samples_right[10]).abs() < 1e-4);

    // Round trip through the tools' encoder: mono stays mono, stereo stays stereo.
    assert_eq!(decode_wav(&encode_clip_wav(&mono)).unwrap().channels(), 1);
    assert_eq!(decode_wav(&encode_clip_wav(&stereo)).unwrap().channels(), 2);
    let dup = AudioClip { samples_left: s.clone(), samples_right: s.clone(), sample_rate: SR };
    assert_eq!(decode_wav(&encode_clip_wav(&dup)).unwrap().channels(), 1, "identical channels are written as mono");
}

#[test]
fn cut_and_loop_tools_work_on_mono_clips_and_keep_them_mono() {
    // Three bursts separated by silence.
    let mut s = vec![0.0f32; SR as usize * 2];
    for burst in 0..3 {
        let start = (0.2 + burst as f32 * 0.6) * SR as f32;
        for i in 0..(SR as usize / 5) {
            s[start as usize + i] = (i as f32 * 0.2).sin() * 0.5;
        }
    }
    let mono = AudioClip::from_mono(s.clone(), SR);
    let dup = AudioClip { samples_left: s.clone(), samples_right: s, sample_rate: SR };
    let cut_mono = cut_audio_by_loudness(&mono, &AudioCutOptions::default());
    let cut_dup = cut_audio_by_loudness(&dup, &AudioCutOptions::default());
    assert_eq!(cut_mono.len(), 3);
    assert_eq!(cut_mono.len(), cut_dup.len());
    for (m, d) in cut_mono.iter().zip(&cut_dup) {
        assert_eq!(m.clip.channels(), 1);
        assert_eq!(d.clip.channels(), 2);
        assert_eq!(m.clip.samples_left, d.clip.samples_left, "the same cut as the stereo form");
        assert_eq!((m.start_secs, m.end_secs, m.peak), (d.start_secs, d.end_secs, d.peak));
    }

    let bed = AudioClip::from_mono(sine(110.0, 3.0), SR);
    let bed_dup =
        AudioClip { samples_left: bed.samples_left.clone(), samples_right: bed.samples_left.clone(), sample_rate: SR };
    let opts = AudioLoopOptions::default();
    let looped = make_seamless_loop(&bed, &opts).unwrap();
    let looped_dup = make_seamless_loop(&bed_dup, &opts).unwrap();
    assert_eq!(looped.channels(), 1);
    assert!(looped.len_frames() > 0);
    assert_eq!(looped.samples_left, looped_dup.samples_left);
}
