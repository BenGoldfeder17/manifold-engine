//! Issue 167 (the compressed / streamed part): long beds no longer have to be held decoded.
//! A `VorbisClip` keeps an Ogg Vorbis stream's packets (about the file's size) and decodes them
//! a block at a time while the clip plays. The mix is the same, sample for sample, as with the
//! decoded clip, on the music, ambience and emitter loops and on one-shot voices; the Audio
//! Center keeps Ogg files of `COMPRESSED_MIN_SECS` or more compressed; a game registers one
//! with `register_compressed_sound`.

mod ogg_pages;

use manifold_audio::{
    AudioBus, AudioCenter, AudioClip, COMPRESSED_MIN_SECS, EmitterFrame, ExportSounds, SoundOptions, VorbisClip,
    decode_ogg, decode_ogg_report,
};
use ogg_pages::{audio_pages, build, fixture, parse};
use std::fs;

const FIXTURES: [&str; 4] = ["tone_mono.ogg", "tone_stereo.ogg", "blip_mono.ogg", "bursts_mono.ogg"];

/// `copies` links of `name` one after another (each with its own serial): a chained file.
fn chained(name: &str, copies: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for k in 0..copies {
        let mut pages = parse(&fixture(name));
        for p in &mut pages {
            p.serial = p.serial.wrapping_add(k);
        }
        out.extend(build(&pages));
    }
    out
}

/// Every way of making a stream the tests use: clean fixtures, a chained file, and fixtures
/// with damaged, empty and header-resetting packets.
fn streams() -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = FIXTURES.iter().map(|n| (n.to_string(), fixture(n))).collect();
    out.push(("12 chained bursts".into(), chained("bursts_mono.ogg", 12)));
    out.push(("chained stereo".into(), chained("tone_stereo.ogg", 3)));
    let (mut pages, audio) = {
        let pages = parse(&fixture("bursts_mono.ogg"));
        let audio = audio_pages(&pages);
        (pages, audio)
    };
    for &i in &audio {
        pages[i].packets[3] = vec![0x01];
        pages[i].packets.insert(5, Vec::new());
    }
    out.push(("damaged and empty packets".into(), build(&pages)));
    let mut cut = build(&parse(&fixture("bursts_mono.ogg")));
    let n = cut.len();
    cut.truncate(n - 300);
    out.push(("cut short".into(), cut));
    out
}

fn assert_same(name: &str, a: &AudioClip, b: &AudioClip) {
    assert_eq!((a.len_frames(), a.channels(), a.sample_rate), (b.len_frames(), b.channels(), b.sample_rate), "{name}");
    let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
    assert!(bits(&a.samples_left) == bits(&b.samples_left), "{name}: left channel differs");
    assert!(bits(&a.samples_right) == bits(&b.samples_right), "{name}: right channel differs");
}

#[test]
fn a_compressed_clip_decodes_to_exactly_what_decode_ogg_gives() {
    for (name, bytes) in streams() {
        let pcm = decode_ogg_report(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let v = VorbisClip::from_ogg(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(v.warnings(), pcm.warnings().as_slice(), "{name}");
        assert_eq!(
            (v.len_frames(), v.channels(), v.sample_rate()),
            (pcm.clip.len_frames(), pcm.clip.channels(), pcm.clip.sample_rate)
        );
        assert_same(&name, &v.decode(), &pcm.clip);
        // Any part, decoded on its own, is that part of the whole.
        let n = v.len_frames();
        for (start, len) in [
            (0, 1),
            (1, 100),
            (n / 3, 5000),
            (n / 2, 1),
            (n - 1, 10),
            (n.saturating_sub(3000), 3000),
        ] {
            let part = v.decode_range(start, len);
            let end = (start + len).min(n);
            let want = AudioClip {
                samples_left: pcm.clip.samples_left[start..end].to_vec(),
                samples_right: if pcm.clip.is_mono() {
                    Vec::new()
                } else {
                    pcm.clip.samples_right[start..end].to_vec()
                },
                sample_rate: pcm.clip.sample_rate,
            };
            assert_same(&format!("{name} frames {start}+{len}"), &part, &want);
        }
        assert!(v.decode_range(n, 10).is_empty());
    }
}

#[test]
fn what_decode_ogg_refuses_from_ogg_refuses_with_the_same_words() {
    let mut pages = parse(&fixture("tone_mono.ogg"));
    let audio = audio_pages(&pages);
    for packet in &mut pages[audio[0]].packets {
        *packet = vec![0x01];
    }
    for bytes in [build(&pages), b"not an ogg file".to_vec(), Vec::new()] {
        assert_eq!(VorbisClip::from_ogg(&bytes).unwrap_err(), decode_ogg(&bytes).unwrap_err());
    }
}

#[test]
fn a_compressed_clip_holds_about_its_file_size() {
    let bytes = chained("bursts_mono.ogg", 12);
    let v = VorbisClip::from_ogg(&bytes).unwrap();
    let decoded = v.decode();
    assert!(v.duration_secs() > COMPRESSED_MIN_SECS, "{} s", v.duration_secs());
    // Before anything plays: the packets and their table.
    let held = v.memory_bytes();
    assert!(held < bytes.len(), "{held} bytes held for a {} byte file", bytes.len());
    assert!(held * 6 < decoded.memory_bytes(), "{held} bytes against {} decoded", decoded.memory_bytes());
    println!("12 s mono bed: {} bytes compressed, {} decoded", held, decoded.memory_bytes());
}

/// Two centers that differ only in how clip `slug` is held: decoded, or compressed.
fn twin_centers(bytes: &[u8], slug: &str, options: &SoundOptions) -> (AudioCenter, AudioCenter) {
    let mut decoded = AudioCenter::new(44_100);
    let mut compressed = AudioCenter::new(44_100);
    decoded.register_sound_with(slug, decode_ogg(bytes).unwrap(), options).unwrap();
    compressed.register_compressed_sound(slug, VorbisClip::from_ogg(bytes).unwrap(), options).unwrap();
    assert!(decoded.compressed_clip(slug).is_none() && compressed.compressed_clip(slug).is_some());
    (decoded, compressed)
}

fn render(ac: &mut AudioCenter, frames: usize) -> Vec<u32> {
    let mut out = vec![0.0f32; frames * 2];
    ac.render_stereo(&mut out);
    out.iter().map(|s| s.to_bits()).collect()
}

#[test]
fn the_mix_is_the_same_sample_for_sample_on_every_path() {
    for (name, bytes) in [
        ("bursts", fixture("bursts_mono.ogg")),
        ("stereo", fixture("tone_stereo.ogg")),
        ("long chained", chained("bursts_mono.ogg", 12)),
    ] {
        // Ambience deck: a loop that wraps several times (the short clips) and crosses block
        // boundaries.
        let looped = SoundOptions::new(AudioBus::Ambience, true);
        let (mut a, mut b) = twin_centers(&bytes, "bed", &looped);
        assert!(a.set_ambience("bed", 0.0) && b.set_ambience("bed", 0.0));
        assert!(render(&mut a, 60_000) == render(&mut b, 60_000), "{name}: ambience deck");

        // Music: the score's level track (a stem deck), crossfading in.
        let music = SoundOptions::new(AudioBus::Music, true);
        let (mut a, mut b) = twin_centers(&bytes, "theme", &music);
        assert!(a.play_music("theme", 0.4) && b.play_music("theme", 0.4));
        assert!(render(&mut a, 60_000) == render(&mut b, 60_000), "{name}: music");

        // Emitters: two at different places in the loop, one pitched up.
        let (mut a, mut b) = twin_centers(&bytes, "hum", &looped);
        for ac in [&mut a, &mut b] {
            ac.update_emitters(&[
                EmitterFrame { id: "near".into(), sound: "hum".into(), gain: 0.8, pan: -0.4, pitch: 1.0 },
                EmitterFrame { id: "far".into(), sound: "hum".into(), gain: 0.3, pan: 0.6, pitch: 1.7 },
            ]);
        }
        assert!(render(&mut a, 50_000) == render(&mut b, 50_000), "{name}: emitters");

        // One-shot voices: overlapping, pitched, with pitch variation from the seeded mixer.
        let sfx = SoundOptions::new(AudioBus::Sfx, false).with_pitch_variance(0.2);
        let (mut a, mut b) = twin_centers(&bytes, "hit", &sfx);
        for ac in [&mut a, &mut b] {
            ac.play_sfx("hit", 0.0, 0.0, 1.0);
            ac.play_sfx_pitched("hit", 0.5, 3.0, 0.9, 0.6);
        }
        let first = (render(&mut a, 7_000), render(&mut b, 7_000));
        for ac in [&mut a, &mut b] {
            ac.play_sfx_pitched("hit", -0.5, 1.0, 1.0, 2.5);
        }
        assert!(first.0 == first.1, "{name}: voices");
        assert!(render(&mut a, 40_000) == render(&mut b, 40_000), "{name}: overlapping voices");
    }
}

#[test]
fn many_voices_of_one_compressed_clip_play_the_same_as_decoded() {
    // More voices at different positions than the cache keeps at first: it grows instead of
    // decoding the same blocks over and over, and the mix is unchanged.
    let bytes = chained("bursts_mono.ogg", 4);
    let sfx = SoundOptions::new(AudioBus::Sfx, false);
    let (mut a, mut b) = twin_centers(&bytes, "crowd", &sfx);
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    for _ in 0..12 {
        a.play_sfx("crowd", 0.0, 0.0, 0.2);
        b.play_sfx("crowd", 0.0, 0.0, 0.2);
        fa.extend(render(&mut a, 6_000));
        fb.extend(render(&mut b, 6_000));
    }
    assert!(fa == fb);
    let held = b.compressed_clip("crowd").unwrap().memory_bytes();
    assert!(held < 2 * 1024 * 1024, "{held}");
}

#[test]
fn the_audio_center_keeps_long_ogg_files_compressed() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_167_compressed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("audio/ambience")).unwrap();
    let long = chained("bursts_mono.ogg", 12);
    fs::write(dir.join("audio/ambience/forest_bed.ogg"), &long).unwrap();
    fs::write(dir.join("audio/short_tone.ogg"), fixture("tone_mono.ogg")).unwrap();
    let ac = AudioCenter::load_from_dir(&dir, 44_100);

    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    let bed = ac.compressed_clip("forest_bed").expect("a 12 s Ogg file is kept compressed");
    assert!(ac.compressed_clip("short_tone").is_none(), "a 1 s file is decoded");
    assert!(ac.has_pcm("forest_bed"));
    let want = decode_ogg(&long).unwrap();
    assert_eq!(ac.clip_duration_secs("forest_bed"), Some(want.duration_secs_f64()));
    assert_eq!(ac.entry("forest_bed").unwrap().duration_secs, want.duration_secs());
    let status = ac.inspect();
    assert_eq!(status.compressed_clips, 1);
    let bed_bytes = bed.memory_bytes();
    assert!(bed_bytes * 6 < want.memory_bytes(), "{bed_bytes}");
    let listing = ac.describe_catalog();
    assert!(listing.contains("(1 kept compressed)"), "{listing}");
    assert!(
        listing.lines().any(|l| l.contains("forest_bed") && l.contains("[compressed]") && l.contains("mono")),
        "{listing}"
    );
    assert!(ac.validate_content().errors.is_empty(), "{:?}", ac.validate_content().errors);

    // `clip()` still gives the decoded audio (decoded on first use, then kept).
    assert_same("clip()", ac.clip("forest_bed").unwrap(), &want);
    assert!(ac.inspect().loaded_pcm_bytes >= status.loaded_pcm_bytes + want.memory_bytes());

    // A preview renders it.
    let mut ac = ac;
    assert!(ac.render_preview_wav("forest_bed", 1.0).is_ok());

    // Exporting it writes the decoded samples, which read back exactly.
    let out = dir.join("export");
    let report = ac.export_sounds(&out, ExportSounds::All).unwrap();
    let (_, wav) = report.written.iter().find(|(slug, _)| slug == "forest_bed").unwrap();
    let back = manifold_audio::decode_wav(&fs::read(wav).unwrap()).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_same("export", &back, &want);
}

#[test]
fn register_compressed_sound_refuses_what_register_sound_with_refuses() {
    let mut ac = AudioCenter::new(44_100);
    let clip = VorbisClip::from_ogg(&fixture("tone_mono.ogg")).unwrap();
    let e = ac.register_compressed_sound("", clip.clone(), &SoundOptions::default()).unwrap_err();
    assert!(e.contains("the slug is empty"), "{e}");
    let e = ac.register_compressed_sound("x", clip.clone(), &SoundOptions::default().with_gain(-1.0)).unwrap_err();
    assert!(e.contains("gain"), "{e}");
    assert!(ac.entry("x").is_none());
    // Registering a slug again replaces a compressed clip with a decoded one and back.
    let id = ac.register_compressed_sound("x", clip.clone(), &SoundOptions::default()).unwrap();
    assert_eq!(
        ac.register_sound_with("x", decode_ogg(&fixture("tone_mono.ogg")).unwrap(), &SoundOptions::default()),
        Ok(id)
    );
    assert!(ac.compressed_clip("x").is_none());
    assert_eq!(ac.register_compressed_sound("x", clip, &SoundOptions::default().with_rolloff(0.1)), Ok(id));
    assert!(ac.compressed_clip("x").is_some());
    assert_eq!(ac.sound_rolloff("x"), 0.1);
}
