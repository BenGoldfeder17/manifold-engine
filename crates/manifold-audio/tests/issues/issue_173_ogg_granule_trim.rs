//! Issue 173: an Ogg Vorbis clip is exactly as long as its final granule position. The frames a
//! Vorbis decoder produces past the end of the stream are dropped, so a looping clip does not
//! click at the wrap; this holds when all audio is on one page, when the page before the last
//! ends on a long block followed by a short one, and when the last page has no end-of-stream
//! flag.

use crate::ogg_pages::{audio_pages, build, final_granule, fixture, parse};
use manifold_audio::{decode_ogg, decode_ogg_report};

const FIXTURES: [(&str, usize, u16, u32); 4] = [
    ("tone_mono.ogg", 22_050, 1, 22_050),
    ("tone_stereo.ogg", 5_512, 2, 22_050),
    ("blip_mono.ogg", 400, 1, 8_000),
    ("bursts_mono.ogg", 44_403, 1, 44_100),
];

#[test]
fn a_clip_is_as_long_as_the_final_granule_position() {
    for (name, frames, channels, rate) in FIXTURES {
        let bytes = fixture(name);
        assert_eq!(final_granule(&bytes), frames, "{name}: the fixture's declared length");
        let d = decode_ogg_report(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(d.clip.len_frames(), frames, "{name}: decoded length");
        assert_eq!((d.clip.channels(), d.clip.sample_rate), (channels, rate), "{name}");
        assert_eq!(d.skipped_packets, 0, "{name}");
        assert!(d.stopped_early.is_none() && d.warnings().is_empty(), "{name}: {:?}", d.warnings());
        assert_eq!(decode_ogg(&bytes).unwrap().len_frames(), frames, "{name}: decode_ogg agrees");
    }
}

#[test]
fn the_frames_past_the_end_are_reported_as_trimmed() {
    // Every fixture's last block reaches past the end of the stream.
    for (name, _, _, _) in FIXTURES {
        let d = decode_ogg_report(&fixture(name)).unwrap();
        assert!(d.trimmed_frames > 0 && d.trimmed_frames <= 2048, "{name}: {}", d.trimmed_frames);
    }
}

#[test]
fn the_end_is_cut_without_an_end_of_stream_flag() {
    for (name, frames, _, _) in FIXTURES {
        let mut pages = parse(&fixture(name));
        let last = pages.last_mut().unwrap();
        assert_eq!(last.header_type & 0x04, 0x04, "{name}: the fixture ends with an end-of-stream page");
        last.header_type &= !0x04;
        let d = decode_ogg_report(&build(&pages)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(d.clip.len_frames(), frames, "{name}");
    }
}

#[test]
fn rebuilding_a_file_from_its_pages_changes_nothing() {
    // Guards the helper the other tests rely on.
    for (name, _, _, _) in FIXTURES {
        let bytes = fixture(name);
        assert_eq!(build(&parse(&bytes)), bytes, "{name}");
    }
}

#[test]
fn a_loop_of_the_trimmed_clip_has_no_silent_or_stale_tail() {
    // The tone runs to the very end of the file: the last frames of the clip are tone, not the
    // decayed tail of a block that reaches past the end.
    let clip = decode_ogg(&fixture("tone_mono.ogg")).unwrap();
    let n = clip.len_frames();
    let rms = |s: &[f32]| (s.iter().map(|v| v * v).sum::<f32>() / s.len() as f32).sqrt();
    let middle = rms(&clip.samples_left[n / 2..n / 2 + 200]);
    let tail = rms(&clip.samples_left[n - 200..]);
    assert!(tail > middle * 0.5, "tail rms {tail} against {middle} in the middle");
}

#[test]
fn a_granule_position_past_2_pow_63_is_damage_not_a_panic() {
    // Granule positions are signed 64-bit values in the Ogg format; one of 2^63 or more (other
    // than -1, "no packet ends here") on the first page of audio used to overflow the lead-in
    // arithmetic (a panic in debug builds). It is now not trusted, like a damaged first page:
    // nothing is cut from the start.
    for granule in [1u64 << 63, (1u64 << 63) + 1_000, u64::MAX - 1] {
        for name in ["bursts_mono.ogg", "tone_mono.ogg"] {
            let (_, frames, _, _) = FIXTURES.iter().copied().find(|f| f.0 == name).unwrap();
            let mut pages = parse(&fixture(name));
            let first_audio = audio_pages(&pages)[0];
            pages[first_audio].granule = granule;
            let bytes = build(&pages);
            let d = std::panic::catch_unwind(|| decode_ogg_report(&bytes))
                .unwrap_or_else(|_| panic!("{name}, granule {granule}: panicked"))
                .unwrap_or_else(|e| panic!("{name}, granule {granule}: {e}"));
            let n = d.clip.len_frames();
            if pages.len() > first_audio + 1 {
                // The last page's granule still sets the end.
                assert_eq!(n, frames, "{name}, granule {granule}");
            } else {
                // The only page of audio: its end cannot be trusted either, so nothing is cut.
                assert!(n >= frames && n <= frames + 2048, "{name}, granule {granule}: {n}");
            }
        }
    }
}

#[test]
fn a_chained_file_is_as_long_as_its_links_together() {
    // Two links one after the other (the second with its own serial): each ends at its own
    // final granule position.
    let first = parse(&fixture("tone_mono.ogg"));
    let mut second = parse(&fixture("tone_mono.ogg"));
    for p in &mut second {
        p.serial = p.serial.wrapping_add(1);
    }
    let chained = [build(&first), build(&second)].concat();
    let d = decode_ogg_report(&chained).unwrap();
    assert_eq!(d.clip.len_frames(), 2 * 22_050);
    assert_eq!(d.clip.channels(), 1);
}
