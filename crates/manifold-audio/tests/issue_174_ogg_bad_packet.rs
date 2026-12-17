//! Issue 174: one bad packet no longer fails an Ogg Vorbis file. A packet the decoder cannot
//! read is skipped and reported; when the Ogg framing breaks late in the file the audio before
//! it is kept; a file with no usable audio is still an error, and the error does not assume a
//! particular tool is installed.

mod ogg_pages;

use manifold_audio::{AudioCenter, decode_ogg, decode_ogg_report};
use ogg_pages::{audio_pages, build, fixture, parse};
use std::fs;

const BURSTS_FRAMES: usize = 44_403;

/// `bursts_mono.ogg` as pages, and the indices of its audio pages (there are at least three).
fn bursts() -> (Vec<ogg_pages::Page>, Vec<usize>) {
    let pages = parse(&fixture("bursts_mono.ogg"));
    let audio = audio_pages(&pages);
    assert!(audio.len() >= 3, "the fixture has its audio on several pages");
    (pages, audio)
}

#[test]
fn an_empty_packet_is_passed_over_and_the_clip_is_whole() {
    // A zero-length packet is what lewton reports as `BadAudio(EndOfPacket)`; libvorbis passes it
    // over. It holds no audio, so it is not counted as damage (see issue_174_ogg_empty_packets).
    let clean = decode_ogg(&fixture("bursts_mono.ogg")).unwrap();
    let (mut pages, audio) = bursts();
    let page = &mut pages[audio[1]];
    let middle = page.packets.len() / 2;
    page.packets.insert(middle, Vec::new());
    let d = decode_ogg_report(&build(&pages)).expect("one empty packet must not fail the file");
    assert_eq!((d.skipped_packets, d.empty_packets), (0, 1));
    assert!(d.stopped_early.is_none());
    assert_eq!(d.clip.len_frames(), BURSTS_FRAMES);
    assert_eq!(d.clip.samples_left, clean.samples_left, "an empty packet changes no sample");
    assert!(d.warnings().is_empty(), "{:?}", d.warnings());
}

#[test]
fn a_damaged_packet_costs_about_one_block_not_the_file() {
    let (mut pages, audio) = bursts();
    let page = &mut pages[audio[1]];
    let middle = page.packets.len() / 2;
    // One byte with the "this is a header" bit set, where an audio packet belongs.
    page.packets[middle] = vec![0x01];
    let d = decode_ogg_report(&build(&pages)).expect("one damaged packet must not fail the file");
    assert_eq!(d.skipped_packets, 1);
    let n = d.clip.len_frames();
    assert!(n < BURSTS_FRAMES && n + 2 * 2048 >= BURSTS_FRAMES, "{n} frames of {BURSTS_FRAMES}");
    assert!(d.clip.samples_left.iter().all(|s| s.is_finite()));

    // A packet cut short in the middle of its data.
    let (mut pages, audio) = bursts();
    let packet = &mut pages[audio[0]].packets[5];
    packet.truncate(2);
    let d = decode_ogg_report(&build(&pages)).expect("a truncated packet must not fail the file");
    assert!(d.skipped_packets <= 1, "{}", d.skipped_packets);
    assert!(d.clip.len_frames() + 2 * 2048 >= BURSTS_FRAMES && d.clip.len_frames() <= BURSTS_FRAMES);
}

#[test]
fn a_broken_page_late_in_the_file_keeps_the_audio_before_it() {
    let (pages, audio) = bursts();
    let mut bytes = build(&pages);
    // Flip a body byte of the last page without fixing its checksum.
    let at = bytes.len() - 100;
    bytes[at] ^= 0x55;
    let d = decode_ogg_report(&bytes).expect("the audio before the broken page is kept");
    let why = d.stopped_early.clone().expect("the early stop is reported");
    assert!(why.contains("after"), "{why}");
    let n = d.clip.len_frames();
    let before_last = pages[audio[audio.len() - 2]].granule as usize;
    assert!(n > 0 && n < BURSTS_FRAMES, "{n}");
    assert!(n.abs_diff(before_last) <= 2048, "{n} frames, the pages before the broken one hold {before_last}");
    assert!(d.warnings().iter().any(|w| w.contains("stopped early")), "{:?}", d.warnings());

    // The same for a file cut off in the middle of its last page.
    let whole = build(&pages);
    let d = decode_ogg_report(&whole[..whole.len() - 300]).expect("a file cut short keeps what is whole");
    assert!(d.stopped_early.is_some());
    assert!(d.clip.len_frames().abs_diff(before_last) <= 2048);
}

#[test]
fn a_file_with_no_usable_audio_is_still_an_error() {
    // The only audio page is broken: nothing was decoded, so this is an error that names the
    // stage and does not assume ffmpeg is installed.
    let pages = parse(&fixture("tone_mono.ogg"));
    let audio = audio_pages(&pages);
    assert_eq!(audio.len(), 1);
    let mut bytes = build(&pages);
    let n = bytes.len();
    bytes[n - 100] ^= 0x55;
    let e = decode_ogg(&bytes).unwrap_err();
    assert!(e.contains("Ogg Vorbis packet decode error"), "{e}");
    assert!(e.contains("re-encode it") && e.contains("any audio tool"), "{e}");

    // Every audio packet damaged: an error that says how many.
    let mut pages = parse(&fixture("tone_mono.ogg"));
    let count = pages[audio[0]].packets.len();
    for packet in &mut pages[audio[0]].packets {
        *packet = vec![0x01];
    }
    let e = decode_ogg(&build(&pages)).unwrap_err();
    assert!(e.contains(&format!("{count} of {count} audio packets are damaged")), "{e}");

    // Mostly damaged: more than 8 packets and more than a quarter of them.
    let (mut pages, audio) = bursts();
    let mut total = 0;
    for &i in &audio {
        for (k, packet) in pages[i].packets.iter_mut().enumerate() {
            total += 1;
            if k % 2 == 1 {
                *packet = vec![0x01];
            }
        }
    }
    let e = decode_ogg(&build(&pages)).unwrap_err();
    assert!(e.contains(&format!("of {total} audio packets are damaged")), "{e}");
}

#[test]
fn a_few_damaged_packets_in_a_long_file_still_load() {
    let (mut pages, audio) = bursts();
    for &i in &audio {
        pages[i].packets[3] = vec![0x01];
    }
    let d = decode_ogg_report(&build(&pages)).expect("a few damaged packets are skipped");
    assert_eq!(d.skipped_packets as usize, audio.len());
    assert!(d.clip.len_frames() > BURSTS_FRAMES / 2);
}

#[test]
fn the_audio_center_loads_the_file_and_reports_a_warning_not_an_error() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_174_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("audio")).unwrap();
    let (mut pages, audio) = bursts();
    pages[audio[1]].packets[2] = vec![0x01];
    fs::write(dir.join("audio/storm_bursts.ogg"), build(&pages)).unwrap();
    fs::write(dir.join("audio/clean_tone.ogg"), fixture("tone_mono.ogg")).unwrap();
    let ac = AudioCenter::load_from_dir(&dir, 44_100);
    let _ = fs::remove_dir_all(&dir);

    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    assert!(ac.has_pcm("storm_bursts") && ac.has_pcm("clean_tone"));
    let n = ac.clip("storm_bursts").unwrap().len_frames();
    assert!(n < BURSTS_FRAMES && n + 2 * 2048 >= BURSTS_FRAMES, "{n}");
    let warnings = ac.load_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("storm_bursts.ogg") && warnings[0].contains("skipped 1 damaged"), "{warnings:?}");
    let v = ac.validate_content();
    assert!(v.errors.is_empty(), "{:?}", v.errors);
    assert!(v.warnings.iter().any(|w| w.contains("storm_bursts.ogg")), "{:?}", v.warnings);
}
