//! Issue 174 (review follow-up): empty (zero-byte) Vorbis audio packets hold no audio and leave
//! the decoder as it is, so a stream full of them decodes losslessly, as libvorbis decodes it.
//! They are not counted as damage: they do not count towards the "too damaged" limit and give
//! no "slightly shorter" warning. A stream that ends with an empty end-of-stream packet (a
//! common muxer pattern) decodes exactly like the same stream without it.

mod ogg_pages;

use manifold_audio::{AudioCenter, decode_ogg, decode_ogg_report};
use ogg_pages::{Page, audio_pages, build, fixture, parse};
use std::fs;

const BURSTS_FRAMES: usize = 44_403;

/// Lacing values a page needs (the helper's `build` refuses more than 255).
fn lacing_len(page: &Page) -> usize {
    page.packets.iter().map(|p| p.len() / 255 + 1).sum()
}

/// Put an empty packet after every other packet of every audio page, as far as the page's
/// lacing table allows. Returns how many were put in.
fn sprinkle_empty_packets(pages: &mut [Page]) -> usize {
    let mut added = 0;
    for i in audio_pages(pages) {
        let page = &mut pages[i];
        let mut k = 1;
        while k <= page.packets.len() && lacing_len(page) < 255 {
            page.packets.insert(k, Vec::new());
            added += 1;
            k += 3;
        }
    }
    added
}

/// The file with an end-of-stream page that holds only an empty packet appended: the old last
/// page loses its end-of-stream flag, the new one has the same granule position.
fn with_empty_eos_page(bytes: &[u8]) -> Vec<u8> {
    let mut pages = parse(bytes);
    let last = pages.last_mut().unwrap();
    assert_eq!(last.header_type & 0x04, 0x04, "the fixture ends with an end-of-stream page");
    last.header_type &= !0x04;
    let eos = Page {
        header_type: 0x04,
        granule: last.granule,
        serial: last.serial,
        sequence: last.sequence + 1,
        packets: vec![Vec::new()],
    };
    pages.push(eos);
    build(&pages)
}

#[test]
fn many_empty_packets_decode_losslessly_and_are_not_damage() {
    let clean = decode_ogg(&fixture("bursts_mono.ogg")).unwrap();
    let mut pages = parse(&fixture("bursts_mono.ogg"));
    let audio_packets: usize = audio_pages(&pages).iter().map(|&i| pages[i].packets.len()).sum();
    let empty = sprinkle_empty_packets(&mut pages);
    // Before the fix these counted as skipped packets, and this many made the file an error
    // ("more than 8 packets and more than a quarter of all audio packets").
    assert!(empty > 8 && empty * 4 > audio_packets + empty, "{empty} empty of {} packets", audio_packets + empty);

    let d = decode_ogg_report(&build(&pages)).expect("empty packets must not fail the file");
    assert_eq!((d.skipped_packets, d.empty_packets as usize), (0, empty));
    assert!(d.stopped_early.is_none());
    assert_eq!(d.clip.len_frames(), BURSTS_FRAMES);
    assert_eq!(d.clip.samples_left, clean.samples_left, "every sample is the same as in the clean file");
    assert!(d.warnings().is_empty(), "no 'slightly shorter' warning: {:?}", d.warnings());
}

#[test]
fn damaged_packets_are_still_counted_among_empty_ones() {
    // Empty packets neither excuse damage nor dilute it: a few damaged packets still load with a
    // warning, and mostly damaged audio is still an error however many empty packets surround it.
    let mut pages = parse(&fixture("bursts_mono.ogg"));
    let audio = audio_pages(&pages);
    for &i in &audio {
        pages[i].packets[3] = vec![0x01];
    }
    sprinkle_empty_packets(&mut pages);
    let d = decode_ogg_report(&build(&pages)).expect("a few damaged packets are skipped");
    assert_eq!(d.skipped_packets as usize, audio.len());
    assert!(d.empty_packets > 8);
    let w = d.warnings();
    assert!(w.len() == 1 && w[0].contains(&format!("skipped {} damaged", audio.len())), "{w:?}");

    let mut pages = parse(&fixture("bursts_mono.ogg"));
    let mut real = 0;
    for &i in &audio {
        for (k, packet) in pages[i].packets.iter_mut().enumerate() {
            real += 1;
            if k % 2 == 1 {
                *packet = vec![0x01];
            }
        }
    }
    sprinkle_empty_packets(&mut pages);
    let e = decode_ogg(&build(&pages)).unwrap_err();
    assert!(e.contains(&format!("of {real} audio packets are damaged")), "only packets with audio are counted: {e}");
}

#[test]
fn an_empty_end_of_stream_packet_changes_nothing() {
    for name in ["tone_mono.ogg", "tone_stereo.ogg", "blip_mono.ogg", "bursts_mono.ogg"] {
        let clean = decode_ogg_report(&fixture(name)).unwrap();
        let d = decode_ogg_report(&with_empty_eos_page(&fixture(name))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((d.skipped_packets, d.empty_packets), (0, 1), "{name}");
        // The three single-page fixtures are cut at their end, not at their start, as before.
        assert_eq!(d.clip.samples_left, clean.clip.samples_left, "{name}");
        assert_eq!(d.clip.samples_right, clean.clip.samples_right, "{name}");
        assert_eq!(d.trimmed_frames, clean.trimmed_frames, "{name}");
        assert!(d.warnings().is_empty(), "{name}: {:?}", d.warnings());

        // The same with the empty packet at the end of the last page of audio.
        let mut pages = parse(&fixture(name));
        pages.last_mut().unwrap().packets.push(Vec::new());
        let d = decode_ogg_report(&build(&pages)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((d.skipped_packets, d.empty_packets), (0, 1), "{name}");
        assert_eq!(d.clip.samples_left, clean.clip.samples_left, "{name}");
    }
}

#[test]
fn the_audio_center_loads_a_stream_full_of_empty_packets_without_a_warning() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_174_empty_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("audio")).unwrap();
    let mut pages = parse(&fixture("bursts_mono.ogg"));
    sprinkle_empty_packets(&mut pages);
    fs::write(dir.join("audio/padded_bursts.ogg"), build(&pages)).unwrap();
    let ac = AudioCenter::load_from_dir(&dir, 44_100);
    let _ = fs::remove_dir_all(&dir);

    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    assert!(ac.load_warnings().is_empty(), "{:?}", ac.load_warnings());
    assert_eq!(ac.clip("padded_bursts").unwrap().len_frames(), BURSTS_FRAMES);
    let v = ac.validate_content();
    assert!(v.errors.is_empty(), "{:?}", v.errors);
    assert!(!v.warnings.iter().any(|w| w.contains("padded_bursts")), "{:?}", v.warnings);
}
