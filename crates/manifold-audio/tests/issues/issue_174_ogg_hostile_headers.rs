//! Issue 174, follow-up: an Ogg Vorbis header that declares more than its packet holds is an
//! error, not the end of the process. lewton reserves memory from the comment header's vendor
//! length, comment count and comment lengths, and from each setup-header codebook's entries and
//! dimensions, before it reads them; a request of a few hundred gigabytes failed and aborted the
//! process (`memory allocation of ... bytes failed`, exit 0xc0000409), which `catch_unwind`
//! cannot stop. The engine now checks those sizes first. Before the check, the comment-count and
//! the two 2^24-entry codebook files below aborted the test binary, also as the second link of a
//! chained file; a vendor or comment length of 4 GB reserved 4 GB (zeroed, so it did not fail on
//! the development machine) before the read failed. Now `decode_ogg` and `VorbisClip::from_ogg`
//! give an error without reserving anything, and the Audio Center skips the file with a load
//! error.

use crate::issue_174_ogg_hostile_packets::{bytes_of, decode_everything, header_packet, push_bits};
use crate::ogg_pages::{Page, build, fixture, parse};
use manifold_audio::{AudioCenter, VorbisClip, decode_ogg, decode_ogg_report};

/// `tone_mono.ogg` with its comment header changed by `edit` (the packet, the offset of its
/// comment count).
fn with_comment(edit: impl Fn(&mut Vec<u8>, usize)) -> Vec<Page> {
    let mut pages = parse(&fixture("tone_mono.ogg"));
    let (p, k) = header_packet(&pages, 1);
    let packet = &mut pages[p].packets[k];
    assert_eq!(&packet[..7], b"\x03vorbis");
    let vendor = u32::from_le_bytes(packet[7..11].try_into().unwrap()) as usize;
    edit(packet, 11 + vendor);
    pages
}

fn set_u32(packet: &mut [u8], at: usize, v: u32) {
    packet[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// A setup header of one codebook, for a mono stream: `entries` entries of `dimensions`
/// dimensions, all of codeword length 1 in the ordered form (about 30 bits however many
/// entries), with a lookup table of `lookup` type (1: one multiplicand of one bit, expanded to
/// `entries x dimensions` floats; 2: `entries x dimensions` multiplicands of one bit, which the
/// packet does not hold).
fn hostile_setup(entries: u32, dimensions: u32, lookup: u32) -> Vec<u8> {
    let mut bits = Vec::new();
    push_bits(&mut bits, 0, 8); // one codebook
    push_bits(&mut bits, 0x56_4342, 24);
    push_bits(&mut bits, dimensions, 16);
    push_bits(&mut bits, entries, 24);
    push_bits(&mut bits, 1, 1); // ordered
    push_bits(&mut bits, 0, 5); // length 1
    push_bits(&mut bits, entries, 64 - u64::from(entries).leading_zeros() as usize);
    push_bits(&mut bits, lookup, 4);
    push_bits(&mut bits, 0, 32); // minimum
    push_bits(&mut bits, 0, 32); // delta
    push_bits(&mut bits, 0, 4); // 1 bit per value
    push_bits(&mut bits, 0, 1); // not a sequence
    push_bits(&mut bits, 0, 1); // the one multiplicand of a type-1 table
    bits.extend([false; 64]);
    let mut packet = b"\x05vorbis".to_vec();
    packet.extend(bytes_of(&bits));
    packet
}

/// `tone_mono.ogg` with `setup` in place of its setup header.
fn with_setup(setup: Vec<u8>) -> Vec<Page> {
    let mut pages = parse(&fixture("tone_mono.ogg"));
    let (p, k) = header_packet(&pages, 2);
    pages[p].packets[k] = setup;
    pages
}

/// The hostile files, by name.
fn hostile_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("comment count 0xFFFFFFFF", build(&with_comment(|p, at| set_u32(p, at, u32::MAX)))),
        ("vendor length 0xFFFFFFF0", build(&with_comment(|p, _| set_u32(p, 7, 0xFFFF_FFF0)))),
        (
            "one comment 0xFFFFFFF0 bytes long",
            build(&with_comment(|p, at| {
                set_u32(p, at, 1);
                set_u32(p, at + 4, 0xFFFF_FFF0);
            })),
        ),
        // 16.7 million entries of 65,535 dimensions: lewton reserved 4.4 TB for the expanded
        // table (type 1) or the multiplicands (type 2).
        (
            "ordered codebook, 2^24 - 1 entries x 65535, lookup 1",
            build(&with_setup(hostile_setup(0xFF_FFFF, 0xFFFF, 1))),
        ),
        (
            "ordered codebook, 2^24 - 1 entries x 65535, lookup 2",
            build(&with_setup(hostile_setup(0xFF_FFFF, 0xFFFF, 2))),
        ),
        // Inside the entry and dimension caps but past the vector-table cap.
        ("ordered codebook, 2^18 entries x 200, lookup 1", build(&with_setup(hostile_setup(1 << 18, 200, 1)))),
    ]
}

#[test]
fn a_header_that_declares_more_than_it_holds_is_an_error() {
    for (name, bytes) in hostile_files() {
        assert_eq!(decode_everything(&bytes), None, "{name}: no panic");
        let e = decode_ogg(&bytes).expect_err(name);
        assert!(e.contains("Ogg Vorbis header decode error"), "{name}: {e}");
        assert!(VorbisClip::from_ogg(&bytes).is_err(), "{name}");
    }
}

#[test]
fn the_audio_center_skips_such_a_file_with_a_load_error() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_174_headers_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("audio")).unwrap();
    for (i, (_, bytes)) in hostile_files().into_iter().enumerate() {
        std::fs::write(dir.join(format!("audio/hostile_{i}.ogg")), bytes).unwrap();
    }
    std::fs::write(dir.join("audio/clean_tone.ogg"), fixture("tone_mono.ogg")).unwrap();
    let ac = AudioCenter::load_from_dirs(std::slice::from_ref(&dir), 44_100);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ac.has_pcm("clean_tone"));
    let n = hostile_files().len();
    for i in 0..n {
        let file = format!("hostile_{i}.ogg");
        assert!(!ac.has_pcm(&format!("hostile_{i}")), "{file} must not load");
        assert!(ac.load_errors().iter().any(|e| e.contains(&file)), "{file}: {:?}", ac.load_errors());
    }
}

#[test]
fn the_same_damage_in_a_later_link_stops_the_decode_there() {
    // A chained file whose second link has a hostile header: the first link's audio is kept and
    // the stop is reported, as for any bad header of a later link.
    let first = parse(&fixture("tone_mono.ogg"));
    let seconds = [
        with_comment(|p, at| set_u32(p, at, u32::MAX)),
        with_comment(|p, _| set_u32(p, 7, 0xFFFF_FFF0)),
        with_setup(hostile_setup(0xFF_FFFF, 0xFFFF, 1)),
        with_setup(hostile_setup(0xFF_FFFF, 0xFFFF, 2)),
    ];
    for (k, mut second) in seconds.into_iter().enumerate() {
        for p in &mut second {
            p.serial = p.serial.wrapping_add(1);
        }
        let bytes = [build(&first), build(&second)].concat();
        assert_eq!(decode_everything(&bytes), None, "case {k}: no panic");
        let d = decode_ogg_report(&bytes).unwrap_or_else(|e| panic!("case {k}: {e}"));
        assert_eq!(d.clip.len_frames(), 22_050, "case {k}: the first link");
        let why = d.stopped_early.expect("the stop is reported");
        assert!(why.contains("BadHeader"), "case {k}: {why}");
        let v = VorbisClip::from_ogg(&bytes).unwrap();
        assert_eq!(v.len_frames(), 22_050, "case {k}");
    }
}
