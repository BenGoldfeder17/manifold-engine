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
//!
//! A setup header can also pass those checks and still make lewton panic later, while it decodes
//! audio packets (an index past the codebook table, a division by 0 dimensions, an overflow in
//! a debug build). The engine refuses codebooks of 0 dimensions with the header, and catches
//! every other panic inside lewton: each packet that panics is skipped as damaged, so such a
//! file is an error and the Audio Center skips it.

use crate::issue_174_ogg_hostile_packets::{bytes_of, count_panics, decode_everything, header_packet, push_bits};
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

// Setup headers that pass the size checks but make lewton panic while it decodes audio
// packets (review finding S2). They are written from scratch: one mono 22,050 Hz stream with
// short blocks of 256 frames, one mode, one mapping, one floor and one residue.

/// A codebook of 2 entries of codeword length 1 and `dimensions` dimensions, with a lookup
/// table of type `lookup` (0: none; 1 and 2: multiplicands of one bit, all 0).
fn codebook(bits: &mut Vec<bool>, dimensions: u32, lookup: u32) {
    push_bits(bits, 0x56_4342, 24);
    push_bits(bits, dimensions, 16);
    push_bits(bits, 2, 24);
    push_bits(bits, 0, 1); // not ordered
    push_bits(bits, 0, 1); // not sparse
    push_bits(bits, 0, 5); // length 1
    push_bits(bits, 0, 5); // length 1
    push_bits(bits, lookup, 4);
    if lookup > 0 {
        push_bits(bits, 0, 32); // minimum
        push_bits(bits, 0, 32); // delta
        push_bits(bits, 0, 4); // 1 bit per value
        push_bits(bits, 0, 1); // not a sequence
        // lookup 1: lookup1_values(2, d) = 2 for 1 dimension; lookup 2: 2 x d values.
        let values = if lookup == 1 { if dimensions == 1 { 2 } else { 1 } } else { 2 * dimensions as usize };
        bits.extend(std::iter::repeat_n(false, values));
    }
}

/// A floor of type 0 of `order` with one book, `book`.
fn floor0(bits: &mut Vec<bool>, order: u32, book: u32) {
    push_bits(bits, 0, 16);
    push_bits(bits, order, 8);
    push_bits(bits, 22_050, 16); // rate
    push_bits(bits, 256, 16); // bark map size
    push_bits(bits, 8, 6); // amplitude bits
    push_bits(bits, 0, 8); // amplitude offset
    push_bits(bits, 0, 4); // one book
    push_bits(bits, book, 8);
}

/// A floor of type 1 with no partitions (two points).
fn floor1(bits: &mut Vec<bool>) {
    push_bits(bits, 1, 16);
    push_bits(bits, 0, 5); // no partitions
    push_bits(bits, 0, 2); // multiplier 1
    push_bits(bits, 8, 4); // range bits
}

/// A residue of type 0 over the whole short block, partitions of 32, one classification read
/// with `classbook`, whose first pass uses `book` (none for `None`).
fn residue0(bits: &mut Vec<bool>, classbook: u32, book: Option<u32>) {
    push_bits(bits, 0, 16);
    push_bits(bits, 0, 24); // begin
    push_bits(bits, 128, 24); // end
    push_bits(bits, 31, 24); // partition size 32
    push_bits(bits, 0, 6); // one classification
    push_bits(bits, classbook, 8);
    push_bits(bits, u32::from(book.is_some()), 3); // cascade: pass 0
    push_bits(bits, 0, 1);
    if let Some(book) = book {
        push_bits(bits, book, 8);
    }
}

/// A stream with the given codebooks, floor and residue (written by the closures), and 20
/// audio packets of `audio`.
fn panic_stream(
    books: &[(u32, u32)],
    floor: impl Fn(&mut Vec<bool>),
    residue: impl Fn(&mut Vec<bool>),
    audio: &[u8],
) -> Vec<u8> {
    let mut bits = Vec::new();
    push_bits(&mut bits, books.len() as u32 - 1, 8);
    for &(dimensions, lookup) in books {
        codebook(&mut bits, dimensions, lookup);
    }
    push_bits(&mut bits, 0, 6); // one time-domain entry
    push_bits(&mut bits, 0, 16);
    push_bits(&mut bits, 0, 6); // one floor
    floor(&mut bits);
    push_bits(&mut bits, 0, 6); // one residue
    residue(&mut bits);
    push_bits(&mut bits, 0, 6); // one mapping: one submap, no coupling
    push_bits(&mut bits, 0, 16);
    push_bits(&mut bits, 0, 1);
    push_bits(&mut bits, 0, 1);
    push_bits(&mut bits, 0, 2);
    push_bits(&mut bits, 0, 8);
    push_bits(&mut bits, 0, 8); // floor 0
    push_bits(&mut bits, 0, 8); // residue 0
    push_bits(&mut bits, 0, 6); // one mode: short blocks, mapping 0
    push_bits(&mut bits, 0, 1);
    push_bits(&mut bits, 0, 16);
    push_bits(&mut bits, 0, 16);
    push_bits(&mut bits, 0, 8);
    push_bits(&mut bits, 1, 1); // framing
    let mut setup = b"\x05vorbis".to_vec();
    setup.extend(bytes_of(&bits));
    let mut ident = b"\x01vorbis".to_vec();
    ident.extend(0u32.to_le_bytes());
    ident.push(1);
    ident.extend(22_050u32.to_le_bytes());
    ident.extend([0u8; 12]);
    ident.push(0xB8); // blocks of 2^8 and 2^11
    ident.push(1);
    let mut comment = b"\x03vorbis".to_vec();
    comment.extend([0u8; 8]);
    comment.push(1);
    let serial = 0x5EED;
    let page = |header_type, granule, sequence, packets| Page { header_type, granule, serial, sequence, packets };
    build(&[
        page(2, 0, 0, vec![ident]),
        page(0, 0, 1, vec![comment, setup]),
        page(4, 19 * 128, 2, vec![audio.to_vec(); 20]),
    ])
}

/// The two files of the review (a floor 0 book index equal to the codebook count, which
/// lewton's header check lets through and its decode indexes with; a residue book of 0
/// dimensions, which it divides by) and a floor 0 of order 1 (`order - 3` underflows).
fn panic_files() -> Vec<(&'static str, Vec<u8>)> {
    // Audio bit, amplitude 0xFF, book number 0, then zeros (one-bit codewords).
    let floor0_packet = [0xFE, 0x01, 0, 0, 0, 0];
    // Audio bit, floor 1 in use with both points at 0x40, then zeros.
    let floor1_packet = [0x02, 0x81, 0x00, 0, 0, 0];
    vec![
        (
            "floor 0 book index = codebook count",
            panic_stream(&[(1, 0)], |b| floor0(b, 2, 1), |b| residue0(b, 0, None), &floor0_packet),
        ),
        (
            "residue book of 0 dimensions",
            panic_stream(&[(0, 2), (1, 0)], floor1, |b| residue0(b, 1, Some(0)), &floor1_packet),
        ),
        ("floor 0 of order 1", panic_stream(&[(1, 1)], |b| floor0(b, 1, 0), |b| residue0(b, 0, None), &floor0_packet)),
    ]
}

#[test]
fn a_header_that_makes_the_decoder_panic_gives_an_error_not_a_panic() {
    for (name, bytes) in panic_files() {
        assert_eq!(decode_everything(&bytes), None, "{name}: a panic escaped");
        let e = decode_ogg(&bytes).expect_err(name);
        assert!(e.contains("decode error"), "{name}: {e}");
        assert!(VorbisClip::from_ogg(&bytes).is_err(), "{name}");
    }
    // The 0-dimension book is refused with the header; the others pass the header checks and
    // every audio packet is skipped as damaged (the panic is caught).
    let files = panic_files();
    let e = decode_ogg(&files[1].1).unwrap_err();
    assert!(e.contains("header decode error"), "{e}");
    for k in [0, 2] {
        let before = count_panics();
        let e = decode_ogg(&files[k].1).unwrap_err();
        assert!(e.contains("20 of 20 audio packets are damaged"), "{}: {e}", files[k].0);
        assert_eq!(count_panics() - before, 20, "{}: one caught panic per packet", files[k].0);
    }
}

#[test]
fn the_audio_center_skips_a_file_whose_decode_panics() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_174_panics_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("audio")).unwrap();
    for (i, (_, bytes)) in panic_files().into_iter().enumerate() {
        std::fs::write(dir.join(format!("audio/panics_{i}.ogg")), bytes).unwrap();
    }
    std::fs::write(dir.join("audio/clean_tone.ogg"), fixture("tone_mono.ogg")).unwrap();
    let ac = std::panic::catch_unwind(|| AudioCenter::load_from_dirs(std::slice::from_ref(&dir), 44_100));
    let _ = std::fs::remove_dir_all(&dir);
    let ac = ac.expect("loading must not panic");
    assert!(ac.has_pcm("clean_tone"));
    for i in 0..panic_files().len() {
        let file = format!("panics_{i}.ogg");
        assert!(!ac.has_pcm(&format!("panics_{i}")), "{file} must not load");
        assert!(ac.load_errors().iter().any(|e| e.contains(&file)), "{file}: {:?}", ac.load_errors());
    }
}
