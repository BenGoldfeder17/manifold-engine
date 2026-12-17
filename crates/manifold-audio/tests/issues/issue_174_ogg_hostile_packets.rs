//! Issue 174, follow-up: damaged Ogg Vorbis packets do not panic the decoder. A packet whose
//! mode number points past the stream's last mode used to panic inside lewton's
//! `get_decoded_sample_count` (it indexes the mode table without a check) before the packet was
//! tried; such a packet is now skipped like any other unreadable packet. The damage test runs
//! each case through `decode_ogg`, `decode_ogg_report` and `VorbisClip` (whole and partial
//! decodes) inside `catch_unwind`; the bad-mode file also goes through the Audio Center's file
//! loading. Headers that declare sizes the packet cannot back, which used to abort the process
//! (no panic to catch), are covered in `issue_174_ogg_hostile_headers`.

use crate::ogg_pages::{Page, build, fixture, parse};
use manifold_audio::{AudioCenter, VorbisClip, decode_ogg, decode_ogg_report};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bits of `bytes`, least significant bit of each byte first (Vorbis bit packing).
pub(crate) fn bits_of(bytes: &[u8]) -> Vec<bool> {
    bytes.iter().flat_map(|&b| (0..8).map(move |i| b >> i & 1 == 1)).collect()
}

/// Bytes of `bits` (least significant bit first), the last byte padded with zero bits.
pub(crate) fn bytes_of(bits: &[bool]) -> Vec<u8> {
    bits.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |b, (i, &x)| b | (x as u8) << i)).collect()
}

/// `width` bits of `value`, least significant first.
pub(crate) fn push_bits(bits: &mut Vec<bool>, value: u32, width: usize) {
    bits.extend((0..width).map(|i| value >> i & 1 == 1));
}

/// Position of the header packet `k` (0 ident, 1 comment, 2 setup) as (page, packet).
pub(crate) fn header_packet(pages: &[Page], k: usize) -> (usize, usize) {
    let mut seen = 0;
    for (i, p) in pages.iter().enumerate() {
        if k < seen + p.packets.len() {
            return (i, k - seen);
        }
        seen += p.packets.len();
    }
    panic!("no header packet {k}");
}

/// Bits per mode in a Vorbis setup header: block flag, window type (16), transform type (16) and
/// mapping (8).
const MODE_BITS: usize = 41;

/// `name` re-encoded with a third mode (a copy of mode 0) in its setup header, so that its audio
/// packets carry a 2-bit mode number; every audio packet gets the extra (zero) mode bit, so the
/// stream decodes to the same audio. libvorbis writes two modes; a stream with 3, 5, 6 or 7 has
/// mode numbers that can point past the last mode.
fn with_three_modes(name: &str) -> Vec<Page> {
    let mut pages = parse(&fixture(name));
    let (sp, sk) = header_packet(&pages, 2);
    let setup = bits_of(&pages[sp].packets[sk]);
    // The setup header ends with the modes and a framing bit set to 1, then zero padding.
    let framing = setup.iter().rposition(|&b| b).expect("framing bit");
    let modes_at = framing - 2 * MODE_BITS;
    let count_at = modes_at - 6;
    let count = (0..6).fold(0u32, |v, i| v | (setup[count_at + i] as u32) << i);
    assert_eq!(count, 1, "{name}: the fixture has two modes");
    for m in 0..2 {
        let mode = &setup[modes_at + m * MODE_BITS..modes_at + (m + 1) * MODE_BITS];
        assert!(mode[1..33].iter().all(|&b| !b), "{name}: mode {m} has window and transform type 0");
    }
    let mut out = setup[..count_at].to_vec();
    push_bits(&mut out, 2, 6);
    out.extend_from_slice(&setup[modes_at..framing]);
    out.extend_from_within(modes_at..modes_at + MODE_BITS);
    out.push(true);
    pages[sp].packets[sk] = bytes_of(&out);
    // Audio packets: header flag (1 bit), then the mode number, 1 bit before and 2 bits now.
    for (i, k) in audio_packets(&pages) {
        let mut bits = bits_of(&pages[i].packets[k]);
        bits.insert(2, false);
        // One byte longer: the decoder reaches the end of the packet no earlier than before, so
        // every sample stays the same.
        pages[i].packets[k] = bytes_of(&bits);
    }
    pages
}

/// Every audio packet of `pages` as (page, packet), header packets left out.
fn audio_packets(pages: &[Page]) -> Vec<(usize, usize)> {
    let (sp, sk) = header_packet(pages, 2);
    let mut out = Vec::new();
    for (i, p) in pages.iter().enumerate().skip(sp) {
        for (k, packet) in p.packets.iter().enumerate() {
            if (i, k) > (sp, sk) && !packet.is_empty() {
                out.push((i, k));
            }
        }
    }
    out
}

thread_local! {
    /// Panics raised on this thread since [`count_panics`] was first called, caught or not.
    static PANICS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count every panic raised on this thread from now on (a panic hook that counts and then
/// calls the hook that was there before, so the usual message is still printed); returns the
/// count so far, which the caller can subtract from a later one.
pub(crate) fn count_panics() -> usize {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            PANICS.with(|p| p.set(p.get() + 1));
            previous(info);
        }));
    });
    PANICS.with(|p| p.get())
}

/// Runs every decoder on `bytes` and returns the panic message, if one panicked.
pub(crate) fn decode_everything(bytes: &[u8]) -> Option<String> {
    let run = catch_unwind(AssertUnwindSafe(|| {
        let _ = decode_ogg(bytes);
        let _ = decode_ogg_report(bytes);
        if let Ok(v) = VorbisClip::from_ogg(bytes) {
            let all = v.decode();
            assert_eq!(all.len_frames(), v.len_frames());
            let _ = v.decode_range(v.len_frames() / 3, 5_000);
        }
    }));
    run.err().map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

#[test]
fn a_three_mode_stream_decodes_like_the_two_mode_one() {
    // Guards the re-encoding the other tests rely on.
    for name in ["bursts_mono.ogg", "tone_stereo.ogg"] {
        let clean = decode_ogg(&fixture(name)).unwrap();
        let d = decode_ogg_report(&build(&with_three_modes(name))).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(d.skipped_packets, 0, "{name}");
        assert_eq!(d.clip.len_frames(), clean.len_frames(), "{name}");
        assert_eq!(d.clip.samples_left, clean.samples_left, "{name}");
        assert_eq!(d.clip.samples_right, clean.samples_right, "{name}");
    }
}

#[test]
fn a_mode_number_past_the_last_mode_is_skipped_not_a_panic() {
    let mut pages = with_three_modes("bursts_mono.ogg");
    let packets = audio_packets(&pages);
    let (i, k) = packets[packets.len() / 2];
    // Mode number 3 of modes 0..=2.
    pages[i].packets[k][0] |= 0b110;
    let bytes = build(&pages);
    assert_eq!(decode_everything(&bytes), None, "a bad mode number must not panic");
    let d = decode_ogg_report(&bytes).unwrap();
    assert_eq!(d.skipped_packets, 1);
    let v = VorbisClip::from_ogg(&bytes).unwrap();
    assert_eq!(v.len_frames(), d.clip.len_frames());
    assert_eq!(v.warnings().len(), 1, "{:?}", v.warnings());

    // The Audio Center loads it with a warning.
    let dir = std::env::temp_dir().join(format!("manifold_issue_174_modes_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("audio")).unwrap();
    std::fs::write(dir.join("audio/bad_mode.ogg"), &bytes).unwrap();
    let loaded = catch_unwind(|| AudioCenter::load_from_dirs(std::slice::from_ref(&dir), 44_100));
    let _ = std::fs::remove_dir_all(&dir);
    let ac = loaded.expect("loading the file must not panic");
    assert!(ac.has_pcm("bad_mode"), "{:?}", ac.load_errors());
    assert!(ac.load_warnings().iter().any(|w| w.contains("skipped 1 damaged")), "{:?}", ac.load_warnings());
}

/// A small deterministic generator for the damage patterns.
struct XorShift(u32);

impl XorShift {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

#[test]
fn damaged_packets_never_panic_a_decoder() {
    // Each case damages one packet (header packets too) of a real stream, with page checksums
    // fixed so the damage reaches the Vorbis decoder: every bit of the first byte (the packet
    // type, the mode number and the window flags) one at a time, and a few random bytes.
    let panics_before = count_panics();
    let mut rng = XorShift(0x5EED_1740);
    let mut cases = 0;
    for (name, pages) in [
        ("tone_stereo.ogg", parse(&fixture("tone_stereo.ogg"))),
        ("bursts_mono.ogg, 3 modes", with_three_modes("bursts_mono.ogg")),
    ] {
        for (i, p) in pages.iter().enumerate() {
            for k in 0..p.packets.len() {
                let len = p.packets[k].len();
                if len == 0 {
                    continue;
                }
                let mut damage: Vec<(usize, u8)> = (0..8).map(|b| (0, 1u8 << b)).collect();
                // Header packets (the codebooks are in the setup header) get more.
                let random = if (i, k) <= header_packet(&pages, 2) { 40 } else { 4 };
                for _ in 0..random {
                    let at = rng.next() as usize % len;
                    damage.push((at, (rng.next() % 255 + 1) as u8));
                }
                for (at, xor) in damage {
                    let mut bad = pages.clone();
                    bad[i].packets[k][at] ^= xor;
                    let bytes = build(&bad);
                    if let Some(why) = decode_everything(&bytes) {
                        panic!("{name}: page {i}, packet {k}, byte {at} ^ {xor:#04x} panicked: {why}");
                    }
                    cases += 1;
                }
            }
        }
        // Page headers with a valid checksum but odd fields: any granule position (also 2^63
        // and above), page flags, sequence numbers and a serial of another stream.
        for i in 0..pages.len() {
            for case in 0..6 {
                let mut bad = pages.clone();
                let random = (rng.next() as u64) << 32 | rng.next() as u64;
                let p = &mut bad[i];
                match case {
                    0 => p.granule = random,
                    1 => p.granule = random | 1 << 63,
                    2 => p.header_type ^= (rng.next() % 7 + 1) as u8,
                    3 => p.sequence = rng.next(),
                    4 => p.serial ^= 1,
                    _ => p.granule = p.granule.wrapping_sub(rng.next() as u64 % 5_000),
                }
                if let Some(why) = decode_everything(&build(&bad)) {
                    panic!("{name}: page {i}, header case {case} panicked: {why}");
                }
                cases += 1;
            }
        }
    }
    // A packet cut short, and one lengthened with junk, on every audio packet of one stream.
    let pages = with_three_modes("bursts_mono.ogg");
    for (i, k) in audio_packets(&pages) {
        for cut in [1usize, 2, 7] {
            let mut bad = pages.clone();
            let p = &mut bad[i].packets[k];
            p.truncate(cut.min(p.len()));
            assert_eq!(decode_everything(&build(&bad)), None, "page {i}, packet {k} cut to {cut} bytes");
        }
        let mut bad = pages.clone();
        bad[i].packets[k].extend((0..40).map(|_| rng.next() as u8));
        assert_eq!(decode_everything(&build(&bad)), None, "page {i}, packet {k} lengthened");
        cases += 4;
    }
    // Every case above failed the test if a panic escaped; the panics counted here were raised
    // inside lewton or ogg and caught by the engine (each handled as damage).
    let caught = count_panics() - panics_before;
    println!("{cases} damaged streams decoded without a panic escaping; {caught} panics caught inside");
    assert!(cases > 1_500, "{cases}");
}
