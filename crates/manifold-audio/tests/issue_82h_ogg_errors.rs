//! Issue 82 (Ogg errors): `decode_ogg` names what an Ogg file holds when it is not Vorbis,
//! reads the Vorbis stream out of multi-stream files, refuses chains whose links differ in
//! format, and names `lewton`'s error when it still fails. The pages are built here (no
//! `.ogg` file or Vorbis encoder in the repository), each with a valid CRC.

use manifold_audio::decode_ogg;

const BOS: u8 = 0x02;

/// Ogg CRC-32: MSB-first, polynomial 0x04C11DB7, initial value 0, no final XOR.
fn ogg_crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// One Ogg page holding whole packets (every packet ends with a lacing value below 255).
fn page(header_type: u8, granule: u64, serial: u32, sequence: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut lacing = Vec::new();
    let mut body = Vec::new();
    for p in packets {
        let mut n = p.len();
        while n >= 255 {
            lacing.push(255u8);
            n -= 255;
        }
        lacing.push(n as u8);
        body.extend_from_slice(p);
    }
    assert!(lacing.len() <= 255);
    let mut out = b"OggS".to_vec();
    out.push(0);
    out.push(header_type);
    out.extend_from_slice(&granule.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&sequence.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.push(lacing.len() as u8);
    out.extend_from_slice(&lacing);
    out.extend_from_slice(&body);
    let crc = ogg_crc(&out);
    out[22..26].copy_from_slice(&crc.to_le_bytes());
    out
}

/// A 30-byte Vorbis identification header.
fn ident(channels: u8, rate: u32, bitrate_nominal: i32, blocksizes: u8, framing: u8) -> Vec<u8> {
    let mut h = b"\x01vorbis".to_vec();
    h.extend_from_slice(&0u32.to_le_bytes());
    h.push(channels);
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&0i32.to_le_bytes());
    h.extend_from_slice(&bitrate_nominal.to_le_bytes());
    h.extend_from_slice(&0i32.to_le_bytes());
    h.push(blocksizes);
    h.push(framing);
    assert_eq!(h.len(), 30);
    h
}

fn ident_2ch_44k() -> Vec<u8> {
    ident(2, 44_100, 112_000, 0xb8, 1)
}

/// A valid comment header: no vendor string, no comments, framing bit set.
fn comment() -> Vec<u8> {
    let mut h = b"\x03vorbis".to_vec();
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.push(1);
    h
}

fn err_of(bytes: &[u8]) -> String {
    match decode_ogg(bytes) {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

#[test]
fn crc_matches_the_ogg_reference_values() {
    assert_eq!(ogg_crc(b"==!"), 0x9f85_8776);
    let mut reference = page(BOS, 0, 0x5b90_a374, 0, &[&ident(2, 44_100, 0x0001_b580, 0xb8, 1)]);
    // The reference page has bitrate_maximum 0 and bitrate_minimum 0, as built here.
    reference[22..26].copy_from_slice(&[0; 4]);
    assert_eq!(ogg_crc(&reference), 0x3d4e_946d);
}

#[test]
fn opus_file_is_named() {
    let bytes = page(BOS, 0, 7, 0, &[b"OpusHead\x01\x02\x38\x01\x80\xbb\x00\x00\x00\x00\x00"]);
    let e = err_of(&bytes);
    assert!(e.contains("Opus"), "{e}");
    assert!(e.contains("Vorbis"), "{e}");
    assert!(e.contains("ffmpeg"), "{e}");
}

#[test]
fn flac_and_unknown_are_named() {
    let flac = page(BOS, 0, 7, 0, &[b"\x7fFLAC\x01\x00\x00\x01fLaC"]);
    let e = err_of(&flac);
    assert!(e.contains("FLAC"), "{e}");

    let unknown = page(BOS, 0, 7, 0, &[b"XYZW1234abcd"]);
    let e = err_of(&unknown);
    assert!(e.contains("unknown"), "{e}");

    let e = err_of(b"RIFF\x24\x00\x00\x00WAVEnot an ogg at all");
    assert!(e.contains("not an Ogg file"), "{e}");
}

#[test]
fn opus_file_with_a_trailer_is_still_named() {
    // An ID3v1 tag after the last page: the page walk fails, the decoder gets the bytes as they
    // are, and the error still says what the first stream holds.
    let mut bytes = page(BOS, 0, 7, 0, &[b"OpusHead\x01\x02\x38\x01\x80\xbb\x00\x00\x00\x00\x00"]);
    let mut tag = b"TAG".to_vec();
    tag.resize(128, b' ');
    bytes.extend(tag);
    let e = err_of(&bytes);
    assert!(e.contains("Opus"), "{e}");
    assert!(e.contains("ffmpeg"), "{e}");

    // A Vorbis first page with a trailer keeps the decoder's own error.
    let mut bytes = page(BOS, 0, 3, 0, &[&ident(2, 44_100, 112_000, 0xb8, 0)]);
    bytes.extend(b"TAG trailer".iter());
    let e = err_of(&bytes);
    assert!(e.contains("BadHeader("), "{e}");
    assert!(!e.contains("first stream"), "{e}");
}

#[test]
fn skeleton_then_vorbis_reaches_vorbis_headers() {
    let mut bytes = page(BOS, 0, 1, 0, &[b"fishead\x00\x03\x00\x00\x00\x00\x00\x00\x00"]);
    bytes.extend(page(BOS, 0, 2, 0, &[&ident_2ch_44k()]));
    bytes.extend(page(0, 0, 2, 1, &[&comment()]));
    bytes.extend(page(0, 0, 2, 2, &[b"\x05vorbis"]));
    let e = err_of(&bytes);
    assert!(e.contains("BadHeader(EndOfPacket)"), "{e}");
    assert!(e.contains("44100"), "{e}");
    assert!(!e.contains("HeaderIsAudio"), "{e}");
}

#[test]
fn lewton_error_names_its_variant() {
    let bytes = page(BOS, 0, 3, 0, &[&ident(2, 44_100, 112_000, 0xb8, 0)]);
    let e = err_of(&bytes);
    assert!(e.contains("BadHeader(HeaderBadFormat)"), "{e}");
    assert!(!e.contains("OggError"), "{e}");
}

#[test]
fn junk_before_the_first_page_still_goes_to_lewton() {
    let mut bytes = b"xxxxx".to_vec();
    bytes.extend(page(BOS, 0, 3, 0, &[&ident(2, 44_100, 112_000, 0xb8, 0)]));
    let e = err_of(&bytes);
    assert!(e.contains("BadHeader("), "{e}");
    assert!(!e.contains("not an Ogg file"), "{e}");
}

/// The fixed wording of the chain error.
const CHAIN_ERROR: &str = "links in different formats";

#[test]
fn chained_links_with_different_formats_are_refused() {
    let mut bytes = page(BOS, 0, 1, 0, &[&ident_2ch_44k()]);
    bytes.extend(page(0, 0, 1, 1, &[&comment()]));
    bytes.extend(page(BOS, 0, 2, 0, &[&ident(1, 22_050, 64_000, 0xb8, 1)]));
    let e = err_of(&bytes);
    assert!(e.contains(CHAIN_ERROR), "{e}");
    assert!(e.contains("44100"), "{e}");
    assert!(e.contains("22050"), "{e}");
}

#[test]
fn chained_links_with_the_same_format_are_not_refused() {
    let mut bytes = page(BOS, 0, 1, 0, &[&ident_2ch_44k()]);
    bytes.extend(page(0, 0, 1, 1, &[&comment()]));
    bytes.extend(page(BOS, 0, 2, 0, &[&ident(2, 44_100, 64_000, 0x99, 1)]));
    let e = err_of(&bytes);
    assert!(e.contains("OggError("), "{e}");
    assert!(!e.contains(CHAIN_ERROR), "{e}");
}
