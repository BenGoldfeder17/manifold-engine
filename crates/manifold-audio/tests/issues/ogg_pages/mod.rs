//! Test helper: take an Ogg file apart into pages and packets and put it back together (with
//! fresh page checksums), so tests can damage a real Vorbis stream in controlled ways.
//!
//! The fixtures in `tests/fixtures/` were synthesized for these tests (sine tones and noise
//! bursts, no recorded material) and encoded with libvorbis through libsndfile:
//! - `tone_mono.ogg`: 1 s, mono, 22,050 Hz, 22,050 frames, all audio on one page;
//! - `tone_stereo.ogg`: 0.25 s, stereo, 22,050 Hz, 5,512 frames, all audio on one page;
//! - `blip_mono.ogg`: 0.05 s, mono, 8,000 Hz, 400 frames, all audio on one page;
//! - `bursts_mono.ogg`: about 1 s of tone with noise bursts, mono, 44,100 Hz, 44,403 frames,
//!   audio on several pages, with a long block followed by a short one at a page end.
#![allow(dead_code, reason = "each test file uses its own part of the helper")]

use std::path::PathBuf;

pub fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[derive(Clone, Debug)]
pub struct Page {
    /// 0x01 = continues a packet, 0x02 = first page of a stream, 0x04 = last page of a stream.
    pub header_type: u8,
    pub granule: u64,
    pub serial: u32,
    pub sequence: u32,
    /// The packets that end on this page (none of the fixtures has a packet spanning pages).
    pub packets: Vec<Vec<u8>>,
}

fn ogg_crc(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in bytes {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c1_1db7 } else { crc << 1 };
        }
    }
    crc
}

pub fn parse(bytes: &[u8]) -> Vec<Page> {
    let mut pages = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        assert_eq!(&bytes[at..at + 4], b"OggS");
        let segments = bytes[at + 26] as usize;
        let lacing = &bytes[at + 27..at + 27 + segments];
        let mut body = at + 27 + segments;
        let mut packets = Vec::new();
        let mut packet = Vec::new();
        for &l in lacing {
            packet.extend_from_slice(&bytes[body..body + l as usize]);
            body += l as usize;
            if l < 255 {
                packets.push(std::mem::take(&mut packet));
            }
        }
        assert!(packet.is_empty(), "the fixtures have no packet that spans pages");
        pages.push(Page {
            header_type: bytes[at + 5],
            granule: u64::from_le_bytes(bytes[at + 6..at + 14].try_into().unwrap()),
            serial: u32::from_le_bytes(bytes[at + 14..at + 18].try_into().unwrap()),
            sequence: u32::from_le_bytes(bytes[at + 18..at + 22].try_into().unwrap()),
            packets,
        });
        at = body;
    }
    pages
}

pub fn build(pages: &[Page]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in pages {
        let mut lacing = Vec::new();
        for packet in &p.packets {
            lacing.extend(std::iter::repeat_n(255u8, packet.len() / 255));
            lacing.push((packet.len() % 255) as u8);
        }
        assert!(lacing.len() <= 255, "too many segments for one page");
        let mut page = b"OggS\0".to_vec();
        page.push(p.header_type);
        page.extend_from_slice(&p.granule.to_le_bytes());
        page.extend_from_slice(&p.serial.to_le_bytes());
        page.extend_from_slice(&p.sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        for packet in &p.packets {
            page.extend_from_slice(packet);
        }
        let crc = ogg_crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&page);
    }
    out
}

/// Granule position of the last page: the length in frames the file declares.
pub fn final_granule(bytes: &[u8]) -> usize {
    parse(bytes).last().unwrap().granule as usize
}

/// Indices of the pages that hold audio packets (everything after the three header packets).
pub fn audio_pages(pages: &[Page]) -> Vec<usize> {
    let mut seen = 0;
    let mut out = Vec::new();
    for (i, p) in pages.iter().enumerate() {
        if seen >= 3 {
            out.push(i);
        }
        seen += p.packets.len();
    }
    out
}
