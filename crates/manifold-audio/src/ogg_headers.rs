//! Checks of the Vorbis comment and setup headers before lewton reads them.
//!
//! lewton reserves memory from sizes the file declares before it checks that the packet holds
//! the data: the comment header's vendor and comment lengths and its comment count, and in the
//! setup header each codebook's codeword-length table (`entries` bytes), its multiplicand table
//! (`entries x dimensions` values for lookup type 2) and its expanded vector table
//! (`entries x dimensions` floats, for lookup types 1 and 2). A file that declares a few billion
//! of them makes the allocation fail, and a failed allocation aborts the process: no error, no
//! panic that `catch_unwind` could stop. So every header goes through [`check_comment`] or
//! [`check_setup`] first, which read the same fields with a bounds-checked bit reader, allocate
//! nothing, and refuse a header whose sizes the packet cannot back or that is larger than any
//! encoder writes (the caps below).
//!
//! The rest of the setup header needs no check: floors, residues, mappings and modes hold at most
//! 64 entries each, floor 1 at most 65 points, a residue at most 64 classifications, a mapping
//! at most 256 coupling steps, and a floor 0's bark map one block (at most 4096 values); the
//! residue range is cut to the block size where it is used. The identification header is read
//! by lewton alone: its fields are fixed-size, and lewton refuses block sizes outside 64..=8192
//! (or a short block longer than the long one), 0 channels, a sample rate of 0 and a missing
//! framing bit; what it reserves from them is bounded by the block size and the channel count
//! (at most 255).

use lewton::header::HeaderReadError;

// The caps below are set from what encoders write, measured with `setup_sizes` on every Ogg
// Vorbis file of the repository (the four test fixtures, libvorbis through libsndfile: mono and
// stereo, 8 to 44.1 kHz) and on two other libvorbis files found on the development machine (an
// example file shipped with pygame and a test fixture of the `rune` crate). The largest values
// seen: a codebook of 6,561 entries, 8 dimensions and 52,488 vector values (the stereo files),
// and a setup header of 10,423 entries and 60,710 vector values in all. Each cap leaves a
// margin of at least 30 over that. The spec allows far more (2^24 entries of 2^16 dimensions),
// which no encoder writes and lewton would try to hold in memory.

/// Most entries one codebook may declare (measured at most 6,561; margin 40).
pub(crate) const MAX_CODEBOOK_ENTRIES: u32 = 1 << 18;
/// Most dimensions one codebook may declare (measured at most 8; margin 32). A residue's
/// classification book's dimensions size a table lewton allocates for every audio packet.
pub(crate) const MAX_CODEBOOK_DIMENSIONS: u32 = 1 << 8;
/// Most values (`entries x dimensions`, 4 bytes each) one codebook's vector table may hold
/// (measured at most 52,488; margin 40; 8 MB).
pub(crate) const MAX_CODEBOOK_VALUES: u64 = 1 << 21;
/// Most codebook entries one setup header may declare in all, over up to 256 codebooks
/// (measured at most 10,423; margin 100). Building the Huffman trees of this many entries takes
/// on the order of 100 MB for a moment.
pub(crate) const MAX_SETUP_ENTRIES: u64 = 1 << 20;
/// Most vector-table values one setup header may declare in all (measured at most 60,710;
/// margin 138; 32 MB).
pub(crate) const MAX_SETUP_VALUES: u64 = 1 << 23;
/// Longest codeword: 32 bits (the unordered form cannot say more; libvorbis refuses more in the
/// ordered form, and lewton would overflow its length counter after 255).
const MAX_CODEWORD_BITS: u32 = 32;

/// A bit reader over one packet, least significant bit first (Vorbis bit packing).
struct Bits<'a> {
    data: &'a [u8],
    pos: u64,
}

impl Bits<'_> {
    fn left(&self) -> u64 {
        (self.data.len() as u64 * 8).saturating_sub(self.pos)
    }

    /// `n <= 32` bits; `None` past the end of the packet.
    fn read(&mut self, n: u32) -> Option<u32> {
        if u64::from(n) > self.left() {
            return None;
        }
        let mut v = 0u64;
        for i in 0..u64::from(n) {
            let p = self.pos + i;
            v |= u64::from(self.data[(p / 8) as usize] >> (p % 8) & 1) << i;
        }
        self.pos += u64::from(n);
        Some(v as u32)
    }
}

/// Bits needed for `x` (Vorbis `ilog`).
fn ilog(x: u64) -> u32 {
    64 - x.leading_zeros()
}

/// True when `packet` starts like a Vorbis header of `kind` (1, 3 or 5): only then does lewton
/// read past its first seven bytes.
fn is_header(packet: &[u8], kind: u8) -> bool {
    packet.len() >= 7 && packet[0] == kind && &packet[1..7] == b"vorbis"
}

/// Refuse a comment header whose vendor length, comment count or a comment length is more than
/// the packet holds (lewton would reserve that much before reading it). Anything else is left
/// to lewton, which then reads only what the packet holds.
pub(crate) fn check_comment(packet: &[u8]) -> Result<(), HeaderReadError> {
    if !is_header(packet, 3) {
        return Ok(());
    }
    let mut at = 7usize;
    let take = |at: &mut usize| -> Option<usize> {
        let b = packet.get(*at..*at + 4)?;
        *at += 4;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let short = Err(HeaderReadError::EndOfPacket);
    let Some(vendor) = take(&mut at) else { return Ok(()) };
    if vendor > packet.len() - at {
        return short;
    }
    at += vendor;
    let Some(count) = take(&mut at) else { return Ok(()) };
    // Every comment takes at least its 4-byte length.
    if count > (packet.len() - at) / 4 {
        return short;
    }
    for _ in 0..count {
        let Some(len) = take(&mut at) else { return Ok(()) };
        if len > packet.len() - at {
            return short;
        }
        at += len;
    }
    Ok(())
}

/// `lookup1_values` of the Vorbis spec as lewton computes it: the largest `r` with
/// `r^dimensions <= entries` (`u32::MAX` for 0 dimensions and entries).
fn lookup1_values(entries: u32, dimensions: u16) -> u64 {
    if dimensions == 0 {
        return if entries == 0 { 0 } else { u64::from(u32::MAX) };
    }
    let fits = |r: u64| {
        let mut p = 1u64;
        for _ in 0..dimensions {
            p = p.saturating_mul(r);
            if p > u64::from(entries) {
                return false;
            }
        }
        true
    };
    let (mut lo, mut hi) = (0u64, u64::from(entries).max(1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if fits(mid) { lo = mid } else { hi = mid - 1 }
    }
    lo
}

/// What one setup header declares, for the checks and for measuring encoders' output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SetupSizes {
    pub(crate) codebooks: u32,
    pub(crate) max_entries: u32,
    pub(crate) max_dimensions: u32,
    pub(crate) max_values: u64,
    pub(crate) total_entries: u64,
    pub(crate) total_values: u64,
}

/// Refuse a setup header that declares a codebook larger than [`MAX_CODEBOOK_ENTRIES`],
/// [`MAX_CODEBOOK_DIMENSIONS`] or [`MAX_CODEBOOK_VALUES`], more than [`MAX_SETUP_ENTRIES`] or
/// [`MAX_SETUP_VALUES`] in all, a multiplicand table the packet cannot hold, or a codeword
/// longer than 32 bits. The codebooks are read field by field
/// as lewton reads them, and each size is checked before the point where lewton reserves
/// memory for it. Where lewton itself would stop with an error before reserving anything (a bad
/// sync pattern, the end of the packet, a lookup type above 2), this returns `Ok` and lewton
/// gives its own error.
pub(crate) fn check_setup(packet: &[u8]) -> Result<(), HeaderReadError> {
    setup_sizes(packet).map(|_| ())
}

/// The sizes [`check_setup`] checks; `Err` for a header it refuses.
pub(crate) fn setup_sizes(packet: &[u8]) -> Result<SetupSizes, HeaderReadError> {
    let mut sizes = SetupSizes::default();
    if !is_header(packet, 5) {
        return Ok(sizes);
    }
    let mut r = Bits { data: &packet[7..], pos: 0 };
    let bad = Err(HeaderReadError::HeaderBadFormat);
    // `None` from the reader: lewton stops at the same bit with an error of its own.
    macro_rules! read {
        ($n:expr) => {
            match r.read($n) {
                Some(v) => v,
                None => return Ok(sizes),
            }
        };
    }
    let count = read!(8) + 1;
    for _ in 0..count {
        if read!(24) != 0x56_4342 {
            return Ok(sizes);
        }
        let dimensions = read!(16) as u16;
        let entries = read!(24);
        let ordered = read!(1) == 1;
        // lewton reserves `entries` codeword lengths here.
        sizes.codebooks += 1;
        sizes.max_entries = sizes.max_entries.max(entries);
        sizes.total_entries += u64::from(entries);
        sizes.max_dimensions = sizes.max_dimensions.max(u32::from(dimensions));
        if entries > MAX_CODEBOOK_ENTRIES
            || u32::from(dimensions) > MAX_CODEBOOK_DIMENSIONS
            || sizes.total_entries > MAX_SETUP_ENTRIES
        {
            return bad;
        }
        if ordered {
            let mut current = 0u32;
            let mut length = read!(5) + 1;
            while current < entries {
                if length > MAX_CODEWORD_BITS {
                    return bad;
                }
                let number = read!(ilog(u64::from(entries - current)));
                if number > entries - current {
                    return bad;
                }
                current += number;
                length += 1;
            }
        } else {
            let sparse = read!(1) == 1;
            for _ in 0..entries {
                if !sparse || read!(1) == 1 {
                    read!(5);
                }
            }
        }
        let lookup = read!(4);
        if lookup > 2 {
            return Ok(sizes);
        }
        if lookup == 0 {
            continue;
        }
        read!(32);
        read!(32);
        let value_bits = read!(4) + 1;
        read!(1);
        let multiplicands =
            if lookup == 1 { lookup1_values(entries, dimensions) } else { u64::from(entries) * u64::from(dimensions) };
        // lewton reserves `multiplicands` values here, then reads them.
        if multiplicands.saturating_mul(u64::from(value_bits)) > r.left() {
            return Err(HeaderReadError::EndOfPacket);
        }
        r.pos += multiplicands * u64::from(value_bits);
        // ... and then expands the table to `entries x dimensions` floats.
        let values = u64::from(entries) * u64::from(dimensions);
        sizes.max_values = sizes.max_values.max(values);
        sizes.total_values += values;
        if values > MAX_CODEBOOK_VALUES || sizes.total_values > MAX_SETUP_VALUES {
            return bad;
        }
    }
    Ok(sizes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `.ogg` file under `dir` (not under `target` or hidden folders).
    fn ogg_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(list) = std::fs::read_dir(dir) else { return };
        for e in list.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if name != "target" && !name.starts_with('.') {
                    ogg_files(&p, out);
                }
            } else if name.to_ascii_lowercase().ends_with(".ogg") {
                out.push(p);
            }
        }
    }

    #[test]
    fn no_ogg_file_of_the_repository_is_refused() {
        // The assets, the games and the test fixtures; each file's headers pass both checks and
        // stay well inside the caps.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        for dir in ["assets", "games", "templates", "crates"] {
            ogg_files(&root.join(dir), &mut files);
        }
        assert!(files.len() >= 4, "{files:?}");
        for f in &files {
            let bytes = std::fs::read(f).unwrap();
            let mut rdr = ogg::PacketReader::new(std::io::Cursor::new(&bytes[..]));
            let comment = rdr.read_packet().ok().flatten().and_then(|_| rdr.read_packet().ok().flatten()).unwrap();
            let setup = rdr.read_packet().ok().flatten().unwrap();
            assert_eq!(check_comment(&comment.data), Ok(()), "{}", f.display());
            let sizes = setup_sizes(&setup.data).unwrap_or_else(|e| panic!("{}: {e:?}", f.display()));
            println!("{}: {sizes:?}", f.display());
            assert!(sizes.codebooks > 0, "{}", f.display());
            assert!(u64::from(sizes.max_entries) * 30 <= u64::from(MAX_CODEBOOK_ENTRIES), "{}", f.display());
            assert!(sizes.max_values * 30 <= MAX_CODEBOOK_VALUES, "{}", f.display());
            assert!(sizes.total_values * 30 <= MAX_SETUP_VALUES, "{}", f.display());
        }
    }

    #[test]
    fn lookup1_values_matches_the_spec() {
        assert_eq!(lookup1_values(1024, 10), 2);
        assert_eq!(lookup1_values(1023, 10), 1);
        assert_eq!(lookup1_values(3125, 5), 5);
        assert_eq!(lookup1_values(3124, 5), 4);
        assert_eq!(lookup1_values(1, 1), 1);
        assert_eq!(lookup1_values(289, 2), 17);
        assert_eq!(lookup1_values(0, 15), 0);
        assert_eq!(lookup1_values(400, 0), u64::from(u32::MAX));
        assert_eq!(lookup1_values(1 << 24, 1), 1 << 24);
    }

    #[test]
    fn the_bit_reader_reads_least_significant_bit_first() {
        let mut r = Bits { data: &[0b1010_0110, 0xFF], pos: 0 };
        assert_eq!(r.read(3), Some(0b110));
        assert_eq!(r.read(5), Some(0b10100));
        assert_eq!(r.read(8), Some(0xFF));
        assert_eq!(r.read(1), None);
        assert_eq!(r.read(0), Some(0));
    }
}
