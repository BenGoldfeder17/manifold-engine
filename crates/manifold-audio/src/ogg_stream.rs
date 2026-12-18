//! The Vorbis packet loop behind [`crate::decode_ogg`]: decodes packet by packet, skips damaged
//! audio packets instead of failing the file, keeps what was decoded when the Ogg framing breaks
//! late in the file, and ends every stream exactly at its final granule position. It can also
//! record the stream's packets ([`PacketPlan`]) for a clip kept compressed ([`crate::VorbisClip`]).

use crate::{AudioClip, ogg_headers};
use lewton::VorbisError;
use lewton::audio::{PreviousWindowRight, get_decoded_sample_count, read_audio_packet_generic};
use lewton::header::{
    HeaderReadError, IdentHeader, SetupHeader, read_header_comment, read_header_ident, read_header_setup,
};
use lewton::samples::InterleavedSamples;
use ogg::{OggReadError, Packet, PacketReader};
use std::io::Cursor;

/// More skipped packets than this, when they are also more than a quarter of the audio packets,
/// make the file an error: a stream that is mostly damaged must not load as a near-empty clip.
const MAX_SKIPPED_PACKETS: u32 = 8;

/// The result of [`crate::decode_ogg_report`]: the clip and what the decoder had to do to get it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct OggDecode {
    pub clip: AudioClip,
    /// Damaged Vorbis audio packets that were skipped (each shortens the clip by about one
    /// block, a few milliseconds, and may click).
    pub skipped_packets: u32,
    /// Empty (zero-byte) audio packets that were passed over. They hold no audio (some muxers
    /// end a stream with one), so the clip loses nothing: they are not damage, do not count
    /// towards the limit on skipped packets and give no warning.
    pub empty_packets: u32,
    /// Set when decoding stopped before the end of the file (a broken Ogg page or a bad header
    /// of a later chain link): what went wrong and after how many seconds. The clip holds the
    /// audio up to that point.
    pub stopped_early: Option<String>,
    /// Frames the decoder produced that the stream's granule positions exclude, and that were
    /// dropped so the clip is exactly as long as the file says: frames past the final granule
    /// position (the ordinary end trim of every Vorbis file is counted too) and frames before
    /// the stream's start (a first page that holds more frames than its granule position).
    pub trimmed_frames: usize,
}

impl OggDecode {
    /// One line per problem the decode worked around (skipped packets, an early stop); empty for
    /// a clean file.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.skipped_packets > 0 {
            out.push(format!(
                "skipped {} damaged Vorbis packet(s); the clip is slightly shorter than the file says",
                self.skipped_packets
            ));
        }
        if let Some(why) = &self.stopped_early {
            out.push(format!("decoding stopped early: {why}; the clip holds only the audio before that"));
        }
        out
    }
}

/// Why a stream gave no clip.
pub(crate) enum StreamError {
    /// The first link's headers could not be read.
    Header(VorbisError),
    /// The stream broke before any audio was decoded.
    Packet(VorbisError),
    /// Damaged audio packets and no (or too little) audio: `(skipped, audio packets)`.
    Damaged(u32, u32),
}

/// Granule bookkeeping of one link (chain element): where it starts, how many frames it has
/// given, and where its last finished page says it ends.
///
/// The decoder does not hand out frames in step with the granule positions: after a long block
/// that is followed by a short one it is ahead by a quarter of the difference of the two block
/// sizes, until the next packet. A page that ends there holds more frames than its granule
/// position says, all of them real, so the position at a page end is the frames given minus
/// that lead ([`LinkEnd::ahead`]); only the link's total is compared with its final granule.
struct LinkEnd {
    /// Frames kept for the link so far.
    frames: u64,
    /// Frames given since the last finished page.
    since: u64,
    /// Finished pages.
    pages: u32,
    /// Granule position of the link's first kept frame. Negative after the first page when that
    /// page holds more frames than its granule position: if more pages follow, those frames are
    /// the stream's lead-in and are dropped from its start (as libvorbis does); if the first
    /// page is also the last, the end is cut instead.
    start: i64,
    /// Granule position at the end of the last finished page.
    end: Option<u64>,
    /// Frames the decoder is ahead of the granule position after the last packet.
    ahead: u64,
    /// The last readable packet was a long block.
    prev_long: bool,
    /// Audio packets on the page being read, and whether one of them was skipped.
    page_packets: u32,
    page_damaged: bool,
    /// Short and long block sizes of the link's stream, in frames.
    blocks: (u64, u64),
}

impl LinkEnd {
    fn new(ident: &IdentHeader) -> Self {
        Self::with_blocks(1u64 << ident.blocksize_0.min(16), 1u64 << ident.blocksize_1.min(16))
    }

    fn with_blocks(short: u64, long: u64) -> Self {
        Self {
            frames: 0,
            since: 0,
            pages: 0,
            start: 0,
            end: None,
            ahead: 0,
            prev_long: false,
            page_packets: 0,
            page_damaged: false,
            blocks: (short, long.max(short)),
        }
    }

    /// Account for one audio packet that gave `n` frames. `nominal` is the frame count the
    /// packet's block gives in mid-stream (`lewton::audio::get_decoded_sample_count`), `None`
    /// for a packet that was skipped; `page_end` is the granule position of the packet's page
    /// when it is the last packet on it. Returns the frames to drop from the start of the link
    /// (not 0 at most once, at the end of the link's second page).
    fn packet(&mut self, n: u64, nominal: Option<u64>, page_end: Option<u64>) -> usize {
        let (short, long) = self.blocks;
        self.since += n;
        self.frames += n;
        self.page_packets += 1;
        match nominal {
            // A short block (or a stream with one block size) is never ahead.
            Some(e) if e <= short / 2 || short == long => (self.ahead, self.prev_long) = (0, false),
            // A long block starts at 0 after a long block and later after a short one; it is
            // ahead by what it gives past its centre.
            Some(e) => {
                let left = if self.prev_long { 0 } else { (long - short) / 4 };
                (self.ahead, self.prev_long) = ((left + e).saturating_sub(long / 2), true);
            }
            None => (self.ahead, self.page_damaged) = (0, true),
        }
        self.page_end(page_end)
    }

    /// Account for an empty (zero-byte) packet: it changes nothing in the decoder, so only the
    /// end of its page counts. A page that holds no other audio packet only moves the link's end
    /// (it is not a page of audio for the lead-in rule).
    fn empty_packet(&mut self, page_end: Option<u64>) -> usize {
        match page_end {
            Some(granule) if self.page_packets == 0 => {
                self.end = Some(granule);
                0
            }
            _ => self.page_end(page_end),
        }
    }

    /// The end of a page with audio packets on it, at granule position `page_end` (see
    /// [`LinkEnd::packet`]).
    fn page_end(&mut self, page_end: Option<u64>) -> usize {
        let Some(granule) = page_end else {
            return 0;
        };
        let mut head = 0;
        if self.pages == 0 {
            // Trust the first page's count only when it is whole (the first packet of a stream
            // gives no frames, so a page with one packet says nothing), and only when the
            // granule position is one: a value of 2^63 or more is negative in the Ogg format
            // (-1 is filtered out before), i.e. damage.
            let given = i64::try_from(self.frames.saturating_sub(self.ahead)).ok();
            let start = i64::try_from(granule).ok().zip(given).and_then(|(g, n)| g.checked_sub(n));
            if let Some(start) = start.filter(|_| self.page_packets >= 2 && !self.page_damaged) {
                self.start = start;
            }
        } else if self.start < 0 {
            let lead_in = self.start.unsigned_abs();
            if lead_in <= self.blocks.1 && lead_in <= self.frames {
                head = lead_in;
                self.frames -= head;
            }
            self.start = 0;
        }
        self.end = Some(granule);
        self.since = 0;
        self.pages += 1;
        (self.page_packets, self.page_damaged) = (0, false);
        head as usize
    }

    /// Frames to drop from the end now that the link is over, so that it ends at its final
    /// granule position. 0 when the link stopped in the middle of a page, when it is shorter
    /// than its granule positions say (skipped packets: a link is never padded), and when the
    /// excess is more than one long block (that is not an end trim but a damaged stream).
    fn finish(&self) -> usize {
        let Some(end) = self.end.filter(|_| self.since == 0) else {
            return 0;
        };
        let keep = end.saturating_sub(self.start.max(0) as u64);
        let excess = self.frames.saturating_sub(keep);
        if excess <= self.blocks.1 { excess as usize } else { 0 }
    }
}

/// Headers of a chain link whose identification packet is `first` (also the first link's: this
/// reads what `lewton::inside_ogg::read_headers` reads). The comment and setup headers are
/// checked first ([`crate::ogg_headers`]): lewton would reserve memory from sizes they declare
/// before it reads them, and a failed allocation aborts the process. Each lewton and ogg call
/// runs under [`contain`]; a panic in a header read is a bad header.
fn read_link_headers(
    rdr: &mut PacketReader<Cursor<&[u8]>>,
    first: &Packet,
) -> Result<(IdentHeader, SetupHeader), VorbisError> {
    let serial = first.stream_serial();
    fn header<T>(r: Option<Result<T, HeaderReadError>>) -> Result<T, HeaderReadError> {
        r.unwrap_or(Err(HeaderReadError::HeaderBadFormat))
    }
    let ident = header(contain(|| read_header_ident(&first.data)))?;
    let mut next = || -> Result<Packet, VorbisError> {
        loop {
            let pck = contain(|| rdr.read_packet_expected()).unwrap_or(Err(OggReadError::InvalidData))?;
            if pck.stream_serial() == serial {
                return Ok(pck);
            }
        }
    };
    let comment = next()?;
    ogg_headers::check_comment(&comment.data)?;
    header(contain(|| read_header_comment(&comment.data)))?;
    let setup = next()?;
    ogg_headers::check_setup(&setup.data)?;
    let blocks = (ident.blocksize_0, ident.blocksize_1);
    let setup = header(contain(|| read_header_setup(&setup.data, ident.audio_channels, blocks)))?;
    Ok((ident, setup))
}

/// Run `f`, which hands file data to lewton or ogg, and give `None` if it panicked. lewton has
/// panics on hostile data that its checks miss (an index past a table, a division by a
/// declared size of 0, an overflow in a debug build); a caught one is treated as damage by the
/// caller. This relies on unwinding: a program built with `panic = "abort"` still aborts, and
/// the process's panic hook (by default, one line on stderr) runs for each caught panic.
pub(crate) fn contain<T>(f: impl FnOnce() -> T) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok()
}

/// Headers of one link (chain element) of a [`PacketPlan`] and the index of its first packet.
pub(crate) struct PlanLink {
    pub(crate) ident: IdentHeader,
    pub(crate) setup: SetupHeader,
    pub(crate) first: usize,
}

/// One audio packet of a [`PacketPlan`] (8 bytes: short Vorbis packets are under 100 bytes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanPacket {
    /// End of the packet's bytes in [`PacketPlan::bytes`] (it starts where the one before ends).
    pub(crate) end: u32,
    /// Position of its first decoded frame, counting every frame decoded before any cut.
    pub(crate) raw_start: u32,
}

/// What a [`crate::VorbisClip`] keeps of a stream to decode any part of it again, sample for
/// sample as [`decode_stream`] decodes it: the readable audio packets (damaged and empty ones
/// are left out, which changes no sample: they leave the decoder as it is), each link's headers
/// and the frames cut from the decoded frames (lead-ins and the ends past the final granule
/// positions). A packet decoded after the one before it gives exactly the frames it gave in the
/// whole-stream decode: the overlap state a packet leaves depends on that packet alone.
#[derive(Default)]
pub(crate) struct PacketPlan {
    pub(crate) links: Vec<PlanLink>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) packets: Vec<PlanPacket>,
    /// The packets decoded with an empty overlap state, in order: the first packet of each link,
    /// and the first after a damaged packet that emptied it. Such a packet gives no frames and
    /// needs no packet before it.
    pub(crate) fresh: Vec<u32>,
    /// Cut frames as `(first raw position, count)`, in order and not overlapping.
    pub(crate) removed: Vec<(u64, u64)>,
    /// Frames of the clip.
    pub(crate) frames: usize,
    pub(crate) sample_rate: u32,
    pub(crate) mono: bool,
    /// More than 4 GiB of packets or 2^32 decoded frames: the plan cannot hold the stream.
    pub(crate) overflow: bool,
}

impl PacketPlan {
    /// Packet `q` is decoded with an empty overlap state.
    pub(crate) fn is_fresh(&self, q: usize) -> bool {
        self.fresh.binary_search(&(q as u32)).is_ok()
    }
}

/// Where [`run_stream`] puts the decoded frames: the samples (when kept) and the packet plan
/// (when recorded), with the counts both need.
struct Sink {
    mono: bool,
    pcm: bool,
    left: Vec<f32>,
    right: Vec<f32>,
    /// Frames in the clip so far.
    kept: usize,
    /// Frames decoded so far, before any cut (the plan's frame positions).
    raw: u64,
    plan: Option<PacketPlan>,
}

impl Sink {
    /// Append one packet's interleaved samples; returns its frame count.
    fn push(&mut self, samples: &[i16], channels: usize) -> usize {
        if self.pcm {
            for frame in samples.chunks_exact(channels) {
                self.left.push(frame[0] as f32 / 32768.0);
                if !self.mono {
                    self.right.push(frame[channels.min(2) - 1] as f32 / 32768.0);
                }
            }
        }
        let n = samples.len() / channels;
        self.kept += n;
        self.raw += n as u64;
        n
    }

    /// Record a packet that decoded, whose first frame is at raw position `raw_start`.
    fn plan_packet(&mut self, data: &[u8], raw_start: u64, fresh: bool) {
        let Some(p) = self.plan.as_mut().filter(|p| !p.overflow) else {
            return;
        };
        let end = p.bytes.len() + data.len();
        let (Ok(end), Ok(raw_start), Ok(index)) =
            (u32::try_from(end), u32::try_from(raw_start), u32::try_from(p.packets.len()))
        else {
            p.overflow = true;
            return;
        };
        if fresh {
            p.fresh.push(index);
        }
        p.bytes.extend_from_slice(data);
        p.packets.push(PlanPacket { end, raw_start });
    }

    /// Packets recorded so far.
    fn planned_packets(&self) -> usize {
        self.plan.as_ref().map_or(0, |p| p.packets.len())
    }

    /// Record the headers of a link that ended, whose first packet is `first`.
    fn end_link(&mut self, ident: IdentHeader, setup: SetupHeader, first: usize) {
        if let Some(p) = &mut self.plan {
            p.links.push(PlanLink { ident, setup, first });
        }
    }

    /// Drop the last `n` frames of the clip (the end of a link, past its final granule
    /// position). Returns `n`.
    fn cut_tail(&mut self, n: usize) -> usize {
        let cut = n.min(self.kept);
        if self.pcm {
            self.left.truncate(self.left.len() - cut);
            if !self.mono {
                self.right.truncate(self.left.len());
            }
        }
        if let Some(p) = &mut self.plan
            && cut > 0
        {
            p.removed.push((self.raw - cut as u64, cut as u64));
        }
        self.kept -= cut;
        n
    }

    /// Drop `head` frames from the start of the current link, whose `link_frames` frames (none
    /// cut yet) are the last of the clip and start at raw position `link_raw`.
    fn cut_head(&mut self, link_frames: usize, head: usize, link_raw: u64) {
        let at = self.kept - link_frames.min(self.kept);
        if self.pcm {
            self.left.drain(at..at + head);
            if !self.mono {
                self.right.drain(at..at + head);
            }
        }
        if let Some(p) = &mut self.plan {
            p.removed.push((link_raw, head as u64));
        }
        self.kept -= head;
    }
}

/// Decode every link of the Ogg Vorbis bytes `input` into one clip.
pub(crate) fn decode_stream(input: &[u8]) -> Result<OggDecode, StreamError> {
    run_stream(input, true, false).map(|(d, _)| d)
}

/// [`decode_stream`] that also records the stream's [`PacketPlan`] (`None` for a stream too
/// long for one). With `pcm` false no sample is kept: the returned clip is empty and the plan
/// says how long the clip is.
pub(crate) fn plan_stream(input: &[u8], pcm: bool) -> Result<(OggDecode, Option<PacketPlan>), StreamError> {
    let (d, plan) = run_stream(input, pcm, true)?;
    Ok((d, plan.filter(|p| !p.overflow)))
}

/// The packet loop of [`decode_stream`] and [`plan_stream`].
fn run_stream(input: &[u8], pcm: bool, plan: bool) -> Result<(OggDecode, Option<PacketPlan>), StreamError> {
    let mut rdr = PacketReader::new(Cursor::new(input));
    let (mut ident, mut setup, mut serial) = contain(|| rdr.read_packet_expected())
        .unwrap_or(Err(OggReadError::InvalidData))
        .map_err(VorbisError::from)
        .and_then(|first| {
            let (ident, setup) = read_link_headers(&mut rdr, &first)?;
            // As `lewton::inside_ogg::read_headers` does.
            rdr.delete_unread_packets();
            Ok((ident, setup, first.stream_serial()))
        })
        .map_err(StreamError::Header)?;
    let sample_rate = ident.audio_sample_rate;
    let mono = ident.audio_channels <= 1;
    let mut pwr = PreviousWindowRight::new();
    let mut link = LinkEnd::new(&ident);
    let mut out =
        Sink { mono, pcm, left: Vec::new(), right: Vec::new(), kept: 0, raw: 0, plan: plan.then(PacketPlan::default) };
    // The current link's first planned packet and first decoded frame.
    let (mut link_first, mut link_raw) = (0usize, 0u64);
    // The next planned packet is decoded with an empty overlap state.
    let mut fresh = true;
    let (mut packets, mut skipped, mut empty, mut trimmed) = (0u32, 0u32, 0u32, 0usize);
    let mut stopped: Option<VorbisError> = None;
    loop {
        let pck = match contain(|| rdr.read_packet()).unwrap_or(Err(OggReadError::InvalidData)) {
            Ok(Some(pck)) => pck,
            Ok(None) => break,
            Err(e) => {
                stopped = Some(e.into());
                break;
            }
        };
        if pck.stream_serial() != serial {
            if !pck.first_in_stream() {
                continue; // a packet of another stream of the same link
            }
            // A chained file: the next link begins.
            trimmed += out.cut_tail(link.finish());
            match read_link_headers(&mut rdr, &pck) {
                Ok((i, s)) => {
                    let (done_ident, done_setup) = (std::mem::replace(&mut ident, i), std::mem::replace(&mut setup, s));
                    out.end_link(done_ident, done_setup, link_first);
                    (link_first, link_raw, fresh) = (out.planned_packets(), out.raw, true);
                    serial = pck.stream_serial();
                    pwr = PreviousWindowRight::new();
                    link = LinkEnd::new(&ident);
                }
                Err(e) => {
                    stopped = Some(e);
                    break;
                }
            }
            continue;
        }
        // A granule position of -1 marks a page on which no packet ends.
        let page_end = (pck.last_in_page() && pck.absgp_page() != u64::MAX).then(|| pck.absgp_page());
        let before = link.frames as usize;
        let (n, head) = if pck.data.is_empty() {
            // An empty packet holds no audio and leaves the decoder as it is (libvorbis passes it
            // over too): it is not damage and costs no audio.
            empty += 1;
            (None, link.empty_packet(page_end))
        } else {
            packets += 1;
            let had_overlap = !pwr.is_empty();
            let raw_start = out.raw;
            // Asked only of a packet that decoded: lewton's `get_decoded_sample_count` indexes
            // the mode table with the packet's mode number unchecked, so a damaged packet whose
            // mode number is past the last mode would panic there (the decode itself refuses it
            // with an error). Both run under `contain`: lewton has other panics on hostile data.
            let decoded = contain(|| {
                read_audio_packet_generic::<InterleavedSamples<i16>>(&ident, &setup, &pck.data, &mut pwr)
                    .map(|dec| (dec, get_decoded_sample_count(&ident, &setup, &pck.data).ok().map(|e| e as u64)))
            });
            let (n, nominal) = match decoded {
                Some(Ok((dec, nominal))) => {
                    out.plan_packet(&pck.data, raw_start, fresh);
                    fresh = false;
                    (Some(out.push(&dec.samples, dec.channel_count.max(1))), nominal)
                }
                // A packet the decoder cannot read (cut short, a header where audio belongs) is
                // skipped, as libvorbis does; the next packet overlaps with the one before.
                Some(Err(_)) => {
                    skipped += 1;
                    // One that failed after taking the overlap state leaves it empty: the next
                    // packet starts afresh.
                    fresh |= had_overlap && pwr.is_empty();
                    (None, None)
                }
                // One that made lewton panic is skipped the same way; the overlap state may be
                // half written, so the next packet starts afresh.
                None => {
                    skipped += 1;
                    pwr = PreviousWindowRight::new();
                    fresh = true;
                    (None, None)
                }
            };
            (n, link.packet(n.unwrap_or(0) as u64, nominal, page_end))
        };
        if head > 0 {
            // The link's frames are the last `before + n` of the clip; its lead-in is at their start.
            out.cut_head(before + n.unwrap_or(0), head, link_raw);
            trimmed += head;
        }
    }
    if stopped.is_none() {
        trimmed += out.cut_tail(link.finish());
    }
    out.end_link(ident, setup, link_first);
    let kept = out.kept;
    // `packets` counts the packets that hold audio: empty ones change neither side.
    if skipped > 0 && (kept == 0 || (skipped > MAX_SKIPPED_PACKETS && skipped * 4 > packets)) {
        return Err(StreamError::Damaged(skipped, packets));
    }
    let stopped_early = match stopped {
        Some(e) if kept == 0 => return Err(StreamError::Packet(e)),
        Some(e) => Some(format!("{e:?} after {:.2} s", kept as f64 / sample_rate.max(1) as f64)),
        None => None,
    };
    let Sink { left, right, plan, .. } = out;
    let plan = plan.map(|p| PacketPlan { frames: kept, sample_rate, mono, ..p });
    let decode = OggDecode {
        clip: AudioClip { samples_left: left, samples_right: right, sample_rate },
        skipped_packets: skipped,
        empty_packets: empty,
        stopped_early,
        trimmed_frames: trimmed,
    };
    Ok((decode, plan))
}

#[cfg(test)]
mod tests {
    use super::LinkEnd;

    /// Short blocks of 256 and long blocks of 2048 frames.
    fn link() -> LinkEnd {
        LinkEnd::with_blocks(256, 2048)
    }

    #[test]
    fn a_single_page_link_is_cut_at_its_end() {
        // 512 frames decoded, granule 400.
        let mut l = link();
        assert_eq!(l.packet(0, Some(128), None), 0);
        assert_eq!(l.packet(128, Some(128), None), 0);
        assert_eq!(l.packet(384, Some(128), Some(400)), 0);
        assert_eq!(l.finish(), 112);
    }

    #[test]
    fn the_last_page_is_cut_without_an_end_of_stream_flag_and_whatever_the_page_before_held() {
        let mut l = link();
        l.packet(0, Some(128), None);
        assert_eq!(l.packet(128, Some(128), Some(128)), 0);
        // A long block before a short one gives 448 frames early: the page ends 448 "over".
        l.packet(576, Some(576), None);
        assert_eq!(l.packet(1472, Some(1472), Some(128 + 576 + 1024)), 0);
        assert_eq!(l.finish(), 448, "if the stream ended here, those frames would be past its end");
        // The short block that follows catches up; the last page decodes 8 frames too many.
        l.packet(128, Some(128), None);
        assert_eq!(l.packet(128, Some(128), Some(128 + 576 + 1024 + 576 + 120)), 0);
        assert_eq!(l.finish(), 8);
        // A further page whose granule covers every frame given: nothing to drop.
        assert_eq!(l.packet(128, Some(128), Some(128 + 576 + 1024 + 576 + 128 + 128)), 0);
        assert_eq!(l.finish(), 0);
    }

    #[test]
    fn a_first_page_ending_on_an_early_long_block_is_not_a_lead_in() {
        let mut l = link();
        l.packet(0, Some(128), None);
        l.packet(576, Some(576), None);
        assert_eq!(l.packet(1472, Some(1472), Some(64 + 512 + 1024)), 0);
        assert_eq!(l.start, 0);
        l.packet(128, Some(128), None);
        assert_eq!(l.packet(128, Some(128), Some(64 + 512 + 1024 + 576 + 128)), 0, "nothing is cut from the start");
        assert_eq!(l.finish(), 0);
    }

    #[test]
    fn a_real_lead_in_is_cut_from_the_start_once_a_second_page_follows() {
        let mut l = link();
        l.packet(0, Some(128), None);
        assert_eq!(l.packet(128, Some(128), Some(120)), 0);
        assert_eq!(l.start, -8);
        assert_eq!(l.packet(128, Some(128), Some(248)), 8);
        assert_eq!((l.frames, l.start), (248, 0));
        assert_eq!(l.finish(), 0);
    }

    #[test]
    fn an_empty_packet_is_not_damage_and_a_page_of_only_empty_packets_is_no_page_of_audio() {
        // An empty packet between audio packets leaves the first page's count trusted.
        let mut l = link();
        l.packet(0, Some(128), None);
        assert_eq!(l.empty_packet(None), 0);
        l.packet(128, Some(128), Some(120));
        assert_eq!(l.start, -8);
        // A single page of audio followed by an end-of-stream page that holds only an empty
        // packet: the stream still ends on its one page of audio, so the end is cut, not the start.
        let mut l = link();
        l.packet(0, Some(128), None);
        l.packet(128, Some(128), None);
        assert_eq!(l.packet(384, Some(128), Some(400)), 0);
        assert_eq!(l.empty_packet(Some(400)), 0, "nothing is cut from the start");
        assert_eq!(l.finish(), 112);
        // An empty packet that ends a page of audio ends that page as usual.
        let mut l = link();
        l.packet(0, Some(128), None);
        l.packet(128, Some(128), None);
        assert_eq!(l.empty_packet(Some(128)), 0);
        assert_eq!((l.pages, l.end), (1, Some(128)));
    }

    #[test]
    fn nothing_is_cut_from_a_short_damaged_or_unfinished_link() {
        // A stream that starts at granule 5000 is not padded or cut.
        let mut late = link();
        late.packet(0, Some(128), None);
        late.packet(128, Some(128), Some(5128));
        assert_eq!(late.start, 5000);
        assert_eq!(late.packet(128, Some(128), Some(5256)), 0);
        assert_eq!(late.finish(), 0);
        // A skipped packet on the first page: its count is not trusted, and the link is shorter
        // than its granule, so nothing is cut.
        let mut damaged = link();
        damaged.packet(0, Some(128), None);
        damaged.packet(0, None, None);
        damaged.packet(128, Some(128), Some(256));
        assert_eq!(damaged.start, 0);
        assert_eq!(damaged.finish(), 0);
        // More than a long block over: left alone.
        let mut wild = link();
        wild.packet(0, Some(128), None);
        wild.packet(128, Some(128), Some(128));
        for _ in 0..40 {
            wild.packet(128, Some(128), None);
        }
        wild.packet(128, Some(128), Some(300));
        assert_eq!(wild.finish(), 0);
        // Stopped in the middle of a page.
        let mut cut = link();
        cut.packet(0, Some(128), None);
        cut.packet(384, Some(128), Some(400));
        cut.packet(128, Some(128), None);
        assert_eq!(cut.finish(), 0);
    }
}
