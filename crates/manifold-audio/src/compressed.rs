//! Ogg Vorbis clips kept compressed in memory and decoded while they play ([`VorbisClip`]): a
//! long music or ambience bed then costs about its file size instead of 4 bytes per sample and
//! channel. The Audio Center keeps every Ogg Vorbis file of at least [`COMPRESSED_MIN_SECS`]
//! this way, and a game registers one with `AudioCenter::register_compressed_sound` /
//! `GameSession::register_compressed_sound`.
//!
//! A clip keeps the stream's readable audio packets and decodes them a block of
//! [`BLOCK_FRAMES`] frames at a time, when the mixer reaches that block, into a small cache of
//! recently used blocks. Any block decodes to exactly the samples the whole-file decode
//! ([`crate::decode_ogg`]) gives at those frames: a Vorbis packet decoded right after the one
//! before it gives the same frames whatever came earlier, so a block starts one packet early.
//! The mix is therefore the same, sample for sample, as with the decoded clip.

use crate::AudioClip;
use crate::ogg_stream::{PacketPlan, PlanPacket};
use lewton::audio::{PreviousWindowRight, read_audio_packet_generic};
use lewton::samples::InterleavedSamples;
use std::borrow::Cow;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Ogg Vorbis files at least this long (seconds) are kept compressed when the Audio Center loads
/// them (`AudioCenter::load_from_dir`, `load_clip_file`); shorter ones are decoded once.
pub const COMPRESSED_MIN_SECS: f32 = 10.0;

/// Frames a compressed clip decodes at a time while it plays.
pub(crate) const BLOCK_FRAMES: usize = 4096;
/// Readers the mixer can have on one clip at once: every one-shot voice, every emitter, every
/// stem of every music deck track and every ambience deck track (91).
const MAX_READERS: usize = crate::MAX_VOICES
    + crate::emitters::MAX_EMITTERS
    + crate::director::MAX_DECK_TRACKS * crate::director::MAX_STEMS
    + crate::MAX_DECK_TRACKS;
/// Decoded blocks a clip keeps at least, and at most (when that many are in use at once, for
/// example by many voices of one clip at different positions). The most is two per reader (a
/// read near a block's edge takes frames of the next block too), so as many readers as the mixer
/// can have on one clip do not take turns decoding (a block in use would be dropped to make room
/// for another, and decoded again on the next read).
const MIN_BLOCKS: usize = 4;
const MAX_BLOCKS: usize = 2 * MAX_READERS;
/// A block read within this many sample reads of the clip (one per voice, deck track or
/// emitter per output frame, however many frames the resampler takes) is still in use: the
/// cache grows rather than drop it.
const BUSY_READS: u64 = 512;

/// An Ogg Vorbis sound kept compressed in memory: the stream's audio packets, decoded a block at
/// a time while it plays (see the module documentation). It plays exactly like the clip
/// [`crate::decode_ogg`] gives for the same bytes (same length, granule trim, mono or stereo,
/// skipped damaged packets), but holds about the file's size in memory instead of
/// `4 * channels` bytes per frame: a 3-minute stereo bed at 44.1 kHz and 128 kbit/s takes about
/// 3 MB instead of 64 MB, plus the decoder's tables for each link (130 to 370 KB on the test
/// files).
///
/// Decoding happens in the audio callback, with the Audio Center locked: a read that reaches a
/// block the cache does not hold decodes the whole block (4096 frames, about every 93 ms at
/// 44.1 kHz per position being played, and the packet before it) before the callback goes on,
/// and lewton allocates while it decodes (about 600 allocations per block on the test files).
/// So unlike a decoded clip, a compressed one allocates on the audio thread, and the buffer in
/// which a block is decoded takes longer: measured in a `dev` build with 256-frame buffers
/// (5.8 ms at 44.1 kHz), a block of a 44.1 kHz mono bed adds 0.15 to 0.25 ms. Compressed clips
/// that started together (music stems do) reach their next block in the same callback: 8 of
/// them made that buffer take 2.3 to 2.5 ms, 16 of them 3.4 to 4.2 ms, against under 0.25 ms
/// for the same mix decoded.
///
/// Should lewton panic while it decodes a packet during play (it panics on some hostile
/// headers; every packet of the clip decoded once without one when the clip was made, so this
/// is not expected), the panic is caught, the clip is marked failed and plays silence from then
/// on, and it is not decoded again; nothing is left locked. Catching relies on unwinding: a
/// program built with `panic = "abort"` aborts instead.
///
/// Cloning is cheap: clones share the packets and the cache of decoded blocks.
#[derive(Clone)]
pub struct VorbisClip {
    data: Arc<VorbisData>,
}

struct VorbisData {
    plan: PacketPlan,
    warnings: Vec<String>,
    cache: Mutex<BlockCache>,
    /// lewton panicked on one of the packets: the clip is silent and never decoded again.
    failed: AtomicBool,
}

impl VorbisClip {
    /// Keep the Ogg Vorbis file `bytes` compressed. Accepts and refuses exactly what
    /// [`crate::decode_ogg`] does (with the same error text), and like it skips damaged packets;
    /// [`VorbisClip::warnings`] lists what had to be skipped. The file is decoded once here to
    /// check it and to find where each packet's frames go; no sample is kept. A stream with more
    /// than 4 GiB of packets or 2^32 frames (27 hours at 44.1 kHz) is refused.
    pub fn from_ogg(bytes: &[u8]) -> Result<Self, String> {
        let (report, plan) = crate::decode_ogg_with(bytes, crate::OggMode::Plan)?;
        let plan = plan.ok_or(
            "the Ogg Vorbis stream is too long to keep compressed (more than 4 GiB of packets or 2^32 frames)",
        )?;
        Ok(Self::from_plan(plan, report.warnings()))
    }

    pub(crate) fn from_plan(plan: PacketPlan, warnings: Vec<String>) -> Self {
        Self {
            data: Arc::new(VorbisData {
                plan,
                warnings,
                cache: Mutex::new(BlockCache::default()),
                failed: AtomicBool::new(false),
            }),
        }
    }

    /// 1 for a mono stream, else 2 (a stream with more channels plays its first two).
    pub fn channels(&self) -> u16 {
        if self.is_mono() { 1 } else { 2 }
    }

    pub fn is_mono(&self) -> bool {
        self.data.plan.mono
    }

    pub fn sample_rate(&self) -> u32 {
        self.data.plan.sample_rate
    }

    /// Length in frames (the same as the decoded clip's).
    pub fn len_frames(&self) -> usize {
        self.data.plan.frames
    }

    pub fn is_empty(&self) -> bool {
        self.len_frames() == 0
    }

    pub fn duration_secs(&self) -> f32 {
        self.duration_secs_f64() as f32
    }

    pub fn duration_secs_f64(&self) -> f64 {
        self.len_frames() as f64 / self.sample_rate().max(1) as f64
    }

    /// Bytes the clip holds now: its packets, their table, and the blocks decoded so far (4096
    /// frames each; usually 4, more while many voices play the clip at different places, at most
    /// 182, about 6 MB in stereo, and they are kept once decoded). The decoder's tables made from
    /// each link's headers (mostly the codebooks of its setup header) are not counted: 130 to
    /// 370 KB per link of the test files (libvorbis, mono and stereo, 8 to 44.1 kHz), more than
    /// the packets of a short file.
    pub fn memory_bytes(&self) -> usize {
        let p = &self.data.plan;
        let blocks: usize = self
            .data
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .blocks
            .iter()
            .map(|b| (b.left.capacity() + b.right.capacity()) * std::mem::size_of::<f32>())
            .sum();
        p.bytes.len()
            + p.packets.len() * std::mem::size_of::<PlanPacket>()
            + (p.fresh.len() + 4 * p.removed.len()) * 4
            + blocks
    }

    /// What the decoder had to work around when the clip was made (skipped damaged packets, a
    /// stream that stopped early), as [`crate::OggDecode::warnings`] gives it; empty for a clean
    /// file.
    pub fn warnings(&self) -> &[String] {
        &self.data.warnings
    }

    /// The whole clip, decoded: the same samples as [`crate::decode_ogg`] gives for the file.
    pub fn decode(&self) -> AudioClip {
        self.decode_range(0, self.len_frames())
    }

    /// `frames` frames from frame `start` (fewer at the end of the clip), decoded: the same
    /// samples as that part of [`VorbisClip::decode`].
    pub fn decode_range(&self, start: usize, frames: usize) -> AudioClip {
        let (mut left, mut right) = (Vec::new(), Vec::new());
        self.data.decode_into(start, frames, &mut left, &mut right);
        AudioClip { samples_left: left, samples_right: right, sample_rate: self.sample_rate() }
    }

    /// [`AudioClip::sample_stereo_stepped`] for this clip: the same resampling read, through the
    /// block cache, so the same output as the decoded clip gives.
    pub(crate) fn sample_stereo_stepped(&self, time_secs: f64, looping: bool, step: f64) -> [f32; 2] {
        let d = &*self.data;
        let n = d.plan.frames;
        if n == 0 || d.failed() {
            return [0.0, 0.0];
        }
        let mut cache = d.cache.lock().unwrap_or_else(|e| e.into_inner());
        // One sample read, however many frames the resampler takes for it.
        cache.reads += 1;
        crate::resample::read_stepped(n, d.plan.sample_rate, time_secs, looping, step, |i| cache.frame_at(d, i))
    }
}

impl fmt::Debug for VorbisClip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = &self.data.plan;
        f.debug_struct("VorbisClip")
            .field("frames", &p.frames)
            .field("channels", &self.channels())
            .field("sample_rate", &p.sample_rate)
            .field("packets", &p.packets.len())
            .field("packet_bytes", &p.bytes.len())
            .finish()
    }
}

impl VorbisData {
    /// Raw position (counting every decoded frame, before cuts) of clip frame `frame`.
    fn raw_of(&self, frame: usize) -> u64 {
        let mut r = frame as u64;
        for &(start, len) in &self.plan.removed {
            if start > r {
                break;
            }
            r += len;
        }
        r
    }

    /// Clip frames before raw position `raw`.
    fn kept_before(&self, raw: u64) -> u64 {
        raw - self.plan.removed.iter().map(|&(start, len)| len.min(raw.saturating_sub(start))).sum::<u64>()
    }

    /// Bytes of packet `q`.
    fn packet(&self, q: usize) -> &[u8] {
        let p = &self.plan;
        let start = if q == 0 { 0 } else { p.packets[q - 1].end as usize };
        &p.bytes[start..p.packets[q].end as usize]
    }

    /// lewton panicked on a packet of this clip (see [`VorbisClip`]).
    fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Decode packet `q` (with its link's headers) into `pwr`. A panic inside lewton is caught
    /// and marks the clip failed; a failed clip decodes nothing.
    fn read(&self, q: usize, pwr: &mut PreviousWindowRight) -> Option<InterleavedSamples<i16>> {
        if self.failed() {
            return None;
        }
        let links = &self.plan.links;
        let link = &links[links.partition_point(|l| l.first <= q).saturating_sub(1)];
        let decoded = crate::ogg_stream::contain(|| {
            #[cfg(test)]
            if tests::PANIC_IN_DECODE.get() {
                panic!("a simulated panic inside lewton");
            }
            read_audio_packet_generic::<InterleavedSamples<i16>>(&link.ident, &link.setup, self.packet(q), pwr).ok()
        });
        decoded.unwrap_or_else(|| {
            self.failed.store(true, Ordering::Relaxed);
            None
        })
    }

    /// Decode clip frames `start..start + frames` (cut at the end of the clip) into `left` and
    /// `right` (left empty for a mono clip), replacing what they held. A failed clip gives
    /// silence of that length.
    fn decode_into(&self, start: usize, frames: usize, left: &mut Vec<f32>, right: &mut Vec<f32>) {
        left.clear();
        right.clear();
        let p = &self.plan;
        let end = start.saturating_add(frames).min(p.frames);
        if start >= end || p.packets.is_empty() {
            return;
        }
        self.decode_frames(start, end, left, right);
        if self.failed() {
            left.clear();
            right.clear();
            left.resize(end - start, 0.0);
            if !p.mono {
                right.resize(end - start, 0.0);
            }
        }
    }

    /// The decoding of [`VorbisData::decode_into`] (`start < end`, at least one packet).
    fn decode_frames(&self, start: usize, end: usize, left: &mut Vec<f32>, right: &mut Vec<f32>) {
        let p = &self.plan;
        // The packet whose frames hold `start`, and the packet before it for the overlap state.
        let target = self.raw_of(start);
        let first = p.packets.partition_point(|k| k.raw_start as u64 <= target).saturating_sub(1);
        let mut pwr = PreviousWindowRight::new();
        if first > 0 && !p.is_fresh(first) {
            let _ = self.read(first - 1, &mut pwr);
        }
        let mut raw = p.packets[first].raw_start as u64;
        let mut at = self.kept_before(raw) as usize;
        let mut cut = p.removed.partition_point(|&(s, l)| s + l <= raw);
        for q in first..p.packets.len() {
            if q > first && p.is_fresh(q) {
                pwr = PreviousWindowRight::new();
            }
            // Every planned packet decoded when the plan was made; were one to fail now it
            // would give no frames, as a skipped packet does. A panic ends the decoding.
            let Some(dec) = self.read(q, &mut pwr) else {
                if self.failed() {
                    return;
                }
                continue;
            };
            let channels = dec.channel_count.max(1);
            for frame in dec.samples.chunks_exact(channels) {
                while cut < p.removed.len() && raw >= p.removed[cut].0 + p.removed[cut].1 {
                    cut += 1;
                }
                let gone = cut < p.removed.len() && raw >= p.removed[cut].0;
                raw += 1;
                if gone {
                    continue;
                }
                if at >= start {
                    left.push(frame[0] as f32 / 32768.0);
                    if !p.mono {
                        right.push(frame[channels.min(2) - 1] as f32 / 32768.0);
                    }
                }
                at += 1;
                if at >= end {
                    return;
                }
            }
        }
    }
}

/// One decoded block of a compressed clip.
struct Block {
    index: usize,
    left: Vec<f32>,
    right: Vec<f32>,
    /// The cache's read count when it was last read.
    used: u64,
}

/// The decoded blocks of a compressed clip, least recently read first to go.
#[derive(Default)]
struct BlockCache {
    blocks: Vec<Block>,
    reads: u64,
    /// The block read last (checked first).
    last: usize,
}

impl BlockCache {
    /// Frame `i` of the clip (left, right; right = left for mono), as one sample read.
    #[cfg(test)]
    fn frame(&mut self, data: &VorbisData, i: usize) -> [f32; 2] {
        self.reads += 1;
        self.frame_at(data, i)
    }

    /// Frame `i` of the clip (left, right; right = left for mono) for the sample read under way
    /// (`reads` already counts it).
    fn frame_at(&mut self, data: &VorbisData, i: usize) -> [f32; 2] {
        let k = self.slot(data, i / BLOCK_FRAMES);
        let block = &mut self.blocks[k];
        block.used = self.reads;
        let off = i % BLOCK_FRAMES;
        let l = block.left.get(off).copied().unwrap_or(0.0);
        let r = if data.plan.mono { l } else { block.right.get(off).copied().unwrap_or(0.0) };
        [l, r]
    }

    /// The slot holding block `index`, decoding it into a free or the least recently read slot
    /// when no slot holds it. While every slot is in use the cache grows (up to `MAX_BLOCKS`), so
    /// several voices playing one clip at different positions do not take turns decoding.
    fn slot(&mut self, data: &VorbisData, index: usize) -> usize {
        if self.blocks.get(self.last).is_some_and(|b| b.index == index) {
            return self.last;
        }
        let k = match self.blocks.iter().position(|b| b.index == index) {
            Some(k) => k,
            None => {
                let lru = (0..self.blocks.len()).min_by_key(|&k| self.blocks[k].used);
                let k = match lru {
                    Some(k)
                        if self.blocks.len() >= MIN_BLOCKS
                            && (self.blocks.len() >= MAX_BLOCKS || self.reads - self.blocks[k].used >= BUSY_READS) =>
                    {
                        k
                    }
                    _ => {
                        self.blocks.push(Block { index: usize::MAX, left: Vec::new(), right: Vec::new(), used: 0 });
                        self.blocks.len() - 1
                    }
                };
                let block = &mut self.blocks[k];
                block.index = index;
                data.decode_into(index * BLOCK_FRAMES, BLOCK_FRAMES, &mut block.left, &mut block.right);
                k
            }
        };
        self.last = k;
        k
    }
}

/// A clip as the Audio Center holds it: decoded samples, or Ogg Vorbis packets decoded while it
/// plays. The mixer reads both the same way.
#[derive(Debug)]
pub(crate) enum StoredClip {
    Pcm(AudioClip),
    Vorbis {
        clip: VorbisClip,
        /// The whole clip, decoded the first time `AudioCenter::clip` asks for it.
        decoded: OnceLock<AudioClip>,
    },
}

impl From<AudioClip> for StoredClip {
    fn from(clip: AudioClip) -> Self {
        StoredClip::Pcm(clip)
    }
}

impl From<VorbisClip> for StoredClip {
    fn from(clip: VorbisClip) -> Self {
        StoredClip::Vorbis { clip, decoded: OnceLock::new() }
    }
}

impl StoredClip {
    pub(crate) fn len_frames(&self) -> usize {
        match self {
            StoredClip::Pcm(c) => c.len_frames(),
            StoredClip::Vorbis { clip, .. } => clip.len_frames(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len_frames() == 0
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        match self {
            StoredClip::Pcm(c) => c.sample_rate,
            StoredClip::Vorbis { clip, .. } => clip.sample_rate(),
        }
    }

    pub(crate) fn duration_secs(&self) -> f32 {
        self.duration_secs_f64() as f32
    }

    pub(crate) fn duration_secs_f64(&self) -> f64 {
        self.len_frames() as f64 / self.sample_rate().max(1) as f64
    }

    pub(crate) fn is_mono(&self) -> bool {
        match self {
            StoredClip::Pcm(c) => c.is_mono(),
            StoredClip::Vorbis { clip, .. } => clip.is_mono(),
        }
    }

    /// Bytes of sample memory: the decoded samples, or a compressed clip's packets and decoded
    /// blocks (and its whole decoded copy once `AudioCenter::clip` made one).
    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            StoredClip::Pcm(c) => c.memory_bytes(),
            StoredClip::Vorbis { clip, decoded } => {
                clip.memory_bytes() + decoded.get().map_or(0, AudioClip::memory_bytes)
            }
        }
    }

    /// Stereo sample at `time_secs` for a reader advancing `step` clip frames per output frame
    /// ([`AudioClip::sample_stereo_stepped`]); a compressed clip reads its decoded blocks.
    #[inline]
    pub(crate) fn sample_stereo_stepped(&self, time_secs: f64, looping: bool, step: f64) -> [f32; 2] {
        match self {
            StoredClip::Pcm(c) => c.sample_stereo_stepped(time_secs, looping, step),
            StoredClip::Vorbis { clip, .. } => clip.sample_stereo_stepped(time_secs, looping, step),
        }
    }

    /// The decoded clip; a compressed clip is decoded in full once and the copy is kept.
    pub(crate) fn pcm(&self) -> &AudioClip {
        match self {
            StoredClip::Pcm(c) => c,
            StoredClip::Vorbis { clip, decoded } => decoded.get_or_init(|| clip.decode()),
        }
    }

    /// The decoded clip without keeping a decoded copy of a compressed clip.
    pub(crate) fn decoded(&self) -> Cow<'_, AudioClip> {
        match self {
            StoredClip::Pcm(c) => Cow::Borrowed(c),
            StoredClip::Vorbis { clip, decoded } => match decoded.get() {
                Some(c) => Cow::Borrowed(c),
                None => Cow::Owned(clip.decode()),
            },
        }
    }

    /// The compressed clip, when it is one.
    pub(crate) fn vorbis(&self) -> Option<&VorbisClip> {
        match self {
            StoredClip::Pcm(_) => None,
            StoredClip::Vorbis { clip, .. } => Some(clip),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    thread_local! {
        /// Makes the next packet decode on this thread panic, as lewton does on some hostile
        /// headers (the plan of a real file holds only packets that decoded without one).
        pub(super) static PANIC_IN_DECODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn a_panic_while_playing_silences_the_clip_and_is_not_repeated() {
        let bytes = fixture("bursts_mono.ogg");
        let pcm = crate::decode_ogg(&bytes).unwrap();
        let v = VorbisClip::from_ogg(&bytes).unwrap();
        let rate = v.sample_rate() as f64;
        let at = |frame: usize| frame as f64 / rate;
        assert_eq!(v.sample_stereo_stepped(at(100), false, 1.0), pcm.sample_stereo_stepped(at(100), false, 1.0));
        PANIC_IN_DECODE.set(true);
        let got = v.sample_stereo_stepped(at(3 * BLOCK_FRAMES + 10), false, 1.0);
        PANIC_IN_DECODE.set(false);
        assert_eq!(got, [0.0, 0.0], "the block that panicked is silent");
        assert!(v.data.failed());
        assert!(!v.data.cache.is_poisoned(), "nothing is left poisoned");
        let blocks = v.data.cache.lock().unwrap().blocks.len();
        // Silent everywhere from then on, the block decoded before included, and nothing is
        // decoded again.
        for frame in [100, 3 * BLOCK_FRAMES + 10, 5 * BLOCK_FRAMES] {
            assert_eq!(v.sample_stereo_stepped(at(frame), true, 1.3), [0.0, 0.0], "frame {frame}");
        }
        assert_eq!(v.data.cache.lock().unwrap().blocks.len(), blocks);
        let all = v.decode();
        assert_eq!(all.len_frames(), v.len_frames());
        assert!(all.samples_left.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_panic_while_the_mixer_plays_a_compressed_clip_stays_inside_the_clip() {
        // The mixer's callback reads the clip; the panic does not leave `render_stereo`, the
        // clip goes silent and the rest of the mix plays on.
        let mut ac = crate::AudioCenter::new(44_100);
        let bed = VorbisClip::from_ogg(&fixture("bursts_mono.ogg")).unwrap();
        let opts = crate::SoundOptions::new(crate::AudioBus::Ambience, true);
        ac.register_compressed_sound("bed", bed.clone(), &opts).unwrap();
        let tone: Vec<f32> = (0..4_410).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        ac.register_sound_with("tone", AudioClip::from_mono(tone, 44_100), &opts).unwrap();
        let emitter = |id: &str, sound: &str| crate::EmitterFrame {
            id: id.into(),
            sound: sound.into(),
            gain: 1.0,
            pan: 0.0,
            pitch: 1.0,
        };
        ac.update_emitters(&[emitter("a", "bed"), emitter("b", "tone")]);
        let mut out = vec![0.0f32; 2 * 2_000];
        ac.render_stereo(&mut out);
        PANIC_IN_DECODE.set(true);
        let mut out = vec![0.0f32; 2 * 10_000];
        ac.render_stereo(&mut out);
        PANIC_IN_DECODE.set(false);
        assert!(bed.data.failed());
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(out[out.len() - 2_000..].iter().any(|s| s.abs() > 0.01), "the other emitter still plays");
    }

    #[test]
    fn blocks_read_in_any_order_match_the_whole_decode() {
        let pcm = crate::decode_ogg(&fixture("bursts_mono.ogg")).unwrap();
        let v = VorbisClip::from_ogg(&fixture("bursts_mono.ogg")).unwrap();
        let n = v.len_frames();
        assert_eq!(n, pcm.len_frames());
        let blocks = n.div_ceil(BLOCK_FRAMES);
        let mut cache = BlockCache::default();
        // Backwards, so that every block is decoded on its own.
        for b in (0..blocks).rev() {
            for i in (b * BLOCK_FRAMES..((b + 1) * BLOCK_FRAMES).min(n)).rev() {
                assert_eq!(cache.frame(&v.data, i)[0].to_bits(), pcm.samples_left[i].to_bits(), "frame {i}");
            }
        }
    }

    /// The fixture with bit 2 of audio packet `k`'s first byte flipped (for a long block, the
    /// flag saying whether the block before was long) and its page checksum fixed; `None` past
    /// the last packet.
    fn with_window_flag_flipped(bytes: &[u8], k: usize) -> Option<Vec<u8>> {
        let mut out = bytes.to_vec();
        let (mut at, mut seen) = (0, 0);
        while at + 27 <= out.len() {
            let segments = out[at + 26] as usize;
            let mut body = at + 27 + segments;
            let mut start = body;
            for s in 0..segments {
                let l = out[at + 27 + s] as usize;
                body += l;
                if l < 255 {
                    if seen == 3 + k && body > start {
                        out[start] ^= 0x04;
                        out[at + 22..at + 26].fill(0);
                        let page_end =
                            at + 27 + segments + (0..segments).map(|s| out[at + 27 + s] as usize).sum::<usize>();
                        let mut crc = 0u32;
                        for &b in &out[at..page_end] {
                            crc ^= (b as u32) << 24;
                            for _ in 0..8 {
                                crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c1_1db7 } else { crc << 1 };
                            }
                        }
                        out[at + 22..at + 26].copy_from_slice(&crc.to_le_bytes());
                        return Some(out);
                    }
                    seen += 1;
                    start = body;
                }
            }
            at = body;
        }
        None
    }

    #[test]
    fn a_packet_that_empties_the_overlap_state_starts_a_fresh_run() {
        // A long block whose "block before was long" flag is cleared fails in lewton after it
        // took the overlap state (the window does not fit), so the packet after it decodes as
        // the first of a stream. The plan marks that packet fresh, and the compressed clip still
        // decodes to exactly the samples of the whole-stream decode.
        let clean = fixture("bursts_mono.ogg");
        let mut resets = 0;
        let mut k = 0;
        while let Some(bytes) = with_window_flag_flipped(&clean, k) {
            k += 1;
            let Ok((d, Some(plan))) = crate::ogg_stream::plan_stream(&bytes, true) else { continue };
            if plan.fresh.len() > plan.links.len() {
                resets += 1;
            }
            let v = VorbisClip::from_plan(plan, Vec::new());
            let got = v.decode();
            let same =
                |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(&got.samples_left, &d.clip.samples_left), "packet {k}");
        }
        assert!(k > 100, "{k} packets");
        assert!(resets > 0, "no packet emptied the overlap state");
    }

    #[test]
    fn the_cache_grows_while_its_blocks_are_in_use_and_stays_bounded() {
        let v = VorbisClip::from_ogg(&fixture("bursts_mono.ogg")).unwrap();
        let n = v.len_frames();
        let blocks = n.div_ceil(BLOCK_FRAMES);
        assert!(blocks > MIN_BLOCKS, "{blocks} blocks");
        let mut cache = BlockCache::default();
        // One reader per block, all reading at once: every block stays in the cache, and each
        // is decoded once.
        for step in 0..200 {
            for b in 0..blocks {
                cache.frame(&v.data, (b * BLOCK_FRAMES + step).min(n - 1));
            }
        }
        assert_eq!(cache.blocks.len(), blocks);
        // One reader moving on: blocks it left are reused, the cache does not grow.
        let mut one = BlockCache::default();
        for i in 0..n {
            one.frame(&v.data, i);
        }
        assert!(one.blocks.len() <= MIN_BLOCKS, "{}", one.blocks.len());
    }

    /// `copies` copies of the fixture `name` chained one after the other (each link with a
    /// serial of its own, page checksums fixed).
    fn chained(name: &str, copies: u32) -> Vec<u8> {
        let one = fixture(name);
        let mut out = Vec::new();
        for c in 0..copies {
            let mut link = one.clone();
            let mut at = 0;
            while at + 27 <= link.len() {
                let segments = link[at + 26] as usize;
                let end =
                    at + 27 + segments + link[at + 27..at + 27 + segments].iter().map(|&l| l as usize).sum::<usize>();
                let serial = u32::from_le_bytes(link[at + 14..at + 18].try_into().unwrap()).wrapping_add(c);
                link[at + 14..at + 18].copy_from_slice(&serial.to_le_bytes());
                link[at + 22..at + 26].fill(0);
                let mut crc = 0u32;
                for &b in &link[at..end] {
                    crc ^= (b as u32) << 24;
                    for _ in 0..8 {
                        crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04c1_1db7 } else { crc << 1 };
                    }
                }
                link[at + 22..at + 26].copy_from_slice(&crc.to_le_bytes());
                at = end;
            }
            out.extend_from_slice(&link);
        }
        out
    }

    #[test]
    fn as_many_readers_as_the_mixer_has_never_make_the_cache_take_turns() {
        // Every voice, emitter, music stem and ambience track reading one clip, each in a block
        // of its own (and some across a block edge, which reads two blocks): every block in use
        // stays in the cache, so each is decoded once, instead of the least recently read one
        // being decoded again on every pass.
        let v = VorbisClip::from_ogg(&chained("bursts_mono.ogg", 10)).unwrap();
        let n = v.len_frames();
        let blocks = n.div_ceil(BLOCK_FRAMES);
        let readers = MAX_READERS.min(blocks - 1);
        assert!(readers > 64, "{readers} readers in {blocks} blocks");
        let mut cache = BlockCache::default();
        let mut decoded = 0;
        for step in 0..100 {
            for r in 0..readers {
                // The first ten readers move on from their block into the next one.
                let at = if r < 10 { (r + 1) * BLOCK_FRAMES - 50 + step } else { r * BLOCK_FRAMES + step };
                let before = cache.blocks.iter().map(|b| b.index).collect::<Vec<_>>();
                cache.frame(&v.data, at);
                decoded += usize::from(cache.blocks.iter().map(|b| b.index).collect::<Vec<_>>() != before);
            }
        }
        assert_eq!(decoded, readers, "each block is decoded once");
        assert!(cache.blocks.len() <= MAX_BLOCKS);
    }

    #[test]
    fn every_resampling_read_matches_the_decoded_clip() {
        // The resampler reads up to 48 frames around a position (Hermite at a step of 1 or less,
        // a crossfade just above 1, the windowed sinc above that). Through the block cache it
        // gives the decoded clip's result bit for bit, also across block boundaries, at the
        // ends of a one-shot and across the seam of a loop.
        for name in ["bursts_mono.ogg", "tone_stereo.ogg"] {
            let bytes = fixture(name);
            let pcm = crate::decode_ogg(&bytes).unwrap();
            let v = VorbisClip::from_ogg(&bytes).unwrap();
            let n = v.len_frames();
            let rate = v.sample_rate() as f64;
            let mut at = vec![0.0, 0.3, 1.5, n as f64 - 1.0, n as f64 - 0.4, n as f64 + 2.7];
            for b in 1..n.div_ceil(BLOCK_FRAMES) {
                let edge = (b * BLOCK_FRAMES) as f64;
                at.extend([edge - 9.25, edge - 1.0, edge - 0.5, edge, edge + 0.75, edge + 13.0]);
            }
            for &frame in &at {
                for step in [0.5, 1.0, 1.02, 1.3, 2.0, 4.0, 7.5] {
                    for looping in [false, true] {
                        let t = frame / rate;
                        let want = pcm.sample_stereo_stepped(t, looping, step).map(f32::to_bits);
                        let got = v.sample_stereo_stepped(t, looping, step).map(f32::to_bits);
                        assert_eq!(got, want, "{name}: frame {frame}, step {step}, looping {looping}");
                    }
                }
            }
        }
    }
}
