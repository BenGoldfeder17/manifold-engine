//! Per-pass GPU timing with timestamp queries (optional: `wgpu::Features::TIMESTAMP_QUERY`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Timed passes, in frame order. Pass `p` owns query slots `2 * p.index()` (begin)
/// and `2 * p.index() + 1` (end) of the timer's query set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PassId {
    Gbuffer,
    Probe,
    Light,
    Denoise,
    Resolve,
    Exposure,
    Upscale,
    Bloom,
    Post,
}

impl PassId {
    pub const ALL: [PassId; 9] = [
        Self::Gbuffer,
        Self::Probe,
        Self::Light,
        Self::Denoise,
        Self::Resolve,
        Self::Exposure,
        Self::Upscale,
        Self::Bloom,
        Self::Post,
    ];

    /// 0..9 in the order of [`Self::ALL`].
    pub const fn index(self) -> u32 {
        match self {
            Self::Gbuffer => 0,
            Self::Probe => 1,
            Self::Light => 2,
            Self::Denoise => 3,
            Self::Resolve => 4,
            Self::Exposure => 5,
            Self::Upscale => 6,
            Self::Bloom => 7,
            Self::Post => 8,
        }
    }

    /// Lowercase pass name (`"gbuffer"`, ..., `"post"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gbuffer => "gbuffer",
            Self::Probe => "probe",
            Self::Light => "light",
            Self::Denoise => "denoise",
            Self::Resolve => "resolve",
            Self::Exposure => "exposure",
            Self::Upscale => "upscale",
            Self::Bloom => "bloom",
            Self::Post => "post",
        }
    }

    /// `Upscale`, `Bloom`, `Post`: passes whose cost scales with the output size; the others run
    /// at the traced size (or, for `Probe`, at a world-dependent size) and count as traced.
    pub const fn is_output_size(self) -> bool {
        matches!(self, Self::Upscale | Self::Bloom | Self::Post)
    }
}

/// Which of a pass id's two timestamps one wgpu pass writes. A pass id that spans several wgpu
/// passes (denoise a-trous passes, probe trace and blend, bloom chain) writes `First` on its
/// first pass and `Last` on its last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassSpan {
    Whole,
    First,
    Last,
}

/// Query-set size. Slots 18..64 are unused and reserved.
pub const TIMER_QUERY_COUNT: u32 = 64;

/// Bytes per resolved timestamp pair (`wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT` = 256).
const PAIR_STRIDE_BYTES: u64 = 256;
/// Resolve and map buffer byte size (32 pairs x 256 B = 8,192 B).
const RESOLVE_BUF_BYTES: u64 = (TIMER_QUERY_COUNT as u64 / 2) * PAIR_STRIDE_BYTES;

/// Maximum plausible duration in milliseconds (10 seconds); anything larger is dropped as an artefact.
const MAX_PASS_MS: f64 = 10_000.0;

/// GPU time of one frame's passes: read back two frames after it was rendered
/// ([`GpuTimer::latest`]), or right after it with a wait ([`GpuTimer::collect_blocking`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassTimings {
    /// Milliseconds per pass that wrote both its timestamps this frame, in [`PassId`] order. A
    /// pass that did not run is absent, not zero.
    pub passes: Vec<(PassId, f64)>,
    /// Sum of the passes with `!is_output_size()`.
    pub traced_ms: f64,
    /// Sum of the passes with `is_output_size()`.
    pub output_ms: f64,
    /// Which frame: the number of [`GpuTimer::begin_frame`] calls before the one that started it
    /// (0-based, counting calls made while timing was off).
    pub frame: u64,
}

impl PassTimings {
    /// Decode resolved ticks. `ticks[2 * i]` / `ticks[2 * i + 1]` are pass `i`'s begin and end;
    /// `written` has bit `2 * i` and `2 * i + 1` set for the timestamps the frame wrote;
    /// `period_ns` = `Queue::get_timestamp_period()`. A pass is kept only when both bits are set,
    /// `end >= begin`, not both are 0, and the duration is under 10 s.
    pub fn from_ticks(ticks: &[u64], written: u64, period_ns: f64, frame: u64) -> PassTimings {
        let mut passes = Vec::with_capacity(PassId::ALL.len());
        let mut traced_ms = 0.0;
        let mut output_ms = 0.0;
        for id in PassId::ALL {
            let i = id.index() as usize;
            let b_slot = 2 * i;
            let e_slot = b_slot + 1;
            let mask = 3u64 << b_slot;
            if (written & mask) != mask || e_slot >= ticks.len() {
                continue;
            }
            let begin = ticks[b_slot];
            let end = ticks[e_slot];
            if end < begin || (begin == 0 && end == 0) {
                continue;
            }
            let ms = (end - begin) as f64 * period_ns / 1.0e6;
            if !ms.is_finite() || !(0.0..MAX_PASS_MS).contains(&ms) {
                continue;
            }
            passes.push((id, ms));
            if id.is_output_size() {
                output_ms += ms;
            } else {
                traced_ms += ms;
            }
        }
        PassTimings { passes, traced_ms, output_ms, frame }
    }
}

/// Median (mean of the two middle values for an even count) and nearest-rank 90th percentile
/// (`rank = (n * 9).div_ceil(10).max(1)`, value `sorted[rank - 1]`, sorted with `f64::total_cmp`
/// after removing NaNs). All 0 when the list is empty.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MsStats {
    pub median: f64,
    pub p90: f64,
    pub count: usize,
}

impl MsStats {
    pub fn of(values: &[f64]) -> MsStats {
        let mut sorted: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
        let n = sorted.len();
        if n == 0 {
            return MsStats::default();
        }
        sorted.sort_by(f64::total_cmp);
        let median = if n.is_multiple_of(2) { (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5 } else { sorted[n / 2] };
        let rank = (n * 9).div_ceil(10).max(1);
        let p90 = sorted[rank - 1];
        MsStats { median, p90, count: n }
    }
}

/// Per-pass and total statistics over many frames' [`PassTimings`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassSummary {
    /// Every pass that appears in at least one sample, in [`PassId`] order, over the samples it
    /// appears in.
    pub passes: Vec<(PassId, MsStats)>,
    pub traced: MsStats,
    pub output: MsStats,
    /// Samples summarised.
    pub frames: usize,
}

pub fn summarize_pass_timings(samples: &[PassTimings]) -> PassSummary {
    if samples.is_empty() {
        return PassSummary::default();
    }
    let mut per_pass: [Vec<f64>; 9] = std::array::from_fn(|_| Vec::new());
    let mut traced_vals = Vec::with_capacity(samples.len());
    let mut output_vals = Vec::with_capacity(samples.len());
    for s in samples {
        for &(id, ms) in &s.passes {
            per_pass[id.index() as usize].push(ms);
        }
        traced_vals.push(s.traced_ms);
        output_vals.push(s.output_ms);
    }
    let mut passes = Vec::new();
    for id in PassId::ALL {
        let vals = &per_pass[id.index() as usize];
        if !vals.is_empty() {
            passes.push((id, MsStats::of(vals)));
        }
    }
    PassSummary { passes, traced: MsStats::of(&traced_vals), output: MsStats::of(&output_vals), frames: samples.len() }
}

const SLOT_FREE: u8 = 0;
const SLOT_COPIED: u8 = 1;
const SLOT_MAPPING: u8 = 2;
const SLOT_READY: u8 = 3;
const SLOT_FAILED: u8 = 4;

struct MapSlot {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    written: u64,
}

struct TimerResources {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    slots: [MapSlot; 2],
}

impl TimerResources {
    fn new(device: &wgpu::Device) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("manifold-pass-timer"),
            ty: wgpu::QueryType::Timestamp,
            count: TIMER_QUERY_COUNT,
        });
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-pass-timer-resolve"),
            size: RESOLVE_BUF_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mk_slot = |label| MapSlot {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: RESOLVE_BUF_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(SLOT_FREE)),
            frame: 0,
            written: 0,
        };
        Self {
            query_set,
            resolve_buf,
            slots: [mk_slot("manifold-pass-timer-map-0"), mk_slot("manifold-pass-timer-map-1")],
        }
    }
}

/// Read every map buffer whose mapping finished into [`PassTimings`], unmap it and free its
/// slot (a failed mapping only frees the slot). Returns the newest frame read, if any.
fn reap_slots(res: &mut TimerResources, period_ns: f64) -> Option<PassTimings> {
    let mut newest: Option<PassTimings> = None;
    for slot in &mut res.slots {
        match slot.state.load(Ordering::Acquire) {
            SLOT_READY => {
                let read_result = {
                    let slice = slot.buf.slice(..);
                    match slice.get_mapped_range() {
                        Ok(view) => {
                            let mut ticks = [0u64; PassId::ALL.len() * 2];
                            for i in 0..PassId::ALL.len() {
                                let off = i * PAIR_STRIDE_BYTES as usize;
                                if off + 16 <= view.len() {
                                    ticks[2 * i] = u64::from_le_bytes(view[off..off + 8].try_into().unwrap());
                                    ticks[2 * i + 1] = u64::from_le_bytes(view[off + 8..off + 16].try_into().unwrap());
                                }
                            }
                            Some(PassTimings::from_ticks(&ticks, slot.written, period_ns, slot.frame))
                        }
                        Err(_) => None,
                    }
                };
                slot.buf.unmap();
                slot.state.store(SLOT_FREE, Ordering::Release);
                if let Some(timings) = read_result
                    && newest.as_ref().is_none_or(|prev| timings.frame >= prev.frame)
                {
                    newest = Some(timings);
                }
            }
            SLOT_FAILED => {
                slot.state.store(SLOT_FREE, Ordering::Release);
            }
            _ => {}
        }
    }
    newest
}

/// Start mapping every map buffer a submitted frame copied its timestamps into.
fn start_mapping(res: &mut TimerResources) {
    for slot in &mut res.slots {
        if slot.state.load(Ordering::Acquire) == SLOT_COPIED {
            slot.state.store(SLOT_MAPPING, Ordering::Release);
            let flag = Arc::clone(&slot.state);
            slot.buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                flag.store(if res.is_ok() { SLOT_READY } else { SLOT_FAILED }, Ordering::Release);
            });
        }
    }
}

/// The renderer's pass timer. Created by `Renderer::new` with no GPU resources; the query set
/// and buffers are created by the first [`Self::begin_frame`] while enabled on a device with
/// `TIMESTAMP_QUERY`.
pub struct GpuTimer {
    supported: bool,
    enabled: bool,
    period_ns: f64,
    frames_begun: u64,
    res: Option<TimerResources>,
    active: Option<usize>,
    written: AtomicU64,
    latest: Option<PassTimings>,
    dropped: u64,
}

impl GpuTimer {
    /// Records whether `device.features()` has `TIMESTAMP_QUERY` and `queue.get_timestamp_period()`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            supported: device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
            enabled: false,
            period_ns: f64::from(queue.get_timestamp_period()),
            frames_begun: 0,
            res: None,
            active: None,
            written: AtomicU64::new(0),
            latest: None,
            dropped: 0,
        }
    }

    pub fn supported(&self) -> bool {
        self.supported
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Turning it off stops all writes at the next [`Self::begin_frame`]; results already read
    /// stay in [`Self::latest`]. No effect on an unsupported device.
    pub fn set_enabled(&mut self, on: bool) {
        if self.supported {
            self.enabled = on;
        }
    }

    /// Start a frame: counts the frame; when enabled and supported, creates resources on first
    /// use, polls without blocking, reads completed map buffers into [`Self::latest`], starts
    /// mapping the buffer copied in the previous frame, and picks a free map buffer for this frame.
    ///
    /// Precondition: while timing is on, submit each `render_frame` encoder before the next
    /// `render_frame` call on the same renderer.
    pub fn begin_frame(&mut self, device: &wgpu::Device) {
        let frame = self.frames_begun;
        self.frames_begun = self.frames_begun.wrapping_add(1);
        self.active = None;
        self.written.store(0, Ordering::Relaxed);

        if !self.supported || !self.enabled {
            return;
        }
        let res = self.res.get_or_insert_with(|| TimerResources::new(device));
        let _ = device.poll(wgpu::PollType::Poll);

        // 1. Reap completed or failed mappings.
        if let Some(timings) = reap_slots(res, self.period_ns)
            && self.latest.as_ref().is_none_or(|prev| timings.frame >= prev.frame)
        {
            self.latest = Some(timings);
        }

        // 2. Start mapping any buffer copied in an earlier submitted frame.
        start_mapping(res);

        // 3. Pick a free slot for this frame.
        for (idx, slot) in res.slots.iter_mut().enumerate() {
            if slot.state.load(Ordering::Acquire) == SLOT_FREE {
                slot.frame = frame;
                slot.written = 0;
                self.active = Some(idx);
                return;
            }
        }
        self.dropped = self.dropped.wrapping_add(1);
    }

    fn record_span(&self, id: PassId, span: PassSpan) -> Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)> {
        self.active?;
        let res = self.res.as_ref()?;
        let base = 2 * id.index();
        let (begin, end, mask) = match span {
            PassSpan::Whole => (Some(base), Some(base + 1), 3u64 << base),
            PassSpan::First => (Some(base), None, 1u64 << base),
            PassSpan::Last => (None, Some(base + 1), 1u64 << (base + 1)),
        };
        self.written.fetch_or(mask, Ordering::Relaxed);
        Some((&res.query_set, begin, end))
    }

    /// Timestamp writes for a render pass of `id` (`None` when this frame is not timed). Marks
    /// the slots it hands out as written.
    pub fn render_writes(&self, id: PassId, span: PassSpan) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (query_set, beginning_of_pass_write_index, end_of_pass_write_index) = self.record_span(id, span)?;
        Some(wgpu::RenderPassTimestampWrites { query_set, beginning_of_pass_write_index, end_of_pass_write_index })
    }

    /// Timestamp writes for a compute pass of `id` (`None` when this frame is not timed). Marks
    /// the slots it hands out as written.
    pub fn compute_writes(&self, id: PassId, span: PassSpan) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (query_set, beginning_of_pass_write_index, end_of_pass_write_index) = self.record_span(id, span)?;
        Some(wgpu::ComputePassTimestampWrites { query_set, beginning_of_pass_write_index, end_of_pass_write_index })
    }

    /// The upscaler's writes (`PassId::Upscale`, both slots marked): pass the result to
    /// `Upscaler::set_timestamp_writes` right before `upscale_view`.
    pub fn upscale_writes(&self) -> Option<manifold_upscale::UpscaleTimestamps> {
        let (query_set, _, _) = self.record_span(PassId::Upscale, PassSpan::Whole)?;
        Some(manifold_upscale::UpscaleTimestamps {
            query_set: query_set.clone(),
            first_index: 2 * PassId::Upscale.index(),
        })
    }

    /// End the frame: resolve every pass whose two slots were written into the resolve buffer and
    /// copy it into this frame's map buffer. Nothing is encoded when the frame is not timed or no
    /// pass was written.
    pub fn end_frame(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(idx) = self.active.take() else {
            return;
        };
        let Some(res) = self.res.as_mut() else {
            return;
        };
        let written = self.written.load(Ordering::Relaxed);
        let mut any = false;
        for id in PassId::ALL {
            let i = id.index();
            let base = 2 * i;
            let mask = 3u64 << base;
            if (written & mask) == mask {
                encoder.resolve_query_set(
                    &res.query_set,
                    base..base + 2,
                    &res.resolve_buf,
                    u64::from(i) * PAIR_STRIDE_BYTES,
                );
                any = true;
            }
        }
        if !any {
            return;
        }
        let copy_bytes = (PassId::ALL.len() as u64) * PAIR_STRIDE_BYTES;
        let slot = &mut res.slots[idx];
        encoder.copy_buffer_to_buffer(&res.resolve_buf, 0, &slot.buf, 0, copy_bytes);
        slot.written = written;
        slot.state.store(SLOT_COPIED, Ordering::Release);
    }

    /// The timings of the frame just rendered, read now instead of two frames later: starts
    /// mapping every copied map buffer, waits for the GPU (`PollType::wait_indefinitely`), reads
    /// the buffers into [`Self::latest`] and frees them, so the next [`Self::begin_frame`] finds
    /// both free and no frame is dropped.
    ///
    /// Precondition: the encoder of the last [`Self::begin_frame`] / [`Self::end_frame`] pair has
    /// been submitted. Returns `None` while timing is off or unsupported, before the first frame,
    /// when the last frame wrote no pass, or when the wait or the mapping failed. Called again
    /// before another [`Self::begin_frame`], it returns the same frame again (`frame` says
    /// which), so call it only for a timer that has just timed a frame. A blocking read for
    /// headless tools; a window keeps using [`Self::latest`].
    pub fn collect_blocking(&mut self, device: &wgpu::Device) -> Option<PassTimings> {
        if !self.supported || !self.enabled {
            return None;
        }
        let res = self.res.as_mut()?;
        start_mapping(res);
        let waited = device.poll(wgpu::PollType::wait_indefinitely()).is_ok();
        if let Some(timings) = reap_slots(res, self.period_ns)
            && self.latest.as_ref().is_none_or(|prev| timings.frame >= prev.frame)
        {
            self.latest = Some(timings);
        }
        let last_frame = self.frames_begun.checked_sub(1)?;
        self.latest.as_ref().filter(|t| waited && t.frame == last_frame).cloned()
    }

    /// Newest timings read back (two frames old).
    pub fn latest(&self) -> Option<&PassTimings> {
        self.latest.as_ref()
    }

    /// Frames that could not be timed because both map buffers were still busy.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped
    }

    /// Bytes of GPU memory the timer holds (0 until first use): 64 x 8 (query set) + 3 x 8,192
    /// (resolve buffer and two map buffers).
    pub fn allocated_bytes(&self) -> u64 {
        if self.res.is_some() { u64::from(TIMER_QUERY_COUNT) * 8 + 3 * RESOLVE_BUF_BYTES } else { 0 }
    }
}

impl crate::Renderer {
    /// Enable or disable per-pass GPU timing (off by default).
    ///
    /// Precondition: while timing is on, submit each `render_frame` encoder before the next
    /// `render_frame` call on the same renderer.
    pub fn set_gpu_timing(&mut self, on: bool) {
        self.timer.set_enabled(on);
    }

    /// Whether the device supports `TIMESTAMP_QUERY` for per-pass GPU timing.
    pub fn gpu_timing_supported(&self) -> bool {
        self.timer.supported()
    }

    /// Newest per-pass GPU timings (lags two frames). Returns `None` while timing is off, on a
    /// device without `TIMESTAMP_QUERY`, before any frame has been read back, or until passes
    /// record timestamps.
    pub fn gpu_pass_ms(&self) -> Option<PassTimings> {
        if self.timer.enabled() { self.timer.latest().cloned() } else { None }
    }

    /// Per-pass GPU timings of the frame this renderer just rendered, waiting for the GPU
    /// instead of lagging two frames ([`GpuTimer::collect_blocking`]). For headless tools that
    /// already wait for each frame; a window should keep using [`Self::gpu_pass_ms`].
    ///
    /// Precondition: the frame's encoder has been submitted (`render_to_rgba8` submits its own).
    /// Returns `None` while timing is off, on a device without `TIMESTAMP_QUERY`, or when the
    /// frame recorded no pass. A renderer that has not rendered since the last call returns
    /// that same frame again.
    pub fn wait_gpu_pass_ms(&mut self, device: &wgpu::Device) -> Option<PassTimings> {
        self.timer.collect_blocking(device)
    }
}
