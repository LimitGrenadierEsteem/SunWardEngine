//! The card's time by pipeline (`SCARLETT_GPU_PROFILE=1`; off otherwise).
//!
//! The card meter (`crate::cardmeter`) says how long the title's lists
//! took, not which shaders. Here every host list the title records gets a
//! block of timestamps: one where the list begins, one each time a draw or
//! dispatch binds another pipeline, one where the list ends, all resolved
//! by the list itself into one mapped read-back buffer. The span between
//! two stamps goes to the pipeline bound in it, with the draws and
//! dispatches it held. Blocks are read only from the host's checked GPU
//! completion path, and stay owned by their native recording until reset
//! or drop. No profiling wait is added. Replays that overwrite the same
//! timestamps before capture are omitted and counted in the report.
//! Submission-marker lists are disabled; profiling is pipeline-only.
//!
//! Every [`EVERY`], the log gets the title lists' total and the top
//! [`TOP`] pipelines by card milliseconds a frame, named by their shaders'
//! hashes (the first 16 hex digits of the container's BLAKE3: the
//! translator cache's and shaders.rpf records' names).
//!
//! Spans are between the card's stamps at consecutive pipeline changes:
//! with draws overlapping across a change, some of a pipeline's work lands
//! in the next one's span. Good for ranking, not to the microsecond. The
//! indirect-clamp passes the layer adds inside a group count toward that
//! group's pipeline.

#[path = "gpuprof/agg.rs"]
mod agg;
pub(crate) mod queue_clock;
// Keep the call sites' categories while submission-marker profiling is disabled.
// The old timer-retired sends module is deliberately not compiled here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Title,
    CardCopies,
    Fetch,
    TextureAhead,
    #[allow(dead_code)]
    Other,
    OwnSteps,
    Check,
}

/// No marker tokens can be created while submission-marker profiling is disabled.
pub(crate) enum Sending {}

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use agg::{Agg, Completion, ListStamps, OVERFLOW, PRELUDE, Recordings, Release};

/// Stamps a list may use.
const SLOTS: u32 = 1024;
/// Blocks of [`SLOTS`]: native recordings timed at once, including idle owners.
const BLOCKS: u32 = 8192;
const EVERY: Duration = Duration::from_secs(5);
const TOP: usize = 25;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_GPU_PROFILE", true))
}

struct Open {
    block: u32,
    /// Per span (stamps - 1 of them while open): pipeline key, draws.
    keys: Vec<u32>,
    draws: Vec<u32>,
    /// Used only to disclose collection lag, never as a completion proof.
    closed_at: Option<Instant>,
}

struct Prof {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    mapped: usize,
    frequency: u64,
    recordings: Recordings,
    open: HashMap<usize, Open>,
    closed: HashMap<usize, Open>,
    /// Host pipeline (kept alive so its address names it alone) to key.
    keys: HashMap<usize, (u32, ID3D12PipelineState)>,
    names: Vec<String>,
    agg: Agg,
    since: Instant,
    /// Begin attempts not timed: no free block, or a quarantined identity.
    untimed: u64,
    /// Since the last report: recordings released without a tracked execution.
    unused: u64,
    ambiguous: u64,
    ambiguous_executions: u64,
    max_close_to_capture_us: u64,
}

// SAFETY: free-threaded host objects and a mapping, behind a lock.
unsafe impl Send for Prof {}

static PROF: Mutex<Option<Option<Prof>>> = Mutex::new(None);

fn make() -> Option<Prof> {
    let host = crate::host::host()?;
    let device = host.device();
    let count = SLOTS * BLOCKS;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: count,
                    NodeMask: 0,
                },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(
                &readback,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mapped = crate::memory::read_mapping::persistent(&back, None).ok()?;
        let frequency = host.timestamp_frequency();
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        std::ptr::write_bytes(mapped.cast::<u8>(), 0, count as usize * 8);
        tracing::info!(
            "SCARLETT_GPU_PROFILE: pipeline-only timestamps captured after checked GPU completion; top {TOP} every {}s; submission-marker lists disabled; {} MiB readback",
            EVERY.as_secs(),
            desc.Width >> 20
        );
        Some(Prof {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
            recordings: Recordings::new(BLOCKS),
            open: HashMap::new(),
            closed: HashMap::new(),
            keys: HashMap::new(),
            names: Vec::new(),
            agg: Agg::default(),
            since: Instant::now(),
            untimed: 0,
            unused: 0,
            ambiguous: 0,
            ambiguous_executions: 0,
            max_close_to_capture_us: 0,
        })
    }
}

fn with<R>(f: impl FnOnce(&mut Prof) -> R) -> Option<R> {
    let mut g = PROF.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(make).as_mut().map(f)
}

// Destruction and completion must not initialize new diagnostic GPU allocations.
fn with_existing<R>(f: impl FnOnce(&mut Prof) -> R) -> Option<R> {
    let mut g = PROF.lock().unwrap_or_else(|e| e.into_inner());
    g.as_mut()?.as_mut().map(f)
}

impl Prof {
    fn clear(&self, block: u32, n: usize) {
        // SAFETY: the caller proved no tracked GPU execution still uses this block.
        unsafe {
            let ptr = (self.mapped as *mut u64).add((block * SLOTS) as usize);
            std::ptr::write_bytes(ptr, 0, n);
        }
    }

    fn discard(&mut self, list: &ID3D12GraphicsCommandList) {
        let at = list.as_raw() as usize;
        self.open.remove(&at);
        self.closed.remove(&at);
        match self.recordings.release(at) {
            Release::Recycled { block, unused } => {
                // Reset/drop is safe for untracked internal lists under HostList's
                // existing lifetime contract too; outstanding tracked uses never enter here.
                self.clear(block, SLOTS as usize);
                self.unused += u64::from(unused);
            }
            Release::Quarantined => {
                // Do not read, zero, or reuse it. The identity also stays disabled,
                // so late callbacks cannot affect a newer recording at this address.
            }
            Release::Unknown => {}
        }
    }

    fn stamp(&self, list: &ID3D12GraphicsCommandList, slot: u32) {
        // SAFETY: an open list and our heap.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) };
    }

    fn begin(&mut self, list: &ID3D12GraphicsCommandList) -> bool {
        let at = list.as_raw() as usize;
        self.discard(list);
        let Some(block) = self.recordings.begin(at) else {
            self.untimed += 1;
            return false;
        };
        self.stamp(list, block * SLOTS);
        self.open.insert(
            at,
            Open {
                block,
                keys: vec![PRELUDE],
                draws: vec![0],
                closed_at: None,
            },
        );
        true
    }
}

/// A host list begins (or was reset to begin again).
pub(crate) fn begin(list: &ID3D12GraphicsCommandList) {
    if on() {
        with(|p| p.begin(list));
    }
}

/// A draw or dispatch with `pso` bound is recorded into `list`; `name`
/// names the pipeline by its shaders the first time it is seen.
pub(crate) fn draw(
    list: &ID3D12GraphicsCommandList,
    pso: &ID3D12PipelineState,
    name: impl FnOnce() -> String,
) {
    if !on() {
        return;
    }
    with(|p| {
        let at = list.as_raw() as usize;
        if !p.open.contains_key(&at) && !p.begin(list) {
            return;
        }
        let key = match p.keys.get(&(pso.as_raw() as usize)) {
            Some(&(k, _)) => k,
            None => {
                let k = p.names.len() as u32;
                p.names.push(name());
                p.keys.insert(pso.as_raw() as usize, (k, pso.clone()));
                k
            }
        };
        let o = p.open.get_mut(&at).expect("just opened");
        let last = o.keys.len() - 1;
        if o.keys[last] == key || o.keys[last] == OVERFLOW {
            o.draws[last] += 1;
            return;
        }
        // Reserve both an overflow span and the final stamp before using the last slots.
        if agg::needs_overflow(o.keys.len(), SLOTS) {
            // Out of stamps: the rest of the list is one span.
            let slot = o.block * SLOTS + o.keys.len() as u32;
            o.keys.push(OVERFLOW);
            o.draws.push(1);
            p.stamp(list, slot);
            return;
        }
        let slot = o.block * SLOTS + o.keys.len() as u32;
        o.keys.push(key);
        o.draws.push(1);
        p.stamp(list, slot);
    });
}

/// The list closes: its last stamp, and all its stamps are resolved.
pub(crate) fn end(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    with(|p| {
        let Some(mut o) = p.open.remove(&(list.as_raw() as usize)) else {
            return;
        };
        let n = o.keys.len() as u32 + 1;
        let base = o.block * SLOTS;
        p.stamp(list, base + n - 1);
        // SAFETY: an open list, our heap and read-back buffer, the block's own bytes.
        unsafe {
            list.ResolveQueryData(
                &p.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                base,
                n,
                &p.back,
                u64::from(base) * 8,
            );
        }
        o.closed_at = Some(Instant::now());
        p.closed.insert(list.as_raw() as usize, o);
    });
}

/// Capture one execution only after the host checked its completion fence.
/// The block remains attached to this native recording, which can be replayed.
pub(crate) fn completed(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    with_existing(|p| {
        let at = list.as_raw() as usize;
        let outcome = p.recordings.completed(at);
        if matches!(outcome, Completion::Untracked | Completion::Waiting) {
            return;
        }
        let Some(o) = p.closed.get(&at) else { return };
        let n = o.keys.len() + 1;
        let block = o.block;
        if let Some(closed) = o.closed_at {
            p.max_close_to_capture_us = p
                .max_close_to_capture_us
                .max(closed.elapsed().as_micros() as u64);
        }
        match outcome {
            Completion::Sample => {
                // SAFETY: all marked executions of this recording completed, and
                // the profiler lock prevents a new mark until this read is done.
                let stamps: Vec<u64> = unsafe {
                    let ptr = (p.mapped as *const u64).add((block * SLOTS) as usize);
                    (0..n).map(|i| ptr.add(i).read_volatile()).collect()
                };
                // Completion is the proof; valid long GPU spans are not clipped to a second.
                p.agg.add_list(
                    ListStamps {
                        stamps: &stamps,
                        keys: &o.keys,
                        draws: &o.draws,
                    },
                    u64::MAX,
                );
                if queue_clock::on()
                    && let (Some(&from), Some(&to)) = (stamps.first(), stamps.last())
                    && let Some(host) = crate::host::host()
                {
                    host.profile_direct_span(from, to);
                }
            }
            Completion::Ambiguous(executions) => {
                p.ambiguous += 1;
                p.ambiguous_executions += executions;
            }
            Completion::Untracked | Completion::Waiting => unreachable!(),
        }
        p.clear(block, n);
    });
}

/// Reset or destruction ends ownership of this native recording. Call only
/// under HostList's existing post-completion or never-submitted lifetime rules.
pub(crate) fn discard(list: &ID3D12GraphicsCommandList) {
    if on() {
        with_existing(|p| p.discard(list));
    }
}

/// Once a present: completed samples are reported every EVERY. Frame counts
/// describe the collection period, not the originating frame of each sample.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    with(|p| {
        p.agg.frame();
        let now = Instant::now();
        if now.duration_since(p.since) >= EVERY {
            let names = &p.names;
            let mut report = String::from(
                "GPU pipeline-only collection: per-frame values divide completed samples by this period's present count; samples may originate in earlier frames. Pipeline-change spans include overlapping work and internal clamp work.\n",
            );
            report.push_str(&p.agg.report(TOP, p.frequency, &|k| {
                names.get(k as usize).cloned().unwrap_or_default()
            }));
            tracing::info!(
                period_ms = now.duration_since(p.since).as_millis() as u64,
                collection_presents = p.agg.frames,
                sampled_lists = p.agg.lists,
                sampled_list_ms = p.agg.list_ticks as f64 * 1e3 / p.frequency.max(1) as f64,
                unread_samples = p.agg.unread,
                ambiguous_recordings = p.ambiguous,
                ambiguous_executions = p.ambiguous_executions,
                untracked_recordings_released = p.unused,
                max_close_to_capture_ms = p.max_close_to_capture_us as f64 / 1e3,
                query_blocks_held = p.recordings.held(),
                pending_executions = p.recordings.pending(),
                quarantined_blocks_total = p.recordings.quarantined(),
                untimed_begin_attempts_total = p.untimed,
                retained_pipelines = p.keys.len(),
                "{report}"
            );
            p.agg = Agg::default();
            p.unused = 0;
            p.ambiguous = 0;
            p.ambiguous_executions = 0;
            p.max_close_to_capture_us = 0;
            p.since = now;
        }
    });
}

/// A host pipeline's name for the report: its stages and shader hashes.
pub(crate) fn name(p: &crate::pipeline::host::HostPipeline) -> String {
    let kind = if p.compute {
        "compute"
    } else if p.mesh {
        "mesh"
    } else {
        "graphics"
    };
    let stages: Vec<String> = p
        .stages
        .iter()
        .map(|s| format!("{} {}", s.shader.stage, s.shader.hash))
        .collect();
    format!("{kind}: {}", stages.join(", "))
}

/// Mark original HostList graphics interfaces before their ExecuteCommandLists.
/// Using the same interface as begin/end avoids assuming COM cast-address identity.
pub(crate) fn lists_sent<'a>(lists: impl IntoIterator<Item = &'a ID3D12GraphicsCommandList>) {
    if !on() {
        return;
    }
    with_existing(|p| {
        for list in lists {
            let at = list.as_raw() as usize;
            if p.closed.contains_key(&at) {
                p.recordings.sent(at);
            }
        }
    });
}

// Submission-marker profiling used age-based recycling on separate queues.
// Keep these call sites inert until that subsystem has its own fence ownership.
// No unsafe legacy mode or extra marker command lists are enabled by GPU_PROFILE.
pub(crate) fn sending(_queue: &ID3D12CommandQueue, _kind: Kind) -> Option<Sending> {
    None
}

pub(crate) fn sent(_queue: &ID3D12CommandQueue, _s: Option<Sending>) {}

pub(crate) fn inline(
    _queue: &ID3D12CommandQueue,
    _kind: Kind,
) -> Option<(ID3D12CommandList, Sending)> {
    None
}

pub(crate) fn inline_end(s: Sending) -> Option<ID3D12CommandList> {
    match s {}
}
