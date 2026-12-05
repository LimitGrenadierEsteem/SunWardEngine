//! Heap buffer refresh planning and execution.
#[cfg(feature = "diagnostics")]
use super::HEAP_SPLIT;
#[cfg(feature = "diagnostics")]
use super::HEAP_VIEWS_ELSEWHERE;
use super::view_kind;
use scarlett_shader::ResourceType;
use std::sync::atomic::{AtomicU64, Ordering};
mod ranges;
use ranges::{HEAP_ROUND, HeapRanges, SweepKind, SweepSchedule};
mod scratch;
use crate::host::aside::Refresh;
use scratch::ScanScratch;
type Looked = Option<(Refresh, bool)>;
type Spans = crate::host::ByCopy<Refresh>;
type Unwatched = std::collections::HashMap<u64, (u64, u64, u64)>;

/// Whether the slots looked at again for no write are a part of them at
/// every frame, each slot at every sixteenth (`SCARLETT_HEAP_SPREAD=0`: all of
/// them at every sixteenth frame).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). Each slot is
/// revisited once per sixteen distinct prepared frames; changed slots are
/// handled on every pass.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// Descriptor-derived references belong to the heap that produced them.
pub(crate) struct BufferSweep {
    schedule: SweepSchedule,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: Unwatched,
    next_unwatched: Unwatched,
    scan: ScanScratch<Looked>,
    spans: Spans,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self {
            schedule: SweepSchedule::default(),
            ranges: HeapRanges::default(),
            unwatched: Default::default(),
            next_unwatched: Default::default(),
            scan: Default::default(),
            spans: Default::default(),
        }
    }
}

/// Both sources are ascending unique slot snapshots. Retain the scheduled
/// prefix and append changed-only slots, including deleted views absent
/// from the scheduled snapshot. Never infer membership from slot modulo.
fn append_changed(slots: &mut Vec<u32>, changed: Vec<u32>) {
    let scheduled = slots.len();
    let mut cursor = 0;
    for slot in changed {
        while cursor < scheduled && slots[cursor] < slot {
            cursor += 1;
        }
        if cursor == scheduled || slots[cursor] != slot {
            slots.push(slot);
        }
    }
}

#[test]
fn sweep_merges_without_repeating_or_losing_removed_slots() {
    let mut slots = vec![0, 16, 32, 48];
    append_changed(&mut slots, vec![1, 16, 17, 32, 64]);
    assert_eq!(slots, [0, 16, 32, 48, 1, 17, 64]);
    let mut empty = Vec::new();
    append_changed(&mut empty, vec![2, 16]);
    assert_eq!(empty, [2, 16]);
    append_changed(&mut empty, vec![2, 16]);
    assert_eq!(empty, [2, 16]);
}
/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
pub(super) fn heap_buffer_pass(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 frames, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep {
        schedule,
        ranges,
        unwatched,
        next_unwatched,
        scan,
        spans,
    } = &mut *kept;
    let changed = host.buffer_changes();
    let sweep = schedule.next(frame, heap_spread());
    let all = matches!(sweep, SweepKind::All);
    let slots = match sweep {
        SweepKind::All => {
            ranges.clear();
            host.buffer_slots()
        }
        SweepKind::Part(part) => {
            // The written ones, and this frame's part of the others.
            let parts = HEAP_ROUND as u32;
            ranges.forget_part(part, parts);
            let mut slots = host.buffer_slots_of(part, parts);
            append_changed(&mut slots, changed);
            slots
        }
        SweepKind::Changed => changed,
    };
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !slots.is_empty()
        && !GONE.load(Ordering::Relaxed)
        && crate::descriptor::host::device_removed().is_none();
    let virtualized = host.is_virtualized();
    let picked = crate::picked::on();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    #[cfg(feature = "diagnostics")]
    let audit_heap_views = super::heap_view_audit_enabled();
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if !virtualized && host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if audit_heap_views && host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = picked && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Reuse result vectors per heap. A worker owns one chunk at a time,
    // and after the joined pass the caller drains them without a lock.
    let count = slots.len().div_ceil(scratch::CHUNK_SIZE);
    let mut scan_work = std::mem::take(scan);
    {
        let chunks = scan_work.prepare(count);
        if count != 0 {
            crate::land::each_view(false, count, &|n| {
                let part = slots
                    .chunks(scratch::CHUNK_SIZE)
                    .nth(n)
                    .expect("scheduled buffer chunk");
                let mut out = chunks[n].lock().unwrap_or_else(|e| e.into_inner());
                debug_assert!(out.is_empty());
                out.extend(part.iter().map(|&index| look(index)));
                drop(out);
                // (After each piece while the device lives: a cheap query.)
                if alive
                    && let Some(why) = crate::descriptor::host::device_removed()
                    && !GONE.swap(true, Ordering::Relaxed)
                {
                    let last: Vec<String> = part
                        .iter()
                        .filter_map(|&i| {
                            crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}"))
                        })
                        .map(|s| s.chars().take(200).collect())
                        .collect();
                    tracing::error!(
                        why,
                        "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}"
                    );
                    crate::host::log_removal_context();
                }
            });
        }
    }
    scan_work.consume(&slots, |index, shows| {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    });
    *scan = scan_work;
    if picked {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut span_work = std::mem::take(spans);
    let views = scratch::merge_spans(&mut span_work, ranges.ranges());
    let copies = span_work.len();
    let bytes: u64 = span_work.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("SCARLETT_UNWATCHED_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    });
    let mut found = Vec::with_capacity(copies);
    next_unwatched.clear();
    // Drain moves the retained Arc into the output and preserves the map
    // allocation. No stale GPU owner survives in the scratch map.
    for (_, (shadow, from, to)) in span_work.drain() {
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last
                && frame - last < every
                && low <= from
                && to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, from, to));
        }
        let end = to.min(from + shadow.left(from));
        found.push((shadow, from, end));
    }
    *spans = span_work;
    std::mem::swap(unwatched, next_unwatched);
    next_unwatched.clear();
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT
        .iter()
        .zip([looked - started, refreshed - looked])
    {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}
