//! dependency diagnostics.
use super::*;

// Opt-in, scalar-only provenance for the initial dependency decision that
// actually leads Host::submit to relay_wait or settle. This is separate
// from a card-steps planner refusal. No native identity query or resource
// reference is retained. Initial metadata work and stored samples are each
// capped at four per report; polling/joinability checks remain unobserved.
pub(super) const DEPENDENCY_SAMPLE_LIMIT: usize = 4;
pub(super) const DEPENDENCY_PRODUCER_LIMIT: usize = 64;
pub(super) const DEPENDENCY_PREFIX_LIMIT: usize = 256;

thread_local! {
    static DEPENDENCY_ATTEMPT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) struct DependencyAttempt(pub(super) Option<u64>);

impl DependencyAttempt {
    pub(super) fn begin() -> Self {
        if !crate::prep_profile::enabled() {
            return Self(None);
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(DEPENDENCY_ATTEMPT.with(|at| Some(at.replace(id))))
    }
}

impl Drop for DependencyAttempt {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            let _ = DEPENDENCY_ATTEMPT.try_with(|at| at.set(before));
        }
    }
}

// An attempt id is allocated before waiting; STARTED is allocated later.
// Zero means this call was outside an observed submit attempt.
pub(super) fn dependency_attempt() -> u64 {
    DEPENDENCY_ATTEMPT.try_with(|at| at.get()).unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DependencyLocation {
    pub(super) run_index: usize,
    pub(super) host_list: usize,
    // Mutation-epoch snapshot, not an execution count or native query.
    pub(super) epoch: u64,
    pub(super) deferred_index: usize,
}

impl DependencyLocation {
    pub(super) fn new(run_index: usize, list: &HostList, deferred_index: usize) -> Self {
        Self {
            run_index,
            host_list: std::ptr::from_ref(list) as usize,
            epoch: list.epoch(),
            deferred_index,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DependencyConsumer {
    pub(super) at: DependencyLocation,
    pub(super) kind: &'static str,
    pub(super) read: (usize, usize),
    pub(super) write: Option<(usize, usize)>,
    pub(super) fill_target: &'static str,
    pub(super) fill_heap: usize,
    pub(super) fill_slot: u32,
}

pub(super) fn dependency_consumer(
    at: DependencyLocation,
    step: &Step,
    read: (usize, usize),
) -> DependencyConsumer {
    let (kind, write, fill_target, fill_heap, fill_slot) = match step {
        Step::Copy(dst, _, len) => (
            "Copy",
            dst.checked_add(*len).map(|end| (*dst, end)),
            "none",
            0,
            0,
        ),
        Step::Fill(_, _, _, to) => {
            let (target, heap, slot) = match to {
                Some(card_steps::FillTo::Slot(heap, slot)) => ("descriptor_slot", *heap, *slot),
                Some(card_steps::FillTo::Buffer(_)) => ("buffer", 0, 0),
                None => ("untyped_upload", 0, 0),
            };
            ("Fill", None, target, heap, slot)
        }
        Step::Texture(..) => ("Texture", None, "none", 0, 0),
        Step::Plane(..) => ("Plane", None, "none", 0, 0),
        Step::Host(..) => ("Host", None, "none", 0, 0),
        Step::Placed(p) => (
            "PlacedUpload",
            p.dst.checked_add(p.len).map(|end| (p.dst, end)),
            "none",
            0,
            0,
        ),
        Step::Run(_) => ("Run", None, "none", 0, 0),
        Step::Refresh(..) | Step::GpuWrite(..) => ("unobserved", None, "none", 0, 0),
    };
    DependencyConsumer {
        at,
        kind,
        read,
        write,
        fill_target,
        fill_heap,
        fill_slot,
    }
}

// Metadata lookup over the same sorted, joined ranges as touches. It is
// bounded logarithmic work, does not repeat a guard/page/GPU query, and is
// only called after a metadata permit was obtained.
pub(super) fn dependency_overlap(
    ranges: &[(usize, usize)],
    read: (usize, usize),
) -> Option<(usize, usize)> {
    if read.0 >= read.1 {
        return None;
    }
    let at = ranges.partition_point(|range| range.1 <= read.0);
    ranges.get(at).copied().filter(|range| range.0 < read.1)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DependencyProducer {
    pub(super) at: DependencyLocation,
    pub(super) read: (usize, usize),
    pub(super) write: (usize, usize),
    pub(super) source: &'static str,
    pub(super) destination_shadow: usize,
    pub(super) flight_source_overlap: Option<(usize, usize)>,
    pub(super) flight_destination_overlap: Option<(usize, usize)>,
}

pub(super) fn dependency_producer(
    at: DependencyLocation,
    p: &place::Placed,
    written: &[(usize, usize)],
) -> Option<DependencyProducer> {
    let read = (p.src, p.src.checked_add(p.len)?);
    let write = (p.dst, p.dst.checked_add(p.len)?);
    Some(DependencyProducer {
        at,
        read,
        write,
        source: p.profile_source(),
        destination_shadow: std::sync::Arc::as_ptr(&p.shadow) as usize,
        flight_source_overlap: dependency_overlap(written, read),
        flight_destination_overlap: dependency_overlap(written, write),
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DependencySample {
    pub(super) attempt_id: u64,
    pub(super) why: usize,
    pub(super) decision: &'static str,
    pub(super) blocked_access: &'static str,
    pub(super) consumer: Option<DependencyConsumer>,
    pub(super) producer: Option<DependencyProducer>,
    pub(super) producer_relation: &'static str,
    pub(super) producer_metadata_truncated: bool,
    pub(super) prior_flight_range: Option<(usize, usize)>,
    pub(super) wait_path: &'static str,
    pub(super) wait_call_us: u64,
    pub(super) queue_fence_object: usize,
    pub(super) queue_fence_before: u64,
    pub(super) queue_fence_after: u64,
    pub(super) finished_flight_before: u64,
    pub(super) finished_flight_after: u64,
}

pub(super) struct DependencyDetail {
    pub(super) sample: DependencySample,
    pub(super) readers: [Option<DependencyProducer>; DEPENDENCY_PRODUCER_LIMIT],
    pub(super) readers_used: usize,
}

pub(super) static DEPENDENCY_WORK: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
// Actual waits, stored samples, metadata-limit misses, store-lock misses,
// full-window misses, metadata attempts that found no actual wait.
pub(super) static DEPENDENCY_COUNTS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub(super) static DEPENDENCY_SAMPLES: Mutex<[Option<DependencySample>; DEPENDENCY_SAMPLE_LIMIT]> =
    Mutex::new([None; DEPENDENCY_SAMPLE_LIMIT]);

pub(super) struct DependencyWait {
    pub(super) on: bool,
    pub(super) attempted: bool,
    pub(super) detail: Option<Box<DependencyDetail>>,
}

impl DependencyWait {
    pub(super) fn new() -> Self {
        Self {
            on: crate::prep_profile::enabled(),
            attempted: false,
            detail: None,
        }
    }

    pub(super) fn detail(&mut self) -> Option<&mut DependencyDetail> {
        if !self.on {
            return None;
        }
        if !self.attempted {
            self.attempted = true;
            if DEPENDENCY_WORK
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    (n < DEPENDENCY_SAMPLE_LIMIT as u64).then_some(n + 1)
                })
                .is_err()
            {
                DEPENDENCY_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            self.detail = Some(Box::new(DependencyDetail {
                sample: DependencySample {
                    attempt_id: dependency_attempt(),
                    why: 0,
                    decision: "none",
                    blocked_access: "none",
                    consumer: None,
                    producer: None,
                    producer_relation: "unavailable",
                    producer_metadata_truncated: false,
                    prior_flight_range: None,
                    wait_path: "none",
                    wait_call_us: 0,
                    queue_fence_object: 0,
                    queue_fence_before: 0,
                    queue_fence_after: 0,
                    finished_flight_before: 0,
                    finished_flight_after: 0,
                },
                readers: [None; DEPENDENCY_PRODUCER_LIMIT],
                readers_used: 0,
            }));
        }
        self.detail.as_deref_mut()
    }

    pub(super) fn for_readers(
        &mut self,
        at: DependencyLocation,
        p: &place::Placed,
        written: &[(usize, usize)],
    ) {
        let Some(detail) = self.detail() else {
            return;
        };
        if detail.readers_used == DEPENDENCY_PRODUCER_LIMIT {
            detail.sample.producer_metadata_truncated = true;
            return;
        }
        detail.readers[detail.readers_used] = dependency_producer(at, p, written);
        detail.readers_used += 1;
    }

    pub(super) fn direct(
        &mut self,
        at: DependencyLocation,
        step: &Step,
        prefix: &[Step],
        read: (usize, usize),
        blocked: (usize, usize),
        access: &'static str,
        decision: &'static str,
        written: &[(usize, usize)],
    ) {
        let Some(detail) = self.detail() else {
            return;
        };
        detail.sample.decision = decision;
        detail.sample.blocked_access = access;
        detail.sample.consumer = Some(dependency_consumer(at, step, read));
        detail.sample.prior_flight_range = dependency_overlap(written, blocked);
        if let Step::Placed(p) = step {
            detail.sample.producer = dependency_producer(at, p, written);
            detail.sample.producer_relation = "consumer_is_placed_upload";
            return;
        }
        // Context, not proof that this producer caused the wait. The
        // blocking predicate above named prior-flight writes. Inspect only
        // the nearest bounded prefix of this execution occurrence.
        detail.sample.producer_metadata_truncated |= prefix.len() > DEPENDENCY_PREFIX_LIMIT;
        for (i, earlier) in prefix
            .iter()
            .enumerate()
            .rev()
            .take(DEPENDENCY_PREFIX_LIMIT)
        {
            let Step::Placed(p) = earlier else {
                continue;
            };
            let Some(end) = p.dst.checked_add(p.len) else {
                continue;
            };
            if p.dst < read.1 && read.0 < end {
                let producer_at = DependencyLocation {
                    deferred_index: i,
                    ..at
                };
                detail.sample.producer = dependency_producer(producer_at, p, written);
                detail.sample.producer_relation = "preceding_overlap_context_same_run";
                break;
            }
        }
    }

    pub(super) fn reader(&mut self, at: DependencyLocation, step: &Step, read: (usize, usize)) {
        let Some(detail) = self.detail.as_deref_mut() else {
            return;
        };
        detail.sample.decision = "placed_for_readers";
        detail.sample.blocked_access = "read_of_placed_destination";
        detail.sample.consumer = Some(dependency_consumer(at, step, read));
        // The real read_by traversal supplied this first matching consumer.
        // All-run semantics allow the producer to follow that consumer.
        detail.sample.producer = detail.readers[..detail.readers_used]
            .iter()
            .flatten()
            .find(|p| p.write.0 < read.1 && read.0 < p.write.1)
            .copied();
        if let Some(producer) = detail.sample.producer {
            detail.sample.producer_relation = "matching_for_readers_destination_all_runs";
            detail.sample.prior_flight_range = producer
                .flight_source_overlap
                .or(producer.flight_destination_overlap);
        }
    }

    pub(super) fn copied_read(&mut self) {
        if let Some(detail) = self.detail() {
            // This separate original predicate returned true. Its exact
            // consumer is not supplied here, so it remains unavailable.
            detail.sample.decision = "card_steps_copied_read";
            detail.sample.blocked_access = "copied_read_predicate";
        }
    }

    pub(super) fn begin_wait(
        &mut self,
        why: usize,
        relay: bool,
        queue_fence: u64,
        fence: &ID3D12Fence,
    ) -> Option<std::time::Instant> {
        if self.on {
            DEPENDENCY_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        let detail = self.detail.as_deref_mut()?;
        detail.sample.why = why;
        detail.sample.wait_path = if relay { "relay_wait" } else { "settle" };
        // Interface identity only; as_raw does not call the device or fence.
        detail.sample.queue_fence_object = fence.as_raw() as usize;
        detail.sample.queue_fence_before = queue_fence;
        detail.sample.finished_flight_before = FINISHED.load(Ordering::Acquire);
        Some(std::time::Instant::now())
    }

    pub(super) fn end_wait(&mut self, began: Option<std::time::Instant>, queue_fence: u64) {
        let (Some(began), Some(mut detail)) = (began, self.detail.take()) else {
            return;
        };
        detail.sample.wait_call_us = began.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        detail.sample.queue_fence_after = queue_fence;
        detail.sample.finished_flight_after = FINISHED.load(Ordering::Acquire);
        match DEPENDENCY_SAMPLES.try_lock() {
            Ok(mut samples) => match samples.iter_mut().find(|slot| slot.is_none()) {
                Some(slot) => {
                    *slot = Some(detail.sample);
                    DEPENDENCY_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                }
                None => {
                    DEPENDENCY_COUNTS[4].fetch_add(1, Ordering::Relaxed);
                }
            },
            Err(_) => {
                DEPENDENCY_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl Drop for DependencyWait {
    fn drop(&mut self) {
        if self.detail.is_some() {
            DEPENDENCY_COUNTS[5].fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) fn dependency_wait_line(window_id: u64, frames: f64) {
    if !crate::prep_profile::enabled() {
        return;
    }
    let samples = match DEPENDENCY_SAMPLES.try_lock() {
        Ok(mut samples) => Some(std::mem::replace(
            &mut *samples,
            [None; DEPENDENCY_SAMPLE_LIMIT],
        )),
        Err(_) => None,
    };
    let work = DEPENDENCY_WORK.swap(0, Ordering::Relaxed);
    let n = DEPENDENCY_COUNTS
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed));
    tracing::info!(target: "scarlett_gpu::dependency_wait", window_id, frames,
        actual_wait_calls = n[0], samples_stored = n[1], metadata_attempts = work,
        metadata_limit_misses = n[2], store_lock_misses = n[3], store_full_misses = n[4],
        metadata_without_wait = n[5], drain_lock_missed = samples.is_none(),
        sample_limit = DEPENDENCY_SAMPLE_LIMIT, producer_limit = DEPENDENCY_PRODUCER_LIMIT,
        prefix_step_limit = DEPENDENCY_PREFIX_LIMIT,
        "actual dependency waits: independent counters; bounded CPU metadata may carry across report boundaries");
    for sample in samples.into_iter().flatten().flatten() {
        tracing::info!(target: "scarlett_gpu::dependency_wait", window_id, frames, sample = ?sample,
            "initial dependency decision and returned wait call: CPU wall time, not GPU execution time");
    }
}

/// The count=true decision with an observer. The ordinary blocked_by below
/// remains the exact path for join checks, polls and profiling-off calls.
/// Each original predicate and blame call occurs once in the same order.
pub(super) fn blocked_by_observed(
    written: &[(usize, usize)],
    runs: &[&HostList],
    trace: &mut DependencyWait,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for (run_index, list) in runs.iter().enumerate() {
        let deferred = list.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(read) = copy_blocked(written, dst, src, len) {
                        LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        if read {
                            blame("a buffer copy's source", written, src, len);
                        } else {
                            blame("a buffer copy's destination", written, dst, len);
                        }
                        trace.direct(
                            DependencyLocation::new(run_index, list, i),
                            step,
                            &deferred.copies[..i],
                            (src, src + len),
                            if read {
                                (src, src + len)
                            } else {
                                (dst, dst + len)
                            },
                            if read { "source" } else { "destination" },
                            "copy_blocked",
                            written,
                        );
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if read_blocked(written, src, len) {
                        LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        blame("a fill of upload memory", written, src, len);
                        trace.direct(
                            DependencyLocation::new(run_index, list, i),
                            step,
                            &deferred.copies[..i],
                            (src, src + len),
                            (src, src + len),
                            "source",
                            "fill_read_blocked",
                            written,
                        );
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging, ..) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        blame("a texture", written, at, len);
                        trace.direct(
                            DependencyLocation::new(run_index, list, i),
                            step,
                            &deferred.copies[..i],
                            (at, at + len),
                            (at, at + len),
                            "source",
                            "texture_read_blocked",
                            written,
                        );
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        blame("a movie plane", written, at, len);
                        trace.direct(
                            DependencyLocation::new(run_index, list, i),
                            step,
                            &deferred.copies[..i],
                            (at, at.saturating_add(len)),
                            (at, at.saturating_add(len)),
                            "source",
                            "plane_read_blocked",
                            written,
                        );
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => {
                    trace.direct(
                        DependencyLocation::new(run_index, list, i),
                        step,
                        &deferred.copies[..i],
                        (0, 0),
                        (0, 0),
                        "opaque_host_step",
                        "run_step",
                        written,
                    );
                    return Some(WHY_RUN);
                }
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => {
                        placed.push((p.dst, p.dst + p.len));
                        trace.for_readers(DependencyLocation::new(run_index, list, i), p, written);
                    }
                    place::Waits::Yes => {
                        LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        blame("a buffer copy at its place", written, p.src, p.len);
                        trace.direct(
                            DependencyLocation::new(run_index, list, i),
                            step,
                            &deferred.copies[..i],
                            (p.src, p.src + p.len),
                            (p.src, p.src + p.len),
                            "source",
                            "placed_upload_source",
                            written,
                        );
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty()
        && place::read_by_observed(runs, placed, |run_index, list, i, step, read| {
            trace.reader(DependencyLocation::new(run_index, list, i), step, read);
        }))
    .then_some(WHY_READ)
}
