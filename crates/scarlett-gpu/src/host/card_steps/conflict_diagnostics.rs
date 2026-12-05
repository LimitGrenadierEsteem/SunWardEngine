//! conflict diagnostics.
use super::*;

// CPU-only conflict metadata: no native lookup, retained resources or GPU reads.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) const CONFLICT_SAMPLE_LIMIT: usize = 4;

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConflictKind {
    Fill,
    Copy,
}

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConflictStep {
    pub(super) does_index: usize,
    // Object identity, not execution occurrence: runs may name it twice.
    pub(super) host_list: usize,
    pub(super) deferred_index: usize,
}

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConflictProvenance {
    pub(super) placed_run_index: usize,
    pub(super) selected_run_index: usize,
    pub(super) placed_epoch: u64,
    pub(super) selected_epoch: u64,
    pub(super) placed_source: &'static str,
    pub(super) placed_destination_shadow: usize,
    pub(super) selected_fill_target: &'static str,
    pub(super) selected_fill_heap: usize,
    pub(super) selected_fill_slot: u32,
}

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConflictSample {
    pub(super) submit_attempt: u64,
    pub(super) provenance: Option<ConflictProvenance>,
    pub(super) placed: ConflictStep,
    pub(super) selected: ConflictStep,
    pub(super) kind: ConflictKind,
    pub(super) asked: bool,
    pub(super) placed_read: (usize, usize),
    pub(super) placed_write: (usize, usize),
    pub(super) selected_read: (usize, usize),
    pub(super) selected_write: Option<(usize, usize)>,
}

#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn conflict_sample(
    does: &[Does],
    steps: &[(usize, usize)],
    (p, i): (usize, usize),
) -> Option<ConflictSample> {
    if p >= i {
        return None;
    }
    let Does::Placed { src, dst, len } = *does.get(p)? else {
        return None;
    };
    let placed_read = (src, src.checked_add(len)?);
    let placed_write = (dst, dst.checked_add(len)?);
    let (kind, asked, selected_read, selected_write) = match *does.get(i)? {
        Does::Fill {
            src, len, asked, ..
        } => (
            ConflictKind::Fill,
            asked,
            (src, src.checked_add(len)?),
            None,
        ),
        Does::Copy {
            src,
            dst,
            len,
            asked,
        } => (
            ConflictKind::Copy,
            asked,
            (src, src.checked_add(len)?),
            Some((dst, dst.checked_add(len)?)),
        ),
        _ => return None,
    };
    if !meet(selected_read, placed_write)
        && !selected_write
            .is_some_and(|w| w.0 < w.1 && (meet(w, placed_write) || meet(w, placed_read)))
    {
        return None;
    }
    let mapped = |index| {
        let &(host_list, deferred_index) = steps.get(index)?;
        Some(ConflictStep {
            does_index: index,
            host_list,
            deferred_index,
        })
    };
    Some(ConflictSample {
        submit_attempt: 0,
        provenance: None,
        placed: mapped(p)?,
        selected: mapped(i)?,
        kind,
        asked,
        placed_read,
        placed_write,
        selected_read,
        selected_write,
    })
}

// Extra identity/provenance inspection is capped independently of the
// planner's own traversal. It follows does_of's filtering, so a HostList
// appearing twice gets two run occurrences, without changing planner data.
#[cfg(feature = "diagnostics")]
pub(super) fn conflict_provenance(
    runs: &[&HostList],
    sample: &ConflictSample,
) -> Option<ConflictProvenance> {
    const MAX_RUNS: usize = 256;
    const MAX_STEPS: usize = 16_384;
    let (mut ordinal, mut inspected) = (0usize, 0usize);
    let (mut placed, mut selected) = (None, None);
    for (run_index, list) in runs.iter().enumerate().take(MAX_RUNS) {
        // Optional second-pass metadata must not create a profiler wait.
        let deferred = list.deferred.try_lock().ok()?;
        for (i, step) in deferred.copies.iter().enumerate() {
            if inspected == MAX_STEPS {
                return None;
            }
            inspected += 1;
            match step {
                Step::GpuWrite(..) => continue,
                Step::Host(_, (from, to)) if from >= to => continue,
                _ => {}
            }
            if ordinal == sample.placed.does_index {
                if sample.placed.host_list != std::ptr::from_ref::<HostList>(list) as usize
                    || sample.placed.deferred_index != i
                {
                    return None;
                }
                let Step::Placed(p) = step else {
                    return None;
                };
                if (p.src, p.src.checked_add(p.len)?) != sample.placed_read
                    || (p.dst, p.dst.checked_add(p.len)?) != sample.placed_write
                {
                    return None;
                }
                placed = Some((
                    run_index,
                    list.epoch(),
                    p.profile_source(),
                    Arc::as_ptr(&p.shadow) as usize,
                ));
            }
            if ordinal == sample.selected.does_index {
                if sample.selected.host_list != std::ptr::from_ref::<HostList>(list) as usize
                    || sample.selected.deferred_index != i
                {
                    return None;
                }
                let (target, heap, slot) = match step {
                    Step::Fill(_, src, len, to)
                        if sample.kind == ConflictKind::Fill
                            && (*src, src.checked_add(*len)?) == sample.selected_read =>
                    {
                        match to {
                            Some(FillTo::Slot(heap, slot)) => ("descriptor_slot", *heap, *slot),
                            Some(FillTo::Buffer(_)) => ("buffer", 0, 0),
                            None => ("untyped_upload", 0, 0),
                        }
                    }
                    Step::Copy(dst, src, len)
                        if sample.kind == ConflictKind::Copy
                            && (*src, src.checked_add(*len)?) == sample.selected_read
                            && Some((*dst, dst.checked_add(*len)?)) == sample.selected_write =>
                    {
                        ("not_a_fill", 0, 0)
                    }
                    _ => return None,
                };
                selected = Some((run_index, list.epoch(), target, heap, slot));
            }
            ordinal += 1;
            if let (
                Some((placed_run_index, placed_epoch, placed_source, placed_destination_shadow)),
                Some((
                    selected_run_index,
                    selected_epoch,
                    selected_fill_target,
                    selected_fill_heap,
                    selected_fill_slot,
                )),
            ) = (placed, selected)
            {
                return Some(ConflictProvenance {
                    placed_run_index,
                    selected_run_index,
                    placed_epoch,
                    selected_epoch,
                    placed_source,
                    placed_destination_shadow,
                    selected_fill_target,
                    selected_fill_heap,
                    selected_fill_slot,
                });
            }
        }
    }
    None
}

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConflictCapture {
    Sampled,
    LockUnavailable,
    Limit,
    MetadataUnavailable,
}

#[cfg(any(test, feature = "diagnostics"))]
pub(super) struct ConflictWindow {
    pub(super) attempts: usize,
    pub(super) samples: [Option<ConflictSample>; CONFLICT_SAMPLE_LIMIT],
}

#[cfg(any(test, feature = "diagnostics"))]
impl ConflictWindow {
    pub(super) const fn new() -> Self {
        Self {
            attempts: 0,
            samples: [None; CONFLICT_SAMPLE_LIMIT],
        }
    }

    pub(super) fn capture(
        &mut self,
        make: impl FnOnce() -> Option<ConflictSample>,
    ) -> ConflictCapture {
        if self.attempts == CONFLICT_SAMPLE_LIMIT {
            return ConflictCapture::Limit;
        }
        let at = self.attempts;
        self.attempts += 1; // Missing metadata also consumes the bounded work allowance.
        self.samples[at] = make();
        if self.samples[at].is_some() {
            ConflictCapture::Sampled
        } else {
            ConflictCapture::MetadataUnavailable
        }
    }

    pub(super) fn take(&mut self) -> [Option<ConflictSample>; CONFLICT_SAMPLE_LIMIT] {
        self.attempts = 0;
        std::mem::replace(&mut self.samples, [None; CONFLICT_SAMPLE_LIMIT])
    }
}

#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn capture_conflict(
    window: &std::sync::Mutex<ConflictWindow>,
    make: impl FnOnce() -> Option<ConflictSample>,
) -> ConflictCapture {
    match window.try_lock() {
        Ok(mut window) => window.capture(make),
        Err(_) => ConflictCapture::LockUnavailable,
    }
}

/// Default off. The only capture call is an actual FRONT ordered-retry
/// BEHIND_PLACED failure; enabling it changes no plan, wait or GPU command.
#[cfg(feature = "diagnostics")]
pub(super) fn conflict_profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::prep_profile::enabled()
        || *ON.get_or_init(|| {
            scarlett_core::logging::profile_enabled("SCARLETT_CARD_STEPS_CONFLICT_PROFILE", true)
        })
}

#[cfg(feature = "diagnostics")]
pub(super) static CONFLICT_SAMPLES: Mutex<ConflictWindow> = Mutex::new(ConflictWindow::new());
// Seen, captured, lock-unavailable, limit, metadata-unavailable, drain-lock misses.
// Independently swapped: these are not a conserved per-report partition.
#[cfg(feature = "diagnostics")]
pub(super) static CONFLICT_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[cfg(feature = "diagnostics")]
pub(super) fn note_conflict(
    does: &[Does],
    steps: &[(usize, usize)],
    runs: &[&HostList],
    pair: (usize, usize),
) {
    if !conflict_profile() {
        return;
    }
    CONFLICT_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let result = capture_conflict(&CONFLICT_SAMPLES, || {
        let mut sample = conflict_sample(does, steps, pair)?;
        sample.submit_attempt = dependency_attempt();
        sample.provenance = conflict_provenance(runs, &sample);
        Some(sample)
    });
    let counter = match result {
        ConflictCapture::Sampled => 1,
        ConflictCapture::LockUnavailable => 2,
        ConflictCapture::Limit => 3,
        ConflictCapture::MetadataUnavailable => 4,
    };
    CONFLICT_COUNTS[counter].fetch_add(1, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn conflict_line(frames: f64) {
    if !conflict_profile() {
        return;
    }
    let samples = match CONFLICT_SAMPLES.try_lock() {
        Ok(mut window) => Some(window.take()),
        Err(_) => {
            CONFLICT_COUNTS[5].fetch_add(1, Ordering::Relaxed);
            None
        }
    };
    let n = CONFLICT_COUNTS
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed));
    let examples = samples.as_ref().map_or(0, |s| s.iter().flatten().count());
    tracing::info!(
        conflicts_seen = n[0],
        samples_captured = n[1],
        dropped_lock = n[2],
        dropped_limit = n[3],
        dropped_metadata = n[4],
        drain_lock_misses = n[5],
        examples_logged = examples,
        sample_limit = CONFLICT_SAMPLE_LIMIT,
        frames,
        "front-fill retry conflicts (CONFLICT_PROFILE or PREP_PROFILE): planner CPU metadata only; independent counters, samples may carry after a drain miss"
    );
    // Copy the fixed-size window out before logging. No lock is held here.
    for sample in samples.into_iter().flatten().flatten() {
        let write = sample.selected_write.unwrap_or((0, 0));
        tracing::info!(submit_attempt = sample.submit_attempt, provenance = ?sample.provenance,
            provenance_metadata_available = sample.provenance.is_some(),
            provenance_scan_run_limit = 256, provenance_scan_step_limit = 16_384,
            placed_does_index = sample.placed.does_index,
            placed_host_list = sample.placed.host_list, placed_deferred_index = sample.placed.deferred_index,
            selected_does_index = sample.selected.does_index,
            selected_host_list = sample.selected.host_list, selected_deferred_index = sample.selected.deferred_index,
            same_host_list = sample.placed.host_list == sample.selected.host_list,
            selected_kind = match sample.kind { ConflictKind::Fill => "Fill", ConflictKind::Copy => "Copy" },
            selected_asked = sample.asked,
            placed_read_start = sample.placed_read.0, placed_read_end = sample.placed_read.1,
            placed_write_start = sample.placed_write.0, placed_write_end = sample.placed_write.1,
            selected_read_start = sample.selected_read.0, selected_read_end = sample.selected_read.1,
            selected_has_write = sample.selected_write.is_some(), selected_write_start = write.0, selected_write_end = write.1,
            native_ids_available = false, placed_shadow_available = sample.provenance.is_some(),
            execution_occurrences_available = sample.provenance.is_some(),
            "front-fill retry conflict sample: indices and identities describe this sampled CPU plan only");
    }
}
