//! Opt-in CPU measurements for recording and submission preparation.
//!
//! `SCARLETT_PREP_PROFILE=1` in a diagnostics build enables only CPU clocks
//! and counters. It does not enable GPU queries, change budgets, or wait.
//! Scopes are inclusive wall durations of completed calls, summed across
//! threads. Nested scopes and worker scopes therefore must not be added,
//! or treated as a partition of a guest frame. A scope crossing a report
//! boundary is assigned to the report in which it completes. Counter and
//! scope drains are independent, as in the existing performance footer.
//!
//! `SubmitPrepareNet` is observed from the existing submission measurement,
//! after subtracting its explicitly tracked settle duration. Other scopes
//! do not subtract waits. `Scratch*` scopes can be called while recording or
//! submitting; their caller determines the phase. Requested indirect record
//! ceilings and commands recorded here are not GPU work admitted by the
//! clamp's budget; the existing GPU budget diagnostics report refusals.
//! Scratch reservation bytes count successful chunk acquisitions (including
//! pool reuse) or allocations, not net memory residency. Submission copy
//! scopes include the preceding fill/refresh flush required by that copy.
//! texture_flush_wall covers Batch::refresh_textures only. The front refresh
//! path mixes buffer and texture workers inside refresh_flush; use the
//! existing texture_stage refresh_total for summed texture worker time.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

macro_rules! scopes {
    ($($variant:ident => ($name:literal, $phase:literal)),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(crate) enum Scope { $($variant),+ }
        const SCOPES: &[(&str, &str)] = &[$(($name, $phase)),+];
    };
}

scopes! {
    RecordTables => ("tables", "record"),
    RecordTableDirect => ("table_direct_entries", "record"),
    RecordTableHash => ("table_hash", "record"),
    RecordTableCacheRefresh => ("table_cache_refresh", "record"),
    RecordTableRebuild => ("table_rebuild", "record"),
    RecordTableScratchBatch => ("table_scratch_batch", "record"),
    RecordDescriptorAllocate => ("descriptor_allocate", "record"),
    RecordDescriptorWait => ("descriptor_allocate_wait", "record"),
    RecordIndirect => ("indirect", "record"),
    RecordIndirectRefresh => ("indirect_refresh", "record"),
    RecordIndirectSetup => ("indirect_setup", "record"),
    RecordIndirectBind => ("indirect_bind", "record"),
    RecordIndirectBound => ("indirect_bound", "record"),
    RecordIndirectBoundAhead => ("indirect_bound_ahead", "record"),
    RecordIndirectClamp => ("indirect_clamp_commands", "record"),
    IndirectClampAcquire => ("indirect_clamp_pso_acquire", "record"),
    IndirectBatchClampAcquire => ("indirect_batch_pso_acquire", "record"),
    IndirectBudgetAcquire => ("indirect_budget_acquire", "record"),
    IndirectInputResolve => ("indirect_input_resolve", "record"),
    IndirectOutputValidate => ("indirect_output_validate", "record"),
    IndirectStateLookup => ("indirect_state_lookup", "record"),
    IndirectStatePublish => ("indirect_state_publish", "record"),
    IndirectBudgetMapped => ("indirect_budget_mapped", "record"),
    IndirectBudgetCard => ("indirect_budget_card", "record"),
    IndirectBudgetLock => ("indirect_budget_lock", "record"),
    IndirectBudgetZero => ("indirect_budget_zero", "record"),
    IndirectScratchLock => ("indirect_scratch_lock", "caller"),
    IndirectScratchGrow => ("indirect_scratch_grow", "caller"),
    IndirectScratchRetire => ("indirect_scratch_retire", "caller"),
    IndirectBatchLock => ("indirect_batch_lock", "caller"),
    IndirectBatchGrow => ("indirect_batch_grow", "caller"),
    IndirectBatchSources => ("indirect_batch_sources", "record"),
    IndirectBatchSourcesLock => ("indirect_batch_sources_lock", "record"),
    IndirectBatchTableUpload => ("indirect_batch_table_upload", "record"),
    IndirectBatchSourceResolve => ("indirect_batch_source_resolve", "record"),
    IndirectBatchRecord => ("indirect_batch_record", "record"),
    IndirectBatchPlace => ("indirect_batch_place", "record"),
    IndirectSourceLookup => ("indirect_source_lookup", "record"),
    IndirectSignatureAcquire => ("indirect_signature_acquire", "record"),
    IndirectSignatureRegistry => ("indirect_signature_registry", "record"),
    IndirectSignatureCreate => ("indirect_signature_create", "record"),
    IndirectNativeRecord => ("indirect_native_record", "record"),
    IndirectFinalize => ("indirect_finalize", "record"),
    BindEarlyTextures => ("bind_early_textures", "record"),
    BindHeaps => ("bind_heaps", "record"),
    BindPipelineState => ("bind_pipeline_state", "record"),
    BindShaderTables => ("bind_shader_tables", "record"),
    BindUserConstants => ("bind_user_constants", "record"),
    BindRootViews => ("bind_root_views", "record"),
    BindRootUavs => ("bind_root_uavs", "record"),
    BindVertexInputs => ("bind_vertex_inputs", "record"),
    BindIndexInput => ("bind_index_input", "record"),
    BindTargets => ("bind_targets", "record"),
    ReadbackGrow => ("readback_grow", "retirement"),
    UploadAllocation => ("upload_allocation", "caller"),
    UploadCreate => ("upload_create", "caller"),
    UploadResident => ("upload_resident", "caller"),
    UploadMap => ("upload_map", "caller"),
    UploadRecovery => ("upload_recovery", "caller"),
    ScratchLockWait => ("scratch_lock_wait", "caller"),
    ScratchChunkAcquire => ("scratch_chunk_acquire", "caller"),
    RecordIndirectBatchOpen => ("indirect_batch_open", "record"),
    ScratchAllocate => ("scratch_allocate", "caller"),
    IndirectScratchAllocate => ("indirect_scratch_allocate", "caller"),
    IndirectBatchAllocate => ("indirect_batch_allocate", "caller"),
    SubmitPrepareNet => ("prepare_net", "submit"),
    BackScan => ("back_scan", "retirement"),
    BackScanCollect => ("back_scan_collect", "retirement"),
    SubmitWatch => ("watch", "submit"),
    SubmitSteps => ("steps", "submit"),
    SubmitSnapshots => ("snapshots", "submit"),
    SubmitCard => ("card", "submit"),
    SubmitHeaps => ("heaps", "submit"),
    SubmitHeapBegin => ("submit_heap_begin", "submit"),
    SubmitHeapJoin => ("submit_heap_join", "submit"),
    SubmitHeapWaitingViews => ("submit_heap_waiting_views", "submit"),
    SubmitLockAcquire => ("submit_lock_acquire", "submit"),
    SubmitLockHold => ("submit_lock_hold", "submit"),
    DispatchPlan => ("dispatch_plan_exclusive", "submit"),
    HeapWorkerRound => ("heap_worker_round", "worker"),
    SubmitSettled => ("settled", "submit"),
    SubmitRunDeferred => ("run_deferred", "submit"),
    SubmitCopy => ("copy_with_flush", "submit"),
    SubmitFill => ("fill", "submit"),
    SubmitTextures => ("texture_flush_wall", "submit"),
    SubmitRefresh => ("refresh_flush", "submit"),
    RefreshKnown => ("refresh_known_check", "submit"),
    RefreshAhead => ("refresh_watch_ahead", "submit"),
    RefreshWorkers => ("refresh_worker_wall", "submit"),
    RefreshShadow => ("refresh_shadow_worker", "worker"),
    RefreshTexture => ("refresh_texture_worker", "worker"),
    RefreshWatch => ("shadow_write_watch", "worker"),
    RefreshStale => ("shadow_stale_copy", "worker"),
    RefreshWhole => ("shadow_whole_copy", "worker"),
    RefreshParallel => ("shadow_parallel_copy_wall", "worker"),
    SubmitPlacedPrepare => ("placed_prepare", "submit"),
}

macro_rules! counters {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(crate) enum Counter { $($variant),+ }
        const COUNTERS: &[&str] = &[$($name),+];
    };
}

counters! {
    TableGroups => "table_groups",
    TableDirectEntries => "table_direct_entries",
    TableHashSlots => "table_hash_slots",
    TableCacheHits => "table_cache_hits",
    TableReadyHits => "table_ready_hits",
    TableCacheMisses => "table_cache_misses",
    TableRebuilds => "table_rebuilds",
    TableRebuildCbv => "table_rebuild_cbv",
    TableRebuildSingleCbv => "table_rebuild_single_cbv",
    TableCbvAliasHits => "table_cbv_alias_hits",
    TableCbvFastHits => "table_cbv_fast_hits",
    TableCbvAliasProbes => "table_cbv_alias_probes",
    TableDynamicSlotsRequested => "table_dynamic_slots_requested",
    TableDynamicSlotsAllocated => "table_dynamic_slots_allocated",
    TableAllocationRetries => "table_allocation_retries",
    TableAllocationFailures => "table_allocation_failures",
    TableListedHits => "table_listed_hits",
    TableCbvFillsQueued => "table_cbv_fills_queued",
    TableCbvBytesQueued => "table_cbv_bytes_queued",
    TableCbvScratchFailures => "table_cbv_scratch_failures",
    TableScratchBatches => "table_scratch_batches",
    TableScratchBatchSlots => "table_scratch_batch_slots",
    TableScratchBatchBytes => "table_scratch_batch_bytes",
    TableScratchBatchFailures => "table_scratch_batch_failures",
    TableNullViews => "table_null_views",
    TableReplayClears => "table_replay_clears",
    TableReplayEntriesCleared => "table_replay_entries_cleared",
    IndirectAttempts => "indirect_attempts",
    IndirectRequestedMaxRecords => "indirect_requested_max_records",
    IndirectCountBuffers => "indirect_count_buffers",
    IndirectRejectedPipeline => "indirect_rejected_pipeline",
    IndirectRejectedSource => "indirect_rejected_source",
    IndirectRejectedSignature => "indirect_rejected_signature",
    IndirectRejectedMode => "indirect_rejected_mode",
    IndirectRejectedClamp => "indirect_rejected_clamp",
    IndirectRejectedOutput => "indirect_rejected_output",
    IndirectRejectedBind => "indirect_rejected_bind",
    IndirectAlone => "indirect_alone",
    IndirectBatchSelected => "indirect_batch_selected",
    IndirectWindowSelected => "indirect_window_selected",
    IndirectBoundSelected => "indirect_bound_selected",
    IndirectAheadSelected => "indirect_ahead_selected",
    IndirectRecorded => "indirect_recorded",
    IndirectRecordedDraw => "indirect_recorded_draw",
    IndirectRecordedIndexed => "indirect_recorded_indexed",
    IndirectRecordedDispatch => "indirect_recorded_dispatch",
    IndirectRecordedMesh => "indirect_recorded_mesh",
    IndirectRecordedMaxRecords => "indirect_recorded_max_records",
    IndirectBatchHits => "indirect_batch_hits",
    IndirectBatchOpened => "indirect_batch_opened",
    IndirectBatchJobs => "indirect_batch_jobs",
    BatchOpenBadSource => "batch_open_bad_source",
    BatchOpenNoPso => "batch_open_no_pso",
    BatchOpenNoBudget => "batch_open_no_budget",
    BatchOpenNoUpload => "batch_open_no_upload",
    BatchOpenNoScratch => "batch_open_no_scratch",
    BatchCloseDispatch => "batch_close_dispatch",
    EarlyTexturePressureDeferred => "early_texture_pressure_deferred",
    BatchPreservedReadOnly => "batch_preserved_read_only",
    BatchCloseDrawStore => "batch_close_draw_store",
    BatchCloseCopy => "batch_close_copy",
    BatchCloseSync => "batch_close_sync",
    BatchCloseList => "batch_close_list",
    BatchCloseOrder => "batch_close_order",
    BatchCloseOutput => "batch_close_output",
    BatchCloseSourceMiss => "batch_close_source_miss",
    BatchCloseFull => "batch_close_full",
    BatchCloseLayout => "batch_close_layout",
    BatchClosedUniqueJobs => "batch_closed_unique_jobs",
    BatchClosedCount => "batch_closed_count",
    BatchCloseEmpty => "batch_close_empty",
    BatchLayoutFallback => "batch_layout_fallback",
    BatchOpenNoPrior => "batch_open_no_prior",
    ClampRequestedRecords => "clamp_requested_records",
    ClampRequestedBytes => "clamp_requested_bytes",
    ClampRecorded => "clamp_recorded",
    ClampDispatchedGroups => "clamp_dispatched_groups",
    ClampRecordedMaxRecords => "clamp_recorded_max_records",
    ClampRejectedLayout => "clamp_rejected_layout",
    ClampRejectedSpan => "clamp_rejected_span",
    ClampRejectedAddress => "clamp_rejected_address",
    ClampBatchOpened => "clamp_batch_opened",
    ScratchRequestedBytes => "scratch_requested_bytes",
    ScratchReservedBytes => "scratch_reserved_bytes",
    ScratchReused => "scratch_reused",
    ScratchFastPath => "scratch_fast_path",
    ScratchSlowPath => "scratch_slow_path",
    ScratchCasRetries => "scratch_cas_retries",
    ScratchLockContended => "scratch_lock_contended",
    ScratchTlsHits => "scratch_tls_hits",
    ScratchTlsRefills => "scratch_tls_refills",
    ScratchTlsReservedBytes => "scratch_tls_reserved_bytes",
    ScratchTlsServedBytes => "scratch_tls_served_bytes",
    ScratchTlsDiscardedBytes => "scratch_tls_discarded_bytes",
    ScratchTlsGenerationMisses => "scratch_tls_generation_misses",
    ScratchTlsTailReclaimedBytes => "scratch_tls_tail_reclaimed_bytes",
    ScratchTlsTailReclaimMisses => "scratch_tls_tail_reclaim_misses",
    ScratchTlsCompactRefills => "scratch_tls_compact_refills",
    ScratchChunkAcquired => "scratch_chunk_acquired",
    ScratchPoolHits => "scratch_pool_hits",
    ScratchPoolMisses => "scratch_pool_misses",
    ScratchPrewarmCreated => "scratch_prewarm_created",
    ScratchPrewarmBytes => "scratch_prewarm_bytes",
    ScratchPrewarmRejected => "scratch_prewarm_rejected",
    ScratchPrewarmPressureSkips => "scratch_prewarm_pressure_skips",
    ScratchLargeAllocations => "scratch_large_allocations",
    ScratchFailures => "scratch_failures",
    IndirectScratchRequestedBytes => "indirect_scratch_requested_bytes",
    IndirectScratchReuses => "indirect_scratch_reuses",
    IndirectScratchPoolHits => "indirect_scratch_pool_hits",
    IndirectScratchGrows => "indirect_scratch_grows",
    IndirectScratchAllocatedBytes => "indirect_scratch_allocated_bytes",
    IndirectScratchFailures => "indirect_scratch_failures",
    BatchScratchReuses => "batch_scratch_reuses",
    BatchScratchPoolHits => "batch_scratch_pool_hits",
    BatchScratchGrows => "batch_scratch_grows",
    BatchScratchAllocatedBytes => "batch_scratch_allocated_bytes",
    BatchScratchFailures => "batch_scratch_failures",
    BackScanBytes => "back_scan_bytes",
    BackScanJobs => "back_scan_jobs",
    BackScanOrderedJobs => "back_scan_ordered_jobs",
    SubmitCopySteps => "submit_copy_steps",
    SubmitCopyBytes => "submit_copy_bytes",
    SubmitFillSteps => "submit_fill_steps",
    SubmitFillBytes => "submit_fill_bytes",
    SubmitPlacedSteps => "submit_placed_steps",
    SubmitPlacedBytes => "submit_placed_bytes",
    SubmitRefreshSteps => "submit_refresh_steps",
    SubmitRefreshBytes => "submit_refresh_bytes",
    SubmitFillBatches => "submit_fill_batches",
    SubmitFillParallelBatches => "submit_fill_parallel_batches",
}

// As in copystat, fixed per-thread banks avoid one hot global cache line
// shared by all recording threads. Registration and accounting allocate
// nothing, and never take a mutex. More than BANKS threads may share a bank.
const BANKS: usize = 32;
const SCOPE_COUNT: usize = SCOPES.len();
const COUNTER_COUNT: usize = COUNTERS.len();

#[repr(align(64))]
struct Bank<const N: usize>([AtomicU64; N]);

// Three values per scope: completed calls, summed nanoseconds, maximum ns.
static TIMES: [Bank<{ SCOPE_COUNT * 3 }>; BANKS] =
    [const { Bank([const { AtomicU64::new(0) }; SCOPE_COUNT * 3]) }; BANKS];
static COUNTS: [Bank<COUNTER_COUNT>; BANKS] =
    [const { Bank([const { AtomicU64::new(0) }; COUNTER_COUNT]) }; BANKS];

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_PREP_PROFILE", false))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

#[inline]
fn bank() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    MINE.try_with(|mine| {
        if mine.get() == usize::MAX {
            mine.set(NEXT.fetch_add(1, Relaxed) % BANKS);
        }
        mine.get()
    })
    .unwrap_or(0)
}

/// Cache the opt-in and thread bank once for a descriptor or command loop.
#[derive(Clone, Copy)]
pub(crate) struct Counters(Option<usize>);

#[inline]
pub(crate) fn counters() -> Counters {
    Counters(enabled().then(bank))
}

impl Counters {
    #[inline]
    pub(crate) fn add(self, counter: Counter, value: u64) {
        if let Some(bank) = self.0 {
            COUNTS[bank].0[counter as usize].fetch_add(value, Relaxed);
        }
    }

    #[inline]
    pub(crate) fn span(self, scope: Scope) -> Span {
        Span {
            scope,
            started: self.0.map(|bank| (Instant::now(), bank)),
        }
    }
}

#[inline]
pub(crate) fn add(counter: Counter, value: u64) {
    counters().add(counter, value);
}

#[cfg(test)]
pub(crate) fn test_scope_calls(scope: Scope) -> u64 {
    TIMES
        .iter()
        .map(|bank| bank.0[scope as usize * 3].load(Relaxed))
        .sum()
}
#[cfg(test)]
pub(crate) fn test_count(counter: Counter) -> u64 {
    COUNTS
        .iter()
        .map(|bank| bank.0[counter as usize].load(Relaxed))
        .sum()
}

fn account(scope: Scope, duration: Duration, bank: usize) {
    let at = scope as usize * 3;
    let ns = duration.as_nanos().min(u128::from(u64::MAX)) as u64;
    TIMES[bank].0[at].fetch_add(1, Relaxed);
    TIMES[bank].0[at + 1].fetch_add(ns, Relaxed);
    TIMES[bank].0[at + 2].fetch_max(ns, Relaxed);
    crate::slow_profile::record("prep", SCOPES[scope as usize].0, duration, 0, "unknown");
}

/// Observe an already computed duration without introducing another clock.
#[inline]
pub(crate) fn observe(scope: Scope, duration: Duration) {
    if enabled() {
        account(scope, duration, bank());
    }
}

#[must_use]
pub(crate) struct Span {
    scope: Scope,
    started: Option<(Instant, usize)>,
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((started, bank)) = self.started {
            account(self.scope, started.elapsed(), bank);
        }
    }
}

#[inline]
pub(crate) fn span(scope: Scope) -> Span {
    counters().span(scope)
}

/// One bounded aggregate event at the same boundary as frame_budget.
/// Durations are raw completed-call totals, with guest frames only a rate
/// denominator. These are not per-present latency percentiles or GPU time.
pub(crate) fn line(window_id: u64, frames: f64, elapsed_ms: f64) {
    if !enabled() || frames <= 0.0 {
        return;
    }
    let mut scopes = Vec::with_capacity(SCOPE_COUNT);
    for (i, &(name, phase)) in SCOPES.iter().enumerate() {
        let (mut calls, mut ns, mut max_ns) = (0u64, 0u64, 0u64);
        for bank in &TIMES {
            calls = calls.saturating_add(bank.0[i * 3].swap(0, Relaxed));
            ns = ns.saturating_add(bank.0[i * 3 + 1].swap(0, Relaxed));
            max_ns = max_ns.max(bank.0[i * 3 + 2].swap(0, Relaxed));
        }
        if calls != 0 || ns != 0 || max_ns != 0 {
            scopes.push((
                name,
                phase,
                calls,
                ns / 1_000,
                max_ns / 1_000,
                ns as f64 / 1_000_000.0 / frames,
            ));
        }
    }
    let mut counts = Vec::with_capacity(COUNTER_COUNT);
    for (i, &name) in COUNTERS.iter().enumerate() {
        let value = COUNTS.iter().fold(0u64, |sum, bank| {
            sum.saturating_add(bank.0[i].swap(0, Relaxed))
        });
        if value != 0 {
            counts.push((name, value));
        }
    }
    tracing::info!(target: "scarlett_gpu::prep_profile", window_id, frames, elapsed_ms,
        clock = "CPU Instant wall; inclusive; summed across threads; independent drains",
        scope_columns = "name,phase,completed_calls,total_us,max_call_us,ms_per_guest_frame",
        scopes = ?scopes, counters = ?counts,
        "cpu preparation profile");
}
