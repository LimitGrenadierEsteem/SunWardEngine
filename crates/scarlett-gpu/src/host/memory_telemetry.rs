//! memory telemetry.
use super::*;

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
pub(super) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// Every 2 s, from the sweep: the process's working set and commit and the
/// system's commit against its limit, for out-of-memory reports (issue #311).
pub(super) fn log_commit(now: u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 2_000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    let idle_lists = crate::list::idle_lists();
    let staging_capacity = crate::pool::staging_capacity();
    let [free, largest, ranges, fragmented] = crate::pool::staging_fragmentation();
    tracing::info!(free, largest, ranges, fragmented, "staging fragmentation");
    crate::pool::log_lifetimes();
    let (retired_count, retired_eligible, retired_blocked, oldest_submission, retired_unique) =
        retirement::snapshot();
    let address = crate::shadow::address_backing_bytes();
    let shared_failures = crate::residency::shared_failure_totals();
    let shared_recovery = crate::residency::shared_recovery_stats();
    let shared_phases = crate::residency::shared_failure_phases();
    let backpressure = crate::residency::submit_backpressure_stats();
    let streaming = crate::residency::adaptive_streaming_stats();
    let (clean_range_hits, clean_range_bytes) = crate::shadow::clean_range_stats();
    let (fast_clean_hits, fast_clean_bytes, fast_revalidation_misses) =
        crate::shadow::refresh_fast_stats();
    tracing::info!(
        clean_range_hits,
        clean_range_bytes,
        fast_clean_hits,
        fast_clean_bytes,
        fast_revalidation_misses,
        "incremental buffer refresh"
    );
    #[cfg(feature = "diagnostics")]
    {
        let heap = crate::copystat::live_heap_bytes();
        tracing::info!(
            rust_heap_lt4k_mib = heap[0] >> 20,
            rust_heap_lt64k_mib = heap[1] >> 20,
            rust_heap_lt1m_mib = heap[2] >> 20,
            rust_heap_ge1m_mib = heap[3] >> 20,
            rust_heap_total_mib = heap.iter().fold(0u64, |s, &n| s.saturating_add(n)) >> 20,
            "runtime heap census"
        );
    }
    let snapshots = crate::shadow::snapshot_stats();
    tracing::info!(target: "scarlett_gpu::host", fresh = snapshots[0], reused = snapshots[1],
        acquired_capacity_bytes = snapshots[2], active_capacity_bytes = snapshots[3],
        peak_active_capacity_bytes = snapshots[4], recycled_on_drop = crate::shadow::snapshot_recycled(), "shadow_snapshots");
    let cpu_reference = crate::shadow::cpu_reference_stats();
    tracing::info!(target: "scarlett_gpu::host",
        live_owners = cpu_reference[0],
        reserved_bytes = cpu_reference[1],
        committed_bytes = cpu_reference[2],
        created_total = cpu_reference[3],
        release_failures = cpu_reference[4],
        exact_created_total = crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed),
        "native_ownership_compatibility");
    let admission = local_admission_stats();
    tracing::info!(target: "scarlett_gpu::host",
        accepted = admission[0],
        budget_policy_denials = admission[1],
        driver_ooms = admission[2],
        invalid_queries = admission[3],
        "native_local_admission");
    let pointer_exposure = crate::resource::cpu_pointer_exposure_stats();
    tracing::info!(target: "scarlett_gpu::host",
        mapped_guest_objects = pointer_exposure[0],
        guest_map_depth = pointer_exposure[1],
        peak_mapped_guest_objects = pointer_exposure[2],
        guest_maps = pointer_exposure[3],
        guest_unmaps = pointer_exposure[4],
        unpaired_guest_unmaps = pointer_exposure[5],
        guest_objects_released_mapped = pointer_exposure[6],
        invalid_guest_maps = pointer_exposure[7],
        "native_cpu_pointer_exposure");
    let shadow_census = crate::shadow::footprint_census();
    let mirror = crate::shadow::mirror_breakdown();
    tracing::info!(target: "scarlett_gpu::host", registered_shadows = shadow_census[0],
        registered_logical_bytes = shadow_census[1], loose_shadows = shadow_census[2],
        loose_logical_bytes = shadow_census[3], loose_unique_bytes = shadow_census[4],
        exact_shadows = shadow_census[5], exact_logical_bytes = shadow_census[6],
        exact_unheld_logical_bytes = shadow_census[7], exact_retired_count = shadow_census[8],
        exact_retired_logical_bytes = shadow_census[9], card_buffer_span_bytes = mirror[0],
        card_window_span_bytes = mirror[1], mapped_card_window_span_bytes = mirror[2],
        card_before_bytes = mirror[3], cover_reused = crate::shadow::cover_reuse_stats()[0],
        cover_reused_request_logical_bytes = crate::shadow::cover_reuse_stats()[1], "shadow_footprint");
    let (compact_input_on, compact_input) = crate::shadow::compact_input_stats();
    tracing::info!(
        compact_input_on,
        hits = compact_input[0],
        new_requests = compact_input[1],
        normal_grid_requested_bytes = compact_input[2],
        compact_requested_bytes = compact_input[3],
        shared_failures = compact_input[4],
        "compact input windows"
    );
    tracing::info!(
        adaptive_prefetch_samples = streaming[0],
        adaptive_prefetch_limited = streaming[1],
        adaptive_prefetch_base_bytes = streaming[2],
        adaptive_prefetch_ceiling_bytes = streaming[3],
        adaptive_submit = crate::residency::adaptive_submit_enabled(),
        submit_pressure_level = crate::residency::submit_pressure_level(),
        physical_submit_level = crate::residency::physical_submit_pressure_level(),
        flight_limit = crate::residency::adaptive_submit_depth(late_most(),16),
        producer_pressure_waits = backpressure[0],
        producer_pressure_wait_us = backpressure[1],
        flight_pressure_waits = backpressure[2],
        flight_pressure_wait_us = backpressure[3],
        shared_create_failures = shared_phases[0],
        shared_resident_failures = shared_phases[1],
        shared_mapped_failures = shared_phases[2],
        shared_map_failures = shared_phases[3],
        shared_recovery_samples = shared_recovery[0],
        shared_proactive_trim_mib = shared_recovery[1] >> 20,
        shared_emergency_trim_mib = shared_recovery[2] >> 20,
        shared_recovery_retries = shared_recovery[3],
        shared_recovery_successes = shared_recovery[4],
        shared_allocation_failures = shared_failures[0],
        shared_failed_requested_mib = shared_failures[1] >> 20,
        staging_commit_deferrals = crate::residency::upload_commit_deferrals(),
        unpublished_reserve_rollbacks = crate::upload::rolled_back(),
        small_arena_attempts = crate::memory::arena_stats()[0],
        arena_allocated_mib = crate::memory::arena_stats()[1] >> 20,
        arena_prefill_deferrals = crate::memory::arena_stats()[2],
        address_local_live_mib = address[0] >> 20,
        address_shared_fallback_mib = address[1] >> 20,
        working_set_mib = c.WorkingSetSize >> 20,
        commit_mib = c.PagefileUsage >> 20,
        system_commit_mib = m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile) >> 20,
        system_commit_limit_mib = m.ullTotalPageFile >> 20,
        physical_free_mib = m.ullAvailPhys >> 20,
        spare_scratch_mib = ALIVE[4].load(Ordering::Relaxed) >> 20,
        idle_lists,
        native_upload_created = crate::native_memory::stats()[0],
        native_upload_released = crate::native_memory::stats()[1],
        native_upload_live_mib = crate::native_memory::stats()[2] >> 20,
        shared_budget_pressure = crate::residency::shared_tight(),
        shared_budget_headroom_mib = crate::residency::shared_headroom() >> 20,
        native_staging_reused = crate::pool::native_reused(),
        staging_pool_capacity_mib = staging_capacity[0] >> 20,
        staging_pool_growth_mib = ?crate::pool::staging_growth().map(|bytes|bytes>>20),
        staging_soft_trim_sweeps = crate::pool::staging_trim_sweeps(),
        staging_pool_free_mib = staging_capacity[1] >> 20,
        staging_pool_cooling_mib = staging_capacity[2] >> 20,
        staging_pool_held_mib = staging_capacity[3] >> 20,
        staging_time_quarantine_mib = staging_capacity[4] >> 20,
        staging_fence_pending_mib = staging_capacity[5] >> 20,
        staging_timed_returns = crate::pool::staging_returns()[0],
        staging_fenced_returns = crate::pool::staging_returns()[1],
        staging_fence_reuse = crate::pool::fence_reuse_enabled(),
        staging_ahead_fence_reuse = crate::pool::ahead_fence_reuse_enabled(),
        staging_ahead_fenced_returns = crate::pool::ahead_fenced_returns(),
        staging_mixed_fence_reuse = crate::pool::mixed_staging_reuse_enabled(),
        staging_graphics_fenced_returns = crate::pool::graphics_fenced_returns(),
        staging_exact_fence_reuse = crate::pool::exact_staging_reuse_enabled(),
        staging_exact_fenced_returns = crate::pool::exact_staging_returns(),
        staging_exact_flight_stats = ?crate::fence_ownership::staging_stats(),
        staging_return_bytes = ?crate::pool::staging_return_bytes(),
        staging_ownership_stats = ?crate::pool::staging_ownership_stats(),
        staging_attribution_stats = ?crate::pool::staging_attribution_stats(),
        staging_ownership_validation = ?crate::pool::staging_ownership_validation(),
        staging_timed_bits_bytes = ?crate::pool::staging_timed_bits(),
        upload_ahead = crate::texture::ahead::on(),
        texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
        ahead_credit_bytes = crate::texture::ahead::credit_stats()[0],
        ahead_credit_peak_bytes = crate::texture::ahead::credit_stats()[1],
        ahead_credit_refused = crate::texture::ahead::credit_stats()[2],
        ahead_jobs = crate::texture::ahead::job_credit_stats()[0],
        ahead_jobs_peak = crate::texture::ahead::job_credit_stats()[1],
        ahead_jobs_refused = crate::texture::ahead::job_credit_stats()[2],
        fresh_staging_credit_bytes = crate::residency::fresh_staging_credit_stats()[0],
        fresh_staging_credit_peak_bytes = crate::residency::fresh_staging_credit_stats()[1],
        fresh_staging_credit_refused = crate::residency::fresh_staging_credit_stats()[2],
        buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
        retirement_dedup = retirement_dedup(),
        retired_unique_resource_pending = retired_unique,
        retired_resource_requests = RETIRE_RESOURCE_REQUESTS.load(Ordering::Relaxed),
        retired_generic_requests = RETIRE_GENERIC_REQUESTS.load(Ordering::Relaxed),
        retired_duplicate_refs = RETIRE_DUPLICATES.load(Ordering::Relaxed),
        retired_dropped_total = RETIRE_DROP_STATS[0].load(Ordering::Relaxed),
        retired_drop_us = RETIRE_DROP_STATS[1].load(Ordering::Relaxed),
        retired_drop_max_us = RETIRE_DROP_STATS[2].load(Ordering::Relaxed),
        list_keep_unique = LIST_KEEP_STATS[0].load(Ordering::Relaxed),
        list_keep_duplicates = LIST_KEEP_STATS[1].load(Ordering::Relaxed),
        retired_pending = retired_count,
        retired_eligible,
        retired_blocked_behind_head = retired_blocked,
        retired_oldest_submission = oldest_submission,
        retirement_lag = bury_lag(),
        ordered_retirement = ordered_retirement(),
        retired_immediate_total = RETIREMENTS[0].load(Ordering::Relaxed),
        retired_deferred_total = RETIREMENTS[1].load(Ordering::Relaxed),
        submissions_started = STARTED.load(Ordering::Acquire),
        submissions_finished = FINISHED.load(Ordering::Acquire),
        shadow_live_count = crate::shadow::live_copy_totals()[0],
        shadow_live_logical_mib = crate::shadow::live_copy_totals()[1] >> 20,
        idle_snapshot_capacity_mib = crate::shadow::snapshot_pool_bytes() >> 20,
        list_upload_mib = ALIVE[7].load(Ordering::Relaxed) >> 20,
        list_scratch_mib = ALIVE[2].load(Ordering::Relaxed) >> 20,
        host_lists = ALIVE[0].load(Ordering::Relaxed),
        page_faults_total = c.PageFaultCount,
        freed_copies = crate::shadow::FREED_GONE[0].load(Ordering::Relaxed),
        freed_copies_mib = crate::shadow::FREED_GONE[1].load(Ordering::Relaxed) >> 20,
        placed_forgotten = crate::resource::PLACED_FORGOTTEN[0].load(Ordering::Relaxed),
        placed_copies_let_go = crate::resource::PLACED_FORGOTTEN[1].load(Ordering::Relaxed),
        commit_tight = crate::residency::commit_tight(),
        "process memory"
    );
    crate::residency::log_shared_traffic();
}
