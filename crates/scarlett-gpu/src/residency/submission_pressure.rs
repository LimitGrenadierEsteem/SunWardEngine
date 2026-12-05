//! GPU queue depth, host-memory pressure and command-close admission.
use super::*;

fn native_pressure_default(value: Option<&str>, discrete: bool) -> bool {
    match value {
        Some("1") => true,
        Some(_) => false,
        None => discrete,
    }
}
pub(crate) fn adaptive_submit_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<String>> = OnceLock::new();
    let value = OVERRIDE.get_or_init(|| std::env::var("SCARLETT_ADAPTIVE_SUBMIT").ok());
    // Resolve hardware-dependent defaults at use time, not before adapter init.
    native_pressure_default(value.as_deref(),
        crate::resource::pc_native_profile::unified_memory() == Some(false))
}
#[test]
fn native_pressure_defaults_preserve_explicit_overrides() {
    assert!(native_pressure_default(None, true));
    assert!(!native_pressure_default(None, false));
    assert!(!native_pressure_default(Some("0"), true));
    assert!(native_pressure_default(Some("1"), false));
}
// 0 normal, 1 pressure, 2 critical. A recent OOM overrides stale samples.
fn pressure_level(tight: bool, headroom: u64, oom: bool, commit: bool) -> u8 {
    if oom || commit || headroom <= 128 * MIB {
        2
    } else if tight {
        1
    } else {
        0
    }
}
pub(crate) fn submit_pressure_level() -> u8 {
    if !adaptive_submit_enabled() {
        return 0;
    }
    pressure_level(
        shared_tight(),
        shared_headroom(),
        upload_refused(),
        commit_tight(),
    )
}
fn scaled_depth(base: usize, level: u8, floor: usize) -> usize {
    let base = base.max(1);
    let target = match level {
        0 => base,
        1 => base / 2,
        _ => base / 4,
    };
    target.max(floor.min(base)).min(base)
}

// Queue pressure is independent of host-memory pressure. A long-lived oldest
// flight means the GPU is not retiring work at the rate the CPU is producing
// it; a high list count catches bursts before the age threshold is crossed.
static GPU_QUEUE_LEVEL: AtomicU64 = AtomicU64::new(0);
static GPU_QUEUE_LISTS: AtomicU64 = AtomicU64::new(0);
static GPU_QUEUE_AGE_MS: AtomicU64 = AtomicU64::new(0);

fn gpu_queue_pressure_level(previous: u8, lists: usize, age_ms: u64) -> u8 {
    let critical = lists >= 192 || age_ms >= 750;
    let pressured = lists >= 128 || age_ms >= 250;
    if critical {
        2
    } else if previous >= 2 {
        if lists >= 160 || age_ms >= 500 { 2 } else { 1 }
    } else if previous == 1 {
        if lists >= 96 || age_ms >= 150 { 1 } else { 0 }
    } else if pressured {
        1
    } else {
        0
    }
}

pub(crate) fn observe_gpu_flight_queue(lists: usize, oldest_age_ms: u64) {
    let previous = GPU_QUEUE_LEVEL.load(Ordering::Relaxed).min(2) as u8;
    let next = gpu_queue_pressure_level(previous, lists, oldest_age_ms);
    GPU_QUEUE_LISTS.store(lists as u64, Ordering::Relaxed);
    GPU_QUEUE_AGE_MS.store(oldest_age_ms, Ordering::Relaxed);
    if next != previous {
        tracing::info!(
            previous,
            level = next,
            lists,
            oldest_age_ms,
            "GPU flight queue pressure changed"
        );
        GPU_QUEUE_LEVEL.store(next as u64, Ordering::Release);
    }
}

pub(crate) fn gpu_flight_queue_stats() -> [u64; 3] {
    [
        GPU_QUEUE_LEVEL.load(Ordering::Acquire),
        GPU_QUEUE_LISTS.load(Ordering::Relaxed),
        GPU_QUEUE_AGE_MS.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
#[test]
fn gpu_flight_queue_pressure_uses_depth_age_and_hysteresis() {
    assert_eq!(gpu_queue_pressure_level(0, 0, 0), 0);
    assert_eq!(gpu_queue_pressure_level(0, 128, 0), 1);
    assert_eq!(gpu_queue_pressure_level(0, 0, 250), 1);
    assert_eq!(gpu_queue_pressure_level(0, 192, 0), 2);
    assert_eq!(gpu_queue_pressure_level(0, 0, 750), 2);
    assert_eq!(gpu_queue_pressure_level(2, 180, 600), 2);
    assert_eq!(gpu_queue_pressure_level(2, 150, 400), 1);
    assert_eq!(gpu_queue_pressure_level(1, 100, 100), 1);
    assert_eq!(gpu_queue_pressure_level(1, 80, 100), 0);
}
// Physical pressure is independent of DXGI budgets and system commit.
static PHYSICAL_SUBMIT_LEVEL: AtomicU64 = AtomicU64::new(0);
static NEXT_PHYSICAL_TRIM: AtomicU64 = AtomicU64::new(0);
fn physical_submit_enabled() -> bool {
    static OVERRIDE: OnceLock<Option<String>> = OnceLock::new();
    let value = OVERRIDE.get_or_init(|| std::env::var("SCARLETT_PHYSICAL_SUBMIT").ok());
    native_pressure_default(value.as_deref(),
        crate::resource::pc_native_profile::unified_memory() == Some(false))
}
fn physical_submit_level(old: u64, free: u64) -> u64 {
    if free == u64::MAX {
        return old;
    }
    if free < GIB || (old == 2 && free < 1536 * MIB) {
        2
    } else if free < 2 * GIB || (old != 0 && free < 3 * GIB) {
        1
    } else {
        0
    }
}
fn physical_depth(base: usize, level: u64, floor: usize) -> usize {
    let base = base.max(1);
    let cap = match level {
        0 => base,
        1 => 32,
        _ => 8,
    };
    base.min(cap.max(floor.min(base)))
}
pub(crate) fn recover_physical_before_submit() {
    if !physical_submit_enabled() {
        return;
    }
    let now = crate::host::coarse_ms();
    sample_commit(now);
    let free = AVAILABLE_PHYSICAL.load(Ordering::Relaxed);
    let _ = PHYSICAL_SUBMIT_LEVEL.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |old| {
        Some(physical_submit_level(old, free))
    });
    if PHYSICAL_SUBMIT_LEVEL.load(Ordering::Acquire) == 0
        || !claim_tick(&NEXT_PHYSICAL_TRIM, now, 500)
    {
        return;
    }
    // Existing fence-safe reclamation paths, outside the submission mutex.
    let bytes = crate::pool::trim_staging_for_shared();
    let lists = crate::list::trim_idle_for_close();
    tracing::info!(target:"scarlett_gpu::residency", free_mib=free>>20,
        level=PHYSICAL_SUBMIT_LEVEL.load(Ordering::Relaxed), released_staging_bytes=bytes,
        released_idle_lists=lists,"physical_submit_recovery");
}
#[test]
fn physical_submission_pressure_preserves_progress_and_hysteresis() {
    assert_eq!(physical_submit_level(0, 106 * MIB), 2);
    assert_eq!(physical_submit_level(2, 1200 * MIB), 2);
    assert_eq!(physical_submit_level(2, 1536 * MIB), 1);
    assert_eq!(physical_submit_level(1, 2500 * MIB), 1);
    assert_eq!(physical_submit_level(1, 3 * GIB), 0);
    assert_eq!(physical_submit_level(2, u64::MAX), 2);
    assert_eq!(physical_depth(256, 2, 16), 16);
    assert_eq!(physical_depth(256, 1, 16), 32);
    assert_eq!(physical_depth(256, 0, 16), 256);
    assert_eq!(physical_depth(3, 2, 16), 3);
}
pub(crate) fn physical_submit_pressure_level() -> u64 {
    PHYSICAL_SUBMIT_LEVEL.load(Ordering::Acquire)
}
pub(crate) fn adaptive_submit_depth(base: usize, floor: usize) -> usize {
    let adaptive = scaled_depth(base, submit_pressure_level(), floor);
    // Bound the queue by observed GPU retirement, even when host RAM and
    // DXGI budgets look healthy. The relay publishes oldest-flight age and
    // outstanding list count; hysteresis avoids frame-to-frame oscillation.
    let adaptive = scaled_depth(
        adaptive,
        GPU_QUEUE_LEVEL.load(Ordering::Acquire).min(2) as u8,
        floor,
    );
    let adaptive = if physical_submit_enabled() {
        physical_depth(
            adaptive,
            PHYSICAL_SUBMIT_LEVEL.load(Ordering::Acquire),
            floor,
        )
    } else {
        adaptive
    };
    if CLOSE_PRESSURE.load(Ordering::Acquire) {
        adaptive.min((floor / 2).max(1))
    } else {
        adaptive
    }
}
// The driver needs memory to finalize lists, even without staging OOM.
static CLOSE_PRESSURE: AtomicBool = AtomicBool::new(false);
static NEXT_CLOSE_SAMPLE: AtomicU64 = AtomicU64::new(0);
static CLOSE_TRIMS: AtomicU64 = AtomicU64::new(0);

fn close_pressure(was: bool, groups: [[u64; 4]; 2]) -> bool {
    groups.into_iter().any(|[budget, used, ..]| {
        if budget == 0 {
            return false;
        }
        let reserve = (budget / 16).clamp(128 * MIB, 512 * MIB);
        let threshold = if was { reserve * 2 } else { reserve };
        budget.saturating_sub(used) < threshold
    })
}

pub(crate) fn before_command_close() {
    // May run under the submission lock: no GPU wait or settlement here.
    if !claim_tick(&NEXT_CLOSE_SAMPLE, crate::host::coarse_ms(), 32) {
        return;
    }
    let Some(groups) = crate::host::host().and_then(|h| h.video_memory_groups()) else {
        return;
    };
    let was = CLOSE_PRESSURE.load(Ordering::Acquire);
    let tight = close_pressure(was, groups);
    update_gpu_budget(Some(groups));
    CLOSE_PRESSURE.store(tight, Ordering::Release);
    if was != tight {
        tracing::info!(
            tight,
            local_budget = groups[0][0],
            local_used = groups[0][1],
            shared_budget = groups[1][0],
            shared_used = groups[1][1],
            "command close memory pressure"
        );
    }
    if tight {
        let released = crate::pool::trim_staging_for_shared();
        let idle = crate::list::trim_idle_for_close();
        CLOSE_TRIMS.fetch_add(1, Ordering::Relaxed);
        if released != 0 || idle != 0 {
            tracing::debug!(
                released,
                idle,
                "command close reclaimed completed idle allocations"
            );
        }
    }
}

pub(crate) fn command_close_stats() -> (bool, u64) {
    (
        CLOSE_PRESSURE.load(Ordering::Acquire),
        CLOSE_TRIMS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
#[test]
fn command_close_guard_detects_observed_budget_exhaustion() {
    let normal = [[8 * GIB, 6 * GIB, 0, 0], [8 * GIB, 6 * GIB, 0, 0]];
    assert!(!close_pressure(false, normal));
    assert!(close_pressure(
        false,
        [normal[0], [7110 * MIB, 7360 * MIB, 0, 0]]
    ));
    assert!(close_pressure(
        false,
        [[7227 * MIB, 7052 * MIB, 0, 0], normal[1]]
    ));
    let marginal = [[8 * GIB, 8 * GIB - 768 * MIB, 0, 0], normal[1]];
    assert!(!close_pressure(false, marginal));
    assert!(close_pressure(true, marginal));
    assert!(!close_pressure(true, normal));
}

static BACKPRESSURE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) fn note_submit_backpressure(host: bool, us: u64) {
    let i = if host { 2 } else { 0 };
    BACKPRESSURE[i].fetch_add(1, Ordering::Relaxed);
    BACKPRESSURE[i + 1].fetch_add(us, Ordering::Relaxed);
}
pub(crate) fn submit_backpressure_stats() -> [u64; 4] {
    BACKPRESSURE.each_ref().map(|v| v.load(Ordering::Relaxed))
}
#[cfg(test)]
#[test]
fn adaptive_depth_preserves_user_limit_and_nonzero_progress() {
    assert_eq!(pressure_level(false, u64::MAX, false, false), 0);
    assert_eq!(pressure_level(true, 512 * MIB, false, false), 1);
    assert_eq!(pressure_level(false, 128 * MIB, false, false), 2);
    assert_eq!(pressure_level(false, u64::MAX, true, false), 2);
    assert_eq!(pressure_level(false, u64::MAX, false, true), 2);
    for (base, floor) in [(64, 8), (256, 16), (1, 16), (3, 8)] {
        let normal = scaled_depth(base, 0, floor);
        let pressure = scaled_depth(base, 1, floor);
        let critical = scaled_depth(base, 2, floor);
        assert_eq!(normal, base);
        assert!(critical >= 1 && critical <= pressure && pressure <= normal);
    }
    assert_eq!(scaled_depth(64, 2, 8), 16);
    assert_eq!(scaled_depth(256, 2, 16), 64);
}
