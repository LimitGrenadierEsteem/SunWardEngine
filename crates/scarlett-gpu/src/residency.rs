//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

mod pc_segments;
mod shared_traffic;
pub(crate) use shared_traffic::{
    log_shared_traffic, record_shared_allocation, record_shared_failure_phase,
    shared_failure_phases, shared_failure_totals,
};

mod submission_pressure;
pub(crate) use submission_pressure::{
    adaptive_submit_depth, adaptive_submit_enabled, before_command_close, command_close_stats,
    gpu_flight_queue_stats, note_submit_backpressure, observe_gpu_flight_queue,
    physical_submit_pressure_level, recover_physical_before_submit, submit_backpressure_stats,
    submit_pressure_level,
};

static NEXT_SHARED_SAMPLE: AtomicU64 = AtomicU64::new(0);
static NEXT_SHARED_RECOVERY: AtomicU64 = AtomicU64::new(0);
// sampled budgets, proactive released bytes, emergency released bytes,
// recovery retries, successful retries
static SHARED_RECOVERY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn claim_tick(next: &AtomicU64, now: u64, period: u64) -> bool {
    let old = next.load(Ordering::Relaxed);
    now >= old
        && next
            .compare_exchange(
                old,
                now.saturating_add(period),
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
}
fn should_trim_shared(budget: u64, used: u64, bytes: u64) -> bool {
    budget != 0
        && budget.saturating_sub(used) < bytes.saturating_add(staging_driver_reserve(budget))
}
pub(crate) fn shared_before_allocation(host: &crate::host::Host, bytes: u64) {
    if !claim_tick(&NEXT_SHARED_SAMPLE, crate::host::coarse_ms(), 32) {
        return;
    }
    let groups = host.video_memory_groups();
    update_gpu_budget(groups);
    SHARED_RECOVERY[0].fetch_add(1, Ordering::Relaxed);
    if groups.is_some_and(|groups| {
        let [budget, used, ..] = pc_segments::cpu_visible_group(
            groups,
            crate::resource::pc_native_profile::unified_memory(),
        );
        should_trim_shared(budget, used, bytes)
    }) {
        let released = crate::pool::trim_staging_for_shared();
        SHARED_RECOVERY[1].fetch_add(released, Ordering::Relaxed);
    }
}
/// Retry only if an actual cache block was released, not because time passed.
/// This does not skip mandatory allocations or report a fictitious success.
pub(crate) fn recover_shared_allocation(host: &crate::host::Host) -> bool {
    if !claim_tick(&NEXT_SHARED_RECOVERY, crate::host::coarse_ms(), 16) {
        return false;
    }
    update_gpu_budget(host.video_memory_groups());
    let released = crate::pool::trim_staging_for_shared();
    SHARED_RECOVERY[2].fetch_add(released, Ordering::Relaxed);
    if released == 0 {
        return false;
    }
    SHARED_RECOVERY[3].fetch_add(1, Ordering::Relaxed);
    true
}
pub(crate) fn shared_retry_succeeded() {
    SHARED_RECOVERY[4].fetch_add(1, Ordering::Relaxed);
}
pub(crate) fn shared_recovery_stats() -> [u64; 5] {
    SHARED_RECOVERY
        .each_ref()
        .map(|v| v.load(Ordering::Relaxed))
}
#[cfg(test)]
#[test]
fn shared_recovery_budget_and_rate_gate() {
    assert!(!should_trim_shared(0, 0, 64 * MIB));
    assert!(!should_trim_shared(8 * GIB, 6 * GIB, 64 * MIB));
    assert!(should_trim_shared(8 * GIB, 7 * GIB, 64 * MIB));
    assert!(should_trim_shared(8 * GIB, 9 * GIB, 64 * MIB));
    let gate = AtomicU64::new(0);
    assert!(claim_tick(&gate, 0, 16));
    assert!(!claim_tick(&gate, 0, 16));
    assert!(!claim_tick(&gate, 15, 16));
    assert!(claim_tick(&gate, 16, 16));
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
/// Windows' commit is near its limit ([`commit_tight`]).
static COMMIT_TIGHT: AtomicBool = AtomicBool::new(false);
static SHARED_TIGHT: AtomicBool = AtomicBool::new(false);
static SHARED_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static SHARED_BUDGET: AtomicU64 = AtomicU64::new(0);

fn next_shared_pressure(was: bool, budget: u64, used: u64) -> bool {
    if budget == 0 {
        return was;
    }
    let free = budget.saturating_sub(used);
    // Reserve headroom for non-speculative shared resources and driver command memory.
    let reserve = (budget / 8).clamp(128 * MIB, GIB);
    if was {
        free < reserve.saturating_add(reserve / 2)
    } else {
        free <= reserve
    }
}

// Reuse existing driver samples; neither a new DXGI query nor a blocking
// telemetry lock is introduced on the allocation path.
static DXGI_SAMPLE: std::sync::Mutex<Option<(u64, [[u64; 4]; 2])>> = std::sync::Mutex::new(None);
pub(crate) fn report_dxgi_ownership(window_id: u64) {
    if !crate::allocation_registry::tracking_enabled() {
        return;
    }
    let sample = DXGI_SAMPLE.try_lock().ok().and_then(|s| *s);
    if let Some((at, [local, nonlocal])) = sample {
        tracing::info!(target:"scarlett_gpu::allocation_ownership",window_id,
            sample_age_ms=crate::host::coarse_ms().saturating_sub(at),
            local_budget=local[0],local_usage=local[1],local_available_reservation=local[2],local_reservation=local[3],
            nonlocal_budget=nonlocal[0],nonlocal_usage=nonlocal[1],nonlocal_available_reservation=nonlocal[2],nonlocal_reservation=nonlocal[3],
            "dxgi_memory_groups");
    }
}
pub(crate) fn update_gpu_budget(groups: Option<[[u64; 4]; 2]>) {
    if crate::allocation_registry::tracking_enabled() {
        if let Some(groups) = groups {
            if let Ok(mut snapshot) = DXGI_SAMPLE.try_lock() {
                *snapshot = Some((crate::host::coarse_ms(), groups));
            }
        }
    }
    let Some(groups) = groups else {
        return;
    };
    let [budget, used, ..] = pc_segments::cpu_visible_group(
        groups,
        crate::resource::pc_native_profile::unified_memory(),
    );
    if budget == 0 {
        return;
    }
    SHARED_BUDGET.store(budget, Ordering::Relaxed);
    SHARED_HEADROOM.store(budget.saturating_sub(used), Ordering::Relaxed);
    let previous = SHARED_TIGHT.load(Ordering::Relaxed);
    let next = next_shared_pressure(previous, budget, used);
    if previous != next {
        SHARED_TIGHT.store(next, Ordering::Relaxed);
        tracing::info!(
            shared_budget_mib = budget >> 20,
            shared_used_mib = used >> 20,
            cpu_visible_segment =
                if crate::resource::pc_native_profile::unified_memory() == Some(true) {
                    "LOCAL (UMA)"
                } else {
                    "NON_LOCAL"
                },
            pressured = next,
            "native memory shared budget pressure"
        );
    }
}

pub(crate) fn shared_tight() -> bool {
    SHARED_TIGHT.load(Ordering::Relaxed)
}
pub(crate) fn shared_headroom() -> u64 {
    SHARED_HEADROOM.load(Ordering::Relaxed)
}

fn staging_driver_reserve(budget: u64) -> u64 {
    (budget / 8).clamp(128 * MIB, GIB)
}
fn upload_fits_shared(headroom: u64, bytes: u64, budget: u64) -> bool {
    // Keep a small reserve for the driver's command allocations. Unknown
    // budgets do not gate the allocation; the real HRESULT remains decisive.
    headroom == u64::MAX || headroom >= bytes.saturating_add(staging_driver_reserve(budget))
}

static UPLOAD_BUDGET_DEFERRALS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_COMMIT_DEFERRALS: AtomicU64 = AtomicU64::new(0);

fn upload_fits_commit(available: u64, bytes: u64) -> bool {
    // A fresh block consumes commit as well as DXGI residency. Leave room
    // for already-recorded commands and the game's mandatory allocations.
    available == u64::MAX
        || bytes
            .checked_add(512 * MIB)
            .is_some_and(|need| available >= need)
}
#[cfg(test)]
#[test]
fn fresh_upload_preserves_commit_reserve() {
    assert!(upload_fits_commit(u64::MAX, 64 * MIB));
    assert!(!upload_fits_commit(575 * MIB, 64 * MIB));
    assert!(upload_fits_commit(576 * MIB, 64 * MIB));
    assert!(!upload_fits_commit(GIB, u64::MAX));
}
pub(crate) fn upload_commit_deferrals() -> u64 {
    UPLOAD_COMMIT_DEFERRALS.load(Ordering::Relaxed)
}

/// Called only before a fresh texture staging allocation, never for reuse.
static FRESH_STAGING: crate::memory_reservation::Budget = crate::memory_reservation::Budget::new();
pub(crate) fn fresh_staging_credit_stats() -> [u64; 3] {
    FRESH_STAGING.snapshot()
}

pub(crate) fn reserve_fresh_staging(
    host: &crate::host::Host,
    bytes: u64,
    speculative: bool,
) -> Option<crate::memory_reservation::Lease<'static>> {
    if staging_reuse_only() || upload_refused() {
        return None;
    }
    let commit = sample_commit(crate::host::coarse_ms());
    if !upload_fits_commit(commit, bytes) {
        let n = UPLOAD_COMMIT_DEFERRALS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                bytes,
                available_commit_mib = commit >> 20,
                deferrals = n,
                "fresh texture staging deferred by system commit"
            );
        }
        return None;
    }
    let groups = host.video_memory_groups();
    update_gpu_budget(groups);
    let (headroom, budget) = groups
        .and_then(|[_, [budget, used, ..]]| {
            (budget != 0).then(|| (budget.saturating_sub(used), budget))
        })
        .unwrap_or((u64::MAX, 0));
    if !upload_fits_shared(headroom, bytes, budget) {
        let n = UPLOAD_BUDGET_DEFERRALS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                bytes,
                shared_headroom_mib = headroom >> 20,
                driver_reserve_mib = staging_driver_reserve(budget) >> 20,
                deferrals = n,
                "fresh texture staging deferred by DXGI budget"
            );
        }
        return None;
    }
    // Pending allocations compete for the same sampled limits. Committed
    // allocations are counted by the OS, not by this short-lived lease.
    let room = |value: u64, keep: u64| {
        if value == u64::MAX {
            u64::MAX
        } else {
            value.saturating_sub(keep)
        }
    };
    let mut limit = room(commit, 512 * MIB).min(room(headroom, staging_driver_reserve(budget)));
    if speculative {
        let physical = AVAILABLE_PHYSICAL.load(Ordering::Relaxed);
        let reserve = speculative_physical_reserve();
        if staging_pressure_budget() && physical == u64::MAX {
            return None;
        }
        limit = limit.min(room(physical, reserve));
    }
    FRESH_STAGING.reserve(bytes, limit)
}

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static AVAILABLE_PHYSICAL: AtomicU64 = AtomicU64::new(u64::MAX);
static PHYSICAL_DEFERRALS: AtomicU64 = AtomicU64::new(0);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(
            crate::host::coarse_ms().saturating_add(500),
            Ordering::Relaxed,
        );
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(
                next,
                now.saturating_add(32),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
        AVAILABLE_PHYSICAL.store(status.ullAvailPhys, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

/// Scratch prewarming is optional. Preserve physical/commit headroom
/// even between the one-second global pressure sweeps.
fn scratch_prewarm_fits(physical: u64, commit: u64, bytes: u64) -> bool {
    physical != u64::MAX
        && commit != u64::MAX
        && physical >= (3 * GIB).saturating_add(bytes)
        && commit >= (4 * GIB).saturating_add(bytes)
}

pub(crate) fn sample_scratch_prewarm_headroom() {
    sample_commit(crate::host::coarse_ms());
}

pub(crate) fn scratch_prewarm_room(bytes: u64) -> bool {
    !pressured()
        && !commit_tight()
        && !shared_tight()
        && !upload_refused()
        && scratch_prewarm_fits(
            AVAILABLE_PHYSICAL.load(Ordering::Relaxed),
            AVAILABLE_COMMIT.load(Ordering::Relaxed),
            bytes,
        )
}

#[test]
fn scratch_prewarm_reserves_physical_and_commit_headroom() {
    let bytes = 512 * MIB;
    assert!(!scratch_prewarm_fits(u64::MAX, 8 * GIB, bytes));
    assert!(!scratch_prewarm_fits(8 * GIB, u64::MAX, bytes));
    assert!(!scratch_prewarm_fits(3 * GIB, 8 * GIB, bytes));
    assert!(!scratch_prewarm_fits(8 * GIB, 4 * GIB, bytes));
    assert!(scratch_prewarm_fits(
        3 * GIB + bytes,
        4 * GIB + bytes,
        bytes
    ));
}

/// Safety ceiling for optional uploads, independently of explicit user budgets.
pub(crate) fn texture_ram_guard_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_RAM_GUARD").is_none_or(|v| v != "0"))
}

fn texture_ram_ceiling_for(base: u64, physical: u64, commit: u64, discrete: bool) -> u64 {
    // Speculative uploads can fault previously nonresident guest pages even
    // when staging already exists. A discrete PC also needs CPU transfer,
    // command recording and world-entry memory outside the LOCAL heaps.
    if physical == u64::MAX || commit == u64::MAX {
        return 0;
    }
    let reserve = if discrete { 2 * GIB } else { GIB };
    base.min(physical.saturating_sub(reserve) / 8)
        .min(commit.saturating_sub(reserve) / 8)
}

#[cfg(test)]
fn texture_ram_ceiling(base: u64, physical: u64, commit: u64) -> u64 {
    texture_ram_ceiling_for(base,physical,commit,false)
}

#[test]
fn native_prefetch_stops_before_physical_or_commit_exhaustion() {
    let base = 768 * MIB;
    assert_eq!(texture_ram_ceiling_for(base,396*MIB,8*GIB,true),0);
    assert_eq!(texture_ram_ceiling_for(base,2*GIB,8*GIB,true),0);
    assert_eq!(texture_ram_ceiling_for(base,8*GIB,2*GIB,true),0);
    assert_eq!(texture_ram_ceiling_for(base,3*GIB,8*GIB,true),128*MIB);
    assert_eq!(texture_ram_ceiling_for(base,16*GIB,16*GIB,true),base);
    assert_eq!(texture_ram_ceiling_for(base,2*GIB,16*GIB,false),128*MIB);
}

pub(crate) fn texture_ram_guard_ceiling(base: u64) -> u64 {
    if !texture_ram_guard_enabled() {
        return base;
    }
    let commit = sample_commit(crate::host::coarse_ms());
    texture_ram_ceiling_for(base, AVAILABLE_PHYSICAL.load(Ordering::Relaxed), commit,
        crate::resource::pc_native_profile::unified_memory() == Some(false))
}

#[test]
fn texture_ram_guard_bounds_optional_uploads() {
    let base = 768 * MIB;
    assert_eq!(texture_ram_ceiling(base, 636 * MIB, 16 * GIB), 0);
    assert_eq!(texture_ram_ceiling(base, GIB, 16 * GIB), 0);
    assert_eq!(texture_ram_ceiling(base, 2 * GIB, 16 * GIB), 128 * MIB);
    assert_eq!(texture_ram_ceiling(base, 8 * GIB, GIB + 64 * MIB), 8 * MIB);
    assert_eq!(texture_ram_ceiling(base, 16 * GIB, 16 * GIB), base);
    assert_eq!(texture_ram_ceiling(base, u64::MAX, 16 * GIB), 0);
    assert_eq!(texture_ram_ceiling(base, 16 * GIB, u64::MAX), 0);
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

// Per-candidate queue admission checks, not queue-pass counts. A denied check
// ends the pass; a successful pass may check many candidate textures.
// Columns: admitted, shared budget, upload-failure cooldown, commit reserve.
static TEXTURE_ADMISSION: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

#[derive(Clone, Copy)]
enum TextureAdmission {
    Admitted,
    SharedBudget,
    UploadCooldown,
    CommitReserve,
}

fn note_texture_admission(required: bool, outcome: TextureAdmission) {
    if crate::prep_profile::enabled() {
        TEXTURE_ADMISSION[usize::from(required)][outcome as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// The queue's existing short circuit, with the actual denying gate recorded.
/// Do not sample commit or test its cooldown after shared pressure already stops
/// this candidate; that would change both the work and the measured reason.
pub(crate) fn admit_texture_pass_for_queue(
    required: bool,
    protect: bool,
    reuse_only: bool,
) -> bool {
    let outcome = if protect && shared_tight() && !reuse_only {
        TextureAdmission::SharedBudget
    } else {
        texture_pass_admission(required)
    };
    note_texture_admission(required, outcome);
    matches!(outcome, TextureAdmission::Admitted)
}

// Shared decision, without telemetry: callers outside the texture queue must
// not inflate its per-candidate admission/stop counts.
fn texture_pass_admission(bake: bool) -> TextureAdmission {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return TextureAdmission::UploadCooldown;
    }
    if has_upload_reserve(sample_commit(now), bake) {
        TextureAdmission::Admitted
    } else {
        TextureAdmission::CommitReserve
    }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    matches!(texture_pass_admission(bake), TextureAdmission::Admitted)
}

pub(crate) fn profile_line(window_id: u64, frames: f64) {
    if !crate::prep_profile::enabled() {
        return;
    }
    for (required, row) in TEXTURE_ADMISSION.iter().enumerate() {
        let [
            admitted_checks,
            shared_budget_stops,
            upload_cooldown_stops,
            commit_reserve_stops,
        ] = row.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        if admitted_checks == 0
            && shared_budget_stops == 0
            && upload_cooldown_stops == 0
            && commit_reserve_stops == 0
        {
            continue;
        }
        tracing::info!(target: "scarlett_gpu::residency", window_id, frames,
            required = required != 0, admitted_checks, shared_budget_stops,
            upload_cooldown_stops, commit_reserve_stops,
            "texture_admission");
    }
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    let commit = sample_commit(now);
    // Preserve commit for title heaps and driver objects on small hosts.
    (bake || !shared_tight())
        && has_growth_reserve(commit, bake)
        && (bake || !limited_host_ram() || commit >= 4 * GIB)
        && (bake || !limited_host_ram() || crate::texture::live_staging_bytes() < GIB)
}

// Only fresh speculative allocations, never reuse or required bakes.
fn staging_pressure_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_STAGING_PRESSURE_BUDGET").is_some_and(|v| v == "1")
    })
}

fn speculative_physical_reserve() -> u64 {
    if staging_pressure_budget() && limited_host_ram() {
        3 * GIB
    } else {
        512 * MIB
    }
}

fn physical_growth_fits_with_reserve(
    free: u64,
    bytes: u64,
    reserve: u64,
    require_sample: bool,
) -> bool {
    if free == u64::MAX {
        !require_sample
    } else {
        free >= bytes.saturating_add(reserve)
    }
}

#[test]
fn pressure_budget_preserves_small_host_reserve() {
    assert!(!physical_growth_fits_with_reserve(
        u64::MAX,
        64 * MIB,
        3 * GIB,
        true
    ));
    assert!(!physical_growth_fits_with_reserve(
        3 * GIB,
        64 * MIB,
        3 * GIB,
        true
    ));
    assert!(physical_growth_fits_with_reserve(
        3 * GIB + 64 * MIB,
        64 * MIB,
        3 * GIB,
        true
    ));
    assert!(physical_growth_fits_with_reserve(
        576 * MIB,
        64 * MIB,
        512 * MIB,
        false
    ));
}

#[cfg(test)]
fn physical_growth_fits(free: u64, bytes: u64) -> bool {
    free == u64::MAX || free >= bytes.saturating_add(512 * MIB)
}
pub(crate) fn allow_speculative_allocation(bytes: u64) -> bool {
    if staging_reuse_only() || !allow_staging_growth(false) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !staging_pressure_budget()
        && !*ON.get_or_init(|| {
            std::env::var_os("SCARLETT_TEXTURE_PHYSICAL_RESERVE").is_some_and(|v| v == "1")
        })
    {
        return true;
    }
    let free = AVAILABLE_PHYSICAL.load(Ordering::Relaxed);
    let fits = physical_growth_fits_with_reserve(
        free,
        bytes,
        speculative_physical_reserve(),
        staging_pressure_budget(),
    );
    if !fits {
        let n = PHYSICAL_DEFERRALS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                free_mib = free >> 20,
                bytes,
                deferrals = n,
                "speculative staging growth deferred by physical RAM reserve"
            );
        }
    }
    fits
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Whether the system's commit (`total - available`) is past 85 % of its
/// limit, with a band so that it does not flip every second: on above 85 %,
/// off again below 80 %. Players' out-of-memory crashes came with commit at
/// its limit while physical memory was still free (issue #311), so caches
/// kept on free RAM alone grew the very thing that ran out.
fn next_commit_tight(was: bool, total: u64, available: u64) -> bool {
    if total == 0 {
        return false;
    }
    let used = u128::from(total.saturating_sub(available)) * 100;
    let total = u128::from(total);
    if was {
        used >= total * 80
    } else {
        used > total * 85
    }
}

/// Windows' commit is near its limit: caches of the PC's memory kept for
/// later use (spare scratch, idle copies, idle host lists) are kept short.
pub(crate) fn commit_tight() -> bool {
    COMMIT_TIGHT.load(Ordering::Relaxed)
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else {
        return;
    };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let tight_was = commit_tight();
    let tight = next_commit_tight(tight_was, status.ullTotalPageFile, commit);
    if tight != tight_was {
        COMMIT_TIGHT.store(tight, Ordering::Relaxed);
        tracing::info!(
            commit_used_mib = status.ullTotalPageFile.saturating_sub(commit) >> 20,
            commit_limit_mib = status.ullTotalPageFile >> 20,
            "system commit {}: idle host caches {}",
            if tight {
                "above 85 % of its limit"
            } else {
                "back below 80 % of its limit"
            },
            if tight {
                "kept short"
            } else {
                "kept as before"
            }
        );
    }
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib =
                    crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                "host memory pressure cleared"
            );
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
// Only the speculative frame ceiling is adaptive; required texture bakes
// keep their existing budget and allocation semantics. In adaptive mode
// an explicit speculative budget is an upper bound, not an exemption.
fn streaming_ceiling(base: u64, level: u8, headroom: u64, budget: u64, commit: u64) -> u64 {
    let scaled = match level {
        0 => base,
        1 => base / 2,
        _ => base / 4,
    };
    let shared_room = if headroom == u64::MAX || budget == 0 {
        u64::MAX
    } else {
        headroom.saturating_sub(staging_driver_reserve(budget)) / 4
    };
    let commit_room = if commit == u64::MAX {
        u64::MAX
    } else {
        commit.saturating_sub(GIB) / 8
    };
    // Existing hard admission gates remain authoritative. No new work
    // is admitted solely because this soft frame ceiling is positive.
    scaled.min(shared_room).min(commit_room)
}
static STREAMING_BUDGET: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) fn adaptive_prefetch_ceiling(base: u64) -> u64 {
    if !adaptive_submit_enabled() {
        return base;
    }
    let commit = sample_commit(crate::host::coarse_ms());
    let ceiling = streaming_ceiling(
        base,
        submit_pressure_level(),
        shared_headroom(),
        SHARED_BUDGET.load(Ordering::Relaxed),
        commit,
    );
    STREAMING_BUDGET[0].fetch_add(1, Ordering::Relaxed);
    if ceiling < base {
        STREAMING_BUDGET[1].fetch_add(1, Ordering::Relaxed);
    }
    STREAMING_BUDGET[2].store(base, Ordering::Relaxed);
    STREAMING_BUDGET[3].store(ceiling, Ordering::Relaxed);
    ceiling
}
mod staging_reuse;
pub(crate) use staging_reuse::{
    StagingReuseScope, claim_staging_reuse, refund_staging_reuse, staging_reuse_budget,
    staging_reuse_exhausted, staging_reuse_only, staging_reuse_scope,
};

pub(crate) fn adaptive_streaming_stats() -> [u64; 4] {
    STREAMING_BUDGET
        .each_ref()
        .map(|v| v.load(Ordering::Relaxed))
}
#[cfg(test)]
#[test]
fn streaming_ceiling_preserves_reserves_and_recovers() {
    let base = 64 * MIB;
    assert_eq!(streaming_ceiling(base, 0, u64::MAX, 0, u64::MAX), base);
    assert_eq!(streaming_ceiling(base, 0, 4 * GIB, 8 * GIB, 16 * GIB), base);
    assert_eq!(
        streaming_ceiling(base, 1, 2 * GIB, 8 * GIB, 16 * GIB),
        32 * MIB
    );
    assert_eq!(
        streaming_ceiling(base, 2, 2 * GIB, 8 * GIB, 16 * GIB),
        16 * MIB
    );
    assert_eq!(
        streaming_ceiling(base, 0, GIB + 64 * MIB, 8 * GIB, 16 * GIB),
        16 * MIB
    );
    assert_eq!(streaming_ceiling(base, 0, GIB, 8 * GIB, 16 * GIB), 0);
    assert_eq!(
        streaming_ceiling(base, 0, 4 * GIB, 8 * GIB, GIB + 64 * MIB),
        8 * MIB
    );
    assert_eq!(streaming_ceiling(base, 0, 4 * GIB, 8 * GIB, GIB), 0);
    assert_eq!(streaming_ceiling(0, 0, u64::MAX, 0, u64::MAX), 0);
}
pub(crate) fn prefetch_limit(
    bytes: u64,
    pressure: bool,
    critical: bool,
    limited: bool,
    staging: u64,
) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if limited && staging >= GIB {
        bytes.min(16 << 20)
    } else if pressure || limited {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn speculative_growth_preserves_physical_headroom() {
        assert!(physical_growth_fits(u64::MAX, 64 * MIB));
        assert!(!physical_growth_fits(145 * MIB, 64 * MIB));
        assert!(!physical_growth_fits(575 * MIB, 64 * MIB));
        assert!(physical_growth_fits(576 * MIB, 64 * MIB));
    }

    #[test]
    fn fresh_staging_preserves_driver_headroom() {
        let budget = 8 * GIB;
        assert!(!upload_fits_shared(0, 64 * MIB, budget));
        assert!(!upload_fits_shared(1087 * MIB, 64 * MIB, budget));
        assert!(upload_fits_shared(1088 * MIB, 64 * MIB, budget));
        assert!(upload_fits_shared(u64::MAX, 64 * MIB, 0));
        assert_eq!(staging_driver_reserve(512 * MIB), 128 * MIB);
        assert_eq!(staging_driver_reserve(32 * GIB), GIB);
        assert!(!upload_fits_shared(192 * MIB - 1, 64 * MIB, 512 * MIB));
        assert!(upload_fits_shared(192 * MIB, 64 * MIB, 512 * MIB));
    }

    #[test]
    fn shared_budget_reserve_and_hysteresis() {
        assert!(!next_shared_pressure(false, 8 * GIB, 6 * GIB));
        assert!(next_shared_pressure(false, 8 * GIB, 7 * GIB));
        assert!(next_shared_pressure(true, 8 * GIB, 7 * GIB));
        assert!(!next_shared_pressure(true, 8 * GIB, 6 * GIB));
        assert!(next_shared_pressure(false, 8 * GIB, 9 * GIB));
        assert!(next_shared_pressure(true, 0, 0));
    }

    #[test]
    fn commit_tight_turns_on_above_85_and_off_below_80_percent() {
        assert!(!next_commit_tight(false, 0, 0));
        assert!(!next_commit_tight(false, 100 * GIB, 15 * GIB));
        assert!(next_commit_tight(false, 100 * GIB, 14 * GIB));
        assert!(next_commit_tight(true, 100 * GIB, 20 * GIB));
        assert!(!next_commit_tight(true, 100 * GIB, 21 * GIB));
        // A 48 GiB PC with 45 GiB committed and RAM still free.
        assert!(next_commit_tight(false, 48 * GIB, 3 * GIB));
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 16 << 20);
        assert_eq!(
            prefetch_limit(512 << 20, false, false, true, GIB - 1),
            64 << 20
        );
        assert_eq!(
            prefetch_limit(512 << 20, false, false, false, 2 * GIB),
            512 << 20
        );
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
