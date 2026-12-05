//! Write-watch diagnostic counters and timing.

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];
// Maximum individual acquisition wait and counts by read/write mode.
// Never emit logs while the newly acquired guard is still held.
#[cfg(feature = "diagnostics")]
static GUARD_WAITS: [[std::sync::atomic::AtomicU64; 3]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];

#[cfg(feature = "diagnostics")]
fn wait_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        scarlett_core::logging::profile_enabled("SCARLETT_GUARD_HOLD_PROFILE", false)
            || scarlett_core::logging::profile_enabled("SCARLETT_GUARD_PHASE_PROFILE", false)
            || scarlett_core::logging::profile_enabled("SCARLETT_CPU_PROFILE", false)
    })
}
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct WaitOwners {
    tid: u32,
    shared: bool,
    ns: u64,
    owners: [u64; 8],
    count: usize,
    overflow: u64,
}
#[cfg(feature = "diagnostics")]
static WAIT_OWNERS: std::sync::Mutex<[Option<WaitOwners>; 16]> = std::sync::Mutex::new([None; 16]);
#[cfg(feature = "diagnostics")]
fn note_wait_owners(sample: WaitOwners) {
    if let Ok(mut slots) = WAIT_OWNERS.try_lock() {
        if let Some(slot) = slots.iter_mut().find(|s| s.is_none()) {
            *slot = Some(sample);
        } else if let Some(slot) = slots.iter_mut().min_by_key(|s| s.map_or(0, |s| s.ns)) {
            if slot.is_some_and(|s| s.ns < sample.ns) {
                *slot = Some(sample);
            }
        }
    }
}
#[cfg(feature = "diagnostics")]
fn owner_detail() -> String {
    use std::fmt::Write;
    let Ok(mut slots) = WAIT_OWNERS.try_lock() else {
        return String::new();
    };
    let batch = std::mem::replace(&mut *slots, [None; 16]);
    drop(slots);
    let mut out = String::new();
    for s in batch.into_iter().flatten() {
        let _ = write!(
            out,
            "; guard_wait_owner_snapshot waiter_tid={} mode={} wait_ns={} initial_owner_count={} owner_overflow_total={} owners=[",
            s.tid,
            if s.shared { "read" } else { "write" },
            s.ns,
            s.count,
            s.overflow
        );
        for value in s.owners.into_iter().filter(|v| *v != 0) {
            let site = ((value >> 1) & 127) as usize;
            let _ = write!(
                out,
                "{}:{}:{},",
                value >> 8,
                HOLD_NAMES.get(site).unwrap_or(&"unknown"),
                if value & 1 != 0 { "read" } else { "write" }
            );
        }
        let _ = write!(out, "]");
    }
    out
}
pub(super) fn guard_waited<T>(shared: bool, f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "diagnostics")]
    {
        if !wait_profile_enabled() {
            return f();
        }
        use std::sync::atomic::Ordering::Relaxed;
        let (owners, count, overflow) = super::guard_state::owner_snapshot();
        let began = std::time::Instant::now();
        let got = f();
        let ns = began.elapsed().as_nanos() as u64;
        if ns >= 20_000_000 {
            note_wait_owners(WaitOwners {
                tid: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                shared,
                ns,
                owners,
                count,
                overflow,
            });
        }
        WAITS[3][0].fetch_add(1, Relaxed);
        WAITS[3][1].fetch_add(ns, Relaxed);
        let counts = &GUARD_WAITS[usize::from(!shared)];
        counts[0].fetch_add(1, Relaxed);
        counts[1].fetch_add(ns, Relaxed);
        counts[2].fetch_max(ns, Relaxed);
        crate::slow_profile::record(
            "watch_wait",
            if shared {
                "guards_read"
            } else {
                "guards_write"
            },
            std::time::Duration::from_nanos(ns),
            0,
            "unknown",
        );
        got
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = shared;
        f()
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    if !wait_profile_enabled() {
        return f();
    }
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
pub(super) fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!(
            "{:.0} {:.2} ms",
            n as f64 / frames,
            ns as f64 / 1e6 / frames
        )
    };
    use std::sync::atomic::Ordering::Relaxed;
    let [read, write] = GUARD_WAITS
        .each_ref()
        .map(|a| a.each_ref().map(|n| n.swap(0, Relaxed)));
    let detail = format!(
        "; guard_read_waits={} guard_read_total_ns={} guard_read_max_ns={} guard_write_waits={} guard_write_total_ns={} guard_write_max_ns={}",
        read[0], read[1], read[2], write[0], write[1], write[2]
    );
    let [hit, query, refused, grouped, individual] =
        optimization_counts().map(|n| n as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; WriteWatch opt/frame: cache_hit={hit:.1} cache_query={query:.1} cache_refused={refused:.1} planner_grouped={grouped:.1} planner_individual={individual:.1}{detail}{}{}{}{}",
        of(0),
        of(1),
        of(2),
        of(3),
        hold_detail(),
        phase_detail(),
        protect_range_detail(),
        owner_detail()
    ) + &super::journal::journal_profile_detail()
        + &super::sharded::transaction_detail()
}

/// Speculative WriteWatch optimization counters: cache hit, real query,
/// refused query, grouped planner attempt, mandatory individual query.
#[cfg(feature = "diagnostics")]
static OPT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[inline]
pub(super) fn opt(what: usize) {
    #[cfg(feature = "diagnostics")]
    OPT[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

#[cfg(feature = "diagnostics")]
fn optimization_counts() -> [u64; 5] {
    std::array::from_fn(|i| OPT[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Hold times by source module and lock mode, recorded only after unlock.
#[cfg(feature = "diagnostics")]
const HOLD_NAMES: [&str; 7] = [
    "protection",
    "fault_opening",
    "kernel_write",
    "mapping",
    "hole_tracking",
    "landing_tracking",
    "other",
];
#[cfg(feature = "diagnostics")]
static HOLDS: [[[std::sync::atomic::AtomicU64; 3]; 2]; 7] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2] }; 7];

pub(super) fn guard_hold_site(file: &str) -> Option<usize> {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| {
            scarlett_core::logging::profile_enabled("SCARLETT_GUARD_HOLD_PROFILE", false)
        }) {
            return None;
        }
        let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
        Some(
            HOLD_NAMES
                .iter()
                .position(|name| file.strip_suffix(".rs") == Some(*name))
                .unwrap_or(6),
        )
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = file;
        None
    }
}
#[cfg(feature = "diagnostics")]
pub(super) fn guard_held(site: usize, shared: bool, ns: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let c = &HOLDS[site][usize::from(!shared)];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(ns, Relaxed);
    c[2].fetch_max(ns, Relaxed);
    crate::slow_profile::record(
        if shared {
            "watch_hold_read"
        } else {
            "watch_hold_write"
        },
        HOLD_NAMES[site],
        std::time::Duration::from_nanos(ns),
        0,
        "unknown",
    );
}
#[cfg(feature = "diagnostics")]
fn hold_detail() -> String {
    use std::fmt::Write;
    use std::sync::atomic::Ordering::Relaxed;
    let mut out = String::new();
    for (name, modes) in HOLD_NAMES.iter().zip(&HOLDS) {
        for (mode, counts) in ["read", "write"].into_iter().zip(modes) {
            let [n, ns, max] = counts.each_ref().map(|n| n.swap(0, Relaxed));
            if n != 0 {
                let _ = write!(
                    out,
                    "; guard_hold_{}_{}_count={} total_ns={} max_ns={}",
                    name, mode, n, ns, max
                );
            }
        }
    }
    out
}

/// Optional substage timing. Wall-clock time includes scheduling stalls.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Phase {
    Claim,
    Retry,
    Alias,
    Open,
    Opened,
    Protect,
    Unprotect,
    Query,
}
#[cfg(feature = "diagnostics")]
const PHASE_NAMES: [&str; 8] = [
    "claim",
    "retry",
    "alias",
    "open",
    "opened",
    "protect",
    "unprotect",
    "query",
];
#[cfg(feature = "diagnostics")]
static PHASES: [[std::sync::atomic::AtomicU64; 3]; 8] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 8];
// Range-size buckets: 1, 2..16, 17..256, >256 blocks.
// Measure actual protection attempts, including failed range operations.
#[cfg(feature = "diagnostics")]
static PROTECT_RANGES: [[std::sync::atomic::AtomicU64; 4]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 4];
#[cfg(feature = "diagnostics")]
static RECHECKS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(super) fn protection_recheck(already: bool) {
    #[cfg(feature = "diagnostics")]
    RECHECKS[usize::from(!already)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = already;
}
#[cfg(any(feature = "diagnostics", test))]
fn protection_bucket(blocks: usize) -> usize {
    match blocks {
        0..=1 => 0,
        2..=16 => 1,
        17..=256 => 2,
        _ => 3,
    }
}
/// Native syscall timing is separate from the aggregate protection phase.
/// Opt-in because GetThreadTimes on every protection may be expensive.
#[inline]
pub(super) fn native_scope(
    method: &'static str,
    blocks: usize,
) -> Option<crate::slow_profile::Scope> {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| {
            scarlett_core::logging::profile_enabled("SCARLETT_GUARD_NATIVE_PROFILE", false)
        }) {
            return Some(crate::slow_profile::scope(
                "watch_native",
                method,
                blocks as u64,
                "64KiB_blocks",
            ));
        }
    }
    let _ = (method, blocks);
    None
}

#[track_caller]
pub(super) fn protect_phase(blocks: usize, f: impl FnOnce() -> bool) -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| {
            scarlett_core::logging::profile_enabled("SCARLETT_GUARD_PHASE_PROFILE", false)
        }) {
            let start = std::time::Instant::now();
            let result = f();
            let ns = start.elapsed().as_nanos() as u64;
            use std::sync::atomic::Ordering::Relaxed;
            let c = &PROTECT_RANGES[protection_bucket(blocks)];
            c[0].fetch_add(1, Relaxed);
            c[1].fetch_add(u64::from(!result), Relaxed);
            c[2].fetch_add(blocks as u64, Relaxed);
            c[3].fetch_max(ns, Relaxed);
            let p = &PHASES[Phase::Protect as usize];
            p[0].fetch_add(1, Relaxed);
            p[1].fetch_add(ns, Relaxed);
            p[2].fetch_max(ns, Relaxed);
            crate::slow_profile::record(
                "watch_phase",
                if result {
                    "protect_ok"
                } else {
                    "protect_failed"
                },
                std::time::Duration::from_nanos(ns),
                blocks as u64,
                "64KiB_blocks",
            );
            return result;
        }
    }
    let _ = blocks;
    f()
}
#[cfg(feature = "diagnostics")]
fn protect_range_detail() -> String {
    use std::{fmt::Write, sync::atomic::Ordering::Relaxed};
    let [already, deferred] = RECHECKS.each_ref().map(|n| n.swap(0, Relaxed));
    let mut out = format!(
        "; guard_recheck_already_protected={} guard_recheck_deferred={}",
        already, deferred
    );
    for (name, c) in ["one", "small", "medium", "large"]
        .into_iter()
        .zip(&PROTECT_RANGES)
    {
        let [n, failed, blocks, max] = c.each_ref().map(|n| n.swap(0, Relaxed));
        if n != 0 {
            let _ = write!(
                out,
                "; guard_protect_range_{}_count={} failed={} blocks={} max_ns={}",
                name, n, failed, blocks, max
            );
        }
    }
    out
}
#[test]
fn protection_range_boundaries() {
    for (n, b) in [
        (1, 0),
        (2, 1),
        (16, 1),
        (17, 2),
        (256, 2),
        (257, 3),
        (usize::MAX, 3),
    ] {
        assert_eq!(protection_bucket(n), b);
    }
}
#[track_caller]
pub(super) fn phase<T>(kind: Phase, f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| {
            scarlett_core::logging::profile_enabled("SCARLETT_GUARD_PHASE_PROFILE", false)
        }) {
            let start = std::time::Instant::now();
            let result = f();
            let ns = start.elapsed().as_nanos() as u64;
            use std::sync::atomic::Ordering::Relaxed;
            let c = &PHASES[kind as usize];
            c[0].fetch_add(1, Relaxed);
            c[1].fetch_add(ns, Relaxed);
            c[2].fetch_max(ns, Relaxed);
            crate::slow_profile::record(
                "watch_phase",
                PHASE_NAMES[kind as usize],
                std::time::Duration::from_nanos(ns),
                0,
                "unknown",
            );
            return result;
        }
    }
    let _ = kind;
    f()
}
#[cfg(feature = "diagnostics")]
fn phase_detail() -> String {
    use std::{fmt::Write, sync::atomic::Ordering::Relaxed};
    let mut out = String::new();
    for (name, c) in PHASE_NAMES.iter().zip(&PHASES) {
        let [n, ns, max] = c.each_ref().map(|n| n.swap(0, Relaxed));
        if n != 0 {
            let _ = write!(
                out,
                "; guard_phase_{}_count={} total_ns={} max_ns={}",
                name, n, ns, max
            );
        }
    }
    out
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
pub(super) fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
pub(super) fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}
